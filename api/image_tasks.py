from __future__ import annotations

from api.product_works import ProductWorkInput, product_identity

from api.recovery_control import RecoveryControlRequest, update_recovery_control

from typing import Literal
import re

from services.request_context import trusted_source
from services.image_thread import ImageThreadError

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from api.external_images import client_task, task_image_bytes, validate_external_input, is_external
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.image_inputs import parse_image_edit_request, read_image_sources
from api.support import require_identity, resolve_image_base_url
from api.key_policy import require_image_policy
from services.content_filter import check_request
from services.image_task_service import image_task_service
from services.log_service import LoggedCall
from services.work_lifecycle import WorkLifecycleError, get_work_lifecycle_service


class ImageGenerationTaskRequest(BaseModel):
    client_task_id: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    model: str = "gpt-image-2"
    n: int = Field(default=1, ge=1, le=4)
    size: str | None = None
    quality: str = "auto"
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    scheduling: object | None = None
    product_work: ProductWorkInput | None = Field(default=None, exclude_if=lambda value: value is None)
    provider_binding_id: str = ""
    provider_account_identity: str = ""
    client_conversation_id: str = ""
    conversation_id: str = ""
    parent_message_id: str = ""
    retain_conversation: bool = False
    upstream_model: str = ""
    image_thread_id: str = ""
    edit_source_task_id: str = ""
    edit_source_index: int = Field(default=0, ge=0, le=15)

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value

    @field_validator("product_work", mode="before")
    @classmethod
    def reject_null_product_work(cls, value):
        if value is None:
            raise ValueError("product_work must be omitted or an object")
        return value

    @field_validator("scheduling", mode="before")
    @classmethod
    def reject_null_scheduling(cls, value):
        if value is None:
            raise ValueError("scheduling must be omitted or an object")
        return value


class ResumePollRequest(BaseModel):
    extra_timeout_secs: float = Field(default=30.0, ge=5.0, le=120.0)
    allow_unrecoverable_retry: bool = False


class ArchiveImageThreadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkLifecycleUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["active", "paused", "completed"]
    results_saved: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def completed_requires_saved_results(self):
        if self.state == "completed" and self.results_saved is not True:
            raise ValueError("results_saved=true is required when state is completed")
        if self.state != "completed" and self.results_saved:
            raise ValueError("results_saved applies only when state is completed")
        return self


class AdoptLatestConversationImageRequest(BaseModel):
    provider_binding_id: str = Field(..., min_length=1, max_length=300)
    provider_account_identity: str = Field(..., min_length=1, max_length=300)
    client_conversation_id: str = Field(..., min_length=1, max_length=300)
    conversation_id: str = Field(..., min_length=1, max_length=300)
    source_request_message_id: str = Field(default="", max_length=300)
    source_image_message_id: str = Field(default="", max_length=300)


class ManualRecoveryRequest(BaseModel):
    """Workbench's original-task authority; the Provider owns the conversation ID."""

    model_config = ConfigDict(extra="forbid")

    provider_binding_id: str = Field(..., min_length=1, max_length=300)
    provider_account_identity: str = Field(..., min_length=1, max_length=300)
    client_conversation_id: str = Field(..., min_length=1, max_length=300)


def _parse_task_ids(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


async def filter_or_log(call: LoggedCall, text: str) -> None:
    try:
        await run_in_threadpool(check_request, text)
    except HTTPException as exc:
        call.log("调用失败", status="failed", error=str(exc.detail))
        raise


def create_router() -> APIRouter:
    router = APIRouter()
    from api.generation_completion import create_router as completion_router
    router.include_router(completion_router("image"))
    from api.task_events import create_router as events_router
    router.include_router(events_router("image", lambda: image_task_service))

    async def require_work_policy(identity: dict[str, object], task_id: str) -> dict[str, object]:
        result = await run_in_threadpool(image_task_service.list_tasks, identity, [task_id])
        if result.get("missing_ids"):
            raise HTTPException(404, detail={"code": "IMAGE_TASK_NOT_FOUND"})
        item = (result.get("items") or [{}])[0]
        require_image_policy(identity, item.get("model"))
        return item

    @router.get("/api/image-tasks")
    async def list_image_tasks(
        request: Request,
        ids: str = Query(default=""),
        include_failure_continuation: bool = Query(default=False),
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        task_ids = _parse_task_ids(ids)
        if include_failure_continuation and len(task_ids) != 1:
            raise HTTPException(400, detail={"code": "EXACTLY_ONE_IMAGE_TASK_ID_REQUIRED"})
        if getattr(request.state, "company_identity", None) and not task_ids:
            raise HTTPException(400, detail={"code": "ORIGINAL_TASK_IDS_REQUIRED"})
        result = await run_in_threadpool(image_task_service.list_tasks, identity, task_ids)
        if getattr(request.state, "company_identity", None) and result.get("missing_ids"):
            raise HTTPException(404, detail={"code": "IMAGE_TASK_NOT_FOUND"})
        response = {**result, "items": [client_task(item, request, identity) for item in result["items"]]}
        if include_failure_continuation and not result.get("missing_ids"):
            try:
                continuation = await run_in_threadpool(
                    image_task_service.failure_continuation, identity, task_ids[0]
                )
            except ImageThreadError as exc:
                if exc.code == "RECOVERY_RATE_LIMITED":
                    retry_after = getattr(exc, "retry_after", None)
                    raise HTTPException(
                        429,
                        detail={
                            "code": exc.code,
                            "rate_limit": {
                                "layer": "chatgpt_upstream",
                                "phase": "failure_continuation_read",
                                "retry_after_seconds": retry_after,
                            },
                        },
                        headers={"Retry-After": str(retry_after)} if retry_after is not None else None,
                    ) from None
                raise HTTPException(exc.status, detail={"code": exc.code}) from None
            if continuation is not None:
                # Keep the proof attached to its sole requested receipt.  The
                # response remains the established task-list shape and the
                # old image_session_parent_id remains the stored receipt's
                # parent rather than this fresh continuation parent.
                response["items"][0]["failure_continuation"] = continuation
        return response

    def trusted_listing_read(identity: dict, request: Request, task_id: str) -> bool:
        return (identity.get("role") == "admin" and trusted_source(identity, request) == "internal:listing"
                and not getattr(request.state, "company_identity", None) and not is_external(request)
                and bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", task_id)))

    @router.get("/api/image-tasks/{task_id}/retained-summary")
    async def read_image_retained_summary(task_id: str, request: Request, response: Response,
                                          verify_saved_replica: bool = False,
                                          authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        source = trusted_source(identity, request)
        if not trusted_listing_read(identity, request, task_id):
            raise HTTPException(404, detail={"code": "IMAGE_RETAINED_INPUT_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(image_task_service.read_retained_summary,
                                           identity, task_id, source=source,
                                           verify_saved_replica=verify_saved_replica)
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None

    @router.get("/api/image-tasks/{task_id}/continuation-cursor")
    async def read_image_continuation_cursor(
        task_id: str, request: Request, response: Response,
        provider_binding_id: str = Query(min_length=1, max_length=300),
        provider_account_identity: str = Query(min_length=1, max_length=300),
        client_conversation_id: str = Query(min_length=1, max_length=300),
        conversation_id: str = Query(min_length=1, max_length=300),
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        if identity.get("role") != "admin":
            raise HTTPException(404, detail={"code": "IMAGE_TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(image_task_service.continuation_cursor, identity, task_id, {
                "provider_binding_id": provider_binding_id, "provider_account_identity": provider_account_identity,
                "client_conversation_id": client_conversation_id, "conversation_id": conversation_id,
            })
        except ImageThreadError as exc:
            delay = getattr(exc, "retry_after", None)
            raise HTTPException(exc.status, detail={"code": exc.code},
                headers={"Retry-After": str(delay)} if exc.status == 429 and delay is not None else None) from None

    @router.post("/api/image-tasks/generations")
    async def create_generation_task(
        body: ImageGenerationTaskRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        validate_external_input(request, body.model_dump())
        try:
            from services.workflow_scheduling import normalize_scheduling
            scheduling = normalize_scheduling(body.scheduling)
        except ValueError as exc:
            if str(exc).startswith("SCHEDULING_INVALID"):
                raise HTTPException(400, detail={"code": "SCHEDULING_INVALID"}) from None
            raise
        if body.product_work is not None:
            try:
                product_identity(identity, request)
                if image_task_service.admission is None:
                    raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
            except WorkLifecycleError as exc:
                raise HTTPException(exc.status, detail={"code": exc.code}) from None
        require_image_policy(identity, body.model)
        await filter_or_log(LoggedCall(identity, "/api/image-tasks/generations", body.model, "文生图任务", request_text=body.prompt), body.prompt)
        try:
            result = await run_in_threadpool(
                image_task_service.submit_generation,
                {**identity, "external_image_client": is_external(request), "_trusted_source": trusted_source(identity, request)},
                client_task_id=body.client_task_id,
                prompt=body.prompt,
                model=body.model,
                size=body.size,
                quality=body.quality,
                **({"account_ref": body.account_ref} if body.account_ref is not None else {}),
                **({"scheduling": scheduling} if scheduling is not None else {}),
                **({"product_work": body.product_work.model_dump()} if body.product_work is not None else {}),
                base_url=resolve_image_base_url(request),
                provider_binding_id=body.provider_binding_id,
                provider_account_identity=body.provider_account_identity,
                client_conversation_id=body.client_conversation_id,
                conversation_id=body.conversation_id,
                parent_message_id=body.parent_message_id,
                retain_conversation=body.retain_conversation,
                upstream_model=body.upstream_model,
                image_thread_id=body.image_thread_id,
                edit_source_task_id=body.edit_source_task_id,
                edit_source_index=body.edit_source_index,
            )
            return client_task(result, request, identity)
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ValueError as exc:
            if str(exc) == "SCHEDULING_UNAVAILABLE":
                raise HTTPException(status_code=503, detail={"code": "SCHEDULING_UNAVAILABLE"}) from None
            status = 409 if "different immutable request" in str(exc) else 400
            raise HTTPException(status_code=status, detail={"error": str(exc)}) from exc

    @router.post("/api/image-tasks/edits")
    async def create_edit_task(
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        payload, image_sources, mask_sources = await parse_image_edit_request(request)
        if "image_account_handoff_v1" in payload:
            if (identity.get("role") != "admin" or trusted_source(identity, request) != "internal:listing"
                    or getattr(request.state, "company_identity", None) or is_external(request)):
                raise HTTPException(404, detail={"code": "IMAGE_TASK_NOT_FOUND"})
            if (payload.get("n") != 1 or payload.get("model") != "gpt-image-2"
                    or payload.get("account_ref") != payload["image_account_handoff_v1"].get("target_account_ref")):
                raise HTTPException(400, detail={"code": "IMAGE_ACCOUNT_HANDOFF_INVALID"})
        validate_external_input(request, payload)
        if "product_work" in payload:
            try:
                product_identity(identity, request)
                if image_task_service.admission is None:
                    raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
            except WorkLifecycleError as exc:
                raise HTTPException(exc.status, detail={"code": exc.code}) from None
        require_image_policy(identity, payload.get("model"))
        client_task_id = str(payload.get("client_task_id") or "").strip()
        if not client_task_id:
            raise HTTPException(status_code=400, detail={"error": "client_task_id is required"})
        prompt = str(payload["prompt"])
        model = str(payload["model"])
        await filter_or_log(LoggedCall(identity, "/api/image-tasks/edits", model, "图生图任务", request_text=prompt), prompt)
        images = await read_image_sources(image_sources)
        masks = await read_image_sources(mask_sources) if mask_sources else None
        try:
            result = await run_in_threadpool(
                image_task_service.submit_edit,
                {**identity, "external_image_client": is_external(request), "_trusted_source": trusted_source(identity, request)},
                client_task_id=client_task_id,
                prompt=prompt,
                model=model,
                size=payload["size"],
                quality=payload["quality"],
                **({"account_ref": payload["account_ref"]} if "account_ref" in payload else {}),
                **({"scheduling": payload["scheduling"]} if "scheduling" in payload else {}),
                **({"product_work": payload["product_work"]} if "product_work" in payload else {}),
                base_url=resolve_image_base_url(request),
                images=images,
                masks=masks,
                provider_binding_id=str(payload.get("provider_binding_id") or ""),
                provider_account_identity=str(payload.get("provider_account_identity") or ""),
                client_conversation_id=str(payload.get("client_conversation_id") or ""),
                conversation_id=str(payload.get("conversation_id") or ""),
                parent_message_id=str(payload.get("parent_message_id") or ""),
                retain_conversation=bool(payload.get("retain_conversation")),
                upstream_model=str(payload.get("upstream_model") or ""),
                image_thread_id=payload.get("image_thread_id", ""),
                edit_source_task_id=payload.get("edit_source_task_id", ""),
                edit_source_index=payload.get("edit_source_index", 0),
                **({"image_account_handoff_v1": payload["image_account_handoff_v1"]}
                   if "image_account_handoff_v1" in payload else {}),
            )
            return client_task(result, request, identity)
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ValueError as exc:
            if str(exc) == "SCHEDULING_UNAVAILABLE":
                raise HTTPException(status_code=503, detail={"code": "SCHEDULING_UNAVAILABLE"}) from None
            status = 409 if "different immutable request" in str(exc) else 400
            raise HTTPException(status_code=status, detail={"error": str(exc)}) from exc

    @router.post("/api/image-tasks/{task_id}/recovery-control")
    async def control_image_recovery(task_id: str, body: RecoveryControlRequest, request: Request,
                                     response: Response, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        response.headers["Cache-Control"] = "private, no-store"
        return await update_recovery_control(image_task_service, "image", str(identity.get("id") or "anonymous"),
                                             task_id, body)

    @router.post("/api/image-tasks/{task_id}/resume-poll")
    async def resume_image_poll(
        task_id: str,
        body: ResumePollRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        if getattr(request.state, "company_identity", None) and body.allow_unrecoverable_retry:
            raise HTTPException(400, detail={"code": "ORIGINAL_TASK_RECOVERY_ONLY"})
        try:
            result = await run_in_threadpool(
                image_task_service.resume_poll,
                identity,
                task_id,
                body.extra_timeout_secs,
                resolve_image_base_url(request),
                body.allow_unrecoverable_retry,
            )
            return client_task(result, request, identity)
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ValueError as exc:
            if getattr(request.state, "company_identity", None) and str(exc) == "task not found":
                raise HTTPException(404, detail={"code": "IMAGE_TASK_NOT_FOUND"}) from None
            status = 409 if "different immutable request" in str(exc) else 400
            raise HTTPException(status_code=status, detail={"error": str(exc)}) from exc

    @router.get("/api/image-tasks/{task_id}/work")
    async def read_image_work(
        task_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        await require_work_policy(identity, task_id)
        try:
            return await run_in_threadpool(
                get_work_lifecycle_service().get, "image", identity, task_id,
            )
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None

    @router.post("/api/image-tasks/{task_id}/work")
    async def update_image_work(
        task_id: str,
        body: WorkLifecycleUpdateRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        await require_work_policy(identity, task_id)
        try:
            return await run_in_threadpool(
                get_work_lifecycle_service().update,
                "image", identity, task_id, body.state, body.results_saved,
            )
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None

    @router.post("/api/image-tasks/{task_id}/archive-thread")
    async def archive_image_thread(task_id: str, body: ArchiveImageThreadRequest, request: Request,
                                   authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        try:
            if image_task_service.admission is not None:
                item = await require_work_policy(identity, task_id)
                try:
                    return await run_in_threadpool(
                        get_work_lifecycle_service().set_archived, "image", identity, task_id, True,
                    )
                except WorkLifecycleError as exc:
                    # Isolated legacy image services can carry a local test
                    # admission without the configured shared durable service.
                    # Their old archive path remains valid; real configured
                    # admission propagates every lifecycle outcome exactly.
                    if exc.code != "WORK_REQUIRES_DURABLE_ADMISSION" or item.get("scheduling") is not None:
                        raise
            return await run_in_threadpool(image_task_service.archive_thread, identity, task_id)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except HTTPException:
            raise
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except Exception as exc:
            raise HTTPException(503, detail={"code": "IMAGE_THREAD_ARCHIVE_UNCONFIRMED"}) from exc

    @router.post("/api/image-tasks/{task_id}/restore-thread")
    async def restore_image_thread(task_id: str, body: ArchiveImageThreadRequest, request: Request,
                                   authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        try:
            if image_task_service.admission is not None:
                item = await require_work_policy(identity, task_id)
                try:
                    return await run_in_threadpool(
                        get_work_lifecycle_service().set_archived, "image", identity, task_id, False,
                    )
                except WorkLifecycleError as exc:
                    if exc.code != "WORK_REQUIRES_DURABLE_ADMISSION" or item.get("scheduling") is not None:
                        raise
            return await run_in_threadpool(image_task_service.restore_thread, identity, task_id)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except HTTPException:
            raise
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except Exception as exc:
            raise HTTPException(503, detail={"code": "IMAGE_THREAD_RESTORE_UNCONFIRMED"}) from exc

    @router.post("/api/image-tasks/{task_id}/adopt-latest-conversation-image")
    async def adopt_latest_conversation_image(
        task_id: str,
        body: AdoptLatestConversationImageRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        try:
            result = await run_in_threadpool(
                image_task_service.adopt_latest_conversation_image,
                identity,
                task_id,
                provider_binding_id=body.provider_binding_id,
                provider_account_identity=body.provider_account_identity,
                client_conversation_id=body.client_conversation_id,
                conversation_id=body.conversation_id,
                source_request_message_id=body.source_request_message_id,
                source_image_message_id=body.source_image_message_id,
                base_url=resolve_image_base_url(request),
            )
            return client_task(result, request, identity)
        except ImageThreadError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc

    @router.post("/api/image-tasks/{task_id}/manual-recover")
    async def recover_manual_image(
        task_id: str,
        body: ManualRecoveryRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        try:
            result = await run_in_threadpool(
                image_task_service.recover_manual,
                identity,
                task_id,
                provider_binding_id=body.provider_binding_id,
                provider_account_identity=body.provider_account_identity,
                client_conversation_id=body.client_conversation_id,
                base_url=resolve_image_base_url(request),
            )
            return client_task(result, request, identity)
        except ImageThreadError as exc:
            if exc.code == "RECOVERY_RATE_LIMITED":
                retry_after = getattr(exc, "retry_after", None)
                raise HTTPException(
                    429,
                    detail={
                        "code": exc.code,
                        "rate_limit": {
                            "layer": "chatgpt_upstream",
                            "phase": "manual_recovery_read",
                            "retry_after_seconds": retry_after,
                        },
                    },
                    headers={"Retry-After": str(retry_after)} if retry_after is not None else None,
                ) from None
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc

    @router.get("/api/image-tasks/{task_id}/images/{index}")
    async def download_task_image(task_id: str, index: int, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        replica = request.headers.get("x-workbench-verify-saved-replica") == "1"
        if replica and not trusted_listing_read(identity, request, task_id):
            raise HTTPException(404, detail={"error": "image not found"})
        result = await run_in_threadpool(image_task_service.list_tasks, identity, [task_id])
        if not result["items"]:
            raise HTTPException(status_code=404, detail={"error": "image not found"})
        content = await run_in_threadpool(task_image_bytes, result["items"][0], index, verify_saved_replica=replica)
        return Response(content, media_type="image/png", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    return router
