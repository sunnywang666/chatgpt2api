from __future__ import annotations
import hashlib
import json
import sqlite3
from typing import Literal

from api.product_works import ProductWorkInput, product_identity
from services.work_lifecycle import WorkLifecycleError

from api.recovery_control import RecoveryControlRequest, update_recovery_control
from api.send_hold_control import SendHoldRequest, update_send_hold

from services.request_context import ARCHIVE_OPERATION_BUDGET_SECONDS, trusted_source

from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.external_images import client_sync_result, validate_external_input, is_external, synchronous_external_task
from api.image_inputs import parse_image_edit_request, read_image_sources
from api.support import require_identity, resolve_image_base_url
from api.product_works import FailedCopyResult
from api.key_policy import require_image_policy, require_chat_text_policy
from utils.helper import UpstreamHTTPError, is_image_chat_request, has_response_image_generation_tool
from services.content_filter import check_request, request_shape, request_text
from services.conversation_binding_service import (
    ConversationBindingError,
    ManualTextFollowupReadDeferred,
    conversation_binding_service,
)
from services.editable_file_task_service import editable_file_task_service
from services.task_store import sqlite_writer_busy
from services.text_task_service import OrdinaryInputReadUnavailable, TextRecoveryLeaseBusy, TextTaskService, text_task_service
from services.log_service import LoggedCall
from services.public_chat_service import PublicChatContractError, project_public_models
from services.protocol import (
    anthropic_v1_messages,
    openai_v1_chat_complete,
    openai_v1_image_edit,
    openai_v1_image_generations,
    openai_v1_models,
    openai_v1_response,
    openai_search,
)


class ImageGenerationRequest(BaseModel):
    client_task_id: str | None = None
    prompt: str = Field(..., min_length=1)
    model: str = "gpt-image-2"
    n: int = Field(default=1, ge=1, le=4)
    size: str | None = None
    quality: str = "auto"
    response_format: str = "b64_json"
    history_disabled: bool = True
    stream: bool | None = None
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    scheduling: object | None = None

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    prompt: str | None = None
    n: int | None = None
    stream: bool | None = None
    modalities: list[str] | None = None
    messages: list[dict[str, object]] | None = None
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value


class ResponseCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    input: object | None = None
    tools: list[dict[str, object]] | None = None
    tool_choice: object | None = None
    stream: bool | None = None
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value


class ConversationBindingTextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "auto"
    image_model: str = "gpt-image-2"
    messages: list[dict[str, object]] | None = None
    thinking_effort: str = "standard"
    provider_binding_id: str | None = None
    provider_account_identity: str | None = None
    client_conversation_id: str
    client_request_id: str | None = Field(default=None, min_length=1, max_length=200)
    supersedes_request_id: str | None = Field(default=None, min_length=1, max_length=200)
    retry_unsent_request_id: str | None = Field(default=None, min_length=1, max_length=200,
                                                 exclude_if=lambda value: value is None)
    continue_before_queued_image_id: str | None = Field(default=None, min_length=1, max_length=200,
                                                        exclude_if=lambda value: value is None)
    derived_input: dict[str, object] | None = Field(default=None, exclude_if=lambda value: value is None)
    continue_after_no_final: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)
    continue_after_incomplete: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)
    product_work: ProductWorkInput | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("product_work", mode="before")
    @classmethod
    def reject_null_product_work(cls, value):
        if value is None:
            raise ValueError("product_work must be omitted or an object")
        return value
    conversation_id: str | None = None
    parent_message_id: str | None = None


    @model_validator(mode="after")
    def original_or_successor(self):
        no_final = "continue_after_no_final" in self.model_fields_set
        incomplete = "continue_after_incomplete" in self.model_fields_set
        queued_image = "continue_before_queued_image_id" in self.model_fields_set
        no_final_derivation = self.derived_input in ({"kind": "attributes_required_only_v4"}, {"kind": "combined_copy_compact_v1"})
        incomplete_derivation = self.derived_input == {"kind": "combined_copy_compact_v1"}
        if no_final and incomplete:
            raise ValueError("successor continuation modes are mutually exclusive")
        if no_final_derivation and not (no_final or incomplete):
            raise ValueError("derived upgrade requires an explicit continuation mode")
        if no_final and (self.continue_after_no_final is not True or not self.supersedes_request_id
                         or self.derived_input is not None and not no_final_derivation):
            raise ValueError("no-final continuation requires an explicit original-request successor")
        if incomplete and (self.continue_after_incomplete is not True or not self.supersedes_request_id
                           or not incomplete_derivation):
            raise ValueError("incomplete continuation requires the compact original-request successor")
        if queued_image and (not self.continue_before_queued_image_id or not self.supersedes_request_id
                             or no_final or incomplete or self.derived_input is not None):
            raise ValueError("queued-image continuation requires its own explicit rejected successor")
        retry_unsent = self.retry_unsent_request_id is not None
        if retry_unsent and self.supersedes_request_id is not None:
            raise ValueError("unsent retry and explicit successor are mutually exclusive")
        if retry_unsent:
            if self.model_fields_set != TextTaskService.RETRY_UNSENT_FIELDS:
                raise ValueError("unsent retry requires only original binding and request identities")
        elif self.supersedes_request_id is None:
            if self.derived_input is not None:
                raise ValueError("derived input requires an original request")
            if self.messages is None:
                raise ValueError("messages are required")
        elif self.model_fields_set not in (
                TextTaskService.REJECTED_SUPERSEDE_FIELDS,
                TextTaskService.MISSING_NODE_RETRY_FIELDS,
                TextTaskService.SUPERSEDE_FIELDS | ({"derived_input"} if self.derived_input is not None else set()) | ({"continue_after_no_final"} if no_final else set()) | ({"continue_after_incomplete"} if incomplete else set()),
        ):
            raise ValueError("explicit successor requires only original binding and request identities")
        return self


class WorkbenchContextReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1, max_length=200)
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    result_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class EligibilityWatchRequest(BaseModel):
    """Register one original listing request for no-send account observation."""
    model_config = ConfigDict(extra="forbid", strict=True)
    original_input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    product_work: dict[str, str]


class AccountSuccessorRequest(BaseModel):
    """Stable child ID and target only; Provider retains the original input."""
    model_config = ConfigDict(extra="forbid", strict=True)
    client_request_id: str = Field(min_length=1, max_length=200)
    original_input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_account_ref: str = Field(pattern=r"^car_[A-Za-z0-9_-]{43}$")

    @field_validator("client_request_id")
    @classmethod
    def stable_child_id(cls, value):
        if value != value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError("invalid child request identity")
        return value


class AccountHandoffRequest(BaseModel):
    """The next business turn, with bounded references to adopted saved text."""
    model_config = ConfigDict(extra="forbid", strict=True)
    client_request_id: str = Field(min_length=1, max_length=200)
    original_input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_account_ref: str = Field(pattern=r"^car_[A-Za-z0-9_-]{43}$")
    messages: list[dict[str, object]]
    failed_copy_result: FailedCopyResult | None = None
    context_refs: list[WorkbenchContextReference] = Field(max_length=8)
    image_task_ids: list[str] = Field(default_factory=list, max_length=8)
    product_work: dict[str, object]
    thinking_effort: str | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["unavailable_new_session", "queued_unsent"] | None = Field(default=None, exclude_if=lambda value: value is None)
    expected_product_work_version: int | None = Field(default=None, strict=True, ge=1,
        exclude_if=lambda value: value is None)

    @field_validator("client_request_id")
    @classmethod
    def stable_child_id(cls, value):
        if value != value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError("invalid child request identity")
        return value

    @model_validator(mode="after")
    def versioned_unavailable_session(self):
        if self.mode == "queued_unsent":
            # One expected copy proof is accepted only for a review-shaped
            # request; the service must still prove the retired image chain.
            step = self.product_work.get("step_ref")
            review_ref = (len(self.context_refs) == 1 and isinstance(step, str)
                          and step.startswith("direct-listing.content.main-image-review:")
                          and bool(step[len("direct-listing.content.main-image-review:"):]))
            if self.messages or self.context_refs and not review_ref or self.thinking_effort or self.image_task_ids or self.failed_copy_result:
                raise ValueError("queued handoff uses only frozen source input")
        elif not self.messages:
            raise ValueError("handoff messages required")
        if (self.mode is not None) != (self.expected_product_work_version is not None):
            raise ValueError("new session requires the original product version")
        return self


class WorkbenchDerivedSuccessorRequest(BaseModel):
    """Business content only; Provider supplies the immutable transport identity."""
    model_config = ConfigDict(extra="forbid", strict=True)
    client_request_id: str = Field(min_length=1, max_length=200)
    original_input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    messages: list[dict[str, object]] | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    thinking_effort: str | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["413_request_missing", "no_final", "incomplete", "advanced_new_session", "invalid_image_input"]
    derivation_kind: str = Field(min_length=1, max_length=128)
    context_ref: WorkbenchContextReference | None = Field(default=None, exclude_if=lambda value: value is None)
    omit_image_parts: list[dict[str, int]] | None = Field(default=None, min_length=1, max_length=1)

    @model_validator(mode="after")
    def context_for_new_session_only(self):
        selector_mode = self.mode == "invalid_image_input"
        ordinary = {"messages", "model", "thinking_effort"}
        if selector_mode:
            if (any(field in self.model_fields_set for field in ordinary | {"context_ref"})
                    or self.omit_image_parts is None
                    or self.derivation_kind != "omit_invalid_inline_image_v1"):
                raise ValueError("invalid image successor accepts only one image selector")
            selector = self.omit_image_parts[0]
            if (set(selector) != {"message_index", "part_index"}
                    or any(type(selector.get(field)) is not int or selector[field] < 0
                           for field in ("message_index", "part_index"))):
                raise ValueError("image selector must contain non-negative integer indexes")
            return self
        if self.omit_image_parts is not None or any(getattr(self, field) is None for field in ordinary):
            raise ValueError("derived business successor requires its complete input")
        if self.mode == "advanced_new_session":
            if self.context_ref is None:
                raise ValueError("advanced new session requires a saved context reference")
        elif "context_ref" in self.model_fields_set:
            raise ValueError("context reference is only valid for advanced new session")
        return self


class TextRequestRecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allow_unrecoverable_retry: bool = False


class ManualTextRecoveryRequest(BaseModel):
    """Explicit Workbench adoption authority; all cursor facts remain server-owned."""
    model_config = ConfigDict(extra="forbid")

    provider_binding_id: str = Field(..., min_length=1, max_length=300)
    provider_account_identity: str = Field(..., min_length=1, max_length=300)
    client_conversation_id: str = Field(..., min_length=1, max_length=300)
    source_request_message_id: str | None = Field(default=None, min_length=1, max_length=300)
    source_message_id: str | None = Field(default=None, min_length=1, max_length=300)


class CodexTextFallbackRequest(BaseModel):
    """Only stable execution choices; the original content is server-owned."""
    model_config = ConfigDict(extra="forbid")
    client_request_id: str = Field(strict=True, min_length=1, max_length=200)
    model: str = Field(strict=True, min_length=1, max_length=200)
    account_ref: str = Field(strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    reasoning_effort: str | None = Field(default=None, strict=True, min_length=1, max_length=64)

    @field_validator("client_request_id", "model", "reasoning_effort")
    @classmethod
    def stable_value(cls, value):
        if value is not None and (value != value.strip() or any(ord(char) < 32 for char in value)):
            raise ValueError("invalid fallback parameter")
        return value


class CodexTextContinueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_request_id: str = Field(strict=True, min_length=1, max_length=200)
    messages: list[dict[str, object]] = Field(min_length=1)
    step_ref: str | None = Field(default=None, strict=True, min_length=1, max_length=200)

    @field_validator("client_request_id", "step_ref")
    @classmethod
    def stable_value(cls, value):
        if value is not None and (value != value.strip() or any(ord(char) < 32 for char in value)):
            raise ValueError("invalid continuation request identity")
        return value


class CodexRejectedRetryRequest(BaseModel):
    """The retry request ID is the only caller-owned value."""
    model_config = ConfigDict(extra="forbid")
    client_request_id: str = Field(strict=True, min_length=1, max_length=200)

    @field_validator("client_request_id")
    @classmethod
    def stable_value(cls, value):
        if value != value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError("invalid rejected retry parameter")
        return value


class ConversationArchiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_binding_id: str = Field(min_length=1)
    provider_account_identity: str = Field(min_length=1)
    client_conversation_id: str = Field(min_length=1)
    conversation_id: str = Field(pattern=r"^[a-zA-Z0-9-]+$")
    parent_message_id: str = Field(min_length=1)


class OrdinaryUnsentCancellationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["dry-run", "apply"]
    expected_request_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_binding: ConversationArchiveRequest
    reason: Literal["independent_stage_replacement"]


class MissingSuccessorResumeRequest(ConversationArchiveRequest):
    client_request_id: str = Field(min_length=1, max_length=200)
    supersedes_request_id: str = Field(min_length=1, max_length=200)


class ReconcileQueuedSuccessorRequest(ConversationArchiveRequest):
    """References only durable IDs and the existing bound cursor."""
    client_request_id: str = Field(strict=True, min_length=1, max_length=200)
    original_request_id: str = Field(strict=True, min_length=1, max_length=200)
    dry_run: bool = Field(default=True, strict=True)
    continue_after_no_final: bool = Field(default=False, strict=True)
    reconcile_attempt_step: bool = Field(default=False, strict=True)
    accepted_request_id: str | None = Field(default=None, strict=True, min_length=1, max_length=200)
    accepted_content_sha256: str | None = Field(default=None, strict=True, pattern=r"^[0-9a-f]{64}$")

    @field_validator("client_request_id", "original_request_id")
    @classmethod
    def stable_value(cls, value):
        if value != value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError("invalid reconciliation request identity")
        return value


class AnthropicMessageRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[dict[str, object]] | None = None
    system: object | None = None
    stream: bool | None = None
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value


class SearchRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    account_ref: str | None = Field(default=None, strict=True, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    scheduling: object | None = None

    @field_validator("account_ref", mode="before")
    @classmethod
    def reject_null_account_ref(cls, value):
        if value is None:
            raise ValueError("account_ref must be omitted or an advertised account reference")
        return value


class EditableFileTaskRequest(BaseModel):
    prompt: str = ""
    base64_images: list[str] = Field(default_factory=list)
    client_task_id: str | None = None


class ProcurementSeriesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turns: list[ConversationBindingTextRequest] = Field(min_length=2)
    prepare_only: bool = Field(default=False, strict=True)


class ProcurementSeriesActivation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: Literal["prepared"]
    activation_id: str = Field(pattern="^[a-f0-9]{32}$")
    request_ids: list[str] = Field(min_length=2)
    product_ref: str = Field(pattern="^product-work-v1:[a-f0-9]{64}$")


class OriginalProcurementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prepared_at_ms: int = Field(strict=True, gt=0, lt=2**53)
    previous_request_id: str | None = Field(min_length=1, max_length=200)
    turn: ConversationBindingTextRequest


async def filter_or_log(call: LoggedCall, text: str) -> None:
    try:
        await run_in_threadpool(check_request, text)
    except HTTPException as exc:
        call.log("调用失败", status="failed", error=str(exc.detail))
        raise


def _compatibility_payload(body: BaseModel) -> dict:
    """Keep caller-only directives in the durable envelope, never upstream."""
    payload = body.model_dump(mode="python")
    # These names are private receipt fields. A permissive compatibility model
    # must never let a caller inject them directly.
    payload.pop("_scheduling", None)
    if payload.get("account_ref") is None:
        payload.pop("account_ref", None)
    if "scheduling" in body.model_fields_set:
        try:
            if payload.get("scheduling") is None:
                raise ValueError("SCHEDULING_INVALID: scheduling must be an object")
            from services.workflow_scheduling import normalize_scheduling
            scheduling = normalize_scheduling(payload.pop("scheduling", None))
        except ValueError as exc:
            if str(exc).startswith("SCHEDULING_INVALID"):
                raise HTTPException(400, detail={"code": "SCHEDULING_INVALID"}) from None
            raise
        if scheduling is not None:
            payload["_scheduling"] = scheduling
    else:
        payload.pop("scheduling", None)
    return payload


def _require_selected_compatibility_admission(request: Request, payload: dict) -> None:
    """Caller directives are meaningful only on a stable durable receipt."""
    selected = "account_ref" in payload
    scheduled = "_scheduling" in payload
    if not selected and not scheduled:
        return
    if not str(request.headers.get("x-client-request-id") or "").strip():
        raise HTTPException(400, detail={"code": "ACCOUNT_SELECTION_REQUEST_ID_REQUIRED" if selected else "SCHEDULING_REQUEST_ID_REQUIRED"})
    if text_task_service.admission is None:
        raise HTTPException(503, detail={"code": "ACCOUNT_SELECTION_REQUIRES_DURABLE_ADMISSION" if selected else "SCHEDULING_REQUIRES_DURABLE_ADMISSION"})


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/v1/models")
    async def list_models(request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        require_chat_text_policy(identity)
        catalog_pending = False

        def pending_response():
            return JSONResponse(status_code=503, headers={"Retry-After": "1"},
                                content={"detail": {"code": "MODEL_CATALOG_PENDING"}})

        try:
            result = await run_in_threadpool(openai_v1_models.list_models)
            catalog_pending = isinstance(result, dict) and result.get("model_catalog") == {"state": "partial"}
            if catalog_pending and result.get("data") == []:
                return pending_response()
            if is_external(request):
                result = await run_in_threadpool(project_public_models, result)
                from services.image_thread import PROTOCOL
                from services.image_task_service import image_task_service
                return {**result, "service_capabilities": {"image_thread": PROTOCOL if image_task_service.admission is not None else None}}
            # Preserve the private model-discovery contract. Public/company
            # callers receive this capability on the marked ingress only.
            return result
        except PublicChatContractError as exc:
            if catalog_pending and exc.code == "MODEL_DISCOVERY_UNAVAILABLE":
                return pending_response()
            raise HTTPException(status_code=502, detail={"code": exc.code}) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail={"error": "model discovery unavailable" if is_external(request) else str(exc)}) from exc

    @router.post("/v1/images/generations")
    async def generate_images(
            body: ImageGenerationRequest,
            request: Request,
            authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        payload = _compatibility_payload(body)
        raw = await request.json()
        # This compatibility endpoint has no thread contract. Reject rather
        # than silently ignore thread fields; keep ordinary legacy hashes.
        thread_fields = {k: raw[k] for k in ("image_thread_id", "edit_source_task_id", "edit_source_index") if k in raw}
        validate_external_input(request, {**payload, **thread_fields}, synchronous=True)
        _require_selected_compatibility_admission(request, payload)
        require_image_policy(identity, payload.get("model"))
        payload["base_url"] = resolve_image_base_url(request)
        call = LoggedCall(identity, "/v1/images/generations", body.model, "文生图", request_text=body.prompt)
        await filter_or_log(call, body.prompt)
        if is_external(request):
            return await synchronous_external_task({**identity, "_trusted_source": trusted_source(identity, request)}, payload, edit=False)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, payload, request, "openai_v1_image_generations", operation="image")
        return client_sync_result(await call.run(openai_v1_image_generations.handle, payload), request)

    @router.post("/v1/images/edits")
    async def edit_images(
            request: Request,
            authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        payload, image_sources, mask_sources = await parse_image_edit_request(request)
        validate_external_input(request, payload, synchronous=True)
        _require_selected_compatibility_admission(request, payload)
        require_image_policy(identity, payload.get("model"))
        prompt = str(payload["prompt"])
        model = str(payload["model"])
        call = LoggedCall(identity, "/v1/images/edits", model, "图生图", request_text=prompt)
        await filter_or_log(call, prompt)
        payload["images"] = await read_image_sources(image_sources)
        if mask_sources:
            payload["mask"] = await read_image_sources(mask_sources)
        payload["base_url"] = resolve_image_base_url(request)
        if is_external(request):
            return await synchronous_external_task({**identity, "_trusted_source": trusted_source(identity, request)}, payload, edit=True)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, payload, request, "openai_v1_image_edit", operation="image")
        return client_sync_result(await call.run(openai_v1_image_edit.handle, payload), request)

    @router.post("/v1/chat/completions")
    async def create_chat_completion(body: ChatCompletionRequest, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        payload = _compatibility_payload(body)
        _require_selected_compatibility_admission(request, payload)
        if is_image_chat_request(payload):
            require_image_policy(identity, payload.get("model"))
        else:
            require_chat_text_policy(identity, endpoint="/v1/chat/completions", model=payload.get("model"))
        model = str(payload.get("model") or "auto")
        request_preview = request_text(payload.get("prompt"), payload.get("messages"))
        call = LoggedCall(
            identity,
            "/v1/chat/completions",
            model,
            "文本生成",
            request_text=request_preview,
            request_shape=request_shape(payload.get("messages")),
        )
        await filter_or_log(call, request_preview)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, payload, request, "openai_v1_chat_complete", operation="image" if is_image_chat_request(payload) else "text")
        return await call.run(openai_v1_chat_complete.handle, payload)

    @router.post("/v1/responses")
    async def create_response(body: ResponseCreateRequest, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        payload = _compatibility_payload(body)
        _require_selected_compatibility_admission(request, payload)
        if has_response_image_generation_tool(payload):
            require_image_policy(identity, payload.get("model"))
        else:
            require_chat_text_policy(identity, endpoint="/v1/responses", model=payload.get("model"))
        model = str(payload.get("model") or "auto")
        request_preview = request_text(payload.get("input"), payload.get("instructions"))
        call = LoggedCall(
            identity,
            "/v1/responses",
            model,
            "Responses",
            request_text=request_preview,
            request_shape=request_shape(payload.get("input")),
        )
        await filter_or_log(call, request_preview)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, payload, request, "openai_v1_response", operation="image" if has_response_image_generation_tool(payload) else "text")
        return await call.run(openai_v1_response.handle, payload)

    @router.post("/api/conversation-bindings/archive")
    async def archive_bound_conversation(body: ConversationArchiveRequest,
            authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        payload = body.model_dump()

        def require_legacy_conversation():
            from services.work_lifecycle import _same_conversation
            with text_task_service.store.connect() as db:
                if any(receipt.get("_product_work_key") and _same_conversation(receipt, payload)
                       for _, _, _, receipt in text_task_service.store.receipts(db)):
                    raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")

        def archive_legacy_conversation():
            from services.product_work import locking_product_conversations
            from services.request_context import guarding_archive
            # Use physical identity, not the caller's client-session alias.
            # Product attachment cannot commit halfway through this archive.
            archive_read_owner = "direct-archive:" + hashlib.sha256(json.dumps({
                "provider_account_identity": payload["provider_account_identity"],
                "provider_binding_id": payload["provider_binding_id"],
                "conversation_id": payload["conversation_id"],
                "parent_message_id": payload["parent_message_id"],
                "archived": True,
            }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            with locking_product_conversations([payload], budget_seconds=ARCHIVE_OPERATION_BUDGET_SECONDS):
                require_legacy_conversation()
                with guarding_archive(require_legacy_conversation, read_owner=archive_read_owner):
                    return conversation_binding_service.archive(payload)

        try:
            return await run_in_threadpool(archive_legacy_conversation)
        except WorkLifecycleError as exc:
            raise HTTPException(status_code=exc.status, detail={"code": exc.code}) from exc
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail={"code": "CONVERSATION_ARCHIVE_UNCONFIRMED"}) from exc

    @router.get("/api/conversation-bindings/text")
    async def read_bound_text(
            provider_binding_id: str, provider_account_identity: str,
            client_conversation_id: str, conversation_id: str, parent_message_id: str,
            authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        # Legacy direct cursors have no persisted caller ownership. Only the
        # existing trusted Content/admin path may use them; ordinary callers
        # read their owner-scoped durable text-request receipt below.
        if identity.get("role") != "admin":
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        try:
            return await run_in_threadpool(conversation_binding_service.read_text, {
                "provider_binding_id": provider_binding_id,
                "provider_account_identity": provider_account_identity,
                "client_conversation_id": client_conversation_id,
                "conversation_id": conversation_id,
                "parent_message_id": parent_message_id,
            })
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail={"code": "CONVERSATION_READ_UNAVAILABLE"}) from exc

    @router.get("/api/conversation-bindings/text-requests/{request_id}")
    async def read_bound_text_request(request_id: str, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        # Ordinary polling must share the background reader's admission. A
        # paced original keeps its FIFO ticket without claiming a read early.
        # Unlike explicit recovery, this never reopens an ended attempt.
        try:
            return await run_in_threadpool(
                text_task_service.recover, str(identity.get("id") or "anonymous"), request_id,
            )
        except TextRecoveryLeaseBusy as exc:
            raise HTTPException(status_code=503, detail={
                "code": "TEXT_RECOVERY_LEASE_BUSY", "retryable": True,
                "lease_acquired": False, "upstream_read_started": False,
            }) from exc

    @router.get("/api/conversation-bindings/text-requests/{request_id}/snapshot")
    async def snapshot_bound_text_request(request_id: str, request: Request, response: Response,
                                          authorization: str | None = Header(default=None),
                                          include_cancel_unsent_context: bool = False):
        identity = require_identity(authorization, request=request)
        response.headers["Cache-Control"] = "private, no-store"
        include_manual = (identity.get("role") == "admin"
                          and trusted_source(identity, request) == "internal:listing"
                          and getattr(request.state, "company_identity", None) is None
                          and not is_external(request))
        options = {"include_manual_result": include_manual}
        if include_manual and identity.get("id") and include_cancel_unsent_context:
            require_chat_text_policy(identity)
            options["include_cancel_unsent_context"] = True
        try:
            result = await run_in_threadpool(text_task_service.read_snapshot,
                                             str(identity.get("id") or "anonymous"), request_id, **options)
        except OrdinaryInputReadUnavailable:
            raise HTTPException(503, detail={"code": "CONVERSATION_READ_UNAVAILABLE"}) from None
        if (include_manual and result.get("status") == "failed"
                and result.get("error_code") == "MODEL_NOT_FOUND"
                and result.get("upstream_outcome") == "rejected"
                and not result.get("content")
                and result.get("provider_binding_id")
                and result.get("provider_account_identity")
                and result.get("model")):
            from services.account_service import account_service
            from services.model_service import model_catalog_service

            account_reason = await run_in_threadpool(
                account_service.inspect_bound_text_model_account,
                result["provider_binding_id"], result["provider_account_identity"], result["model"])
            if account_reason != "ready":
                result["bound_model_eligibility"] = {
                    "state": "blocked", "reason": account_reason, "observed_at": None,
                }
            else:
                catalog_reason, observed_at, route = await run_in_threadpool(
                    model_catalog_service.inspect_prepared_bound_model,
                    result["provider_account_identity"], result["model"])
                result["bound_model_eligibility"] = {
                    "state": "eligible" if route is not None else
                             "blocked" if catalog_reason == "model_not_listed" else "unknown",
                    "reason": catalog_reason, "observed_at": observed_at,
                }
        return result

    @router.post("/api/conversation-bindings/text-requests/{request_id}/recovery-control")
    async def control_bound_text_recovery(request_id: str, body: RecoveryControlRequest, response: Response,
                                          authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        response.headers["Cache-Control"] = "private, no-store"
        return await update_recovery_control(text_task_service, "text", str(identity.get("id") or "anonymous"),
                                             request_id, body)

    @router.post("/api/conversation-bindings/text-requests/{request_id}/send-hold")
    async def control_bound_text_send_hold(request_id: str, body: SendHoldRequest, response: Response,
                                           authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        response.headers["Cache-Control"] = "private, no-store"
        return await update_send_hold(text_task_service, str(identity.get("id") or "anonymous"), request_id, body)

    @router.post("/api/conversation-bindings/text-requests/{request_id}/recover")
    async def recover_bound_text_request(
        request_id: str,
        body: TextRequestRecoveryRequest,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        try:
            return await run_in_threadpool(
                text_task_service.recover,
                str(identity.get("id") or "anonymous"),
                request_id,
                body.allow_unrecoverable_retry,
                explicit_ended_recheck=True,
            )
        except TextRecoveryLeaseBusy as exc:
            raise HTTPException(status_code=503, detail={
                "code": "TEXT_RECOVERY_LEASE_BUSY", "retryable": True,
                "lease_acquired": False, "upstream_read_started": False,
            }) from exc

    @router.post("/api/conversation-bindings/text-requests/{request_id}/manual-recover")
    async def recover_manual_bound_text_request(
        request_id: str,
        body: ManualTextRecoveryRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization, request=request)
        # The durable lookup below is owner-scoped.  The caller may only state
        # the bound account identity and optional exact source guards; it can
        # never select a Provider conversation, content, or retry input.
        if (identity.get("role") != "admin" or trusted_source(identity, request) != "internal:listing"
                or getattr(request.state, "company_identity", None) is not None or is_external(request)):
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        try:
            return await run_in_threadpool(
                text_task_service.recover_manual_followup,
                str(identity.get("id") or "anonymous"), request_id,
                provider_binding_id=body.provider_binding_id,
                provider_account_identity=body.provider_account_identity,
                client_conversation_id=body.client_conversation_id,
                source_request_message_id=body.source_request_message_id or "",
                source_message_id=body.source_message_id or "",
            )
        except UpstreamHTTPError as exc:
            if exc.status_code == 429:
                retry_after = getattr(exc, "retry_after", None)
                headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
                raise HTTPException(status_code=429, detail={"code": "RECOVERY_RATE_LIMITED"},
                                    headers=headers) from None
            raise HTTPException(status_code=503, detail={"code": "CONVERSATION_READ_UNAVAILABLE"}) from None
        except ManualTextFollowupReadDeferred as exc:
            raise HTTPException(status_code=409, headers={"Retry-After": str(exc.retry_after_seconds)}, detail={
                "code": exc.code,
                "request_id": exc.request_id,
                "adopted": False,
                "retryable": True,
                "next_poll_at": exc.next_poll_at,
                "recovery_retry_after_seconds": exc.retry_after_seconds,
            }) from None
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/codex-fallback")
    async def fallback_bound_text_request(
        request_id: str,
        body: CodexTextFallbackRequest,
        request: Request,
        response: Response,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(
                text_task_service.submit_codex_fallback,
                str(identity.get("id") or "anonymous"),
                request_id,
                body.client_request_id,
                body.model,
                body.account_ref,
                body.reasoning_effort,
                source=trusted_source(identity, request),
            )
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(status_code=exc.status, detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-requests/{request_id}/codex-fallback-options")
    async def codex_fallback_options(request_id: str, response: Response,
                                     authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.codex_fallback_options,
                                           str(identity.get("id") or "anonymous"), request_id)
        except ConversationBindingError as exc:
            status = 404 if exc.code == "CODEX_FALLBACK_ORIGINAL_NOT_FOUND" else 409
            raise HTTPException(status_code=status, detail={"code": "TASK_NOT_FOUND" if status == 404 else exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(status_code=exc.status, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/codex-continue")
    async def continue_codex_fallback_request(
        request_id: str,
        body: CodexTextContinueRequest,
        request: Request,
        response: Response,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(
                text_task_service.submit_codex_continue,
                str(identity.get("id") or "anonymous"),
                request_id,
                body.client_request_id,
                body.messages,
                body.step_ref,
                source=trusted_source(identity, request),
            )
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(status_code=exc.status, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/codex-rejected-retry")
    async def retry_rejected_codex_fallback_request(
        request_id: str,
        body: CodexRejectedRetryRequest,
        request: Request,
        response: Response,
        authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(
                text_task_service.submit_codex_rejected_retry,
                str(identity.get("id") or "anonymous"),
                request_id,
                body.client_request_id,
                source=trusted_source(identity, request),
            )
        except ConversationBindingError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code}) from None
        except WorkLifecycleError as exc:
            raise HTTPException(status_code=exc.status, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/resume-unsent-successor")
    async def resume_unsent_bound_successor(request_id: str, body: ConversationBindingTextRequest,
                                            authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(501, detail={"code": "SERVICE_OPERATION_UNAVAILABLE"})
        require_chat_text_policy(identity)
        try:
            owner = str(identity.get("id") or "anonymous")
            payload = body.model_dump(mode="python", exclude_unset=True)
            # Incomplete children must already exist and pass the service's
            # strict known-unsent proof. Only no-final families can admit an
            # absent ID and therefore need a new-input review here.
            if (payload.get("continue_after_incomplete") is not True
                    and payload.get("derived_input") in ({"kind": "attributes_required_only_v4"}, {"kind": "combined_copy_compact_v1"})):
                if payload.get("client_request_id") != request_id or text_task_service.admission is None:
                    raise ConversationBindingError("original successor envelope required", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
                existing = await run_in_threadpool(text_task_service.validate_submission, owner, payload)
                if existing is None:
                    review_payload = await run_in_threadpool(text_task_service.submission_input, owner, payload)
                    preview = request_text(review_payload.get("messages"))
                    await filter_or_log(LoggedCall(identity,
                        "/api/conversation-bindings/text-requests/resume-unsent-successor",
                        str(review_payload.get("model") or "auto"), "绑定会话文本", request_text=preview), preview)
            return await run_in_threadpool(text_task_service.resume_unsent_successor,
                owner, request_id, payload)
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code, "error": str(exc)}) from exc

    @router.post("/api/conversation-bindings/text-requests/{request_id}/resume-missing-successor")
    async def resume_missing_bound_successor(request_id: str, body: MissingSuccessorResumeRequest,
                                             response: Response,
                                             authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(501, detail={"code": "SERVICE_OPERATION_UNAVAILABLE"})
        require_chat_text_policy(identity)
        response.headers["Cache-Control"] = "private, no-store"
        if body.client_request_id != request_id:
            raise HTTPException(409, detail={"code": "CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE"})
        try:
            return await run_in_threadpool(text_task_service.resume_missing_successor,
                str(identity.get("id") or "anonymous"), request_id, body.model_dump(mode="python"))
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from exc

    def workbench_input_identity(request, authorization):
        identity = require_identity(authorization, request=request)
        source = trusted_source(identity, request)
        if (identity.get("role") != "admin" or source != "internal:listing"
                or getattr(request.state, "company_identity", None) or is_external(request)):
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        require_chat_text_policy(identity)
        return identity, source

    from api.listing_programs import install_listing_routes
    install_listing_routes(router, text_task_service, workbench_input_identity)

    @router.post("/api/conversation-bindings/text-requests/{request_id}/cancel-unsent")
    async def cancel_unsent_text(request_id: str, body: OrdinaryUnsentCancellationRequest, request: Request,
                                 response: Response, authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        if getattr(request.state, "company_identity", None) is not None or not identity.get("id"):
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.cancel_ordinary_unsent,
                str(identity["id"]), request_id, source=source, **body.model_dump())
        except OrdinaryInputReadUnavailable:
            raise HTTPException(503, detail={"code": "CONVERSATION_READ_UNAVAILABLE"}) from None
        except ConversationBindingError as exc:
            raise HTTPException(404 if exc.code == "TASK_NOT_FOUND" else 409, detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-requests/{request_id}/retained-input")
    async def read_workbench_retained_input(request_id: str, request: Request, response: Response,
                                           authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.read_retained_input,
                str(identity.get("id") or "anonymous"), request_id, source=source)
        except ConversationBindingError as exc:
            raise HTTPException(404 if exc.code == "CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND" else 409,
                                detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/eligibility-watch")
    async def register_eligibility_watch(request_id: str, body: EligibilityWatchRequest,
                                         request: Request, response: Response,
                                         authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.eligibility_watch.register,
                str(identity.get("id") or "anonymous"), request_id,
                body.model_dump(mode="python"), source=source)
        except ConversationBindingError as exc:
            raise HTTPException(404 if exc.code == "CHAT_ELIGIBILITY_WATCH_NOT_FOUND" else 409,
                                detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-requests/{request_id}/account-successor")
    async def read_account_successor(request_id: str, request: Request, response: Response,
                                     authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.read_account_successor,
                str(identity.get("id") or "anonymous"), request_id, source=source)
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/account-successor")
    async def submit_account_successor(request_id: str, body: AccountSuccessorRequest,
                                       request: Request, response: Response,
                                       authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.submit_account_successor,
                str(identity.get("id") or "anonymous"), request_id,
                body.model_dump(mode="python"), source=source)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-requests/{request_id}/account-handoff")
    async def read_account_handoff(request_id: str, request: Request, response: Response,
                                   authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(text_task_service.read_account_handoff,
                str(identity.get("id") or "anonymous"), request_id, source=source)
        except ConversationBindingError as exc:
            status = 503 if exc.code == "CHAT_SUPERSEDE_READ_UNAVAILABLE" else 409
            raise HTTPException(status, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/account-handoff")
    async def submit_account_handoff(request_id: str, body: AccountHandoffRequest,
                                     request: Request, response: Response,
                                     authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            owner = str(identity.get("id") or "anonymous")
            payload = body.model_dump(mode="python", exclude_none=True)
            checked = {}
            if body.mode == "queued_unsent":
                model, checked["filtered_messages"] = await run_in_threadpool(
                    text_task_service.queued_handoff_messages, owner, request_id, payload, source=source)
            else:
                original = await run_in_threadpool(text_task_service.read_account_handoff,
                                                   owner, request_id, source=source, for_submission=True)
                model = original["model"]
            preview = request_text(checked.get("filtered_messages", body.messages))
            await filter_or_log(LoggedCall(identity,
                "/api/conversation-bindings/text-requests/account-handoff", model,
                "绑定会话文本", request_text=preview), preview)
            return await run_in_threadpool(text_task_service.submit_account_handoff,
                owner, request_id, payload, source=source, **checked)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            status = 503 if exc.code == "CHAT_SUPERSEDE_READ_UNAVAILABLE" else 409
            raise HTTPException(status, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/derived-successor")
    async def submit_workbench_derived_successor(request_id: str, body: WorkbenchDerivedSuccessorRequest,
                                                request: Request, response: Response,
                                                authorization: str | None = Header(default=None)):
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        owner = str(identity.get("id") or "anonymous")
        payload = body.model_dump(mode="python", exclude_none=True)
        try:
            existing = await run_in_threadpool(text_task_service.validate_workbench_derived_input,
                owner, request_id, payload, source=source)
            if existing is not None:
                return existing
            if body.mode != "invalid_image_input":
                preview = request_text(payload["messages"])
                await filter_or_log(LoggedCall(identity,
                    "/api/conversation-bindings/text-requests/derived-successor", payload["model"],
                    "绑定会话文本", request_text=preview), preview)
            # Submission repeats original/child checks after optional review.
            return await run_in_threadpool(text_task_service.submit_workbench_derived_input,
                owner, request_id, payload, source=source)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(404 if exc.code == "CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND" else 409,
                                detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/derived-successor/acceptance")
    async def observe_workbench_derived_successor_acceptance(
            request_id: str, body: WorkbenchDerivedSuccessorRequest,
            request: Request, response: Response,
            authorization: str | None = Header(default=None)):
        """Read one advanced or incomplete successor's durable acceptance without submitting it."""
        identity, source = workbench_input_identity(request, authorization)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            # Do not filter/log business content here.  This reconciliation is
            # a strictly local observation and must not itself become a send.
            return await run_in_threadpool(
                text_task_service.observe_workbench_derived_acceptance,
                str(identity.get("id") or "anonymous"), request_id,
                body.model_dump(mode="python", exclude_none=True), source=source,
            )
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(404 if exc.code == "CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND" else 409,
                                detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/reconcile-queued-successor")
    async def reconcile_queued_bound_successor(request_id: str, body: ReconcileQueuedSuccessorRequest,
                                               request: Request, response: Response,
                                               authorization: str | None = Header(default=None)):
        identity = require_identity(authorization, request=request)
        source = trusted_source(identity, request)
        if identity.get("role") != "admin" or source != "internal:listing":
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        if body.client_request_id != request_id:
            raise HTTPException(409, detail={"code": "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"})
        try:
            cursor = body.model_dump(mode="python", include={
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "parent_message_id",
            })
            return await run_in_threadpool(
                text_task_service.reconcile_queued_successor,
                str(identity.get("id") or "anonymous"), request_id, body.original_request_id, cursor,
                source=source, dry_run=body.dry_run, continue_after_no_final=body.continue_after_no_final,
                reconcile_attempt_step=body.reconcile_attempt_step,
                accepted_request_id=body.accepted_request_id, accepted_content_sha256=body.accepted_content_sha256,
            )
        except sqlite3.OperationalError as exc:
            if not body.accepted_request_id or not sqlite_writer_busy(exc):
                raise
            raise HTTPException(503, detail={"code": "CHAT_SUPERSEDE_READ_UNAVAILABLE"}) from None
        except ConversationBindingError as exc:
            if body.accepted_request_id and exc.code == "CHAT_SUPERSEDE_READ_UNAVAILABLE":
                raise HTTPException(503, detail={"code": exc.code}) from None
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-requests/{request_id}/original-intake")
    async def read_original_procurement(request_id: str, request: Request, response: Response,
                                         authorization: str | None = Header(default=None)):
        identity, _ = workbench_input_identity(request, authorization)
        if not identity.get("id") or getattr(request.state, "company_identity", None) is not None:
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        proof = await run_in_threadpool(text_task_service.read_original_procurement, str(identity["id"]), request_id)
        if not proof:
            raise HTTPException(404, detail={"code": "PROCUREMENT_ORIGINAL_UNPROVEN"})
        return proof

    @router.post("/api/conversation-bindings/text-sequences/procurement")
    async def register_procurement_series(body: ProcurementSeriesRequest, request: Request, response: Response,
                                           authorization: str | None = Header(default=None)):
        from services.listing_sequence import preview
        identity, source = workbench_input_identity(request, authorization)
        if not identity.get("id"):
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        owner = str(identity["id"])
        response.headers["Cache-Control"] = "private, no-store"
        turns = []
        for item in body.turns:
            payload = item.model_dump(mode="python")
            if item.supersedes_request_id is None:
                payload.pop("supersedes_request_id", None)
            turns.append(payload)
        try:
            # Authorize every immutable message before accepting any of them.
            # A replay of a committed sequence is a receipt read only.
            existing = await run_in_threadpool(preview, text_task_service, owner, turns, source)
            if existing is not None and body.prepare_only:
                raise WorkLifecycleError("PROCUREMENT_SERIES_CONFLICT")
            if existing is not None:
                return existing
            for turn in turns:
                text = request_text(turn["messages"])
                await filter_or_log(LoggedCall(identity, "/api/conversation-bindings/text-sequences/procurement",
                                               turn["model"], "采购图片分批分析", request_text=text), text)
            if body.prepare_only:
                from services.listing_sequence import prepare
                return await run_in_threadpool(prepare, text_task_service, owner, turns, source)
            return await run_in_threadpool(text_task_service.submit_procurement_series, owner, turns, source=source)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.get("/api/conversation-bindings/text-sequences/procurement/{request_id}/prepared")
    async def prepared_procurement_series(request_id: str, request: Request, response: Response,
                                          authorization: str | None = Header(default=None)):
        from services.listing_sequence import pending
        identity, _ = workbench_input_identity(request, authorization)
        if not identity.get("id"):
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(pending, text_task_service, str(identity["id"]), request_id)
        except WorkLifecycleError:
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"}) from None

    @router.post("/api/conversation-bindings/text-sequences/procurement/activate")
    async def start_procurement_series(body: ProcurementSeriesActivation, request: Request, response: Response,
                                       authorization: str | None = Header(default=None)):
        from services.listing_sequence import activate
        identity, source = workbench_input_identity(request, authorization)
        if not identity.get("id"):
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return await run_in_threadpool(activate, text_task_service, str(identity["id"]),
                                            body.model_dump(mode="python"), source)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text-requests/{request_id}/admit-original")
    async def admit_original_procurement(request_id: str, body: OriginalProcurementRequest, request: Request,
                                         response: Response, authorization: str | None = Header(default=None)):
        from services.original_procurement import validate_original
        identity, source = workbench_input_identity(request, authorization)
        if not identity.get("id") or getattr(request.state, "company_identity", None) is not None:
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        # Preserve the ordinary POST's canonical input and idempotency hash.
        payload = body.turn.model_dump(mode="python")
        if body.turn.supersedes_request_id is None:
            payload.pop("supersedes_request_id", None)
        try:
            validate_original(payload, request_id, body.previous_request_id, source)
            await run_in_threadpool(check_request, request_text(payload["messages"]), local_only=True)
            return await run_in_threadpool(text_task_service.admit_original_procurement, str(identity["id"]),
                                           payload, source=source, previous_id=body.previous_request_id,
                                           prepared_at_ms=body.prepared_at_ms)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code}) from None

    @router.post("/api/conversation-bindings/text")
    async def continue_bound_text(
            body: ConversationBindingTextRequest,
            request: Request,
            authorization: str | None = Header(default=None),
    ):
        identity = require_identity(authorization)
        if identity.get("role") != "admin":
            raise HTTPException(501, detail={"code": "SERVICE_OPERATION_UNAVAILABLE",
                "error": "ordinary-client bound conversation submission is not supported; use the supported Chat API"})
        require_chat_text_policy(identity)
        owner = str(identity.get("id") or "anonymous")
        reference_request = body.supersedes_request_id is not None or body.retry_unsent_request_id is not None
        payload = body.model_dump(mode="python", exclude_unset=reference_request)
        # Preserve hashes of every pre-existing ordinary submission.
        if body.supersedes_request_id is None:
            payload.pop("supersedes_request_id", None)
        if body.retry_unsent_request_id is None:
            payload.pop("retry_unsent_request_id", None)
        try:
            if body.product_work is not None:
                product_identity(identity, request)
                if text_task_service.admission is None:
                    raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
            if body.supersedes_request_id is not None and not body.client_request_id:
                raise ConversationBindingError("explicit successor request identity is required",
                                               code="CHAT_SUPERSEDE_INVALID")
            if body.retry_unsent_request_id is not None and not body.client_request_id:
                raise ConversationBindingError("unsent retry request identity is required",
                                               code="CHAT_UNSENT_RETRY_INVALID")
            if body.client_request_id:
                # Reject a durable id/body conflict before the optional AI
                # review can make an external request. submit repeats the same
                # check transactionally after review to close the race.
                existing = await run_in_threadpool(
                    text_task_service.validate_submission, owner, payload,
                    source=trusted_source(identity, request),
                )
                if existing is not None:
                    if existing.get("status") == "not_started":
                        return await run_in_threadpool(
                            text_task_service.submit, owner, payload, source=trusted_source(identity, request),
                        )
                    return existing
            review_payload = (await run_in_threadpool(text_task_service.submission_input, owner, payload)
                              if reference_request else payload)
            request_preview = request_text(review_payload.get("messages"))
            await filter_or_log(
                LoggedCall(
                    identity,
                    "/api/conversation-bindings/text",
                    str(review_payload.get("model") or "auto"),
                    "绑定会话文本",
                    request_text=request_preview,
                ),
                request_preview,
            )
            if body.client_request_id:
                return await run_in_threadpool(text_task_service.submit, owner, payload, source=trusted_source(identity, request))
            if text_task_service.admission is not None:
                import uuid
                payload["client_request_id"] = request.headers.get("x-client-request-id") or uuid.uuid4().hex
                return await run_in_threadpool(text_task_service.submit, owner, payload, source=trusted_source(identity, request))
            return await run_in_threadpool(conversation_binding_service.complete_text, payload)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        except ConversationBindingError as exc:
            detail = {"code": exc.code, "error": str(exc)}
            for key in (
                "provider_binding_id",
                "provider_account_identity",
                "conversation_id",
                "parent_message_id",
            ):
                value = str(getattr(exc, key, "") or "").strip()
                if value:
                    detail[key] = value
            detail["binding_status"] = (
                "unknown" if exc.code == "CONVERSATION_OUTCOME_UNKNOWN" else "unavailable"
            )
            raise HTTPException(
                status_code=409,
                detail=detail,
            ) from exc

    @router.post("/v1/messages")
    async def create_message(
            body: AnthropicMessageRequest,
            request: Request,
            authorization: str | None = Header(default=None),
            x_api_key: str | None = Header(default=None, alias="x-api-key"),
            anthropic_version: str | None = Header(default=None, alias="anthropic-version"),
    ):
        identity = require_identity(authorization or (f"Bearer {x_api_key}" if x_api_key else None))
        require_chat_text_policy(identity)
        payload = _compatibility_payload(body)
        _require_selected_compatibility_admission(request, payload)
        model = str(payload.get("model") or "auto")
        request_preview = request_text(payload.get("system"), payload.get("messages"), payload.get("tools"))
        call = LoggedCall(identity, "/v1/messages", model, "Messages", request_text=request_preview)
        await filter_or_log(call, request_preview)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, payload, request, "anthropic_v1_messages", operation="text")
        return await call.run(anthropic_v1_messages.handle, payload, sse="anthropic")

    @router.post("/v1/search")
    async def search(body: SearchRequest, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        require_chat_text_policy(identity)
        payload = _compatibility_payload(body)
        _require_selected_compatibility_admission(request, payload)
        call = LoggedCall(identity, "/v1/search", openai_search.MODEL, "搜索", request_text=body.prompt)
        await filter_or_log(call, body.prompt)
        if text_task_service.admission is not None:
            from services.durable_forward import respond
            return await respond(identity, {**payload, "model": openai_search.MODEL}, request, "openai_search")
        return await call.run(openai_search.handle, payload)

    @router.get("/v1/editable-file-tasks")
    async def list_editable_file_tasks(ids: str = "", authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        task_ids = [item.strip() for item in ids.split(",") if item.strip()]
        return await run_in_threadpool(editable_file_task_service.list_tasks, identity, task_ids)

    @router.get("/files/{file_path:path}")
    async def download_editable_file(file_path: str):
        try:
            path = await run_in_threadpool(editable_file_task_service.public_file_path, file_path)
        except Exception as exc:
            raise HTTPException(status_code=404, detail={"error": "file not found"}) from exc
        return FileResponse(path, filename=path.name)

    async def submit_file_task(handler, identity, request, body):
        try:
            return await run_in_threadpool(
                handler, {**identity, "_trusted_source": trusted_source(identity, request)},
                client_task_id=body.client_task_id or "", prompt=body.prompt,
                base64_images=body.base64_images, base_url=resolve_image_base_url(request),
            )
        except ConversationBindingError as exc:
            raise HTTPException(409, detail={"code": exc.code, "task_id": body.client_task_id}) from None

    @router.post("/v1/ppt/generations")
    async def create_ppt_task(body: EditableFileTaskRequest, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        require_chat_text_policy(identity)
        await filter_or_log(LoggedCall(identity, "/v1/ppt/generations", "gpt-5-5-thinking", "PPT生成任务", request_text=body.prompt), body.prompt)
        return await submit_file_task(editable_file_task_service.submit_ppt, identity, request, body)

    @router.post("/v1/psd/generations")
    async def create_psd_task(body: EditableFileTaskRequest, request: Request, authorization: str | None = Header(default=None)):
        identity = require_identity(authorization)
        require_chat_text_policy(identity)
        await filter_or_log(LoggedCall(identity, "/v1/psd/generations", "gpt-5-5-thinking", "PSD生成任务", request_text=body.prompt), body.prompt)
        return await submit_file_task(editable_file_task_service.submit_psd, identity, request, body)

    return router
