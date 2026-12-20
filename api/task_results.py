"""Owner-scoped, durable-only result receipts for Provider tasks.

This boundary intentionally reads one TaskStore receipt. It must remain
separate from the legacy task read APIs: those APIs may resume observation or
derive work state, whereas this endpoint is a pure post-send result read.
"""
from __future__ import annotations

import math
import re
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from api.external_images import client_task, is_external, task_image_links
from api.key_policy import require_chat_text_policy, require_codex_endpoint, require_image_policy
from api.support import require_identity
from services.conversation_binding_service import COMPLETED_SUCCESSOR_EVIDENCE_FIELD
from services.image_task_service import _public_task, image_task_service
from services.public_chat_service import project_public_chat_receipt
from services.text_task_service import TextTaskService, text_task_service

_REQUEST_ID = re.compile(r"(?!\.{1,2}\Z)[A-Za-z0-9_.:-]{1,200}\Z")


def _owner(identity: dict[str, object]) -> str:
    owner = str(identity.get("id") or "").strip()
    if not owner:
        raise HTTPException(401, detail={"code": "KEY_IDENTITY_INVALID"})
    return owner


def _receipt(kind: str, owner: str, request_id: str) -> dict | None:
    # Deliberately bypass service.read/list_tasks/recovery paths. A SQLite read
    # is the only task operation this endpoint is permitted to perform.
    service = text_task_service if kind == "text" else image_task_service
    with service.store.connect() as db:
        return service.store.read_receipt(db, kind, owner, request_id)


def _status(kind: str, receipt: dict) -> str:
    value = receipt.get("status")
    status = value if isinstance(value, str) and value else "unknown"
    # RESULT_UNRECOVERABLE deliberately ends automatic reads, but its durable
    # upstream fact remains unknown. It is not evidence of a failed original.
    if receipt.get("upstream_outcome") == "unknown" and (
        (kind == "text" and status == "failed")
        or (kind == "image" and status == "error")
    ):
        return "unknown"
    if kind == "image":
        # Existing image callers retain an original-result error as UNKNOWN,
        # rather than as a terminal failure, until that conversation outcome
        # is independently resolved. A recovery pause changes neither fact.
        if status == "error" and receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN":
            return "unknown"
        status = {"success": "succeeded", "error": "failed"}.get(status, status)
    return status if status in {"not_started", "queued", "running", "succeeded", "failed", "unknown"} else "unknown"


def _text_projection(receipt: dict) -> tuple[dict, object, bool]:
    # Reuse the existing public receipt projection; never expose the raw
    # durable SQLite row as a compatibility value.
    public = project_public_chat_receipt(TextTaskService._public(receipt))
    # _public intentionally removes private underscore fields before the
    # public contract sees them, so retain only the allowlisted route fact.
    if receipt.get("_route") == "codex":
        public["route"] = "codex"
    content = public.get("content")
    ready = receipt.get("status") == "succeeded" and isinstance(content, str) and bool(content.strip())
    return public, content if ready else None, ready


def _image_projection(receipt: dict, request: Request, *, private_bound: bool) -> tuple[dict, object, bool]:
    # client_task supplies the established external download-URL projection.
    public = client_task(_public_task(receipt), request)
    if not private_bound:
        # Existing public/company reads must never acquire the trusted bound
        # cursor fields retained by private Content/admin snapshots.
        for field in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id",
            "image_session_id", "image_session_parent_id", "upstream_model", "adopted_from_error",
        ):
            public.pop(field, None)
    data = public.get("data")
    # _public_task resolved the complete persisted set before client_task
    # replaced private paths with owner-scoped download URLs.
    ready = public.get("result_stage") == "result_ready" and isinstance(data, list) and bool(data)
    # The ordinary task-result protocol intentionally keeps its inline data.
    # Listing can opt into the same indexed downloads as the public client
    # without duplicating a large original in result and receipt. The caller
    # still needs the original owner's access to fetch any bytes.
    if not is_external(request) and request.headers.get("x-workbench-image-result") == "task-links":
        if ready:
            data = task_image_links(public)
            public["data"] = data
        else:
            public.pop("data", None)
    return public, data if ready else None, ready


def _original_read_stop(receipt: dict, request_id: str) -> bool:
    """Expose one verified ended observation, never permission to retry a generation.

    Older text receipts retained status=unknown after the same no-final stop.
    The public status and compatibility snapshot must stay unchanged. Only the
    bound owner can inspect this fact. The recover command rechecks the lease.
    """
    ended = receipt.get("_attempt_finished_at")
    return (
        receipt.get("request_id") == request_id
        and receipt.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
        and type(ended) in (int, float) and math.isfinite(ended) and ended > 0
        and (receipt.get("status") == "unknown" or
             receipt.get("status") == "failed" and receipt.get("error_code") == "RESULT_UNRECOVERABLE")
        and receipt.get("upstream_outcome") == "unknown" and receipt.get("_submission_started") is True
        and receipt.get("_route", "chat") == "chat" and receipt.get("_operation", "text") == "text"
        and isinstance(receipt.get("_product_work"), dict) and bool(receipt["_product_work"])
        and all(isinstance(receipt.get(key), str) and receipt[key].strip() for key in (
            "request_message_id", "request_parent_message_id", "provider_binding_id",
            "provider_account_identity", "client_conversation_id", "conversation_id"))
        and not any(receipt.get(key) for key in (
            "_executing", "_claim_id", "_recovery_claim_id", "recovery_claim_id", "_turn_reserved",
            "_send_hold", "_recovery_suppressed", "_recovery_paused", "_upstream_terminal",
            "_completion", "_completion_of", "_forward_protocol", "manual_result", "content", "result", "data",
            "_supersedes_request_id", "_retry_unsent_of", "_superseded_by_request_id", "_supersedes_no_final",
            "_supersedes_incomplete", "_same_session_retry_of", "_terminal_empty_correction_of", "_derived_input",
            "_text_account_handoff", "_text_account_successor", "_codex_origin_request_id",
            "_missing_successor_resume", COMPLETED_SUCCESSOR_EVIDENCE_FIELD,
            "supersedes_request_id", "retry_unsent_request_id", "continue_after_no_final", "continue_after_incomplete",
        ))
        and TextTaskService._recovery_due(receipt, text_task_service._now())
    )


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/api/task-results/{kind}/{request_id}")
    async def read_task_result(
        kind: Literal["text", "image"],
        request_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        if not _REQUEST_ID.fullmatch(request_id):
            raise HTTPException(400, detail={"code": "TASK_RESULT_ID_INVALID"})
        identity = require_identity(authorization, request=request)
        private_bound = identity.get("role") == "admin" and not is_external(request)
        if identity.get("role") != "user" and not private_bound:
            raise HTTPException(403, detail={"code": "ORDINARY_KEY_REQUIRED"})
        owner = _owner(identity)
        receipt = await run_in_threadpool(_receipt, kind, owner, request_id)
        if receipt is None:
            raise HTTPException(404, detail={"code": "TASK_RESULT_NOT_FOUND"})

        # Authorize after the owner-scoped lookup so an unprivileged key cannot
        # learn whether a different owner's ID exists. These are pure policy
        # checks and do not contact an upstream or change durable state.
        if kind == "text":
            if receipt.get("_route") == "codex":
                require_codex_endpoint(identity)
            else:
                require_chat_text_policy(identity, endpoint="task-results", model=receipt.get("model"))
            compatibility, result, result_ready = _text_projection(receipt)
            if private_bound:
                # Match the established trusted snapshot projection rather than
                # treating its bound conversation cursor as a public receipt.
                compatibility = TextTaskService._public(receipt)
        else:
            require_image_policy(identity, receipt.get("model"))
            compatibility, result, result_ready = await run_in_threadpool(
                _image_projection, receipt, request, private_bound=private_bound)

        retired_image = None
        if private_bound and kind == "image" and receipt.get("_retired_image_reservation"):
            from services.retired_image_handoff import read_projection
            retired_image = await run_in_threadpool(read_projection, image_task_service.store, owner, receipt)

        return JSONResponse({
            "protocol": "task-result-v1",
            "kind": kind,
            "request_id": request_id,
            "status": _status(kind, receipt),
            "result_ready": result_ready,
            **({"retired_image_successor": retired_image} if retired_image else {}),
            **({"original_read_stop_reason": "ORIGINAL_RESULT_NO_FINAL"}
               if private_bound and kind == "text" and not result_ready and _original_read_stop(receipt, request_id)
               else {}),
            "result": {"content": result} if kind == "text" and result_ready else (
                {"data": result} if kind == "image" and result_ready else None
            ),
            # Temporary explicit compatibility bridge for existing consumers.
            # It is an existing public projection, never the raw receipt.
            "receipt": compatibility,
            # A manual follow-up is deliberately supplementary: original
            # status/result readiness remain the exact persisted original fact.
            "manual_result": TextTaskService._manual_result(receipt) if kind == "text" and private_bound else None,
        }, headers={"Cache-Control": "private, no-store"})

    return router
