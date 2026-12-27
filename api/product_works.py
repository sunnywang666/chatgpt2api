"""Opt-in Workbench product admission over the existing durable receipts."""
import asyncio
from typing import Literal
import re
import time

from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.support import require_identity
from services.request_context import trusted_source
from services.work_lifecycle import WorkLifecycleError
from utils.log import logger


class ProductFairnessInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    organization_id: str = Field(strict=True, min_length=1, max_length=200)
    subject_id: str = Field(strict=True, min_length=1, max_length=200)
    root_workflow_id: str = Field(strict=True, min_length=1, max_length=200)

    @field_validator("organization_id", "subject_id", "root_workflow_id")
    @classmethod
    def stable_identity(cls, value):
        if any(ord(c) < 33 or ord(c) == 127 for c in value):
            raise ValueError("invalid fairness identity")
        return value


class ProductWorkInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    step_ref: str = Field(strict=True, min_length=1, max_length=200)
    fairness: ProductFairnessInput | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("fairness", mode="before")
    @classmethod
    def supplied_fairness(cls, value):
        if value is None:
            raise ValueError("omit fairness when unavailable")
        return value

    @field_validator("product_ref", "step_ref")
    @classmethod
    def stable_ref(cls, value):
        if value != value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError("invalid product reference")
        return value


def product_identity(identity, request):
    from services.product_work import require_product_source
    scoped = {**identity, "_trusted_source": trusted_source(identity, request)}
    require_product_source(scoped)
    return scoped


def get_product_work_service():
    from services.product_work import ProductWorkService
    from services.text_task_service import text_task_service
    from services.image_task_service import image_task_service
    admission = text_task_service.admission
    if admission is None or image_task_service.admission is not admission:
        raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
    service = getattr(admission, "product_work", None)
    if service is None:
        service = ProductWorkService(text_task_service, image_task_service)
        admission.product_work = service
    return service


def _capability_log(entry):
    # Diagnostics must not change a capability response or expose request data.
    try:
        logger.info({"event": "product_work_capability_probe", **entry})
    except Exception:
        pass


def capability_payload(request, authorization, observation=None):
    """Build the capability response outside the event-loop thread.

    The account/settings snapshots behind product_capacity_limit share the
    admission locks with active work.  This endpoint is read-only, but its
    synchronous identity, service lookup, and capacity read can wait on those
    locks, so keep the entire synchronous chain together in the thread pool.
    """
    started = time.monotonic()
    timing = {}
    status = 200
    error_type = None
    try:
        if observation is not None:
            timing["threadpool_wait_ms"] = max(0.0, (started - observation["started"]) * 1000)
        identity_started = time.monotonic()
        try:
            product_identity(require_identity(authorization, request=request), request)
        finally:
            timing["identity_ms"] = max(0.0, (time.monotonic() - identity_started) * 1000)
        service_started = time.monotonic()
        try:
            service = get_product_work_service()
        finally:
            timing["service_lookup_ms"] = max(0.0, (time.monotonic() - service_started) * 1000)
        protocol = {"protocol": "product-work-v1", "shared_capacity_scope": "provider",
                    "capacity_source": "eligible_chat_turn_total", "cross_kind": True,
                    "close_after_archive": True, "adoption": True, "procurement_series": True,
                    "prepared_procurement_series": True}
        admission = getattr(getattr(service, "text", None), "admission", None)
        if getattr(admission, "listing_executor", None) is not None:
            protocol["product_program"] = "wb-ozon-v1"
            protocol["product_program_prefix"] = True
            protocol["product_program_series"] = True
            protocol["product_program_saved_procurement"] = True
            protocol["product_program_prepared_content"] = True
            protocol["product_program_prepared_image"] = True
            protocol["product_program_media_stream"] = True
            defer = getattr(admission, "defer_listing_prefetch", None)
            if callable(defer) and defer() is True:
                protocol["product_program_defer_prefetch"] = True
        if getattr(request, "query_params", {}).get("protocol_only") == "true":
            return protocol
        observed_read = getattr(service, "observe_product_capacity_limit", None)
        capacity = observed_read(timing) if callable(observed_read) else service.product_capacity_limit()
        return {**protocol, "admission_scope": "product",
            # Existing clients require a numeric Chat capacity hint to use pause/resume.
            "product_count_limit": capacity,
            "retained_products_consume_capacity": False,
            "resume": True,
            "cancel_unsent_text_step": True, "admission_control": True}
    except Exception as exc:
        status = exc.status if isinstance(exc, WorkLifecycleError) else (
            exc.status_code if isinstance(exc, HTTPException) else 500)
        error_type = (type(exc).__name__ if isinstance(exc, (WorkLifecycleError, HTTPException))
                      else "CapabilityReadError")
        raise
    finally:
        if observation is not None:
            # This executes in the worker even when the caller has timed out.
            _capability_log({"stage": "completed", "probe_id": observation["probe_id"],
                             "status": status, "error_type": error_type,
                             "duration_ms": max(0.0, (time.monotonic() - observation["started"]) * 1000),
                             **timing})


class AdoptedRecognitionRejection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first_request_id: str = Field(strict=True, min_length=1, max_length=200)
    rejected_request_id: str = Field(strict=True, min_length=1, max_length=200)
    accepted_request_id: str = Field(strict=True, min_length=1, max_length=200)
    accepted_content_sha256: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")


class FailedReviewResume(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(strict=True, min_length=1, max_length=200)
    resumed_at: float = Field(strict=True, gt=0, allow_inf_nan=False)


class FailedCopyResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(strict=True, min_length=1, max_length=200)
    result_sha256: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")
    attributes_request_id: str = Field(strict=True, min_length=1, max_length=200)
    attributes_result_sha256: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")


class CloseProductWork(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    results_saved: Literal[True]
    outcome: Literal["completed", "failed", "cancelled"] = "completed"
    expected_version: int | None = Field(default=None, strict=True, ge=1)
    failed_review_resume: FailedReviewResume | None = None
    failed_copy_result: FailedCopyResult | None = None
    adopted_recognition_rejections: list[AdoptedRecognitionRejection] | None = Field(default=None, max_length=8)

    @field_validator("results_saved", mode="before")
    @classmethod
    def saved_is_boolean(cls, value):
        if value is not True:
            raise ValueError("results_saved=true required")
        return value


class DeliveredProductWork(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    product_ref: str = Field(min_length=1, max_length=200)
    expected_version: int = Field(ge=1)
    fairness: ProductFairnessInput
    state: Literal["completed", "skipped"]
    originals: list[str] = Field(max_length=100)
    skip_reason: Literal["DIRECT_LISTING_MAIN_IMAGE_REVIEW_REPAIR_EXHAUSTED"] | None = None
    review_request_ids: list[str] | None = Field(default=None, max_length=100)


class ResumeProductWork(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    expected_version: int = Field(strict=True, ge=1)


class AdmissionControlProductWork(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    paused: bool = Field(strict=True)
    expected_version: int = Field(strict=True, ge=0)


class CancelUnsentTextStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    request_id: str = Field(strict=True, min_length=1, max_length=200)
    expected_version: int = Field(strict=True, ge=1)

    @field_validator("product_ref", "request_id")
    @classmethod
    def stable_ref(cls, value):
        if value != value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError("invalid product reference")
        return value


class ArchiveRetiredSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    request_id: str = Field(strict=True, min_length=1, max_length=200)
    expected_version: int = Field(strict=True, ge=1)

    @field_validator("product_ref", "request_id")
    @classmethod
    def stable_ref(cls, value):
        if value != value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError("invalid product reference")
        return value


class AdoptMember(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["text", "image"]
    request_id: str = Field(strict=True, min_length=1, max_length=200)
    step_ref: str = Field(strict=True, min_length=1, max_length=200)


class AdoptProductWork(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_ref: str = Field(strict=True, min_length=1, max_length=200)
    members: list[AdoptMember] = Field(min_length=1, max_length=200)


def _retired_text_write(store, db, owner, receipt):
    """Route the saved physical turn back to the caller's original write."""
    from services.listing_program import retired_turn_id
    from services.text_account_handoff import FIELD, QUEUED_MODE, order_link

    original_id = receipt.get("_supersedes_request_id")
    if (not isinstance(original_id, str) or not original_id or receipt.get("_listing_program")
            or (receipt.get(FIELD) or {}).get("mode") != QUEUED_MODE
            or receipt.get("request_id") != retired_turn_id(original_id)):
        return None
    original = store.read_receipt(db, "text", owner, original_id)
    if (original and original.get("status") == "cancelled"
            and original.get("error_code") == "PRODUCT_WORK_STEP_CANCELLED"
            and original.get("_submission_started") is False and original.get("upstream_outcome") == "not_sent"
            and original.get("upstream_unfinished") is False and not original.get("_executing")
            and not original.get("_turn_reserved") and original.get("_product_work") == receipt.get("_product_work")
            and order_link(original, receipt)):
        return original_id
    return None


def _ready_turns(store, identity, owner, source, organization_id, keys, *, include_waiting=False,
                 program_addresses=None):
    from api.task_events import receipt_state
    from services.product_work import current_turn
    ready = []
    with store.connect() as db:
        db.execute("BEGIN")
        if program_addresses is not None:
            # One snapshot prevents a terminal receipt from changing hands
            # between its program notification and the physical-step decision.
            notices, suppress = _program_notices(store, db, owner, source, organization_id, keys, program_addresses)
            keys = [address for address in keys if address not in suppress and address[0] != "program"]
        for kind, request_id in keys:
            try:
                archived = kind in ("archive:text", "archive:image")
                if archived:
                    kind = kind.split(":", 1)[1]
                receipt = current_turn(store, db, owner, source, organization_id, kind, request_id, archived=archived)
                if receipt is None:
                    continue
                state = receipt_state(kind, None, identity, request_id, receipt)
                terminal = (receipt.get("status") in ("success", "succeeded", "failed", "error") and (state["result_ready"] or (
                    state["status"] in ("failed", "error") and receipt.get("upstream_outcome") == "failed"
                    and receipt.get("upstream_unfinished") is False and not state["retrying_unsent"]
                    and not state["recovering_original"])))
                # Waiting is an opt-in hint for this subscription, never a
                # result. An uncertain receipt releases the reader immediately.
                if not terminal and (not include_waiting or archived):
                    continue
                turn = {"kind": kind, "request_id": request_id}
                if terminal:
                    turn["result_ready"] = state["result_ready"]
                else:
                    turn["waiting"] = receipt.get("status") in {"queued", "running"}
                    # The pool advances programs and images itself. For a legacy
                    # text turn the original job must read the handoff offer.
                    # Release just its wait hint, never its binding or its queue.
                    if (kind == "text" and receipt.get("status") == "queued"
                            and not receipt.get("_listing_program")
                            and "bound_account_unavailable" in ((receipt.get("waiting") or {}).get("reasons") or [])):
                        from services.account_exit import covered_by_archive
                        from services.task_store import _send_hold_eligible
                        if _send_hold_eligible(receipt) and covered_by_archive(store, db, receipt, queued_owner=owner):
                            turn["waiting"] = False
                if archived:
                    if not state["result_ready"]:
                        continue
                    turn["archived"] = True
                if kind == "image":
                    # Image jobs have their own physical task ID. The receiver
                    # verifies both IDs against the same persisted write.
                    match = re.fullmatch(r"direct-listing\.content\.image:([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})",
                                         receipt["_product_work"]["step_ref"])
                    if match:
                        turn["write_attempt_id"] = match[1]
                elif not archived and state["result_ready"] and receipt.get("_supersedes_request_id"):
                    original_id = _retired_text_write(store, db, owner, receipt)
                    if original_id:
                        turn["write_attempt_id"] = original_id
                ready.append(turn)
            except (HTTPException, ValueError, TypeError, AttributeError, KeyError, WorkLifecycleError):
                # One malformed legacy receipt cannot suppress other products.
                continue
    return ready if program_addresses is None else (ready, notices)


def _program_notices(store, db, owner, source, organization_id, keys, addresses):
    """Read current program state by the existing product key or receipt key."""
    from services.listing_program import _PROGRAM, program_notice

    parents, physical = set(), {}
    for kind, rid in keys:
        if kind == "program":
            if isinstance(rid, str) and rid.startswith("product_work:"):
                parents.add(rid)
            continue
        original = kind.removeprefix("archive:")
        if original not in ("text", "image"):
            continue
        try:
            row = store.read_receipt(db, original, owner, rid)
        except (ValueError, TypeError, AttributeError, KeyError, WorkLifecycleError):
            row = None
        key = row.get("_product_work_key") if isinstance(row, dict) else addresses.get((original, rid))
        if isinstance(key, str) and key.startswith("product_work:"):
            parents.add(key)
            physical[(kind, rid)] = key
    snapshots = {}
    for key in parents:
        try:
            parent = store.runtime(db, key)
            state = store.runtime(db, _PROGRAM + key)
            members = parent.get("members") if isinstance(parent, dict) else None
            tail = members[-1] if isinstance(members, list) and members else None
            row = (store.read_receipt(db, tail.get("kind"), owner, tail.get("request_id"))
                   if isinstance(tail, dict) and tail.get("kind") in ("text", "image")
                   and isinstance(tail.get("request_id"), str) else None)
            notice = program_notice(parent, state, row, owner, source, organization_id)
        except (ValueError, TypeError, AttributeError, KeyError, WorkLifecycleError):
            notice, tail = None, None
        snapshots[key] = notice
        if notice and tail:
            addresses[(tail["kind"], tail["request_id"])] = key
    suppress = {item for item, key in physical.items() if snapshots.get(key)}
    return snapshots, suppress


async def product_events(request, authorization, service, owner, source, organization_id):
    """Wake the attached product executor. No callback URLs or upstream requests."""
    from api.task_events import _event
    from services.product_work import pending_turn_page

    loop = asyncio.get_running_loop()
    changed = asyncio.Event()
    include_waiting = getattr(request, "query_params", {}).get("include_waiting") == "true"
    include_programs = getattr(request, "query_params", {}).get("include_programs") == "true"
    programs = {}
    program_addresses = {}
    waiting = {}
    pending = {}
    overflow = False

    def enqueue(keys):
        nonlocal overflow
        for key in keys:
            if key[0] == "program" and not include_programs:
                continue
            if key in pending:
                continue
            if len(pending) >= 512:
                overflow = True
                break
            pending[key] = None
        changed.set()

    def identity():
        current = product_identity(require_identity(authorization, request=request), request)
        if str(current["id"]) != owner or current["_trusted_source"] != source:
            raise HTTPException(403)
        return current

    # Subscribe before the replay scan. A concurrent commit is visible in
    # either or both paths. The original receipt is the only replay store.
    # A short connection must be able to deliver saved results even when
    # there are thousands of older waits. Replay ordinary addresses in full
    # afterwards. The same snapshot checks and subscription dedup cover both.
    saved_first = include_programs
    after = ""
    replay_due = False
    deadline = loop.time() + 240
    with service.store.product_changes(owner, source, lambda keys: loop.call_soon_threadsafe(enqueue, keys)):
        yield _event("subscribed", {"protocol": "product-work-v1"})
        try:
            while not await request.is_disconnected():
                current = identity()
                if overflow or loop.time() >= deadline:
                    yield _event("reconnect", {})
                    return
                # Alternate bounded pages so hot accounts cannot starve
                # completions committed while this client was disconnected.
                if pending and not replay_due:
                    keys = list(pending)[:32]
                    replay_due = after is not None
                    for key in keys:
                        del pending[key]
                elif after is not None:
                    replay_due = False
                    if include_programs:
                        page = await run_in_threadpool(pending_turn_page, service.store, owner, source,
                                                       organization_id, after, include_programs=True,
                                                       saved_programs_only=saved_first)
                    else:
                        page = await run_in_threadpool(pending_turn_page, service.store, owner, source, organization_id, after)
                    if not page:
                        if saved_first:
                            saved_first = False
                            after = ""
                            continue
                        after = None
                        yield _event("caught_up", {})
                        continue
                    after = page[-1][0]
                    keys = [] if saved_first else [(kind, rid) for _, kind, rid in page]
                    if include_programs:
                        keys += [("program", key) for key, _, _ in page]
                else:
                    changed.clear()
                    try:
                        await asyncio.wait_for(changed.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        yield ": product stream connected\n\n"
                    continue
                if include_programs:
                    turns, snapshots = await run_in_threadpool(_ready_turns, service.store, current, owner, source,
                                                              organization_id, keys, include_waiting=include_waiting,
                                                              program_addresses=program_addresses)
                    for key, notice in snapshots.items():
                        previous = programs.get(key)
                        if notice is None:
                            if previous is not None:
                                identity()
                                yield _event("product_program", {**previous, "state": "released"})
                                programs.pop(key, None)
                        elif notice != previous:
                            identity()
                            programs[key] = notice
                            yield _event("product_program", notice)
                else:
                    turns = await run_in_threadpool(_ready_turns, service.store, current, owner, source,
                                                    organization_id, keys, include_waiting=include_waiting)
                # A held receipt, paused product or replaced tail is no
                # longer returned by current_turn. Retract only a hint that
                # this very subscription already received. Never turn a
                # missing/unauthorized receipt into a result or disclose it.
                if waiting:
                    current_keys = {(turn["kind"], turn["request_id"]) for turn in turns}
                    for kind, rid in keys:
                        key = (kind.removeprefix("archive:"), rid)
                        if key in waiting and key not in current_keys:
                            identity()
                            yield _event("product_wait", {**waiting.pop(key), "waiting": False})
                for turn in turns:
                    identity()
                    key = (turn["kind"], turn["request_id"])
                    if "waiting" in turn:
                        if turn["waiting"] == (key in waiting):
                            continue
                        if turn["waiting"]:
                            waiting[key] = turn
                        else:
                            waiting.pop(key, None)
                        yield _event("product_wait", turn)
                    else:
                        waiting.pop(key, None)
                        yield _event("product_step", turn)
        except (WorkLifecycleError, HTTPException):
            yield _event("access_lost", {})


def create_router():
    router = APIRouter()

    async def invoke(request, authorization, response, method, *args, **kwargs):
        response.headers["Cache-Control"] = "private, no-store"
        try:
            identity = product_identity(require_identity(authorization, request=request), request)
            service = get_product_work_service()
            return await run_in_threadpool(getattr(service, method), identity, *args, **kwargs)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None

    @router.get("/api/product-works/events")
    async def events(request: Request, organization_id: str = Query(min_length=1, max_length=200),
                     authorization: str | None = Header(default=None)):
        try:
            identity = product_identity(require_identity(authorization, request=request), request)
            service = get_product_work_service()
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None
        return StreamingResponse(product_events(request, authorization, service, str(identity["id"]),
                                                identity["_trusted_source"], organization_id),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"})

    @router.get("/api/product-works/capabilities")
    async def capabilities(request: Request, response: Response, authorization: str | None = Header(default=None)):
        response.headers["Cache-Control"] = "private, no-store"
        raw_probe = request.headers.get("x-workbench-capability-probe", "")
        probe = raw_probe.lower() if re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", raw_probe,
        ) else None
        observation = {"started": time.monotonic(), "probe_id": probe}
        _capability_log({"stage": "received", "probe_id": probe})
        try:
            return await run_in_threadpool(capability_payload, request, authorization, observation)
        except WorkLifecycleError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code}) from None

    @router.get("/api/product-works")
    async def status(request: Request, response: Response,
                     product_ref: str = Query(min_length=1, max_length=200),
                     admission_only: bool = False,
                     authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response,
                            "get_admission" if admission_only else "get", product_ref)

    @router.post("/api/product-works/close")
    async def close(body: CloseProductWork, request: Request, response: Response,
                    authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "close", body.product_ref,
                            results_saved=body.results_saved, outcome=body.outcome,
                            expected_version=body.expected_version,
                            **({"failed_review_resume": body.failed_review_resume.model_dump()}
                               if body.failed_review_resume is not None else {}),
                            **({"failed_copy_result": body.failed_copy_result.model_dump()}
                               if body.failed_copy_result is not None else {}),
                            adopted_recognition_rejections=(
                                [item.model_dump() for item in body.adopted_recognition_rejections]
                                if body.adopted_recognition_rejections is not None else None))

    @router.post("/api/product-works/delivered")
    async def delivered(body: DeliveredProductWork, request: Request, response: Response,
                        authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "deliver", **body.model_dump())

    @router.post("/api/product-works/cancel-step")
    async def cancel_step(body: CancelUnsentTextStep, request: Request, response: Response,
                          authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "cancel_step", body.product_ref,
                            body.request_id, body.expected_version)

    @router.post("/api/product-works/archive-retired-session")
    async def archive_retired_session(body: ArchiveRetiredSession, request: Request, response: Response,
                                      authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "archive_retired_session",
                            body.product_ref, body.request_id, body.expected_version)

    @router.post("/api/product-works/resume")
    async def resume(body: ResumeProductWork, request: Request, response: Response,
                     authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "resume", body.product_ref,
                            expected_version=body.expected_version)

    @router.post("/api/product-works/admission-control")
    async def admission_control(body: AdmissionControlProductWork, request: Request, response: Response,
                                authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "admission_control", body.product_ref,
                            body.paused, body.expected_version)

    @router.post("/api/product-works/adopt")
    async def adopt(body: AdoptProductWork, request: Request, response: Response,
                    authorization: str | None = Header(default=None)):
        return await invoke(request, authorization, response, "adopt", body.product_ref,
                            [m.model_dump() for m in body.members])

    return router
