"""Dispatch the existing durable receipts against one account occupancy view.

No waiting request owns an executor thread. Selection, occupancy, the original
account binding and fairness cursor commit in the existing receipt database.
Expired claims are fenced at the model-send edge, never inferred to be unsent.
"""
from __future__ import annotations

from services.image_thread import bind_waiting_threads, predecessor_state
from services.image_quota_successor import quota_refusals as image_quota_refusals
from services.image_result import saved_images_available

from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, nullcontext
import copy
import hashlib
import json
import math
import sqlite3
import threading
import time
import uuid

from services.account_state_lock import BackgroundReadStopped, background_read
from services.admission_planner import (Need, Resource, Offer, OfferDiagnostic,
                                        RequestRef, WaitingRequest, Snapshot,
                                        after_product_reservation, choose_next, fairness_lane, fairness_subgroup_key)
from services.first_turn_allocation import inspect_preparations, provisional_allocations, refused_before_send
from services.request_context import AdmissionLost, executing, safe_account_ref, reserving_original_read
from services.task_store import (EXECUTION_TIMELINE_LIMIT, TaskStore, original_lookup_gap, original_send_uncertain,
                                 pending_image_result_ids, sqlite_diagnostics, sqlite_writer_busy,
                                 recovery_lease_available, retire_finished_image_turn, scheduling_time)
from services import durable_image_forward, workflow_scheduling, product_work
from utils.log import logger


def _full_program_queue(snapshot, selection, now):
    """Observe only unbound starts waiting for capacity, without reserving a turn."""
    waiting = {q.ref for q in snapshot.requests if q.state == "queued"
               and q.product_lane == "program_start" and q.bound_account is None}
    if not waiting or selection.snapshot_problem:
        return False

    def full(deferred):
        return any(d.ref in waiting and "resource_full" in d.reasons
                   and set(d.reasons) <= {"resource_full", "product_continuation", "account_or_shared_pacing"}
                   for d in deferred)

    if full(selection.deferred):
        return True
    if not selection.dispatch:
        return False
    # A continuation can win before the first unbound request is examined.
    # Ask the same pure planner about the skipped starts. Keep earlier
    # conversation members as order barriers, without making them candidates.
    waiting.discard(selection.dispatch.ref)
    waiting.difference_update(d.ref for d in selection.deferred)
    if not waiting:
        return False
    from dataclasses import replace
    groups = {(q.ref.owner, q.order_group) for q in snapshot.requests if q.ref in waiting and q.order_group}
    requests = tuple(replace(q, state="active") if q.state == "queued" and q.ref not in waiting else q
                     for q in snapshot.requests
                     if q.ref in waiting or (q.ref.owner, q.order_group) in groups)
    skipped = choose_next(replace(snapshot, requests=requests), now)
    return full(skipped.deferred)


def _send_held(receipt):
    # Pausing a recovered forward must not erase its queued continuation.
    return receipt.get("_send_hold") is True or (
        receipt.get("_operation") == "image" and receipt.get("_forward_protocol")
        and (receipt.get("_recovery_paused") or receipt.get("_recovery_suppressed")))


def _retain_uncertain_original(kind, owner, request_id, receipt):
    """Preserve IDs and captured output. Only original-result reads may follow."""
    if (receipt.get("status") == "running" and
            durable_image_forward.can_resume_unsent_slot(kind, owner, request_id, receipt)):
        # This claim was preparing only the unsent tail. An unreadable local
        # output cannot keep a new model turn reserved or erase an earlier one.
        receipt["_turn_reserved"] = False
    receipt.update(status="unknown" if kind == "text" else "error",
                   error_code="CONVERSATION_OUTCOME_UNKNOWN")
    if (receipt.get("_submission_started") is not True
            and receipt.get("upstream_outcome") in (None, "not_sent", "not_submitted")):
        receipt["upstream_outcome"] = "unknown"
    if kind == "image":
        captured = bool(receipt.get("result_file_ids") or receipt.get("result_sediment_ids"))
        receipt["upstream_unfinished"] = not captured
        if captured:
            receipt.update(upstream_outcome="generated",
                           recovery_error_code=receipt.get("recovery_error_code") or "RECOVERY_RESULT_INCOMPLETE",
                           recovery_phase="download_image_result")
            if receipt.get("next_poll_at") is None:
                receipt["next_poll_at"] = 0
    if receipt.get("_submission_started") is not True:
        receipt["waiting"] = {"reasons": ["original_send_unconfirmed"], "action": "check_original_receipt",
                              "next_check_at": receipt.get("recovery_next_at" if kind == "text" else "next_poll_at")}


def reset_unsent_image_attempt(kind, receipt):
    if not receipt.get("_submission_started") and (kind == "image" or receipt.get("_operation") == "image"):
        # Queue/cooldown time is outside a not-yet-sent active attempt.
        receipt.update(active_attempt_started_at=None,
                       active_attempt_deadline_at=None, started_ts=None)


_COMBINED_COPY_SOURCE = "internal:listing"
_COMBINED_COPY_MODEL = "gpt-5-6-thinking"
_COMBINED_COPY_EFFORT = "high"
_FIRSTSEND_TRIAL_MODEL = "gpt-5-6-instant"
_FIRSTSEND_TRIAL_EFFORT = "none"
_ORIGINAL_READ_CONTRIBUTOR_BURST = 3
_ADVANCED_PREACCEPT_MAX_WAIT_SECONDS = 720.0
_ADVANCED_PREACCEPT_RENEW_SECONDS = 5.0
_COMBINED_COPY_SENT_STAGES = frozenset({
    "send_guard_passed", "send_call_started", "response_headers_received",
    "first_output", "artifact_saved", "task_finished",
})
_COMBINED_COPY_RESULT_FIELDS = frozenset({
    "content", "result", "data", "result_file_ids", "result_sediment_ids",
})
_SAFE_SSE_EVENT_TYPES = ("resume_conversation_token", "server_ste_metadata", "stream_handoff")
_SAFE_RESUME_TOKEN_KINDS = frozenset({"topic", "other", "unknown", "multiple"})
_SAFE_STREAM_HANDOFF_OPTION_TYPES = ("resume_sse_endpoint", "subscribe_ws_topic")
_SAFE_STREAM_HANDOFF_STAGES = frozenset({
    "candidate_absent", "candidate_invalid", "candidate_bound",
    "ws_endpoint_get_entered", "ws_endpoint_get_completed", "ws_endpoint_invalid",
    "ws_connected", "ws_subscribed", "ws_terminal", "ws_no_terminal",
    "ws_budget_exhausted", "ws_transport_error", "ws_payload_rejected",
    "result_check_ready", "result_check_due",
})


_EXPIRED_UNSENT_BEFORE_SEND = object()


def _verified_incomplete_compact_links(text_receipts, hashes):
    """Return immutable direct parent/child compact links from one snapshot.

    This is intentionally a receipt-snapshot check, not the full supersede
    validator.  Original-result reads must remain available after the child
    has already been sent even when its parent is no longer eligible to send.
    Missing immutable lineage evidence therefore fails closed to released
    history priority without changing recovery eligibility or making a send.
    """
    from services.text_task_service import TextTaskService

    if not hashes:
        return ()
    receipts = {}
    descendants = {}
    for _, owner, request_id, receipt in text_receipts:
        receipts[(owner, request_id)] = receipt
        for field in ("_supersedes_request_id", "_codex_fallback_of"):
            parent_id = receipt.get(field)
            if isinstance(parent_id, str) and parent_id:
                descendants.setdefault((owner, parent_id), set()).add(request_id)

    verified = []
    for (owner, request_id), successor in receipts.items():
        parent_id = successor.get("_supersedes_request_id")
        audit = successor.get("_derived_input")
        if (successor.get("_supersedes_incomplete") is not True
                or successor.get("_supersedes_no_final") is True
                or not isinstance(parent_id, str) or not parent_id
                or not isinstance(audit, dict)
                or audit.get("kind") != "combined_copy_compact_v1"):
            continue
        parent_key = (owner, parent_id)
        parent = receipts.get(parent_key)
        parent_hash = hashes.get(parent_key)
        successor_hash = successor.get("_supersedes_input_hash")
        original_hash = audit.get("original_input_hash")
        if (parent is None
                or parent.get("request_id") != parent_id
                or successor.get("request_id") != request_id
                or not all(isinstance(value, str) and value
                           for value in (parent_hash, successor_hash, original_hash))
                or parent_hash != successor_hash
                or successor_hash != original_hash
                or not TextTaskService._supersede_order_link(parent, successor)
                # Any owner-scoped competing child or descendant makes this
                # no longer the current compact leaf.  Do not infer which one
                # should receive an expedited original read.
                or descendants.get(parent_key) != {request_id}
                or descendants.get((owner, request_id))):
            continue
        verified.append((owner, parent_id, parent, successor))
    return tuple(verified)


def _verified_current_incomplete_leaves(links):
    """Return sent compact-successor leaves safe to keep in the contributor lane."""
    from services.text_task_service import TextTaskService

    return frozenset(
        (owner, successor["request_id"])
        for owner, _parent_id, _parent, successor in links
        if TextTaskService._normal_sent_chat_result_recovery(successor)
    )


def _verified_saved_incomplete_successor_parents(links):
    """Return old originals whose one saved compact child needs an exact final read.

    This only changes recovery scheduling priority.  A saved child is never
    treated as a terminal result for its old request or as a product close
    waiver; the old request remains subject to its normal exact-result reader.
    """
    controls = ("_executing", "_turn_reserved", "recovery_claim_id", "_recovery_claim_id",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
                "upstream_unfinished")
    leases = ("_claim_id", "_claim_until", "recovery_claimed_at", "recovery_lease_until",
              "_recovery_claim_id", "_recovery_claim_until")
    verified = set()
    for owner, parent_id, parent, successor in links:
        product_key = parent.get("_product_work_key")
        product_step = parent.get("_product_work")
        if (successor.get("status") != "succeeded"
                or successor.get("upstream_outcome") != "completed"
                or any(successor.get(key) for key in controls)
                or any(successor.get(key) is not None for key in leases)
                or not isinstance(product_key, str) or not product_key
                or successor.get("_product_work_key") != product_key
                or not isinstance(product_step, dict)
                or not all(isinstance(product_step.get(key), str) and product_step[key]
                           for key in ("product_ref", "step_ref"))
                or successor.get("_product_work") != product_step
                or not isinstance(successor.get("content"), str) or not successor["content"].strip()):
            continue
        verified.add((owner, parent_id))
    return frozenset(verified)


def _safe_stream_handoff_event_metadata(extra):
    """Persist only fixed continuation progress, never endpoint or payload data."""
    stage = extra.get("handoff_stage")
    if stage not in _SAFE_STREAM_HANDOFF_STAGES:
        return {}
    fields = {"handoff_stage": stage}
    for key in ("handoff_frame_count", "handoff_byte_count"):
        value = extra.get(key)
        if type(value) is int and 0 <= value <= 2_147_483_647:
            fields[key] = value
    if type(extra.get("handoff_terminal_seen")) is bool:
        fields["handoff_terminal_seen"] = extra["handoff_terminal_seen"]
    if extra.get("handoff_terminal_reason") in {
        "no_terminal", "invalid_snapshot", "missing_identity", "missing_parent",
        "parent_conflict", "final_channel_unconfirmed", "complete_candidate", "body_unconfirmed",
    }:
        fields["handoff_terminal_reason"] = extra["handoff_terminal_reason"]
    return fields


def _safe_stream_finished_event_metadata(extra):
    """Persist only fixed SSE diagnostics, never an event body or token."""
    fields = {}
    for key in ("resume_token_seen", "server_ste_metadata_seen", "stream_handoff_seen",
                "resume_sse_endpoint_seen", "subscribe_ws_topic_seen"):
        if type(extra.get(key)) is bool:
            fields[key] = extra[key]
    kind = extra.get("resume_token_kind")
    if isinstance(kind, str) and kind in _SAFE_RESUME_TOKEN_KINDS:
        fields["resume_token_kind"] = kind
    counts = extra.get("sse_event_type_counts")
    if isinstance(counts, dict):
        safe_counts = {
            name: count for name in _SAFE_SSE_EVENT_TYPES
            if type(count := counts.get(name)) is int and 0 <= count <= 2147483647
        }
        if safe_counts:
            fields["sse_event_type_counts"] = safe_counts
    handoff_counts = extra.get("stream_handoff_option_counts")
    if isinstance(handoff_counts, dict):
        safe_handoff_counts = {
            name: count for name in _SAFE_STREAM_HANDOFF_OPTION_TYPES
            if type(count := handoff_counts.get(name)) is int and 0 <= count <= 2147483647
        }
        if safe_handoff_counts:
            fields["stream_handoff_option_counts"] = safe_handoff_counts
    return fields


def _recognizes_legacy_combined_copy(body):
    """Use the derivation module's exact legacy recognizer.

    This is a non-throwing, non-transforming scope check.  The strict helper
    remains inside the controlled pre-send path below.
    """
    from services.combined_copy_derivation import is_legacy_combined_copy_input
    return is_legacy_combined_copy_input(body)


def _legacy_combined_copy_scope(context, receipt, body):
    """The one original request family eligible for retained-copy handling."""
    return bool(
        context.kind == "text"
        and _legacy_combined_copy_receipt_family(receipt)
        and _recognizes_legacy_combined_copy(body)
    )


def _legacy_combined_copy_receipt_family(receipt):
    """Receipt-only subset safe for pre-input claim fencing."""
    return bool(
        receipt.get("_source") == _COMBINED_COPY_SOURCE
        and receipt.get("_route", "chat") == "chat"
        and receipt.get("_operation", "text") == "text"
        and not receipt.get("_forward_protocol")
        and not receipt.get("_forward")
        and not receipt.get("_supersedes_request_id")
        and not receipt.get("_previous_request_id")
        and not receipt.get("_completion_of")
        and not receipt.get("_codex_fallback_of")
        and not receipt.get("_codex_continue_of")
        and not receipt.get("_codex_rejected_retry_of")
        and not receipt.get("_derived_input")
        and receipt.get("model") == _COMBINED_COPY_MODEL
    )


def _combined_copy_send_evidence(receipt):
    """Whether this original has already crossed, or may have crossed, send."""
    timeline = receipt.get("_execution_timeline")
    return bool(
        receipt.get("_submission_started") is True
        or receipt.get("_last_sent_sequence") is not None
        or receipt.get("send_count", 0) not in (None, 0)
        or receipt.get("upstream_outcome") in {"unknown", "completed", "rejected"}
        or any(bool(receipt.get(field)) for field in _COMBINED_COPY_RESULT_FIELDS)
        or isinstance(timeline, list) and any(
            isinstance(item, dict) and item.get("stage") in _COMBINED_COPY_SENT_STAGES
            for item in timeline
        )
    )


def _queued_combined_copy_candidate(context, receipt, body):
    """Whether one retained input may use the closed in-memory compactor."""
    timeline = receipt.get("_execution_timeline")
    return bool(
        _legacy_combined_copy_scope(context, receipt, body)
        and receipt.get("status") == "running"
        and receipt.get("_claim_id") == context.claim
        and receipt.get("_executing") is True
        and receipt.get("_submission_started") is False
        and receipt.get("upstream_outcome") in (None, "not_sent")
        and isinstance(timeline, list)
        and not _combined_copy_send_evidence(receipt)
    )


def firstsend_model_trial_scope(context, receipt, body):
    """The one product original family eligible for an in-memory model trial.

    This is deliberately narrower than compaction: it is an exact normal
    product Chat original, still before every durable send boundary.  The
    frozen input, receipt model and request identity remain authoritative.
    """
    return bool(
        _legacy_combined_copy_scope(context, receipt, body)
        and isinstance(body.get("product_work"), dict)
        and bool(body["product_work"].get("product_ref"))
        and bool(body["product_work"].get("step_ref"))
        and body.get("model") == _COMBINED_COPY_MODEL
        and body.get("thinking_effort") == _COMBINED_COPY_EFFORT
    )


def _firstsend_model_trial_target(trial, request_id):
    """Return this request's exact configured account binding, if any.

    Keep the original one-item control shape readable while allowing one
    bounded batch control to carry independently receipt-derived bindings.
    """
    if not isinstance(trial, dict):
        return None
    if set(trial) == {"account_identity", "request_id", "expires_at"}:
        target = {"account_identity": trial.get("account_identity"), "request_id": trial.get("request_id"),
                  "expires_at": trial.get("expires_at")}
        return target if target["request_id"] == request_id else None
    targets = trial.get("targets")
    if set(trial) != {"targets", "expires_at"} or not isinstance(targets, list):
        return None
    matches = [target for target in targets if isinstance(target, dict) and target.get("request_id") == request_id]
    if len(matches) != 1:
        return None
    target = matches[0]
    if set(target) != {"account_identity", "request_id"}:
        return None
    return {**target, "expires_at": trial.get("expires_at")}


def _firstsend_model_trial_marker(context, receipt, body, settings, now):
    marker = receipt.get("_temporary_firstsend_model_trial")
    trial = settings.get("temporary_firstsend_model_trial")
    target = _firstsend_model_trial_target(trial, context.request_id)
    if (not isinstance(marker, dict) or not isinstance(trial, dict)
            or type(marker.get("expires_at")) is not int
            or settings.get("revision", 0) != marker.get("revision")
            or not isinstance(target, dict) or any(target.get(key) != marker.get(key)
                   for key in ("account_identity", "request_id", "expires_at"))
            or receipt.get("provider_account_identity") != marker.get("account_identity")
            or context.request_id != marker.get("request_id")
            or now >= marker.get("expires_at", 0)
            or not _queued_combined_copy_candidate(context, receipt, body)
            or not firstsend_model_trial_scope(context, receipt, body)):
        return None
    return marker


def _firstsend_model_execution_body(context, receipt, body, store, settings, clock, *, scope_body=None):
    """Return an ephemeral instant/none body only for one armed original.

    Nothing durable is rewritten here.  The marker is rechecked at the
    model-send edge after its fresh bound-account catalog proof is prepared.
    """
    scope_body = body if scope_body is None else scope_body
    marker = _firstsend_model_trial_marker(context, receipt, scope_body, settings, float(clock()))
    if marker is None:
        return body
    with store.transaction() as db:
        current = store.read_receipt(db, context.kind, context.owner, context.request_id)
        if not current or current.get("_claim_id") != context.claim or current.get("status") != "running":
            raise AdmissionLost("original task claim changed before first-send model selection")
        if _firstsend_model_trial_marker(context, current, scope_body, settings, float(clock())) is None:
            return body
    context._firstsend_model_trial = {
        "original_model": _COMBINED_COPY_MODEL,
        "original_thinking_effort": _COMBINED_COPY_EFFORT,
        "effective_model": _FIRSTSEND_TRIAL_MODEL,
        "effective_thinking_effort": _FIRSTSEND_TRIAL_EFFORT,
    }
    return {**body, "model": _FIRSTSEND_TRIAL_MODEL, "thinking_effort": _FIRSTSEND_TRIAL_EFFORT}


def _compact_queued_combined_copy(context, receipt, body, store, clock):
    """Build one non-durable compact execution body for a proved-unsent input.

    The caller already verified the stored input hash.  Reloading the receipt
    under its existing transaction keeps a lost claim, cancellation, or a late
    send/result marker from being transformed after that verification.
    """
    if not _queued_combined_copy_candidate(context, receipt, body):
        return body
    from services.combined_copy_derivation import compact_retained_messages
    from services.conversation_binding_service import ConversationBindingError

    # The successor helper's 64 KiB bound is deliberately tighter than the
    # ordinary retained-input contract.  An original which it cannot compact
    # still has a valid first-send path and must retain that path unchanged.
    try:
        messages, audit = compact_retained_messages(body)
    except ConversationBindingError as exc:
        if getattr(exc, "code", None) == "CHAT_DERIVED_INPUT_TOO_LARGE":
            return body
        raise
    try:
        original_bytes = len(json.dumps({"messages": body["messages"]}, ensure_ascii=False,
                                        separators=(",", ":")).encode("utf-8"))
        compact_bytes = len(json.dumps({"messages": messages}, ensure_ascii=False,
                                       separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError, UnicodeError):
        return body
    # The execution-only variant exists solely to relieve the retained input
    # size.  Do not replace a valid original with an equal or larger body.
    if compact_bytes >= original_bytes:
        return body
    with store.transaction() as db:
        current = store.read_receipt(db, context.kind, context.owner, context.request_id)
        if not current or current.get("_claim_id") != context.claim or current.get("status") != "running":
            raise AdmissionLost("original task claim changed before retained-input compaction")
        if not _queued_combined_copy_candidate(context, current, body):
            return body
        timeline = list(current.get("_execution_timeline") or [])
        timeline.append({"stage": "retained_input_compacted", "at": float(clock()),
                         "kind": audit["kind"], "preparation_count": audit["preparation_count"],
                         "evidence_set_count": audit["evidence_set_count"],
                         "image_count": audit["image_count"]})
        current["_execution_timeline"] = timeline[-EXECUTION_TIMELINE_LIMIT:]
        store.write_receipt(db, context.kind, context.owner, context.request_id, current)
    return {**body, "messages": messages}


def _image_follows_completed_text(store, db, owner, image, original, now):
    """Allow this image to use its completed replacement's exact final cursor."""
    from services.text_task_service import TextTaskService as Text

    from services.confirmed_terminal_attempt import saved_text_terminal_kind
    if (original.get("recovery_reason") == "REQUEST_RESULT_TERMINAL_EMPTY"
            or saved_text_terminal_kind(original, now, saved_successor=True)):
        return product_work.image_follows_saved_empty_retry(store, db, owner, image, original, now)
    product = image.get("_product_work_key")
    ended = original.get("_result_wait_ended_at")
    if (not product or product != original.get("_product_work_key")
            or original.get("status") != "unknown" or original.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or type(ended) not in (int, float) or not 0 < ended <= now
            or original.get("_executing") or original.get("_turn_reserved")
            or original.get("_recovery_paused") or original.get("_send_hold")):
        return False
    expiry = original.get("_claim_until")
    if ((expiry is not None and (type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry > now))
            or (original.get("_claim_id") and expiry is None)):
        return False
    row = store.sole_text_successor(db, owner, original["request_id"])
    if not row:
        return False
    child_id, child_hash, raw = row
    child = json.loads(raw)
    audit = Text._public_workbench_derived_audit(child.get(Text._WORKBENCH_DERIVED_MARKER))
    if (not audit or audit["mode"] != "incomplete" or audit["child_input_hash"] != child_hash
            or audit["original_input_hash"] != child.get("_supersedes_input_hash")
            or child.get("request_id") != child_id or child.get("_supersedes_incomplete") is not True
            or child.get("status") != "succeeded" or child.get("upstream_outcome") != "completed"
            or not product_work._advanced_session_terminal(child, now) or child.get("upstream_unfinished")
            or not isinstance(child.get("content"), str) or not child["content"].strip()):
        return False
    end = child.get("_turn_end_evidence")
    final = child.get("parent_message_id")
    if (not isinstance(end, dict) or not isinstance(final, str) or not final.strip()
            or end.get("final_message_id") != final
            or not child.get("request_message_id") or child["request_message_id"] == final
            or end.get("request_message_id") != child["request_message_id"]
            or end.get("conversation_id") != image.get("conversation_id")):
        return False
    return (all(image.get(k) and image[k] == child.get(k) for k in (
                "_source", "_product_work_key", "provider_account_identity", "provider_binding_id",
                "client_conversation_id", "conversation_id"))
            and original.get("_source") == child["_source"]
            and original.get("_product_work") == child.get("_product_work")
            and Text._strict_successor_sequence(original, child) and Text._strict_successor_sequence(child, image)
            and product_work._successor(store, db, owner, original, child)
            and (image.get("parent_message_id") == final
                 or (original.get("upstream_unfinished") is not True
                     and not product_work._advanced_session_original_live(original, now)
                     and product_work.completed_text_image_continuation(
                         store, db, owner, image, child, now))))


def _image_follows_terminal_missing_message_successor(store, db, owner, image, original, now):
    """Let a legacy image use only its saved successor's final branch.

    The ended original remains UNKNOWN. Its sole registered replacement has
    finished on the same bound conversation, and the image must target that
    replacement's exact final cursor. The image handler still performs its
    fresh upstream cursor check before any generation POST.
    """
    from services.text_task_service import TextTaskService as Text

    if (original.get("_source") != "internal:listing"
            or any(item.get("_product_work_key") for item in (original, image))
            or original.get("status") != "failed"
            or original.get("error_code") != "RESULT_UNRECOVERABLE"
            or original.get("upstream_outcome") != "unknown"
            or original.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
            or original.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
            or type(original.get("_attempt_finished_at")) not in (int, float)
            or not 0 < original["_attempt_finished_at"] <= now
            or type(original.get("_execution_wait_ended_at")) not in (int, float)
            or not 0 < original["_execution_wait_ended_at"] <= now
            or original.get("_executing") or original.get("_turn_reserved")
            or original.get("_recovery_paused") or original.get("_recovery_suppressed")
            or original.get("_send_hold") or original.get("_upstream_terminal")
            or any(original.get(key) for key in ("_claim_id", "recovery_claim_id", "_recovery_claim_id"))
            or any(original.get(key) is not None for key in ("content", "result", "data"))):
        return False
    row = store.sole_text_successor(db, owner, original.get("request_id"))
    if not row:
        return False
    child_id, _, raw = row
    child = json.loads(raw)
    final = child.get("parent_message_id")
    prior = original.get("_submission_parent_message_id") or original.get("parent_message_id")
    if (child.get("request_id") != child_id
            or not Text._supersede_order_link(original, child)
            or not product_work._advanced_session_terminal(child, now)
            or child.get("_product_work_key")
            or not isinstance(prior, str) or not prior
            or not isinstance(original.get("request_message_id"), str)
            or not original["request_message_id"]
            or child.get("_submission_parent_message_id") != prior
            or not isinstance(final, str) or not final
            or not child.get("request_message_id") or child["request_message_id"] == final
            or image.get("parent_message_id") != final
            or not all(original.get(key) and original[key] == child.get(key) == image.get(key)
                       for key in ("_source", "provider_account_identity", "provider_binding_id",
                                   "client_conversation_id", "conversation_id"))
            or not Text._strict_successor_sequence(original, child)
            or not Text._strict_successor_sequence(child, image)):
        return False
    expiry = original.get("_claim_until")
    return expiry is None or (type(expiry) in (int, float) and math.isfinite(expiry) and expiry <= now)


def _legacy_image_missing_message_anchors(store, db, owner, image, now):
    """Return only the old request nodes whose narrow send exception applies."""
    # The legacy exception excludes either endpoint belonging to product work.
    # Check the image once, before enumerating unrelated failed requests.
    if image.get("_product_work_key"):
        return ()
    physical = physical_conversation_key(image)
    if not physical:
        return ()
    anchors = []
    for kind, peer_owner, _, original in store.claim_receipts(db, statuses=("failed",)):
        if (kind == "text" and peer_owner == owner
                and physical_conversation_key(original) == physical
                and _image_follows_terminal_missing_message_successor(
                    store, db, owner, image, original, now)):
            anchors.append((original.get("_submission_parent_message_id") or original["parent_message_id"],
                            original["request_message_id"]))
    return tuple(anchors)


def _missing_node_retry_image_parent(store, db, owner, image_id, now):
    """Return C's only safe terminal parent for its linked A4, if any.

    This is intentionally a narrow database lookup rather than an all-receipt
    scan: routine image sends do not need to decode unrelated text receipts.
    An existing marker is authoritative.  If it no longer proves the exact
    live R -> P -> C chain, A4 must fail closed instead of falling back to its
    stale frozen parent.
    """
    from services.text_task_service import TextTaskService
    rows = TaskStore.queued_image_continuations(db, owner, image_id).fetchmany(2)
    if not rows:
        return None
    if len(rows) != 1:
        raise AdmissionLost("missing-node image continuation is ambiguous")
    try:
        candidate = json.loads(rows[0][0])
    except (TypeError, ValueError):
        raise AdmissionLost("missing-node image continuation is invalid")
    parent_id = candidate.get("_supersedes_request_id")
    parent = (store.read_receipt(db, "text", owner, parent_id)
              if isinstance(parent_id, str) else None)
    parent_message_id = candidate.get("parent_message_id")
    if (candidate.get(TextTaskService.MISSING_NODE_RETRY_FIELD) != image_id
            or candidate.get("status") != "succeeded"
            or candidate.get("upstream_outcome") != "completed"
            or not isinstance(candidate.get("content"), str) or not candidate["content"].strip()
            or not isinstance(parent_message_id, str) or not parent_message_id
            or not isinstance(parent, dict)
            or not TextTaskService._missing_node_model_rejection_retry_consumed(store, db, owner, candidate)
            or not TextTaskService._rejected_missing_node_successor_source(store, db, owner, parent, now)):
        raise AdmissionLost("missing-node image continuation changed before send")
    root_id = parent.get("_supersedes_request_id")
    if not isinstance(root_id, str) or not root_id:
        raise AdmissionLost("missing-node image continuation is invalid")
    return parent_message_id, parent_id, root_id


def record_unsent_failure(context, receipt, at, error_type=None, reason=None):
    """Keep why an unsent attempt returned to its original queue, without text."""
    # progress can belong to an older attempt. Only the submission fence proves
    # the phase here; do not attribute the failure to a stale detailed step.
    entry = {"stage": "pre_submit_failure", "at": at, "phase": "before_submit",
             "request_ref": hashlib.sha256((context.owner + ":" + context.request_id).encode()).hexdigest()[:24]}
    if error_type:
        entry["error_type"] = error_type
    if reason in {"claim_expired", "image_capacity_changed", "chat_capacity_changed", "scheduling_changed",
                  "work_not_active", "send_guard_rejected", "conversation_occupied", "account_unavailable", "account_authority_busy",
                  "image_capability_unavailable", "image_binding_changed", "invalid_send_count",
                  "provider_stopping"}:
        entry["reason"] = reason
    code = receipt.get("error_code")
    if code in {"CONVERSATION_OUTCOME_UNKNOWN", "CONVERSATION_BINDING_UNAVAILABLE", "IMAGE_RESOURCE_UNAVAILABLE"}:
        entry["error_code"] = code
    if code == "CONVERSATION_BINDING_UNAVAILABLE":
        from services.image_task_service import _public_failure_details
        reason = _public_failure_details(receipt.get("last_recovery_failure")).get("binding_reason")
        if reason:
            entry["binding_reason"] = reason
    receipt["_execution_timeline"] = [*(receipt.get("_execution_timeline") or []), entry][-EXECUTION_TIMELINE_LIMIT:]
    logger.warning({"event": "pool_execution_stage", **entry})


def _automatic_listing(parent):
    return bool(isinstance(parent, dict) and parent.get("source") == "internal:listing"
                and str(parent.get("product_ref") or "").startswith("product-work-v1:"))


def _listing_places(recent, parents):
    """Only actual claims own a place. Queuing, adopting or restoring a receipt
    never opens a new place. The previous scheduler's unbounded lifecycle
    flags cannot turn its entire historical backlog into active products.
    """
    places = {}
    for identity, keys in recent.items():
        held = []
        for key in keys:
            parent = parents.get(key)
            if (not _automatic_listing(parent) or parent.get("state") != "active"
                    or parent.get("key") != key or key in held):
                continue
            control = product_work.admission_control(parent)
            if control["slot_held"] and control["state"] in ("active", "pausing"):
                held.append(key)
        if held:
            places[identity] = held
    return places


def _held_listing_turns(store, db, only_keys=None):
    """Read only the current membership of the account places in this snapshot."""
    recent = store.runtime(db, "fairness", {}).get("products") or {}
    keys = {key for group in recent.values() for key in group if isinstance(key, str)}
    if only_keys is not None:
        keys.intersection_update(only_keys)
        if not keys:
            return {}
    parents = product_work.state_snapshot(store, db, keys=keys)
    tails = {}
    for account, held in _listing_places(recent, parents).items():
        for key in held:
            parent = parents[key]
            if product_work.admission_control(parent)["state"] != "active":
                continue
            tail = (parent.get("members") or [None])[-1]
            if isinstance(tail, dict) and tail.get("owner") == parent.get("owner"):
                tails[(account, key)] = (tail.get("kind"), tail.get("owner"), tail.get("request_id"))
    return tails


def account_clock_key(account):
    # Use the identity already owned by AccountRequestClock. Duplicate imports
    # of that upstream identity share both its turn and image constraints.
    identity = str(account.get("account_id") or account.get("provider_account_identity") or account.get("access_token") or "")
    return hashlib.sha256(identity.encode()).hexdigest()


def _waiting_diagnostic_key(namespace, value):
    """Return a stable receipt-local pseudonym without exposing pool keys."""
    return hashlib.sha256((namespace + "\0" + value).encode()).hexdigest()[:24]


_WAITING_RESOURCE_FAMILIES = frozenset({
    "execution_input_bytes", "chat_executor", "image_executor", "codex_server",
    "chat_turn", "image", "codex_turn", "image_thread", "public_chat_previous",
    "completion_work", "product_parent_state", "product_admission_paused", "product_predecessor",
    "text_setup", "image_setup", "conversation_turn", "listing_product",
    "conversation_order", "missing_node_retry", "work_turn", "workflow_slots",
})
_WAITING_ELIGIBILITY_CODES = frozenset({
    "account_disabled", "source_not_authorized", "paid_plan_required",
    "identity_not_unique", "model_plan_not_allowed", "model_account_not_allowed",
    "model_limit_zero", "matching_offer_missing", "catalog_unavailable", "model_not_listed",
})
_WAITING_RESOURCE_BLOCKERS = frozenset({
    "occupancy_unknown", "resource_full", "availability_time_unknown",
    "account_or_shared_pacing",
})
WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES = 32
WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES = 64
WAITING_DIAGNOSTIC_MAX_JSON_BYTES = 16 * 1024


def _waiting_resource_family(resource):
    # Resource names are internal and may include a hashed account or request
    # suffix.  An unknown prefix is deliberately not exposed as a new channel.
    family = resource.split(":", 1)[0]
    return family if family in _WAITING_RESOURCE_FAMILIES else "other"


def _same_waiting_projection(previous, proposed):
    """Ignore only the per-snapshot diagnostic stamps when no blocker changed."""
    if not isinstance(previous, dict) or not isinstance(proposed, dict):
        return previous == proposed

    at_observation = object()

    def stable(value):
        result = dict(value)
        diagnostics = result.get("admission_diagnostics")
        if isinstance(diagnostics, dict):
            comparable = {
                key: item for key, item in diagnostics.items()
                if key not in {"observed_at", "snapshot_revision"}
            }
            # A full resource with no pacing delay reports next_at=now on
            # every poll. Compare that clock relative to its own snapshot,
            # retaining the actual recorded times and all real deadlines.
            observed = diagnostics.get("observed_at")
            limits = diagnostics.get("resource_limits")
            if isinstance(limits, list) and type(observed) in (int, float):
                comparable["resource_limits"] = [
                    {**limit, "next_at": at_observation}
                    if (isinstance(limit, dict) and limit.get("blockers") == ["resource_full"]
                        and limit.get("next_at_known") is True and limit.get("next_at") == observed)
                    else limit for limit in limits
                ]
            result["admission_diagnostics"] = comparable
        return result

    return stable(previous) == stable(proposed)


def waiting_admission_diagnostics(observed_at, snapshot_revision, offer_diagnostics):
    """Redact planner diagnostics before attaching them to a receipt.

    The planner is allowed to use stable account/resource identities so it can
    select correctly. Waiting receipts must never retain those raw identities,
    credentials, input, or another receipt's payload.
    """
    accounts = {}
    resources = {}
    for offer in offer_diagnostics:
        if not isinstance(offer, OfferDiagnostic):
            continue
        account_key = _waiting_diagnostic_key("account", offer.account)
        eligibility = set(offer.ineligible_reasons) & _WAITING_ELIGIBILITY_CODES
        if eligibility:
            accounts.setdefault(account_key, set()).update(eligibility)
        for block in offer.resource_blocks:
            blockers = set(block.blockers) & _WAITING_RESOURCE_BLOCKERS
            if not blockers:
                continue
            resource_key = _waiting_diagnostic_key("resource", block.resource)
            key = (account_key, resource_key, block.required_units)
            entry = resources.setdefault(key, {
                "account_key": account_key,
                "resource_key": resource_key,
                "family": _waiting_resource_family(block.resource),
                "capacity": block.capacity,
                "occupied_known": block.occupied is not None,
                "required_units": block.required_units,
                "next_at_known": block.next_at is not None,
                "blockers": set(),
            })
            if block.occupied is not None:
                entry["occupied"] = block.occupied
            if block.next_at is not None:
                entry["next_at"] = block.next_at
            entry["blockers"].update(blockers)
    account_entries = [
        {"account_key": account_key, "failed_checks": sorted(checks)}
        for account_key, checks in sorted(accounts.items())
    ]
    resource_entries = [
        {**entry, "blockers": sorted(entry["blockers"])}
        for _, entry in sorted(resources.items())
    ]
    if not account_entries and not resource_entries:
        return None
    # Snapshot revisions are generated UUID hex values. Do not turn an adapter
    # test value or future opaque identifier into an unbounded receipt field.
    revision = (snapshot_revision if isinstance(snapshot_revision, str)
                and len(snapshot_revision) == 32
                and all(char in "0123456789abcdef" for char in snapshot_revision)
                else "unknown")
    omitted_accounts = max(0, len(account_entries) - WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES)
    omitted_resources = max(0, len(resource_entries) - WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES)
    account_entries = account_entries[:WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES]
    resource_entries = resource_entries[:WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES]

    def projection():
        result = {"observed_at": observed_at, "snapshot_revision": revision}
        if account_entries:
            result["account_eligibility"] = account_entries
        if resource_entries:
            result["resource_limits"] = resource_entries
        if omitted_accounts or omitted_resources:
            result.update(truncated=True,
                          omitted_account_eligibility=omitted_accounts,
                          omitted_resource_limits=omitted_resources)
        return result

    # Keep the durable representation bounded as well as its entry counts.
    # Prefer retaining account qualification evidence; remove resource entries
    # first because they are more numerous per account.
    while resource_entries and len(json.dumps(projection(), ensure_ascii=False, separators=(",", ":")).encode()) > WAITING_DIAGNOSTIC_MAX_JSON_BYTES:
        resource_entries.pop()
        omitted_resources += 1
    while account_entries and len(json.dumps(projection(), ensure_ascii=False, separators=(",", ":")).encode()) > WAITING_DIAGNOSTIC_MAX_JSON_BYTES:
        account_entries.pop()
        omitted_accounts += 1
    return projection()


def physical_conversation_key(receipt):
    account = receipt.get("provider_account_identity") or receipt.get("provider_binding_id")
    conversation = receipt.get("conversation_id")
    if not account or not conversation:
        return None
    return "conversation_turn:" + hashlib.sha256((str(account) + "\0" + str(conversation)).encode()).hexdigest()



def dependent_waiting_child(store, db, owner, original, now, child_id=None, projected_rows=None):
    # Local stop is a read budget, not evidence that the upstream turn ended.
    # Existing explicit pauses, unknown identities, and conflicting work remain
    # outside this narrow recovery path.
    from services.product_work import admission_control, _metadata, _source
    from services.text_task_service import TextTaskService
    reason = original.get('_attempt_reason')
    ended = original.get('_attempt_finished_at')
    if (original.get('_source') not in {'internal:listing', 'internal:wb-to-ozon'}
            or original.get('status') not in {'unknown', 'failed'}
            or original.get('upstream_outcome') != 'unknown'
            or reason not in TextTaskService._BOUNDED_RECOVERY_STOPS.values()
            or type(ended) not in (int, float) or not math.isfinite(ended) or not 0 < ended <= now
            or original.get('recovery_next_at') is not None
            or original.get('_dependent_original_read') is not None
            or original.get('_upstream_terminal') is True
            or original.get('_submission_started') is not True
            or any(original.get(k) for k in ('_recovery_paused', '_recovery_suppressed', '_completion',
                    '_completion_of', '_work_key', '_forward_protocol', '_executing', '_claim_id'))
            or not TextTaskService._recovery_due(original, now)
            or not all(isinstance(original.get(k), str) and original[k].strip() for k in
                       ('request_id', '_product_work_key', 'provider_binding_id',
                        'provider_account_identity', 'conversation_id', 'request_message_id'))):
        return None
    parent = store.runtime(db, original['_product_work_key'])
    if (not isinstance(parent, dict) or parent.get('key') != original['_product_work_key']
            or parent.get('owner') != owner or parent.get('source') != _source(original)
            or parent.get('state') != 'active' or parent.get('slot_held') is not True
            or (control := admission_control(parent)).get('state') != 'active'
            or control.get('slot_held') is not True):
        return None
    members = parent.get('members')
    if not isinstance(members, list):
        return None
    key = physical_conversation_key(original)
    # Same finite physical-order population used by admission, including all
    # owners and image members. Any extra unfinished turn makes it ambiguous.
    if projected_rows is None:
        # Transactional recheck is confined to this physical conversation.
        from services.task_store import _CLAIM_METADATA
        projected_rows = store._projected_receipts(
            db, f" WHERE json_extract({_CLAIM_METADATA},'$.conversation_id')=?",
            (original['conversation_id'],))
    relevant = [(kind, row_owner, rid, row) for kind, row_owner, rid, row in projected_rows
                if physical_conversation_key(row) == key and unfinished(kind, row)]
    if len(relevant) != 2:
        return None
    original_rows = [r for r in relevant if r[0:3] == ('text', owner, original['request_id'])]
    candidates = [r for r in relevant if r[0:3] != ('text', owner, original['request_id'])]
    if len(original_rows) != 1 or len(candidates) != 1:
        return None
    kind, child_owner, rid, child = candidates[0]
    seq, later = original.get('_sequence'), child.get('_sequence')
    if (kind != 'text' or child_owner != owner or (child_id is not None and rid != child_id)
            or child.get('status') != 'queued' or child.get('_submission_started') is not False
            or child.get('_product_work_key') != parent['key'] or _source(child) != parent['source']
            or any(child.get(k) != original.get(k) for k in
                   ('provider_binding_id', 'provider_account_identity', 'conversation_id'))
            or type(seq) is not int or type(later) is not int or not 0 < seq < later
            or child.get('_send_hold') is True or recovery_suppressed(child) or child.get('_recovery_paused') is True
            or child.get('_supersedes_request_id') or child.get('_previous_request_id')):
        return None
    for rid_to_check, receipt in ((original['request_id'], original), (rid, child)):
        matching = [m for m in members if isinstance(m, dict) and m.get('kind') == 'text'
                    and m.get('owner') == owner and m.get('request_id') == rid_to_check]
        if len(matching) != 1 or receipt.get('_product_work') != _metadata(parent, matching[0].get('step_ref')):
            return None
    return rid

def recovery_suppressed(receipt):
    """Return whether an explicit operator marker stops old recovery work.

    The marker is deliberately separate from status/error fields: setting it
    does not rewrite the original outcome or any request identity, and removing
    it is the reversible way to resume the existing recovery path.
    """
    return receipt.get("_recovery_suppressed") is True


def unknown_text_result(receipt):
    return (not recovery_suppressed(receipt)
            and (receipt.get("status") == "unknown"
            or receipt.get("status") == "failed" and receipt.get("error_code") == "RESULT_UNRECOVERABLE"
            and receipt.get("upstream_outcome") == "unknown"))


def unresolved_result(kind, receipt):
    if kind == "text":
        return unknown_text_result(receipt)
    return not recovery_suppressed(receipt) and (receipt.get("status") == "unknown"
           or receipt.get("status") == "error" and receipt.get("upstream_unfinished") is True)


def image_original_recovery_pending(receipt):
    """The existing scheduler can still collect this original, including cooldown.

    Captured assets may outlive the active generation attempt. Explicit pause
    or suppression still stops their recovery; an old error alone does not.
    This predicate reads a receipt and never starts a recovery or a model send.
    """
    saved = bool(receipt.get("result_file_ids") or receipt.get("result_sediment_ids")
                 or pending_image_result_ids(receipt))
    return bool(not recovery_suppressed(receipt) and receipt.get("_recovery_paused") is not True
                and (not receipt.get("_attempt_finished_at") or saved)
                and receipt.get("status") == "error"
                and (receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                     or saved and receipt.get("error_code") == "RESULT_UNRECOVERABLE")
                and receipt.get("conversation_id") and receipt.get("request_message_id"))


def expected_send_count(receipt):
    """Older single sends omit the count. Never infer one from an invalid value."""
    count = receipt.get("_expected_sends", 1)
    if type(count) is int:
        return count if count > 0 else None
    if isinstance(count, str):
        try:
            count = int(count)
        except ValueError:
            return None
    elif type(count) is float and count.is_integer():
        count = int(count)
    else:
        return None
    return count if count > 0 else None


def image_result_stage(receipt, *, exists=None):
    """Safe progress derived from the receipt, never from a new upstream read.

    Asset discovery and private download are not a publishable result. Keep
    explicit stops and terminal failures visible even when cached assets exist.
    """
    status = receipt.get("status")
    if status == "success":
        return "result_ready" if saved_images_available(receipt, exists=exists) else "needs_attention"
    count = expected_send_count(receipt)
    if (receipt.get("_recovery_paused") is True or recovery_suppressed(receipt)
            or status not in {"queued", "running"} and not image_original_recovery_pending(receipt)):
        return "needs_attention"
    cached = receipt.get("_pending_image_output")
    if isinstance(cached, dict) and cached.get("output_ref") and isinstance(cached.get("coverage"), dict):
        return "downloaded_waiting_original_confirmation"
    if (count == 1
            and int(receipt.get("_send_sequence") or 1) == 1
            and any(isinstance(e, dict) and e.get("stage") == "upstream_terminal" and e.get("known") is True
                    for e in receipt.get("_execution_timeline", []))):
        # An observed terminal turn is progress, not a saved/downloadable result
        # and not permission to release the work slot or submit another turn.
        return "upstream_finished"
    if (receipt.get("result_file_ids") or receipt.get("result_sediment_ids")
            or pending_image_result_ids(receipt)):
        return "assets_discovered"
    if count is None:
        return "needs_attention"
    if receipt.get("upstream_submission_started") is True:
        return "submitted"
    if status == "queued":
        return "queued"
    if receipt.get("upstream_submission_started") is False:
        return "preparing"
    # Older receipts may lack a submit marker even after an upstream write.
    return "submission_unconfirmed"


def unfinished(kind, receipt):
    if recovery_suppressed(receipt):
        return False
    if kind == "image":
        return receipt.get("upstream_unfinished") is True or receipt.get("status") in {"queued", "running"}
    return receipt.get("status") in {"queued", "running", "not_started"} or unknown_text_result(receipt)


def _resumed_listing_attempt(receipt):
    """Separate the local unsent finish from the one later conversation POST."""
    handoff = receipt.get("_text_account_handoff")
    work = receipt.get("_product_work")
    if (receipt.get("_source") != "internal:listing" or not receipt.get("_listing_program")
            or not isinstance(handoff, dict) or handoff.get("mode") != "unavailable_new_session"
            or not isinstance(work, dict) or work.get("step_ref") != "source-facts:clarify"
            or receipt.get("_submission_started") is not True):
        return None
    events = receipt.get("_execution_timeline")
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        return None
    stages = [e.get("stage") for e in events]
    if stages.count("known_unsent_successor_resumed") != 1:
        return None
    start = stages.index("known_unsent_successor_resumed")
    if (start < 2 or stages[start - 1] != "task_finished"
            or events[start - 1].get("task_status") != "unknown"
            or events[start - 1].get("image_count") not in (None, 0)
            or "execution_claimed" not in stages[:start - 1]
            or any(stage not in ("accepted", "execution_claimed", "pre_submit_failure")
                   for stage in stages[:start - 1])):
        return None
    # No send, output or terminal marker may be hidden behind the boundary.
    return events[start + 1:]


def original_turn_ended(kind, receipt):
    if receipt.get("_upstream_terminal") is True:
        return True
    if kind == "text":
        from services.conversation_binding_service import is_model_not_found_rejection
        if receipt.get("status") == "failed" and receipt.get("error_code") == "MODEL_NOT_FOUND":
            return is_model_not_found_rejection(receipt)
    # Older public Chat code recorded a definitive validation rejection as
    # UNKNOWN. Only its exact model endpoint / pre-SSE HTTP evidence proves
    # that turn ended. Missing stages, timeouts and result age prove nothing.
    return (kind == "text" and unknown_text_result(receipt)
            and receipt.get("_route", "chat") == "chat" and not receipt.get("_forward_protocol")
            and receipt.get("original_failure_phase") == "stream_open"
            and receipt.get("original_exception_category") == "http"
            and receipt.get("original_upstream_request_stage") == "conversation"
            and type(receipt.get("original_http_status")) is int and receipt["original_http_status"] == 422)


def unopened_transfer_rejected(receipt, now):
    """Prove the only send ended with a validation refusal before any output."""
    if (not original_turn_ended("text", receipt) or receipt.get("_upstream_terminal")
            or receipt.get("original_upstream_error_form") != "validation"):
        return False
    events = receipt.get("_execution_timeline")
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        return False
    attempt = _resumed_listing_attempt(receipt)
    wire = [e for e in (attempt if attempt is not None else events) if e.get("stage") in (
        "send_call_started", "response_headers_received", "first_output", "stream_finished",
        "stream_handoff", "upstream_terminal", "artifact_saved", "task_finished")]
    if (len(wire) not in (2, 3) or wire[0]["stage"] != "send_call_started"
            or wire[1]["stage"] != "response_headers_received"
            or type(wire[1].get("status_code")) is not int or wire[1]["status_code"] != 422):
        return False
    if len(wire) == 3:
        return (wire[2]["stage"] == "task_finished" and wire[2].get("task_status") in (None, "unknown")
                and wire[2].get("image_count") in (None, 0))
    # Earlier writers deduplicated task_finished across this entire request.
    # Only the exact local resume with a durable finish clock and its own
    # guarded POST may omit the second event. Never infer this from age.
    if attempt is None or len(attempt) < 4 or not receipt.get("_claim_id"):
        return False
    finished = scheduling_time(receipt.get("finished_at"))
    times = [scheduling_time(event.get("at")) for event in events]
    return (finished is not None and None not in times and times == sorted(times)
            and times[-1] <= finished <= now
            and [e.get("stage") for e in attempt[-4:]] == [
                "execution_claimed", "send_guard_passed", "send_call_started", "response_headers_received"]
            and all(e.get("stage") in ("execution_claimed", "pre_submit_failure") for e in attempt[:-4]))


def rejected_listing_successor_releases_order(store, db, owner, original, child, now):
    """A sent, terminal model rejection can retire its exact missing-node predecessor."""
    from services.text_task_service import TextTaskService as Text

    if (original.get("_source") != "internal:listing"
            or child.get("_source") != original["_source"]
            or not original.get("_product_work_key")
            or child.get("_product_work_key") != original.get("_product_work_key")
            or child.get("_product_work") != original.get("_product_work")
            or original.get("status") != "failed"
            or original.get("error_code") != "RESULT_UNRECOVERABLE"
            or original.get("upstream_outcome") != "unknown"
            or original.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
            or original.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
            or original.get("_upstream_terminal")
            or original.get("upstream_unfinished") is True
            or original.get("_submission_started") is not True
            or original.get("_executing") is not False
            or original.get("_turn_reserved") is not False
            or any(original.get(key) for key in (
                "_recovery_paused", "_recovery_suppressed", "_work_key"))
            or any(key in original for key in ("content", "result", "data"))
            or not Text._rejected_chat_successor_source(child, allow_no_final_successor=True)
            or child.get("_supersedes_no_final") is True
            or child.get("_supersedes_incomplete") is True
            # Reconciled or derived children have a different frozen body.
            # Only the ordinary submit path registered this exact same-input
            # successor; its input/hash relationship was checked at insertion.
            or any(child.get(key) is not None for key in (
                Text._RECONCILED_QUEUED_SUCCESSOR, "_derived_input",
                Text._WORKBENCH_DERIVED_MARKER, "_confirmed_terminal_successor",
                "_text_account_successor", "_text_account_handoff",
                "_advanced_session", "_retry_unsent_of"))
            or child.get("_supersedes_request_id") != original.get("request_id")
            or not original_turn_ended("text", child)
            or not Text._supersede_order_link(original, child)):
        return False
    for claim_key, until_key in (("_claim_id", "_claim_until"),
                                 ("recovery_claim_id", "recovery_lease_until"),
                                 ("_recovery_claim_id", "_recovery_claim_until")):
        until = original.get(until_key)
        if original.get(claim_key) and (type(until) not in (int, float)
                                        or not math.isfinite(until) or until > now):
            return False
    root_id, child_id = original.get("request_id"), child.get("request_id")
    sequence = (original.get("_sequence"), child.get("_sequence"))
    if (not root_id or not child_id or root_id == child_id
            or any(type(value) is not int or value <= 0 for value in sequence)
            or sequence[0] >= sequence[1]):
        return False
    root_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                          (owner, root_id)).fetchone()
    child_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                           (owner, child_id)).fetchone()
    return bool(root_row and child_row and root_row[0] and child_row[0]
                and original.get("_input_ref") and child.get("_input_ref")
                and child.get("_supersedes_input_hash") == root_row[0])


def rejected_listing_root_released(store, db, owner, original, now):
    row = store.sole_text_successor(db, owner, original.get("request_id"))
    if not row or store.sole_text_successor(db, owner, row[0]) is not None:
        return None
    try:
        child = json.loads(row[2])
    except (TypeError, ValueError):
        return None
    return child if rejected_listing_successor_releases_order(
        store, db, owner, original, child, now) else None


def image_capacity(account, settings, model="gpt-image-2"):
    from services.owned_accounts import image_dispatch_capacity
    return min(max(0, int(settings["image_account_concurrency"])), image_dispatch_capacity(account, model))


def _live_claim_deadline(receipt, now):
    deadline = scheduling_time(receipt.get("_claim_until"))
    return deadline is not None and deadline > now


def _listing_result_lookup_only(r, now):
    # A finished listing sender may still need to find the right conversation
    # or branch. Only free the account place. Keep the original order and GET.
    if (r.get("status") != "unknown" or r.get("_source") != "internal:listing"
            or not r.get("_product_work_key") or r.get("_operation") != "text" or r.get("_route") != "chat"
            or r.get("_forward_protocol") or r.get("_submission_started") is not True
            or r.get("upstream_unfinished")
            or type(r.get("recovery_attempt")) is not int or r["recovery_attempt"] < 1):
        return False
    until = scheduling_time(r.get("_claim_until"))
    if until is None or until > now:
        return False
    reason = r.get("recovery_reason")
    if r.get("_recovery_paused") is True and reason == "REQUEST_RESULT_INCOMPLETE":
        # An older interrupted sender can retain both execution flags. An exact
        # read released capacity after the claim, before the operator paused it.
        released = scheduling_time(r.get("_result_read_capacity_released_at"))
        paused = scheduling_time(r.get("_recovery_control_updated_at"))
        return bool(released and paused and 0 < until <= released <= paused <= now
                    and r.get("recovery_phase") == "read_text_result" and recovery_lease_available(r, now)
                    and r.get("conversation_id") and r.get("request_message_id"))
    if r.get("_executing") is not False:
        return False
    if reason not in ("REQUEST_PARENT_MISMATCH", "REQUEST_BRANCH_AMBIGUOUS", "REQUEST_CONVERSATION_SCAN_INCOMPLETE"):
        if reason or r.get("original_failure_phase") != "stream_open" or r.get("conversation_id"):
            return False
    timeline = r.get("_execution_timeline")
    if not isinstance(timeline, list) or not timeline or not isinstance(timeline[-1], dict):
        return False
    end = timeline[-1]
    finished = scheduling_time(r.get("finished_at"))
    from services.text_task_service import TextTaskService
    return (end.get("stage") == "task_finished" and end.get("task_status") == "unknown"
            and finished is not None and finished > 0
            and now - finished >= TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS)


def _preparing_chat(receipt):
    """A live, fenced local preparation, before any committed send intent."""
    return (receipt.get("_route", "chat") == "chat" and receipt.get("status") == "running"
            and receipt.get("_executing") is True and bool(receipt.get("_claim_id"))
            and receipt.get("_submission_started") is False and receipt.get("_turn_reserved") is False
            and receipt.get("upstream_submission_started") is not True
            and receipt.get("upstream_outcome") in (None, "not_sent", "not_submitted"))


def image_generation_active(kind, receipt, active):
    """Count generation only; confirmed output download/save has its own work.

    An EOF, old request or suppressed recovery is not proof of generated output.
    Native image receipts persist original result IDs before downloading; wire
    image receipts persist the original turn's explicit terminal evidence.
    """
    if receipt.get("_attempt_finished_at") and not receipt.get("_executing"):
        return False
    if kind != "image" and receipt.get("_operation") != "image":
        return False
    if _preparing_chat(receipt):
        return False
    single = expected_send_count(receipt) == 1
    generated = (single and kind == "image" and receipt.get("upstream_unfinished") is False
                 and bool(receipt.get("result_file_ids") or receipt.get("result_sediment_ids"))
                 and bool(receipt.get("request_message_id")))
    ended = original_turn_ended(kind, receipt) and single
    return not (generated or ended) and (receipt.get("upstream_unfinished") is True or active)


class AccountAuthorityBusy(AdmissionLost):
    """The account view could not be verified inside a short writer window."""


class PreparedCapacityBusy(AdmissionLost):
    """A known-unsent prepared request lost the final capacity race."""


class PreparedCapacityDeferred(AdmissionLost):
    """A single prepared request retains its claim while waiting."""


class PreparedAuthorityDeferred(AccountAuthorityBusy):
    """An exact, known-unsent prepared request can recheck busy authority."""


_PREPARED_AUTHORITY_FIELDS = (
    "provider_account_identity", "provider_binding_id", "client_conversation_id",
    "conversation_id", "parent_message_id", "request_parent_message_id",
    "_submission_parent_message_id", "_input_ref", "request_message_id",
    "_product_work_key", "_product_work", "_source", "_account_resource", "_operation",
    "_route", "model", "_requested_account_identity", "_requested_account_ref", "_send_sequence",
)


def _prepared_request_hash(db, context):
    if context.kind != "text":
        return None
    row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                     (context.owner, context.request_id)).fetchone()
    return row[0] if row and isinstance(row[0], str) and row[0] else None


class ExecutionContext:
    def __init__(self, admission, kind, owner, request_id, claim, *, claimed_at=None):
        self.admission, self.kind, self.owner = admission, kind, owner
        self.request_id, self.claim = request_id, claim
        self.claimed_at = claimed_at
        self.queued_behind = frozenset()
        self.held_listing_conversation = None
        self._sender_exact_until = 0.0
        self._attempt_timing = {}
        self._send_committed = False
        self._stream_marker = None
        self._stream_events = deque(maxlen=EXECUTION_TIMELINE_LIMIT)
        self.preparation_lost = False
        self._renewal_ended = threading.Event()
        self._preparation_until = None
        if claimed_at is not None:
            self.remember_lease(claimed_at + admission.CLAIM_SECONDS)

    def remember_lease(self, expires):
        # Schedule the next renewal from the recorded lease. The durable
        # claim remains the authority before every send and renewal.
        self._preparation_until = (expires, time.monotonic() + max(0., expires - float(self.admission.clock())))

    def is_preparing(self):
        # The readback path also uses an ExecutionContext, without claimed_at.
        return self.claimed_at is not None and not self._send_committed

    def owns_sender_exact_read(self, account, conversation, message):
        """Check the foreground receipt in one short read, outside the account clock."""
        if (self.kind != "text" or not self._send_committed or self.claimed_at is None
                or self._renewal_ended.is_set() or not self.held_listing_conversation):
            return False
        try:
            from services.listing_program import current_waiting_text, owns_program_place
            from services.text_task_service import TextTaskService
            with self.admission.store.connect(busy_timeout_secs=0.1) as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN")
                row = self.admission.store.read_receipt(db, self.kind, self.owner, self.request_id) or {}
                marker = TextTaskService._missing_successor_attempt(row)
                message_ok = (row.get("request_message_id") == message and marker is None
                              or marker and marker.get("state") == "submitted"
                              and marker.get("request_message_id") == message)
                at = time.monotonic()
                now = float(self.admission.clock())
                valid = bool(row.get("_claim_id") == self.claim and row.get("status") == "running"
                    and _live_claim_deadline(row, now)
                    and row.get("_submission_started") is True and row.get("_executing") is True
                    and row.get("provider_account_identity") == account and row.get("conversation_id") == conversation
                    and message_ok and current_waiting_text(self.admission.store, db, self.owner, self.request_id, row)
                    and owns_program_place(self.admission.store, db, None, "text", self.owner, self.request_id, row))
                if valid:
                    self._sender_exact_until = at + max(0., float(row["_claim_until"]) - now)
                return valid
        except Exception:
            return False

    def check_preparation_owner(self):
        # Never acquire SQLite under the account clock. An unrelated storage
        # error stops renewal but does not revoke the last committed lease.
        if self._renewal_ended.is_set() and self.is_preparing():
            if self._preparation_until is not None:
                wall, monotonic = self._preparation_until
                remaining = min(wall - float(self.admission.clock()), monotonic - time.monotonic())
                if remaining > 0:
                    return remaining
            self.preparation_lost = True
            raise AdmissionLost("original task claim expired")

    def wait_during_preparation(self, delay):
        end = time.monotonic() + delay
        with self.admission._capacity_condition:
            self.admission._capacity_condition.wait_for(
                lambda: self._renewal_ended.is_set() or self.admission._stop.is_set(), delay)
        remaining = self.check_preparation_owner()
        if remaining is not None:
            self.admission._stop.wait(max(0., min(remaining, end - time.monotonic())))
            self.check_preparation_owner()
        return self.admission._stop.is_set()

    def begin_transport(self):
        self.check_preparation_owner()
        # Serialize the launch decision with stop(), in the actual I/O
        # thread. Neither network I/O nor receipt writes hold this lock.
        with self.admission._worker_lock:
            if not self.admission._stop.is_set():
                return
        if self._send_committed:
            # The durable intent is not proof of a safe retry.
            raise AdmissionLost("PROVIDER_STOPPING")
        self.reject_stopped_preparation()

    def reject_stopped_preparation(self):
        exc = AdmissionLost("PROVIDER_STOPPING")
        self.admission._reject_before_send(self, exc)
        raise exc

    def record_attempt_timing(self, **timing):
        """Keep local timing on this execution only; receipt writes stay unchanged."""
        for name, value in timing.items():
            if (name in {"backend_construct_secs", "binding_lock_wait_secs",
                         "final_guard_writer_wait_secs", "final_guard_transaction_secs"}
                    and isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and value >= 0):
                self._attempt_timing[name] = value

    def attempt_timing_fields(self):
        return dict(self._attempt_timing)

    def before_send(self):
        self.admission.before_send(self)
        self._send_committed = True

    def before_send_with_marker(self, *, defer_prepared_capacity=False, prepared_message_id=None,
                                prepared_authority=None, prepared_cursor=None):
        """Commit the final send fence and its pre-transport intent together."""
        entry = self.admission.before_send(self, send_call_started=True,
                                           defer_prepared_capacity=defer_prepared_capacity,
                                           prepared_message_id=prepared_message_id,
                                           prepared_authority=prepared_authority, prepared_cursor=prepared_cursor)
        self._send_committed = True
        if entry is not None:
            if (self.kind == "text" and entry.get("source") == "internal:listing"
                    and entry.get("operation") == "text"):
                self._stream_marker = entry
            logger.info({"event": "pool_execution_stage", **entry})
        return entry

    def expire_prepared_capacity(self):
        self.admission.before_send(self, force_prepared_timeout=True)

    def expire_prepared_authority(self):
        exc = AccountAuthorityBusy("account authority busy")
        self.admission._reject_before_send(self, exc)
        self._prepared_authority_rejected = True
        raise exc

    def verify_prepared_authority(self):
        self.admission.verify_prepared_authority(self)

    def image_capability_refresh(self):
        return self.admission.image_capability_refresh(self)

    def release_turn(self):
        if expected_send_count(self.receipt()) != 1:
            return  # A multi-image or unverified original may still need its turn.
        self.admission.update_claim(self, _turn_reserved=False)

    def image_slot(self, index):
        r = self.receipt()
        count = expected_send_count(r)
        if count is None or index >= count or (index and r.get("_completed_slot") != index - 1):
            raise AdmissionLost("original image sequence is not complete")
        self.admission.update_claim(self, _send_sequence=index)
        # A legacy n>1 request already owns an executing original. Delay its
        # next slot in the existing worker; never release/replay a partial send.
        if index:
            # Only the upcoming slot is preparing. The persisted prefix
            # remains submitted and must never go through a fresh claim.
            self._send_committed = False
            while True:
                if self.admission._stop.is_set():
                    self.reject_stopped_preparation()
                receipt = self.receipt()
                interval = (receipt.get("_scheduling") or {}).get("min_send_interval_seconds", 0)
                with self.admission.store.connect() as db:
                    last = self.admission.store.runtime(db, "workflow_send:" + workflow_scheduling.group(receipt), 0)
                delay = float(last) + interval - float(self.admission.clock())
                if delay <= 0 or not interval:
                    break
                self.admission._stop.wait(min(1.0, delay))

    def image_slot_complete(self, index):
        self.admission.update_claim(self, _completed_slot=index)

    def record_limit(self, evidence):
        self.admission.update_claim(self, rate_limit=evidence)

    def _stage_fields(self, receipt):
        settings = self.admission._settings()
        accepted = next((item.get("at") for item in receipt.get("_execution_timeline", [])
                         if item.get("stage") == "accepted"), receipt.get("created_ts") or receipt.get("created_at"))
        claimed = next((item.get("at") for item in receipt.get("_execution_timeline", [])
                        if item.get("stage") == "execution_claimed"), None)
        return {
            "request_ref": hashlib.sha256((self.owner + ":" + self.request_id).encode()).hexdigest()[:24],
            "account_ref": safe_account_ref(receipt.get("provider_account_identity")),
            "model": receipt.get("model"),
            "operation": receipt.get("_operation", "image" if self.kind == "image" else "text"),
            "source": receipt.get("_source"),
            "input_bytes": receipt.get("_input_bytes"),
            "queue_wait_seconds": max(0, claimed - accepted) if type(accepted) in (int, float) and type(claimed) in (int, float) else None,
            "config_revision": settings.get("revision") if isinstance(settings, dict) else None,
        }

    def append_stream_events(self, receipt):
        if self._stream_events and receipt.get("_claim_id") == self.claim:
            receipt["_execution_timeline"] = [
                *(receipt.get("_execution_timeline") or []), *self._stream_events][-EXECUTION_TIMELINE_LIMIT:]
            return True
        return False

    def record_stage(self, stage, **extra):
        """Do not queue a SQLite write between frames of a live listing reply."""
        from utils.upstream_error import safe_upstream_error
        # Only after the actual send marker has committed. The receipt, original
        # cursor, limits and outcome still use their ordinary durable writes.
        streaming = self._stream_marker is not None and stage in {
            "response_headers_received", "first_output", "stream_finished", "stream_handoff"}
        if not streaming:
            receipt = self.receipt()
        entry = {
            **(self._stream_marker if streaming else self._stage_fields(receipt)),
            "stage": str(stage), "at": time.time(),
            **{key: value for key, value in extra.items()
               if key in {"status_code", "upstream_request_id", "output_ref", "known", "task_status", "image_count",
                          "stream_end", "sse_data_count", "sse_parse_errors", "sse_error_event", "sse_error_category",
                          "sse_message_snapshot_events", "sse_terminal_assistant_events", "sse_terminal_id_events",
                          "sse_terminal_final_channel_events", "sse_terminal_parent_events",
                          "sse_terminal_direct_parent_match_events"}},
        }
        if stage == "stream_finished":
            entry.update(_safe_stream_finished_event_metadata(extra))
            detail = safe_upstream_error(extra.get("upstream_error"))
            if detail:
                entry["upstream_error"] = detail
        elif stage == "stream_handoff":
            entry.update(_safe_stream_handoff_event_metadata(extra))
        if streaming:
            self._stream_events.append(entry)
        else:
            self.append_stream_events(receipt)
            timeline = [*(receipt.get("_execution_timeline") or []), entry]
            try:
                self.admission.update_claim(self, _execution_timeline=timeline[-EXECUTION_TIMELINE_LIMIT:])
                self._stream_events.clear()
            except AdmissionLost:
                # Telemetry must never turn an expired original into a retry.
                pass
        # The owner-scoped receipt holds the redacted reason. Global operational
        # logs keep structural evidence only, not even sanitized message text.
        logger.info({"event": "pool_execution_stage", **{k: v for k, v in entry.items() if k != "upstream_error"}})
        return entry

    def record_outcome(self):
        receipt = self.receipt()
        status = receipt.get("status")
        if status not in {"success", "succeeded", "failed", "error", "unknown", "cancelled"}:
            return
        if (receipt.get("upstream_outcome") == "generated" and status == "error"
                and (receipt.get("result_file_ids") or receipt.get("result_sediment_ids"))):
            return  # Output download is unfinished, not a failed generation.
        outcome = "succeeded" if status in {"success", "succeeded"} else "unknown" if status == "unknown" or receipt.get("upstream_unfinished") is True or receipt.get("upstream_outcome") == "unknown" else "failed"
        attempt = _resumed_listing_attempt(receipt) if self.kind == "text" else None
        events = attempt if attempt is not None else receipt.get("_execution_timeline", [])
        if any(item.get("stage") == "task_finished" and item.get("task_status") == outcome for item in events):
            return
        images = len(receipt["data"]) if outcome == "succeeded" and self.kind == "image" and isinstance(receipt.get("data"), list) else None
        if outcome == "succeeded" and receipt.get("_operation") == "image" and type(receipt.get("_completed_slot")) is int:
            images = receipt["_completed_slot"] + 1
        self.record_stage("task_finished", task_status=outcome, image_count=images)

    def log_fields(self):
        r = self.receipt()
        settings = self.admission._settings()
        return {"model": r.get("model"), "operation": r.get("_operation", "image" if self.kind == "image" else "text"),
                "retained_input_bytes": r.get("_input_bytes"), "send_sequence": r.get("_send_sequence", 0),
                "route": r.get("_route", "chat"), "source": r.get("_source"),
                "config_revision": settings.get("revision") if isinstance(settings, dict) else None,
                "account_ref": safe_account_ref(r.get("provider_account_identity"))}

    def receipt(self):
        with self.admission.store.connect() as db:
            return self.admission.store.read_receipt(db, self.kind, self.owner, self.request_id)

    def selected_account(self):
        identity = self.receipt().get("provider_account_identity")
        return next((a for a in self.admission._rows() if a.get("provider_account_identity") == identity), None)

    def terminal(self, known):
        self.admission.update_claim(self, _upstream_terminal=bool(known), _turn_reserved=not known)
        self.record_stage("upstream_terminal", known=bool(known))


class PoolAdmission:
    CLAIM_SECONDS = 30.0
    # Heartbeat writes must never consume the store's normal 30-second writer
    # wait: a queued admission transaction would then outlive this claim.
    CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS = 0.25
    CLAIM_HEARTBEAT_RETRY_SECS = 0.25
    WRITER_ACCOUNT_WAIT_SECS = 0.05
    # Existing text executor's retained-input protection; waiting inputs live
    # on disk. This is an execution memory ceiling, not an account/user budget.
    MAX_ACTIVE_INPUT_BYTES = 256 * 1024 * 1024

    def __init__(self, store: TaskStore, accounts, *, clock=time.time,
                 settings=None, model_types=None, pacing=None, codex=None, text_workers=None):
        self.store, self.accounts, self.clock = store, accounts, clock
        self.settings = settings
        self.model_types = model_types
        self.pacing = pacing
        self.codex = codex
        if codex is not None:
            codex.admission = self
        self.text_workers = text_workers
        self.handlers = {}
        self.recoveries = {}
        self.dependent_recovery = None
        self._recovery_thread = None
        # A local I/O bound, not an upstream concurrency or rate limit. Waiting
        # originals stay in the existing store, never in an executor queue.
        self._original_read_slots = threading.BoundedSemaphore(4)
        self._dashboard_lock = threading.Lock()
        self._dashboard_read = None
        self._original_read_lock = threading.Lock()
        self._original_reads = set()
        # In-process only: two simultaneous API calls for one original must
        # not each queue a private advanced preaccept ticket and duplicate the
        # fresh GET. Durable receipt idempotency remains the process-restart
        # boundary; this set is never a recovery or persistence mechanism.
        self._advanced_preaccept_waits = set()
        # A durable FIFO ticket belongs to one dispatcher instance.  The
        # original request identity remains part of its hash, while an expired
        # worker/restart falls back to the queue's existing short expiry.
        self._original_read_ticket_nonce = uuid.uuid4().hex
        # The reader slots are shared across accounts.  Remember the last
        # account selected so a large, overdue historical backlog on one
        # account cannot keep every other due original behind its first rows.
        # This is only an in-process scheduling cursor; receipt retry clocks
        # remain the durable recovery ordering.
        self._recovery_account_cursor = None
        # Prefer reads that can free capacity, but give released originals a
        # turn after three successful admissions on their own account. Scans
        # and failed reservations do not consume or reset this volatile budget.
        self._recovery_contributor_streak = {}
        self._last_read_held_place = set()
        # An initial capacity-recovery head start must not permanently exclude
        # an account that has only released originals and cannot earn a streak.
        self._recovery_contributor_warmup = 0
        # Scoped to one recovery scan. A shared FIFO block must not let a
        # later lane create a new future ticket before the next scan applies
        # the current-vs-history priority again.
        self._recovery_fifo_scan = threading.local()
        self._event = threading.Event()
        self._idle_empty = False  # advisory only; SQLite still owns every claim
        self._capacity_condition = threading.Condition()
        self._capacity_generation = 0
        self._stop = threading.Event()
        # Serialize the last launch with shutdown. The process must not
        # finish while an admitted request is still saving its receipt.
        self._worker_lock = threading.RLock()
        self._listing_uploads = {}
        self._held_wakes = None
        self._workers = set()
        # Local hint for speculative preparation only. SQLite and the
        # account guard still decide every actual capacity reservation.
        self._checking_send = set()
        self._thread = None
        self.listing_executor = None
        self._next_codex_probe = 0.0
        self._next_image_probe = 0.0
        self._quota_checks = {}
        self._prefetch_observation = None
        self._quota_exclusive = frozenset()
        if hasattr(self.accounts, "bind_capacity_watcher"):
            self.accounts.bind_capacity_watcher(self.wake, self._quota_watch_held)
        self._image_probe_index = 0
        self._image_refresh_lock = threading.Lock()
        self._image_refresh_thread = None
        self._codex_probe_index = 0
        self._preparation_probe_index = 0

    def register(self, kind, handler):
        self.handlers[kind] = handler

    def wake(self):
        self._event.set()
        with self._capacity_condition:
            self._capacity_generation += 1
            self._capacity_condition.notify_all()

    def capacity_generation(self):
        with self._capacity_condition:
            return self._capacity_generation

    def wait_capacity(self, generation, timeout):
        with self._capacity_condition:
            self._capacity_condition.wait_for(
                lambda: self._capacity_generation != generation or self._stop.is_set(), timeout)

    def _start_worker(self, name, function, *args):
        def run():
            try:
                function(*args)
            finally:
                with self._worker_lock:
                    self._workers.discard(worker)

        with self._worker_lock:
            if self._stop.is_set():
                return None
            worker = threading.Thread(target=run, name=name, daemon=True)
            self._workers.add(worker)
            try:
                worker.start()
            except BaseException:
                self._workers.discard(worker)
                raise
            return worker

    def start(self):
        with self._worker_lock:
            if self._thread is None:
                self._thread = self._start_worker("original-task-admission", self._loop)
                if self.listing_executor is not None:
                    self._start_worker("listing-continuations", self.listing_executor.run)

    def stop(self, *, timeout=2.0):
        with self._worker_lock:
            self._stop.set()
            self._listing_uploads.clear()
            workers = tuple(self._workers)
            if self.listing_executor is not None:
                self.listing_executor.signal.set()
        self.wake()
        # Use one budget across all writers. A timed-out caller can join the
        # same workers later. Never detach their store or replace their claims.
        deadline = None if timeout is None else time.monotonic() + timeout
        for worker in workers:
            # A bounded stop must not spend its whole budget on an
            # observational refresh. The lifespan drain also joins that
            # producer, after asking its account clocks to wake.
            if worker is self._image_refresh_thread and deadline is not None:
                continue
            if worker is not threading.current_thread():
                worker.join(None if deadline is None else max(0, deadline - time.monotonic()))
        return not any(worker.is_alive() for worker in workers)

    def _loop(self):
        # One read-only observer sees commits made by all SQLite connections.
        # PRAGMA data_version does not hold an open read transaction.
        try:
            with self.store.connect() as observer:
                self._loop_observing(observer)
        except (sqlite3.Error, OSError) as exc:
            if self._stop.is_set():
                return
            logger.warning({"event": "task_admission_unavailable", "layer": "provider",
                            "phase": "idle_observer", **sqlite_diagnostics(exc)})
            # A failed observer never suppresses planning. Retain the bounded
            # poll until restart rather than depending on an invalid hint.
            self._loop_observing(None)

    def _loop_observing(self, observer):
        restore = None if getattr(self, "listing_text", None) is not None else deque()
        idle_version, idle_until = None, 0.0
        notified = True
        while not self._stop.is_set():
            self._event.clear()
            version = observer.execute("PRAGMA data_version").fetchone()[0] if observer else None
            if (observer and self._idle_empty and restore is not None and not restore and not notified
                    and version == idle_version and time.monotonic() < idle_until):
                notified = self._event.wait(5.0)
                continue
            try:
                self._start_image_capability_refresh()
                # Model catalog discovery for queued first sends is bounded,
                # but it can still take a synchronous wait in ``claim_next``.
                # Unknown originals never need that discovery, so give their
                # independent read dispatcher its turn before entering the
                # allocation loop.
                if self._recovery_thread is None or not self._recovery_thread.is_alive():
                    self._recovery_thread = self._start_worker("original-result-read", self._recovery_loop)
                if restore is None or restore:
                    # One old notification per ordinary allocation pass. A
                    # busy writer or bad row cannot hold up other products.
                    candidate = None
                    try:
                        from services.listing_sequence import recovered_answer_tails, restore_recovered_answer
                        if restore is None:
                            restore = deque(recovered_answer_tails(self.store))
                        if restore:
                            candidate = restore.popleft()
                            restore_recovered_answer(self.store, candidate, self._stop)
                    except Exception as exc:
                        from utils.log import logger
                        if sqlite_writer_busy(exc):
                            if candidate is not None:
                                restore.append(candidate)
                        else:
                            if restore is None:
                                restore = deque()
                            logger.warning({"event": "task_admission_unavailable", "layer": "provider",
                                            "phase": "listing_restore", **sqlite_diagnostics(exc)})
                while not self._stop.is_set():
                    claims = background_read(self.claim_ready, self._stop)()
                    if not claims:
                        break
                    self._launch_claims(claims)
            except Exception as exc:
                if self._stop.is_set() and isinstance(exc, BackgroundReadStopped):
                    return
                # Invalid snapshots/storage are not permission to bypass
                # admission. The existing receipt remains queryable.
                from utils.log import logger
                logger.warning({"event": "task_admission_unavailable", "layer": "provider", "phase": "claim",
                                **sqlite_diagnostics(exc)})
            # Record the version only if no commit raced with the full plan.
            # A changed database is rechecked within five seconds even if its
            # process could not deliver a local notification. The longer
            # fallback also protects against an observer or notification loss.
            after = observer.execute("PRAGMA data_version").fetchone()[0] if observer else None
            if observer and self._idle_empty and after == version:
                idle_version, idle_until = after, time.monotonic() + 30.0
            else:
                idle_version = None
            # Active waits keep their original one-second cadence.
            delay = 5.0 if self._idle_empty and not restore else 1.0
            notified = self._event.wait(delay)

    def _launch_claims(self, claims):
        """After commit, hand off every lease or return its unsent original."""
        pending = deque(claims)
        try:
            while pending and not self._stop.is_set():
                if self._start_worker("original-task-execute", self.execute, pending[0]) is None:
                    break
                pending.popleft()
        finally:
            reason = "PROVIDER_STOPPING" if self._stop.is_set() else "EXECUTION_START_FAILED"
            failed = 0
            for claim in pending:
                try:
                    self._reject_before_send(claim, AdmissionLost(reason))
                except Exception as exc:
                    # Do not undo the claim outside its own transaction. Its
                    # lease remains recoverable, and siblings still get a turn.
                    failed += 1
                    if failed == 1:
                        diagnostics = sqlite_diagnostics(exc)
            if failed:
                logger.warning({"event": "task_admission_unavailable", "layer": "provider",
                                "phase": "release_unstarted", "count": failed, **diagnostics})

    def _recovery_loop(self):
        """Scan due original results independently of first-send admission."""
        while not self._stop.is_set():
            try:
                self.recover_one(background=True)
            except Exception as exc:
                # A malformed or transiently unreadable recovery candidate
                # must not stop later due originals while claim admission is
                # busy.  Preserve its receipt; the next bounded scan retries.
                from utils.log import logger
                logger.warning({"event": "task_admission_unavailable", "layer": "provider", "phase": "recovery",
                                **sqlite_diagnostics(exc)})
            # Keep the existing one-second recovery cadence even when wakeups
            # or a continuously productive claim loop are busy.
            if self._stop.wait(1.0):
                return

    def _acquire_original_read(self, kind, owner, request_id, receipt, *, require_text_reservation=False,
                               diagnostic=None, reservation_scope=None, max_ticket_wait_seconds=None,
                               reservation_owner=None, private_tickets=None):
        def deferred(reason, **fields):
            # Optional advanced-preaccept diagnostics only observe this exact
            # branch. Background recovery leaves `diagnostic` unset and emits
            # nothing; admission semantics remain the existing return values.
            if isinstance(diagnostic, dict):
                diagnostic.update(reason=reason, **fields)
            return False

        if self._stop.is_set():
            return deferred("stopped")
        # Do not fill the local workers with known pacing waits. The transport
        # still checks the same persisted clock immediately before its GET.
        with self._bounded_account_guard(max_wait_seconds=max_ticket_wait_seconds):
            account = next((dict(a) for a in self._rows()
                            if a.get("provider_account_identity") == receipt.get("provider_account_identity")), None)
        if self._stop.is_set():
            return deferred("stopped")
        if require_text_reservation and (
                self.pacing is not None or account is None or account.get("managed_disabled")
                or account.get("status") in {"禁用", "异常"}):
            if isinstance(diagnostic, dict):
                diagnostic["reason"] = ("configured_pacing" if self.pacing is not None else "account_unavailable")
            return NotImplemented
        owner_material = self._original_read_ticket_nonce + "\0" + kind + "\0" + owner + "\0" + request_id
        if reservation_scope == "advanced-preaccept":
            if not isinstance(reservation_owner, str) or not reservation_owner:
                return deferred("ticket_invalid")
            # Keep the historical owner byte-for-byte for ordinary recovery.
            # An advanced call owns a private ticket for its bounded lifetime,
            # so concurrent calls cannot release each other's reservation.
            owner_material = (self._original_read_ticket_nonce + "\0advanced-preaccept\0" + reservation_owner
                              + "\0" + kind + "\0" + owner + "\0" + request_id)
        read_owner = "original-result:" + hashlib.sha256(
            owner_material.encode()
        ).hexdigest()[:24]
        reserve_text_read = kind == "text" and account is not None and self.pacing is None

        def release_read_ticket():
            if reserve_text_read:
                from services.account_request_pacing import release_account_original_read
                release_account_original_read(account, read_owner)

        # Keep the private ticket tied to the exact clock that issued it.
        # Re-reading a changed catalog during cleanup can strand an old FIFO
        # head or wait on the same busy file after the call already timed out.
        if private_tickets is not None and reserve_text_read:
            private_tickets[account_clock_key(account)] = release_read_ticket

        key = physical_conversation_key(receipt)
        if key is None:
            account_key = receipt.get("provider_account_identity") or receipt.get("provider_binding_id")
            client_conversation = receipt.get("client_conversation_id")
            key = ((account_key, client_conversation) if account_key and client_conversation
                   else (kind, owner, request_id))
        with self._original_read_lock:
            # Check before booking: another receipt for this physical read
            # must not leave an unused FIFO head after the active GET starts.
            if key in self._original_reads:
                if reservation_scope == "advanced-preaccept" and reserve_text_read:
                    # This call already owns a private ticket.  Renew that
                    # ticket while the earlier physical GET finishes, but do
                    # not acquire a local slot or begin a concurrent read.
                    # `allow_new=False` is important: a newly arriving caller
                    # keeps the historical physical-read deferral behavior.
                    from services.account_request_pacing import reserve_account_original_read
                    retained = {}
                    retained_turn = reserve_account_original_read(
                        account, read_owner, allow_new=False, diagnostic=retained,
                        max_ticket_wait_seconds=max_ticket_wait_seconds,
                        allow_wait_behind=True,
                    )
                    if retained_turn:
                        # A due head succeeds without a diagnostic projection;
                        # preserve its private-ticket evidence for the bounded
                        # physical-read wait below.
                        retained.update(ticket_state="own", ticket_retained=True,
                                        fifo_position=1, read_due_in_ms=0)
                    if retained.get("ticket_state") == "own" and retained.get("ticket_retained") is True:
                        return deferred("physical_read_inflight", **{
                            key: value for key, value in retained.items() if key != "reason"
                        })
                return deferred("physical_read_inflight")
            if account is not None:
                if account.get("managed_disabled") or account.get("status") in {"禁用", "异常"}:
                    release_read_ticket()
                    return deferred("account_unavailable", ticket_retained=False)
                if reserve_text_read:
                    from services.account_request_pacing import reserve_account_original_read
                    # Nonblocking account lock; no reader slot is held until
                    # this original is at the FIFO head and its clock is due.
                    scan_blocked = getattr(self._recovery_fifo_scan, "blocked_accounts", None)
                    account_key = (account.get("provider_account_identity") or account.get("provider_binding_id")
                                   or f"{kind}:{owner}:{request_id}")
                    if not reserve_account_original_read(
                            account, read_owner,
                            allow_new=scan_blocked is None or account_key not in scan_blocked,
                            diagnostic=diagnostic,
                            max_ticket_wait_seconds=(max_ticket_wait_seconds
                                                     if reservation_scope == "advanced-preaccept" else None),
                            allow_wait_behind=reservation_scope == "advanced-preaccept"):
                        if scan_blocked is not None:
                            scan_blocked.add(account_key)
                        return False
                else:
                    now = float(self.clock())
                    if self.pacing:
                        pacing = self.pacing(account, now)
                    else:
                        # Image recovery owns a separate asynchronous worker;
                        # retain its existing clock gate and owner lifetime.
                        from services.account_request_pacing import account_pacing_snapshot
                        pacing = account_pacing_snapshot(account, now, include_turn=False,
                                                         include_conversation_read=True)
                    if pacing.get("next_at") is None or pacing["next_at"] > now:
                        return deferred("clock_not_due")
            if not self._original_read_slots.acquire(blocking=False):
                release_read_ticket()
                return deferred("local_slot_busy", ticket_retained=False)
            self._original_reads.add(key)

        def release():
            release_read_ticket()
            with self._original_read_lock:
                self._original_reads.discard(key)
                self._original_read_slots.release()
            self.wake()
        return read_owner if reserve_text_read else None, release

    @staticmethod
    def _run_original_read(permit, function, owner, request_id):
        read_owner, release = permit
        try:
            with reserving_original_read(read_owner):
                return function(owner, request_id)
        finally:
            release()

    def read_original_if_ready(self, owner, request_id, function, receipt, *, diagnostic=None,
                               reservation_scope=None, wait_for_ready_seconds=None):
        """Explicit reads share background FIFO admission before claiming work.

        False means deferred without touching the receipt. NotImplemented
        retains the legacy recovery path for accounts/adapters this scheduler
        cannot pre-admit. Ordinary deferred callers leave their dormant FIFO
        ticket for the background dispatcher to adopt. The advanced preaccept
        scope instead owns a short-lived private ticket for this one bounded
        call, so it can carry a fresh-read edge through account backoff.
        """
        bounded_wait = None
        if reservation_scope == "advanced-preaccept":
            if (type(wait_for_ready_seconds) not in (int, float)
                    or isinstance(wait_for_ready_seconds, bool)
                    or not math.isfinite(wait_for_ready_seconds)):
                raise ValueError("advanced preaccept wait must be finite")
            bounded_wait = min(_ADVANCED_PREACCEPT_MAX_WAIT_SECONDS,
                               max(0.0, float(wait_for_ready_seconds)))
        deadline = time.monotonic() + bounded_wait if bounded_wait is not None else None
        # A stable ticket is private to this call, not to the fixed child.
        # That lets its finally block release only its own unconsumed ticket
        # when a concurrent same-child caller loses the race or is stopped.
        reservation_owner = uuid.uuid4().hex if deadline is not None else None
        wait_key = None
        private_tickets = {} if deadline is not None else None
        if deadline is not None:
            wait_key = physical_conversation_key(receipt)
            if wait_key is None:
                account_key = receipt.get("provider_account_identity") or receipt.get("provider_binding_id")
                client_conversation = receipt.get("client_conversation_id")
                wait_key = ((account_key, client_conversation) if account_key and client_conversation
                            else ("text", owner, request_id))
            with self._original_read_lock:
                if wait_key in self._advanced_preaccept_waits:
                    if isinstance(diagnostic, dict):
                        diagnostic.update(reason="physical_read_inflight", ticket_retained=False)
                    return False
                self._advanced_preaccept_waits.add(wait_key)
        try:
            while True:
                observed = {}
                try:
                    permit = self._acquire_original_read(
                        "text", owner, request_id, receipt, require_text_reservation=True,
                        diagnostic=observed,
                        reservation_scope=reservation_scope,
                        max_ticket_wait_seconds=(max(0.0, deadline - time.monotonic())
                                                 if deadline is not None else None),
                        reservation_owner=reservation_owner, private_tickets=private_tickets,
                    )
                except AccountAuthorityBusy:
                    if isinstance(diagnostic, dict):
                        diagnostic.update(reason="account_authority_busy")
                    return False
                if permit is NotImplemented:
                    if isinstance(diagnostic, dict):
                        diagnostic.update(observed)
                    return NotImplemented
                if permit:
                    return self._run_original_read(permit, function, owner, request_id)
                due_ms = observed.get("read_due_in_ms")
                remaining_ms = int(max(0.0, deadline - time.monotonic()) * 1000) if deadline is not None else 0
                waitable = (deadline is not None and observed.get("ticket_state") == "own"
                            and observed.get("ticket_retained") is True
                            and observed.get("reason") in {"clock_not_due", "fifo_not_head", "physical_read_inflight"}
                            and observed.get("fifo_position") in {1, 2}
                            and type(due_ms) is int and 0 <= due_ms <= remaining_ms)
                if not waitable:
                    if isinstance(diagnostic, dict):
                        diagnostic.update(observed)
                    return False
                # A ticket behind one existing reader must allow its bounded
                # GET to release the head.  The grace is outside all reader
                # slots and cannot exceed this call's bounded deadline.
                wait_seconds = min(max(0.001, due_ms / 1000.0) +
                                   (5.0 if observed.get("reason") in {"fifo_not_head", "physical_read_inflight"}
                                    else 0.0),
                                   _ADVANCED_PREACCEPT_RENEW_SECONDS,
                                   max(0.0, deadline - time.monotonic()))
                if wait_seconds <= 0 or self._stop.wait(wait_seconds):
                    if isinstance(diagnostic, dict):
                        diagnostic.update(reason="stopped", ticket_retained=True)
                    return False
        finally:
            if private_tickets is not None:
                try:
                    for release in private_tickets.values():
                        release()
                finally:
                    with self._original_read_lock:
                        self._advanced_preaccept_waits.discard(wait_key)

    def _dispatch_original_read(self, kind, owner, request_id, function, receipt):
        permit = self._acquire_original_read(kind, owner, request_id, receipt,
                                             require_text_reservation=getattr(function, "requires_account", False))
        if permit is NotImplemented or not permit:
            return False

        def run():
            try:
                self._run_original_read(permit, function, owner, request_id)
            except Exception:
                pass  # The original handler persists the bounded failure.
        try:
            worker = self._start_worker("original-result-io", run)
        except Exception:
            permit[1]()
            raise
        if worker is None:
            permit[1]()
            return False
        return True

    def recover_one(self, *, background=False):
        now = float(self.clock())
        candidates = {}
        def collect_completion(kind, owner, request_id, function, receipt):
            # Completion retains its own eligibility and callback, including
            # permitted rechecks of ended attempts. It must share scheduling
            # with ordinary reads rather than always taking the next FIFO turn.
            due_at = scheduling_time(receipt.get("_completion", {}).get("next_at", 0))
            if due_at is not None:
                candidates[(kind, owner, request_id)] = (kind, owner, request_id, function, receipt, due_at)
            return False
        lifecycle = getattr(self, "work_lifecycle", None)
        if background and lifecycle is not None:
            # Its existing bounded, per-account workers must get a chance even
            # while there is a continuous backlog of original result reads.
            lifecycle.process_one(background=True)
        completion = getattr(self, "generation_completion", None)
        if completion is not None:
            if background:
                completion.process_one(dispatch=collect_completion)
            else:
                completion.process_one()
        with self.store.connect() as db:
            # Recovery needs all text lineage to recognize a transferred empty
            # root, but must keep the existing status prefilter for potentially
            # large, completed image payloads.
            # Metadata, parent hashes and any required saved result must agree.
            # A deferred read transaction leaves the writer available.
            db.execute("BEGIN")
            text_receipts, hashes = self.store.recovery_text_snapshot(db)
            if background:
                held_turns = _held_listing_turns(self.store, db) if self.listing_executor is not None else {}
                links = _verified_incomplete_compact_links(text_receipts, hashes)
                verified_current_incomplete_leaves = _verified_current_incomplete_leaves(links)
                verified_saved_incomplete_successor_parents = _verified_saved_incomplete_successor_parents(links)
            image_receipts = list(self.store.recovery_images(db))
            dependent = []
            if self.dependent_recovery is not None:
                queued_keys = {r.get("_product_work_key") for _, _, _, r in text_receipts
                               if r.get("status") == "queued" and isinstance(r.get("_product_work_key"), str)
                               and r.get("_product_work_key")}
                stopped = [(owner, request_id, receipt) for _, owner, request_id, receipt in text_receipts
                           if receipt.get("_attempt_finished_at") and receipt.get('upstream_outcome') == 'unknown'
                           and receipt.get('_dependent_original_read') is None
                           and isinstance(receipt.get("_product_work_key"), str)
                           and receipt.get("_product_work_key") in queued_keys]
                # Text lineage is already in memory. Read only image metadata
                # that can occupy one of the same physical conversations.
                conversations = {row.get("conversation_id") for _, _, row in stopped
                                 if isinstance(row.get("conversation_id"), str) and row["conversation_id"]}
                by_conversation = {}
                if conversations:
                    for entry in text_receipts:
                        conversation = entry[3].get("conversation_id")
                        if isinstance(conversation, str) and conversation in conversations:
                            by_conversation.setdefault(physical_conversation_key(entry[3]), []).append(entry)
                    for entry in self.store.unfinished_image_turns(db, conversations):
                        by_conversation.setdefault(physical_conversation_key(entry[3]), []).append(entry)
                for owner, request_id, receipt in stopped:
                    try:
                        child = dependent_waiting_child(self.store, db, owner, receipt, now,
                            projected_rows=by_conversation.get(physical_conversation_key(receipt), ()))
                    except (ValueError, TypeError, KeyError):
                        continue
                    if child:
                        dependent.append((owner, request_id, receipt, child, receipt["_attempt_finished_at"]))
            receipts = text_receipts + image_receipts
            from services.text_task_service import TextTaskService
            rows = []
            for row in receipts:
                kind, owner, request_id, receipt = row
                if (background and kind == "image" and receipt.get("_attempt_finished_at")
                        and held_turns and self.listing_executor is not None):
                    from services.listing_program import due_held_image_original
                    check = due_held_image_original(self.store, db, owner, request_id, receipt, now, held=held_turns)
                    if check:
                        def read_held_image(o, rid):
                            return self.listing_executor.images.resume_poll(
                                {"id": o, "role": "user"}, rid, _held_original=True)
                        candidates.setdefault((kind, owner, request_id), (
                            kind, owner, request_id, read_held_image, receipt, check[1]))
                        continue
                if (receipt.get("status") not in {"unknown", "failed", "error"}
                        and not (kind == "text" and TextTaskService._completed_reserved_original_recheck(receipt, now))):
                    continue
                if (kind == "text" and receipt.get("_attempt_finished_at") and receipt.get("_listing_program")
                        and "text" in self.recoveries):
                    from services.listing_program import due_program_original
                    try:
                        check = due_program_original(self.store, db, row[1], row[2], receipt, now)
                    except (KeyError, ValueError, TypeError, AttributeError):
                        check = None
                    if check:
                        dependent.append((row[1], row[2], receipt, None, check[1]))
                        continue
                raw = TextTaskService._recovery_due_at(receipt) if kind == "text" else receipt.get("next_poll_at")
                due_at = scheduling_time(raw, missing=0.0)
                if due_at is not None and due_at <= now:
                    # An interrupted read without a next clock is due now. It
                    # must not jump ahead of every older, already due retry
                    # on this account just because its missing clock sorts as 0.
                    if (background and kind == "text" and raw is None
                            and receipt.get("_source") == "internal:listing"
                            and TextTaskService._normal_sent_chat_result_recovery(receipt)):
                        observed = scheduling_time(receipt.get("updated_at"))
                        if observed is not None and 0 < observed <= now:
                            due_at = observed
                    rows.append((due_at, row))
            _, transferred_empty_turns = self._empty_turn_transfers(receipts)
        # Use the existing persisted retry timestamps. A short-backoff legacy
        # scan must not monopolize recovery ahead of other overdue originals.
        # Missing/zero retry times are immediately due. Image created_at is a
        # formatted string, so it must not enter this numeric retry ordering.
        rows.sort(key=lambda entry: entry[0])
        for due_at, (kind, owner, request_id, r) in rows:
            saved_image = kind == "image" and bool(r.get("result_file_ids") or r.get("result_sediment_ids") or pending_image_result_ids(r))
            compatibility_recheck = (kind == "text"
                                     and TextTaskService._completed_reserved_original_recheck(r, now))
            if (recovery_suppressed(r) or r.get("_recovery_paused") is True
                    or r.get("_attempt_finished_at") and not saved_image and not compatibility_recheck):
                continue
            if kind not in self.recoveries or original_lookup_gap(r, kind):
                continue
            if r.get("_forward_protocol"):
                from services.durable_forward import chat_recovery_supported
                if not chat_recovery_supported(r):
                    continue
            if kind == "text":
                from services.text_task_service import TextTaskService
                gallery_read = TextTaskService._gallery_read_pending(r)
                due = ((unknown_text_result(r) or compatibility_recheck or gallery_read)
                       and r.get("provider_binding_id") and TextTaskService._recovery_due(r, now))
                if due and gallery_read:
                    from services.product_work import admission_control
                    with self.store.connect() as db:
                        parent = self.store.runtime(db, r["_product_work_key"])
                    due = parent and admission_control(parent)["state"] == "active"
            else:
                due = image_original_recovery_pending(r)
            if due:
                if background:
                    # Keep completion's callback if both paths select this
                    # exact request; one scan must not advance it twice.
                    candidates.setdefault((kind, owner, request_id), (
                        kind, owner, request_id, self.recoveries[kind], r, due_at))
                    continue
                try:
                    self.recoveries[kind](owner, request_id)
                except Exception:
                    pass  # Original read handlers retain bounded retry evidence.
                return
        for owner, request_id, receipt, child, due_at in dependent:
            ended = scheduling_time(due_at)
            if ended is None or not recovery_lease_available(receipt, now):
                continue
            def read_dependent(current_owner, current_id, child_id=child):
                if child_id is None:
                    return self.recoveries["text"](current_owner, current_id)
                return self.dependent_recovery(current_owner, current_id, child_id)
            read_dependent.requires_account = True
            if background:
                candidates.setdefault(("text", owner, request_id), (
                    "text", owner, request_id, read_dependent, receipt, ended))
            else:
                try:
                    permit = self._acquire_original_read("text", owner, request_id, receipt,
                                                         require_text_reservation=True)
                except AccountAuthorityBusy:
                    return
                if permit is not NotImplemented and permit:
                    self._run_original_read(permit, read_dependent, owner, request_id)
                    return
        if background:
            self._dispatch_recovery_candidates(
                candidates.values(), transferred_empty_turns, now, held_turns=held_turns,
                verified_current_incomplete_leaves=verified_current_incomplete_leaves,
                verified_saved_incomplete_successor_parents=verified_saved_incomplete_successor_parents)
        if not background and lifecycle is not None:
            lifecycle.process_one(background=True)

    def _dispatch_recovery_candidates(self, candidates, transferred_empty_turns, now,
                                      *, held_turns=None, verified_current_incomplete_leaves=frozenset(),
                                      verified_saved_incomplete_successor_parents=frozenset()):
        from services.text_task_service import TextTaskService

        def recovery_priority(candidate):
            # Retain the existing capacity-release proofs. Priority never
            # changes occupancy, original ownership, or recovery eligibility.
            kind, owner, request_id, _, receipt, _ = candidate
            if kind != "text" or not unresolved_result(kind, receipt):
                return 1
            status = receipt.get("status")
            active = status == "running" or not receipt.get("_attempt_finished_at")
            wait_ended = (receipt.get("_route", "chat") == "chat"
                          and receipt.get("_operation", "text") == "text"
                          and not receipt.get("_forward_protocol")
                          and status == "failed"
                          and receipt.get("error_code") == "RESULT_UNRECOVERABLE"
                          and receipt.get("upstream_outcome") == "unknown"
                          and type(receipt.get("_execution_wait_ended_at")) in (int, float)
                          and math.isfinite(receipt["_execution_wait_ended_at"]))
            released = (receipt.get("_turn_reserved") is False
                        and TextTaskService._verified_retryable_empty(receipt))
            # A bounded exact-result GET failure releases local Chat capacity,
            # but establishes nothing about whether the upstream turn remains
            # active.  Keep that original in the contributor lane; only a
            # qualified stalled observation proves it belongs with released
            # history for scheduling.
            stalled = TextTaskService._qualified_stalled_incomplete_capacity_boundary(receipt, now)
            return 0 if (active and (owner, request_id) not in transferred_empty_turns
                         and not original_turn_ended(kind, receipt)
                         and not wait_ended and not released
                         and (not stalled
                              or (owner, request_id) in verified_current_incomplete_leaves
                              or (owner, request_id) in verified_saved_incomplete_successor_parents)) else 1

        by_account = {}
        for candidate in sorted(candidates, key=lambda candidate: candidate[-1]):
            kind, owner, request_id, _, receipt, _ = candidate
            # A receipt-owning reader already renews this durable lease while
            # its GET is in flight. Completion shares the same exclusion.
            if kind == "text" and not recovery_lease_available(receipt, now):
                continue
            account = (receipt.get("provider_account_identity") or receipt.get("provider_binding_id")
                       or f"{kind}:{owner}:{request_id}")
            product = receipt.get("_product_work_key")
            held = bool(held_turns and isinstance(product, str)
                        and held_turns.get((account, product)) == (kind, owner, request_id))
            lane = by_account.setdefault(account, ({}, {}))[recovery_priority(candidate)]
            lane.setdefault(held, deque()).append(candidate)
        accounts = list(by_account)
        if self._recovery_account_cursor in accounts:
            start = (accounts.index(self._recovery_account_cursor) + 1) % len(accounts)
            accounts = accounts[start:] + accounts[:start]

        missing = object()
        previous_blocked = getattr(self._recovery_fifo_scan, "blocked_accounts", missing)
        self._recovery_fifo_scan.blocked_accounts = set()
        try:
            image_dispatched = False
            # Snapshot the one-time head start at scan entry. Thereafter all due
            # accounts share rotation; mixed accounts retain their own 3:1 bias.
            include_released_accounts = self._recovery_contributor_warmup >= _ORIGINAL_READ_CONTRIBUTOR_BURST
            while True:
                preferred = []
                for account in accounts:
                    contributing, released = by_account[account]
                    if released and self._recovery_contributor_streak.get(account, 0) >= _ORIGINAL_READ_CONTRIBUTOR_BURST:
                        preferred.append((account, 1))
                    elif contributing:
                        preferred.append((account, 0))
                    elif released and include_released_accounts:
                        preferred.append((account, 1))
                if not preferred:
                    preferred = [(account, 1) for account in accounts if by_account[account][1]]
                if not preferred:
                    return
                # One candidate per account per round preserves account rotation.
                # Reevaluate after each round so even a single burst-capable scan
                # cannot admit a fourth contributor ahead of its released original.
                for account, priority in preferred:
                    # A held product should not wait behind a whole backlog of
                    # old GETs. Alternate within this account and priority only,
                    # keeping due order for each group and the existing 3:1 split.
                    lane = by_account[account][priority]
                    turn = (account, priority)
                    held = True in lane and (False not in lane or turn not in self._last_read_held_place)
                    kind, owner, request_id, function, receipt, _ = lane[held].popleft()
                    if not lane[held]:
                        del lane[held]
                    # Image recovery owns a separate async worker; retain its
                    # one-dispatch-per-scan cadence.
                    if kind == "image" and image_dispatched:
                        continue
                    if self._dispatch_original_read(kind, owner, request_id, function, receipt):
                        if held:
                            self._last_read_held_place.add(turn)
                        else:
                            self._last_read_held_place.discard(turn)
                        if kind == "image":
                            image_dispatched = True
                        self._recovery_account_cursor = account
                        self._recovery_contributor_streak[account] = (
                            min(_ORIGINAL_READ_CONTRIBUTOR_BURST,
                                self._recovery_contributor_streak.get(account, 0) + 1)
                            if priority == 0 else 0)
                        if priority == 0:
                            self._recovery_contributor_warmup = min(
                                _ORIGINAL_READ_CONTRIBUTOR_BURST, self._recovery_contributor_warmup + 1)
        except AccountAuthorityBusy:
            # Every candidate needs the same catalog. Wait once per scan,
            # never once per old request. The independent recovery loop polls.
            return
        finally:
            if previous_blocked is missing:
                del self._recovery_fifo_scan.blocked_accounts
            else:
                self._recovery_fifo_scan.blocked_accounts = previous_blocked

    def run_recovery(self, context, function, args):
        done = threading.Event()
        heart = self._start_claim_heartbeat(context, done, name="original-read-heartbeat")
        try:
            with executing(context):
                function(*args)
        finally:
            done.set()
            heart.join()
            try:
                context.record_outcome()
            except Exception:
                logger.warning({"event": "pool_outcome_unavailable", "layer": "provider"})
            try:
                self.update_claim(context, _executing=False)
            except AdmissionLost:
                pass
            self.wake()

    def _settings(self):
        if self.settings:
            return self.settings()
        from services.config import config
        return config.resource_settings()

    def _settings_guard(self, *, deadline=None):
        if self.settings:
            provider = getattr(self.settings, "__self__", None)
        else:
            from services.config import config
            provider = config
        guard = getattr(provider, "resource_settings_guard", None)
        if not guard:
            return nullcontext()
        if deadline is None:
            return guard()
        from services.config import config
        if provider is not config:
            # Do not weaken an unknown adapter's existing locking contract.
            raise AccountAuthorityBusy("account authority busy")

        def wait_if_busy():
            left = deadline - time.monotonic()
            if left <= 0 or self._stop.wait(min(.05, left)):
                raise AccountAuthorityBusy("account authority busy")

        return guard(wait_if_busy=wait_if_busy)

    def _types(self, model):
        if self.model_types:
            return self.model_types(model)
        if model == "auto":
            return {self.accounts._normalize_account_type(row.get("type")) for row in self._rows()
                    if row.get("type") and row.get("access_token")
                    and str(row.get("source_type") or "web") in {"web", "oauth_login", "password"}}
        from services.model_service import model_catalog_service
        return model_catalog_service.route_for_model(model)

    def _fresh_bound_firstsend_model_capability(self, receipt, trial):
        """Require a just-read directory row for this bound physical account.

        The ordinary account refresh and model-directory transport remain in
        use.  This does not persist a token, catalog payload or a new routing
        state; it only proves the one effective model immediately before send.
        """
        binding_id = receipt.get("provider_binding_id")
        identity = receipt.get("provider_account_identity")
        if (not isinstance(binding_id, str) or not binding_id
                or not isinstance(identity, str) or not identity
                or trial.get("effective_model") != _FIRSTSEND_TRIAL_MODEL):
            raise AdmissionLost("first-send model trial binding is invalid")
        try:
            access_token = self.accounts.get_bound_text_access_token(
                binding_id, model="auto", for_message=True,
                requested_account_identity=identity,
            )
            from services.model_service import model_catalog_service
            observed = model_catalog_service.observe_bound_model_at_send(
                access_token, identity, _FIRSTSEND_TRIAL_MODEL,
            )
        except Exception:
            raise AdmissionLost("first-send model capability discovery unavailable before send") from None
        if not observed:
            raise AdmissionLost("first-send model is unavailable before send")

    def _prepare_firstsend_model_capability(self, context):
        """Fetch the trial directory before the account send clock is held.

        The resulting proof stays only on this execution context.  The final
        send guard validates its cache freshness, physical binding and current
        control revision; it never performs a catalog network request.
        """
        trial = getattr(context, "_firstsend_model_trial", None)
        if trial is None:
            return
        if (not isinstance(trial, dict)
                or trial.get("original_model") != _COMBINED_COPY_MODEL
                or trial.get("original_thinking_effort") != _COMBINED_COPY_EFFORT
                or trial.get("effective_model") != _FIRSTSEND_TRIAL_MODEL
                or trial.get("effective_thinking_effort") != _FIRSTSEND_TRIAL_EFFORT):
            raise AdmissionLost("first-send model trial is invalid")
        with self.store.connect() as db:
            receipt = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
        if (context.kind != "text" or receipt.get("_claim_id") != context.claim
                or receipt.get("status") != "running" or receipt.get("_submission_started") is not False
                or not _live_claim_deadline(receipt, float(self.clock()))):
            raise AdmissionLost("original task changed before first-send model discovery")
        self._fresh_bound_firstsend_model_capability(receipt, trial)
        from services.model_service import model_catalog_service
        route = model_catalog_service.prepared_bound_model_route_at_send(
            receipt.get("provider_account_identity"), _FIRSTSEND_TRIAL_MODEL)
        if route is None:
            raise AdmissionLost("first-send model capability discovery unavailable before send")
        with self.store.connect() as db:
            current = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
        if (current.get("_claim_id") != context.claim or current.get("status") != "running"
                or current.get("_submission_started") is not False
                or current.get("provider_binding_id") != receipt.get("provider_binding_id")
                or current.get("provider_account_identity") != receipt.get("provider_account_identity")
                or not _live_claim_deadline(current, float(self.clock()))):
            raise AdmissionLost("original task changed during first-send model discovery")
        context._prepared_firstsend_model_route = route

    @staticmethod
    def _model_account_matches(account, route) -> bool:
        """Keep legacy injected type sets while catalog routes stay account-exact."""
        if isinstance(route, set):
            return route and account is not None
        account_types = getattr(route, "account_types", route)
        if account_types is None:
            return False
        identities = getattr(route, "account_identities", None)
        if identities is None:
            return True
        return str(account.get("provider_account_identity") or "") in identities

    def _pacing(self, account, now):
        if self.pacing:
            return self.pacing(account, now)
        from services.account_request_pacing import account_pacing_snapshot
        return account_pacing_snapshot(account, now)

    def _account_guard(self):
        # AccountService owns this lock, including the persisted-account
        # refresh. Synthetic adapters can provide an equivalent transaction.
        return getattr(self.accounts, "admission_transaction", nullcontext)()

    @contextmanager
    def _bounded_account_guard(self, *, loaded=False, max_wait_seconds=None):
        """Read before the writer, then recheck without waiting on account I/O."""
        guard = self._account_guard()
        if not hasattr(guard, "acquire"):  # context-only synthetic adapters
            with guard:
                yield
            return
        # AccountStateLock budgets both its local RLock and the file lock.
        # On contention abort the transaction. Never use a stale account view.
        acquire = getattr(guard, "acquire_loaded", guard.acquire) if loaded else guard.acquire
        # Preloading is outside SQLite, so let a concurrent short send finish.
        # Do not wait that long while holding the single receipt writer.
        budget = self.WRITER_ACCOUNT_WAIT_SECS if loaded else self.CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS
        if max_wait_seconds is not None:
            budget = min(budget, max(0.0, max_wait_seconds))
        if not acquire(timeout=budget):
            raise AccountAuthorityBusy("account authority busy")
        try:
            yield
        finally:
            guard.release()

    def _read_account_authority(self, *, max_wait_seconds=None):
        # Refresh and detach nested quotas and bindings without holding the
        # only receipt writer. Neither this snapshot nor a cached account
        # alone is authority to commit a claim or send.
        with self._bounded_account_guard(max_wait_seconds=max_wait_seconds):
            return copy.deepcopy(self._rows())

    @contextmanager
    def _prepared_read(self, context):
        """The read must fit the send budget. Durable release can finish after it."""
        deadline = getattr(context, "_prepared_authority_deadline", None)
        remaining = 30.0 if deadline is None else min(30.0, deadline - time.monotonic())
        if remaining <= 0:
            context.expire_prepared_authority()
        try:
            with self.store.connect(busy_timeout_secs=remaining) as db:
                db.execute("BEGIN")
                yield db
        except sqlite3.OperationalError as exc:
            if not sqlite_writer_busy(exc):
                raise
            # Releasing a known-unsent receipt must happen outside the reader.
            context.expire_prepared_authority()
        if deadline is not None and time.monotonic() >= deadline:
            context.expire_prepared_authority()

    def verify_prepared_authority(self, context):
        """Recheck the exact session before a retry can issue another preflight GET."""
        fence = getattr(context, "_prepared_authority_fence", None)
        deadline = getattr(context, "_prepared_authority_deadline", None)
        if not fence or deadline is None:
            raise AdmissionLost("original prepared account is unavailable")
        context.check_preparation_owner()
        with self._prepared_read(context) as db:
            receipt = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
            parent_valid = True
            if "_product_work_key" in receipt or receipt.get("_product_work") is not None:
                try:
                    parent = product_work._attached(self.store, db, receipt)
                    control = product_work.admission_control(parent) if parent else {}
                    parent_valid = (isinstance(parent, dict)
                                    and parent.get("key") == receipt.get("_product_work_key")
                                    and parent.get("owner") == context.owner
                                    and parent.get("state") == "active" and parent.get("slot_held") is True
                                    and control.get("state") == "active" and control.get("slot_held") is True
                                    and product_work.current_product_session(parent, receipt))
                except (KeyError, TypeError, ValueError, product_work.WorkLifecycleError):
                    parent_valid = False
            from services.generation_completion import replacement_send_allowed
            replacement_ok = replacement_send_allowed(self.store, db, context.kind, context.owner,
                                                      context.request_id, receipt)
            request_hash = _prepared_request_hash(db, context)
        if (receipt.get("_claim_id") != context.claim or receipt.get("status") != "running"
                or not _live_claim_deadline(receipt, float(self.clock())) or _send_held(receipt)
                or original_send_uncertain(context.kind, receipt) or not replacement_ok
                or tuple(receipt.get(k) for k in _PREPARED_AUTHORITY_FIELDS) != fence[1]
                or request_hash != fence[2]
                or not parent_valid):
            error = AdmissionLost("original prepared request changed before send")
            self._reject_before_send(context, error)
            context._prepared_authority_rejected = True
            raise error
        left = deadline - time.monotonic()
        if left <= 0:
            context.expire_prepared_authority()
        try:
            with self._bounded_account_guard(max_wait_seconds=left):
                expected_account, expected_receipt, _request_hash = fence
                rows = [a for a in self._rows() if a.get("provider_account_identity") == expected_account[0]]
                selected = rows[0] if len(rows) == 1 else None
                current = ((selected.get("provider_account_identity"), selected.get("account_id"),
                            selected.get("access_token"), selected.get("source_type")) if selected else None)
                binding = expected_receipt[1]
                if (current != expected_account or selected.get("managed_disabled")
                        or selected.get("status") in {"禁用", "异常", "限流"}
                        or (binding and self.accounts.get_bound_account_identity(binding) != expected_account[0])):
                    raise AdmissionLost("original prepared account changed before send")
        except AccountAuthorityBusy:
            raise PreparedAuthorityDeferred("account authority busy") from None
        except (AdmissionLost, RuntimeError) as exc:
            error = AdmissionLost("original prepared account changed before send")
            self._reject_before_send(context, error)
            context._prepared_authority_rejected = True
            raise error from None

    @staticmethod
    def _same_account_authority(planned, current):
        # Older rows without created_at synthesize it at load time.
        def comparable(rows):
            return [{k: v for k, v in row.items() if k != "created_at"} for row in rows]
        return comparable(planned) == comparable(current)

    @contextmanager
    def _final_guard_transaction(self, context):
        """Time the existing writer boundary without persisting telemetry."""
        deadline = getattr(context, "_prepared_authority_deadline", None)
        with (self._settings_guard() if deadline is None else self._settings_guard(deadline=deadline)):
            def remaining():
                if deadline is None:
                    return None
                left = deadline - time.monotonic()
                if left <= 0:
                    raise AccountAuthorityBusy("account authority busy")
                return left
            accounts = (self._read_account_authority() if deadline is None else
                        self._read_account_authority(max_wait_seconds=remaining()))
            writer_requested_at = time.monotonic()
            writer_acquired_at = None
            record = getattr(context, "record_attempt_timing", None)
            try:
                transaction_options = ({"writer_deadline": deadline, "cancelled": self._stop,
                                        "busy_timeout_secs": max(.001, min(30.0, remaining()))}
                                       if deadline is not None else {})
                with ExitStack() as final_guard, self.store.transaction(**transaction_options) as db:
                    writer_acquired_at = time.monotonic()
                    if callable(record):
                        try:
                            record(final_guard_writer_wait_secs=max(0.0, writer_acquired_at - writer_requested_at))
                        except Exception:
                            pass  # Optional diagnostics never affect the send guard.
                    # Like claim_next, scan history without blocking unrelated
                    # accounts. Recheck all authority before the send marker,
                    # retaining its lock through the SQLite commit.
                    yield db, accounts, final_guard
            finally:
                # This runs after Transaction.__exit__, so it includes the
                # receipt commit/fsync but cannot replace a storage exception.
                if writer_acquired_at is not None and callable(record):
                    try:
                        record(final_guard_transaction_secs=max(0.0, time.monotonic() - writer_acquired_at))
                    except Exception:
                        pass

    def _rows(self):
        read = getattr(self.accounts, "admission_accounts", None)
        return read() if read else self.accounts.list_accounts()

    def _reconcile_queued_codex_bindings(self, rows, receipts, *, db=None):
        """Apply deterministic queued-Codex affinity outcomes to a receipt view.

        ``claim_next`` first uses this against a private receipt/account
        snapshot for planning.  It repeats the same operation only after the
        final account-snapshot comparison, so a changed account cannot leave
        behind a stale affinity or make an otherwise invalid dispatch appear
        claimable.
        """
        for kind, owner, request_id, receipt in receipts:
            if receipt.get("_route") != "codex" or receipt.get("status") != "queued":
                continue
            if db is not None:
                # Preserve waiting diagnostics written after the planning copy.
                receipt = self.store.read_receipt(db, kind, owner, request_id)
            bound = [account for account in rows
                     if receipt.get("client_conversation_id") in (account.get("codex_affinities") or {})]
            previous = receipt.get("_previous_response_id")
            if previous:
                digest = hashlib.sha256(previous.encode()).hexdigest()
                prior = [account for account in rows
                         if (account.get("codex_response_ids", {}).get(digest) or {}).get("owner")
                         == hashlib.sha256(owner.encode()).hexdigest()]
                if (len(prior) != 1
                        or (bound and bound[0]["provider_account_identity"]
                            != prior[0]["provider_account_identity"])):
                    receipt.update(status="failed", error_code="codex_response_owner_unknown")
                else:
                    bound = prior
            if len(bound) > 1:
                receipt.update(status="failed", error_code="codex_binding_conflict")
            elif bound:
                if (receipt.get("_requested_account_identity")
                        and receipt["_requested_account_identity"]
                        != bound[0]["provider_account_identity"]):
                    receipt.update(
                        status="failed",
                        error_code=("IMAGE_ACCOUNT_SELECTION_CONFLICT"
                                    if kind == "image" or receipt.get("_operation") == "image"
                                    else "CHAT_ACCOUNT_SELECTION_CONFLICT"),
                    )
                else:
                    receipt["provider_account_identity"] = bound[0]["provider_account_identity"]
            if db is not None:
                self.store.write_receipt(db, kind, owner, request_id, receipt)

    def _product_capacity_limit(self, rows, settings):
        """Capacity of existing unique physical Chat turns, excluding trials."""
        identities = {}
        for account in rows:
            identity = str(account.get("provider_account_identity") or "")
            if identity:
                identities[identity] = identities.get(identity, 0) + 1
        keys = set()
        for account in rows:
            identity = str(account.get("provider_account_identity") or "")
            if (not identity or identities.get(identity) != 1 or account.get("managed_disabled")
                    or account.get("status") in {"禁用", "异常", "限流"}
                    or str(account.get("source_type") or "web") not in {"web", "oauth_login", "password"}
                    or not account.get("access_token")):
                continue
            keys.add(account_clock_key(account))
        # Compatibility hint for ProductWork clients, never a dispatch limit.
        return len(keys) * max(1, int(settings.get("chat_account_concurrency", 1)))

    def defer_listing_prefetch(self):
        """Advise on new input uploads only. Never reserve or dispatch here."""
        import shutil
        from services.admission_planner import InvalidSnapshot

        try:
            free = shutil.disk_usage(self.store.input_dir).free
        except OSError:
            return False
        # Below the production update floor, leave space for already accepted
        # work even at startup or while the dispatch loop has no idle worker.
        if free < 8 * 1024**3:
            return True
        observation = self._prefetch_observation
        if free >= 20 * 1024**3 or observation is None:
            return False
        observed, snapshot, selection, now, reserved = observation
        if not 0 <= time.monotonic() - observed < 60:
            return False
        try:
            if reserved:
                # Only the last successful pick has not yet been charged to
                # this view. Reuse the pure planner outside the writer. This
                # projection changes no real cursor, clock or reservation.
                snapshot = after_product_reservation(snapshot, selection.dispatch, {
                    "owners": dict(snapshot.last_owner_by_source),
                    "groups": dict(snapshot.last_group_by_source),
                    "subgroups": dict(snapshot.last_subgroup_by_group),
                })
                selection = choose_next(snapshot, now)
            return _full_program_queue(snapshot, selection, now)
        except InvalidSnapshot:
            return False

    def product_capacity_limit(self):
        return self.observe_product_capacity_limit({})

    def observe_product_capacity_limit(self, timings):
        @contextmanager
        def observed_guard(guard, name):
            started = time.monotonic()
            acquired = False
            try:
                with guard:
                    acquired = True
                    timings[name] = max(0.0, (time.monotonic() - started) * 1000)
                    yield
            finally:
                if not acquired:
                    timings[name] = max(0.0, (time.monotonic() - started) * 1000)

        try:
            with observed_guard(self._settings_guard(), "settings_lock_wait_ms"):
                with observed_guard(self._bounded_account_guard(), "account_lock_wait_ms"):
                    started = time.monotonic()
                    try:
                        return self._product_capacity_limit(self._rows(), self._settings())
                    finally:
                        timings["capacity_read_ms"] = max(0.0, (time.monotonic() - started) * 1000)
        except AccountAuthorityBusy:
            # The existing capabilities endpoint distinguishes a temporary
            # outage from a verified account catalog with zero usable turns.
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503) from None

    @staticmethod
    def _empty_turn_transfers(receipts):
        """Return proven empty roots whose local turn moved to one child."""
        from services.generation_completion import same_session_retry
        from services.text_task_service import TextTaskService
        released, transferred = set(), set()
        all_receipts = {(kind, owner, request_id): receipt
                        for kind, owner, request_id, receipt in receipts}
        corrections = {}
        for kind, owner, request_id, receipt in receipts:
            original_id = receipt.get("_same_session_retry_of")
            original = all_receipts.get((kind, owner, original_id))
            if original and same_session_retry(original, receipt):
                released.add((owner, original_id))
                transferred.add((owner, original_id))
            if kind == "image":
                marker = receipt.get("_confirmed_terminal_successor")
                if isinstance(marker, dict) and marker.get("proof_kind") == "bounded_no_image":
                    previous_id = marker.get("previous_request_id")
                    previous = all_receipts.get(("image", owner, previous_id))
                    from services.confirmed_terminal_attempt import image_order_link
                    if previous and image_order_link(previous, receipt):
                        released.add((owner, previous_id))
                        transferred.add((owner, previous_id))
            if kind == "text":
                previous_id = receipt.get("_terminal_empty_correction_of")
                if isinstance(previous_id, str) and previous_id:
                    corrections.setdefault((owner, previous_id), []).append((request_id, receipt))
        for key, candidates in corrections.items():
            if len(candidates) != 1:
                continue
            previous = all_receipts.get(("text", *key))
            evidence = TextTaskService._verified_retryable_empty(previous or {})
            request_id, correction = candidates[0]
            correction_parent = (correction.get("_submission_parent_message_id")
                                 if correction.get("status") == "succeeded"
                                 else correction.get("parent_message_id"))
            if (not evidence or not previous or request_id == key[1]
                    or correction.get("status") not in {"queued", "running", "unknown", "succeeded"}
                    or not correction.get("_input_ref")
                    or correction.get("route") != "chat"
                    or correction.get("_route", "chat") != "chat"
                    or correction.get("_previous_request_id") != key[1]
                    or correction.get("_public_session_ref") != previous.get("_public_session_ref")
                    or correction.get("client_conversation_id") != previous.get("client_conversation_id")
                    or correction.get("model") != previous.get("model")
                    or correction_parent != evidence["retry_parent_message_id"]
                    or correction.get("request_message_id") == previous.get("request_message_id")
                    or type(correction.get("_sequence")) is not int
                    or type(previous.get("_sequence")) is not int
                    or correction["_sequence"] <= previous["_sequence"]
                    or any(correction.get(field) != previous.get(field) for field in (
                        "provider_binding_id", "provider_account_identity", "conversation_id"))):
                continue
            released.add(key)
            if previous.get("_empty_reply_evidence") and correction.get("_completion_of") == key[1]:
                transferred.add(key)
        return released, transferred

    @staticmethod
    def _missing_node_unfinished_by_conversation(receipts):
        """Index unfinished receipts by the exact C/A4 conversation boundary."""
        fields = ("provider_binding_id", "provider_account_identity",
                  "client_conversation_id", "conversation_id")
        indexed = {}
        for kind, owner, request_id, receipt in receipts:
            if not unfinished(kind, receipt):
                continue
            values = tuple(receipt.get(field) for field in fields)
            if all(isinstance(value, str) and value for value in values):
                indexed.setdefault((owner, *values), set()).add((kind, request_id))
        return indexed

    def _snapshot(self, rows, receipts, settings, types, now, cursor, workflow_state=None, product_state=None, *, db=None,
                  capacity_only=False, dashboard=False, inspected_series=None, queued_behind=(), continuing=None,
                  partial_history=False):
        # Both dashboard views have every original, including UNKNOWN and
        # terminal transfer evidence. Only a live scoped second slot needs
        # the planner's exact queued/bound candidate check.
        trial = settings.get("temporary_chat_second_slot")
        trial_active = (isinstance(trial, dict)
                        and int(settings.get("chat_account_concurrency", 1)) == 1
                        and type(trial.get("expires_at")) is int
                        and now < trial["expires_at"])
        capacity_only = capacity_only or (dashboard and not trial_active)
        from services.text_task_service import TextTaskService
        works, workflow_clocks = workflow_state or ({}, {})
        product_works = product_state or {}
        product_limit = max(1, int(settings.get("chat_account_concurrency", 1)))
        last_products = cursor.get("products") or {}
        listing_places = _listing_places(last_products, product_works) if self.listing_executor is not None else {}
        product_handoffs = (self.store.product_handoffs(product_works, now)
                    if db is not None and not capacity_only and not dashboard else {})
        program_places = {}
        if self.listing_executor is not None and db is not None:
            from services.listing_program import continuation_places, owns_program_place, resumes_program
            program_places = continuation_places(self.store, db, product_state, self.listing_executor.deferred())
        if inspected_series is not None:
            from services.listing_sequence import protect_just_committed
            if protect_just_committed(db, product_works, inspected_series, product_handoffs, now):
                self._event.set()
        # Product parents are opt-in and intentionally separate from generic
        # work rows: one product may contain both text and image originals.
        # Retained parents track ownership/closeout, not generation capacity.
        # Validate each request's own parent below; an unrelated unfinished or
        # malformed parent must not consume another product's account turns.
        # A verified empty upstream turn may have one explicitly accepted
        # correction in the same public Chat session. Its UNKNOWN receipt must
        # remain intact for recovery, but it cannot remain the session's order
        # head forever. This is a planner-only projection, never a status edit.
        text_receipts = {(owner, request_id): r for kind, owner, request_id, r in receipts
                         if kind == "text"}
        released_order_heads, transferred_empty_turns = self._empty_turn_transfers(receipts)
        # A final Chat send guard consumes only one account-turn resource.
        # Keep the same authoritative receipt/UNKNOWN/empty-transfer occupancy
        # projection below, but avoid planner-only lineage, fairness and
        # request construction while its SQLite writer transaction is held.
        if not capacity_only:
            # The missing-node C proof needs to reject any unfinished receipt
            # in its exact physical conversation.  `receipts` is already the
            # current transaction snapshot; index it once instead of
            # re-decoding the full database for every C while the admission
            # writer is held.
            missing_node_unfinished = None
            missing_node_retry_valid = {}

            def valid_missing_node_retry(owner, request_id, receipt):
                nonlocal missing_node_unfinished
                if missing_node_unfinished is None:
                    missing_node_unfinished = self._missing_node_unfinished_by_conversation(receipts)
                key = (owner, request_id)
                if key not in missing_node_retry_valid:
                    missing_node_retry_valid[key] = TextTaskService._missing_node_model_rejection_retry(
                        self.store, db, owner, receipt, now,
                        unfinished_by_conversation=missing_node_unfinished)
                return missing_node_retry_valid[key]
        else:
            missing_node_retry_valid = {}
        successors = {}
        # Only an exact incomplete compact continuation inherits its original
        # acceptance position for planner ordering.  This is a projection: the
        # successor retains its own durable sequence and identity.  A model
        # rejection/no-final branch, a fallback, duplicate child, or malformed
        # chain never gets an older queue position.
        continuation_sequences = {}
        advanced_blocked = set()
        children_by_parent = {}
        if not capacity_only:
            for (owner, request_id), r in text_receipts.items():
                parent_id = r.get("_supersedes_request_id")
                if parent_id:
                    if not isinstance(parent_id, str) or (owner, parent_id) not in text_receipts:
                        # A missing original cannot authorize a send or crash
                        # admission for unrelated products.
                        advanced_blocked.add((owner, request_id))
                        continue
                    successors.setdefault((owner, parent_id), []).append((request_id, r))
            for (owner, request_id), receipt in text_receipts.items():
                parent_id = receipt.get("_supersedes_request_id") or receipt.get("_codex_fallback_of")
                if isinstance(parent_id, str) and parent_id:
                    children_by_parent.setdefault((owner, parent_id), []).append((request_id, receipt))
        if successors:
            from services.text_task_service import TextTaskService
            for key, candidates in successors.items():
                if len(candidates) != 1:
                    if len(candidates) == 2 and db is not None:
                        from services.conversation_binding_service import ConversationBindingError
                        from services.text_account_handoff import (FIELD as HANDOFF_FIELD,
                            exhausted_prior_child, validate as validate_handoff)
                        handoffs = [receipt for _, receipt in candidates
                                    if isinstance(receipt.get(HANDOFF_FIELD), dict)]
                        exhausted = (exhausted_prior_child(self.store, db, key[0], key[1], now)
                                     if len(handoffs) == 1 else None)
                        next_turn = handoffs[0] if exhausted else None
                        if (exhausted and next_turn
                                and isinstance(next_turn.get(HANDOFF_FIELD), dict)
                                and next_turn.get("status") in {"queued", "running", "unknown", "succeeded"}
                                and TextTaskService._supersede_order_link(
                                    text_receipts.get(key), next_turn)):
                            try:
                                validate_handoff(self.store, db, key[0], next_turn, now,
                                                 require_target_current=False)
                            except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
                                pass
                            else:
                                released_order_heads.add(key)
                    continue
                request_id, successor = candidates[0]
                previous = text_receipts.get(key)
                # Failed known-unsent successors keep the old order block. A
                # submitted/unknown successor remains the new blocking head.
                advances = (successor.get("status") in {"queued", "running", "unknown", "succeeded"}
                            or unknown_text_result(successor))
                if (not advances and db is not None
                        and len(children_by_parent.get(key, ())) == 1
                        and not children_by_parent.get((key[0], request_id))):
                    advances = rejected_listing_successor_releases_order(
                        self.store, db, key[0], previous or {}, successor, now)
                # A registered model-rejection retry is the sole exception:
                # its parent is a terminal, typed rejection of the one
                # validated no-final successor. Its one registered child is
                # revalidated immediately before send and remains the current
                # order head while queued, running, unknown, or succeeded.
                # Keep the root blocked until that exact child exists; never
                # release it for a failed rejection by itself or another turn.
                if not advances and db is not None:
                    retries = successors.get((key[0], request_id), [])
                    advances = bool(
                        len(retries) == 1
                        and (retries[0][1].get("status") in {"queued", "running", "unknown", "succeeded"}
                             or unknown_text_result(retries[0][1]))
                        and (TextTaskService._no_final_model_rejection_retry(
                                self.store, db, key[0], retries[0][1], now)
                             or valid_missing_node_retry(key[0], retries[0][0], retries[0][1])
                             or TextTaskService._missing_node_model_rejection_retry_consumed(
                                self.store, db, key[0], retries[0][1]))
                        and TextTaskService._supersede_order_link(successor, retries[0][1])
                    )
                if advances and TextTaskService._supersede_order_link(previous, successor):
                    released_order_heads.add(key)
                    # Preserve the original business request's place only for
                    # the one qualified incomplete compact child.  The source
                    # predicate is the same one rechecked at the send edge;
                    # the unique-child guard also rejects fallback/model
                    # rejection forks before they can move ahead of peers.
                    if (successor.get("_supersedes_incomplete") is True
                            and len(children_by_parent.get(key, ())) == 1
                            and TextTaskService._incomplete_compact_successor_source(previous, now)
                            and type(previous.get("_sequence")) is int):
                        continuation_sequences[(key[0], request_id)] = previous["_sequence"]
        missing_node_image_links = {}
        if db is not None and not capacity_only:
            from services.text_task_service import TextTaskService
            for (owner, request_id), receipt in text_receipts.items():
                if "_gallery_recognition" in receipt and receipt.get("status") in {"queued", "succeeded"}:
                    # Never revisit archived products or release unrelated UNKNOWNs.
                    parent = product_works.get(receipt.get("_product_work_key"))
                    if not parent or parent.get("state") not in {"queued", "active"}:
                        advanced_blocked.add((owner, request_id))
                    else:
                        chain = product_work.gallery_recognition_chain(self.store, db, owner, receipt, now, receipts=receipts)
                        if chain:
                            released_order_heads.update((owner, item["request_id"]) for item in chain[1:])
                        else:
                            advanced_blocked.add((owner, request_id))
                image_id = receipt.get(TextTaskService.MISSING_NODE_RETRY_FIELD)
                live_link = (receipt.get("status") in {"queued", "running", "unknown"}
                             and isinstance(image_id, str) and image_id
                             and valid_missing_node_retry(owner, request_id, receipt))
                # Once C has positively succeeded, late observations on R/P
                # must not revive their UNKNOWN queue barrier.  This is the
                # durable four-receipt proof, deliberately separate from live
                # eligibility. Failed/cancelled C never releases A4.
                completed_link = (isinstance(image_id, str) and bool(image_id)
                                  and receipt.get("status") == "succeeded"
                                  and receipt.get("upstream_outcome") == "completed"
                                  and isinstance(receipt.get("content"), str) and bool(receipt["content"].strip())
                                  and TextTaskService._missing_node_model_rejection_retry_consumed(
                                      self.store, db, owner, receipt))
                if live_link or completed_link:
                    missing_node_image_links[(owner, request_id)] = image_id
        image_retry_predecessors = {(owner, image_id): request_id
                                    for (owner, request_id), image_id in missing_node_image_links.items()}
        physical_pending = {}
        if not capacity_only:
            for kind, owner, request_id, receipt in receipts:
                # Completed turns remain available for the proofs above, but
                # only unfinished turns can fence a physical conversation.
                if kind == "text" and receipt.get("status") == "succeeded":
                    continue
                if not unfinished(kind, receipt) or (owner, request_id) in released_order_heads:
                    continue
                key = physical_conversation_key(receipt)
                if key:
                    physical_pending.setdefault(key, []).append((kind, owner, request_id, receipt))
        # Revalidate the owned completed prefix independently of the newest
        # leaf's queued/sent transition. Only the original slot transfers;
        # the leaf's own running/UNKNOWN occupancy remains counted below.
        # This projection also runs at the final send snapshot; no receipt ends.
        advanced_released = set()
        advanced_products, compact_proofs, session_proofs = set(), set(), set()
        for _, _, _, item in receipts:
            product_key = item.get("_product_work_key")
            session = product_work.advanced_session_required(item)
            if item.get("_completed_successor_evidence") or item.get("_supersedes_incomplete") or session:
                advanced_products.add(product_key)
        if db is not None and advanced_products:
            # Compact planning keeps every transfer candidate. Send and held
            # checks start from occupancy only, so read their candidates from
            # the same SQLite snapshot. Only the dashboard has every sibling.
            filtered = (capacity_only and not dashboard) or continuing is not None
            candidates = self.store.capacity_transfer_candidates(db) if filtered else receipts
            for _, _, _, item in candidates:
                key = item.get("_product_work_key")
                if key is None or key not in advanced_products:
                    continue
                if item.get("_supersedes_incomplete") is True and item.get("status") == "succeeded":
                    compact_proofs.add(key)
                if product_work.advanced_session_required(item):
                    session_proofs.add(key)
            compact = product_work.compact_capacity_evidence(self.store, db, compact_proofs)
            for key, proof in compact.items():
                advanced_released.update(product_work.advanced_capacity_originals(
                    self.store, db, key, now, proof=proof))
            for key in session_proofs:
                advanced_released.update(product_work.advanced_session_capacity_originals(
                    self.store, db, key, now, all_receipts=None if filtered or partial_history else receipts))
            for kind, owner, request_id, candidate in receipts:
                if (kind == "text" and candidate.get("_product_work_key") in advanced_products
                        and candidate.get("status") in {"queued", "running"}
                        and candidate.get("_submission_started") is False):
                    proof = compact.get(candidate.get("_product_work_key"))
                    if product_work.advanced_session_required(candidate):
                        if not product_work.advanced_session_send_ready(self.store, db, candidate, now):
                            advanced_blocked.add((owner, request_id))
                    elif product_work.advanced_continuation_required(self.store, db, candidate):
                        chain = proof and product_work.advanced_continuation_chain(
                            self.store, db, candidate, now, proof=proof)
                        if chain:
                            advanced_released.add((owner, chain["original"]["request_id"]))
                        else:
                            advanced_blocked.add((owner, request_id))
                    elif product_work.advanced_derived_continuation_required(self.store, db, candidate):
                        chain = proof and product_work.advanced_derived_continuation_chain(
                            self.store, db, candidate, now, proof=proof)
                        if chain:
                            advanced_released.add((owner, chain["original"]["request_id"]))
                        else:
                            advanced_blocked.add((owner, request_id))
        by_identity = {str(a.get("provider_account_identity") or ""): a for a in rows}
        identity_counts = {}
        for row in rows:
            identity = str(row.get("provider_account_identity") or "")
            if identity:
                identity_counts[identity] = identity_counts.get(identity, 0) + 1
        occupied = {}
        preparing = {}
        product_setup = {}
        slow_setup = set()
        with self._worker_lock:
            checking_send = self._checking_send.copy()
        setup_overlap = set()
        unknown_unbound = False
        active_bytes = 0
        active_text = 0
        finishing_text = 0
        active_images = 0
        live_turns = {}
        requests = []
        # A failover is still an ordinary queued image request, but its offer
        # key is scoped to the proved exhausted identity.  This lets the
        # existing pure planner select any other fresh-capacity account without
        # weakening its generic per-request matching or adding a second queue.
        quota_failover_exclusions = {}
        quota_refusals = {}
        thread_resources = []
        image_receipts = {}
        if not capacity_only:
            for kind, owner, request_id, r in receipts:
                if kind == "image":
                    image_receipts.setdefault(owner, {})[request_id] = r
            ordered_receipts = [row for row in receipts if (row[1], row[2]) not in released_order_heads]
            active_work_counts = workflow_scheduling.active_work_counts(ordered_receipts)
        for kind, owner, request_id, r in receipts:
            status = r.get("status")
            if kind == "text" and status == "succeeded" and r.get("upstream_unfinished") != 1:
                continue
            unknown = unresolved_result(kind, r)
            active = status == "running" or unknown and not r.get("_attempt_finished_at")
            # All receipts above still participate in lineage, conflict and
            # transfer checks. A finished row cannot reserve a turn or be
            # dispatched. Keep legacy unfinished image reservations regardless
            # of their terminal-looking status, as well as UNKNOWN order heads
            # and not_started originals with no proof of a safe first send.
            state = ("unknown" if unknown else "queued" if status == "queued"
                     else "active" if status == "not_started" or active else "succeeded")
            if state == "succeeded" and r.get("upstream_unfinished") != 1:
                continue
            account = by_identity.get(str(r.get("provider_account_identity") or ""))
            resource = account_clock_key(account) if account else r.get("_account_resource")
            # Keep an unresolved result as its conversation's order head even
            # after the existing qualified-read policy ends local waiting.
            # This is not proof that the upstream turn ended or permission to
            # send the original request again.
            wait_ended = (kind == "text" and r.get("_route", "chat") == "chat"
                          and r.get("_operation", "text") == "text" and not r.get("_forward_protocol")
                          and status == "failed" and r.get("error_code") == "RESULT_UNRECOVERABLE"
                          and r.get("upstream_outcome") == "unknown"
                          and type(r.get("_execution_wait_ended_at")) in (int, float)
                          and math.isfinite(r["_execution_wait_ended_at"]))
            empty_local_released = (kind == "text" and r.get("_turn_reserved") is False
                                    and TextTaskService._verified_retryable_empty(r))
            # A bounded, observed no-progress result leaves the original
            # UNKNOWN receipt and physical/order barriers intact. It only stops
            # consuming this account's local execution slot while no worker or
            # recovery lease is active.
            stalled_local_capacity_released = (kind == "text"
                                               and (
                                                   TextTaskService._qualified_stalled_incomplete_capacity_boundary(r, now)
                                                   or TextTaskService._bounded_unreadable_result_capacity_boundary(r, now)
                                                   or _listing_result_lookup_only(r, now)
                                               ))
            turn_active = (active and not original_turn_ended(kind, r) and not wait_ended and not empty_local_released
                           and not stalled_local_capacity_released
                           and (owner, request_id) not in transferred_empty_turns
                           and (owner, request_id) not in advanced_released)
            # Unreadable execution leases keep their existing occupancy, but
            # never prove a live send or allow speculative setup overlap.
            deadline = scheduling_time(r.get("_claim_until")) if status == "running" else None
            live_claim = deadline is not None and deadline > now
            # Program setup, the committed model turn and a live local save
            # share one place across text and image. The final send guard
            # counts its own reservation as a turn, never also as setup.
            # A ready successor already competes in the program lane in a
            # normal claim. A send-only snapshot does not run that choice.
            # Keep its place until a claim takes over or the planner records
            # an actual wait. Paused or released parents cannot hold a turn.
            queued_successor = (capacity_only and not dashboard and status == "queued"
                                and r.get("_submission_started") is False and not r.get("waiting")
                                and not r.get("_claim_id")
                                and (kind, owner, request_id, r.get("provider_account_identity")) not in queued_behind)
            program_local = (r.get("_listing_program") and self.listing_executor is not None
                             and db is not None and r.get("provider_account_identity")
                             and (queued_successor or (live_claim and (_preparing_chat(r)
                                  or (r.get("_claim_id") and r.get("_executing") is True
                                      and r.get("_submission_started") is True and r.get("_upstream_terminal") is True))))
                             and owns_program_place(self.store, db, product_state, kind, owner, request_id, r))
            if program_local:
                program_places[r["_product_work_key"]] = r["provider_account_identity"]
            if status == "running" and r.get("_executing") and (live_claim or deadline is None and r.get("_claim_id")):
                active_bytes += int(r.get("_input_bytes") or 0)
                if kind == "image" or r.get("_operation") == "image":
                    active_images += 1
                if kind == "text" and r.get("_route", "chat") == "chat" and r.get("_operation") != "image":
                    active_text += 1
                    if (r.get("_submission_started") is True and r.get("_upstream_terminal") is True
                            and r.get("_turn_reserved") is False):
                        finishing_text += 1
            if resource and (not capacity_only or dashboard) and _preparing_chat(r):
                family = "image" if kind == "image" or r.get("_operation") == "image" else "text"
                # Program preparation already owns its product/chat place.
                # It still needs one of the account's image setup places
                # until the send guard takes over generation accounting.
                if not program_local or family == "image":
                    preparing[family, resource] = preparing.get((family, resource), 0) + 1
                # Setup can legitimately overlap across transports, but both
                # draw from one physical pool of new-product places. A live
                # preparation holds one place, not a committed send or quota.
                if not program_local and live_claim and r.get("_product_work_key"):
                    product_setup.setdefault(resource, []).append(deadline)
                if not program_local and live_claim and r.get("_claim_id") not in checking_send:
                    # Only the current claim counts. A fresh wave, or a stale
                    # attempt for this same request, must not grow the budget.
                    claimed = next((e.get("at") for e in reversed(r.get("_execution_timeline") or [])
                                    if isinstance(e, dict) and e.get("stage") == "execution_claimed"), None)
                    if type(claimed) in (int, float) and now - claimed >= 1.0:
                        slow_setup.add((family, resource))
            if turn_active and not resource:
                unknown_unbound = True
            route = r.get("_route", "chat")
            # Closing a text POST stream releases its transport reservation
            # before the runner persists success/UNKNOWN. Keep the submitted
            # turn counted through that gap; otherwise another claim can send
            # and the later UNKNOWN transition restores an extra occupied slot.
            text_result_pending = (kind == "text" and route == "chat"
                                   and r.get("_operation", "text") == "text"
                                   and r.get("_submission_started") is True)
            if resource and turn_active and (unknown or r.get("_turn_reserved", True) or text_result_pending):
                key = route + "_turn:" + resource
                occupied[key] = occupied.get(key, 0) + 1
                if (kind == "text" and route == "chat" and r.get("_operation") != "image"
                        and status == "running" and r.get("_executing")
                        and r.get("_submission_started")
                        and live_claim):
                    live_turns[key] = live_turns.get(key, 0) + 1
            if resource and image_generation_active(kind, r, active):
                key = "image:" + resource
                occupied[key] = occupied.get(key, 0) + 1
            if capacity_only or state == "succeeded":
                continue
            thread_needs = ()
            if (owner, request_id) in advanced_blocked:
                dependency = "product_predecessor:" + hashlib.sha256((owner + "\0" + request_id).encode()).hexdigest()
                thread_resources.append(Resource(dependency, 0, 0, now))
                thread_needs += (Need(dependency),)
            if kind == "image" and r.get("_image_thread"):
                _, blocked = predecessor_state(r, image_receipts.get(owner, {}))
                dependency = "image_thread:" + hashlib.sha256((owner + "\0" + request_id).encode()).hexdigest()
                thread_resources.append(Resource(dependency, 0 if blocked else 1, 0, now))
                thread_needs = (Need(dependency),)
            if kind == "text" and r.get("_public_previous_waiting"):
                dependency = "public_chat_previous:" + hashlib.sha256((owner + "\0" + request_id).encode()).hexdigest()
                thread_resources.append(Resource(dependency, 0, 0, now))
                thread_needs += (Need(dependency),)
            if r.get("_completion_of"):
                original = (text_receipts.get((owner, r["_completion_of"])) if kind == "text"
                            else image_receipts.get(owner, {}).get(r["_completion_of"])) or {}
                original_work = works.get(original.get("_work_key")) or {}
                enabled = bool(original and not recovery_suppressed(original)
                               and original.get("_recovery_paused") is not True
                               and original_work.get("state", "active") == "active"
                               and not original.get("_completion", {}).get("selected_id"))
                dependency = "completion_work:" + hashlib.sha256((kind + "\0" + owner + "\0" + request_id).encode()).hexdigest()
                thread_resources.append(Resource(dependency, int(enabled), 0, now))
                thread_needs += (Need(dependency),)
            scheduling_resources, scheduling_needs, scheduling_ready = workflow_scheduling.constraints(
                r, works, workflow_clocks, ordered_receipts, now, active_by_work=active_work_counts)
            thread_resources.extend(scheduling_resources)
            product_needs = ()
            product_lane = None
            product_created_at = None
            current_product = False
            listing_product = False
            listing_place_held = False
            product_fair_group = None
            product_fair_source = None
            product_fair_root = None
            product_key = r.get("_product_work_key")
            if "_product_work_key" in r or r.get("_product_work") is not None:
                parent = product_works.get(product_key) if isinstance(product_key, str) else None
                source = r.get("_scheduling_owner") or r.get("_source") or "key:" + owner
                valid_parent = (isinstance(product_key, str) and isinstance(parent, dict)
                                and parent.get("key") == product_key
                                and parent.get("owner") == owner
                                and parent.get("source") == source
                                and product_work.current_product_session(parent, r)
                                and product_work.quota_switch_ready(self.store, db, parent, r)
                                and isinstance(r.get("_product_work") or {}, dict)
                                and (r.get("_product_work") or {}).get("fairness") == parent.get("fairness"))
                if valid_parent and parent.get("fairness") is not None:
                    try:
                        product_fair_source = product_work.fair_subject(parent)
                        product_fair_root = parent["fairness"]["root_workflow_id"]
                    except (product_work.WorkLifecycleError, KeyError, TypeError):
                        valid_parent = False
                control = product_work.admission_control(parent) if valid_parent else None
                listing_product = bool(self.listing_executor is not None and valid_parent and _automatic_listing(parent))
                if valid_parent and control["state"] != "active":
                    dependency = "product_admission_paused:" + hashlib.sha256(
                        (owner + "\0" + kind + "\0" + request_id).encode()).hexdigest()
                    thread_resources.append(Resource(dependency, 0, 0, now))
                    product_needs = (Need(dependency),)
                elif valid_parent and parent.get("state") == "active":
                    product_fair_group = "product-continuation"
                    product_lane = "continuation"
                    if product_fair_source is not None and source == "internal:listing":
                        product_created_at = scheduling_time(parent.get("created_at"))
                    bound = r.get("_requested_account_identity") or r.get("provider_account_identity")
                    current_product = bool(product_created_at is not None and control["slot_held"] and bound
                                           and product_key in last_products.get(bound, [])[-product_limit:])
                    if listing_product:
                        # A reduced account limit changes dispatch order, not
                        # which unfinished products are already in progress.
                        listing_place_held = product_key in listing_places.get(bound, ())
                        current_product = listing_place_held and product_key in last_products[bound][-product_limit:]
                    if self.listing_executor is not None and db is not None and r.get("_listing_program"):
                        if owns_program_place(self.store, db, product_state, kind, owner, request_id, r):
                            product_lane = "program"
                        elif resumes_program(self.store, db, product_state, kind, owner, request_id, r, text_receipts):
                            product_lane = "program_resume"
                    elif current_product and not r.get("_listing_program"):
                        # An older, individually registered step can continue on
                        # the same free account. This affects ordering only: no
                        # hold, timer or capacity is created for a missing step.
                        product_lane = "program"
                elif valid_parent and parent.get("state") == "queued" and parent.get("slot_held") is False:
                    product_fair_group = "product-new"
                    product_lane = "new"
                    if (self.listing_executor is not None and source == "internal:listing"
                            and product_fair_source is not None and r.get("_listing_program")
                            and r["_listing_program"] == parent.get("_listing_program")):
                        product_lane = "program_start"
                else:
                    # Do not dispatch a closed, mismatched, or otherwise
                    # invalid parent while preserving its original receipt.
                    dependency = "product_parent_state:" + hashlib.sha256(
                        (owner + "\0" + kind + "\0" + request_id).encode()).hexdigest()
                    thread_resources.append(Resource(dependency, 0, 0, now))
                    product_needs = (Need(dependency),)
            physical_needs = ()
            physical = physical_conversation_key(r)
            if physical:
                members = physical_pending.get(physical, [])
                active_physical = sum(item[3].get("status") == "running" or unresolved_result(item[0], item[3]) for item in members)
                thread_resources.append(Resource(physical, 1, active_physical, now))
                physical_needs = (Need(physical),)
                predecessors = [item for item in members if (item[1], item[2]) != (owner, request_id)
                                and int(item[3].get("_sequence") or 0) < int(r.get("_sequence") or 0)
                                and not (missing_node_image_links.get((owner, request_id)) == item[2]
                                         and item[0] == "image")]
                if predecessors:
                    order = "conversation_order:" + hashlib.sha256((kind + "\0" + owner + "\0" + request_id).encode()).hexdigest()
                    thread_resources.append(Resource(order, 0, 0, now))
                    physical_needs += (Need(order),)
            retry_predecessor = image_retry_predecessors.get((owner, request_id)) if kind == "image" else None
            if retry_predecessor:
                retry = text_receipts.get((owner, retry_predecessor)) or {}
                terminal = (retry.get("status") in {"succeeded", "failed", "cancelled"}
                            and not unresolved_result("text", retry))
                dependency = "missing_node_retry:" + hashlib.sha256(
                    (owner + "\0" + retry_predecessor + "\0" + request_id).encode()).hexdigest()
                thread_resources.append(Resource(dependency, int(terminal), 0, now))
                physical_needs += (Need(dependency),)
            # Legacy pending rows still protect their conversation order, but
            # cannot execute without a durable input reference.
            scheduling = r.get("_scheduling") or {}
            workflow_id = scheduling.get("workflow_id")
            fair_group = (product_fair_group if product_fair_group is not None
                          else workflow_id if isinstance(workflow_id, str) and workflow_id else None)
            # Product text and images draw from the same bound Chat turn, but
            # an image additionally needs its image-generation slot.  Keep the
            # existing durable sequence and conversation order checks, while
            # letting the already-persisted fairness cursor rotate a ready
            # product image after a product-text claim instead of allowing a
            # continuous older text backlog to consume every released turn.
            # This applies only to the trusted product lanes; ordinary and
            # workflow-only traffic retains its established fair group.
            if product_fair_group is not None and (kind == "image" or r.get("_operation") == "image"):
                fair_group = product_fair_group + ":image"
            fair_subgroup = fair_group if product_fair_source is not None else None
            if product_fair_source is not None:
                fair_group = product_fair_root
            if _send_held(r):
                continue
            operation = "image" if kind == "image" else r.get("_operation", "text")
            if operation == "image":
                from services.image_quota_successor import excluded_account
                excluded = excluded_account(r)
                refused = image_quota_refusals(r)
                if refused is None:
                    blocked = "image_quota_history_invalid"
                    thread_resources.append(Resource(blocked, 0, 0, now))
                    physical_needs += (Need(blocked),)
                elif refused:
                    operation = "image-quota-failover:" + hashlib.sha256(json.dumps(
                        refused, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    quota_refusals[operation] = refused
                elif excluded:
                    operation = "image-quota-failover:" + hashlib.sha256(excluded.encode()).hexdigest()
                    quota_failover_exclusions[operation] = excluded
            ready_at = 0 if r.get("_ready_at") is None else scheduling_time(r["_ready_at"])
            requests.append(WaitingRequest(
                RequestRef(owner, kind, request_id), product_fair_source or r.get("_source") or "key:" + owner,
                continuation_sequences.get((owner, request_id), int(r.get("_sequence") or 0)),
                route, str(r.get("model") or "auto"),
                operation,
                bool(r.get("_input_ref")), state=state, send_count_valid=expected_send_count(r) is not None,
                bound_account=str(r.get("_requested_account_identity") or r.get("provider_account_identity") or "") or None,
                order_group=(None if (owner, request_id) in released_order_heads
                             or (owner, request_id) in missing_node_image_links
                             else str(r.get("client_conversation_id") or "") or None),
                # `source` is the trusted, stable caller.  The planner scopes
                # this workflow ID to that source, so workflows cannot gain a
                # second top-level caller turn by using multiple key owners.
                fair_group=fair_group,
                fair_subgroup=fair_subgroup,
                product_lane=product_lane, product_created_at=product_created_at,
                current_product=current_product, listing_product=listing_product,
                listing_place_held=listing_place_held,
                ready_at=None if ready_at is None else max(ready_at, scheduling_ready),
                needs=thread_needs + physical_needs + product_needs + tuple(scheduling_needs) + (Need("execution_input_bytes", max(1, int(r.get("_input_bytes") or 1))),)
                      + ((Need("chat_executor"),) if kind == "text" and route == "chat" and r.get("_operation") != "image" else ())
                      + ((Need("image_executor"),) if kind == "image" or r.get("_operation") == "image" else ()),
            ))
        codex_used = sum(value for key, value in occupied.items() if key.startswith("codex_turn:"))
        resources = {"execution_input_bytes": Resource("execution_input_bytes", self.MAX_ACTIVE_INPUT_BYTES, active_bytes, now),
                     "chat_executor": Resource("chat_executor", self.text_workers or 0, active_text, now),
                     "codex_server": Resource("codex_server", int(settings.get("codex_max_concurrency", 4)), codex_used, now)}
        resources.update({resource.key: resource for resource in thread_resources})
        offers = []
        # Offers are account capabilities, not per-request state.  The planner
        # already identifies them by this same tuple, so building one for every
        # queued receipt only extends the claim transaction while preserving no
        # additional admission, pause, UNKNOWN or send-boundary information.
        # Keep every request in the snapshot: its own needs remain the source
        # of order, work, product and capacity deferrals.
        offer_variants = tuple(sorted({
            (request.route, request.model, request.operation)
            for request in requests if request.state == "queued"
            and (continuing is None or request.ref in continuing)
        }))
        scoped_extra_turn = None
        places_by_clock = {}
        for account in rows:
            identity = str(account.get("provider_account_identity") or "")
            if not identity:
                continue
            key = account_clock_key(account)
            pace = self._pacing(account, now)
            disabled = bool(account.get("managed_disabled") or account.get("status") in {"禁用", "异常", "限流"})
            chat_saved = str(account.get("source_type") or "web") in {"web", "oauth_login", "password"} and bool(account.get("access_token"))
            plan = self.accounts._normalize_account_type(account.get("type"))
            image_slots = image_capacity(account, settings)
            turn_key, image_key = "chat_turn:" + key, "image:" + key
            place = "listing_product:" + key
            places_by_clock.setdefault(key, set()).update(listing_places.get(identity, ()))
            resources[place] = Resource(place, product_limit, len(places_by_clock[key]), now)
            if program_places:
                occupied[turn_key] = occupied.get(turn_key, 0) + sum(
                    reserved == identity for reserved in program_places.values())
            # Account activity and send pacing are separate controls. The
            # default remains one active Chat turn per account; a validated
            # setting may raise it without changing the 10/60s pacing clocks.
            chat_capacity = max(1, int(settings.get("chat_account_concurrency", 1)))
            if (trial_active and identity == trial.get("account_identity")
                    and identity_counts.get(identity) == 1
                    and not disabled and chat_saved
                    and occupied.get(turn_key, 0) == 1 and live_turns.get(turn_key, 0) == 1):
                candidates = [request for request in requests
                              if request.ref.kind == "text" and request.ref.request_id == trial.get("request_id")
                              and request.state == "queued" and request.route == "chat"
                              and request.operation == "text" and request.payload_saved
                              and request.bound_account == identity]
                if len(candidates) == 1:
                    chat_capacity = 2
                    scoped_extra_turn = (candidates[0].ref, turn_key)
            # Capacity admits bounded preparation; the durable HTTP clock still
            # gates every request and the final model POST. Waiting for a prior
            # POST's message interval here needlessly delays the next independent
            # conversation's bootstrap/requirements/prepare work as well.
            ready = pace.get("next_at")
            if ready is not None and "cooldown_until" in pace:
                ready = max(now, float(pace.get("cooldown_until") or 0))
            new = Resource(turn_key, chat_capacity, None if unknown_unbound else occupied.get(turn_key, 0), ready)
            resources[turn_key] = new
            previous = resources.get(image_key)
            resources[image_key] = Resource(image_key, min(previous.capacity, image_slots) if previous else image_slots,
                                           None if unknown_unbound else occupied.get(image_key, 0), now)
            codex_key = "codex_turn:" + key
            native_pending = any(isinstance(v, dict) and v.get("state") in {"pending", "unknown"}
                                 for v in (account.get("codex_affinities") or {}).values())
            resources[codex_key] = Resource(codex_key, 1, max(occupied.get(codex_key, 0), int(native_pending)), now)
            # If a preparation outlives a dispatch cycle, one other
            # worker can prepare for the same free turn. Send checks remain
            # serialized. The budget closes as soon as all turns are taken.
            available = max(0, chat_capacity - occupied.get(turn_key, 0))
            can_overlap = bool(available and not unknown_unbound and pace.get("next_at") is not None
                               and pace["next_at"] <= now and ready is not None and ready <= now)
            if can_overlap and ("text", key) in slow_setup:
                setup_overlap.add(key)
            if capacity_only:
                continue
            text_setup, image_setup = "text_setup:" + key, "image_setup:" + key
            resources[text_setup] = Resource(text_setup, available + int(key in setup_overlap),
                                             preparing.get(("text", key), 0), now)
            image_prefetch = min(available, max(0, image_slots - occupied.get(image_key, 0)))
            if can_overlap and image_prefetch and ("image", key) in slow_setup:
                image_prefetch += 1
            resources[image_setup] = Resource(image_setup, image_prefetch, preparing.get(("image", key), 0), now)
            # Hold only as many *fresh* product places as there are actual
            # handoffs on this account. Other accounts and existing steps
            # continue normally. Releasing one place admits one fresh product.
            reserved = sorted((*product_handoffs.get(identity, ()), *product_setup.get(key, ())), reverse=True)
            fresh_after = reserved[available-1] if 0 < available <= len(reserved) else None
            for route, model, operation in offer_variants:
                if continuing is not None and identity not in continuing.values():
                    continue
                image_operation = operation == "image" or operation.startswith("image-quota-failover:")
                excluded = quota_failover_exclusions.get(operation)
                if route == "codex":
                    eligible = self.codex is not None and self.codex._eligible_account(account, "" if image_operation else model, allow_probe=False) is not None
                    if image_operation:
                        eligible = (eligible and account.get("source_type") == "codex"
                                    and image_capacity(account, settings, model) > 0)
                    if excluded == identity:
                        eligible = False
                    decision = self.codex.quota_decision(account, model) if eligible and hasattr(self.codex, "quota_decision") else {}
                    offers.append(Offer(identity, "codex", model, operation,
                                        (Need(codex_key), Need("codex_server")), enabled=bool(eligible),
                                        preference=0 if decision.get("quota_bucket") == "gpt-reserve" else 1))
                    continue
                refused_at = quota_refusals.get(operation, {}).get(identity)
                ineligible = []
                if disabled:
                    ineligible.append("account_disabled")
                if not chat_saved:
                    ineligible.append("source_not_authorized")
                if identity_counts.get(identity) != 1:
                    ineligible.append("identity_not_unique")
                enabled = not disabled and chat_saved and identity_counts.get(identity) == 1
                if image_operation:
                    from utils.helper import is_codex_image_model, split_image_model
                    required_plan, _ = split_image_model(model)
                    model_plan_allowed = (not required_plan
                                          or plan == self.accounts._normalize_account_type(required_plan))
                    model_account_allowed = not is_codex_image_model(model)
                    enabled = (enabled and image_capacity(account, settings, model) > 0
                               and not is_codex_image_model(model) and excluded != identity)
                    if refused_at is not None:
                        from services.image_quota_successor import restored_at
                        if restored_at(account, refused_at, now) is not None:
                            refused_at = None
                        else:
                            enabled = False
                    if required_plan:
                        enabled = enabled and model_plan_allowed
                    if not model_plan_allowed:
                        ineligible.append("model_plan_not_allowed")
                    if not model_account_allowed:
                        ineligible.append("model_account_not_allowed")
                    needs = (Need(turn_key), Need(image_key), Need(image_setup))
                else:
                    route = types.get((identity, model)) if continuing is not None else types.get(model)
                    model_plan_allowed = route is not None and plan in getattr(route, "account_types", route)
                    model_account_allowed = route is not None and self._model_account_matches(account, route)
                    observed = getattr(route, "observed_account_identities", None)
                    if route is None or (observed is not None and not model_account_allowed):
                        if enabled:
                            ineligible.append("model_not_listed" if observed is not None and identity in observed
                                              else "catalog_unavailable")
                    else:
                        if not model_plan_allowed:
                            ineligible.append("model_plan_not_allowed")
                        if not model_account_allowed:
                            ineligible.append("model_account_not_allowed")
                    enabled = enabled and model_plan_allowed and model_account_allowed
                    needs = (Need(turn_key), Need(text_setup))
                # Explicit per-model exhausted observations apply only to that
                # model. Unknown limits are not invented as an extra balance.
                for limit in account.get("limits_progress") or []:
                    if isinstance(limit, dict) and limit.get("feature_name") == model and limit.get("remaining") == 0:
                        enabled = False
                        ineligible.append("model_limit_zero")
                offers.append(Offer(identity, "chat", model, operation, needs, enabled=bool(enabled),
                                    ineligible_reasons=tuple(dict.fromkeys(ineligible)), fresh_after=fresh_after,
                                    quota_refused_at=refused_at, listing_place=place))
        if capacity_only and not dashboard:
            return Snapshot(uuid.uuid4().hex, now, now + 1, tuple(resources.values()), (), ())
        if self.text_workers is None:
            # Execution threads follow the same usable physical account turns.
            # The retained-input memory ceiling still bounds all work; image
            # executions use their image budget rather than the text budget.
            enabled_turns = {need.resource for offer in offers if offer.enabled and offer.route == "chat"
                             for need in offer.needs if need.resource.startswith("chat_turn:")}
            # Offers exist only for queued models. Account eligibility must also
            # be visible when idle, without triggering catalog or model calls.
            for account in rows:
                if (not account.get("managed_disabled") and account.get("status") not in {"禁用", "异常", "限流"}
                        and str(account.get("source_type") or "web") in {"web", "oauth_login", "password"}
                        and account.get("access_token") and account.get("provider_account_identity")):
                    enabled_turns.add("chat_turn:" + account_clock_key(account))
            # Keep all input bytes and workers charged. Slow setup and
            # confirmed local cleanup share a single bounded overflow budget.
            turns = sum(resources[key].capacity for key in enabled_turns)
            resources["chat_executor"] = Resource("chat_executor", turns + min(turns, finishing_text + len(setup_overlap)), active_text, now)
        # Leave room for confirmed images to save while new generation runs,
        # but never allow slow downloads to create an unbounded thread backlog.
        # This is a local retained-work ceiling, separate from upstream slots.
        image_keys = {need.resource for offer in offers if offer.enabled
                      for need in offer.needs if need.resource.startswith("image:") or (offer.operation.startswith("image") and need.resource.startswith("codex_turn:"))}
        usable_chat_keys = {"image:" + account_clock_key(account) for account in rows
                            if account.get("provider_account_identity") and account.get("access_token")
                            and not account.get("managed_disabled") and account.get("status") not in {"禁用", "异常", "限流"}
                            and str(account.get("source_type") or "web") in {"web", "oauth_login", "password"}}
        image_keys.update(usable_chat_keys)
        if self.codex is not None:
            image_keys.update("codex_turn:" + account_clock_key(account) for account in rows
                              if account.get("provider_account_identity") and account.get("source_type") == "codex"
                              and self.codex._eligible_account(account, allow_probe=False) is not None)
        resources["image_executor"] = Resource("image_executor", 2 * sum(resources[key].capacity for key in image_keys), active_images, now)
        # Sources and owners are server-authenticated; cursors move only on a claim.
        unique = {offer.key: offer for offer in offers}
        groups = cursor.get("groups") or {}
        if not isinstance(groups, dict):
            groups = {}
        subgroups = cursor.get("subgroups") or {}
        if not isinstance(subgroups, dict):
            subgroups = {}
        return Snapshot(uuid.uuid4().hex, now, now + 1, tuple(resources.values()), tuple(unique.values()), tuple(requests),
                        last_source=cursor.get("source"), last_account=cursor.get("account"),
                        last_owner_by_source=tuple((cursor.get("owners") or {}).items()),
                        last_group_by_source=tuple((source, group) for source, group in groups.items()
                                                   if isinstance(source, str) and isinstance(group, str)),
                        scoped_extra_turn=scoped_extra_turn,
                        last_subgroup_by_group=tuple((key, value) for key, value in subgroups.items()
                                                    if isinstance(key, str) and isinstance(value, str)))

    def _unopened_listing(self, db, r, now, *, stopped=False):
        # Older chat opens can fail before the first send and still enter
        # conversation lookup. There is no answer to fetch in that case.
        if (r.get("error_code") != ("RESULT_UNRECOVERABLE" if stopped else "CONVERSATION_OUTCOME_UNKNOWN")
                or r.get("original_failure_phase") not in ("stream_open", "runner")
                or r.get("original_exception_category") != "other"
                or r.get("original_http_status") or r.get("original_upstream_response_ids")
                or r.get("original_upstream_error") or r.get("original_upstream_request_stage")
                or r.get("_original_result_observation") or (not stopped and r.get("_submission_parent_message_id"))
                or r.get("_source") != "internal:listing" or not r.get("_product_work_key")
                or r.get("_operation") != "text" or r.get("_route") != "chat"
                or r.get("_submission_started") is not False or r.get("_upstream_call_count")
                or r.get("_turn_reserved") or r.get("_paused") or r.get("_send_hold")
                or r.get("_recovery_paused") or r.get("_recovery_suppressed")
                or r.get("_completion") or r.get("_completion_of") or r.get("recovery_claim_id")
                or not recovery_lease_available(r, now)):
            return False
        scan = r.get("_recovery_conversation_scan") or {}
        if not isinstance(scan, dict) or scan.get("matches"):
            return False
        parent = self.store.runtime(db, r["_product_work_key"]) or {}
        return parent.get("state") == "active" and product_work.admission_control(parent)["state"] == "active"

    def _stopped_before_send(self, db, owner, request_id, r, now):
        # _end_execution_wait wrote "unknown" when lookup ended, even if the
        # worker only claimed the turn. Check the durable pre-send record,
        # including every claim, before reusing that exact input.
        if "_missing_successor_resume" in r:
            # The read limit closed the old node, not the one-use reservation
            # for the unsent, shorter message. Keep the same private ID.
            return (r.get("error_code") == "RESULT_UNRECOVERABLE" and r.get("upstream_outcome") == "unknown"
                    and r.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
                    and r.get("recovery_reason") == "REQUEST_RESULT_NOT_FOUND"
                    and r.get("_execution_wait_ended_at") and r.get("_attempt_finished_at")
                    and not r.get("_claim_id") and not r.get("_claim_until") and r.get("_executing") is False
                    and self._unopened_program_reservation(db, owner, request_id, r, now)
                    and not original_send_uncertain("text", r)
                    and self._current_unopened_turn(db, owner, request_id, r))
        if (r.get("upstream_outcome") != "unknown"
                or r.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
                or r.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
                or not r.get("_execution_wait_ended_at") or not r.get("_attempt_finished_at")
                or r.get("_claim_id") or r.get("_executing") or r.get("_claim_until")
                or expected_send_count(r) != 1 or r.get("_work_key") or r.get("_superseded_by_request_id")
                or r.get("request_id") != request_id or not all(r.get(field) for field in (
                    "_input_ref", "request_message_id", "provider_binding_id", "provider_account_identity",
                    "conversation_id", "client_conversation_id"))
                or not self._unopened_listing(db, r, now, stopped=True)):
            return False
        history = r.get("_execution_timeline")
        if (not isinstance(history, list) or len(history) < 2 or not all(isinstance(e, dict) for e in history)
                or history[0].get("stage") != "accepted" or history[-1].get("stage") != "execution_claimed"):
            return False
        # Preparing a model payload records its parent before the POST. A
        # claim can expire there and the same request can be claimed again.
        # Keep an echoed cursor only on the very same saved conversation.
        expired = False
        for pos, event in enumerate(history[1:], 1):
            if event.get("stage") == "execution_claimed":
                continue
            if (event.get("stage") != "pre_submit_failure" or event.get("phase") != "before_submit"
                    or event.get("error_type") != "AdmissionLost" or event.get("reason") != "claim_expired"
                    or history[pos-1].get("stage") != "execution_claimed"
                    or history[pos+1].get("stage") != "execution_claimed"
                    or event.get("request_ref") != hashlib.sha256((owner + ":" + request_id).encode()).hexdigest()[:24]):
                return False
            expired = True
        root = r.get("_submission_parent_message_id")
        if expired and not r.get("_listing_program"):
            return False
        if root:
            if root != r.get("request_parent_message_id") or root != r.get("parent_message_id"):
                return False
            if not expired:
                # The first preparation writes the cursor before the send
                # guard. There cannot be a loss-of-claim event until a second
                # claim. Never infer this for an incomplete multi-claim trace.
                if (len(history) != 2 or not r.get("_listing_program")
                        or r.get("original_failure_phase") != "stream_open"):
                    return False
                parent = self.store.runtime(db, r["_product_work_key"])
                if len(parent.get("members", ())) < 2 or not product_work.admission_control(parent)["slot_held"]:
                    return False
        before_stop = r.copy()
        before_stop.pop("upstream_outcome")
        if original_send_uncertain("text", before_stop):
            return False
        return self._current_unopened_turn(db, owner, request_id, r)

    def _current_unopened_turn(self, db, owner, request_id, r):
        parent = self.store.runtime(db, r["_product_work_key"])
        # The active session identifies an account, not the saved reply
        # that precedes this request. Check the cursor after a switch too.
        if len(parent.get("members", [])) > 1:
            previous = parent["members"][-2]
            saved = self.store.read_receipt(db, previous["kind"], owner, previous["request_id"])
            if (not saved or saved.get("_product_work_key") != r["_product_work_key"]
                    or previous.get("owner") != owner):
                return False
            if r.get("_text_account_handoff"):
                # The first turn on a replacement account starts a new chat.
                # Its predecessor is the replaced request, not a saved reply.
                from services.text_account_handoff import order_link
                if (previous["kind"] != "text" or not order_link(saved, r)
                        or r.get("conversation_id") or r.get("request_parent_message_id")):
                    return False
            elif (saved.get("status") != ("succeeded" if previous["kind"] == "text" else "success")
                    or any(not r.get(field) or r[field] != saved.get(field) for field in (
                    "client_conversation_id", "provider_binding_id", "provider_account_identity", "conversation_id"))
                    or not saved.get("parent_message_id")
                    or r.get("request_parent_message_id") != saved["parent_message_id"]):
                return False
        if r.get("_listing_program"):
            from services.listing_program import current_waiting_text
            return current_waiting_text(self.store, db, owner, request_id, r)
        tail = (parent.get("members") or [{}])[-1]
        return (not parent.get("_listing_program") and parent.get("owner") == owner == tail.get("owner")
                and tail.get("kind") == "text" and tail.get("request_id") == request_id
                and tail.get("step_ref") == (r.get("_product_work") or {}).get("step_ref")
                and product_work.current_product_session(parent, r))

    @staticmethod
    def _resume_unopened_listing(r):
        # Keep the previous preparation failure in the timeline, not as a
        # pending answer on the original that is now ready for its first send.
        r.update(upstream_outcome="not_sent", error_code=None, finished_at=None, recovery_next_at=None,
                 recovery_attempt=0, recovery_no_result_reads=0, recovery_error_code=None,
                 recovery_last_read_error=None, recovery_phase=None, recovery_requires_new_conversation=False)
        r.pop("_recovery_conversation_scan", None)

    def _unopened_program_reservation(self, db, owner, request_id, r, now):
        # The earlier POST belongs to the original node. An interrupted
        # preparer can leave its *new* reservation in unknown until expiry.
        # original_send_uncertain separately verifies the reservation and all
        # events after it. Only the current in-slot turn can resume here.
        from services.listing_program import owns_program_place
        scan = r.get("_recovery_conversation_scan") or {}
        return (r.get("_turn_reserved") is False and r.get("request_id") == request_id
                and not r.get("_completion") and not r.get("_completion_of") and not r.get("_superseded_by_request_id")
                and not r.get("_paused") and not r.get("_recovery_suppressed")
                and not r.get("_original_result_observation") and isinstance(scan, dict) and not scan.get("matches")
                and not r.get("recovery_claim_id") and recovery_lease_available(r, now)
                and not r.get("_recovery_claim_id") and not r.get("_recovery_claim_until")
                and owns_program_place(self.store, db, None, "text", owner, request_id, r))

    def _recover_claims(self, db, receipts, now):
        from services.text_task_service import TextTaskService
        for kind, owner, request_id, r in receipts:
            # Saved replies still participate in ordering and lineage checks.
            # They have neither an open execution wait nor a recoverable claim.
            if kind == "text" and r.get("status") == "succeeded":
                continue
            if kind == "image" and retire_finished_image_turn(r, now):
                self.store.write_receipt(db, kind, owner, request_id, r)
            # Older expired-unsent recovery cleared the claim but left its
            # execution marker behind. No worker without a claim can send;
            # clear only that fenced, unsent marker so work can be paused.
            if (r.get("status") == "queued" and r.get("_claim_id") is None
                    and r.get("_executing") is True and r.get("_submission_started") is False):
                r.update(_executing=False, _claim_until=None)
                self.store.write_receipt(db, kind, owner, request_id, r)
            if (kind == "text" and r.get("status") == "failed" and r.get("_submission_started") is False
                    and self._stopped_before_send(db, owner, request_id, r, now)):
                self._resume_unopened_listing(r)
                for key in ("_execution_wait_ended_at", "_attempt_finished_at", "_attempt_reason", "recovery_reason"):
                    r.pop(key, None)
                r.update(status="queued", upstream_unfinished=False, updated_at=now)
                self.store.write_receipt(db, kind, owner, request_id, r)
                continue
            unopened = (kind == "text" and r.get("status") == "unknown" and r.get("_claim_id")
                        and (r.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN" and r.get("_executing") is True
                             and self._unopened_program_reservation(db, owner, request_id, r, now)
                             if "_missing_successor_resume" in r else self._unopened_listing(db, r, now))
                        and not original_send_uncertain(kind, r))
            if kind == "text" and not unopened and TextTaskService._end_execution_wait(r, now):
                self.store.write_receipt(db, kind, owner, request_id, r)
            if not r.get("_claim_id"):
                continue
            if not unopened and r.get("status") != "running":
                continue
            deadline = scheduling_time(r.get("_claim_until"))
            if deadline is None:
                if not unopened and not r.get("waiting"):
                    r["waiting"] = {"reasons": ["invalid_claim_deadline"], "next_check_at": None,
                                    "action": "check_original_receipt"}
                    self.store.write_receipt(db, kind, owner, request_id, r)
                continue
            if deadline > now:
                continue
            if unopened and not self._current_unopened_turn(db, owner, request_id, r):
                continue
            if not unopened and original_send_uncertain(kind, r):
                _retain_uncertain_original(kind, owner, request_id, r)
            else:
                if unopened:
                    self._resume_unopened_listing(r)
                r.update(status="queued", _turn_reserved=False, _claim_id=None,
                         _claim_until=None, _executing=False, upstream_unfinished=False)
            self.store.write_receipt(db, kind, owner, request_id, r)

    def _dashboard_snapshot(self, *, models=False):
        # Freeze nested account/config values in the same order as admission,
        # then release both locks before reading history or running the planner.
        # This is an observation, not authority to claim or send; those paths
        # still revalidate current state in their own transactions.
        with self._settings_guard(), self._bounded_account_guard():
            rows = copy.deepcopy(self._rows())
            settings = copy.deepcopy(self._settings())
        # The account page requests models and resources together. Pair only
        # overlapping, opposite views of identical account/config data. A
        # refresh starts a new read; never wait under either service guard.
        with self._dashboard_lock:
            pending = self._dashboard_read
            if pending and pending[:3] == (not models, rows, settings) and not pending[3].done():
                self._dashboard_read = None
                join = pending[3]
            else:
                join = None
                future = Future()
                self._dashboard_read = (models, rows, settings, future)
        if join is not None:
            return join.result()
        try:
            result = self._read_dashboard_history(rows, settings, float(self.clock()))
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._dashboard_lock:
                if self._dashboard_read and self._dashboard_read[3] is future:
                    self._dashboard_read = None

    def _read_dashboard_history(self, rows, settings, now):
        with self.store.connect() as db:
            receipts = self.store.claim_receipts(db, dashboard=True)
            workflow_state = (self.store.dashboard_runtime(db, "work:%"),
                              self.store.dashboard_runtime(db, "workflow_send:%"))
            product_state = self.store.dashboard_runtime(db, "product_work:%")
            snapshot = self._snapshot(rows, receipts, settings, {}, now, self.store.runtime(db, "fairness", {}), workflow_state, product_state,
                                      db=db, dashboard=True)
        return now, rows, settings, receipts, workflow_state, product_state, snapshot

    def resource_snapshot(self):
        """Read-only projection of the same persisted occupancy used to claim.

        Null means unresolved occupancy; zero is a known empty/closed resource.
        Session counts are intentionally absent from execution capacity.
        """
        now, rows, settings, receipts, workflow_state, product_state, snapshot = self._dashboard_snapshot()
        resources = {r.key: r for r in snapshot.resources}
        result = []
        seen = set()
        for account in rows:
            key = account_clock_key(account)
            if key in seen:
                continue
            seen.add(key)
            identity = account.get("provider_account_identity")
            enabled = not account.get("managed_disabled") and account.get("status") not in {"禁用", "异常", "限流"}
            chat_ok = enabled and str(account.get("source_type") or "web") in {"web", "oauth_login", "password"} and bool(account.get("access_token"))
            native_ok = self.codex is not None and self.codex._eligible_account(account, allow_probe=False) is not None
            item = {"provider_account_identity": identity, "account_ref": self.accounts.pool_account_ref(account),
                    "enabled": bool(enabled), "status": str(account.get("status") or ""),
                    "chat_eligible": bool(chat_ok)}
            for name, prefix, usable in (("chat_turn", "chat_turn:", chat_ok), ("image", "image:", chat_ok),
                                         ("codex", "codex_turn:", native_ok), ("listing_product", "listing_product:", chat_ok)):
                resource = resources.get(prefix + key)
                if resource is None:
                    item[name] = {"capacity": 0, "occupied": None, "free": None, "dispatchable_now": None}
                    continue
                cap = resource.capacity if usable else 0
                free = None if resource.occupied is None else max(0, cap - resource.occupied)
                ready = resource.next_at is not None and resource.next_at <= now
                item[name] = {"capacity": cap, "occupied": resource.occupied, "free": free,
                              "dispatchable_now": None if resource.next_at is None else free if ready else 0, "next_at": resource.next_at}
            image = item["image"]
            turn = item["chat_turn"]
            image["dispatchable_now"] = None if image["free"] is None or turn["dispatchable_now"] is None else min(image["free"], turn["dispatchable_now"])
            result.append(item)
        def aggregate(name):
            values = [item[name] for item in result]
            return {"slots_total": sum(v["capacity"] for v in values),
                    "inflight": None if any(v["occupied"] is None for v in values) else sum(v["occupied"] for v in values),
                    "slots_free": None if any(v["free"] is None for v in values) else sum(v["free"] for v in values),
                    "dispatchable_now": None if any(v["dispatchable_now"] is None for v in values) else sum(v["dispatchable_now"] for v in values)}
        image_summary = aggregate("image")
        image_workers_free = max(0, resources["image_executor"].capacity - resources["image_executor"].occupied)
        if resources["execution_input_bytes"].occupied >= self.MAX_ACTIVE_INPUT_BYTES:
            image_workers_free = 0
        if image_summary["dispatchable_now"] is not None:
            image_summary["dispatchable_now"] = min(image_summary["dispatchable_now"], image_workers_free)
        for item in result:
            if item["image"]["dispatchable_now"] is not None:
                item["image"]["dispatchable_now"] = min(item["image"]["dispatchable_now"], image_workers_free)
        native = aggregate("codex")
        native["server_limit"] = settings["codex_max_concurrency"]
        native["slots_total"] = min(native["slots_total"], native["server_limit"])
        if native["slots_free"] is not None:
            native["slots_free"] = min(native["slots_free"], max(0, native["server_limit"] - native["inflight"]))
            native["dispatchable_now"] = min(native["dispatchable_now"], native["slots_free"])
        queued = [(kind, owner, r) for kind, owner, _, r in receipts if r.get("status") == "queued"]
        sources, reasons = {}, {}
        oldest = 0.0
        for _, owner, r in queued:
            source = r.get("_source") or "key:" + owner
            sources[source] = sources.get(source, 0) + 1
            accepted = next((stage.get("at") for stage in r.get("_execution_timeline", [])
                             if stage.get("stage") == "accepted"), r.get("created_ts") or r.get("created_at"))
            if type(accepted) in (int, float):
                oldest = max(oldest, max(0, now - accepted))
            for reason in (r.get("waiting") or {}).get("reasons", ["awaiting_dispatch"]):
                reasons[reason] = reasons.get(reason, 0) + 1
        recovery = sum(1 for kind, _, _, r in receipts if not recovery_suppressed(r)
                       and r.get("_recovery_paused") is not True
                       and (not r.get("_attempt_finished_at") or kind == "image"
                            and bool(r.get("result_file_ids") or r.get("result_sediment_ids") or pending_image_result_ids(r))) and
                       (unknown_text_result(r) if kind == "text" else r.get("upstream_unfinished") is True
                        and r.get("status") in {"error", "unknown"}))
        saving = sum(1 for kind, _, _, r in receipts if r.get("status") == "running"
                     and (kind == "image" or r.get("_operation") == "image")
                     and not _preparing_chat(r) and not image_generation_active(kind, r, True))
        product_parents = [parent for parent in product_state.values() if isinstance(parent, dict)]
        # Keep the historical marker count for operators, outside the planner.
        product_members = {}
        for _kind, _owner, _request_id, receipt in receipts:
            if isinstance(receipt, dict) and isinstance(receipt.get("_product_work_key"), str):
                product_members.setdefault(receipt["_product_work_key"], []).append(receipt)
        product_held = sum(
            parent.get("state") == "active" and (
                product_work.admission_slot_held(parent)
                or product_work.legacy_live_admission(parent, product_members.get(key, ()), now))
            for key, parent in product_state.items() if isinstance(parent, dict)
        )
        product_capacity = aggregate("listing_product") if self.listing_executor is not None else None
        return {"accounts": result, "settings": settings, "chat_turn": aggregate("chat_turn"), "image": image_summary, "codex": native,
                "workflows": {"slots_held": sum(bool(w.get("slot_held")) for w in workflow_state[0].values()),
                              "active_work": sum(w.get("state") == "active" for w in workflow_state[0].values()),
                              "paused_work": sum(w.get("state") == "paused" for w in workflow_state[0].values())},
                "products": {"admission_limited": product_capacity is not None,
                             "slots_total": product_capacity["slots_total"] if product_capacity else None,
                             "slots_held": product_capacity["inflight"] if product_capacity else product_held,
                             "slots_free": product_capacity["slots_free"] if product_capacity else None,
                             # Existing lifecycle ownership remains observable
                             # separately; archive/history cannot be mistaken
                             # for a product-admission reservation.
                             "lifecycle_slots_held": sum(parent.get("slot_held") is True for parent in product_parents),
                             "queued_products": sum(parent.get("state") == "queued" for parent in product_parents),
                             "active_products": sum(parent.get("state") == "active" for parent in product_parents)},
                "queue": {"mode": "durable_original_receipts", "queued": len(queued), "by_source": sources,
                          "by_reason": reasons, "oldest_wait_seconds": oldest,
                          "recovering_original": recovery, "saving_images": saving},
                "execution": {"active_input_bytes": resources["execution_input_bytes"].occupied, "max_input_bytes": self.MAX_ACTIVE_INPUT_BYTES,
                              "chat_workers_active": resources["chat_executor"].occupied,
                              "chat_workers_limit": resources["chat_executor"].capacity,
                              "image_workers_active": resources["image_executor"].occupied,
                              "image_workers_limit": resources["image_executor"].capacity}}

    def model_resources(self, model_ids):
        """Exact-model readback of original physical turns, no additional pool."""
        from services.owned_accounts import public_pool_account
        now, rows, _, _, _, _, snapshot = self._dashboard_snapshot(models=True)
        resources = {resource.key: resource for resource in snapshot.resources}
        server = resources["codex_server"]
        server_free = None if server.occupied is None else max(0, server.capacity - server.occupied)
        result = {}
        for model in model_ids:
            seen = set()
            details = []
            for account in rows:
                key = account_clock_key(account)
                if key in seen:
                    continue
                seen.add(key)
                projection = self.codex.account_projection(account)
                known = {item["id"] for item in projection["models"]}
                if "gpt-reserve" in known and any(limit.get("id") == "gpt-reserve" and limit.get("normal_model_slug") == "gpt-5.6-luna" for limit in projection["limits"]):
                    known.add("gpt-5.6-luna")
                if model not in known:
                    continue
                decision = self.codex.quota_decision(account, model)
                if decision["reason"] == "model_not_supported":
                    continue
                resource = resources.get("codex_turn:" + key)
                occupied = resource.occupied if resource else None
                eligible = decision["state"] == "available"
                unknown = decision["state"] == "unknown" or occupied is None or server_free is None
                free = None if unknown else int(eligible and occupied == 0 and server_free > 0)
                reason = decision["reason"]
                if eligible:
                    reason = "occupancy_unknown" if unknown else "account_busy" if occupied else "server_busy" if server_free == 0 else "ready"
                details.append({"account_ref": public_pool_account(account)["account_ref"],
                                "eligible": eligible, "state": decision["state"], "reason": decision["reason"],
                                "quota_bucket": decision["quota_bucket"], "occupied": occupied, "dispatchable_now": free,
                                "next_at": now if free else decision["next_at"], "dispatch_reason": reason})
            eligible_rows = [row for row in details if row["eligible"]]
            ready = None if any(row["dispatchable_now"] is None for row in details) else min(server_free or 0, sum(row["dispatchable_now"] for row in details))
            occupied = None if any(row["occupied"] is None for row in details) else sum(row["occupied"] for row in details)
            next_times = [row["next_at"] for row in details if row["next_at"] is not None]
            result[model] = {"eligible_accounts": len(eligible_rows), "occupied": occupied,
                             "dispatchable_now": ready, "next_at": min(next_times) if next_times else None,
                             "accounts": details}
        return result

    def _metadata_receipts(self, db, statuses):
        # Allocation metadata is useful only for work that may dispatch.
        # Paused/completed/restoring work must not keep probing an account just
        # because its original receipt still says queued. Legacy rows without
        # a work projection retain their existing allocation behavior.
        # The claim projection's leading status expression avoids decoding
        # completed bodies. Read only the parents of those same rows here.
        # The writer later rebuilds the full snapshot for actual allocation.
        rows = list(self.store.claim_receipts(db, statuses=statuses, dashboard=True))
        work_keys = sorted({key for _, _, _, r in rows if isinstance(key := r.get("_work_key"), str)})
        works = {}
        for offset in range(0, len(work_keys), 500):
            works.update(self.store.dashboard_runtime(db, "work:%", keys=work_keys[offset:offset + 500]))
        keys = {r.get("_product_work_key") for _, _, _, r in rows}
        parents = product_work.state_snapshot(self.store, db, keys=keys)
        for item in rows:
            if _send_held(item[3]):
                continue
            work = works.get(item[3].get("_work_key")) or {}
            parent = parents.get(item[3].get("_product_work_key")) or {}
            if work.get("state", "active") == "active" and parent.get("state", "active") in {"queued", "active"}:
                yield item

    def _quota_watch_held(self, identity):
        return not self._stop.is_set() and identity in self._quota_exclusive

    def _quota_due(self):
        now = float(self.clock())
        return any(now >= due for due in self._quota_checks.values())

    def _start_image_capability_refresh(self):
        # Credential recovery and metadata clocks can wait before HTTP timeouts
        # apply. Keep them off the admission/recovery dispatcher, with one live
        # sweep per admission instance even when a previous read is stuck.
        # Do not time out and replace the worker: Python cannot cancel that I/O.
        with self._image_refresh_lock:
            if (self._stop.is_set() or float(self.clock()) < self._next_image_probe
                    or not callable(getattr(self.accounts, "refresh_image_capability", None))
                    or (self._image_refresh_thread is not None and self._image_refresh_thread.is_alive())):
                return
            # Do not initialize a store or launch idle workers just to discover
            # an empty queue. The normal claim path owns store initialization.
            if not self.store.path.is_file():
                return
            with self.store.connect() as db:
                waiting = self._quota_due() or any((kind == "image" or r.get("_operation") == "image")
                              and r.get("status") == "queued" and not r.get("_submission_started")
                              for kind, _, _, r in self._metadata_receipts(db, ("queued",)))
            if not waiting or self._stop.is_set():
                return

            def run():
                try:
                    refreshed = background_read(self._refresh_waiting_image_capabilities, self._stop)()
                except BackgroundReadStopped:
                    return
                except Exception:
                    from utils.log import logger
                    logger.warning({"event": "image_capability_refresh_unavailable", "layer": "provider"})
                else:
                    # An empty queue must not wake itself into a busy loop.
                    if refreshed and not self._stop.is_set():
                        self.wake()

            self._image_refresh_thread = self._start_worker("image-capability-refresh", run)

    def _refresh_waiting_image_capabilities(self):
        refresh = getattr(self.accounts, "refresh_image_capability", None)
        if self._stop.is_set() or not callable(refresh) or float(self.clock()) < self._next_image_probe:
            return
        with self.store.connect() as db:
            waiting = [r for kind, _, _, r in self._metadata_receipts(db, ("queued",))
                       if (kind == "image" or r.get("_operation") == "image")
                       and r.get("status") == "queued" and not r.get("_submission_started")]
        quota_checks = self._quota_checks
        now = float(self.clock())
        if not waiting and not any(due <= now for due in quota_checks.values()):
            return
        from services.owned_accounts import observed_capacity
        from utils.helper import is_codex_image_model
        try:
            rows = self._read_account_authority()
        except AccountAuthorityBusy:
            return False
        # Unknown balances retain the normal metadata cadence. Never use a
        # product request to probe for quota, nor postpone a due half-hour read.
        self._next_image_probe = min([now + 30, *(due for due in quota_checks.values() if due > now)])
        probes = 0
        start = self._image_probe_index % max(1, len(rows))
        for offset in range(len(rows)):
            if self._stop.is_set():
                break  # Let an already-started read finish, but start no next probe.
            account = rows[(start + offset) % len(rows)]
            if account.get("managed_disabled") or account.get("status") == "禁用":
                continue
            matching = [r for r in waiting if (
                not (r.get("_requested_account_identity") or r.get("provider_account_identity"))
                or (r.get("_requested_account_identity") or r.get("provider_account_identity")) == account.get("provider_account_identity"))
                and (r.get("_route") == "codex" or is_codex_image_model(r.get("model", "gpt-image-2"))) == (account.get("source_type") == "codex")]
            due = quota_checks.get(account.get("provider_account_identity"))
            if due is not None and due > now:
                # Text may be depleted while an unrelated image balance is
                # still unknown. Keep its normal metadata discovery active.
                from services.quota_wait import _zero
                if (not matching or _zero(account, "image_gen")
                        or all(account.get("provider_account_identity") in (image_quota_refusals(r) or {})
                               for r in matching)):
                    continue
                due = None
            if not matching and due is None:
                continue
            capacity = observed_capacity(account)
            if (due is None and account.get("source_type") != "codex" and capacity["state"] == "observed"
                    and capacity["remaining"] is not None and capacity["remaining"] > 0
                    and account.get("status") not in {"异常", "限流"}):
                continue
            claimed_round = None
            if due is not None:
                from services.quota_wait import claim_round
                claimed_round = claim_round(self.store, account.get("provider_account_identity"), now)
                if not claimed_round:
                    continue
            try:
                refresh(self.accounts.pool_account_ref(account))
            except Exception:
                pass  # A metadata failure keeps the same queue/identity intact.
            else:
                if claimed_round:
                    from services.quota_wait import record_round_observation
                    try:
                        current = self._read_account_authority()
                    except AccountAuthorityBusy:
                        current = []
                    matches = [row for row in current if row.get("provider_account_identity")
                               == account.get("provider_account_identity")]
                    if len(matches) == 1:
                        from services.owned_accounts import _parse_observed_at
                        before = _parse_observed_at(account.get("capacity_observed_at"))
                        after = _parse_observed_at(matches[0].get("capacity_observed_at"))
                        if after is not None and (before is None or after > before):
                            record_round_observation(self.store, account["provider_account_identity"],
                                                     claimed_round, matches[0], float(self.clock()))
            probes += 1
            self._image_probe_index = (start + offset + 1) % max(1, len(rows))
            if probes >= 3:
                break
        return probes > 0

    def _queued_codex_probe_accounts(self, rows, queued):
        """Return exact native-original accounts that may need observation.

        A selected or already-bound original must only ever observe its own
        account.  Resolve the same anchors as the later claim-time binding
        check, but leave conflicts alone for that transaction to reject; a
        metadata probe must not turn an invalid anchor into a fallback choice.
        """
        by_identity = {}
        for account in rows:
            identity = account.get("provider_account_identity")
            if isinstance(identity, str) and identity:
                by_identity.setdefault(identity, []).append(account)
        targeted = []
        has_unbound = False
        for owner, receipt in queued:
            anchors = []
            invalid = False
            constrained = False
            account_ref = receipt.get("_requested_account_ref")
            if account_ref is not None and account_ref != "":
                constrained = True
                matches = [account for account in rows if self.accounts.pool_account_ref(account) == account_ref] if isinstance(account_ref, str) else []
                if isinstance(account_ref, str) and len(matches) == 1:
                    anchors.append(matches[0].get("provider_account_identity"))
                else:
                    invalid = True
            for key in ("_requested_account_identity", "provider_account_identity"):
                identity = receipt.get(key)
                if identity is not None and identity != "":
                    constrained = True
                    matches = by_identity.get(identity, []) if isinstance(identity, str) else []
                    if isinstance(identity, str) and len(matches) == 1:
                        anchors.append(identity)
                    else:
                        invalid = True
            affinity = receipt.get("client_conversation_id")
            if affinity is not None and affinity != "":
                matches = ([account for account in rows if affinity in (account.get("codex_affinities") or {})]
                           if isinstance(affinity, str) else [])
                if matches:
                    constrained = True
                    if len(matches) == 1:
                        anchors.append(matches[0].get("provider_account_identity"))
                    else:
                        invalid = True
                elif not isinstance(affinity, str):
                    constrained = True
                    invalid = True
            previous = receipt.get("_previous_response_id")
            if previous is not None and previous != "":
                constrained = True
                digest = hashlib.sha256(previous.encode()).hexdigest() if isinstance(previous, str) else None
                owner_digest = hashlib.sha256(owner.encode()).hexdigest()
                matches = ([
                    account for account in rows
                    if (account.get("codex_response_ids", {}).get(digest) or {}).get("owner") == owner_digest
                ] if digest is not None else [])
                if digest is not None and len(matches) == 1:
                    anchors.append(matches[0].get("provider_account_identity"))
                else:
                    invalid = True
            if not constrained:
                has_unbound = True
                continue
            identities = {identity for identity in anchors if isinstance(identity, str) and identity}
            if invalid or len(identities) != 1:
                continue
            identity = next(iter(identities))
            if not any(account.get("provider_account_identity") == identity for account in targeted):
                targeted.append(by_identity[identity][0])
        if not has_unbound:
            return targeted
        # An unrelated unbound original still needs normal pool discovery.
        # Prioritize exact originals first, then keep every remaining account
        # in the bounded round-robin so one invalid/failed selection cannot
        # block independent work on the same queue.
        return targeted + [account for account in rows if account not in targeted]

    def claim_next(self):
        """Single-reservation interface for callers that own just one worker."""
        claims = self.claim_ready(limit=1)
        return claims[0] if claims else None

    def claim_ready(self, *, limit=None):
        """Reserve independent product turns within this consumer's free places."""
        if self._stop.is_set() or (limit is not None and (type(limit) is not int or limit < 1)):
            return ()
        try:
            return self._claim_next(limit) or ()
        except AccountAuthorityBusy:
            # The writer is rolled back and released. The regular admission
            # loop polls again; no claim, cursor or allocation was committed.
            logger.warning({"event": "task_admission_unavailable", "layer": "provider",
                            "phase": "claim", "reason": "account_authority_busy"})
            return ()

    def _held_conversations(self, db, only_keys=None):
        """Only the unsent next message of the same live product conversation."""
        turns = {}
        now = float(self.clock())
        for (account, key), (kind, owner, rid) in _held_listing_turns(self.store, db, only_keys).items():
            if kind not in ("text", "image") or not rid:
                continue
            row = self.store.read_receipt(db, kind, owner, rid)
            if (not row or row.get("status") != "queued" or row.get("_product_work_key") != key
                    or row.get("provider_account_identity") != account or row.get("_route", "chat") != "chat"
                    or not row.get("provider_binding_id") or not row.get("client_conversation_id")
                    or not row.get("conversation_id") or not row.get("parent_message_id")
                    or row.get("_claim_id") or row.get("_executing") or _send_held(row)
                    or row.get("_work_key") or row.get("_scheduling") or row.get("_forward_protocol")
                    or row.get("_supersedes_incomplete") or row.get("_completion_of")
                    or row.get("_retired_image_reservation") or row.get("_confirmed_terminal_successor")
                    or (row.get("_missing_successor_resume") and
                        (kind != "text" or not row.get("_listing_program") or row.get("_supersedes_request_id")))
                    or row.get("_image_thread_waiting_reason")
                    or row.get("_public_previous_waiting") or original_send_uncertain(kind, row)
                    or expected_send_count(row) != 1):
                continue
            ready_at = scheduling_time(row.get("_ready_at"), missing=0)
            if ready_at is None or ready_at > now:
                continue
            turns[RequestRef(owner, kind, rid)] = (
                account, key, str(row.get("model") or "auto"), row["provider_binding_id"],
                row["client_conversation_id"], row["conversation_id"], row["parent_message_id"])
        return turns

    def _claim_held(self, only_key=None):
        claims, _ = self._claim_held_batch(None if only_key is None else (only_key,), limit=1)
        return claims[0] if claims else None

    def _claim_held_batch(self, only_keys=None, *, limit):
        """Continue on the original accounts without discovering or assigning new ones."""
        if self.listing_executor is None or self._stop.is_set():
            return (), ()
        with self.store.connect() as db:
            db.execute("BEGIN DEFERRED")
            pending = self._held_conversations(db, only_keys)
        if not pending:
            return (), ()
        types = {}
        for ref, (account, _, model, *_) in pending.items():
            if ref.kind == "text" and (account, model) not in types:
                try:
                    if self.model_types or model == "auto":
                        route = self._types(model)
                    else:
                        from services.model_service import model_catalog_service
                        route = model_catalog_service.prepared_bound_model_route_at_send(account, model)
                except Exception:
                    # An unavailable directory for one bound model must not
                    # interrupt ordinary work or grant a different account.
                    route = None
                types[account, model] = route
        if all(ref.kind == "text" and not types[turn[0], turn[2]]
               for ref, turn in pending.items()):
            return (), ()
        rows = self._read_account_authority()
        with self._settings_guard(), ExitStack() as guard, self.store.transaction(writer_role="plan") as db:
            if self._stop.is_set():
                return (), ()
            # The earlier read already chose these product keys. Recheck
            # their complete live identity under the writer without loading
            # unrelated fairness history a second time. New turns are handled
            # by the normal next discovery.
            observed_keys = {turn[1] for turn in pending.values()}
            continuing = {ref: turn[0] for ref, turn in self._held_conversations(db, observed_keys).items()
                          if pending.get(ref) == turn}
            if not continuing:
                return (), ()
            # Live occupancy and earlier conversation members still count.
            # Completed, unrelated bodies and the global waiting list do not
            # need to be reconciled to send this already registered turn.
            receipts = self.store.claim_receipts(
                db, statuses=("queued", "not_started", "running", "unknown", "failed", "error"),
                include_pending_completion=True, include_upstream_unfinished=True,
                include_turn_corrections=True, dashboard=True)
            cursor = self.store.runtime(db, "fairness", {})
            keys = {r.get("_product_work_key") for _, _, _, r in receipts}
            keys.update(key for group in (cursor.get("products") or {}).values() for key in group)
            keys.update(name[len("listing_advance:"):] for name, in db.execute(
                "SELECT name FROM task_runtime WHERE name GLOB 'listing_advance:*'"))
            parents = product_work.state_snapshot(self.store, db, keys=keys)
            settings = self._settings()
            now = float(self.clock())
            snapshot = self._snapshot(rows, receipts, settings, types, now, cursor,
                                      workflow_scheduling.state_snapshot(self.store, db, receipts), parents,
                                      db=db, continuing=continuing)
            selection = choose_next(snapshot, now, continuing=continuing)
            if not selection.dispatch or self._stop.is_set():
                return (), ()
            guard.enter_context(self._bounded_account_guard(loaded=True))
            final_rows = copy.deepcopy(self._rows())
            if self._stop.is_set() or not self._same_account_authority(rows, final_rows):
                return (), ()
            claims, _ = self._reserve_ready(
                db, snapshot, selection, now, limit, settings, final_rows, receipts, parents,
                continuing=continuing)
            # A direct callback can be ahead of a slow ordinary discovery.
            # This pass took at most one turn per account. Revisit only the
            # notified siblings that shared a successful account, never an
            # unrelated wait. No claim means no next pass.
            if not only_keys or not claims or len(claims) == len(only_keys):
                return claims, ()
            chosen = {RequestRef(c.owner, c.kind, c.request_id) for c in claims}
            served = {continuing[ref] for ref in chosen}
            return claims, tuple(pending[ref][1] for ref, account in continuing.items()
                                 if account in served and ref not in chosen)

    def continue_held(self, key):
        """Start the first saved turn now. Fold overlapping notifications into
        the next account batch instead of making every callback wait for a writer.
        Only keys travel between callers. The original claim still decides which
        turns are current, eligible, and on independent accounts.
        """
        with self._worker_lock:
            if self._held_wakes is not None:
                self._held_wakes.add(key)
                return
            pending = self._held_wakes = set()
        keys = (key,)
        try:
            while not self._stop.is_set():
                remaining = ()
                try:
                    claims, remaining = self._claim_held_batch(keys, limit=None)
                    if claims:
                        self._launch_claims(claims)
                except Exception as exc:
                    # Each registration is durable and also wakes ordinary
                    # admission. One failed batch must not hide later signals.
                    logger.warning({"event": "task_admission_unavailable", "layer": "provider",
                                    "phase": "continue_held", **sqlite_diagnostics(exc)})
                with self._worker_lock:
                    pending.update(remaining)
                    if not pending:
                        self._held_wakes = None
                        return
                    keys = tuple(pending)
                    pending.clear()
        finally:
            with self._worker_lock:
                if self._held_wakes is pending:
                    self._held_wakes = None

    def _claim_next(self, limit):
        self._idle_empty = False
        held, _ = self._claim_held_batch(limit=limit)
        if held:
            return held
        inspected_series = None
        if listing_text := getattr(self, "listing_text", None):
            from services.listing_sequence import advance
            inspected_series = advance(listing_text)
        # Catalog lookup may perform a metadata read; never do that under the
        # database/account transaction or occupy an execution worker waiting.
        # UNKNOWN originals only need result recovery, never a new allocation.
        # Keeping their order fence must not continually refresh model metadata
        # (including after a completion child has finished) and starve archive
        # reads on the same account's paced HTTP clock.
        models, preparations = set(), []
        observed = float(self.clock())
        with self.store.connect() as db:
            metadata = list(self._metadata_receipts(db, ("queued", "running", "not_started")))
        for kind, owner, rid, r in metadata:
            if (kind == "text" and unfinished(kind, r) and not unknown_text_result(r)
                    and r.get("_route", "chat") == "chat"):
                models.add(str(r.get("model") or "auto"))
                if refused_before_send(owner, rid, r, observed):
                    preparations.append((owner, rid, r))
        proofs, self._preparation_probe_index = inspect_preparations(
            self.store, preparations, self._preparation_probe_index)
        types = {}
        for model in models:
            try:
                types[model] = self._types(model)
            except Exception:
                types[model] = None
        if self.codex is not None:
            # A single discovery snapshot serves both Chat and Codex. A new
            # row arriving afterward remains in the authoritative claim scan
            # and is considered by the next ordinary wake if it needs a probe.
            native_queued = [(owner, r) for _, owner, _, r in metadata
                             if r.get("status") == "queued" and r.get("_route") == "codex"]
            native_models = {r.get("model") for _, r in native_queued}
            # Reuse the existing bounded metadata refresh, outside the claim
            # transaction. This never sends a model request.
            if native_models and float(self.clock()) >= self._next_codex_probe:
                probe_rows = self._read_account_authority()
                self._next_codex_probe = float(self.clock()) + 30
                probes = 0
                candidates = self._queued_codex_probe_accounts(probe_rows, native_queued)
                start = self._codex_probe_index % max(1, len(candidates))
                scanned = 0
                for offset in range(len(candidates)):
                    account = candidates[(start + offset) % len(candidates)]
                    scanned += 1
                    projection = self.codex.account_projection(account)
                    # A normal pool/Web account can already have a verified
                    # Codex observation without separately stored Codex
                    # credentials.  Once that observation expires, keep its
                    # queued original on the same account's ordinary bounded
                    # observation path.  Do not turn a Chat-only account with
                    # no prior Codex evidence into a new probe candidate.
                    cached_observation = isinstance(account.get("codex_observation"), dict) and bool(
                        projection.get("observed_at")
                    )
                    if (account.get("managed_disabled") or account.get("status") in {"禁用", "异常"}
                            or projection.get("state") == "auth_required"
                            or (projection.get("authorization_status") != "saved" and not cached_observation)):
                        continue
                    if self.codex._observation_fresh(projection) and projection.get("state") != "unknown":
                        continue
                    if float((account.get("codex_rate_limit") or {}).get("cooldown_until") or 0) > time.time():
                        continue
                    self.codex._eligible_account(account, allow_probe=True)
                    probes += 1
                    if probes >= 3:
                        break
                if candidates:
                    self._codex_probe_index = (start + scanned) % len(candidates)
        planning_rows = self._read_account_authority()
        with self._settings_guard(), ExitStack() as final_account_guard, self.store.transaction(writer_role="plan") as db:
            # Discovery and the writer wait may outlive stop(). Don't replan
            # a claim returned by the drain or overwrite its original reason.
            if self._stop.is_set():
                return ()
            now = float(self.clock())
            # Resolve authority inside this transaction. An exceptional first-turn
            # reassignment must also rule out collisions in old client sessions.
            product_state = self.store.admission_products(db)
            sessions = {before["client_conversation_id"] for before, _ in proofs.values()
                        if isinstance(before.get("client_conversation_id"), str)}
            receipts = self.store.admission_receipts(db, product_state, sessions=sessions)
            for kind, owner, request_id, r in receipts:
                if (r.get("status") in ("queued", "not_started") and original_send_uncertain(kind, r)
                        and not durable_image_forward.can_resume_unsent_slot(kind, owner, request_id, r)):
                    _retain_uncertain_original(kind, owner, request_id, r)
                    self.store.write_receipt(db, kind, owner, request_id, r)
            workflow_scheduling.expire_unsent(self.store, db, receipts, now)
            self._recover_claims(db, receipts, now)
            # Both reconcilers mutate the same parent objects they persist.
            # No out-of-transaction metadata is reused for this decision.
            product_work.reconcile_paused_admission_slots(self.store, db, receipts, now=now, parents=product_state)
            bind_waiting_threads(self.store, db, receipts)
            from services.text_task_service import bind_waiting_public_sessions
            bind_waiting_public_sessions(self.store, db, receipts)
            product_work.release_rejected_product_slots(self.store, db, receipts, parents=product_state)
            from services.confirmed_terminal_attempt import _saved_late_original
            def bounded_original_saved(kind, owner, receipt):
                marker = receipt.get("_confirmed_terminal_successor") if kind == "image" else None
                if not isinstance(marker, dict) or marker.get("proof_kind") != "bounded_no_image":
                    return False
                original = self.store.read_receipt(db, "image", owner, marker.get("root_request_id"))
                return bool(original and original.get("request_hash") == marker.get("root_input_hash")
                    and original.get("_source") == receipt.get("_source")
                    and original.get("_product_work_key") == receipt.get("_product_work_key")
                    and _saved_late_original("image", original, now))
            # Remove only already-obsolete queued children from this planning
            # snapshot so they cannot repeatedly outrank a fresh product.
            late_saved_children = {(kind, owner, request_id)
                for kind, owner, request_id, receipt in receipts
                if receipt.get("status") == "queued" and bounded_original_saved(kind, owner, receipt)}
            # The retired-account reservation keeps the original queued for
            # truthful reads, but that original no longer owns a new send.
            retired_image_originals = {(kind, owner, request_id)
                for kind, owner, request_id, receipt in receipts
                if kind == "image" and receipt.get("_retired_image_reservation")}
            excluded_originals = late_saved_children | retired_image_originals
            # ReceiptProjection lazily loads completed bodies on mutation/copy.
            # Only queued Codex rows are changed by affinity planning; keep
            # every other detached projection intact and lazy.
            planning_receipts = [
                (kind, owner, request_id,
                 copy.deepcopy(dict(receipt))
                 if receipt.get("_route") == "codex" and receipt.get("status") == "queued"
                 else receipt)
                for kind, owner, request_id, receipt in receipts
                if (kind, owner, request_id) not in excluded_originals
            ]
            if self.codex is not None:
                self._reconcile_queued_codex_bindings(planning_rows, planning_receipts)
            settings = self._settings()
            workflow_state = workflow_scheduling.state_snapshot(self.store, db, planning_receipts)
            provisional = provisional_allocations(
                db, receipts, product_state, planning_rows, now, account_clock_key, proofs)
            if provisional:
                # Never clear a saved assignment just to look for capacity. Only the
                # winning claim can atomically replace both local binding fields.
                planning_receipts = [
                    (kind, owner, rid, dict(r, provider_binding_id=None, provider_account_identity=None,
                                            _account_resource=None))
                    if kind == "text" and (owner, rid) in provisional else (kind, owner, rid, r)
                    for kind, owner, rid, r in planning_receipts]
            snapshot = self._snapshot(planning_rows, planning_receipts, settings, types, now,
                                      self.store.runtime(db, "fairness", {}), workflow_state, product_state, db=db,
                                      inspected_series=inspected_series, partial_history=True)
            selection = choose_next(snapshot, now)
            from services.quota_wait import depleted_checks, schedule_rounds, round_exclusive
            quota_groups = {}
            prior_quota_rounds = self.store.runtime(db, "quota_recheck_rounds", {})
            quota_checks, quota_waits, quota_exclusive = depleted_checks(
                snapshot, planning_rows, now, groups_out=quota_groups, prior_rounds=prior_quota_rounds)
            from services.listing_program import additional_quota_checks
            additional_quota_checks(self.store, db, snapshot, planning_rows, planning_receipts, quota_checks, now,
                                    groups_out=quota_groups, prior_rounds=prior_quota_rounds, waits=quota_waits)
            quota_checks, quota_waits = schedule_rounds(
                self.store, db, quota_groups, quota_checks, quota_waits, now)
            quota_exclusive = round_exclusive(snapshot, quota_groups)
            product_work.release_quota_waits(self.store, db, product_state, receipts, quota_waits, now=now)
            waiting_active_work_counts = workflow_scheduling.active_work_counts(planning_receipts)
            # Use the original rows from this writer, not the planner's provisional
            # account bindings. An unchanged wait needs no second SQLite point read.
            waiting_rows = {(kind, owner, rid): row for kind, owner, rid, row in receipts
                            if row.get("status") in ("queued", "not_started")}
            changed_waits = []
            for deferred in selection.deferred:
                identity = deferred.ref.kind, deferred.ref.owner, deferred.ref.request_id
                r = waiting_rows.get(identity)
                if r is None:
                    r = self.store.read_receipt(db, *identity)
                dependency_reason = r.get("_image_thread_waiting_reason") or r.get("_public_previous_waiting_reason")
                reasons = [dependency_reason] if dependency_reason else list(deferred.reasons)
                works, clocks = workflow_state
                reasons = workflow_scheduling.waiting_reasons(
                    r, works, clocks, receipts, now, reasons, active_by_work=waiting_active_work_counts)
                if r.get("_completion_of"):
                    original = self.store.read_receipt(db, deferred.ref.kind, deferred.ref.owner, r["_completion_of"]) or {}
                    original_work = works.get(original.get("_work_key")) or {}
                    if original.get("_recovery_paused") is True:
                        reasons = list(dict.fromkeys([*reasons, "recovery_paused"]))
                    if recovery_suppressed(original) or original_work.get("state", "active") != "active":
                        reasons = list(dict.fromkeys([*reasons, "work_not_active"]))
                if ((deferred.ref.kind == "image" or r.get("_operation") == "image")
                        and r.get("_requested_account_identity")):
                    selected = [a for a in planning_rows if a.get("provider_account_identity") == r["_requested_account_identity"]]
                    if len(selected) == 1 and image_capacity(selected[0], settings, r.get("model", "gpt-image-2")) <= 0:
                        from services.owned_accounts import image_capability_projection
                        reason = image_capability_projection(selected[0]).get("reason") or "capability_unknown"
                        if selected[0].get("source_type") == "codex":
                            reason = "capability_unknown"
                        elif reason == "image_capability_observed":
                            reason = "model_not_supported"
                        reasons.append("image_" + reason)
                waiting = {"reasons": reasons, "next_check_at": deferred.next_at}
                if deferred.ref in quota_waits:
                    waiting.update(action="check_account_quota", next_check_at=quota_waits[deferred.ref],
                                   reasons=list(dict.fromkeys([*reasons, "quota_exhausted"])))
                for invalid in ("invalid_scheduling_time", "invalid_send_count"):
                    if invalid in deferred.reasons:
                        if invalid not in reasons:
                            reasons.append(invalid)
                        waiting["action"] = "check_original_receipt"
                diagnostics = waiting_admission_diagnostics(snapshot.observed_at, snapshot.revision,
                                                            deferred.offer_diagnostics)
                if diagnostics is not None:
                    waiting["admission_diagnostics"] = diagnostics
                previous_id = (r.get("_image_thread") or {}).get("previous_task_id")
                if previous_id and r.get("_image_thread_waiting_reason"):
                    # Same-owner original receipt is the recovery entry. This is
                    # diagnostic only: never replace or resend its failed turn.
                    waiting.update(previous_task_id=previous_id, action="read_original_predecessor")
                if r.get("_public_previous_waiting"):
                    waiting.update(previous_request_id=r["_previous_request_id"], action="read_original_predecessor")
                if not _same_waiting_projection(r.get("waiting"), waiting):
                    changed_waits.append((*identity, waiting))
            self.store.update_waiting(db, changed_waits)
            # Publish only metadata scheduling hints; the planner still
            # checks current authority for every claim, including early refill.
            self._quota_checks = quota_checks
            self._quota_exclusive = quota_exclusive
            # Deferred diagnostics never reserve an account or a slot.  They
            # may use the planning snapshot, while the dispatch below must
            # revalidate the complete account snapshot before any durable
            # affinity/claim write.
            final_account_guard.enter_context(self._bounded_account_guard(loaded=True))
            final_rows = copy.deepcopy(self._rows())
            if not self._same_account_authority(planning_rows, final_rows):
                return None
            if self.codex is not None:
                self._reconcile_queued_codex_bindings(final_rows, receipts, db=db)
            claims, observation = self._reserve_ready(
                db, snapshot, selection, now, limit, settings, final_rows, receipts, product_state,
                provisional=provisional, bounded_original_saved=bounded_original_saved)
            # Only saved text history is inert in _recover_claims. Keep every
            # uncertain, image, pending, timed or open-product state on the
            # regular path; no scheduling decision is cached.
            idle_empty = (not claims and not product_state and not inspected_series
                and not quota_checks and not selection.dispatch and not selection.deferred
                and all(kind == "text" and row.get("status") == "succeeded"
                        for kind, _, _, row in receipts))
        self._idle_empty = idle_empty
        if self.listing_executor is not None:
            self._prefetch_observation = (time.monotonic(), *observation)
        return claims

    def _reserve_ready(self, db, snapshot, selection, now, limit, settings, final_rows, receipts, product_state,
                       *, continuing=None, provisional=(), bounded_original_saved=None):
        # One history read can fill distinct accounts. A claim can change
        # its parent's eligibility, so do not reuse a parent or an account
        # within this writer transaction. Every send still checks live state.
        claims = []
        used_turns, used_products = set(), set()
        last_pick_reserved = False
        while selection.dispatch and not self._stop.is_set():
            pick = selection.dispatch
            r = self.store.read_receipt(db, pick.ref.kind, pick.ref.owner, pick.ref.request_id)
            turn = self._independent_product_turn(snapshot, pick, r, product_state)
            if claims and (not turn or turn in used_turns or r.get("_product_work_key") in used_products):
                break
            context = self._reserve_dispatch(db, snapshot, pick, r, settings, final_rows,
                                             receipts, provisional, bounded_original_saved, product_state)
            if context is None:
                break
            claims.append(context)
            if (not turn or (limit is not None and len(claims) >= limit) or len(claims) >= len(final_rows)
                    or self._stop.is_set()):
                last_pick_reserved = True
                break
            used_turns.add(turn)
            used_products.add(r["_product_work_key"])
            snapshot = after_product_reservation(snapshot, pick, self.store.runtime(db, "fairness"))
            now = float(self.clock())
            if continuing is not None:
                # Keep every conversation in the snapshot for ordering and
                # capacity. Only remove the account we just used from the
                # set of eligible bound turns for this transaction.
                continuing = {ref: account for ref, account in continuing.items() if account != pick.account}
                if not continuing:
                    break
            selection = choose_next(snapshot, now, continuing=continuing)
        return tuple(claims), (snapshot, selection, now, last_pick_reserved)

    @staticmethod
    def _independent_product_turn(snapshot, pick, r, product_state):
        if (pick.ref.kind != "text" or not r or r.get("_route", "chat") != "chat"
                or r.get("_operation", "text") != "text" or expected_send_count(r) != 1
                or r.get("_work_key") or r.get("_scheduling") or r.get("_forward_protocol")
                or r.get("_previous_request_id") or r.get("_submission_started") is not False
                or snapshot.scoped_extra_turn):
            return None
        parent = product_state.get(r.get("_product_work_key"))
        if not parent:
            return None
        physical = physical_conversation_key(r)
        if physical:
            # An ordinary saved continuation already owns the parent and
            # account. A fresh binding, a transfer or pending switch can
            # change other offers. Replan those through the single-claim path.
            if (parent.get("state") != "active" or not parent.get("slot_held")
                    or parent.get("_quota_pending") or not r.get("provider_binding_id")
                    or r.get("provider_account_identity") != pick.account
                    or r.get("_supersedes_incomplete") or r.get("_completion_of")
                    or r.get("_missing_successor_resume") or product_work.advanced_session_required(r)
                    or not any(need.resource == physical for need in pick.needs)):
                return None
        elif (r.get("provider_account_identity") or r.get("provider_binding_id") or r.get("conversation_id")
              or parent.get("state") != "queued" or len(parent.get("members", ())) != 1):
            return None
        turn = None
        for need in pick.needs:
            if need.resource.startswith("chat_turn:"):
                turn = need.resource
            elif (need.resource not in {"execution_input_bytes", "chat_executor", physical}
                  and not need.resource.startswith(("text_setup:", "listing_product:"))):
                return None
        return turn

    def _reserve_dispatch(self, db, snapshot, pick, r, settings, final_rows,
                          receipts, provisional, bounded_original_saved, product_state):
        ref = pick.ref
        count = expected_send_count(r)
        if r.get("status") != "queued" or not r.get("_input_ref") or count is None:
            return None
        if bounded_original_saved is not None and bounded_original_saved(ref.kind, ref.owner, r):
            # The root may have succeeded after planning. Leave its child
            # unclaimed for exact-root retirement, never send it.
            return None
        if _send_held(r):
            return None
        if ref.kind == "text":
            from services.text_task_service import TextTaskService
            missing_attempt = TextTaskService._missing_successor_attempt(r)
            if ("_missing_successor_resume" in r and missing_attempt is None) or (
                    missing_attempt and missing_attempt["state"] != "reserved"):
                # A stale generic requeue must never turn the durable
                # one-use resend into a second transport attempt.
                r.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                         _claim_id=None, _claim_until=None, _executing=False, _turn_reserved=False)
                self.store.write_receipt(db, ref.kind, ref.owner, ref.request_id, r)
                return None
        requested = r.get("_requested_account_identity")
        if (r.get("_requested_account_ref") and not requested
                or requested and (pick.account != requested
                                  or r.get("provider_account_identity") not in (None, "", requested))):
            raise AdmissionLost("requested Chat account changed before claim")
        # This only records a local account binding. It never probes or
        # refreshes an upstream credential in the claiming transaction.
        advanced_session = (ref.kind == "text" and product_work.advanced_session_required(r))
        # A new-session successor is locked to the old account identity,
        # not its old binding.  Reusing admission_binding here would turn
        # the fresh-session request into the human-discussion conversation
        # before ConversationBindingService can create its text binding.
        # After a known-unsent retry, preserve the child allocation already
        # returned to its caller. Only the first claim has no child binding.
        binding = r.get("provider_binding_id")
        if (ref.kind == "text" and (ref.owner, ref.request_id) in provisional
                and pick.account != r.get("provider_account_identity")):
            binding = None
        if not advanced_session and not binding:
            binding = (self.accounts.admission_binding(pick.account)
                       if r.get("_route", "chat") == "chat" else None)
        rows = {a["provider_account_identity"]: a for a in final_rows}
        # Planning and queue diagnostics can be slow. Start only this new
        # claim's normal lease at allocation. The send guard still checks
        # deadlines, current limits, controls and original identity.
        now = float(self.clock())
        claim = uuid.uuid4().hex
        timeline = list(r.get("_execution_timeline") or [])
        timeline.append({"stage": "execution_claimed", "at": now})
        trial_marker = None
        if snapshot.scoped_extra_turn and ref == snapshot.scoped_extra_turn[0]:
            trial_marker = {**settings["temporary_chat_second_slot"],
                            "revision": settings.get("revision", 0)}
        firstsend_trial_marker = None
        firstsend_trial = settings.get("temporary_firstsend_model_trial")
        firstsend_target = _firstsend_model_trial_target(firstsend_trial, ref.request_id)
        if (ref.kind == "text" and isinstance(firstsend_trial, dict)
                and type(firstsend_trial.get("expires_at")) is int and now < firstsend_trial["expires_at"]
                and isinstance(firstsend_target, dict)
                and firstsend_target.get("account_identity") == pick.account
                and r.get("provider_account_identity") in (None, "", pick.account)
                and r.get("_submission_started") in (None, False)
                and not _combined_copy_send_evidence(r)):
            firstsend_trial_marker = {**firstsend_target, "expires_at": firstsend_trial["expires_at"],
                                      "revision": settings.get("revision", 0)}
        # A preparer can lose its lease before it reaches its cleanup.
        # Give the next owner of this unsent image its own active clock,
        # including rows already queued by an older process.
        if (ref.kind == "image" and r.get("_source") == "internal:listing"
                and r.get("_submission_started") is False
                and (r.get("active_attempt_started_at") is not None or r.get("active_attempt_deadline_at") is not None)
                and not original_send_uncertain(ref.kind, r)):
            reset_unsent_image_attempt(ref.kind, r)
        r.update(status="running", _claim_id=claim, _claim_until=now + self.CLAIM_SECONDS,
                 _turn_reserved=(r.get("_route", "chat") != "chat" or count > 1),
                 _submission_started=False, _executing=True,
                 _account_resource=account_clock_key(rows[pick.account]),
                 _temporary_chat_second_slot=trial_marker,
                 _temporary_firstsend_model_trial=firstsend_trial_marker,
                 _execution_timeline=timeline[-EXECUTION_TIMELINE_LIMIT:],
                 provider_binding_id=binding, provider_account_identity=pick.account)
        if r.get("_route") == "codex" and self.codex is not None and r.get("_forward_protocol") == "codex":
            account = rows[pick.account]
            affinity = r["client_conversation_id"]
            if affinity not in (account.get("codex_affinities") or {}):
                self.codex._persist_mapping(account["access_token"], "codex_affinities", affinity,
                                            {"state": "bound", "bound_at": now}, required=True)
        r.pop("waiting", None)
        if ref.kind == "text":
            # Starting execution and recording the claim are one transition.
            # The actual upstream send keeps its own marker and timestamp.
            r["started_at"] = now
        if ref.kind == "image":
            blocked = image_quota_refusals(r)
            if blocked is None:
                raise AdmissionLost("invalid image quota refusal")
            refused_at = blocked.get(pick.account)
            if refused_at is not None:
                from services.image_quota_successor import restored_at
                refreshed = restored_at(rows[pick.account], refused_at, now)
                if refreshed is None:
                    raise AdmissionLost("no verified image quota recovery")
                r["_quota_restored_at"] = refreshed
            else:
                r.pop("_quota_restored_at", None)
            r["upstream_unfinished"] = True
            r["client_conversation_id"] = r.get("client_conversation_id") or "image-task-" + uuid.uuid4().hex
            r["binding_status"] = "bound"
        from services.work_lifecycle import WorkLifecycleError, record_slot
        record_slot(self.store, db, ref.kind, ref.owner, r, True)
        try:
            product_work.record_slot(self.store, db, r, True)
        except WorkLifecycleError as exc:
            raise AdmissionLost(exc.code) from None
        self.store.write_receipt(db, ref.kind, ref.owner, ref.request_id, r)
        owners = {source: owner for source, owner in snapshot.last_owner_by_source
                  if any(request.source == source and request.state == "queued" for request in snapshot.requests)}
        owners[pick.source] = ref.owner
        groups = {source: group for source, group in snapshot.last_group_by_source
                  if any(request.source == source and request.state == "queued" for request in snapshot.requests)}
        selected_group = next((request.fair_group for request in snapshot.requests if request.ref == ref), None)
        groups[pick.source] = fairness_lane(selected_group)
        active_subgroups = {fairness_subgroup_key(request.source, request.fair_group)
                            for request in snapshot.requests if request.state == "queued"
                            and request.fair_subgroup is not None}
        subgroups = {key: value for key, value in snapshot.last_subgroup_by_group if key in active_subgroups}
        selected = next(request for request in snapshot.requests if request.ref == ref)
        if selected.fair_subgroup is not None:
            subgroups[fairness_subgroup_key(pick.source, selected_group)] = fairness_lane(selected.fair_subgroup)
        # Reuse the durable per-account product cursor in this same claim
        # transaction. Only a completed, paused or released product makes
        # room. An unrelated message must never evict an unfinished product.
        limit = max(1, int(settings.get("chat_account_concurrency", 1)))
        recent = self.store.runtime(db, "fairness", {}).get("products") or {}
        retained = _listing_places(recent, product_state) if self.listing_executor is not None else {}
        products = {account: list(keys) if account in rows else retained[account]
                    for account, keys in recent.items() if account in rows or account in retained}
        if selected.route == "chat":
            product = r.get("_product_work_key") if selected.fair_subgroup is not None else None
            if selected.listing_product:
                product = r["_product_work_key"]
                for keys in products.values():
                    if product in keys:
                        keys.remove(product)
            held = [key for key in retained.get(pick.account, ()) if key != product]
            other = [key for key in products.get(pick.account, []) if key not in held and key != product]
            if selected.listing_product:
                held.append(product)
            else:
                other.append(product)
            spare = max(0, limit - len(held))
            products[pick.account] = (other[-spare:] if spare else []) + held
        self.store.set_runtime(db, "fairness", {"source": pick.source, "account": pick.account,
                                                  "owners": owners, "groups": groups, "subgroups": subgroups,
                                                  "products": products})
        context = ExecutionContext(self, ref.kind, ref.owner, ref.request_id, claim, claimed_at=now)
        # This is the already bound next turn of a live product. It is not
        # a new allocation. The same condition covers restart recovery when
        # the normal claim path wins the race with continue_held().
        if (selected.listing_product and selected.current_product and selected.product_lane == "program"
                and selected.bound_account == pick.account and r.get("_route", "chat") == "chat"
                and all(r.get(k) for k in ("provider_binding_id", "client_conversation_id",
                                          "conversation_id", "parent_message_id"))):
            context.held_listing_conversation = (r["_account_resource"][:12], r["conversation_id"])
        if selected.product_lane == "program":
            # Queued contenders the scheduler just passed over cannot also
            # occupy this same place at send time. Still count live claims,
            # later arrivals, and every reservation against unrelated work.
            context.queued_behind = frozenset(
                (q.ref.kind, q.ref.owner, q.ref.request_id, q.bound_account)
                for q in snapshot.requests if q.state == "queued" and q.product_lane == "program"
                and q.bound_account == pick.account and q.ref != ref)
        if ref.kind == "image" and physical_conversation_key(r):
            # Keep the exact proof used for this claim. A late original
            # success disappears from occupancy, so occupancy alone cannot
            # detect that the proof changed before the transport send.
            context.expected_rejected_listing_roots = tuple(
                (other_id, child["request_id"])
                for kind, owner, other_id, other in receipts
                if kind == "text" and owner == ref.owner
                and other.get("error_code") == "RESULT_UNRECOVERABLE"
                and physical_conversation_key(other) == physical_conversation_key(r)
                and other.get("_product_work_key") == r.get("_product_work_key")
                and (child := rejected_listing_root_released(
                    self.store, db, ref.owner, other, now)) is not None
                and type(r.get("_sequence")) is int
                and r["_sequence"] > child.get("_sequence", 0))
        context.native_text_turn = (ref.kind == "text" and r.get("_operation", "text") == "text"
                                    and r.get("_route", "chat") == "chat" and not r.get("_forward_protocol"))
        if ref.kind == "text" and r.get("_product_work_key"):
            chain = (product_work.advanced_session_chain(self.store, db, r, now)
                     if advanced_session else product_work.advanced_continuation_chain(self.store, db, r, now)
                     or product_work.advanced_derived_continuation_chain(self.store, db, r, now))
            if chain:
                # In-memory claim expectation, never a persisted waiver.
                # A late original success or proof removal must not make
                # the final guard silently switch to another eligibility.
                context.expected_advanced_original = chain["original"]["request_id"]
                context.expected_advanced_session = advanced_session
        return context

    def update_claim(self, context, **changes):
        with self.store.transaction() as db:
            r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
            if r is None or r.get("_claim_id") != context.claim:
                raise AdmissionLost("original task claim changed")
            r.update(changes)
            if context.kind == "image" and changes.get("_executing") is False:
                retire_finished_image_turn(r, float(self.clock()), exiting_claim=context.claim)
            self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
        # Only recording a stage does not change the available turns. The
        # actual release, status change or handoff wakes the planner itself.
        if changes.keys() != {"_execution_timeline"}:
            self.wake()

    def renew_claim(self, context, *, busy_timeout_secs=None, writer_deadline=None, cancelled=None):
        """Extend a live claim. Return False when its own result already committed."""
        timeout = (self.CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS
                   if busy_timeout_secs is None else busy_timeout_secs)
        requested_at = float(self.clock())
        with self.store.transaction(busy_timeout_secs=timeout, writer_deadline=writer_deadline,
                                    cancelled=cancelled, writer_role="renew") as db:
            r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
            if r is None or r.get("_claim_id") != context.claim:
                raise AdmissionLost("original task claim changed")
            # A heartbeat can arrive after the result transaction and before
            # the sender exits. Never renew a terminal turn or mask a changed
            # claim, an unresolved outcome, or a missing result.
            if (r.get("_submission_started") is True and r.get("upstream_unfinished") is False
                    and r.get("_turn_reserved") is False):
                if (context.kind == "text" and r.get("status") == "succeeded"
                        and r.get("upstream_outcome") == "completed" and r.get("_upstream_terminal") is True
                        and isinstance(r.get("content"), str) and r["content"].strip()):
                    return False
                if (context.kind == "image" and r.get("status") == "success"
                        and r.get("upstream_outcome") == "generated" and isinstance(r.get("data"), list) and r["data"]):
                    return False
            if scheduling_time(r.get("_claim_until")) is None:
                raise AdmissionLost("original task claim deadline is unconfirmed")
            if r.get("status") != "running" or not _live_claim_deadline(r, requested_at):
                raise AdmissionLost("original task claim expired")
            # A scheduled heartbeat can keep its queue position for the rest
            # of its lease. Its thread may have started late, so the original
            # receipt can expire before the independent monotonic budget.
            # A one-shot renewal still uses its short SQLite request window.
            acquired_at = float(self.clock())
            if writer_deadline is not None and not _live_claim_deadline(r, acquired_at):
                raise AdmissionLost("original task claim expired")
            r["_claim_until"] = acquired_at + self.CLAIM_SECONDS
            # Ownership is unchanged. No capacity was freed and no new
            # product result is available to the subscriber.
            self.store.write_receipt(db, context.kind, context.owner, context.request_id, r, lease_only=True)
        if isinstance(context, ExecutionContext) and context.is_preparing():
            context.remember_lease(r["_claim_until"])
        return True

    _sqlite_lock_contention = staticmethod(sqlite_writer_busy)

    def image_capability_refresh(self, context):
        """Return one exact-account metadata read, never while send locks are held."""
        refresh = getattr(self.accounts, "refresh_image_capability", None)
        if not callable(refresh):
            return None
        with self.store.connect() as db:
            receipt = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
        if (receipt.get("_route") == "codex" or receipt.get("_submission_started")
                or not (context.kind == "image" or receipt.get("_operation") == "image")
                or receipt.get("_claim_id") != context.claim or receipt.get("status") != "running"
                or not _live_claim_deadline(receipt, float(self.clock()))):
            return None
        from services.owned_accounts import observed_capacity
        try:
            with self._bounded_account_guard():
                matches = [a for a in self._rows() if a.get("provider_account_identity") == receipt.get("provider_account_identity")]
                if len(matches) != 1:
                    return None
                account = matches[0]
                capacity = observed_capacity(account)
                if (account.get("managed_disabled") or account.get("status") in {"禁用", "异常", "限流"}
                        or capacity["state"] != "stale" or not capacity["remaining"]
                        or account.get("source_type") not in {None, "web", "oauth_login", "password"}):
                    return None
                account_ref = self.accounts.pool_account_ref(account)
        except AccountAuthorityBusy:
            # This is an optional observation, not a send permit. The final
            # send guard must obtain fresh authority or defer the original.
            return None
        identity, binding = receipt.get("provider_account_identity"), receipt.get("provider_binding_id")

        def still_original():
            with self.store.connect() as db:
                current = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
                from services.generation_completion import replacement_send_allowed
                allowed = replacement_send_allowed(self.store, db, context.kind, context.owner, context.request_id, current)
                work = self.store.runtime(db, current.get("_work_key", ""), {})
                if work and (work.get("state", "active") != "active" or not work.get("slot_held")):
                    raise AdmissionLost("WORK_NOT_ACTIVE")
                if current.get("_completion_of"):
                    original = self.store.read_receipt(db, context.kind, context.owner, current["_completion_of"]) or {}
                    original_work = self.store.runtime(db, original.get("_work_key", ""), {})
                    if original_work and original_work.get("state") != "active":
                        raise AdmissionLost("WORK_NOT_ACTIVE")
            if (current.get("_claim_id") != context.claim or current.get("status") != "running"
                    or not _live_claim_deadline(current, float(self.clock()))
                    or current.get("_submission_started") or not allowed
                    or current.get("provider_account_identity") != identity or current.get("provider_binding_id") != binding):
                raise AdmissionLost("original task changed during capability read")
            if binding and self.accounts.get_bound_account_identity(binding) != identity:
                raise AdmissionLost("original image binding changed before send")

        def run(deadline):
            still_original()
            refresh(account_ref, deadline=deadline, before_read=still_original)
            still_original()
        return run

    def before_send(self, context, *, send_call_started=False, defer_prepared_capacity=False,
                    prepared_message_id=None, prepared_authority=None, prepared_cursor=None,
                    force_prepared_timeout=False):
        while True:
            fields = _PREPARED_AUTHORITY_FIELDS
            prepared_before = None
            if context.kind == "text" and prepared_message_id and prepared_authority and prepared_cursor:
                with self._prepared_read(context) as db:
                    current = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
                    prepared_hash = _prepared_request_hash(db, context)
                prepared_before = tuple(current.get(k) for k in fields)
            try:
                if self._stop.is_set():
                    raise AdmissionLost("PROVIDER_STOPPING")
                if isinstance(context, ExecutionContext):
                    context.check_preparation_owner()
                if force_prepared_timeout:
                    raise PreparedCapacityBusy("original Chat account capacity changed before send")
                # A prepared turn waiting for the receipt writer is not a
                # stalled bootstrap. Do not spend a second local worker on
                # that same slot while its first send is being validated.
                with self._worker_lock:
                    self._checking_send.add(context.claim)
                try:
                    guarded = self._before_send_guard(context, send_call_started=send_call_started)
                finally:
                    with self._worker_lock:
                        self._checking_send.discard(context.claim)
                if guarded is _EXPIRED_UNSENT_BEFORE_SEND:
                    raise AdmissionLost("WAIT_DEADLINE_EXCEEDED")
                return guarded
            except AdmissionLost as exc:
                if (isinstance(exc, AccountAuthorityBusy) and context.kind == "text" and prepared_message_id
                        and isinstance(prepared_authority, tuple) and len(prepared_authority) == 4
                        and all(isinstance(prepared_authority[i], str) and prepared_authority[i]
                                for i in (0, 2)) and context.is_preparing()
                        and isinstance(prepared_cursor, tuple) and len(prepared_cursor) == 3
                        and (prepared_cursor[0] is None or
                             (isinstance(prepared_cursor[0], str) and prepared_cursor[0]))
                        and all(isinstance(v, str) and v for v in prepared_cursor[1:])):
                    with self._prepared_read(context) as db:
                        r = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
                        request_hash = _prepared_request_hash(db, context)
                    root = r.get("_submission_parent_message_id")
                    preserved = (context.claim, prepared_message_id, prepared_cursor[0], root,
                                 prepared_cursor[1], prepared_cursor[2])
                    if (r.get("_claim_id") == context.claim and r.get("status") == "running"
                            and _live_claim_deadline(r, float(self.clock())) and not _send_held(r)
                            and not original_send_uncertain(context.kind, r)
                            and r.get("request_message_id") == prepared_message_id
                            and r.get("provider_account_identity") == prepared_authority[0]
                            and (r.get("conversation_id") or None) == prepared_cursor[0]
                            and (prepared_cursor[0] is not None or not r.get("parent_message_id"))
                            and r.get("request_parent_message_id") == prepared_cursor[1]
                            and isinstance(root, str) and root
                            and (root == prepared_cursor[2] or
                                 (prepared_cursor[0] and
                                  getattr(context, "_prepared_preserved_cursor", None) == preserved))
                            and all(isinstance(r.get(k), str) and r.get(k) for k in
                                    ("provider_binding_id", "client_conversation_id", "_input_ref"))
                            and request_hash and request_hash == prepared_hash
                            and getattr(context, "_prepared_input_identity", None) == (request_hash, r.get("_input_ref"))
                            and tuple(r.get(k) for k in fields) == prepared_before
                            and expected_send_count(r) == 1 and r.get("_route", "chat") == "chat"
                            and r.get("_operation", "text") == "text"):
                        fence = (prepared_authority, tuple(r.get(k) for k in fields), request_hash)
                        prior = getattr(context, "_prepared_authority_fence", fence)
                        if prior == fence:
                            context._prepared_authority_fence = fence
                            raise PreparedAuthorityDeferred("account authority busy") from None
                if defer_prepared_capacity and isinstance(exc, PreparedCapacityBusy):
                    with self.store.connect() as db:
                        r = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
                        if (r.get("_claim_id") == context.claim and r.get("status") == "running"
                                and not r.get("_submission_started")
                                and prepared_message_id and r.get("request_message_id") == prepared_message_id
                                and expected_send_count(r) == 1
                                and r.get("_route", "chat") == "chat"):
                            raise PreparedCapacityDeferred(str(exc)) from None
                # A different account in this workflow may have sent after a
                # partial n-image request waited, but before its final guard.
                # Retry only this known-unsent next slot, without rerunning the
                # handler or releasing the original claim/completed results.
                if str(exc) == "SCHEDULING_SEND_INTERVAL":
                    with self.store.connect() as db:
                        r = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
                        now = float(self.clock())
                        sequence = int(r.get("_send_sequence") or 0)
                        partial = (r.get("_claim_id") == context.claim and r.get("status") == "running"
                                   and _live_claim_deadline(r, now)
                                   and (context.kind == "image" or r.get("_operation") == "image")
                                   and (expected_send_count(r) or 0) > 1 and r.get("_submission_started")
                                   and sequence > 0 and r.get("_completed_slot") == sequence - 1
                                   and r.get("_last_sent_sequence") == sequence - 1)
                        delay = workflow_scheduling.send_delay(self.store, db, r, now) if partial else 0
                    if partial:
                        if delay:
                            self._stop.wait(min(1.0, delay))
                        continue  # All identity, claim and send checks run again.
                self._reject_before_send(context, exc)
                raise

    def _reject_before_send(self, context, exc):
        """Release only a known-unsent, still-owned claim. Preserve uncertain results."""
        retain_uploads = False
        with self.store.transaction() as db:
            r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
            # A deadline can elapse during capacity checks or the
            # receipt write. The failed intent transaction rolled
            # back. Close only this still-owned, known-unsent request.
            if (r and r.get("_claim_id") == context.claim and r.get("status") == "running"
                    and scheduling_time(r.get("_claim_until")) is not None):
                workflow_scheduling.expire_unsent_receipt(
                    self.store, db, context.kind, context.owner, context.request_id, r, float(self.clock()))
            if (r and r.get("_claim_id") == context.claim and r.get("status") == "running"
                    and not r.get("_submission_started") and original_send_uncertain(context.kind, r)):
                _retain_uncertain_original(context.kind, context.owner, context.request_id, r)
                self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
            # An unconfirmed lease is not a normal expired, retryable claim.
            elif (r and r.get("_claim_id") == context.claim and not r.get("_submission_started")
                    and r.get("status") == "running" and scheduling_time(r.get("_claim_until")) is not None):
                now = float(self.clock())
                reasons = {"PROVIDER_STOPPING": "provider_stopping",
                           "EXECUTION_START_FAILED": "execution_start_failed",
                           "SCHEDULING_NOT_BEFORE": "not_before", "SCHEDULING_SEND_INTERVAL": "send_interval",
                           "WORK_NOT_ACTIVE": "work_not_active",
                           "account authority busy": "account_authority_busy",
                           "original send count is invalid": "invalid_send_count",
                           "original Chat account capacity changed before send": "chat_capacity_changed"}
                reason = reasons.get(str(exc), "send_constraints_changed")
                from services.generation_completion import replacement_send_allowed
                cancelled = not replacement_send_allowed(self.store, db, context.kind, context.owner, context.request_id, r)
                diagnostic = {"PROVIDER_STOPPING": "provider_stopping",
                              "EXECUTION_START_FAILED": "execution_start_failed",
                              "original task claim expired": "claim_expired",
                              "original send count is invalid": "invalid_send_count",
                              "account authority busy": "account_authority_busy",
                              "original physical conversation is occupied before send": "conversation_occupied",
                              "original image capacity decreased before send": "image_capacity_changed",
                              "original Chat account capacity changed before send": "chat_capacity_changed",
                              "original account is unavailable before send": "account_unavailable",
                              "original image capability is unavailable before send": "image_capability_unavailable",
                              "original image binding changed before send": "image_binding_changed",
                              "SCHEDULING_NOT_BEFORE": "scheduling_changed",
                              "SCHEDULING_SEND_INTERVAL": "scheduling_changed",
                              "WORK_NOT_ACTIVE": "work_not_active"}.get(str(exc), "send_guard_rejected")
                record_unsent_failure(context, r, now, "AdmissionLost", reason=diagnostic)
                r.update(status="queued", upstream_outcome="not_sent", upstream_unfinished=False,
                         _claim_id=None, _claim_until=0, _turn_reserved=False, _executing=False,
                         _ready_at=now + 1, waiting={"reasons": [reason], "next_check_at": now + 1})
                if reason == "invalid_send_count":
                    r["waiting"].update(next_check_at=None, action="check_original_receipt")
                reset_unsent_image_attempt(context.kind, r)
                if cancelled:
                    r.update(status="failed" if context.kind == "text" else "error",
                             error_code="COMPLETION_ORIGINAL_RECOVERED", waiting=None)
                self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
                workflow_scheduling.release_provisional_slot(self.store, db, r)
                retain_uploads = (not cancelled and diagnostic == "claim_expired"
                                  and r.get("_submission_started") is False
                                  and r.get("_source") == "internal:listing"
                                  and getattr(context, "_listing_uploads", None) is not None)
        if retain_uploads:
            from services.listing_uploads import keep_unsent
            keep_unsent(context)

    def _before_send_guard(self, context, *, send_call_started=False):
        # Resolve capability outside account/store locks, then recheck the exact
        # selected row under the send guard. Discovery failure must fail closed.
        with self.store.connect() as db:
            observed = self.store.read_receipt(db, context.kind, context.owner, context.request_id) or {}
        firstsend_trial = getattr(context, "_firstsend_model_trial", None)
        execution_model = observed.get("model", "")
        selected_route = None
        if firstsend_trial is not None:
            if (not isinstance(firstsend_trial, dict)
                    or firstsend_trial.get("original_model") != _COMBINED_COPY_MODEL
                    or firstsend_trial.get("original_thinking_effort") != _COMBINED_COPY_EFFORT
                    or firstsend_trial.get("effective_model") != _FIRSTSEND_TRIAL_MODEL
                    or firstsend_trial.get("effective_thinking_effort") != _FIRSTSEND_TRIAL_EFFORT):
                raise AdmissionLost("first-send model trial is invalid")
            prepared = getattr(context, "_prepared_firstsend_model_route", None)
            from services.model_service import model_catalog_service
            current_route = model_catalog_service.prepared_bound_model_route_at_send(
                observed.get("provider_account_identity"), _FIRSTSEND_TRIAL_MODEL)
            if prepared is None or current_route is None or prepared != current_route:
                raise AdmissionLost("first-send model capability discovery unavailable before send")
            selected_route = current_route
            execution_model = _FIRSTSEND_TRIAL_MODEL
        if (observed.get("_requested_account_identity") and context.kind == "text"
                and observed.get("_operation", "text") != "image" and observed.get("_route", "chat") == "chat"):
            if selected_route is None:
                try:
                    selected_route = self._types(execution_model)
                except Exception:
                    raise AdmissionLost("selected Chat model discovery unavailable before send") from None
        # Match `record_stage`'s existing settings read, but do it before this
        # transaction obtains SQLite's writer lock.
        marker_settings = self._settings() if send_call_started else None
        with self._final_guard_transaction(context) as (db, accounts, final_guard):
            now = float(self.clock())
            r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
            # Preserve the former whole-queue expiry ordering for this exact
            # receipt, even if its local claim was concurrently replaced.
            if r is not None and workflow_scheduling.expire_unsent_receipt(
                    self.store, db, context.kind, context.owner, context.request_id, r, now):
                # Return through the transaction context so this terminal,
                # known-unsent state commits before the outer fencing path.
                return _EXPIRED_UNSENT_BEFORE_SEND
            if (r is None or r.get("_claim_id") != context.claim or r.get("status") != "running"
                    or not _live_claim_deadline(r, now)):
                raise AdmissionLost("original task claim expired")
            if expected_send_count(r) is None:
                raise AdmissionLost("original send count is invalid")
            continuing_slots = False
            if r.get("_submission_started") is not True and original_send_uncertain(context.kind, r):
                continuing_slots = durable_image_forward.can_resume_unsent_slot(
                    context.kind, context.owner, context.request_id, r, before_send=True)
                if not continuing_slots:
                    raise AdmissionLost("original send or result already recorded")
            if _send_held(r):
                raise AdmissionLost("original task send hold is active")
            if context.kind == "image" and r.get("_retired_image_reservation"):
                raise AdmissionLost("retired image original cannot be sent")
            expected_original = getattr(context, "expected_advanced_original", None)
            expected_advanced_session = getattr(context, "expected_advanced_session", False)
            if (expected_original is not None
                    or context.kind == "text" and product_work.advanced_session_required(r)
                    or context.kind == "text" and product_work.advanced_continuation_required(self.store, db, r)
                    or context.kind == "text" and product_work.advanced_derived_continuation_required(
                        self.store, db, r)):
                chain = (product_work.advanced_session_chain(self.store, db, r, now,
                                                             require_binding=True, require_conversation=False)
                         if expected_advanced_session or product_work.advanced_session_required(r)
                         else product_work.advanced_continuation_chain(self.store, db, r, now)
                         or product_work.advanced_derived_continuation_chain(self.store, db, r, now))
                if not chain or expected_original is not None and chain["original"]["request_id"] != expected_original:
                    raise AdmissionLost("owned successor chain changed before send")
            from services.generation_completion import replacement_send_allowed
            if not replacement_send_allowed(self.store, db, context.kind, context.owner, context.request_id, r):
                raise AdmissionLost("completion original changed before send")
            if context.kind == "image":
                if r.get("_image_quota_failover") and r.get("_completion_of"):
                    from services.account_exit import archived_exit
                    quota_root = self.store.read_receipt(db, "image", context.owner, r["_completion_of"])
                    retired = (quota_root or {}).get("_retired_image_handoff")
                    if retired is not None:
                        origin = self.store.read_receipt(db, "image", context.owner, retired.get("original_id")) if isinstance(retired, dict) else None
                        if not origin or not archived_exit(self.store, db, origin, commit=final_guard, queued_owner=context.owner):
                            raise AdmissionLost("retired quota origin returned before send")
                if r.get("_retired_image_handoff") is not None:
                    from services.account_exit import archived_exit
                    from services.retired_image_handoff import switch_ready
                    marker = r["_retired_image_handoff"]
                    original = self.store.read_receipt(db, "image", context.owner, marker.get("original_id")) if isinstance(marker, dict) else None
                    parent = self.store.runtime(db, (original or {}).get("_product_work_key", ""))
                    if (not parent or not switch_ready(self.store, db, parent, r, now)
                            or not r.get("provider_account_identity") or not r.get("provider_binding_id")
                            or r["provider_account_identity"] == original.get("provider_account_identity")
                            or r["provider_binding_id"] == original.get("provider_binding_id")
                            or not archived_exit(self.store, db, original, commit=final_guard, queued_owner=context.owner)):
                        raise AdmissionLost("retired image authority changed before send")
                if r.get("_confirmed_terminal_successor") is not None:
                    from services.confirmed_terminal_attempt import validate_image_receipt
                    validate_image_receipt(self.store, db, context.owner, r, now)
                from services.image_quota_successor import excluded_account
                excluded = excluded_account(r)
                if excluded and r.get("provider_account_identity") == excluded:
                    raise AdmissionLost("quota failover selected original image account")
                if r.get("_image_account_handoff") is not None:
                    from services.image_account_handoff import validate_before_send
                    from services.image_thread import ImageThreadError
                    try:
                        validate_before_send(self.store, db, context.owner, r, now)
                    except ImageThreadError:
                        raise AdmissionLost("image account handoff changed before send") from None
            if r.get("_completion_of"):
                original = self.store.read_receipt(db, context.kind, context.owner, r["_completion_of"]) or {}
                original_work = self.store.runtime(db, original.get("_work_key", ""))
                if original_work and original_work.get("state") != "active":
                    raise AdmissionLost("WORK_NOT_ACTIVE")
            if context.kind == "text" and r.get("_retry_unsent_of"):
                # _run validates this relationship before binding/network I/O.
                # Re-run the same retained-input and original-eligibility
                # derivation at the irreversible send edge: P may have been
                # paused or its input/hash may have changed after that first
                # check but before this transaction.
                from services.conversation_binding_service import ConversationBindingError
                from services.text_task_service import TextTaskService
                original_id = r["_retry_unsent_of"]
                row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                 (context.owner, original_id)).fetchone()
                try:
                    if not row or r.get("_retry_unsent_input_hash") != row[0]:
                        raise ValueError
                    original = json.loads(row[1])
                    retained = self.store.load_input(original["_input_ref"])
                    stored = self.store.load_input(r["_input_ref"])
                    envelope = {key: stored.get(key) for key in TextTaskService.RETRY_UNSENT_FIELDS}
                    expected = TextTaskService._unsent_retry_body_at(
                        context.owner, original_id, row[0], original, retained, envelope,
                        context.request_id, now=now,
                    )
                    if stored != expected:
                        raise ValueError
                    observed = getattr(context, "_bound_unsent_completed_turns", [])
                    if observed:
                        fresh = TextTaskService._unsent_retry_completed_turns_at(
                            self.store, db, context.owner, original,
                        )
                        if any(turn not in fresh for turn in observed):
                            raise ValueError
                except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
                    raise AdmissionLost("unsent retry original changed before send") from None
            requested = r.get("_requested_account_identity")
            if (r.get("_requested_account_ref") and not requested
                    or requested and r.get("provider_account_identity") != requested):
                raise AdmissionLost("requested Chat account changed before send")
            marker = r.get("_temporary_chat_second_slot")
            if marker is not None:
                settings = self._settings()
                trial = settings.get("temporary_chat_second_slot")
                if (not isinstance(marker, dict) or not isinstance(trial, dict)
                        or type(marker.get("expires_at")) is not int
                        or settings.get("revision", 0) != marker.get("revision")
                        or any(trial.get(key) != marker.get(key)
                               for key in ("account_identity", "request_id", "expires_at"))
                        or r.get("provider_account_identity") != marker.get("account_identity")
                        or context.request_id != marker.get("request_id")
                        or now >= marker.get("expires_at", 0)):
                    raise AdmissionLost("temporary second Chat turn was stopped or expired before send")
            firstsend_marker = r.get("_temporary_firstsend_model_trial")
            if firstsend_trial is not None:
                settings = self._settings()
                trial = settings.get("temporary_firstsend_model_trial")
                target = _firstsend_model_trial_target(trial, context.request_id)
                if (not isinstance(firstsend_marker, dict) or not isinstance(trial, dict)
                        or type(firstsend_marker.get("expires_at")) is not int
                        or settings.get("revision", 0) != firstsend_marker.get("revision")
                        or not isinstance(target, dict) or any(target.get(key) != firstsend_marker.get(key)
                               for key in ("account_identity", "request_id", "expires_at"))
                        or r.get("provider_account_identity") != firstsend_marker.get("account_identity")
                        or context.request_id != firstsend_marker.get("request_id")
                        or now >= firstsend_marker.get("expires_at", 0)
                        or r.get("model") != _COMBINED_COPY_MODEL
                        or r.get("_submission_started") is not False
                        or _combined_copy_send_evidence(r)):
                    raise AdmissionLost("temporary first-send model trial was stopped or expired before send")
            if context.kind == "image" and r.get("_image_thread"):
                # Only these exact same-owner originals participate in the
                # predecessor check. Keep full source bytes for its fingerprint,
                # without decoding every unrelated historical image payload.
                thread = r["_image_thread"]
                owned = {}
                for task_id in (thread.get("previous_task_id"), thread.get("edit_source_task_id")):
                    if task_id and task_id not in owned:
                        task = self.store.read_receipt(db, "image", context.owner, task_id)
                        if task:
                            owned[task_id] = task
                source = owned.get(thread.get("edit_source_task_id")) or {}
                selected_id = (source.get("_completion") or {}).get("selected_id")
                if selected_id and selected_id not in owned:
                    selected = self.store.read_receipt(db, "image", context.owner, selected_id)
                    if selected:
                        owned[selected_id] = selected
                binding, blocked = predecessor_state(r, owned)
                if blocked or any(r.get(k) != v for k, v in binding.items()):
                    raise AdmissionLost("original image thread predecessor changed before send")
            missing_node_image_id = None
            missing_node_completed_predecessors = set()
            if context.kind == "text" and r.get("_supersedes_request_id"):
                from services.text_task_service import TextTaskService
                previous = TextTaskService._validate_supersede(self.store, db, context.owner, r, now)
                gallery = getattr(context, "gallery_handoff_original", None)
                if (gallery or (previous or {}).get("_verified_gallery") or (previous or {}).get("_gallery_continuation")
                        or (previous or {}).get("_length_transfer")) and (
                        not getattr(context, "gallery_handoff_checked", False) or previous != gallery):
                    raise AdmissionLost("source conversation changed before send")
                if r.get(TextTaskService.MISSING_NODE_RETRY_FIELD):
                    if not TextTaskService._missing_node_model_rejection_retry(
                            self.store, db, context.owner, r, now):
                        raise AdmissionLost("missing-node retry ordering changed before send")
                    missing_node_image_id = r[TextTaskService.MISSING_NODE_RETRY_FIELD]
            if context.kind == "text" and "_missing_successor_resume" in r:
                from services.text_task_service import TextTaskService
                missing_attempt = TextTaskService._missing_successor_attempt(r)
                if not missing_attempt or missing_attempt["state"] != "reserved":
                    raise AdmissionLost("missing-successor resend has no unused reservation")
                if not r.get("_supersedes_request_id"):
                    from services.listing_program import current_waiting_text
                    from services.listing_screen import rejected
                    if (not r.get("_listing_program") or not r.get("_product_work_key")
                            or not current_waiting_text(self.store, db, context.owner, context.request_id, r)
                            or not TextTaskService._unsent_missing_successor(r)
                            or not (TextTaskService._workbench_derived_mode_eligible(
                                missing_attempt["prior"], "413_request_missing", now)
                                or rejected(missing_attempt["prior"], now))):
                        raise AdmissionLost("rejected listing message changed before send")
                r["_missing_successor_resume"] = {
                    **missing_attempt, "state": "submitted", "submitted_at": now,
                }
            if context.kind == "text" and (r.get("_codex_rejected_retry_of")
                                           or getattr(context, "expected_codex_rejected_retry", None)):
                from services.codex_text_fallback import validate_rejected_retry_before_send
                # This is evidence invalidation, not a transient capacity
                # race: durable_forward records it as failed/not_sent.  Do
                # not convert the binding error into AdmissionLost, which
                # would requeue E forever after D has a late result.
                validate_rejected_retry_before_send(self.store, db, context.owner, r)
            elif context.kind == "image":
                # A4 may send only after its exact C completed successfully.
                # The structural proof identifies the two historical text
                # barriers R/P that this one image is permitted to pass; no
                # unrelated UNKNOWN receipt is released.
                missing_node_link = _missing_node_retry_image_parent(
                    self.store, db, context.owner, context.request_id, now,
                )
                if missing_node_link:
                    parent_message_id, parent_id, root_id = missing_node_link
                    missing_node_completed_predecessors.update({parent_id, root_id})
                    saved_parent = r.get("_missing_node_retry_request_parent_message_id")
                    if saved_parent is not None and saved_parent != parent_message_id:
                        raise AdmissionLost("missing-node image continuation parent changed before send")
                    r.update(_missing_node_retry_request_parent_message_id=parent_message_id,
                             request_parent_message_id=parent_message_id)
            if context.kind == "text" and r.get("_public_session_ref") and r.get("_previous_request_id") and not r.get("_terminal_empty_correction_of") and not r.get("_same_session_retry_of"):
                previous = self.store.read_receipt(db, "text", context.owner, r["_previous_request_id"]) or {}
                if (r.get("_public_previous_waiting") or previous.get("status") != "succeeded"
                        or previous.get("upstream_outcome") == "unknown"
                        or any(r.get(key) != previous.get(key) for key in ("provider_binding_id", "provider_account_identity", "conversation_id"))
                        or r.get("_submission_parent_message_id") != previous.get("parent_message_id")):
                    raise AdmissionLost("original Chat predecessor is not confirmed before send")
            for root_id, child_id in getattr(context, "expected_rejected_listing_roots", ()):
                root = self.store.read_receipt(db, "text", context.owner, root_id)
                child = (rejected_listing_root_released(
                    self.store, db, context.owner, root, now) if root else None)
                if (child is None or child.get("request_id") != child_id
                        or physical_conversation_key(root) != physical_conversation_key(r)
                        or r.get("_product_work_key") != root.get("_product_work_key")):
                    raise AdmissionLost("original listing successor changed before send")
            physical = physical_conversation_key(r)
            needs_image_capacity = (r.get("_route") != "codex"
                                    and (context.kind == "image" or r.get("_operation") == "image"))
            active_statuses = ("queued", "not_started", "running", "unknown", "failed", "error")
            # A bound conversation or image still needs every physical and
            # unfinished reservation. A fresh independent text can first
            # check just the rows able to hold or transfer a shared turn.
            def guard_rows(*, turn_only=False):
                active, completed = self.store.send_guard_receipts(db, active_statuses, turn_only=turn_only)
                if r.get("_submission_started") is False:
                    for kind, owner, request_id, row in active:
                        if (kind, owner, request_id) == (context.kind, context.owner, context.request_id):
                            row["_turn_reserved"] = True
                            break
                    else:
                        raise AdmissionLost("original task claim changed")
                return active, completed

            capacity_receipts = None
            turn_only = not physical and not needs_image_capacity and r.get("_submission_started") is False
            if r.get("_route", "chat") == "chat":
                capacity_receipts, corrections = guard_rows(turn_only=turn_only)
            if physical or needs_image_capacity:
                occupancy = ([(kind, owner, request_id, other)
                              for kind, owner, request_id, other in capacity_receipts
                              if other.get("status") in active_statuses or other.get("upstream_unfinished") == 1]
                             if capacity_receipts is not None else self.store.claim_receipts(
                                 db, statuses=active_statuses, include_upstream_unfinished=True))
            else:
                occupancy = ()
            if physical:
                for other_kind, other_owner, other_id, other in occupancy:
                    if (context.kind == "text" and other_kind == "image"
                            and other.get("id") == missing_node_image_id):
                        continue
                    if (context.kind == "image" and other_kind == "text" and other_owner == context.owner
                            and other_id in missing_node_completed_predecessors):
                        continue
                    if (other_kind != context.kind and physical_conversation_key(other) == physical
                            and unfinished(other_kind, other)
                            and (other.get("status") == "running" or unresolved_result(other_kind, other)
                                 or int(other.get("_sequence") or 0) < int(r.get("_sequence") or 0))):
                        if (context.kind == "image" and other_kind == "text" and other_owner == context.owner
                                and (_image_follows_completed_text(self.store, db, context.owner, r, other, now)
                                     or _image_follows_terminal_missing_message_successor(
                                         self.store, db, context.owner, r, other, now)
                                     and ((other.get("_submission_parent_message_id") or other.get("parent_message_id")),
                                          other.get("request_message_id")) in getattr(
                                              context, "legacy_missing_message_anchors", ())
                                     or (rejected := rejected_listing_root_released(
                                         self.store, db, context.owner, other, now)) is not None
                                     and r.get("_product_work_key") == other.get("_product_work_key")
                                     and r.get("_source") == other.get("_source")
                                     and type(r.get("_sequence")) is int
                                     and r["_sequence"] > rejected.get("_sequence", 0))):
                            continue
                        raise AdmissionLost("original physical conversation is occupied before send")
            sequence = int(r.get("_send_sequence") or 0)
            if r.get("_submission_started") and sequence <= int(r.get("_last_sent_sequence") or 0):
                raise AdmissionLost("original model request was already submitted")
            if capacity_receipts is not None:
                def turn_snapshot(active, completed):
                    active.extend(completed)
                    return self._snapshot(accounts, active, self._settings(), {}, now, {}, db=db, capacity_only=True,
                                          queued_behind=context.queued_behind)

                snapshot = turn_snapshot(capacity_receipts, corrections)
                if turn_only:
                    # Omitting e.g. a queued extension of a completed prefix
                    # can keep an old turn counted. Never refuse a send on that
                    # basis. Restore the full evidence in this same transaction.
                    selected_key = next((account_clock_key(a) for a in accounts
                                         if a.get("provider_account_identity") == r.get("provider_account_identity")), None)
                    turn = next((s for s in snapshot.resources if s.key == "chat_turn:" + str(selected_key)), None)
                    if turn is None or turn.occupied is None or turn.occupied > turn.capacity:
                        snapshot = turn_snapshot(*guard_rows())
            authority_deadline = getattr(context, "_prepared_authority_deadline", None)
            remaining_authority = (None if authority_deadline is None else
                                   max(0.0, authority_deadline - time.monotonic()))
            if remaining_authority is not None and remaining_authority <= 0:
                raise AccountAuthorityBusy("account authority busy")
            final_guard.enter_context(self._bounded_account_guard(loaded=True, max_wait_seconds=remaining_authority))
            current_rows = self._rows()
            if not self._same_account_authority(accounts, current_rows):
                raise AccountAuthorityBusy("account authority busy")
            selected_rows = [a for a in current_rows if a.get("provider_account_identity") == r.get("provider_account_identity")]
            selected = selected_rows[0] if len(selected_rows) == 1 else None
            prepared_fence = getattr(context, "_prepared_authority_fence", None)
            if prepared_fence is not None:
                fields = _PREPARED_AUTHORITY_FIELDS
                expected_account, expected_receipt, expected_hash = prepared_fence
                current_account = (selected.get("provider_account_identity"), selected.get("account_id"),
                                   selected.get("access_token"), selected.get("source_type")) if selected else None
                if (current_account != expected_account or tuple(r.get(k) for k in fields) != expected_receipt
                        or _prepared_request_hash(db, context) != expected_hash):
                    raise AdmissionLost("original prepared account changed before send")
                if r.get("provider_binding_id"):
                    try:
                        bound_identity = self.accounts.get_bound_account_identity(r["provider_binding_id"])
                    except RuntimeError:
                        raise AdmissionLost("original prepared binding changed before send") from None
                    if bound_identity != r.get("provider_account_identity"):
                        raise AdmissionLost("original prepared binding changed before send")
            if requested and selected is not None and context.kind == "text" and r.get("_operation", "text") != "image" and r.get("_route", "chat") == "chat":
                if (selected_route is None
                        or self.accounts._normalize_account_type(selected.get("type")) not in getattr(selected_route, "account_types", selected_route)
                        or not self._model_account_matches(selected, selected_route)
                        or self.accounts.get_bound_account_identity(r.get("provider_binding_id")) != requested):
                    raise AdmissionLost("selected Chat model or binding changed before send")
            if selected is None or selected.get("managed_disabled") or selected.get("status") in {"禁用", "异常", "限流"}:
                raise AdmissionLost("original account is unavailable before send")
            if (r.get("_route", "chat") == "chat" and (not selected.get("access_token")
                    or str(selected.get("source_type") or "web") not in {"web", "oauth_login", "password"})):
                raise AdmissionLost("original Chat authorization unavailable before send")
            if context.kind == "image" or r.get("_operation") == "image":
                if image_capacity(selected, self._settings(), r.get("model", "gpt-image-2")) <= 0:
                    raise AdmissionLost("original image capability is unavailable before send")
                blocked = image_quota_refusals(r)
                if blocked is None:
                    raise AdmissionLost("invalid image quota refusal before send")
                refused_at = blocked.get(r.get("provider_account_identity"))
                if refused_at is not None:
                    from services.image_quota_successor import restored_at
                    if restored_at(selected, refused_at, now) is None:
                        raise AdmissionLost("image quota recovery changed before send")
                if r.get("provider_binding_id"):
                    try:
                        bound_identity = self.accounts.get_bound_account_identity(r["provider_binding_id"])
                    except RuntimeError:
                        raise AdmissionLost("original image binding changed before send") from None
                    if bound_identity != r.get("provider_account_identity"):
                        raise AdmissionLost("original image binding changed before send")
            send_observation = {}
            if r.get("_route") == "codex":
                if self.codex is None or self.codex._eligible_account(selected, "" if context.kind == "image" or r.get("_operation") == "image" else r.get("model", ""), allow_probe=False) is None:
                    raise AdmissionLost("original Codex model is unavailable before send")
                expected = getattr(context, "expected_codex_quota_bucket", None)
                if expected is not None and self.codex.quota_decision(selected, r.get("model", ""))["quota_bucket"] != expected:
                    raise AdmissionLost("original Codex quota changed before send")
            else:
                if context.kind == "image" or r.get("_operation") == "image":
                    capacity = image_capacity(selected, self._settings(), r.get("model", "gpt-image-2"))
                    occupied = sum(1 for kind, _, _, other in occupancy
                                   if (kind == "image" or other.get("_operation") == "image")
                                   and other.get("_account_resource") == r.get("_account_resource")
                                   and image_generation_active(kind, other, other.get("status") == "running" or unresolved_result(kind, other)))
                    if capacity < occupied:
                        raise PreparedCapacityBusy("original image capacity decreased before send")
                    send_observation = {"image_capacity_at_send": capacity,
                                        "image_occupied_at_send_including_current": occupied}
                if any(isinstance(limit, dict) and limit.get("feature_name") == execution_model and limit.get("remaining") == 0
                       for limit in selected.get("limits_progress") or []):
                    raise AdmissionLost("original model quota is unavailable before send")
            if r.get("_route", "chat") == "chat":
                # A claimed independent request can wait while a stalled
                # original's next exact-ID read makes verified progress. Reuse
                # the normal snapshot inside this send transaction so that
                # progress re-holds its account slot before either a Chat text
                # or Chat image request posts. Image-specific capacity remains
                # checked independently above; this is the shared account-turn
                # fence only.
                # Do not decode completed image payloads merely to recheck a
                # Chat turn. The status/unfinished filter is the scheduler's
                # existing active-occupancy set; completed text continuations
                # still join it when they can transfer an original turn.
                assert capacity_receipts is not None
                resources = {resource.key: resource for resource in snapshot.resources}
                turn = resources.get("chat_turn:" + account_clock_key(selected))
                capacity = turn.capacity if turn is not None else 0
                # The marker was fully revalidated above. _snapshot sees this
                # request already claimed, so preserve its existing scoped
                # second-slot allowance while still rejecting a newly re-held
                # original that would make the account exceed that allowance.
                if marker is not None:
                    capacity = max(capacity, 2)
                if turn is None or turn.occupied is None:
                    raise AdmissionLost("original Chat account capacity changed before send")
                if turn.occupied > capacity:
                    raise PreparedCapacityBusy("original Chat account capacity changed before send")
            # A parent always needs its durable product guard. A legacy
            # receipt can conflict with a product parent only when it has a
            # proven physical conversation identity; do not decode unrelated
            # saved image payloads for a receipt that cannot have such a match.
            product_guard_needed = bool(r.get("_product_work_key")) or bool(
                r.get("conversation_id") and (r.get("provider_account_identity") or r.get("provider_binding_id")))
            if product_guard_needed:
                from services.work_lifecycle import WorkLifecycleError
                try:
                    product_work.before_send(self.store, db, r)
                except WorkLifecycleError as exc:
                    raise AdmissionLost(exc.code) from None
            if "_gallery_recognition" in r or getattr(context, "gallery_preflight", None):
                chain = product_work.gallery_recognition_chain(self.store, db, context.owner, r, now)
                if not chain or getattr(context, "gallery_preflight", None) != (
                        chain, r.get("_submission_parent_message_id"), r.get("request_parent_message_id"),
                        r.get("request_message_id")):
                    raise AdmissionLost("adopted recognition changed before review")
            # Capacity and product checks can outlast the original lease.
            # Use the send boundary for pacing, not the start of the query.
            now = float(self.clock())
            original_until = scheduling_time(r.get("_claim_until"))
            if original_until is None or not now < original_until:
                raise AdmissionLost("original task claim expired")
            already_started = r.get("_submission_started") or continuing_slots
            workflow_scheduling.before_send(self.store, db, r, now, continuing_slots=continuing_slots)
            if r.get("_supersedes_request_id"):
                r.update(upstream_outcome="unknown", error_code=None, waiting=None)
            elif (context.kind == "text" and r.get("_route", "chat") == "chat"
                  and r.get("_operation", "text") == "text" and not r.get("_forward_protocol")
                  and r.get("upstream_outcome") == "not_sent"):
                # All send guards passed. A prior unsent attempt no longer
                # describes this attempt once its durable send boundary opens.
                r["upstream_outcome"] = "unknown"
            timeline = list(r.get("_execution_timeline") or [])
            if firstsend_trial is not None:
                # Timeline is bounded. Preserve the exact send-edge decision on
                # the existing per-request marker as well, so later result
                # reads never infer an effective model from an active control.
                r["_temporary_firstsend_model_trial"] = {
                    **firstsend_marker,
                    "original_model": _COMBINED_COPY_MODEL,
                    "original_thinking_effort": _COMBINED_COPY_EFFORT,
                    "effective_model": _FIRSTSEND_TRIAL_MODEL,
                    "effective_thinking_effort": _FIRSTSEND_TRIAL_EFFORT,
                    "sent_sequence": sequence,
                    "sent_at": now,
                }
                timeline.append({"stage": "first_send_model_trial_selected", "at": now,
                                 "original_model": _COMBINED_COPY_MODEL,
                                 "original_thinking_effort": _COMBINED_COPY_EFFORT,
                                 "effective_model": _FIRSTSEND_TRIAL_MODEL,
                                 "effective_thinking_effort": _FIRSTSEND_TRIAL_EFFORT})
            timeline.append({"stage": "send_guard_passed", "at": now, **send_observation})
            marker = None
            if send_call_started:
                accepted = next((item.get("at") for item in timeline
                                 if item.get("stage") == "accepted"), r.get("created_ts") or r.get("created_at"))
                claimed = next((item.get("at") for item in timeline
                                if item.get("stage") == "execution_claimed"), None)
                marker = {
                    "stage": "send_call_started",
                    "at": time.time(),
                    "request_ref": hashlib.sha256((context.owner + ":" + context.request_id).encode()).hexdigest()[:24],
                    "account_ref": safe_account_ref(r.get("provider_account_identity")),
                    "model": r.get("model"),
                    "operation": r.get("_operation", "image" if context.kind == "image" else "text"),
                    "source": r.get("_source"),
                    "input_bytes": r.get("_input_bytes"),
                    "queue_wait_seconds": max(0, claimed - accepted) if type(accepted) in (int, float) and type(claimed) in (int, float) else None,
                    "config_revision": marker_settings.get("revision") if isinstance(marker_settings, dict) else None,
                }
                # This is durable pre-transport intent, not proof that HTTP has
                # started. `_submission_started` retains the same UNKNOWN/no-replay
                # boundary if the clock floor cannot subsequently be persisted.
                timeline.append(marker)
            r.update(_submission_started=True, _last_sent_sequence=sequence, _turn_reserved=True,
                     _claim_until=now + self.CLAIM_SECONDS, _execution_timeline=timeline[-EXECUTION_TIMELINE_LIMIT:])
            self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
            # Check the old deadline even though the uncommitted marker has
            # already extended it. Roll back the marker and pacing together.
            def assert_send_current():
                if self._stop.is_set():
                    raise AdmissionLost("PROVIDER_STOPPING")
                checked_at = float(self.clock())
                workflow_scheduling.check_send_window(r.get("_scheduling") or {}, already_started, checked_at)
                if not checked_at < original_until or not _live_claim_deadline(r, checked_at):
                    raise AdmissionLost("original task claim expired")

            assert_send_current()
        # A slow commit can itself cross the boundary. At this point the
        # durable intent must remain on the original, never be requeued as
        # unsent. Stop before returning control to the transport.
        assert_send_current()
        return marker

    def _start_claim_heartbeat(self, context, done, *, name):
        """Renew a fenced claim without letting a busy writer consume its lease."""
        def heartbeat():
            interval = self.CLAIM_SECONDS / 3
            retry_delay = min(self.CLAIM_HEARTBEAT_RETRY_SECS, interval)
            request_ref = hashlib.sha256((context.owner + ":" + context.request_id).encode()).hexdigest()[:24]
            while not done.is_set():
                # A collision may be brief. Budget retries against one lease in
                # monotonic time, even if the wall clock stalls or moves back.
                deadline = time.monotonic() + self.CLAIM_SECONDS
                delay = interval
                if isinstance(context, ExecutionContext) and context.is_preparing() and context._preparation_until:
                    # SQLite commit and thread startup can already have used
                    # the first third of this lease. Join the normal writer
                    # queue now in that case, with the same claim and expiry.
                    wall, local = context._preparation_until
                    remaining = min(wall - float(self.clock()), local - time.monotonic())
                    delay = min(interval, max(0., remaining - 2 * interval))
                if done.wait(delay):
                    return
                warned = False
                while not done.is_set():
                    try:
                        if self.renew_claim(context, writer_deadline=deadline, cancelled=done) is False:
                            context._preparation_until = None
                            return
                        break
                    except Exception as exc:
                        if done.is_set():
                            return
                        # No exception message, input, credential or raw identity.
                        busy = self._sqlite_lock_contention(exc)
                        failure = {"event": "pool_execution_stage", "stage": "claim_heartbeat_failed",
                                   "at": float(self.clock()), "request_ref": request_ref,
                                   "error_type": ("AdmissionLost" if isinstance(exc, AdmissionLost)
                                                  else type(exc).__name__ if type(exc).__name__ in
                                                  {"LocalWriterBusy", "OperationalError", "DatabaseError", "TimeoutError", "OSError"}
                                                  else "ClaimRefreshError")}
                        if isinstance(exc, sqlite3.Error) and type(getattr(exc, "sqlite_errorcode", None)) is int:
                            failure["sqlite_errorcode"] = exc.sqlite_errorcode
                        if not warned or not busy:
                            logger.warning(failure)
                            warned = True
                        if not busy:
                            if isinstance(exc, AdmissionLost):
                                context._preparation_until = None
                            return
                        # A real SQLite busy error can use the remaining part
                        # of the budget. Do not queue a final attempt with less
                        # than one SQLite busy-timeout tick left.
                        if (deadline - time.monotonic() <= retry_delay or done.wait(retry_delay)
                                or deadline - time.monotonic() < .001):
                            if not done.is_set():
                                # Leave the recorded claim untouched. Normal expiry
                                # checks distinguish an unsent turn from a sent one.
                                logger.warning({**failure, "stage": "claim_heartbeat_exhausted"})
                            return
        def maintain():
            try:
                heartbeat()
            finally:
                # A previous owner must also leave local binding and FIFO
                # waits when renewal ends. Temporary writer contention that
                # recovers inside the lease never reaches this branch.
                if not done.is_set() and context.claimed_at is not None:
                    with self._capacity_condition:
                        context._renewal_ended.set()
                        self._capacity_condition.notify_all()

        heart = threading.Thread(target=maintain, name=name, daemon=True)
        heart.start()
        return heart

    def execute(self, context):
        context._prepared_preserved_cursor = None
        if hasattr(context, "_prepared_input_identity"):
            del context._prepared_input_identity
        if self._stop.is_set():
            self._reject_before_send(context, AdmissionLost("PROVIDER_STOPPING"))
            return
        done = threading.Event()
        heart = self._start_claim_heartbeat(context, done, name="original-task-heartbeat")
        try:
            with self.store.connect() as db:
                r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
                expected_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (context.owner, context.request_id)).fetchone()[0] if context.kind == "text" else r.get("request_hash")
                context.legacy_missing_message_anchors = (
                    _legacy_image_missing_message_anchors(
                        self.store, db, context.owner, r, float(self.clock()))
                    if context.kind == "image" else ())
            try:
                body = self.store.load_input(r["_input_ref"])
            except (OSError, ValueError, TypeError):
                self.update_claim(context, status="failed" if context.kind == "text" else "error",
                                  error_code="TASK_INPUT_UNAVAILABLE", _turn_reserved=False, upstream_unfinished=False)
                return
            if context.kind == "text":
                from services.text_task_service import TextTaskService
                _, actual_hash = TextTaskService._submission_identity(context.owner, body)
            else:
                from services.image_task_service import _request_hash
                actual_hash = _request_hash(body["mode"], body["payload"])
            if actual_hash != expected_hash:
                self.update_claim(context, status="failed" if context.kind == "text" else "error",
                                  error_code="TASK_INPUT_UNAVAILABLE", _turn_reserved=False, upstream_unfinished=False)
                return
            if context.kind == "text":
                # Local to this execution, after the retained input was hashed.
                # A later database hash alone cannot identify what was prepared.
                context._prepared_input_identity = (expected_hash, r.get("_input_ref"))
                # Keep the retained original and its request hash intact.  The
                # closed compactor returns an execution-only copy, after the
                # immutable-input check and before the existing send guard.
                if _legacy_combined_copy_scope(context, r, body) and _combined_copy_send_evidence(r):
                    # A historically inconsistent queued receipt must not send
                    # again merely because its old submission flag was lost.
                    # The exact original remains recoverable as UNKNOWN.
                    with self.store.transaction() as db:
                        current = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
                        if (current and current.get("_claim_id") == context.claim and current.get("status") == "running"
                                and _legacy_combined_copy_scope(context, current, body)
                                and _combined_copy_send_evidence(current)):
                            current.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                                           upstream_outcome="unknown", _submission_started=True,
                                           _turn_reserved=True, _claim_until=0)
                            self.store.write_receipt(db, context.kind, context.owner, context.request_id, current)
                    return
                frozen_body = body
                if r.get("_listing_program") == context.request_id:
                    from services.listing_program_adoption import selected_first_input
                    body = selected_first_input(self, context, r, body)
                try:
                    body = _compact_queued_combined_copy(context, r, body, self.store, self.clock)
                except Exception as exc:
                    from services.conversation_binding_service import ConversationBindingError
                    if not isinstance(exc, ConversationBindingError):
                        raise
                    # A recognised legacy shape that cannot be proven safe is
                    # a deterministic pre-send failure.  Do not requeue it
                    # into an endless claim/compaction loop, and never turn a
                    # lost-claim or storage failure into a terminal result.
                    with self.store.transaction() as db:
                        current = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
                        if current and current.get("_claim_id") == context.claim and current.get("status") == "running":
                            current.update(status="failed", error_code=getattr(exc, "code", None) or "CHAT_DERIVED_INPUT_INVALID",
                                           upstream_outcome="not_sent", upstream_unfinished=False,
                                           _turn_reserved=False, _claim_until=0)
                            record_unsent_failure(context, current, float(self.clock()), type(exc).__name__)
                            self.store.write_receipt(db, context.kind, context.owner, context.request_id, current)
                    return
                # A single, explicitly armed original may select the proven
                # instant execution model.  This happens only after the
                # immutable frozen-input/hash check and remains an in-memory
                # body copy; before_send revalidates the marker and prepared
                # exact-account proof immediately before the model POST.
                body = _firstsend_model_execution_body(
                    context, r, body, self.store, self._settings(), self.clock,
                    scope_body=frozen_body,
                )
                # The exact bound catalog read must complete before the
                # handler acquires its per-account HTTP send clock.  The
                # final guard consumes only the prepared in-memory route and
                # rejects it if that proof, binding or control has changed.
                self._prepare_firstsend_model_capability(context)
            missing_node_retry_parent = None
            if context.kind == "image":
                # Resolve C's output parent for the in-memory A4 execution
                # copy. The durable input remains unchanged and was hashed
                # above; this receipt metadata is rechecked by before_send at
                # the real network edge before the bound-image protocol reads
                # the conversation.
                with self.store.transaction() as db:
                    current = self.store.read_receipt(db, "image", context.owner, context.request_id)
                    if not current or current.get("_claim_id") != context.claim:
                        raise AdmissionLost("original task claim expired")
                    link = _missing_node_retry_image_parent(
                        self.store, db, context.owner, context.request_id, float(self.clock()),
                    )
                    if link:
                        missing_node_retry_parent = link[0]
                        saved_parent = current.get("_missing_node_retry_request_parent_message_id")
                        if saved_parent is not None and saved_parent != missing_node_retry_parent:
                            raise AdmissionLost("missing-node image continuation parent changed before execution")
                        current.update(_missing_node_retry_request_parent_message_id=missing_node_retry_parent,
                                       request_parent_message_id=missing_node_retry_parent)
                        self.store.write_receipt(db, "image", context.owner, context.request_id, current)
                        r.update(_missing_node_retry_request_parent_message_id=missing_node_retry_parent,
                                 request_parent_message_id=missing_node_retry_parent)
            payload = body["payload"] if context.kind == "image" else body
            if context.kind == "image" and r.get("_same_session_retry_of"):
                from services.generation_completion import same_session_retry
                with self.store.connect() as db:
                    original = self.store.read_receipt(db, "image", context.owner, r["_same_session_retry_of"])
                    previous_id = ((original or {}).get("_image_thread") or {}).get("previous_task_id")
                    previous = self.store.read_receipt(db, "image", context.owner, previous_id) if previous_id else None
                if (not same_session_retry(original, r) or original.get("result_file_ids")
                        or original.get("result_sediment_ids") or original.get("data")
                        or original.get("recovery_phase") == "download_image_result"):
                    self.update_claim(context, status="error", error_code="COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED",
                                      upstream_outcome="not_sent", _turn_reserved=False, upstream_unfinished=False)
                    return
                payload["_failed_retry_original"] = original
                payload["_failed_retry_predecessor"] = previous
            payload.update({k: r[k] for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "_requested_account_ref", "_requested_account_identity") if r.get(k)})
            if context.kind == "image" and r.get("_image_thread"):
                payload.update({k: r[k] for k in ("_image_thread", "_image_thread_predecessor_message",
                    "_image_thread_predecessor_result_ids", "conversation_id", "parent_message_id") if r.get(k)})
                self.update_claim(context, _image_thread_request_parent=r.get("parent_message_id") or None)
            if missing_node_retry_parent:
                payload["parent_message_id"] = missing_node_retry_parent
            payload["_admission_claim"] = context.claim
            payload["_request_message_id"] = r.get("request_message_id")
            if self._stop.is_set():
                self._reject_before_send(context, AdmissionLost("PROVIDER_STOPPING"))
                return
            if context.kind == "image" and r.get("_retired_image_handoff"):
                # Image reference upload precedes the generation POST. Check
                # the withdrawn-account proof before entering the handler as
                # well as at the later irreversible generation send guard.
                from services.account_exit import archived_exit
                from services.retired_image_handoff import switch_ready
                with self._final_guard_transaction(context) as (db, _accounts, final_guard):
                    current = self.store.read_receipt(db, "image", context.owner, context.request_id)
                    marker = (current or {}).get("_retired_image_handoff")
                    original = self.store.read_receipt(db, "image", context.owner, marker.get("original_id")) if isinstance(marker, dict) else None
                    parent = self.store.runtime(db, (original or {}).get("_product_work_key", ""))
                    now = float(self.clock())
                    if (not current or current.get("_claim_id") != context.claim or current.get("status") != "running"
                            or not _live_claim_deadline(current, now) or not parent
                            or not switch_ready(self.store, db, parent, current, now)
                            or not archived_exit(self.store, db, original, commit=final_guard, queued_owner=context.owner)):
                        raise AdmissionLost("retired image authority changed before preparation")
            if context.kind == "image" and r.get("_image_quota_failover") and r.get("_completion_of"):
                from services.account_exit import archived_exit
                from services.generation_completion import replacement_send_allowed
                with self._final_guard_transaction(context) as (db, _accounts, final_guard):
                    current = self.store.read_receipt(db, "image", context.owner, context.request_id)
                    root = self.store.read_receipt(db, "image", context.owner, r["_completion_of"])
                    retired = (root or {}).get("_retired_image_handoff")
                    if retired is not None:
                        origin = self.store.read_receipt(db, "image", context.owner, retired.get("original_id")) if isinstance(retired, dict) else None
                        if (not current or current.get("_claim_id") != context.claim or current.get("status") != "running"
                                or not _live_claim_deadline(current, float(self.clock()))
                                or not replacement_send_allowed(self.store, db, "image", context.owner, context.request_id, current)
                                or not origin or not archived_exit(self.store, db, origin, commit=final_guard, queued_owner=context.owner)):
                            raise AdmissionLost("retired quota origin changed before preparation")
            with executing(context):
                self.handlers[context.kind](context, body)
                if context.preparation_lost:
                    raise AdmissionLost("original task claim expired")
        except Exception as exc:
            if context.preparation_lost:
                self._reject_before_send(context, AdmissionLost("original task claim expired"))
                return
            with self.store.transaction() as db:
                r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
                if r and r.get("_claim_id") == context.claim and r.get("status") == "running":
                    context.append_stream_events(r)
                    if original_send_uncertain(context.kind, r):
                        _retain_uncertain_original(context.kind, context.owner, context.request_id, r)
                    elif scheduling_time(r.get("_claim_until")) is not None:
                        record_unsent_failure(context, r, float(self.clock()), type(exc).__name__)
                        r.update(status="queued", _claim_id=None, _claim_until=0, _executing=False,
                                 _turn_reserved=False, upstream_unfinished=False,
                                 _ready_at=float(self.clock()) + 1)
                        reset_unsent_image_attempt(context.kind, r)
                    self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
            context._stream_events.clear()
        finally:
            if hasattr(context, "_prepared_input_identity"):
                del context._prepared_input_identity
            context._prepared_preserved_cursor = None
            context._listing_uploads = None
            done.set()
            heart.join()
            with self.store.transaction() as db:
                r = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
                if r and r.get("_claim_id") == context.claim:
                    r["_executing"] = False
                    if context.kind == "text":
                        from services.text_task_service import TextTaskService
                        TextTaskService.retire_recovered_final_after_sender_exit(r, context.claim)
                    elif context.kind == "image":
                        retire_finished_image_turn(r, float(self.clock()), exiting_claim=context.claim)
                    if (not original_send_uncertain(context.kind, r) and scheduling_time(r.get("_claim_until")) is not None
                            and r.get("error_code") in {"CONVERSATION_OUTCOME_UNKNOWN", "CONVERSATION_BINDING_UNAVAILABLE",
                                                        "IMAGE_RESOURCE_UNAVAILABLE"}):
                        unopened = context.kind == "text" and self._unopened_listing(db, r, float(self.clock()))
                        if not unopened or self._current_unopened_turn(db, context.owner, context.request_id, r):
                            record_unsent_failure(context, r, float(self.clock()))
                            if unopened:
                                self._resume_unopened_listing(r)
                            r.update(status="queued", _claim_id=None, _claim_until=0, _executing=False,
                                     _turn_reserved=False, upstream_unfinished=False,
                                     _ready_at=float(self.clock()) + 1)
                            reset_unsent_image_attempt(context.kind, r)
                    self.store.write_receipt(db, context.kind, context.owner, context.request_id, r)
            # The durable terminal/unsent transition is now visible to the
            # planner.  Wake independent work before writing the optional
            # terminal timeline observation; the latter must never delay a
            # newly-free account or executor slot.
            self.wake()
            try:
                context.record_outcome()
            except Exception:
                logger.warning({"event": "pool_outcome_unavailable", "layer": "provider"})


def configure_original_task_admission():
    from services.account_service import account_service
    from services.text_task_service import text_task_service
    from services.image_task_service import image_task_service
    from services.codex_service import codex_service
    from utils.helper import is_codex_image_model
    admission = PoolAdmission(text_task_service.store, account_service, codex=codex_service)
    admission.register("text", lambda context, body: text_task_service._run(context.owner, context.request_id, body))
    def image(context, body):
        payload = body["payload"]
        payload["retain_conversation"] = not is_codex_image_model(str(payload.get("model") or "gpt-image-2"))
        image_task_service._run_task(context.owner + ":" + context.request_id, body["mode"], payload,
                                     body["identity"], str(payload.get("model") or "gpt-image-2"))
    admission.register("image", image)
    admission.recoveries["text"] = lambda owner, request_id: text_task_service.read(
        owner, request_id, _scheduled_recovery=True)
    admission.dependent_recovery = lambda owner, request_id, child_id: text_task_service.read(
        owner, request_id, _dependent_waiting_id=child_id)
    admission.recoveries["image"] = lambda owner, request_id: image_task_service.resume_poll({"id": owner, "role": "user"}, request_id)
    text_task_service.admission = admission
    admission.listing_text = text_task_service
    image_task_service.admission = admission
    from services.listing_program import configured_executor
    admission.listing_executor = configured_executor(text_task_service, image_task_service)
    from services.work_lifecycle import WorkLifecycleService
    admission.work_lifecycle = WorkLifecycleService(text_task_service, image_task_service)
    from services.generation_completion import GenerationCompletionService
    admission.generation_completion = GenerationCompletionService(text_task_service, image_task_service, admission.work_lifecycle)
    return admission
