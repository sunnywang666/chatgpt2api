"""Bounded completion of a pure generation step, without rewriting its receipt.

An ended or freshly verified empty original branch is retried in its original
account and conversation. Its reserved ID,
original input and selected result live on the original receipt in the existing
SQLite transaction. Ordinary result reads never authorize another model send.
"""
from __future__ import annotations

import copy
import json
import math
import re
import time
import uuid

from services.receipt_inputs import verified_retryable_empty
from services.task_store import image_poll_window, original_lookup_gap, recovery_lease_available, scheduling_time
from services.work_lifecycle import WorkLifecycleError


class CompletionError(WorkLifecycleError):
    pass


def _returned_before_image_send(row, owner, rid, now):
    """Identify an existing upload retry released before its first model call.

    An older allocator changed not_submitted to not_sent on capacity loss,
    then attributed the earlier failed upload to this still-unsent claim.
    Read only the recorded release of this exact request. Never infer it
    from an elapsed lease, a failed GET, or a generic upstream error.
    """
    import hashlib

    if (row.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN" or row.get("status") != "error"
            or row.get("upstream_outcome") != "unknown" or row.get("upstream_unfinished") is not True
            or row.get("_submission_started") is not False or row.get("upstream_submission_started") is not False
            or row.get("_executing") is not False or row.get("_claim_id") is not None
            or type(row.get("_claim_until")) not in (int, float) or row["_claim_until"] != 0
            or row.get("recovery_retryable") is not True or row.get("owner_id") != owner or row.get("id") != rid
            or not isinstance(row.get("waiting"), dict) or row["waiting"].get("reasons") != ["original_send_unconfirmed"]
            or any(row.get(k) for k in ("_send_hold", "_recovery_suppressed", "_recovery_paused",
                                        "recovery_claim_id", "_recovery_claim_id", "_completion",
                                        "_completion_of", "_forward_protocol", "_attempt_finished_at"))
            or not recovery_lease_available(row, now)):
        return False
    events = row.get("_execution_timeline")
    if not isinstance(events, list) or not events or not all(isinstance(e, dict) for e in events):
        return False
    last = events[-1]
    request_ref = hashlib.sha256((owner + ":" + rid).encode()).hexdigest()[:24]
    if (last.get("stage") != "pre_submit_failure" or last.get("phase") != "before_submit"
            or last.get("error_type") != "AdmissionLost" or last.get("reason") != "chat_capacity_changed"
            or last.get("request_ref") != request_ref):
        return False
    markers = [i for i, e in enumerate(events) if e.get("stage") == "not_submitted_retry_queued"]
    if len(markers) != 1 or not 0 < markers[0] < len(events) - 2:
        return False
    i = markers[0]
    failure = events[i].get("failure")
    finish = events[i - 1]
    return bool(isinstance(failure, dict) and failure == row.get("last_recovery_failure")
                and failure.get("type") == "ImageGenerationError" and failure.get("phase") == "upload_image_reference"
                and finish.get("stage") == "task_finished" and finish.get("task_status") == "failed"
                and finish.get("request_ref") == request_ref
                and all(e.get("stage") == "execution_claimed" for e in events[i + 1:-1]))


def read_only_original_state(state):
    """The common no-successor boundary for a legacy original receipt."""
    return bool(
        isinstance(state, dict)
        and state.get("read_only_original") is True
        and state.get("max_extra_requests") == 0
        and state.get("allow_unconfirmed_retry") is False
        and not state.get("replacement_id")
        and not state.get("prepared_input")
    )


def read_only_original_completion(state):
    """The closed no-result boundary accepted by failure continuation."""
    return bool(
        read_only_original_state(state)
        and not state.get("selected_id")
        and state.get("state") == "needs_attention"
        and state.get("reason") == "COMPLETION_ORIGINAL_ONLY"
        and state.get("next_at") is None
    )


def read_only_original_recovery(state):
    """Persisted no-successor state that may finish an authenticated read."""
    return bool(
        read_only_original_state(state)
        and not state.get("selected_id")
        and state.get("state") in {"checking_original", "needs_attention"}
    )


def read_only_original_selected(state, request_id):
    """Allow only the legacy original itself to remain readable after success."""
    return bool(
        read_only_original_state(state)
        and state.get("selected_id") == request_id
        and state.get("state") == "result_ready"
        and state.get("next_at") is None
    )


def original_image_read_blocked(receipt, now):
    """Recheck under the image claim transaction as well as orchestration."""
    if any(receipt.get(key) for key in (
        "_recovery_paused", "_recovery_suppressed", "_send_hold", "_executing",
    )) or receipt.get("status") == "running":
        return True
    for claim, until in (("_claim_id", "_claim_until"),
                         ("recovery_claim_id", "recovery_lease_until"),
                         ("_recovery_claim_id", "_recovery_claim_until")):
        expiry = receipt.get(until)
        if expiry is not None and (not isinstance(expiry, (int, float))
                or isinstance(expiry, bool) or not math.isfinite(expiry) or expiry > now):
            return True
        if receipt.get(claim) and expiry is None:
            return True
    return False


def successful(kind, receipt):
    return bool(receipt and receipt.get("status") == ("succeeded" if kind == "text" else "success")
                and (receipt.get("content") if kind == "text" else receipt.get("data")))


def cancel_unsubmitted_replacement(store, db, kind, owner, request_id, root, child_id, child):
    """Cancel an unsubmitted child after selecting its saved original.

    The caller holds the store write transaction, shared with before_send.
    Keep the same cancellation and provisional-slot cleanup for public
    completions and internal bound attempts; no additional selection state.
    """
    if (not child or child.get("_submission_started")
            or not (child.get("status") in {"queued", "running"}
                    or child.get("status") in {"failed", "error"}
                    and child.get("upstream_outcome") == "not_sent")):
        return
    child.update(status="failed" if kind == "text" else "error", error_code="COMPLETION_ORIGINAL_RECOVERED",
                 upstream_outcome="not_sent", upstream_unfinished=False, _turn_reserved=False,
                 _claim_id=None, _claim_until=0, _executing=False)
    store.write_receipt(db, kind, owner, child_id, child)
    from services.workflow_scheduling import release_provisional_slot
    release_provisional_slot(store, db, child)
    if child.get("_work_key") and child.get("_work_key") == root.get("_work_key"):
        work = store.runtime(db, root["_work_key"])
        if work and work["last_request_id"] == child_id:
            work["last_request_id"] = request_id
            store.set_runtime(db, work["key"], work)


def unresolved(receipt):
    return bool(receipt.get("status") == "unknown" or receipt.get("upstream_outcome") == "unknown"
                or receipt.get("upstream_unfinished") or receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN")


def ended_image_edit_recheck(receipt):
    """Explicit completion recheck only; does not reopen ordinary polling."""
    state, thread = receipt.get("_completion") or {}, receipt.get("_image_thread") or {}
    return bool(receipt.get("_attempt_finished_at") and receipt.get("mode") == "edit"
                and thread.get("protocol") == "image-thread-v1" and thread.get("previous_task_id")
                and thread.get("previous_task_id") == thread.get("edit_source_task_id")
                and receipt.get("status") == "error" and receipt.get("upstream_outcome") == "unknown"
                and receipt.get("error_code") in {"RESULT_UNRECOVERABLE", "CONVERSATION_OUTCOME_UNKNOWN"}
                and state.get("allow_unconfirmed_retry") is True
                and not any(receipt.get(k) for k in ("_completion_of", "data", "result_file_ids", "result_sediment_ids",
                    "_pending_image_result_ids", "_executing", "recovery_claim_id", "_recovery_paused", "_recovery_suppressed"))
                and not state.get("replacement_id") and not state.get("selected_id"))


def retry_cursor(document, receipt, *, kind="text", now=None, predecessor=None):
    """A fresh, empty original branch; never an arbitrary latest conversation reply.

    This proves where a bounded retry can continue, NOT that an old upstream
    attempt was cancelled. Any result, later user, branch or missing history
    prevents automatic continuation.
    """
    conversation, message = receipt.get("conversation_id"), receipt.get("request_message_id")
    if (not conversation or not message or not isinstance(document, dict)
            or document.get("conversation_id", conversation) != conversation
            or document.get("is_archived") is not False):
        return None
    mapping, head = document.get("mapping"), document.get("current_node")
    if not isinstance(mapping, dict) or not isinstance(head, str) or head not in mapping:
        return None
    original = mapping.get(message)
    if kind == "image" and message not in mapping:
        from services.image_thread import absent_request_parent
        parent = absent_request_parent(document, receipt, predecessor)
        if parent:
            return {"conversation_id": conversation, "request_message_id": message,
                    "retry_parent_message_id": parent, "source": "absent_image_thread_request",
                    "observed_at": time.time() if now is None else now}
        return None
    if (not isinstance(original, dict) or not isinstance(original.get("message"), dict)
            or not isinstance(original["message"].get("author"), dict)
            or original["message"]["author"].get("role") != "user"):
        return None
    expected = receipt.get("request_parent_message_id") or receipt.get("_image_thread_request_parent")
    if expected and original.get("parent") != expected:
        return None
    children = {}
    for node_id, node in mapping.items():
        if isinstance(node, dict) and isinstance(node.get("parent"), (str, type(None))):
            children.setdefault(node.get("parent"), []).append(node_id)
    pending, seen = [message], set()
    while pending:
        node_id = pending.pop()
        if node_id in seen:
            return None
        seen.add(node_id)
        node = mapping[node_id]
        msg = node.get("message") or {}
        if not isinstance(msg, dict) or not isinstance(msg.get("author"), dict):
            return None
        role = (msg.get("author") or {}).get("role")
        if node_id != message:
            if role not in {"assistant", "tool"}:
                return None
            content = msg.get("content") or {}
            parts = content.get("parts") if isinstance(content, dict) else None
            # Keep partial final output as evidence, never replace it as empty.
            if kind == "text" and msg.get("channel") in {None, "final"} and parts and any(parts):
                return None
            from services.openai_backend_api import OpenAIBackendAPI
            if OpenAIBackendAPI._has_image_asset_pointer({"content": content, "metadata": msg.get("metadata")}):
                return None
        descendants = children.get(node_id, [])
        if len(descendants) > 1:
            return None
        pending.extend(descendants)
    if head not in seen or children.get(head):
        return None
    return {"conversation_id": conversation, "request_message_id": message,
            "retry_parent_message_id": head, "observed_at": time.time() if now is None else now}


def retry_evidence(receipt):
    proof = receipt.get("_retry_cursor")
    fields = {"conversation_id", "request_message_id", "retry_parent_message_id", "observed_at"}
    if isinstance(proof, dict) and proof.get("source") == "absent_image_thread_request":
        fields.add("source")
    if (not isinstance(proof, dict) or set(proof) != fields
            or any(not isinstance(proof.get(k), str) or not 1 <= len(proof[k]) <= 200 for k in (
                "conversation_id", "request_message_id", "retry_parent_message_id"))
            or proof["conversation_id"] != receipt.get("conversation_id")
            or proof["request_message_id"] != receipt.get("request_message_id")
            or type(proof["observed_at"]) not in {int, float} or not math.isfinite(proof["observed_at"])
            or proof["observed_at"] <= 0
            or any(not receipt.get(k) for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
        return None
    return proof


def same_session_retry(root, child):
    proof = retry_evidence(root or {})
    root_id = (root or {}).get("request_id") or (root or {}).get("id")
    return bool(proof and child.get("_same_session_retry_of") == root_id
                and child.get("_completion_of") == root_id
                and (root.get("_completion") or {}).get("replacement_id") == (child.get("request_id") or child.get("id"))
                and child.get("_submission_parent_message_id") == proof["retry_parent_message_id"]
                and all(child.get(k) == root.get(k) for k in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "_work_key")))


def attach_replacement(store, db, kind, owner, request_id, payload, receipt):
    root_id = payload.get("_completion_of")
    if not root_id:
        return
    root = store.read_receipt(db, kind, owner, root_id)
    state = (root or {}).get("_completion") or {}
    if (not root or root.get("_completion_of") or state.get("replacement_id") != request_id
            or state.get("selected_id") or not state.get("prepared_input")):
        raise CompletionError("COMPLETION_REPLACEMENT_NOT_AUTHORIZED")
    prepared = store.load_input(state["prepared_input"])
    expected = prepared if kind == "text" else prepared["payload"]
    if payload != expected or kind == "image" and prepared["mode"] != receipt.get("mode"):
        raise CompletionError("COMPLETION_REPLACEMENT_INPUT_CHANGED")
    receipt["_completion_of"] = root_id
    if kind == "image" and payload.get("_image_quota_failover"):
        from services.image_quota_successor import marker, confirmed_history, excluded_until_refresh
        if "quota_history" in state:
            if (state.get("registered_id") or not confirmed_history(store, db, root, registering=True)):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
            receipt["_quota_exhausted"] = excluded_until_refresh(state["quota_history"])
            state.update(registered_id=request_id, next_at=None)
            state.pop("reason", None)
        # The task itself does not retain arbitrary input keys.  Persist this
        # small relationship marker only after the frozen prepared input was
        # checked above, so no caller can manufacture a cross-account child.
        receipt["_image_quota_failover"] = copy.deepcopy(payload["_image_quota_failover"])
        if not marker(root, receipt):
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED")
        root.update(_attempt_finished_at=time.time(), _attempt_reason="ATTEMPT_REPLACED_NEW_ACCOUNT",
                    _turn_reserved=False)
        store.write_receipt(db, kind, owner, root_id, root)
        return
    if payload.get("_continue_after_failed_attempt"):
        proof = retry_evidence(root)
        if kind == "image" and proof and receipt.get("_image_thread"):
            # Public thread envelopes forbid caller-supplied cursors. Only this
            # exact stored server-prepared child inherits the original binding.
            if receipt.get("client_conversation_id") != root.get("client_conversation_id"):
                raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
            receipt.update({k: root[k] for k in ("provider_binding_id", "provider_account_identity", "conversation_id")})
            receipt["parent_message_id"] = proof["retry_parent_message_id"]
        if not proof or any(receipt.get(k) != root.get(k) for k in (
                "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id")):
            raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
        receipt.update(_same_session_retry_of=root_id,
                       _submission_parent_message_id=proof["retry_parent_message_id"])
        root.update(_attempt_finished_at=time.time(), _attempt_reason="ATTEMPT_REPLACED_SAME_CONVERSATION",
                    _turn_reserved=False)
        store.write_receipt(db, kind, owner, root_id, root)
    elif kind == "text" and payload.get("_continue_after_terminal_empty"):
        root.update(_attempt_finished_at=time.time(), _attempt_reason="ATTEMPT_REPLACED_SAME_CONVERSATION",
                    _turn_reserved=False)
        store.write_receipt(db, kind, owner, root_id, root)


def replacement_send_allowed(store, db, kind, owner, request_id, receipt):
    """Called in admission's send transaction; no network or additional POST."""
    root_id = receipt.get("_completion_of")
    if not root_id:
        return True
    root = store.read_receipt(db, kind, owner, root_id)
    state = (root or {}).get("_completion") or {}
    if kind == "image" and receipt.get("_image_quota_failover"):
        from services.image_quota_successor import registration_successor
        # A fresh account/session is intentional here.  It has already been
        # admitted under an account-specific exclusion; never route it through
        # the ordinary same-conversation retry proof.
        if (not registration_successor(root, receipt)
                or any(receipt.get(key) != (root or {}).get(key)
                       for key in ("owner_id", "_product_work_key", "_source"))
                or receipt.get("_product_work") != (root or {}).get("_product_work")):
            return False
        from services.image_quota_successor import confirmed_history, eligible_binding
        if "quota_history" in state or "_quota_exhausted" in receipt:
            if (not confirmed_history(store, db, root, current=receipt)
                    or not eligible_binding(receipt, receipt["_quota_exhausted"])):
                return False
        elif receipt.get("provider_account_identity") == receipt["_image_quota_failover"]["excluded_account_identity"]:
            return False
        return bool(root and root.get("_recovery_paused") is not True
                    and state.get("replacement_id") == request_id
                    and not state.get("selected_id") and not successful(kind, root)
                    and state.get("state") != "completed")
    if receipt.get("_same_session_retry_of") and not same_session_retry(root, receipt):
        return False
    if kind == "image" and root and (root.get("result_file_ids") or root.get("result_sediment_ids")
                                    or root.get("data") or root.get("recovery_phase") == "download_image_result"):
        return False
    if state.get("conversation_mode") == "reconstructed":
        return False
    if kind == "text" and receipt.get("_terminal_empty_correction_of"):
        proof = verified_retryable_empty(root or {})
        if (not proof or receipt.get("_terminal_empty_correction_of") != root_id
                or receipt.get("_previous_request_id") != root_id
                or receipt.get("_submission_parent_message_id") != proof["retry_parent_message_id"]
                or any(receipt.get(k) != (root or {}).get(k) for k in (
                    "provider_account_identity", "provider_binding_id", "conversation_id", "_work_key"))):
            return False
    return bool(root and root.get("_recovery_paused") is not True
                and state.get("replacement_id") == request_id
                and not state.get("selected_id") and not successful(kind, root)
                and state.get("state") != "completed")


class GenerationCompletionService:
    STALL_SECONDS = 900
    INVESTIGATION_SECONDS = 300
    RECHECK_SECONDS = 30

    def __init__(self, text_service, image_service, lifecycle, *, clock=time.time):
        self.text, self.images, self.lifecycle = text_service, image_service, lifecycle
        self.store, self.clock = text_service.store, clock

    def _root(self, db, kind, owner, request_id, *, read_only_original=False, trusted_bound_retry=False,
              trusted_quota_failover=False, trusted_confirmed_terminal=False):
        row = self.store.read_receipt(db, kind, owner, request_id)
        if not row:
            raise CompletionError("COMPLETION_REQUEST_NOT_FOUND", 404)
        if row.get("_completion_of"):
            raise CompletionError("COMPLETION_ATTEMPT_LIMIT")
        if kind == "text":
            public_chat = (row.get("route") == "chat" and row.get("_route", "chat") == "chat"
                           and row.get("_operation", "text") == "text" and not row.get("_forward_protocol"))
            # Legacy bound receipts do not carry the public session marker. They
            # may enter only an authenticated admin recovery/retry command; the
            # normal public completion surface remains unchanged.
            bound_admin = (
                owner == "admin" and row.get("_route", "chat") == "chat"
                and row.get("_operation", "text") == "text" and not row.get("route")
                and not row.get("_public_session_ref") and not row.get("_forward_protocol")
                and all(row.get(field) for field in (
                    "request_message_id", "conversation_id", "provider_binding_id",
                    "provider_account_identity", "client_conversation_id",
                ))
            )
            pure = public_chat or bound_admin and (read_only_original or trusted_bound_retry
                                                    or trusted_confirmed_terminal)
        else:
            pure = (row.get("retain_receipt") and row.get("model") == "gpt-image-2"
                    and row.get("mode") in {"generate", "edit"} and row.get("_route", "chat") != "codex")
            if trusted_quota_failover and row.get("_retired_image_handoff") is not None:
                from services.account_exit import covered_by_archive
                from services.retired_image_handoff import switch_ready
                marker = row["_retired_image_handoff"]
                origin = self.store.read_receipt(db, "image", owner, marker.get("original_id")) if isinstance(marker, dict) else None
                work = self.store.runtime(db, row.get("_product_work_key", ""))
                pure = bool(row.get("owner_id") == owner and row.get("id") == request_id
                            and row.get("_source") == "internal:listing" and row.get("model") == "gpt-image-2"
                            and row.get("mode") in {"generate", "edit"} and row.get("_route", "chat") != "codex"
                            and row.get("upstream_submission_started") is True
                            and origin and work and covered_by_archive(self.store, db, origin, queued_owner=owner)
                            and switch_ready(self.store, db, work, row, float(self.clock()), quota_chain=True))
                state = row.get("_completion") or {}
                if pure and state.get("quota_history"):
                    from services.image_quota_successor import confirmed_history
                    current_id = state.get("replacement_id")
                    current = self.store.read_receipt(db, "image", owner, current_id) if isinstance(current_id, str) else None
                    pure = bool(confirmed_history(self.store, db, row, current=current,
                        registering=current is None and not state.get("registered_id"), for_result=True))
            legacy_admin_original = (
                owner == "admin"
                and not row.get("_retired_image_handoff")
                and row.get("owner_id") == owner
                and row.get("id") == request_id
                and row.get("retain_receipt") is not True
                and row.get("model") == "gpt-image-2"
                and row.get("mode") in {"generate", "edit"}
                and row.get("_route", "chat") != "codex"
                and all(row.get(field) for field in (
                    "request_message_id", "conversation_id", "provider_binding_id",
                    "provider_account_identity", "client_conversation_id",
                ))
            )
            persisted_bound_retry = bool((row.get("_completion") or {}).get("bound_retry"))
            persisted_quota_failover = bool((row.get("_completion") or {}).get("quota_failover"))
            pure = pure or legacy_admin_original and (
                (read_only_original and row.get("status") == "error"
                 and row.get("error_code") == "RESULT_UNRECOVERABLE")
                or trusted_bound_retry or trusted_quota_failover or trusted_confirmed_terminal
                or persisted_bound_retry or persisted_quota_failover
                or read_only_original_recovery(row.get("_completion"))
                or (read_only_original_selected(row.get("_completion"), request_id)
                    and successful(kind, row))
            )
        if not pure:
            raise CompletionError("COMPLETION_PURE_GENERATION_REQUIRED")
        return row

    def read_confirmed_terminal(self, kind, identity, request_id):
        """Pure persisted view of one listing stage and its two fixed IDs.

        This GET does not run the ordinary completion reader, whose scheduler
        can advance a request.  In particular it does not treat a missing
        child, an old UNKNOWN, or a retry cursor as send authority.
        """
        from services.confirmed_terminal_attempt import (attempt_id, saved_text_terminal_kind,
                                                        saved_image_terminal_kind)

        owner, now = str(identity["id"]), float(self.clock())
        if identity.get("role") != "admin" or kind not in {"text", "image"}:
            raise CompletionError("COMPLETION_CONFIRMED_OWNER_REQUIRED", 403)
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                root = self._root(db, kind, owner, request_id, trusted_confirmed_terminal=True)
                metadata = root.get("_product_work")
                if (root.get("_source") != "internal:listing" or not isinstance(metadata, dict)
                        or not root.get("_product_work_key")
                        or root.get("_completion") and not (kind == "image"
                            and read_only_original_completion(root["_completion"]))
                        or root.get("_completion_of")
                        or kind == "text" and (root.get("_public_session_ref") or root.get("route")
                            or root.get("_route", "chat") != "chat" or root.get("_operation", "text") != "text"
                            or root.get("_forward_protocol") or not all(root.get(key) for key in (
                                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                                "conversation_id", "request_message_id")))):
                    raise CompletionError("COMPLETION_CONFIRMED_SCOPE_INVALID", 409)
                saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                   (owner, request_id)).fetchone() if kind == "text" else None
                root_hash = saved[0] if saved else root.get("request_hash")
                if not isinstance(root_hash, str) or not root_hash:
                    raise CompletionError("COMPLETION_ORIGINAL_INPUT_UNAVAILABLE", 409)
                parent = self.store.runtime(db, root["_product_work_key"])
                work_active = bool(parent and parent.get("state") == "active"
                                   and parent.get("owner") == owner
                                   and parent.get("source") == "internal:listing"
                                   and parent.get("product_ref") == metadata.get("product_ref"))
                attempts = []
                predecessor = root
                predecessor_hash = root_hash
                max_extra_requests = 2
                for ordinal in (1, 2):
                    child_id = attempt_id(owner, kind, request_id, ordinal)
                    child = self.store.read_receipt(db, kind, owner, child_id)
                    if child is not None:
                        if ordinal == 2 and attempts[0]["status"] == "not_found":
                            raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                        marker = child.get("_confirmed_terminal_successor")
                        expected_max = (marker.get("max_extra_requests") if ordinal == 1
                                        and isinstance(marker, dict) else max_extra_requests)
                        expected_marker = {"root_request_id": request_id,
                                       "root_input_hash": root_hash,
                                       "previous_request_id": predecessor.get("request_id") or predecessor.get("id"),
                                       "previous_input_hash": predecessor_hash,
                                       "ordinal": ordinal,
                                       "max_extra_requests": expected_max}
                        if kind == "image":
                            expected_marker["previous_request_message_id"] = predecessor.get("request_message_id")
                        if (marker != expected_marker
                                or child.get("_product_work_key") != root["_product_work_key"]
                                or child.get("_product_work") != metadata
                                or child.get("_source") != root["_source"]
                                or any(child.get(key) != root.get(key) for key in (
                                    "provider_binding_id", "provider_account_identity",
                                    "client_conversation_id", "conversation_id", "model"))):
                            raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                        if ordinal == 1:
                            max_extra_requests = marker.get("max_extra_requests")
                        if max_extra_requests not in (1, 2) or marker.get("max_extra_requests") != max_extra_requests:
                            raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                        predecessor = child
                        if kind == "text":
                            child_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                                   (owner, child_id)).fetchone()
                            if not child_row:
                                raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                            predecessor_hash = child_row[0]
                        else:
                            predecessor_hash = child.get("request_hash")
                    attempts.append({"ordinal": ordinal, "request_id": child_id,
                                     "status": child.get("status") if child else "not_found",
                                     "result_ready": successful(kind, child),
                                     "submission_state": ("started" if child.get("_submission_started")
                                                          else child.get("upstream_outcome") or "unknown") if child else "not_created"})
                if successful(kind, root) or any(item["result_ready"] for item in attempts):
                    state = "original_succeeded" if successful(kind, root) else "result_ready"
                elif not work_active:
                    state = "waiting"
                elif kind == "text" and saved_text_terminal_kind(predecessor, now) and all(
                        item["status"] != "not_found" for item in attempts[:max_extra_requests]):
                    state = "exhausted"
                elif kind == "text" and saved_text_terminal_kind(predecessor, now):
                    state = "eligible"
                elif (kind == "image" and saved_image_terminal_kind(predecessor, now)
                        and all(item["status"] != "not_found" for item in attempts[:max_extra_requests])):
                    state = "exhausted"
                elif kind == "image" and saved_image_terminal_kind(predecessor, now):
                    # This is only the saved local half. POST must obtain a
                    # fresh exact-chat no-image tail before it can register.
                    state = "verification_required"
                else:
                    # Image evidence needs a fresh, exact same-task branch read.
                    # A pure GET cannot perform or claim that observation.
                    state = "waiting"
                proof_kind = (saved_text_terminal_kind(predecessor, now) if kind == "text"
                              else saved_image_terminal_kind(predecessor, now))
                return {"protocol": "confirmed-terminal-attempt-v1", "kind": kind,
                        "original_request_id": request_id, "original_request_hash": root_hash,
                        "original_result_ready": successful(kind, root),
                        "original_submission_state": ("started" if root.get("_submission_started")
                                                      else root.get("upstream_outcome") or "unknown"),
                        "product_work": {"protocol": "product-work-v1", **metadata},
                        "model": root.get("model"), "max_extra_requests": max_extra_requests,
                        "state": state, "proof_kind": proof_kind, "attempts": attempts}
            finally:
                if db.in_transaction:
                    db.rollback()

    def start_confirmed_terminal(self, kind, identity, request_id, *, expected_original_request_hash,
                                 max_extra_requests, ordinal):
        """Register one deterministic private-text child under the normal admission.

        The preflight is intentionally advisory. ``_prepare_supersede`` and
        ``_validate_supersede`` repeat the exact proof in the insert and final
        send transactions. Repeating the ordinal only reads its existing ID.
        """
        from services.confirmed_terminal_attempt import attempt_id, text_body, image_body

        if kind not in {"text", "image"} or identity.get("role") != "admin":
            raise CompletionError("COMPLETION_CONFIRMED_SCOPE_INVALID", 403)
        if (type(max_extra_requests) is not int or max_extra_requests not in (1, 2)
                or type(ordinal) is not int or not 1 <= ordinal <= max_extra_requests):
            raise CompletionError("COMPLETION_CONFIRMED_POLICY_INVALID", 400)
        owner = str(identity["id"])
        child_id = attempt_id(owner, kind, request_id, ordinal)
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                root = self._root(db, kind, owner, request_id, trusted_confirmed_terminal=True)
                row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                 (owner, request_id)).fetchone() if kind == "text" else None
                root_hash = row[0] if row else root.get("request_hash")
                if (root_hash != expected_original_request_hash
                        or root.get("_source") != "internal:listing"):
                    raise CompletionError("COMPLETION_CONFIRMED_IDENTITY_CHANGED", 409)
                existing = self.store.read_receipt(db, kind, owner, child_id)
                if existing:
                    marker = existing.get("_confirmed_terminal_successor") or {}
                    if (marker.get("root_request_id") != request_id
                            or marker.get("root_input_hash") != root_hash
                            or marker.get("ordinal") != ordinal
                            or marker.get("max_extra_requests") != max_extra_requests):
                        raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                    created = False
                    body = None
                else:
                    body = (text_body(self.store, db, owner, request_id, root_hash, ordinal,
                                      float(self.clock()), max_extra_requests=max_extra_requests)
                            if kind == "text" else None)
                    created = True
            finally:
                if db.in_transaction:
                    db.rollback()
        if created:
            if kind == "image":
                predecessor_id = (request_id if ordinal == 1 else attempt_id(owner, kind, request_id, ordinal - 1))
                proof = self.images.failure_continuation(identity, predecessor_id)
                if not proof:
                    raise CompletionError("COMPLETION_CONFIRMED_IMAGE_UNAVAILABLE", 409)
                with self.store.connect() as db:
                    db.execute("PRAGMA query_only=ON")
                    db.execute("BEGIN DEFERRED")
                    try:
                        body = image_body(self.store, db, owner, request_id,
                                          expected_original_request_hash, ordinal, float(self.clock()),
                                          max_extra_requests=max_extra_requests, fresh_proof=proof)
                    finally:
                        if db.in_transaction:
                            db.rollback()
            # _submit_prepared owns the existing ProductWork/send transaction.
            # A competing identical caller sees the same ID and frozen body.
            if kind == "text":
                self.text._submit_prepared(owner, body, source="internal:listing")
            else:
                self.images._submit(body["identity"], client_task_id=child_id,
                                    mode=body["mode"], payload=body["payload"],
                                    confirmed_terminal_proof=proof)
        current = self.read_confirmed_terminal(kind, identity, request_id)
        item = current["attempts"][ordinal - 1]
        return {**current, "ordinal": ordinal, "request_id": child_id,
                "status": item["status"], "result_ready": item["result_ready"],
                "existing": not created, "created": created}

    def read_bounded_no_image(self, identity, request_id):
        """Pure persisted listing-image view; result bodies stay at their own IDs."""
        from services.confirmed_terminal_attempt import attempt_id, saved_image_bounded_kind, _saved_late_original
        from services.product_work import admission_control

        if identity.get("role") != "admin":
            raise CompletionError("COMPLETION_CONFIRMED_OWNER_REQUIRED", 403)
        owner, now = str(identity["id"]), float(self.clock())
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                root = self._root(db, "image", owner, request_id, trusted_confirmed_terminal=True)
                product = root.get("_product_work")
                if (root.get("_source") != "internal:listing" or not isinstance(product, dict)
                        or not root.get("_product_work_key") or root.get("_completion_of")
                        or not isinstance(root.get("request_hash"), str)):
                    raise CompletionError("COMPLETION_CONFIRMED_SCOPE_INVALID", 409)
                parent = self.store.runtime(db, root["_product_work_key"])
                active = bool(parent and parent.get("state") == "active"
                              and admission_control(parent)["state"] == "active"
                              and parent.get("owner") == owner
                              and parent.get("source") == "internal:listing"
                              and parent.get("product_ref") == product.get("product_ref"))
                max_extra = 2
                predecessor, preceding_hash, preceding_id = root, root["request_hash"], request_id
                attempts = []
                original_result_ready = bool(_saved_late_original("image", root, now))
                any_result = original_result_ready
                for ordinal in (1, 2):
                    child_id = attempt_id(owner, "image", request_id, ordinal)
                    child = self.store.read_receipt(db, "image", owner, child_id)
                    if child:
                        marker = child.get("_confirmed_terminal_successor")
                        expected = {"root_request_id": request_id, "root_input_hash": root["request_hash"],
                                    "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
                                    "previous_request_message_id": predecessor.get("request_message_id"),
                                    "ordinal": ordinal, "max_extra_requests": max_extra,
                                    "proof_kind": "bounded_no_image",
                                    "conversation_mode": marker.get("conversation_mode") if isinstance(marker, dict) else None}
                        if ordinal == 1 and isinstance(marker, dict):
                            max_extra = marker.get("max_extra_requests")
                            expected["max_extra_requests"] = max_extra
                        if (marker != expected or expected["conversation_mode"] not in {"same_session", "new_session"}
                                or max_extra not in (1, 2)
                                or child.get("_product_work_key") != root["_product_work_key"]
                                or child.get("_product_work") != product
                                or child.get("_source") != root["_source"]):
                            raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                        predecessor, preceding_hash, preceding_id = child, child.get("request_hash"), child_id
                        any_result = any_result or bool(successful("image", child))
                    elif ordinal == 1 and self.store.read_receipt(db, "image", owner,
                           attempt_id(owner, "image", request_id, 2)):
                        raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                    attempts.append({"ordinal": ordinal, "request_id": child_id,
                                     "status": child.get("status") if child else "not_found",
                                     "submission_state": ("started" if child.get("_submission_started")
                                                          else child.get("upstream_outcome") or "unknown")
                                     if child else "not_created"})
                retired_unsent = []
                if any_result:
                    from services.confirmed_terminal_attempt import late_original_waivers
                    members = [(member, self.store.read_receipt(db, member["kind"],
                                                                 member["owner"], member["request_id"]))
                               for member in parent.get("members", [])]
                    if all(receipt is not None for _member, receipt in members):
                        _waived, proven_unsent = late_original_waivers(
                            self.store, db, parent, members, now)
                        retired_unsent = [attempt["request_id"] for attempt in attempts
                                          if attempt["request_id"] in proven_unsent]
                kind = saved_image_bounded_kind(predecessor, now)
                if any_result or not active:
                    state, reason = "waiting", "RESULT_OR_WORK_STATE_CHANGED"
                elif kind == "same_session":
                    state = "exhausted" if all(row["status"] != "not_found" for row in attempts[:max_extra]) else "eligible"
                    reason = "REQUEST_LIMIT_REACHED" if state == "exhausted" else None
                elif kind in {"new_session", "unavailable"}:
                    state = "exhausted" if all(row["status"] != "not_found" for row in attempts[:max_extra]) else "eligible"
                    reason = "REQUEST_LIMIT_REACHED" if state == "exhausted" else None
                else:
                    state, reason = "waiting", "ORIGINAL_READ_OR_RESULT_PENDING"
                return {"protocol": "bounded-no-image-attempt-v1", "kind": "image",
                        "original_request_id": request_id, "original_request_hash": root["request_hash"],
                        "product_work": {"protocol": "product-work-v1", **product},
                        "model": root.get("model"), "max_extra_requests": max_extra,
                        "state": state, "conversation_mode": (
                            "new_session" if kind in {"new_session", "unavailable"} else "same_session")
                            if state == "eligible" else None,
                        "reason": reason, "attempts": attempts,
                        "original_result_ready": original_result_ready,
                        "retired_unsent_attempt_ids": retired_unsent}
            finally:
                if db.in_transaction:
                    db.rollback()

    def start_bounded_no_image(self, identity, request_id, *, expected_original_request_hash,
                               max_extra_requests, ordinal):
        """Idempotently register one same-session image child after an actual no-result read."""
        from services.confirmed_terminal_attempt import attempt_id, image_body
        if (identity.get("role") != "admin" or type(max_extra_requests) is not int
                or max_extra_requests not in (1, 2) or type(ordinal) is not int
                or not 1 <= ordinal <= max_extra_requests):
            raise CompletionError("COMPLETION_CONFIRMED_POLICY_INVALID", 400)
        owner = str(identity["id"])
        child_id = attempt_id(owner, "image", request_id, ordinal)
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                root = self._root(db, "image", owner, request_id, trusted_confirmed_terminal=True)
                if (root.get("request_hash") != expected_original_request_hash
                        or root.get("_source") != "internal:listing"):
                    raise CompletionError("COMPLETION_CONFIRMED_IDENTITY_CHANGED", 409)
                existing = self.store.read_receipt(db, "image", owner, child_id)
                if existing:
                    marker = existing.get("_confirmed_terminal_successor") or {}
                    if (marker.get("proof_kind") != "bounded_no_image"
                            or marker.get("root_request_id") != request_id
                            or marker.get("root_input_hash") != expected_original_request_hash
                            or marker.get("ordinal") != ordinal
                            or marker.get("max_extra_requests") != max_extra_requests):
                        raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                    created, body, proof = False, None, None
                else:
                    predecessor_id = request_id if ordinal == 1 else attempt_id(owner, "image", request_id, ordinal - 1)
                    predecessor = self.store.read_receipt(db, "image", owner, predecessor_id)
                    from services.confirmed_terminal_attempt import saved_image_bounded_kind
                    bounded_kind = saved_image_bounded_kind(predecessor or {}, float(self.clock()))
                    cursor = retry_evidence(predecessor or {}) if bounded_kind == "same_session" else None
                    if not bounded_kind or bounded_kind == "same_session" and not cursor:
                        raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED", 409)
                    proof = {"source_task_id": predecessor_id}
                    if cursor:
                        proof.update(source_request_message_id=predecessor.get("request_message_id"),
                                     provider_binding_id=predecessor.get("provider_binding_id"),
                                     provider_account_identity=predecessor.get("provider_account_identity"),
                                     client_conversation_id=predecessor.get("client_conversation_id"),
                                     conversation_id=predecessor.get("conversation_id"),
                                     parent_message_id=cursor["retry_parent_message_id"])
                    body = image_body(self.store, db, owner, request_id, expected_original_request_hash,
                        ordinal, float(self.clock()), max_extra_requests=max_extra_requests,
                        fresh_proof=proof, proof_kind="bounded_no_image")
                    created = True
            finally:
                if db.in_transaction:
                    db.rollback()
        if created:
            self.images._submit(body["identity"], client_task_id=child_id,
                                mode=body["mode"], payload=body["payload"],
                                confirmed_terminal_proof=proof)
        current = self.read_bounded_no_image(identity, request_id)
        return {**current, "ordinal": ordinal, "request_id": child_id,
                "existing": not created, "created": created}

    def retire_bounded_no_image(self, identity, request_id, *, expected_original_request_hash,
                                max_extra_requests, ordinal):
        """Settle an unsent bounded child when its exact original succeeds late."""
        from services.confirmed_terminal_attempt import (
            attempt_id, late_original_waivers, _retired_unsent_child, _saved_late_original,
        )
        if (identity.get("role") != "admin" or type(max_extra_requests) is not int
                or max_extra_requests not in (1, 2) or type(ordinal) is not int
                or not 1 <= ordinal <= max_extra_requests):
            raise CompletionError("COMPLETION_CONFIRMED_POLICY_INVALID", 400)
        owner, now = str(identity["id"]), float(self.clock())
        child_id = attempt_id(owner, "image", request_id, ordinal)
        with self.store.transaction() as db:
            root = self._root(db, "image", owner, request_id, trusted_confirmed_terminal=True)
            child = self.store.read_receipt(db, "image", owner, child_id)
            if (root.get("request_hash") != expected_original_request_hash
                    or root.get("_source") != "internal:listing"
                    or not _saved_late_original("image", root, now) or root.get("error_code")
                    or not child or child.get("_product_work_key") != root.get("_product_work_key")):
                raise CompletionError("COMPLETION_CONFIRMED_ORIGINAL_NOT_READY", 409)
            parent = self.store.runtime(db, root["_product_work_key"])
            if not parent or parent.get("owner") != owner or parent.get("source") != root["_source"]:
                raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
            if not _retired_unsent_child(child, now):
                if (child.get("status") != "queued" or child.get("_submission_started") is not False
                        or child.get("upstream_submission_started") is True
                        or child.get("upstream_outcome") not in (None, "not_sent", "not_submitted")
                        or child.get("upstream_unfinished") not in (None, False)
                        or child.get("request_message_id") or child.get("error_code")
                        or child.get("_executing") not in (None, False)
                        or child.get("_turn_reserved") is not False
                        or any(child.get(key) for key in (
                            "_claim_id", "recovery_claim_id", "_recovery_claim_id", "_send_hold",
                            "data", "result_file_ids", "result_sediment_ids"))
                        or child.get("_last_sent_sequence") is not None
                        or child.get("send_count", 0) != 0
                        or child.get("_send_sequence") not in (None, 0)
                        or any(type(child.get(lease)) not in (int, float)
                               or not math.isfinite(child[lease]) or child[lease] > now
                               for lease in ("_claim_until", "recovery_lease_until",
                                                                  "_recovery_claim_until") if child.get(lease) is not None)
                        or any(item.get("stage") == "send_call_started"
                               for item in child.get("_execution_timeline", []) if isinstance(item, dict))):
                    raise CompletionError("COMPLETION_CONFIRMED_ATTEMPT_ACTIVE", 409)
                settled = copy.deepcopy(child)
                settled.update(status="error", error_code="COMPLETION_ORIGINAL_RECOVERED",
                               upstream_outcome="not_sent", upstream_unfinished=False,
                               upstream_submission_started=False, _submission_started=False,
                               _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                               waiting=None)
            else:
                settled = child
            members = [(member, settled if member.get("kind") == "image"
                        and member.get("request_id") == child_id else
                        self.store.read_receipt(db, member["kind"], member["owner"], member["request_id"]))
                       for member in parent.get("members", [])]
            if any(receipt is None for _member, receipt in members):
                raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
            _waived, unsent = late_original_waivers(self.store, db, parent, members, now)
            if child_id not in unsent:
                raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
            marker = child.get("_confirmed_terminal_successor") or {}
            restored_parent = None
            if marker.get("conversation_mode") == "new_session":
                from services.product_work import _claims
                active = parent.get("active_session")
                retired = parent.get("retired_sessions")
                root_identity = ("client_conversation_id", "provider_binding_id",
                                 "provider_account_identity")
                if (not isinstance(active, dict) or not isinstance(retired, list)
                        or any(not isinstance(root.get(field), str) or not root[field]
                               for field in (*root_identity, "conversation_id", "parent_message_id"))
                        or root.get("binding_status") != "bound"):
                    raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                if active.get("request_id") == request_id:
                    # A replay after the same atomic retirement and session
                    # restoration must not advance the epoch again.
                    if (any(active.get(field) != root.get(field) for field in root_identity)
                            or any(row.get("request_id") == request_id for row in retired)):
                        raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                else:
                    old = retired[-1] if retired else None
                    if (ordinal != 1 or marker.get("previous_request_id") != request_id
                            or parent.get("state") not in {"queued", "active"}
                            or parent.get("results_saved") or parent.get("cleanup_pending")
                            or active.get("request_id") != child_id
                            or any(active.get(field) != child.get(field) or not active.get(field)
                                   for field in root_identity)
                            or type(active.get("session_epoch")) is not int
                            or not old or old.get("request_id") != request_id
                            or old.get("client_conversation_id") != root["client_conversation_id"]
                            or old.get("archive_status") not in {"pending", "cursor_unavailable"}
                            or any(old.get(field) for field in (
                                "archive_claim", "archive_requested_at", "archive_confirmed_at",
                                "archive_error_code"))
                            or any(row.get("request_id") == request_id for row in retired[:-1])
                            or not parent.get("members")
                            or any(parent["members"][-1].get(field) != expected for field, expected in (
                                ("kind", "image"), ("owner", owner), ("request_id", child_id)))
                            or any(_claims(receipt) for _member, receipt in members)):
                        raise CompletionError("COMPLETION_CONFIRMED_CHAIN_CONFLICT", 409)
                    restored_parent = copy.deepcopy(parent)
                    restored_parent["retired_sessions"].pop()
                    restored_parent["active_session"] = {
                        "request_id": request_id,
                        **{field: root[field] for field in root_identity},
                        "product_version": parent.get("version", 1),
                        "session_epoch": active["session_epoch"] + 1,
                    }
            if settled is not child:
                self.store.write_receipt(db, "image", owner, child_id, settled)
            if restored_parent is not None:
                self.store.set_runtime(db, restored_parent["key"], restored_parent)
        return self.read_bounded_no_image(identity, request_id)

    @staticmethod
    def _bound_text_attempt(root, root_hash, request_id, child_id, child, *, retained_parent=None):
        """Validate one already-persisted bound retry without selecting it.

        This is intentionally narrower than a general successor lookup: the
        GET surface must report a durable retry decision, never infer one from
        arbitrary conversation history.
        """
        if (not isinstance(child, dict) or child.get("request_id") != child_id
                or child_id == request_id
                or any(child.get(field) != root.get(field) or not child.get(field) for field in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))):
            return False
        if child.get("_retry_unsent_of") == request_id:
            return child.get("_retry_unsent_input_hash") == root_hash
        if child.get("_supersedes_request_id") != request_id:
            return False
        # The public parent advances when a late answer arrives.  Legacy rows
        # without a submission cursor must use their verified retained input.
        expected_parent = root.get("_submission_parent_message_id") or retained_parent
        return bool(
            bool(expected_parent) and child.get("_supersedes_input_hash") == root_hash
            and child.get("_supersedes_request_message_id") == root.get("request_message_id")
            and child.get("_submission_parent_message_id") == expected_parent
        )

    def read_bound_attempt(self, kind, identity, request_id):
        """Read a previously decided admin bound attempt without reconciling.

        No write transaction, task read, scheduler wake, upstream call, selection or
        cancellation is allowed here.  A missing attempt is deliberately not a
        proof that the original was never sent.
        """
        owner = str(identity["id"])
        with self.store.connect() as db:
            # All identity and child checks use one read-only snapshot.
            db.execute("BEGIN")
            root = self._root(db, kind, owner, request_id, trusted_bound_retry=True)
            if kind == "image":
                state = root.get("_completion") or {}
                if state.get("replacement_id") or state.get("selected_id") not in {None, request_id}:
                    raise CompletionError("TASK_ATTEMPT_CONFLICT", 409)
                if successful(kind, root):
                    return root
                if state.get("bound_retry") is True:
                    return root
                raise CompletionError("TASK_ATTEMPT_NOT_FOUND", 404)

            root_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                  (owner, request_id)).fetchone()
            if not root_row:
                raise CompletionError("TASK_ATTEMPT_NOT_FOUND", 404)

            children = db.execute(
                "SELECT id,receipt FROM requests WHERE owner=? AND "
                "(json_extract(receipt,'$._retry_unsent_of')=? OR "
                "json_extract(receipt,'$._supersedes_request_id')=?) LIMIT 2",
                (owner, request_id, request_id),
            ).fetchall()
            if len(children) > 1:
                raise CompletionError("TASK_ATTEMPT_CONFLICT", 409)
            if not children:
                if successful(kind, root):
                    return root
                raise CompletionError("TASK_ATTEMPT_NOT_FOUND", 404)
            child_id, raw_child = children[0]
            try:
                child = json.loads(raw_child)
            except (TypeError, ValueError):
                raise CompletionError("TASK_ATTEMPT_CONFLICT", 409) from None
            retained_parent = None
            if child.get("_supersedes_request_id") and not root.get("_submission_parent_message_id"):
                retained = self._load_verified_input(db, kind, owner, request_id, root)
                retained_parent = retained.get("parent_message_id")
            if not self._bound_text_attempt(root, root_row[0], request_id, child_id, child,
                                            retained_parent=retained_parent):
                raise CompletionError("TASK_ATTEMPT_CONFLICT", 409)
            if (successful(kind, root) and child.get("error_code") == "COMPLETION_ORIGINAL_RECOVERED"
                    and child.get("upstream_outcome") == "not_sent"):
                return root
            return child

    @staticmethod
    def _bound_image_retry_candidate(root, now):
        from services.task_store import image_failure_has_no_send_evidence

        if original_image_read_blocked(root, now):
            return False
        not_sent = (
            root.get("status") == "error"
            and root.get("upstream_outcome") in {"not_sent", "not_submitted"}
            and root.get("_submission_started") is False
            and root.get("upstream_submission_started") is False
            and root.get("recovery_retryable") is True
            and root.get("upstream_unfinished") is False
            and not any(root.get(key) for key in ("result_file_ids", "result_sediment_ids",
                "_pending_image_result_ids", "_pending_image_output", "_first_qualified_image_assets_observed_at"))
            and image_failure_has_no_send_evidence(root)
        )
        # A cursor-shaped UNKNOWN is not a terminal no-result proof.  The
        # ordinary client policy may explicitly authorize its longer bounded
        # investigation; the admin-bound retry command deliberately may not.
        return not_sent

    def _reviewed_image_prefix(self, db, parent, owner, review_index, prior, ids, now):
        """The image ordinal spans reviews. Only continue an existing edit
        after the saved review of the preceding image on this same chat."""
        from services.product_work import _saved_current_image_result, _saved_current_session_result
        from services.task_store import proven_unsent_image_failure

        members = parent['members']
        position, next_sequence = review_index, None
        for image_id in reversed(ids):
            if position < 0 or not isinstance(members[position], dict):
                return False
            # The workbench numbers images globally. A saved review advances
            # the cursor but does not restart the image sequence.
            member = members[position]
            review = None
            if member.get('kind') == 'text':
                rid = member.get('request_id')
                if (not isinstance(rid, str) or member.get('owner') != owner
                        or member.get('step_ref') != 'direct-listing.content.main-image-review:' + rid):
                    return False
                review = prior if position == review_index else self.store.read_receipt(db, 'text', owner, rid)
                if (not _saved_current_session_result(review) or review.get('request_id') != rid
                        or review.get('_product_work_key') != parent['key']
                        or (review.get('_product_work') or {}).get('step_ref') != member['step_ref']
                        or type(review.get('_sequence')) is not int
                        or next_sequence is not None and review['_sequence'] >= next_sequence
                        or position == 0):
                    return False
                position -= 1
                member = members[position]
            if (not isinstance(member, dict) or member.get('kind') != 'image'
                    or member.get('owner') != owner or member.get('request_id') != image_id):
                return False
            image = self.store.read_receipt(db, 'image', owner, image_id)
            if (not image or image.get('id') != image_id or image.get('_product_work_key') != parent['key']
                    or (image.get('_product_work') or {}).get('step_ref') != member.get('step_ref')
                    or type(image.get('_sequence')) is not int
                    or next_sequence is not None and image['_sequence'] >= next_sequence
                    or any(not image.get(k) or image[k] != prior.get(k) or review and image[k] != review.get(k)
                           for k in ('provider_binding_id','provider_account_identity','client_conversation_id','conversation_id'))):
                return False
            if review is None:
                if not proven_unsent_image_failure(image, now):
                    return False
            elif (not _saved_current_image_result(image) or image['_sequence'] >= review['_sequence']
                  or not image.get('parent_message_id') or image['parent_message_id'] == review.get('parent_message_id')
                  or review.get('request_parent_message_id') != image['parent_message_id']
                  or review.get('_submission_parent_message_id') != image['parent_message_id']):
                return False
            position -= 1
            next_sequence = image['_sequence']
        return True

    def _legacy_held_image_retry(self, db, owner, rid, row, now):
        """One same-ID attempt for a proved old admin listing image only.

        Missing an automatic marker is not permission for admin/ordinary or
        explicitly disabled recovery. The original bound-admin contract,
        active product place, physical session and untouched input must agree.
        """
        from services.product_work import (_claims, _key, _saved_current_session_result, admission_control,
                                           current_product_session)
        from services.task_store import proven_unsent_image_failure

        failure = row.get('last_recovery_failure')
        if (owner != 'admin' or row.get('retain_receipt') is not False or '_automatic_generation_recovery' in row
                or '_completion' in row or row.get('_completion_of') or row.get('_retired_image_handoff')
                or row.get('_listing_program') or row.get('_forward_protocol') or row.get('_forward')
                or row.get('_image_thread') or row.get('_confirmed_terminal_successor')
                or row.get('_source') != 'internal:listing'
                or row.get('_route', 'chat') != 'chat' or row.get('owner_id') != owner or row.get('id') != rid
                or row.get('model') != 'gpt-image-2' or row.get('mode') not in ('generate', 'edit')
                or not isinstance(failure, dict) or failure.get('status_code') != 502
                or failure.get('phase') not in ('chat_requirements', 'prepare_conversation', 'upload_image_reference')
                or row.get('_turn_reserved') is not False or row.get('_attempt_finished_at')
                or row.get('_attempt_reason') or row.get('recovery_requires_new_conversation') is not False
                or (row.get('_recovery_control_version') is not None and
                    (type(row['_recovery_control_version']) is not int or row['_recovery_control_version'] != 0))
                or (row.get('_send_hold_version') is not None and
                    (type(row['_send_hold_version']) is not int or row['_send_hold_version'] != 0))
                or not proven_unsent_image_failure(row, now)
                or not self._bound_image_retry_candidate(row, now)
                or (row.get('_upstream_call_count') is not None and
                    (type(row['_upstream_call_count']) is not int or row['_upstream_call_count'] != 0))
                or any(event.get('stage') == 'not_submitted_retry_queued'
                       for event in row['_execution_timeline'])
                or not all(isinstance(row.get(k), str) and row[k] for k in
                           ('request_message_id','conversation_id','parent_message_id',
                            'provider_binding_id','provider_account_identity','client_conversation_id'))):
            return False
        work = row.get('_product_work')
        if (not isinstance(work, dict) or not isinstance(work.get('product_ref'), str)
                or not re.fullmatch(r'product-work-v1:[a-f0-9]{64}', work['product_ref'])
                or not isinstance(work.get('step_ref'), str)
                or not re.fullmatch(r'direct-listing\.content\.image:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', work['step_ref'])):
            return False
        key = _key('internal:listing', owner, work['product_ref'])
        parent = self.store.runtime(db, key)
        if (row.get('_product_work_key') != key or not isinstance(parent, dict)
                or parent.get('key') != key or parent.get('owner') != owner
                or parent.get('source') != 'internal:listing' or parent.get('product_ref') != work['product_ref']
                or parent.get('state') != 'active' or parent.get('slot_held') is not True
                or parent.get('_listing_program') or parent.get('_quota_pending') or parent.get('_retired_image_pending')
                or admission_control(parent)['state'] != 'active' or not admission_control(parent)['slot_held']
                or parent.get('fairness') != work.get('fairness')
                or row.get('_requested_account_identity') not in (None, row['provider_account_identity'])
                or not current_product_session(parent, row) or len(parent.get('members') or []) < 2
                or parent['members'][-1] != {'kind':'image', 'owner':owner, 'request_id':rid,
                                               'step_ref':work.get('step_ref')}):
            return False
        active = parent.get('active_session')
        if active is not None and (not isinstance(active, dict)
                or active.get('product_version') != parent.get('version', 1)
                or not any(m.get('owner') == owner and m.get('request_id') == active.get('request_id')
                           for m in parent.get('members', []) if isinstance(m, dict))):
            return False
        # The previous physical image may be an older, explicitly unsent
        # :retry:N attempt. It does not advance the text cursor. Recover the
        # same ordered chain already recognized by listing adoption; do not
        # infer a retry from matching account or cursor alone.
        cursor = len(parent['members']) - 2
        earlier = []
        while cursor >= 0 and isinstance(parent['members'][cursor], dict) and parent['members'][cursor].get('kind') == 'image':
            member = parent['members'][cursor]
            if member.get('owner') != owner or not isinstance(member.get('request_id'), str):
                return False
            old = self.store.read_receipt(db, 'image', owner, member['request_id'])
            if not old or not proven_unsent_image_failure(old, now):
                return False
            earlier.insert(0, (member, old))
            cursor -= 1
        if cursor < 0:
            return False
        previous = parent['members'][cursor]
        if (not isinstance(previous, dict) or previous.get('kind') != 'text'
                or previous.get('owner') != owner or not isinstance(previous.get('request_id'), str)):
            return False
        prior = self.store.read_receipt(db, 'text', owner, previous['request_id'])
        saved_prior = _saved_current_session_result(prior)
        if (not saved_prior or prior.get('_product_work_key') != key
                or prior.get('_source') != 'internal:listing'
                or (prior.get('_product_work') or {}).get('step_ref') != previous.get('step_ref')
                or any(prior.get(k) != row[k] for k in ('provider_binding_id','provider_account_identity',
                        'client_conversation_id','conversation_id','parent_message_id'))):
            return False
        if earlier:
            match = re.fullmatch(r'(direct-listing:[a-f0-9-]{36}:[0-9]{1,32}:[a-f0-9]{32}):retry:([1-9][0-9]*)', rid)
            if not match or len(match.group(2)) > 2 or not len(earlier) < int(match.group(2)) <= 64:
                return False
            base, ordinal = match.group(1), int(match.group(2))
            ids = [base] + [base + ':retry:' + str(i) for i in range(2, ordinal)]
            prefix = ids[:-len(earlier)]
            if ([m['request_id'] for m, _ in earlier] != ids[-len(earlier):]
                    or prefix and not self._reviewed_image_prefix(db, parent, owner, cursor, prior, prefix, now)):
                return False
            try:
                from services.listing_program_adoption import _check_edits
                _check_edits(self.store, parent, earlier,
                             {'request_id':rid, 'step_ref':work['step_ref']}, row, prior)
            except (WorkLifecycleError, KeyError, ValueError, TypeError, OSError):
                return False
        for member in parent['members'][:-1]:
            if (not isinstance(member, dict) or member.get('owner') != owner
                    or member.get('kind') not in ('text', 'image')
                    or not isinstance(member.get('request_id'), str)):
                return False
            other = self.store.read_receipt(db, member['kind'], owner, member['request_id'])
            if (not other or other.get('_product_work_key') != key or _claims(other)
                    or other.get('upstream_unfinished') or other.get('upstream_outcome') == 'unknown'):
                return False
        if row.get('_work_key'):
            related = self.store.runtime(db, row['_work_key'])
            if not isinstance(related, dict) or related.get('state') != 'active':
                return False
        try:
            body = self._load_verified_input(db, 'image', owner, rid, row)
            payload = body['payload']
            identity = body.get('identity')
            if (not isinstance(identity, dict) or identity.get('id') != owner
                    or identity.get('role') != 'admin' or identity.get('external_image_client') is True
                    or not isinstance(payload, dict)
                    or not all(payload.get(k) == row[k] for k in (
                    'provider_binding_id','provider_account_identity','client_conversation_id',
                    'conversation_id','parent_message_id'))):
                return False
        except (CompletionError, KeyError, TypeError, ValueError):
            return False
        return True

    def start(self, kind, identity, request_id, *, allow_unconfirmed_retry=False,
              retry_not_sent_failure_at=None, original_only=False, read_only_original=False,
              trusted_bound_retry=False):
        owner, now = str(identity["id"]), float(self.clock())
        if getattr(self.text, "admission", None) is None:
            raise CompletionError("COMPLETION_SCHEDULER_REQUIRED", 503)
        with self.store.transaction() as db:
            root = self._root(db, kind, owner, request_id, read_only_original=read_only_original,
                              trusted_bound_retry=trusted_bound_retry)
            state = root.get("_completion")
            if trusted_bound_retry:
                # Repeating the named command resumes its sole durable
                # same-ID attempt. Once queued, the original no longer has
                # the pre-send not-submitted shape, so only the persisted
                # bound marker proves this is the same attempt.
                already_bound_attempt = bool(state and state.get("bound_retry"))
                if (kind != "image" or not already_bound_attempt
                        and not self._bound_image_retry_candidate(root, now)):
                    raise CompletionError("COMPLETION_BOUND_RETRY_NOT_ELIGIBLE")
                if state:
                    # Never take over a chain that has already reserved or
                    # selected a different attempt. A named same-ID retry may
                    # only tighten an otherwise childless state.
                    if state.get("replacement_id") or state.get("selected_id") not in {None, request_id}:
                        raise CompletionError("COMPLETION_BOUND_RETRY_ALREADY_STARTED")
                    if state.get("selected_id") == request_id:
                        if already_bound_attempt and successful(kind, root):
                            return self._read_result(db, kind, owner, request_id, root, None)
                        raise CompletionError("COMPLETION_BOUND_RETRY_ALREADY_STARTED")
                    state.pop("read_only_original", None)
                    state.pop("automatic_failure_retry", None)
                    state.update(allow_unconfirmed_retry=False, max_extra_requests=0, next_at=now)
                    state["bound_retry"] = True
                    self.store.write_receipt(db, kind, owner, request_id, root)
            if ((read_only_original and (not original_only or retry_not_sent_failure_at is not None)) or (
                    original_only and (kind != "image" or allow_unconfirmed_retry
                                      or state and state.get("replacement_id")))):
                raise CompletionError("COMPLETION_POLICY_CONFLICT")
            if state and read_only_original_state(state) and allow_unconfirmed_retry:
                raise CompletionError("COMPLETION_POLICY_CONFLICT")
            if state and state["allow_unconfirmed_retry"] != allow_unconfirmed_retry:
                if allow_unconfirmed_retry and not state.get("replacement_id") and not state.get("selected_id"):
                    state.update(allow_unconfirmed_retry=True, authorized_at=now, next_at=now)
                    self.store.write_receipt(db, kind, owner, request_id, root)
                else:
                    raise CompletionError("COMPLETION_POLICY_CONFLICT")
            if not state:
                root["_completion"] = {
                    "state": "checking_original", "started_at": now,
                    "allow_unconfirmed_retry": allow_unconfirmed_retry,
                    "max_extra_requests": 0 if trusted_bound_retry else 1, "next_at": now,
                    **({"bound_retry": True} if trusted_bound_retry else {}),
                }
                state = root["_completion"]
                self.store.write_receipt(db, kind, owner, request_id, root)
            elif kind == "image" and allow_unconfirmed_retry and ended_image_edit_recheck(root):
                # An explicit recover may gather fresh evidence after a repair.
                # Keep the ended marker/history; no automatic restart on upgrade.
                state.update(state="checking_original", next_at=now)
                self.store.write_receipt(db, kind, owner, request_id, root)
            if original_only:
                # The company ingress can recover the original receipt or a
                # proven unsent attempt, but cannot authorize a successor.
                # Persist the existing request budget so background/restart
                # recovery observes the same boundary as this HTTP call.
                root["_completion"]["max_extra_requests"] = 0
                if read_only_original:
                    root["_completion"]["read_only_original"] = True
                self.store.write_receipt(db, kind, owner, request_id, root)
            if retry_not_sent_failure_at is not None:
                state = root["_completion"]
                stamp = retry_not_sent_failure_at
                if (kind != "image" or not isinstance(stamp, (int, float))
                        or isinstance(stamp, bool) or not math.isfinite(stamp) or stamp <= 0):
                    raise CompletionError("COMPLETION_NOT_SENT_RETRY_INVALID")
                # A lost POST response can be retried without granting another
                # send. Explicit repair is tied to the observed failed attempt.
                if state.get("retried_not_sent_failure_at") != stamp:
                    work = self.store.runtime(db, root.get("_work_key")) if root.get("_work_key") else None
                    if (root.get("_recovery_paused") or root.get("_recovery_suppressed")
                            or work and work.get("state") != "active"):
                        raise CompletionError("COMPLETION_WORK_NOT_ACTIVE")
                    if (root.get("status") != "error" or root.get("_executing") or root.get("recovery_claim_id")
                            or root.get("upstream_outcome") not in {"not_sent", "not_submitted"}
                            or root.get("_submission_started") is not False
                            or root.get("upstream_submission_started") is not False
                            or root.get("recovery_retryable") is not True
                            or root.get("upstream_unfinished")
                            or any(root.get(k) for k in ("data", "result_file_ids", "result_sediment_ids"))
                            or any(e.get("stage") == "send_call_started" for e in root.get("_execution_timeline", []))
                            or state.get("replacement_id") or state.get("selected_id")
                            or not state.get("same_request_retry")
                            or state.get("state") != "needs_attention"
                            or (root.get("last_recovery_failure") or {}).get("at") != stamp):
                        raise CompletionError("COMPLETION_NOT_SENT_RETRY_CONFLICT")
                    self._load_verified_input(db, kind, owner, request_id, root)
                    self._queue_not_sent(root, state, now, kind)
                    state["retried_not_sent_failure_at"] = stamp
                    self.store.write_receipt(db, kind, owner, request_id, root)
        self.advance(kind, owner, request_id, explicit_original_read=read_only_original)
        if not read_only_original:
            self.text.admission.wake()
        return self.read(kind, identity, request_id)

    def _verified_quota_identity(self, db, owner, request_id, root):
        """Use the original internal caller, including during restart recovery."""
        body = self._load_verified_input(db, "image", owner, request_id, root)
        identity = body.get("identity")
        if (not isinstance(identity, dict) or str(identity.get("id")) != owner
                or identity.get("role") != "admin" or identity.get("_trusted_source") != "internal:listing"
                or root.get("_source") != "internal:listing" or root.get("owner_id") != owner):
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED", 403)
        return identity

    def _reserve_quota_image(self, db, root, body, now, history=None):
        from services.image_quota_successor import prepared_payload
        replacement_id = "completion-" + uuid.uuid4().hex
        prepared = {**body, "payload": prepared_payload(body["payload"], root, replacement_id)}
        old = root.get("_completion") or {}
        root["_completion"] = {
            "state": "replacement_pending", "started_at": old.get("started_at", now),
            "allow_unconfirmed_retry": False, "max_extra_requests": len(history) if history else 1,
            "next_at": now, "replacement_id": replacement_id,
            "prepared_input": self.store.save_input(prepared),
            "conversation_mode": "new_account", "quota_failover": True,
            "failure_reason": "image_generation_quota_exhausted",
            **({"quota_history": history} if history else {}),
        }
        self.store.write_receipt(db, "image", root["owner_id"], root["id"], root)
        return root["_completion"]

    def _next_quota_image(self, db, root, child, now):
        """Reserve just one next ID after a typed, terminal no-output refusal."""
        from services.image_quota_successor import confirmed_history, exhaustion, is_successor, prepared_payload
        from services.product_work import admission_control
        state = root["_completion"]
        owner, rid = root["owner_id"], root["id"]
        work = self.store.runtime(db, root["_product_work_key"])
        if (not work or work.get("state") not in {"active", "queued"}
                or admission_control(work)["state"] != "active" or work.get("results_saved")
                or work.get("outcome") or work.get("cleanup_pending") or state.get("selected_id")
                or state.get("state") == "completed" or not is_successor(root, child, after_send=True)
                or root.get("_source") != "internal:listing"
                or confirmed_history(self.store, db, root, current=child) is None):
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
        body = self._load_verified_input(db, "image", owner, rid, root)
        chosen = self._load_verified_input(db, "image", owner, child["id"], child)
        if (body.get("mode") != chosen.get("mode") or str(chosen["identity"]["id"]) != owner
                or chosen["payload"] != prepared_payload(body["payload"], root, child["id"])):
            raise CompletionError("COMPLETION_REPLACEMENT_INPUT_CHANGED")
        try:
            history = state.get("quota_history") or [exhaustion(root, now)]
            if now < history[-1]["exhausted_at"]:
                raise ValueError()
            following = [*history, exhaustion(child, now)]
        except (ValueError, KeyError, IndexError):
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_ELIGIBLE") from None
        state = self._reserve_quota_image(db, root, body, now, following)
        if not confirmed_history(self.store, db, root, registering=True):
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
        return state

    def quota_failover(self, identity, request_id, *, continue_on_quota=False, expected_attempt=None):
        """Create or resume the one durable alternate-account image attempt.

        This path is intentionally separate from generic completion recovery:
        it cannot infer a quota failure, read/replay UNKNOWN work, or turn an
        ordinary no-image result into a successor.
        """
        owner, now = str(identity["id"]), float(self.clock())
        if getattr(self.text, "admission", None) is None:
            raise CompletionError("COMPLETION_SCHEDULER_REQUIRED", 503)
        created = False
        with self.store.transaction() as db:
            root = self._root(db, "image", owner, request_id,
                              trusted_quota_failover=identity.get("role") == "admin")
            if (root.get("_retired_image_handoff") and getattr(self.text.admission, "_stop", None) is not None
                    and self.text.admission._stop.is_set()):
                raise CompletionError("PROVIDER_STOPPING")
            from services.product_work import require_product_source
            require_product_source({**identity, "_trusted_source": root.get("_source")})
            from services.image_quota_successor import eligible_original, exhaustion
            if continue_on_quota and (root.get("_source") != "internal:listing" or identity.get("role") != "admin"):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED", 403)
            state = root.get("_completion")
            if continue_on_quota:
                self._verified_quota_identity(db, owner, request_id, root)
                if state and state.get("quota_history") and state.get("selected_id"):
                    latest = self.store.read_receipt(db, "image", owner, state["replacement_id"])
                    return self._saved_quota_attempt(db, root, latest)
            if not eligible_original(root):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_ELIGIBLE")
            if expected_attempt is not None and (not state or not state.get("quota_history")
                    or state.get("replacement_id") != expected_attempt):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
            # A completed/closing ProductWork must not make a previously
            # created attempt disappear from this idempotent command.  Only a
            # real persisted child is replay-safe outside the active parent;
            # an interrupted reservation still continues through the active
            # work checks below.
            if state and state.get("quota_failover") is True:
                replacement_id = state.get("replacement_id")
                if isinstance(replacement_id, str) and replacement_id:
                    existing = self.store.read_receipt(db, "image", owner, replacement_id)
                    if existing:
                        from services.image_quota_successor import is_successor, confirmed_history
                        if not is_successor(root, existing, after_send=False):
                            raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED")
                        if confirmed_history(self.store, db, root, current=existing) is None:
                            raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
                        if (continue_on_quota and eligible_original(existing)
                                and not state.get("selected_id") and state.get("state") != "completed"):
                            state = self._next_quota_image(db, root, existing, now)
                        else:
                            return self._quota_attempt_projection(request_id, existing, root=root,
                                                                 include_history=continue_on_quota)
                    elif state.get("registered_id"):
                        raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
            work = self.store.runtime(db, root.get("_product_work_key", ""))
            from services.product_work import admission_control
            if (not work or work.get("state") not in ({"active", "queued"} if continue_on_quota else {"active"})
                    or work.get("owner") != owner or admission_control(work)["state"] != "active"
                    or work.get("source") != root.get("_source")
                    or not any(member.get("kind") == "image" and member.get("owner") == owner
                               and member.get("request_id") == request_id
                               and member.get("step_ref") == (root.get("_product_work") or {}).get("step_ref")
                               for member in work.get("members", []))):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_WORK_REQUIRED")
            body = self._load_verified_input(db, "image", owner, request_id, root)
            payload = body.get("payload") or {}
            # The verified original model override is portable with its image input.
            # Preserve it when moving accounts; it does not change output count.
            if int(payload.get("n") or 1) != 1:
                raise CompletionError("COMPLETION_SINGLE_OUTPUT_REQUIRED")
            # ProductWork disallows conversation-thread inputs, but a regular
            # edit persists the accepted image/mask byte tuples in its frozen
            # input.  Reuse those exact bytes; do not look up the old account
            # or reconstruct an image from a conversation cursor.
            if body.get("mode") == "edit":
                images = body.get("payload", {}).get("images")
                if (not isinstance(images, list) or not images
                        or any(not isinstance(item, tuple) or len(item) != 3
                               or not isinstance(item[0], bytes) or not item[0]
                               for item in images)):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_INPUT_NOT_PORTABLE")
                if any(body["payload"].get(key) for key in ("image_thread_id", "edit_source_task_id", "edit_source_index")):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_INPUT_NOT_PORTABLE")
            elif body.get("mode") != "generate" or body.get("payload", {}).get("image_thread_id"):
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_INPUT_NOT_PORTABLE")
            if state:
                if state.get("quota_failover") is True:
                    if (not isinstance(state.get("replacement_id"), str)
                            or not state.get("prepared_input")):
                        raise CompletionError("COMPLETION_QUOTA_FAILOVER_ALREADY_STARTED")
                    replacement_id = state["replacement_id"]
                    if state.get("selected_id") not in {None, replacement_id}:
                        raise CompletionError("COMPLETION_QUOTA_FAILOVER_ALREADY_STARTED")
                    existing = self.store.read_receipt(db, "image", owner, replacement_id)
                    created = existing is None
                elif state.get("replacement_id") or state.get("selected_id"):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_ALREADY_STARTED")
                else:
                    # The generic local reader may have recorded an
                    # unstarted, childless investigation first.  It carries
                    # no send authority, so replace only that state with this
                    # explicit typed-failure decision.
                    state = None
            if not state:
                try:
                    history = [exhaustion(root, now)] if continue_on_quota else None
                except ValueError:
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_ELIGIBLE") from None
                state = self._reserve_quota_image(db, root, body, now, history)
                replacement_id, existing, created = state["replacement_id"], None, True
            prepared_ref = state["prepared_input"]
        if existing is None:
            try:
                prepared = self.store.load_input(prepared_ref)
                self.images._submit(prepared["identity"], client_task_id=replacement_id,
                                    mode=prepared["mode"], payload=prepared["payload"])
            except (OSError, ValueError) as exc:
                if continue_on_quota:
                    self._quota_registration_error(owner, request_id, replacement_id, exc)
                raise
            self.text.admission.wake()
        with self.store.connect() as db:
            attempt = self.store.read_receipt(db, "image", owner, replacement_id) or {}
        return self._quota_attempt_projection(request_id, attempt, created=created, root=root,
                                              include_history=continue_on_quota)

    @staticmethod
    def _quota_attempt_projection(request_id, child, *, created=False, root=None, include_history=False):
        status = {"success": "succeeded", "error": "failed"}.get(child.get("status"), child.get("status", "unknown"))
        if child.get("upstream_outcome") == "unknown" and status == "failed":
            status = "unknown"
        from services.image_quota_successor import attempt_authority, eligible_original, saved_quota_result
        history = ((root or {}).get("_completion") or {}).get("quota_history")
        extra = {}
        if include_history and history:
            if (status == "succeeded" and (not saved_quota_result(child)
                    or (root or {}).get("_retired_image_handoff")
                    and child.get("upstream_submission_started") is not True)):
                status = "unknown"
            extra["quota_continuation"] = {
                "exhausted": [{k: v for k, v in row.items() if k != "request_hash"} for row in history],
                "restored_at": child.get("_quota_restored_at"),
            }
        if include_history and eligible_original(child):
            extra["failure_reason"] = "image_generation_quota_exhausted"
        elif (include_history and status == "failed"
              and child.get("_authoritative_failure_reason") == "image_generation_quota_exhausted"):
            # An execution lease, pending asset or unresolved outcome is not
            # a certified empty generation. Keep the client on the original.
            status = "unknown"
        return {
            **extra, "protocol": "task-attempt-v1", "kind": "image", "original_id": request_id,
            "attempt_id": child.get("id") or child.get("request_id"), "status": status,
            "result_ready": status == "succeeded" and successful("image", child),
            "existing": not created, "created": created,
            "product_work": {"protocol": "product-work-v1", **child["_product_work"]},
            "attempt_authority": attempt_authority(child),
        }

    def _saved_quota_attempt(self, db, root, child):
        from services.image_quota_successor import attempt_authority, quota_result, unsent_attempt
        result = quota_result(self.store, db, root, child)
        if not result:
            raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
        _, winner = result
        view = self._quota_attempt_projection(root["id"], winner, root=root, include_history=True)
        if winner is not child:
            view["quota_continuation"]["retired"] = {
                "attempt_id": root["_completion"]["replacement_id"],
                "attempt_authority": (root["_completion"].get("retired_refusal") or {}).get(
                    "attempt_authority", attempt_authority(child or {})),
                "outcome": "not_sent" if unsent_attempt(child) else "image_generation_quota_exhausted",
                "restored_at": (child or {}).get("_quota_restored_at"),
            }
        return view

    def read_quota_attempt(self, identity, request_id, *, include_history=False):
        """Read the one proved quota child without advancing any completion."""
        owner = str(identity["id"])
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                root = self._root(db, "image", owner, request_id,
                                  trusted_quota_failover=identity.get("role") == "admin")
                from services.product_work import require_product_source
                require_product_source({**identity, "_trusted_source": root.get("_source")})
                state = root.get("_completion") or {}
                attempt_id = state.get("replacement_id")
                child = self.store.read_receipt(db, "image", owner, attempt_id) if isinstance(attempt_id, str) else None
                from services.image_quota_successor import is_successor
                if include_history and (identity.get("role") != "admin" or root.get("_source") != "internal:listing"):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED", 403)
                if include_history and state.get("quota_history") and state.get("selected_id"):
                    return self._saved_quota_attempt(db, root, child)
                if state.get("quota_history") and not child and state.get("registered_id"):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
                if (include_history and state.get("quota_history") and not child
                        and state.get("quota_failover") is True and state.get("state") == "replacement_pending"
                        and isinstance(attempt_id, str) and attempt_id):
                    # process_one owns registration for this existing reservation.
                    # NOT_AUTHORIZED would tell callers no successor was reserved.
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_PENDING")
                if include_history and state.get("quota_history") and child:
                    from services.image_quota_successor import confirmed_history, saved_quota_result
                    prior = confirmed_history(self.store, db, root, current=child, for_result=True)
                    if not prior:
                        raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
                    view = self._quota_attempt_projection(request_id, child, root=root, include_history=True)
                    if (any(saved_quota_result(row) for row in prior)
                            and view["status"] not in {"running", "unknown", "succeeded"}):
                        # A late result still awaits safe selection. A read must
                        # neither rotate again nor claim a winner prematurely.
                        view.pop("failure_reason", None)
                        view.update(status="unknown", result_ready=False)
                    return view
                if (state.get("quota_failover") is not True or not child
                        or not is_successor(root, child, after_send=False)):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED")
                parent = self.store.runtime(db, root.get("_product_work_key", ""))
                members = (parent or {}).get("members") or []
                root_id = root.get("request_id") or root.get("id")
                child_id = child.get("request_id") or child.get("id")
                root_member = next((m for m in members if m.get("kind") == "image" and m.get("owner") == owner
                                    and m.get("request_id") == root_id), None)
                child_member = next((m for m in members if m.get("kind") == "image" and m.get("owner") == owner
                                     and m.get("request_id") == child_id), None)
                metadata = root.get("_product_work")
                if (not parent or parent.get("owner") != owner or parent.get("source") != root.get("_source")
                        or not isinstance(metadata, dict) or not root_member or not child_member
                        or root_member.get("step_ref") != child_member.get("step_ref")
                        or metadata != child.get("_product_work") or metadata.get("step_ref") != root_member.get("step_ref")):
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED")
                from services.image_quota_successor import confirmed_history
                if confirmed_history(self.store, db, root, current=child) is None:
                    raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
                return self._quota_attempt_projection(request_id, child, root=root, include_history=include_history)
            finally:
                if db.in_transaction:
                    db.rollback()

    def _queue_not_sent(self, root, state, now, kind):
        root.setdefault("_execution_timeline", []).append({
            "stage": "not_submitted_retry_queued", "at": now,
            "previous_active_started_at": root.get("active_attempt_started_at"),
            "previous_active_deadline_at": root.get("active_attempt_deadline_at"),
            "failure": copy.deepcopy(root.get("last_recovery_failure")),
        })
        root.update(status="queued", _claim_id=None, _claim_until=0, _executing=False,
                    _turn_reserved=False, _ready_at=now, error_code=None,
                    _attempt_finished_at=None, _attempt_reason=None,
                    boot=self.text.boot if kind == "text" else root.get("boot"))
        if kind == "image":
            root.update(active_attempt_started_at=None, active_attempt_deadline_at=None)
            failure = root.get("last_recovery_failure") or {}
            if (root.get("_listing_program") and isinstance(failure, dict)
                    and failure.get("phase") == "upload_image_reference"):
                stamp = scheduling_time(failure.get("at"))
                delay = scheduling_time(root.get("recovery_retry_after_seconds"))
                if stamp is not None and delay is not None:
                    root["_ready_at"] = max(now, stamp + delay)
        if state is not None:
            state.update(state="checking_original", same_request_retry=True, next_at=root["_ready_at"])
            state.pop("reason", None)

    def _load_verified_input(self, db, kind, owner, request_id, receipt):
        try:
            body = self.store.load_input(receipt["_input_ref"])
            if kind == "text":
                expected = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                      (owner, request_id)).fetchone()[0]
                if self.text._submission_identity(owner, body) != (request_id, expected):
                    raise ValueError()
            else:
                from services.image_task_service import _request_hash
                if _request_hash(body["mode"], body["payload"]) != receipt["request_hash"]:
                    raise ValueError()
            return body
        except (OSError, KeyError, TypeError, ValueError):
            raise CompletionError("COMPLETION_ORIGINAL_INPUT_UNAVAILABLE") from None

    def _prepare(self, db, kind, owner, request_id, root, replacement_id):
        original = self._load_verified_input(db, kind, owner, request_id, root)
        return self.prepared_body(kind, request_id, root, replacement_id, original,
                                  retryable_empty=kind == "text" and self.text._verified_retryable_empty(root))

    @staticmethod
    def prepared_body(kind, request_id, root, replacement_id, original, *, retryable_empty):
        """The frozen replacement can also be verified without creating a service or submitting it."""
        body = copy.deepcopy(original)
        if kind == "text":
            if retryable_empty:
                # Reuse the proven session/physical binding through the existing
                # continuation validator. Do not reconstruct its prior context
                # or allocate a second conversation work slot.
                payload = {k: body[k] for k in ("model", "reasoning_effort", "messages", "_requested_account_ref", "_scheduling") if k in body}
                for key in ("_requested_account_ref", "_scheduling"):
                    if root.get(key) is not None:
                        payload[key] = copy.deepcopy(root[key])
                payload.update(client_request_id=replacement_id,
                               client_conversation_id=root["client_conversation_id"],
                               _public_session_ref=root["_public_session_ref"], _public_route="chat",
                               _previous_request_id=request_id, _continue_after_terminal_empty=True,
                               _text_only_binding=True, _completion_of=request_id)
                return payload
            proof = retry_evidence(root)
            if not proof or not root.get("_public_session_ref"):
                raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
            payload = {k: body[k] for k in ("model", "reasoning_effort", "messages", "_requested_account_ref", "_scheduling") if k in body}
            payload.update(client_request_id=replacement_id,
                           client_conversation_id=root["client_conversation_id"],
                           _public_session_ref=root["_public_session_ref"], _public_route="chat",
                           _previous_request_id=request_id, _continue_after_failed_attempt=True,
                           _text_only_binding=True, _completion_of=request_id)
            return payload
        payload = body["payload"]
        if root.get("recovery_phase") == "download_image_result" or root.get("result_file_ids") or root.get("result_sediment_ids") or root.get("data"):
            raise CompletionError("COMPLETION_DOWNLOAD_ORIGINAL_RESULT")
        proof = retry_evidence(root)
        if not proof or root.get("recovery_requires_new_conversation"):
            raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
        if proof.get("source") == "absent_image_thread_request":
            from services.receipt_inputs import UNRECOVERABLE_QUALIFIED_READS
            if (root.get("status") != "error" or root.get("error_code") != "RESULT_UNRECOVERABLE"
                    or root.get("upstream_outcome") != "unknown" or root.get("upstream_unfinished") is not False
                    or int(root.get("recovery_no_result_reads") or 0) < UNRECOVERABLE_QUALIFIED_READS
                    or root.get("_pending_image_result_ids")):
                raise CompletionError("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
        if int(payload.get("n") or 1) != 1 or payload.get("upstream_model"):
            raise CompletionError("COMPLETION_SINGLE_OUTPUT_REQUIRED")
        for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"):
            payload[key] = root[key]
        for key in ("_requested_account_ref", "_scheduling"):
            if root.get(key) is not None:
                payload[key] = copy.deepcopy(root[key])
        if root.get("_image_thread"):
            payload["image_thread_id"] = root["_image_thread"]["id"]
        payload.update(parent_message_id=proof["retry_parent_message_id"],
                       _continue_after_failed_attempt=True, _completion_of=request_id)
        if root.get("_image_thread"):
            for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id", "retain_conversation"):
                payload.pop(key, None)
        return body

    @staticmethod
    def _age_anchor(root):
        # Upgrades and recovery reads cannot reset the original request's age.
        sent = [item.get("at") for item in root.get("_execution_timeline", [])
                if isinstance(item, dict) and item.get("stage") == "send_call_started"
                and type(item.get("at")) in {int, float}]
        created = root.get("created_ts", root.get("created_at"))
        anchor = min(sent) if sent else created if type(created) in {int, float} else None
        progress = root.get("_result_last_progress_at")
        return max(anchor, progress) if anchor is not None and type(progress) in {int, float} else anchor

    def _select(self, db, kind, owner, request_id, root):
        state = root["_completion"]
        child_id = state.get("replacement_id")
        child = self.store.read_receipt(db, kind, owner, child_id) if child_id else None
        if kind == "image" and state.get("quota_history"):
            if state.get("selected_id"):
                return child
            from services.image_quota_successor import quota_result, unsent_attempt
            result = quota_result(self.store, db, root, child)
            if not result:
                return child
            _, winner = result
            if winner is not child:
                parent = self.store.runtime(db, root["_product_work_key"])
                if not parent or parent.get("state") not in {"queued", "active"}:
                    return child
                from services.product_work import admission_control
                if admission_control(parent)["state"] != "active":
                    return child
                active = parent.get("active_session")
                if active and active.get("request_id") != winner["id"]:
                    from services.product_work import session_can_retire
                    if not session_can_retire(self.store, db, parent, child_id):
                        return child
                if unsent_attempt(child):
                    cancel_unsubmitted_replacement(self.store, db, kind, owner, request_id, root, child_id, child)
                else:
                    from services.image_quota_successor import exhaustion
                    state["retired_refusal"] = exhaustion(child, float(self.clock()))
                if parent.get("_quota_pending") == child_id:
                    del parent["_quota_pending"]
                if active and active.get("request_id") != winner["id"]:
                    if active.get("request_id") not in {child_id, *(r["id"] for r in result[0])}:
                        raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
                    parent["active_session"] = {
                        "request_id": winner["id"], "product_version": parent.get("version", 1),
                        "session_epoch": active.get("session_epoch", 0) + 1,
                        **{k: winner[k] for k in ("client_conversation_id", "provider_binding_id",
                                                  "provider_account_identity")}}
                self.store.set_runtime(db, parent["key"], parent)
            state.update(selected_id=winner["id"], selected_at=float(self.clock()), state="result_ready", next_at=None)
            state.pop("reason", None)
            return child
        if not state.get("selected_id"):
            # Selection is write-once. A late original after this point stays
            # readable at its own ID and cannot cause another downstream save.
            # Once the replacement crossed the send boundary it owns this
            # completion. A late root cannot strand that in-flight request.
            original_selectable = not child or not child.get("_submission_started")
            chosen = (request_id if original_selectable and successful(kind, root)
                      else child_id if successful(kind, child) else None)
            if chosen:
                state.update(selected_id=chosen, selected_at=float(self.clock()), state="result_ready", next_at=None)
                state.pop("reason", None)
        if state.get("selected_id") == request_id:
            cancel_unsubmitted_replacement(self.store, db, kind, owner, request_id, root, child_id, child)
        return child

    def _release_ended_work(self, db, receipt):
        work_key = receipt.get("_work_key")
        if not work_key:
            return
        members = [r for _, _, _, r in self.store.receipts(db) if r.get("_work_key") == work_key]
        if any(r.get("_executing") or r.get("recovery_claim_id")
               or not r.get("_attempt_finished_at") and (unresolved(r) or r.get("status") in {"queued", "running"}) for r in members):
            return
        work = self.store.runtime(db, work_key)
        if work:
            work["slot_held"] = False
            self.store.set_runtime(db, work_key, work)

    def _original_check_at(self, kind, root, now):
        """Combine the automatic investigation with its original read schedule.

        A permitted check of an existing result is not evidence that a read
        took place. Never consume the investigation budget during backoff.
        A selected result or an existing replacement has its own lifecycle.
        """
        state = root.get("_completion") or {}
        if (not (state.get("automatic_failure_retry") or not state and root.get("_automatic_generation_recovery"))
                or state.get("replacement_id") or state.get("selected_id")
                or root.get("status") not in {"unknown", "error", "failed"} or not unresolved(root)):
            return 0.0
        if original_lookup_gap(root, kind):
            return None
        if kind == "image":
            return image_poll_window(root, now)[0]
        if self.text._verified_retryable_empty(root):
            return 0.0
        return scheduling_time(self.text._recovery_due_at(root), missing=0.0)

    def _check_due(self, kind, root, now):
        due = self._original_check_at(kind, root, now)
        return due is not None and due <= now and (kind != "text" or recovery_lease_available(root, now))

    @classmethod
    def _bounded_read_failed(cls, root, previous_attempt, now):
        """Only end local waiting after a fresh, attempted original GET.

        The default backoff written by that GET is not an external cooldown.
        No transport failure can authorize another generation.
        """
        error = root.get("recovery_last_read_error")
        attempt = root.get("recovery_attempt")
        if (type(previous_attempt) is not int or type(attempt) is not int or attempt != previous_attempt + 1
                or root.get("recovery_claim_id") or root.get("_executing") or root.get("_attempt_finished_at")
                or root.get("status") not in {"unknown", "failed"} or not unresolved(root)
                or not root.get("conversation_id") or not root.get("request_message_id")
                or root.get("recovery_error_code") not in {"RECOVERY_TRANSPORT_FAILED", "RECOVERY_READ_FAILED"}
                or root.get("recovery_retry_after_seconds") is not None or not isinstance(error, dict)
                or error.get("phase") != "conversation_detail" or error.get("read_stage") != "transport_started"
                or error.get("category") not in {"transport", "timeout"} or error.get("http_status") is not None
                or error.get("retry_after_seconds") is not None):
            return False
        anchor = cls._age_anchor(root)
        return anchor is not None and now >= anchor + cls.STALL_SECONDS + cls.INVESTIGATION_SECONDS

    def advance(self, kind, owner, request_id, *, explicit_original_read=False):
        now = float(self.clock())
        with self.store.transaction() as db:
            root = self._root(db, kind, owner, request_id)
            state = root.get("_completion")
            if not state or state.get("state") == "completed" or root.get("_recovery_paused") is True or root.get("_recovery_suppressed"):
                return
            child = self._select(db, kind, owner, request_id, root)
            if state.get("selected_id"):
                self.store.write_receipt(db, kind, owner, request_id, root)
                return
            if kind == "image" and "quota_history" in state:
                # The quota continuation is the sole owner of this reservation.
                return
            # Lease the orchestration attempt; actual model admission still uses
            # the normal durable claim. Repeated API calls cannot bypass cooldown.
            next_at = scheduling_time(state.get("next_at"), missing=0.0)
            if next_at is None or next_at > now or not self._check_due(kind, root, now):
                return
            if state.get("state") == "needs_attention":
                original_read = kind == "image" and read_only_original_state(state)
                if original_read:
                    # Only the explicit original-only command may revisit this
                    # stopped UNKNOWN. Keep the same request and zero sends;
                    # a GET, restart or scheduler tick is not read authority.
                    if (not explicit_original_read
                            or state.get("reason") != "COMPLETION_ORIGINAL_END_UNCONFIRMED"
                            or root.get("status") != "error" or root.get("upstream_outcome") != "unknown"
                            or root.get("error_code") not in {"RESULT_UNRECOVERABLE", "CONVERSATION_OUTCOME_UNKNOWN"}
                            or root.get("_attempt_finished_at")
                            or root.get("_image_thread") is not None
                            or state.get("bound_retry") is not True or state.get("same_request_retry") is not True
                            or original_image_read_blocked(root, now)):
                        return
                    state["state"] = "checking_original"
                elif state.get("next_at") is None:
                    return
            checked_before = root.get("_result_last_checked_at")
            attempt_before = root.get("recovery_attempt", 0)
            state["next_at"] = now + self.RECHECK_SECONDS
            self.store.write_receipt(db, kind, owner, request_id, root)
        # Existing exact-original readers preserve Retry-After/backoff and errors.
        if kind == "text":
            self.text.read(owner, request_id)
        elif (root.get("status") == "error" and unresolved(root)
              and (not read_only_original_state(state) or explicit_original_read)
              and now - float(root.get("_completion_read_at") or 0) > self.INVESTIGATION_SECONDS):
            self.images.resume_poll({"id": owner}, request_id, extra_timeout_secs=5,
                                    allow_unrecoverable_retry=True, completion_recheck=True)
        with self.store.transaction() as db:
            root = self._root(db, kind, owner, request_id)
            state = root["_completion"]
            child = self._select(db, kind, owner, request_id, root)
            if not state.get("selected_id") and not child:
                if root.get("_recovery_paused") or root.get("_recovery_suppressed"):
                    return
                # Another reader may have moved the deadline after dispatch.
                # A fresh, qualified text observation can set a future poll
                # while still providing evidence for existing retry policy.
                fresh_text = (kind == "text" and root.get("recovery_error_code") == "UPSTREAM_OUTCOME_UNKNOWN"
                              and root.get("_result_last_checked_at") != checked_before
                              and (scheduling_time(root.get("_result_last_checked_at")) or 0) >= now)
                failed_read = (kind == "text" and state.get("automatic_failure_retry")
                               and self._bounded_read_failed(root, attempt_before, now))
                if (state.get("automatic_failure_retry") and not fresh_text and not failed_read
                        and not self._check_due(kind, root, float(self.clock()))):
                    state.update(state="checking_original", reason="COMPLETION_ORIGINAL_READ_UNAVAILABLE")
                    self.store.write_receipt(db, kind, owner, request_id, root)
                    return
                try:
                    active = root.get("_executing") or root.get("recovery_claim_id") or root.get("status") in {"queued", "running", "not_started"}
                    if active:
                        raise CompletionError("COMPLETION_ORIGINAL_ACTIVE")
                    work = self.store.runtime(db, root.get("_work_key")) if root.get("_work_key") else None
                    if work and work.get("state") != "active":
                        raise CompletionError("COMPLETION_WORK_NOT_ACTIVE")
                    if failed_read:
                        raise CompletionError("COMPLETION_ORIGINAL_READ_UNAVAILABLE")
                    not_sent = (root.get("upstream_outcome") in {"not_sent", "not_submitted"}
                                and root.get("_submission_started") is not True
                                and root.get("upstream_submission_started") is not True)
                    if not_sent:
                        if state.get("read_only_original") is True:
                            raise CompletionError("COMPLETION_ORIGINAL_ONLY")
                        if (state.get("same_request_retry") or not (root.get("error_code") in {
                                "TEXT_TASK_CAPACITY_EXCEEDED", "IMAGE_GENERATION_NOT_SUBMITTED",
                                "CONVERSATION_BINDING_UNAVAILABLE", "CHAT_ARCHIVE_RESTORE_UNCONFIRMED"}
                                or kind == "image" and root.get("error_code") == "RESULT_UNRECOVERABLE"
                                and root.get("recovery_retryable") is True)):
                            raise CompletionError("COMPLETION_ORIGINAL_NOT_RETRYABLE")
                        if (kind == "image" and state.get("bound_retry")
                                and not self._bound_image_retry_candidate(root, now)):
                            raise CompletionError("COMPLETION_BOUND_RETRY_NOT_ELIGIBLE")
                        self._queue_not_sent(root, state, now, kind)
                        self.store.write_receipt(db, kind, owner, request_id, root)
                        self.text.admission.wake()
                        return
                    ended = kind == "text" and self.text._verified_retryable_empty(root)
                    retry_authorized = state["allow_unconfirmed_retry"] or state.get("automatic_failure_retry")
                    if kind == "text" and root.get("conversation_id") and not ended and not retry_authorized:
                        raise CompletionError("COMPLETION_ORIGINAL_END_UNCONFIRMED")
                    unknown = unresolved(root) and not ended
                    if unknown:
                        if not retry_authorized:
                            raise CompletionError("COMPLETION_ORIGINAL_END_UNCONFIRMED")
                        anchor = self._age_anchor(root)
                        if anchor is None or now < anchor + self.STALL_SECONDS + self.INVESTIGATION_SECONDS:
                            raise CompletionError("COMPLETION_INVESTIGATING_ORIGINAL")
                        if root.get("_recovery_suppressed"):
                            raise CompletionError("COMPLETION_ORIGINAL_RECOVERY_PAUSED")
                        if root.get("recovery_error_code") in {"RECOVERY_RATE_LIMITED", "RECOVERY_AUTH_REQUIRED"}:
                            raise CompletionError("COMPLETION_ORIGINAL_READ_UNAVAILABLE")
                        if kind == "text" and (root.get("recovery_error_code") != "UPSTREAM_OUTCOME_UNKNOWN"
                                or now - float(root.get("_result_last_checked_at") or 0) > self.INVESTIGATION_SECONDS):
                            raise CompletionError("COMPLETION_ORIGINAL_READ_UNAVAILABLE")
                        if kind == "image" and now - float(root.get("_completion_read_at") or 0) > self.INVESTIGATION_SECONDS:
                            raise CompletionError("COMPLETION_ORIGINAL_READ_UNAVAILABLE")
                    elif not ended and root.get("status") not in {"failed", "error"}:
                        raise CompletionError("COMPLETION_ORIGINAL_NOT_TERMINAL")
                    if not state.get("replacement_id"):
                        if state.get("max_extra_requests") == 0:
                            raise CompletionError("COMPLETION_ORIGINAL_ONLY")
                        replacement_id = "completion-" + uuid.uuid4().hex
                        prepared = self._prepare(db, kind, owner, request_id, root, replacement_id)
                        state.update(replacement_id=replacement_id, prepared_input=self.store.save_input(prepared),
                                     conversation_mode="original", state="replacement_pending")
                    state.pop("reason", None)
                except CompletionError as exc:
                    state.update(state="needs_attention" if exc.code not in {
                        "COMPLETION_ORIGINAL_ACTIVE", "COMPLETION_INVESTIGATING_ORIGINAL"} else "checking_original", reason=exc.code)
                    if state["state"] == "needs_attention":
                        paused = exc.code in {"COMPLETION_WORK_NOT_ACTIVE", "COMPLETION_ORIGINAL_RECOVERY_PAUSED"}
                        # Retain the existing read lease for repeated explicit
                        # UNKNOWN reads, including transport failures that did
                        # not produce a _completion_read_at observation.
                        explicit_cooldown = (kind == "image" and read_only_original_state(state)
                                             and exc.code == "COMPLETION_ORIGINAL_END_UNCONFIRMED")
                        state["next_at"] = now + self.RECHECK_SECONDS if paused or explicit_cooldown else None
                        # End automatic investigation, not the upstream fact.
                        definitely_unsent = root.get("upstream_outcome") in {"not_sent", "not_submitted"} and root.get("_submission_started") is not True
                        if not active and (definitely_unsent or (state.get("allow_unconfirmed_retry") or state.get("automatic_failure_retry")) and unresolved(root)) and exc.code not in {
                                "COMPLETION_WORK_NOT_ACTIVE", "COMPLETION_ORIGINAL_RECOVERY_PAUSED",
                                "COMPLETION_DOWNLOAD_ORIGINAL_RESULT"}:
                            root.update(_attempt_finished_at=now, _attempt_reason=exc.code, _turn_reserved=False)
            elif child and not state.get("selected_id"):
                child_anchor = self._age_anchor(child)
                child_pending = (child.get("status") in {"queued", "running"}
                    or unresolved(child) and child_anchor is not None
                    and now < child_anchor + self.STALL_SECONDS + self.INVESTIGATION_SECONDS
                    and not (kind == "text" and self.text._verified_retryable_empty(child)))
                state.update(state="replacement_pending" if child_pending else "needs_attention",
                             reason="COMPLETION_ATTEMPT_PENDING" if child_pending else "COMPLETION_ATTEMPT_EXHAUSTED")
                if (kind == "text" and child.get("_completion_of") == request_id
                        and child.get("_terminal_empty_correction_of") == request_id
                        and all(child.get(k) == root.get(k) for k in (
                            "provider_account_identity", "provider_binding_id", "conversation_id", "_work_key"))
                        and self.text._verified_retryable_empty(child)):
                    # The bounded empty attempt is over locally. Keep UNKNOWN
                    # and conversation ordering, but release its physical slot.
                    child["_turn_reserved"] = False
                    self.store.write_receipt(db, kind, owner, state["replacement_id"], child)
                original_work = self.store.runtime(db, root.get("_work_key", "")) or {}
                if root.get("_recovery_suppressed") or original_work.get("state", "active") != "active":
                    state.update(state="needs_attention", reason="COMPLETION_WORK_NOT_ACTIVE")
                if state["state"] == "needs_attention":
                    paused = state.get("reason") == "COMPLETION_WORK_NOT_ACTIVE"
                    state["next_at"] = now + self.RECHECK_SECONDS if paused else None
                    if not paused and not child.get("_executing") and not child.get("recovery_claim_id"):
                        child.update(_attempt_finished_at=now, _attempt_reason="COMPLETION_ATTEMPT_EXHAUSTED", _turn_reserved=False)
                        root.update(_attempt_finished_at=now, _attempt_reason="COMPLETION_ATTEMPT_EXHAUSTED", _turn_reserved=False)
                        self.store.write_receipt(db, kind, owner, state["replacement_id"], child)
            self.store.write_receipt(db, kind, owner, request_id, root)
            if state.get("state") == "needs_attention" and root.get("_attempt_finished_at"):
                self._release_ended_work(db, root)
            submit = bool(state.get("replacement_id") and not child and not state.get("selected_id")
                          and root.get("_recovery_paused") is not True)
            prepared_ref, replacement_id = state.get("prepared_input"), state.get("replacement_id")
        if submit:
            body = self.store.load_input(prepared_ref)
            # Crash between reservation and submit resumes this same ID/input.
            if kind == "text":
                self.text.submit(owner, body, source=root.get("_source"))
            else:
                self.images._submit(body["identity"], client_task_id=replacement_id, mode=body["mode"], payload=body["payload"])

    def _quota_registration_error(self, owner, rid, expected, error):
        """Record only the reservation this caller actually tried to make."""
        if getattr(error, "code", None) == "PROVIDER_STOPPING":
            return  # Keep the same durable reservation for the next start.
        from services.product_work import admission_control
        from services.image_quota_successor import eligible_original
        with self.store.transaction() as db:
            root = self.store.read_receipt(db, "image", owner, rid)
            state = (root or {}).get("_completion") or {}
            if (not state.get("quota_history") or state.get("selected_id")
                    or state.get("state") != "replacement_pending" or state.get("replacement_id") != expected):
                return
            child = self.store.read_receipt(db, "image", owner, expected)
            if child and not eligible_original(child):
                return
            work = self.store.runtime(db, root.get("_product_work_key", ""))
            if work and admission_control(work)["state"] != "active":
                return
            transient = isinstance(error, OSError) or getattr(error, "status", 0) >= 500
            reason = getattr(error, "code", "COMPLETION_REGISTRATION_UNAVAILABLE"
                             if transient else "COMPLETION_QUOTA_FAILOVER_CONFLICT")
            state.update(reason=reason, next_at=float(self.clock()) + self.RECHECK_SECONDS if transient else None)
            if not transient:
                state["state"] = "needs_attention"
            self.store.write_receipt(db, "image", owner, rid, root)

    def _resume_quota_image(self, owner, rid, expected):
        """Recover the same local reservation, never authorize a generic retry."""
        from services.product_work import admission_control
        try:
            with self.store.connect() as db:
                root = self.store.read_receipt(db, "image", owner, rid)
                state = (root or {}).get("_completion") or {}
                if state.get("replacement_id") != expected or state.get("selected_id"):
                    return
                from services.image_quota_successor import quota_result
                current = self.store.read_receipt(db, "image", owner, expected)
                if quota_result(self.store, db, root, current):
                    return  # A saved winner is only waiting for its sibling to finish.
                work = self.store.runtime(db, root.get("_product_work_key", ""))
                if work and admission_control(work)["state"] != "active":
                    return
                identity = self._verified_quota_identity(db, owner, rid, root)
            self.quota_failover(identity, rid, continue_on_quota=True, expected_attempt=expected)
        except (OSError, ValueError) as error:
            self._quota_registration_error(owner, rid, expected, error)

    def _resume_program_upload(self, db, owner, rid, row, now):
        """A failed reference upload used no generation. Resume the exact current image."""
        from services import listing_program as program
        from services.product_work import admission_control, current_product_session
        from services.task_store import original_send_uncertain, proven_unsent_image_failure

        state = row.get("_completion")
        failure = row.get("last_recovery_failure")
        if (not isinstance(state, dict) or state.get("state") != "needs_attention"
                or state.get("reason") != "COMPLETION_ORIGINAL_NOT_RETRYABLE"
                or row.get("_attempt_reason") != state["reason"] or state.get("next_at") is not None
                or state.get("automatic_failure_retry") is not True or state.get("same_request_retry") is not True
                or state.get("allow_unconfirmed_retry") is not False
                or any(state.get(k) for k in ("replacement_id", "selected_id", "registered_id", "prepared_input",
                                               "quota_history", "quota_failover", "read_only_original", "bound_retry"))
                or row.get("_automatic_generation_recovery") is not True
                or row.get("owner_id") != owner or row.get("id") != rid
                or row.get("_turn_reserved") is not False or row.get("recovery_requires_new_conversation") is not False
                or row.get("_retired_image_handoff") or row.get("_retired_image_reservation")
                or row.get("_upstream_call_count") or row.get("_upstream_terminal")
                or not isinstance(failure, dict) or failure.get("phase") != "upload_image_reference"
                or failure.get("status_code") not in (408, 429, 500, 502, 503, 504)
                or failure.get("reference_upload_http_status") not in (None, 408, 429, 500, 502, 503, 504)):
            return False
        stamp = scheduling_time(failure.get("at"))
        last = scheduling_time(state.get("retried_not_sent_failure_at"), missing=0)
        delay = scheduling_time(row.get("recovery_retry_after_seconds"), missing=0)
        if (stamp is None or last is None or stamp <= last or delay is None
                or stamp + max(self.RECHECK_SECONDS, delay) > now or not self._bound_image_retry_candidate(row, now)):
            return False
        # The common proof excludes standalone completion attempts. Only the
        # same-ID automatic retry above may still own this failed preparation.
        original = dict(row)
        del original["_completion"]
        if not proven_unsent_image_failure(original, now):
            return False
        markers = [e for e in row["_execution_timeline"] if e.get("stage") == "not_submitted_retry_queued"]
        if not markers or (queued_at := scheduling_time(markers[-1].get("at"))) is None or queued_at >= stamp:
            return False
        if row.get("_work_key") and (self.store.runtime(db, row["_work_key"]) or {}).get("state") != "active":
            return False
        parent = program._program_member(self.store, db, None, "image", owner, rid, row)
        if (not parent or not admission_control(parent)["slot_held"] or not current_product_session(parent, row)
                or parent.get("_quota_pending") or parent.get("_retired_image_pending")):
            return False
        key = parent["key"]
        plan = self.store.runtime(db, program._PROGRAM + key)
        if (not plan or plan.get("status") != "waiting" or plan.get("id") != row["_listing_program"]
                or plan.get("owner") != owner or len(plan.get("turns") or []) < 2
                or plan.get("fairness") != parent.get("fairness")):
            return False
        previous, tail = plan["turns"][-2:]
        if (tail.get("stage") != "image" or tail.get("rid") != rid or tail.get("proof")
                or tail.get("quota_ids") or tail.get("retired_image_id") or previous.get("kind") != "text"):
            return False
        try:
            if program._program_members(plan) != parent["members"]:
                return False
            prior = program._turn_result(self.store, db, key, plan, previous)
            if (not program._finished(prior, "text", key, plan, previous)
                    or previous.get("proof") != program._proof(prior, "text")):
                return False
            body = self._load_verified_input(db, "image", owner, rid, row)
            payload = body["payload"]
            if (body["identity"]["id"] != owner or body["identity"]["_trusted_source"] != "internal:listing"
                    or body["mode"] != row.get("mode") or payload.get("model") != row.get("model")
                    or row.get("_requested_account_identity") not in (None, row.get("provider_account_identity"))
                    or payload.get("_product_work") != row["_product_work"]
                    or any(not row.get(k) or row[k] != prior.get(k) or row[k] != payload.get(k)
                           for k in (*program._CURSOR, "client_conversation_id"))):
                return False
        except (KeyError, ValueError, TypeError, OSError, WorkLifecycleError):
            return False
        retry = copy.deepcopy(row)
        self._queue_not_sent(retry, retry["_completion"], now, "image")
        if original_send_uncertain("image", retry):
            return False
        retry["_completion"]["retried_not_sent_failure_at"] = stamp
        self.store.write_receipt(db, "image", owner, rid, retry)
        return True

    def _resume_retired_upload(self, db, owner, rid, row, now):
        """A failed local upload has not used the registered image turn."""
        from services.account_exit import covered_by_archive
        from services.product_work import admission_control
        from services.retired_image_handoff import switch_ready
        from services.task_store import original_send_uncertain, proven_unsent_image_failure

        marker = row.get("_retired_image_handoff")
        if (not isinstance(marker, dict) or row.get("_source") != "internal:listing"
                or row.get("_turn_reserved") is not False):
            return False
        returned = _returned_before_image_send(row, owner, rid, now)
        if not returned and (not proven_unsent_image_failure(row, now)
                             or any(event.get("stage") == "not_submitted_retry_queued"
                                    for event in row.get("_execution_timeline", []))):
            return False
        work = self.store.runtime(db, row.get("_product_work_key", ""))
        if (not work or work.get("state") != "active" or admission_control(work)["state"] != "active"
                or work.get("_retired_image_pending") != rid or work.get("owner") != owner
                or not work.get("members") or work["members"][-1].get("request_id") != rid):
            return False
        origin = self.store.read_receipt(db, "image", owner, marker.get("original_id"))
        if (not origin or not covered_by_archive(self.store, db, origin, queued_owner=owner)
                or not switch_ready(self.store, db, work, row, now)):
            return False
        # Reuse the registered input and ID. No completion child or quota
        # decision is created. Admission still checks the original at send.
        retry = copy.deepcopy(row)
        if returned:
            # Restore the existing release. Do not spend another upload retry.
            retry.update(status="queued", error_code=None, waiting=None, upstream_outcome="not_sent",
                         upstream_unfinished=False, _ready_at=now)
        else:
            self._queue_not_sent(retry, None, now, "image")
        if original_send_uncertain("image", retry):
            return False
        self.store.write_receipt(db, "image", owner, rid, retry)
        return True

    def process_one(self, *, dispatch=None):
        from services.image_quota_successor import eligible_original, readable_reservation
        continuations = []
        listing_quota = []
        image_wake = False
        # Account withdrawal is a separate local, never-sent proof; it does
        # not reinterpret a queued task as a quota failure or retry UNKNOWN.
        admission = getattr(self.text, "admission", None)
        stop = getattr(admission, "_stop", None)
        if self.images is not None and stop is not None and not stop.is_set():
            from services.retired_image_handoff import ROOT_FIELD, reserve
            from services.account_state_lock import AccountStateBusy
            from services.task_store import _CLAIM_METADATA, _CLAIM_STATUS
            with self.store.connect() as db:
                metadata = _CLAIM_METADATA
                rows = db.execute(f"SELECT {metadata} FROM image_requests INDEXED BY image_requests_claim_receipt_projection "
                    f"WHERE {_CLAIM_STATUS}='queued' AND json_extract({metadata},'$._source')='internal:listing' "
                    f"AND ((json_type({metadata},'$._retired_image_reservation')='object' AND "
                    f"(COALESCE(json_extract({metadata},'$._retired_image_reservation.registered'),0)!=1 OR "
                    f"(json_type({metadata},'$._listing_program')='text' AND "
                    f"COALESCE(json_extract({metadata},'$._retired_image_reservation.settled'),0)!=1))) OR "
                    f"(json_type({metadata},'$._retired_image_reservation') IS NULL AND EXISTS "
                    f"(SELECT 1 FROM json_each({metadata},'$.waiting.reasons') WHERE value='bound_account_unavailable')))").fetchall()
                pending = [(row.get("owner_id"), row.get("id"), row) for (raw,) in rows
                           if isinstance((row := json.loads(raw)), dict) and row.get("owner_id") and row.get("id")]
            if pending:
                start = getattr(self, "_retired_image_scan", 0) % len(pending)
                for offset in range(min(8, len(pending))):
                    owner, rid, row = pending[(start + offset) % len(pending)]
                    self._retired_image_scan = (start + offset + 1) % len(pending)
                    try:
                        state = row.get(ROOT_FIELD) or reserve(self.store, owner, rid, float(self.clock()))
                        if not state or stop.is_set():
                            continue
                        with self.store.connect() as db:
                            existing = self.store.read_receipt(db, "image", owner, state["attempt_id"])
                        if not existing and not state.get("registered"):
                            body = self.store.load_input(state["prepared_input"])
                            self.images._submit(body["identity"], client_task_id=state["attempt_id"],
                                                mode=body["mode"], payload=body["payload"])
                        elif existing and existing.get("_listing_program") and existing.get("status") == "success":
                            from services.listing_program import on_saved, _PROGRAM
                            with self.store.transaction() as db:
                                current = self.store.read_receipt(db, "image", owner, state["attempt_id"])
                                if current and current.get("status") == "success":
                                    on_saved(db, "image", owner, state["attempt_id"], current, self.store)
                                    parent_state = self.store.runtime(db, _PROGRAM + current["_product_work_key"])
                                    if parent_state and parent_state.get("status") in {"ready", "completed", "skipped"}:
                                        original = self.store.read_receipt(db, "image", owner, rid)
                                        if original and (original.get(ROOT_FIELD) or {}).get("attempt_id") == state["attempt_id"]:
                                            original[ROOT_FIELD]["settled"] = True
                                            self.store.write_receipt(db, "image", owner, rid, original)
                        break
                    except (AccountStateBusy, OSError, ValueError, KeyError, TypeError, WorkLifecycleError):
                        continue
        # Only newly accepted pure-generation requests opt into the automatic
        # policy. Upgrading never silently replays historical UNKNOWN receipts.
        with self.store.transaction() as db:
            for kind, owner, rid, row in self.store.claim_receipts(
                    db, statuses=("unknown", "failed", "error"), include_pending_completion=True, dashboard=True):
                if (kind == "image" and row.get("_listing_program") and row.get("status") == "error"
                        and not image_wake and stop is not None and not stop.is_set()
                        and self._resume_program_upload(db, owner, rid, row, float(self.clock()))):
                    image_wake = True
                    continue
                if (kind == 'image' and not image_wake and stop is not None and not stop.is_set()
                        and self._legacy_held_image_retry(db, owner, rid, row, float(self.clock()))):
                    now = float(self.clock())
                    row['_completion'] = {'state':'checking_original', 'started_at':now,
                        'allow_unconfirmed_retry':False, 'max_extra_requests':0, 'next_at':now,
                        'bound_retry':True}
                    self._queue_not_sent(row, row['_completion'], now, 'image')
                    self.store.write_receipt(db, kind, owner, rid, row)
                    image_wake = True
                    continue
                if (kind == "image" and row.get("_retired_image_handoff") and row.get("status") == "error"
                        and stop is not None and not stop.is_set()
                        and self._resume_retired_upload(db, owner, rid, row, float(self.clock()))):
                    continue
                if (kind == "image" and row.get("_retired_image_handoff") and not row.get("_listing_program")
                        and not row.get("_completion_of") and not row.get("_completion") and eligible_original(row)
                        and stop is not None and not stop.is_set()):
                    from services.account_exit import covered_by_archive
                    from services.product_work import admission_control
                    from services.retired_image_handoff import switch_ready
                    marker = row.get("_retired_image_handoff")
                    origin = self.store.read_receipt(db, "image", owner, marker.get("original_id")) if isinstance(marker, dict) else None
                    work = self.store.runtime(db, row.get("_product_work_key", ""))
                    if (origin and work and work.get("state") == "active" and admission_control(work)["state"] == "active"
                            and covered_by_archive(self.store, db, origin, queued_owner=owner)
                            and switch_ready(self.store, db, work, row, float(self.clock()), quota_chain=True)):
                        listing_quota.append((owner, rid))
                    continue
                if (kind == "image" and row.get("_listing_program") and not row.get("_completion_of")
                        and not row.get("_completion") and eligible_original(row)):
                    from services.product_work import admission_control
                    work = self.store.runtime(db, row.get("_product_work_key", ""))
                    if (work and work.get("_listing_program") == row["_listing_program"]
                            and work.get("state") == "active" and admission_control(work)["state"] == "active"):
                        listing_quota.append((owner, rid))
                    continue
                if (row.get("_automatic_generation_recovery") and not row.get("_completion")
                        and not row.get("_completion_of") and row.get("status") in {"unknown", "failed", "error"}
                        and not row.get("_recovery_paused") and not row.get("_recovery_suppressed")
                        and self._check_due(kind, row, float(self.clock()))):
                    row["_completion"] = {"state": "checking_original", "started_at": float(self.clock()),
                        "allow_unconfirmed_retry": False, "automatic_failure_retry": True,
                        "max_extra_requests": 1, "next_at": float(self.clock())}
                    self.store.write_receipt(db, kind, owner, rid, row)
                state = row.get("_completion") or {}
                if not isinstance(state, dict) or "quota_history" in state and not readable_reservation(state):
                    continue
                if (kind == "image" and row.get("_listing_program") and state.get("selected_id")
                        and state.get("quota_history")):
                    from services.listing_program import on_saved
                    on_saved(db, kind, owner, rid, row, self.store)
                if (state.get("state") not in (None, "completed", "result_ready")
                        and not row.get("_recovery_paused") and not row.get("_recovery_suppressed")):
                    # Original-result recovery can finish after automatic
                    # investigation has ended or while its retry timer is still
                    # pending. Settle saved evidence locally without waiting;
                    # do not reopen reads/retries or starve due work with a late
                    # original whose already-sent replacement still owns it.
                    child = self._select(db, kind, owner, rid, row)
                    if state.get("selected_id"):
                        self.store.write_receipt(db, kind, owner, rid, row)
                        if kind == "image" and row.get("_listing_program"):
                            from services.listing_program import on_saved
                            on_saved(db, kind, owner, rid, row, self.store)
                    elif (kind == "image" and state.get("quota_failover") is True
                            and state.get("quota_history") and row.get("_source") == "internal:listing"
                            and state.get("state") == "replacement_pending"
                            and (due := scheduling_time(state.get("next_at"), missing=0.0)) is not None
                            and due <= float(self.clock())
                            and ((child is None and not state.get("registered_id")) or eligible_original(child))):
                        continuations.append((owner, rid, state["replacement_id"]))
        if image_wake:
            self.text.admission.wake()
        for owner, rid in listing_quota:
            try:
                with self.store.connect() as db:
                    root = self.store.read_receipt(db, "image", owner, rid)
                    identity = self._verified_quota_identity(db, owner, rid, root)
                self.quota_failover(identity, rid, continue_on_quota=True)
            except (OSError, ValueError, WorkLifecycleError):
                # Keep the original receipt for the next bounded recovery pass.
                pass
        for owner, rid, expected in continuations:
            # Local registration only. Account choice and the actual send go
            # through normal admission. A crash resumes the same reserved ID.
            self._resume_quota_image(owner, rid, expected)
        with self.store.connect() as db:
            candidates = [(kind, owner, rid, row) for kind, owner, rid, row in self.store.claim_receipts(
                              db, statuses=(), include_pending_completion=True, dashboard=True)
                          if isinstance(row.get("_completion"), dict)
                          and row["_completion"].get("state") not in (None, "completed", "result_ready")
                          and "quota_history" not in row["_completion"]
                          and not (read_only_original_state(row.get("_completion"))
                                   and row["_completion"].get("state") == "needs_attention")
                          and not row.get("_recovery_paused") and not row.get("_recovery_suppressed")
                          and (due := scheduling_time(row["_completion"].get("next_at"))) is not None
                          and due <= float(self.clock())
                          and self._check_due(kind, row, float(self.clock()))]
        if candidates:
            if dispatch is None:
                self.advance(*candidates[0][:3])
            else:
                for kind, owner, rid, row in candidates:
                    dispatch(kind, owner, rid, lambda o, r, k=kind: self.advance(k, o, r), row)

    def _selection_needs_write(self, db, kind, owner, request_id, root, child):
        """Check the local reconciliation performed by _select without writing."""
        state = root["_completion"]
        if kind == "image" and state.get("quota_history"):
            from services.image_quota_successor import quota_result
            return not state.get("selected_id") and bool(quota_result(self.store, db, root, child))
        if not state.get("selected_id") and (
                (not child or not child.get("_submission_started")) and successful(kind, root)
                or successful(kind, child)):
            return True
        if not child or state.get("selected_id") != request_id or child.get("_submission_started"):
            return False
        if (child.get("status") in {"queued", "running"}
                or child.get("status") in {"failed", "error"} and child.get("upstream_outcome") == "not_sent"):
            cancelled = {"status": "failed" if kind == "text" else "error",
                         "error_code": "COMPLETION_ORIGINAL_RECOVERED", "upstream_outcome": "not_sent",
                         "upstream_unfinished": False, "_turn_reserved": False,
                         "_claim_id": None, "_claim_until": 0, "_executing": False}
            if any(key not in child or child[key] != value for key, value in cancelled.items()):
                return True
            # A previously cancelled replacement may still have a provisional
            # slot to release. Preserve that cleanup, but do not rewrite a slot
            # that is already released or is protected by a submitted member.
            if child.get("_work_key"):
                work = self.store.runtime(db, child["_work_key"])
                if work and work.get("slot_held") is not False:
                    members = (r for _, _, _, r in self.store.receipts(db)
                               if r.get("_work_key") == child["_work_key"])
                    if not any(r.get("_submission_started") or r.get("upstream_outcome") == "unknown"
                               for r in members):
                        return True
        if (child.get("error_code") == "COMPLETION_ORIGINAL_RECOVERED"
                and child.get("upstream_outcome") == "not_sent"
                and child.get("_work_key") and child.get("_work_key") == root.get("_work_key")):
            work = self.store.runtime(db, root["_work_key"])
            if work and work.get("last_request_id") == state.get("replacement_id"):
                return True
        return False

    def read(self, kind, identity, request_id):
        owner = str(identity["id"])
        # Root, replacement and work must come from one local snapshot. The
        # common unchanged read never acquires SQLite's writer lock, including
        # UNKNOWN completions that have no new evidence to reconcile.
        with self.store.connect() as db:
            db.execute("BEGIN")
            root = self._root(db, kind, owner, request_id)
            state = root.get("_completion")
            if not state:
                raise CompletionError("COMPLETION_NOT_REQUESTED", 404)
            child_id = state.get("replacement_id")
            child = self.store.read_receipt(db, kind, owner, child_id) if child_id else None
            if not self._selection_needs_write(db, kind, owner, request_id, root, child):
                return self._read_result(db, kind, owner, request_id, root, child)
        # Real selection/cancellation/slot cleanup still rereads current state
        # under the original transaction; never persist the earlier snapshot.
        with self.store.transaction() as db:
            root = self._root(db, kind, owner, request_id)
            if not root.get("_completion"):
                raise CompletionError("COMPLETION_NOT_REQUESTED", 404)
            child = self._select(db, kind, owner, request_id, root)
            self.store.write_receipt(db, kind, owner, request_id, root)
            return self._read_result(db, kind, owner, request_id, root, child)

    def _read_result(self, db, kind, owner, request_id, root, child):
        state = root["_completion"]
        selected = root if state.get("selected_id") == request_id else child if state.get("selected_id") else None
        if kind == "image" and state.get("quota_history") and state.get("selected_id"):
            from services.image_quota_successor import quota_result
            resolution = quota_result(self.store, db, root, child)
            if not resolution:
                raise CompletionError("COMPLETION_QUOTA_FAILOVER_CONFLICT")
            selected = resolution[1]
        ended = kind == "text" and bool(self.text._verified_terminal_empty(root))
        result = {"protocol": "generation-completion-v1", "kind": kind, "original_id": request_id,
                  **{k: state[k] for k in ("state", "reason", "started_at", "next_at", "replacement_id", "selected_id",
                                          "selected_at", "max_extra_requests", "conversation_mode", "results_saved", "work") if k in state},
                  "original_status": root.get("status"), "replacement_status": (child or {}).get("status"),
                  "stop": {"capability": "unsupported", "confirmed": False},
                  "original_turn_ended": bool(ended or successful(kind, root)),
                  "original_attempt_state": "ended" if root.get("_attempt_finished_at") else "active",
                  "empty_response_confirmed": bool(kind == "text" and self.text._verified_retryable_empty(root)),
                  "original_cleanup": "pending" if unresolved(root) and not ended else "not_required"}
        if state.get("state") == "checking_original" and state.get("next_at") is not None:
            due = self._original_check_at(kind, root, float(self.clock()))
            check_at = scheduling_time(state["next_at"])
            if due is None:
                reason = ("COMPLETION_ORIGINAL_IDENTITY_MISSING" if original_lookup_gap(root, kind)
                          else "COMPLETION_ORIGINAL_SCHEDULE_INVALID")
                result.update(state="needs_attention", reason=reason, next_at=None)
            elif check_at is not None and due > check_at:
                result["next_at"] = due
        if state.get("state") in {"result_ready", "completed"}:
            result.pop("reason", None)
        same_retry = bool(child and kind == "text" and child.get("_terminal_empty_correction_of") == request_id
                          and child.get("_work_key") == root.get("_work_key")
                          and self.text._verified_retryable_empty(root))
        same_retry = same_retry or bool(child and same_session_retry(root, child))
        local_receipt = child or root
        empty_released = (kind == "text" and local_receipt.get("_turn_reserved") is False
                          and self.text._verified_retryable_empty(local_receipt))
        result["local_reservation"] = ("released" if local_receipt.get("_attempt_finished_at") or empty_released or same_retry and successful(kind, child)
                                        else "transferred" if same_retry and child.get("status") in {"queued", "running", "unknown"}
                                        else "held" if unresolved(root) and not ended else "released")
        if same_retry and not ended and successful(kind, child) and state.get("state") == "completed":
            result["original_cleanup"] = "completed"
        if child and state.get("selected_id") == request_id:
            result["replacement_cleanup"] = "pending" if unresolved(child) or child.get("status") == "running" else "not_required"
        if child and child.get("waiting"):
            result["waiting"] = {key: child["waiting"][key] for key in ("reasons", "next_check_at") if key in child["waiting"]}
        if root.get("_work_key"):
            from services.work_lifecycle import _projection
            original_work = self.store.runtime(db, root["_work_key"])
            if original_work:
                result["original_work"] = _projection(original_work)
                if original_work.get("cleanup_pending"):
                    result["original_cleanup"] = "pending"
        if selected and selected.get("_work_key"):
            from services.work_lifecycle import _projection
            work = self.store.runtime(db, selected["_work_key"])
            if work:
                result["work"] = _projection(work)
        if selected and kind == "text":
            from services.public_chat_service import project_public_chat_receipt
            result["result"] = project_public_chat_receipt(self.text._public(selected))
        elif selected:
            # The caller downloads from the selected ID through the existing
            # authenticated image route; private URLs/bindings stay private.
            result["result"] = {"id": state["selected_id"], "status": selected["status"], "image_count": len(selected.get("data") or [])}
        return result

    def rework(self, kind, identity, request_id, selected_id):
        current = self.read(kind, identity, request_id)
        if not selected_id or current.get("selected_id") != selected_id or current["state"] != "completed":
            raise CompletionError("COMPLETION_SELECTED_RESULT_MISMATCH")
        work = self.lifecycle.update(kind, identity, selected_id, "active")
        return {**current, "work": work}

    def _acknowledge_intermediate_image(self, identity, request_id, selected_id):
        # Several image tasks can share a conversation. Saving an earlier
        # selected image acknowledges that task, not the current conversation
        # head. Keep the head, occupancy and archive intent byte-for-byte intact.
        from services.work_lifecycle import _projection
        owner = str(identity["id"])
        with self.store.transaction() as db:
            root = self._root(db, "image", owner, request_id)
            state = root.get("_completion") or {}
            if state.get("selected_id") != selected_id:
                raise CompletionError("COMPLETION_SELECTED_RESULT_MISMATCH")
            chosen = self.store.read_receipt(db, "image", owner, selected_id)
            if not successful("image", chosen) or not chosen.get("_work_key"):
                return False
            work = self.store.runtime(db, chosen["_work_key"])
            if not work or work.get("owner") != owner or work.get("kind") != "image":
                return False
            latest = self.store.read_receipt(db, "image", owner, work["last_request_id"])
            thread_id = (chosen.get("_image_thread") or {}).get("id")
            if (not latest or not thread_id or work.get("work_ref") != thread_id
                    or latest.get("_work_key") != chosen["_work_key"]
                    or (latest.get("_image_thread") or {}).get("id") != thread_id
                    or int(latest.get("_sequence") or 0) <= int(chosen.get("_sequence") or 0)):
                return False
            state.update(state="completed", results_saved=True, work=_projection(work), next_at=None)
            state.pop("reason", None)
            self.store.write_receipt(db, "image", owner, request_id, root)
            return True

    def complete(self, kind, identity, request_id, selected_id):
        current = self.read(kind, identity, request_id)
        if not selected_id or current.get("selected_id") != selected_id:
            raise CompletionError("COMPLETION_SELECTED_RESULT_MISMATCH")
        if kind == "image" and self._acknowledge_intermediate_image(identity, request_id, selected_id):
            return self.read(kind, identity, request_id)
        # This is the caller's explicit post-save/review acknowledgement. The
        # unknown original remains protected; only the chosen conversation closes.
        work = self.lifecycle.update(kind, identity, selected_id, "completed", results_saved=True)
        with self.store.transaction() as db:
            root = self._root(db, kind, str(identity["id"]), request_id)
            unused_id = request_id if selected_id != request_id else root["_completion"].get("replacement_id")
            unused = self.store.read_receipt(db, kind, str(identity["id"]), unused_id) if unused_id else None
            chosen = self.store.read_receipt(db, kind, str(identity["id"]), selected_id)
            if unused and unused.get("_work_key") and unused.get("_work_key") != (chosen or {}).get("_work_key"):
                # Business completion is linked to the selected saved result.
                # Keep the old physical work's slot until its own cleanup is
                # confirmed; archive processing already refuses UNKNOWN turns.
                from services.work_lifecycle import save_work
                original_work = self.store.runtime(db, unused["_work_key"])
                if original_work and not original_work.get("completion_result_id"):
                    pending = unresolved(unused) or unused.get("status") == "running"
                    original_work.update(state="completed", results_saved=True, cleanup_pending=pending,
                                         completion_result_id=selected_id, version=original_work["version"] + 1)
                    if not pending:
                        original_work["slot_held"] = False
                    self.lifecycle._intent(original_work, unused, desired=True, now=float(self.clock()),
                                           never_sent=not unused.get("_submission_started") and not unused.get("conversation_id"))
                    save_work(self.store, db, original_work)
            root["_completion"].update(state="completed", results_saved=True, work=work, next_at=None)
            root["_completion"].pop("reason", None)
            self.store.write_receipt(db, kind, str(identity["id"]), request_id, root)
        return self.read(kind, identity, request_id)


def get_generation_completion_service():
    from services.text_task_service import text_task_service
    from services.image_task_service import image_task_service
    from services.work_lifecycle import get_work_lifecycle_service
    return GenerationCompletionService(text_task_service, image_task_service, get_work_lifecycle_service())
