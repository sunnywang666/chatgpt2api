"""One trusted listing handoff to a new account after a known text turn.

The workbench supplies the next business message.  The Provider verifies the
saved context and owns the new binding, request lineage and send guard.  No
previous message is sent again.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math

from services.task_store import TaskStore


PROTOCOL = "text-account-handoff-v1"
FIELD = "_text_account_handoff"
NON_TEXT_MODE = "terminal_non_text_recognition"
QUEUED_MODE = "queued_unsent"
UNAVAILABLE_SESSION_MODE = "unavailable_new_session"
_MIGRATION_REASONS = frozenset({"model_not_listed", "model_quota_exhausted"})


def migration_allowed(eligibility, *, non_text):
    """A same-model loss, or a server-proven departure for an unsent bound turn."""
    if (not non_text and isinstance(eligibility, dict) and eligibility.get("state") == "blocked"
            and eligibility.get("reason") == "account_retired"):
        return True
    reasons = _MIGRATION_REASONS | ({"paid_account_required"} if non_text else set())
    return (isinstance(eligibility, dict) and eligibility.get("state") == "blocked"
            and eligibility.get("reason") in reasons)


def _non_text_recognition(original):
    """Only an already persisted, exact original non-text terminal can restart."""
    from services.conversation_binding_service import (
        finished_image_tool_leaf_stream, is_recovery_image_pointer)
    proof = original.get("_non_text_result")
    artifacts = proof.get("artifacts") if isinstance(proof, dict) else None
    return bool(original.get("status") == "failed"
        and original.get("error_code") == "CHAT_RESPONSE_NOT_TEXT"
        and original.get("recovery_reason") == "REQUEST_RESULT_NON_TEXT"
        and original.get("upstream_outcome") == "completed"
        and original.get("_submission_started") is True
        and not original.get("content")
        and isinstance(proof, dict)
        and proof.get("conversation_id") == original.get("conversation_id")
        and proof.get("request_message_id") == original.get("request_message_id")
        and isinstance(proof.get("final_message_id"), str)
        and proof["final_message_id"] == original.get("parent_message_id")
        and proof["final_message_id"] != proof["request_message_id"]
        and isinstance(artifacts, list) and bool(artifacts)
        and all(isinstance(item, dict) and set(item) == {"tool_message_id", "asset_pointer"}
                and isinstance(item["tool_message_id"], str)
                and is_recovery_image_pointer(item["asset_pointer"]) for item in artifacts)
        and (proof.get("terminal_mode") is None and all(
            item["tool_message_id"] != proof["final_message_id"] for item in artifacts)
            or proof.get("terminal_mode") == "finished_image_tool_leaf"
            and all(item["tool_message_id"] == proof["final_message_id"] for item in artifacts)
            and finished_image_tool_leaf_stream(original))
        and isinstance(original.get("result"), dict)
        and original["result"].get("type") == "non_text"
        and original["result"].get("artifact_type") == "image"
        and original["result"].get("artifact_count") == len(artifacts))


def _unavailable_session(original, now):
    """A locally exhausted original, without asserting that the upstream stopped.

    An incomplete scan is only a reason to leave the old physical conversation;
    it is never a terminal result or permission to overwrite the old receipt.
    """
    from services.advanced_session_successor import _idle
    from services.conversation_binding_service import (
        ConversationBindingService, RECOVERY_CONVERSATION_SCAN_FIELD,
        safe_recovery_read_error,
    )
    from services.text_task_service import TextTaskService

    ended = original.get("_attempt_finished_at")
    bounded_incomplete = (original.get("status") == "unknown"
        and original.get("_attempt_reason") == "ORIGINAL_RESULT_INCOMPLETE"
        and type(ended) in (int, float) and 0 < ended <= now)
    exact_no_final = (original.get("status") == "unknown"
        and original.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
        and original.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
        and type(ended) in (int, float) and 0 < ended <= now
        and type(original.get("_result_last_checked_at")) in (int, float)
        and 0 < original["_result_last_checked_at"] <= ended
        and type(original.get("recovery_attempt")) is int
        and original["recovery_attempt"] >= 1)
    saved_scan = original.get(RECOVERY_CONVERSATION_SCAN_FIELD)
    scan_identity = ConversationBindingService._recovery_scan_identity(original)
    scan = (ConversationBindingService._validated_recovery_scan(
        original, scan_identity)
        if saved_scan is not None else None)
    incomplete_scan = bool(scan and scan["coverage_complete"] is False)
    reason = original.get("recovery_reason")
    typed_scan_compatible = (saved_scan is None or
        isinstance(saved_scan, dict)
        and saved_scan.get("identity") == scan_identity
        and saved_scan.get("coverage_complete") is not True)
    scan_unrecoverable = (original.get("status") == "failed"
        and original.get("error_code") == "RESULT_UNRECOVERABLE"
        and ((reason == "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
              and typed_scan_compatible)
             or (reason is None and incomplete_scan
                 and (scan.get("page_anchor") or scan.get("restart_from_head") is True)
                 and scan.get("failed_reads")))
        and type(original.get("recovery_attempt")) is int
        and original["recovery_attempt"] > 0
        and type(original.get("recovery_no_result_reads")) is int
        and original["recovery_no_result_reads"] >= TextTaskService.UNRECOVERABLE_QUALIFIED_READS)
    parent_mismatch = _unusable_parent_mismatch(original, safe_recovery_read_error)
    return bool((bounded_incomplete or scan_unrecoverable or parent_mismatch or exact_no_final)
        and _idle(original, now)
        and (original.get("upstream_outcome") == "unknown"
             or parent_mismatch and original.get("upstream_outcome") is None)
        and original.get("_submission_started") is True
        and original.get("_upstream_terminal") is not True
        and original.get("_source") == "internal:listing"
        and original.get("_route", "chat") == "chat"
        and original.get("_operation", "text") == "text"
        and not any(original.get(key) for key in (
            "content", "result", "data", "_completion", "_completion_of", "_recovery_suppressed")))


def _unusable_parent_mismatch(original, safe_read_error):
    """The submitted request is present, but neither frozen parent is readable.

    This permits leaving the old physical session while keeping its result
    unknown. It never changes the old cursor or claims upstream termination.
    """
    error = original.get("recovery_last_read_error")
    if (original.get("status") != "unknown"
            or original.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or original.get("recovery_reason") != "REQUEST_PARENT_MISMATCH"
            or original.get("recovery_error_code") != "CONVERSATION_BINDING_MISMATCH"
            or original.get("recovery_phase") != "conversation_detail"
            or type(original.get("recovery_attempt")) is not int
            or original["recovery_attempt"] < 1
            or original.get("_submission_started") is not True
            or safe_read_error(error) is None
            or error.get("expected_parent_present") is not False
            or error.get("submission_parent_present") is not False):
        return False
    expected = str(original.get("request_parent_message_id")
                   or original.get("parent_message_id") or "").strip()
    submitted = str(original.get("_submission_parent_message_id") or "").strip()
    return bool(original.get("conversation_id") and original.get("request_message_id")
                and expected and submitted and error.get("observed_parent_ref"))


def late_child_observed(child):
    """A pre-transport send intent cannot excuse a late original answer."""
    timeline = child.get("_execution_timeline")
    return bool(child.get("status") == "succeeded" or isinstance(timeline, list) and any(
        isinstance(item, dict) and item.get("stage") in {
            "response_headers_received", "first_output", "stream_finished", "artifact_saved", "upstream_terminal"}
        for item in timeline))


def _recovered_review_final(original):
    # A successful original-result lookup preserves the earlier stream's
    # _upstream_terminal=False. Only accept its exact completed turn for close.
    from services.text_task_service import TextTaskService
    if (original.get("status") != "succeeded" or original.get("upstream_outcome") != "completed"
            or original.get("_submission_started") is not True or not original.get("_turn_end_evidence")):
        return False
    saved, error, _, _ = TextTaskService._safe_recovery_result(original, original)
    return not error and saved and saved.get("_turn_end_evidence") == original["_turn_end_evidence"]


def registered_new_session(store, db, owner, original_id, child, now, *, closing_review=False):
    """A saved switch, rather than a late old answer, owns the active session."""
    from services.product_work import _saved_current_session_result
    marker = child.get(FIELD) if isinstance(child, dict) else None
    original = store.read_receipt(db, "text", owner, original_id)
    parent = store.runtime(db, (original or {}).get("_product_work_key", ""))
    active = (parent or {}).get("active_session")
    retired = (parent or {}).get("retired_sessions")
    child_work = child.get("_product_work") if isinstance(child, dict) else None
    bound_copy_proven = False
    if (isinstance(original, dict) and isinstance(parent, dict)
            and isinstance(child_work, dict)
            and child_work.get("step_ref") == "direct-listing.content.copy:" + str(child.get("request_id"))):
        try:
            retained = store.load_input(original["_input_ref"])
            bound_copy_proven = _bound_copy_step_proven(
                store, db, owner, original_id, original, parent, retained)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return bool(isinstance(marker, dict) and marker.get("mode") == UNAVAILABLE_SESSION_MODE
        and marker.get("original_request_id") == original_id
        and isinstance(original, dict) and isinstance(parent, dict)
        and (_unavailable_session(original, now) or
             (_recovered_review_final(original) if closing_review else _saved_current_session_result(original)))
        and parent.get("owner") == owner and parent.get("source") == "internal:listing"
        and child.get("_product_work_key") == original.get("_product_work_key") == parent.get("key")
        and isinstance(original.get("_product_work"), dict) and isinstance(child_work, dict)
        and {key: value for key, value in original["_product_work"].items() if key != "step_ref"}
            == {key: value for key, value in child_work.items() if key != "step_ref"}
        and _unavailable_step(original_id, original["_product_work"].get("step_ref"),
                              child.get("request_id"), child_work.get("step_ref"),
                              bound_copy_proven=bound_copy_proven)
        and isinstance(active, dict) and active.get("request_id") == child.get("request_id")
        and active.get("client_conversation_id") == child.get("client_conversation_id")
        and active.get("provider_binding_id") == child.get("provider_binding_id")
        and active.get("provider_account_identity") == child.get("provider_account_identity")
        and isinstance(retired, list) and any(isinstance(row, dict)
            and row.get("request_id") == original_id
            and row.get("client_conversation_id") == original.get("client_conversation_id")
            for row in retired))


def original_account_target(original):
    from services.account_service import account_service
    identity = original.get("provider_account_identity")
    matches = [account_service.pool_account_ref(row) for row in account_service.admission_accounts()
               if row.get("provider_account_identity") == identity]
    return matches[0] if len(matches) == 1 else None


def original_bound_model_eligibility(original):
    """Observe the original account and exact model without refreshing or sending."""
    from services.account_service import account_service
    from services.model_service import model_catalog_service

    try:
        account_reason = account_service.inspect_bound_text_model_account(
            original["provider_binding_id"], original["provider_account_identity"], original["model"])
        model_reason, observed_at, _route = model_catalog_service.inspect_prepared_bound_model(
            original["provider_account_identity"], original["model"])
    except (KeyError, RuntimeError, ValueError, TypeError):
        return {"state": "unknown", "reason": "inspection_unavailable", "observed_at": None}
    # source() discards submitted or persisted departure markers and
    # rebuilds this flag with the exact local work and archive proof.
    if (account_reason == "binding_unavailable"
            and original.get("_queued_transfer") and original.get("_archived_account_exit") is True):
        return {"state": "blocked", "reason": "account_retired", "observed_at": None}
    # Retain the legacy paid_account_required reason for older readers.
    # Exact account and model failures take priority.
    if account_reason not in {"ready", "paid_account_required", "model_quota_exhausted"}:
        return {"state": "blocked", "reason": account_reason, "observed_at": observed_at}
    if account_reason == "model_quota_exhausted":
        return {"state": "blocked", "reason": account_reason, "observed_at": observed_at}
    if model_reason == "model_not_listed":
        return {"state": "blocked", "reason": model_reason, "observed_at": observed_at}
    if model_reason != "listed":
        return {"state": "unknown", "reason": model_reason, "observed_at": observed_at}
    if account_reason != "ready":
        return {"state": "blocked", "reason": account_reason, "observed_at": observed_at}
    return {"state": "eligible", "reason": "listed", "observed_at": observed_at}


def reject(code="CHAT_ACCOUNT_HANDOFF_INVALID"):
    from services.conversation_binding_service import ConversationBindingError
    raise ConversationBindingError("account handoff evidence changed", code=code)


def client_conversation_id(original_id, child_id):
    return "account-handoff:" + hashlib.sha256((original_id + "\0" + child_id).encode()).hexdigest()


def _unavailable_step(original_id, old_step, child_id, next_step, *, bound_copy_proven=False):
    if (not isinstance(original_id, str) or not original_id
            or not isinstance(child_id, str) or not child_id):
        return False
    return bool(next_step == old_step
        or isinstance(old_step, str) and old_step.endswith(":" + original_id)
            and next_step == old_step[:-len(original_id)] + child_id
        or bound_copy_proven and next_step == "direct-listing.content.copy:" + child_id)


def _handoff_before_send(child):
    from services.task_store import _SEND_EVIDENCE_STAGES

    timeline = child.get("_execution_timeline") if isinstance(child, dict) else None
    return bool(isinstance(child, dict)
        and isinstance(child.get(FIELD), dict)
        and child[FIELD].get("mode") == UNAVAILABLE_SESSION_MODE
        and child.get("_submission_started") is False
        and child.get("upstream_submission_started") in (None, False)
        and child.get("_last_sent_sequence") is None
        and type(child.get("send_count", 0)) is int and child.get("send_count", 0) == 0
        and child.get("_upstream_terminal") is not True
        and not child.get("upstream_unfinished")
        and not any(key in child for key in ("content", "result", "data"))
        and isinstance(timeline, list) and timeline
        and all(isinstance(item, dict) and item.get("stage") not in
                _SEND_EVIDENCE_STAGES - {"task_finished"} for item in timeline))


def _idle_failed_handoff(child, now, *, errors=("CHAT_ACCOUNT_HANDOFF_INVALID",)):
    """The same saved child may resume only after a proved pre-send rejection."""
    from services.advanced_session_successor import _idle
    return bool(_handoff_before_send(child) and child.get("status") == "failed"
                and child.get("error_code") in errors and child.get("upstream_outcome") == "not_sent"
                and _idle(child, now))


def expired_unopened_handoff(owner, child, now):
    """Prove a local preparation ended before the registered chat's first POST.

    An empty conversation search or an expired claim alone proves nothing. The
    durable send guard, the physical binding and the whole retained event window
    must agree. The caller also verifies the original refusal and exact child.
    """
    from services.advanced_session_successor import has_independent_hold
    from services.task_store import scheduling_time
    if (not _handoff_before_send(child) or not child.get("_listing_program")
            or not child.get("_input_ref") or not child.get("request_message_id")
            or not isinstance(child.get("request_id"), str) or not child["request_id"]
            or not isinstance(child.get("_claim_id"), str) or not child["_claim_id"]
            or child.get("status") != "unknown" or child.get("upstream_outcome") != "unknown"
            or child.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or child.get("_source") != "internal:listing" or child.get("_operation") != "text"
            or child.get("_route") != "chat" or child.get("_turn_reserved") is not False
            or type(child.get("_executing")) is not bool or has_independent_hold(child)
            or child.get("_completed_slot") is not None or child.get("_send_sequence") is not None
            or child.get("original_failure_phase") not in (None, "runner", "stream_open")
            or child.get("original_exception_category") not in (None, "other")
            or any(child.get(k) for k in ("_paused", "_superseded_by_request_id", "_upstream_call_count",
                "original_http_status", "original_upstream_response_ids", "original_upstream_request_stage",
                "original_upstream_error", "_original_result_observation", "_submission_parent_message_id",
                "request_parent_message_id", "conversation_id", "parent_message_id", "_missing_successor_resume",
                "_upstream_terminal", "manual_result", "_attempt_finished_at", "_execution_wait_ended_at"))):
        return False
    until = scheduling_time(child.get("_claim_until"))
    scan = child.get("_recovery_conversation_scan", {})
    if not until or until > now or not isinstance(scan, dict) or scan.get("matches"):
        return False
    history = child["_execution_timeline"]
    ref = hashlib.sha256((owner + ":" + child["request_id"]).encode()).hexdigest()[:24]
    if history[0].get("stage") not in ("accepted", "known_unsent_successor_resumed", "task_finished"):
        return False
    claimed = False
    for i, event in enumerate(history):
        stage = event.get("stage")
        if scheduling_time(event.get("at")) is None:
            return False
        if stage == "execution_claimed":
            claimed = True
        elif stage == "pre_submit_failure":
            if (not claimed or event.get("phase") != "before_submit" or event.get("request_ref") != ref
                    or event.get("reason") not in (None, "claim_expired", "provider_stopping")):
                return False
        elif stage == "known_unsent_successor_resumed" or (not i and stage == "accepted"):
            claimed = False
        elif stage == "task_finished":
            # An old failed catalog check can precede a validated resumption.
            if (event.get("task_status") == "failed" and event.get("image_count") not in (None, 0)):
                return False
            if event.get("task_status") == "failed" and i + 1 < len(history) and (
                    history[i + 1].get("stage") == "known_unsent_successor_resumed"):
                continue
            if (not claimed or i + 1 != len(history) or event.get("task_status") != "unknown"
                    or event.get("image_count") not in (None, 0)):
                return False
        else:
            return False
    return claimed


def review_handoff(child):
    work = child.get("_product_work")
    return isinstance(work, dict) and work.get("step_ref") == (
        "direct-listing.content.main-image-review:" + str(child.get("request_id")))


def resumable_failed_handoff(child, now):
    if not _idle_failed_handoff(child, now):
        return False
    # Older children already record the committed requeue in their timeline.
    # Keep the existing one-use count too: repeated claims trim that timeline.
    return not review_handoff(child) or (
        child.get("_bound_successor_resume_count", 0) == 0
        and not any(e.get("stage") == "known_unsent_successor_resumed"
                    for e in child["_execution_timeline"]))


def failed_review_resume_at(child, now):
    """A pre-send refusal after a committed same-ID requeue and a new claim."""
    if not _idle_failed_handoff(child, now) or not review_handoff(child):
        return None
    timeline = child["_execution_timeline"]
    resumes = [i for i, e in enumerate(timeline) if e.get("stage") == "known_unsent_successor_resumed"]
    if (len(resumes) != 1 or child.get("_bound_successor_resume_count", 1) != 1
            or not any(e.get("stage") == "execution_claimed" for e in timeline[resumes[0] + 1:])):
        return None
    at = timeline[resumes[0]].get("at")
    return at if type(at) in (int, float) and math.isfinite(at) and 0 < at <= now else None


def exhausted_prior_child(store, db, owner, original_id, now, *, historical=False):
    """Read the one bounded first attempt before a final fresh-session handoff."""
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService

    rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
    if len(rows) not in {1, 2}:
        return None
    try:
        children = [(request_id, digest, json.loads(raw)) for request_id, digest, raw in rows]
    except (TypeError, ValueError):
        return None
    if any(not isinstance(child, dict) for _, _, child in children):
        return None
    prior = [row for row in children if not isinstance(row[2].get(FIELD), dict)]
    if (len(prior) != 1 or len(rows) == 2 and not all(
            request_id == prior[0][0] or isinstance(child.get(FIELD), dict)
            for request_id, _, child in children)):
        return None
    request_id, digest, child = prior[0]
    original = store.read_receipt(db, "text", owner, original_id)
    parent = store.runtime(db, (original or {}).get("_product_work_key", ""))
    if (not isinstance(original, dict) or not isinstance(parent, dict)
            or original.get("_source") != "internal:listing"
            or child.get("_source") != original["_source"]
            or (child.get("_scheduling_owner") or child.get("_source")) != parent.get("source")
            or child.get("_product_work") != original.get("_product_work")
            or child.get("_product_work_key") != parent.get("key")
            or parent.get("owner") != owner
            or not isinstance(original.get("_product_work"), dict)
            or not isinstance(parent.get("members"), list)
            or any({"kind": "text", "owner": owner, "request_id": item.get("request_id"),
                    "step_ref": item.get("_product_work", {}).get("step_ref")}
                   not in parent["members"] for item in (original, child))):
        return None
    current = TextTaskService._exhausted_unsent_no_final_successor(
        store, db, owner, digest, child, now)
    from services.product_work import _saved_current_session_result
    if (not current and child.get("_supersedes_no_final") is True
            and (_unavailable_session(child, now)
                 or historical and _saved_current_session_result(child))):
        # A submitted first attempt may remain unreadable after its own
        # qualified result read. Structural lineage does not establish the
        # business send count; UNKNOWN, age and idle claims prove neither.
        root_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                               (owner, original_id)).fetchone()
        root_ready = (original.get("status") in {"unknown", "failed"}
            and original.get("upstream_outcome") == "unknown"
            and TextTaskService._no_final_successor_source(original, now))
        if historical:
            root_ready = root_ready or _saved_current_session_result(original)
        try:
            frozen = store.load_input(child["_input_ref"])
            root_input = store.load_input(original["_input_ref"])
            current = bool(root_ready and root_hash
                and child.get("_derived_input") is None
                and child.get("_supersedes_input_hash") == root_hash[0]
                and TextTaskService._submission_identity(owner, root_input) == (original_id, root_hash[0])
                and TextTaskService._submission_identity(owner, frozen) == (request_id, digest)
                and TextTaskService._strict_successor_sequence(original, child)
                and TextTaskService._supersede_order_link(original, child)
                and all(child.get(key) == original.get(key) and original.get(key) for key in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id", "model")))
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            current = False
    if not current and historical:
        from services.product_work import _saved_current_session_result
        root_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                               (owner, original_id)).fetchone()
        try:
            frozen = store.load_input(child["_input_ref"])
            root_input = store.load_input(original["_input_ref"])
            current = bool(root_hash and _saved_current_session_result(original)
                and TextTaskService._exhausted_unsent_no_final_shape(child, now)
                and child.get("_supersedes_input_hash") == root_hash[0]
                and TextTaskService._submission_identity(owner, root_input) == (original_id, root_hash[0])
                and TextTaskService._strict_successor_sequence(original, child)
                and TextTaskService._supersede_order_link(original, child)
                and TextTaskService._submission_identity(owner, frozen) == (request_id, digest))
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            current = False
    if child.get("request_id") != request_id or not current:
        return None
    return child


def _copy_send_chain(store, db, parent, original):
    """Follow registered links or exact same-chat correction cursors, never a role count."""
    from services.product_work import _claims, _saved_current_session_result
    from services.text_task_service import TextTaskService

    owner = parent["owner"]
    role = original["_product_work"]["step_ref"].split(":", 1)[0]
    chain = []
    for member in reversed(parent["members"]):
        rid = member.get("request_id")
        if not chain and rid != original["request_id"]:
            continue  # A registered child is not another send of its parent.
        if member.get("kind") != "text" or not str(member.get("step_ref")).startswith(role + ":"):
            continue
        saved = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                           (owner, rid)).fetchone()
        row = json.loads(saved[1]) if saved else None
        if (not row or member.get("owner") != owner or row.get("_source") != parent["source"]
                or row.get("_product_work_key") != parent["key"]
                or row.get("_product_work", {}).get("step_ref") != member["step_ref"]
                or row.get("request_id") != rid or row.get("status") not in {"succeeded", "failed", "unknown"}
                or _claims(row)):
            return None
        if chain:
            child = chain[-1]
            previous = child.get("_supersedes_request_id")
            if previous:
                if previous != rid:
                    continue
                if child.get("_supersedes_input_hash") != saved[0]:
                    return None
                if (child.get("_derived_input") or {}).get("kind") == "combined_copy_compact_v1":
                    try:
                        retained = store.load_input(child["_input_ref"])
                    except (OSError, ValueError, TypeError, KeyError):
                        return None
                    if not _bound_copy_step_proven(store, db, owner, child["request_id"], child, parent, retained):
                        return None
                elif not TextTaskService._supersede_order_link(row, child):
                    return None
            else:
                cursor = child.get("_submission_parent_message_id") or child.get("request_parent_message_id")
                if not cursor or cursor != row.get("parent_message_id") or not all(
                        row.get(k) and row[k] == child.get(k) for k in ("conversation_id",
                            "provider_binding_id", "provider_account_identity", "client_conversation_id")):
                    continue
                if not _saved_current_session_result(row):
                    return None
        if row.get("_recovery_paused") or row.get("_send_hold"):
            return None
        chain.append(row)
    if not chain or chain[-1].get("_supersedes_request_id"):
        return None
    return list(reversed(chain))


def _possible_copy_send(row, now):
    """A local stop can bound exposure without proving transport or ending the upstream turn."""
    from services.text_task_service import TextTaskService

    if (not _unavailable_session(row, now) or row.get("manual_result")
            or row.get("upstream_unfinished") and row.get("_attempt_reason") != "ORIGINAL_RESULT_NO_FINAL"):
        return False
    if row.get("_attempt_reason") != "ORIGINAL_RESULT_INCOMPLETE":
        return True  # The scan, parent and exact no-final predicates already require a qualified read.
    # Old incomplete markers alone do not prove an original read. Reuse the
    # stop writer on its private pre-stop copy, at the original stop time.
    candidate = TextTaskService._stopped_incomplete_compact_candidate(row, now)
    return bool(candidate and TextTaskService._end_stalled_incomplete_recovery(
        candidate, row["_attempt_finished_at"]))


def _copy_redo_sends(chain, now=None):
    """With a clock, charge one possible send per qualified, otherwise unproven turn."""
    from services.public_chat_service import project_text_execution
    if not chain:
        return None
    sent = 0
    for row in chain:
        count = _redo_sent_count(row)
        execution = project_text_execution(row)
        if count == 0 and row.get("_submission_started") is False and execution.get("send_state") == "not_sent":
            continue
        if not count or row.get("_submission_started") is not True:
            return None
        if not (row.get("_stale_parent_result") or row.get("upstream_outcome") in {"completed", "rejected"}
                or execution.get("sent_at") or execution.get("response_received_at")):
            if now is None or count != 1 or not _possible_copy_send(row, now):
                return None
        sent += count
    return sent - 1 if sent else None


def saved_copy_redo_budget(store, db, parent, child, now):
    """Keep possible exposure separate from proved sends in the existing mapping."""
    from services.product_work import _saved_current_session_result

    if (not str((child.get("_product_work") or {}).get("step_ref")).startswith("direct-listing.content.copy:")
            or parent["members"][-1].get("request_id") != child["request_id"]):
        return {}
    if not _saved_current_session_result(child):
        if _unavailable_session(child, now):
            if exhausted_listing_handoff_failure(store, db, parent, now):
                return {"redo_sends_upper_bound": 2}
            chain = _copy_send_chain(store, db, parent, child)
            if (chain and len(chain) == 2 and all(_redo_sent_count(row) == 1 for row in chain)
                    and _copy_redo_sends(chain, now) == 1):
                return {"redo_sends_upper_bound": 1}
        return {}
    chain = _copy_send_chain(store, db, parent, child)
    proved = _copy_redo_sends(chain)
    if proved is not None:
        return {"redo_sends": proved}
    bound = _copy_redo_sends(chain, now)
    return {"redo_sends_upper_bound": bound} if bound is not None else {}


def _prior_copy_step(receipt):
    """An unavailable-session child can itself start at a previously bound correction."""
    work = receipt.get("_product_work") or {}
    return bool(receipt.get("_stale_parent_result")
        or receipt.get("_supersedes_request_id") and not receipt.get(FIELD)
        and str(work.get("step_ref")).startswith(("direct-listing.content.copy:",
                                                  "direct-listing.content.attributes:")))


def _retired_review_proven(store, db, parent, root, first, active_id, now):
    """Recheck the first review only for its already registered, active successor."""
    from services.conversation_binding_service import ConversationBindingError
    owner, root_id, first_id = parent["owner"], root["request_id"], first["request_id"]
    if not active_id or not review_handoff(root) or not review_handoff(first):
        return False
    active = store.read_receipt(db, "text", owner, active_id)
    retired = parent.get("retired_sessions")
    if (not active or not review_handoff(active) or not order_link(first, active)
            or not registered_new_session(store, db, owner, first_id, active, now)
            or not isinstance(retired, list) or len(retired) != 2
            or any(not isinstance(item, dict) or item.get("request_id") != row["request_id"]
                   or item.get("client_conversation_id") != row.get("client_conversation_id")
                   for item, row in zip(retired, (root, first)))
            or not order_link(root, first) or first[FIELD].get("expected_product_work_version") != parent.get("version", 1)
            or _redo_sent_count(first) != 1 or root.get("_supersedes_request_id")
            or TaskStore.text_successors(db, owner, root_id).fetchall() != [(first_id,)]):
        return False
    from services.text_task_service import TextTaskService
    try:
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                            (owner, root_id)).fetchone()[0]
        if TextTaskService._submission_identity(owner, store.load_input(root["_input_ref"])) != (root_id, digest):
            return False
        _validate_handoff_input(store, db, owner, root, digest, parent, first, None, False)
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def _prior_redo_sends(store, db, owner, original, parent, now, *, historical=False, active_id=None):
    """Bound redo exposure, excluding registration, reads and proved unsent steps."""
    if _prior_copy_step(original):
        chain = _copy_send_chain(store, db, parent, original)
        if not chain:
            reject()
        # Older compact B receipts can lack transport events. A bounded
        # two-request prefix can still fit C even at its maximum exposure.
        # Never use this admission bound as proof of exhausted sends.
        if (len(chain) == 2 and all(_redo_sent_count(row) == 1 for row in chain)
                and (original.get("_derived_input") or {}).get("kind") == "combined_copy_compact_v1"):
            return 1
        return _copy_redo_sends(chain, now)
    marker = original.get(FIELD)
    if not isinstance(marker, dict) or marker.get("mode") != UNAVAILABLE_SESSION_MODE:
        return 0
    root_id = marker.get("original_request_id")
    if (not isinstance(root_id, str) or root_id != original.get("_supersedes_request_id")
            or original.get("_product_work_key") != parent.get("key")):
        return None
    root = store.read_receipt(db, "text", owner, root_id)
    if not isinstance(root, dict) or root.get("_product_work_key") != parent.get("key"):
        return None
    copy_step = str(original.get("_product_work", {}).get("step_ref")).startswith("direct-listing.content.copy:")
    if "_gallery_recognition" in root:
        from services.product_work import _claims
        if (_claims(original) or not gallery_history(store, db, parent, root, original, now)
                or _redo_sent_count(original) != 1 or not original.get("conversation_id")
                or not original.get("request_parent_message_id") or not original.get("request_message_id")
                or original["conversation_id"] == root.get("conversation_id")
                or not any(item.get("request_id") == root_id
                           and item.get("client_conversation_id") == root.get("client_conversation_id")
                           for item in parent.get("retired_sessions", []))):
            return None
        return 1
    if not registered_new_session(store, db, owner, root_id, original, now):
        # After the second switch the first child is retired. Revalidate
        # only the already registered last turn, never admit a new one here.
        if historical and _retired_review_proven(store, db, parent, root, original, active_id, now):
            return 1
        if not (historical and copy_step and order_link(root, original)
                and all(any(r.get("request_id") == row["request_id"]
                    and r.get("client_conversation_id") == row.get("client_conversation_id")
                    for r in parent.get("retired_sessions", [])) for row in (root, original))):
            return None
        return _copy_redo_sends(_copy_send_chain(store, db, parent, original), now)
    if _prior_copy_step(root):
        return _copy_redo_sends(_copy_send_chain(store, db, parent, original), now)
    siblings = TaskStore.text_successors(db, owner, root_id, with_receipts=True).fetchall()
    first = [json.loads(raw) for request_id, _, raw in siblings
             if request_id != original.get("request_id")]
    if len(first) > 1 or first and (isinstance(first[0].get(FIELD), dict)
            or not exhausted_prior_child(store, db, owner, root_id, now, historical=True)):
        return None
    if copy_step and not first:
        return _copy_redo_sends(_copy_send_chain(store, db, parent, original), now)
    amounts = [_redo_sent_count(row) for row in [*first, original]]
    return None if any(amount is None for amount in amounts) else sum(amounts)


def _redo_sent_count(receipt):
    count = receipt.get("send_count", 0)
    if type(count) is not int or count < 0:
        return None
    return max(count, 1 if receipt.get("_submission_started") is True
               or receipt.get("_last_sent_sequence") is not None else 0)


def stopped_gallery_send(receipt, now):
    """Only the exact original read can attest this local stop, never a send intent or age."""
    marker = receipt.get(FIELD)
    work = receipt.get("_product_work")
    rid = receipt.get("request_id")
    return bool(isinstance(marker, dict) and marker.get("protocol") == PROTOCOL
        and marker.get("mode") == UNAVAILABLE_SESSION_MODE
        and isinstance(rid, str) and rid and marker.get("child_request_id") == rid
        and receipt.get("_supersedes_request_id") and marker.get("original_request_id") == receipt["_supersedes_request_id"]
        and isinstance(work, dict) and work.get("step_ref") == "direct-listing.gallery.review:" + rid
        and receipt.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
        and receipt.get("recovery_reason") == "REQUEST_RESULT_NOT_FOUND"
        and receipt.get("recovery_error_code") == "UPSTREAM_OUTCOME_UNKNOWN"
        and (receipt.get("upstream_unfinished") is None or receipt.get("upstream_unfinished") is False)
        and not receipt.get("_executing") and not receipt.get("_claim_id")
        and not receipt.get("manual_result") and receipt.get("recovery_next_at") is None
        and receipt.get("conversation_id") and receipt.get("request_message_id")
        and receipt.get("request_parent_message_id")
        and type(receipt.get("_expected_sends")) is int and receipt["_expected_sends"] == 1
        and type(receipt.get("send_count", 1)) is int and receipt.get("send_count", 1) == 1
        and _unavailable_session(receipt, now))


def exhausted_listing_handoff_failure(store, db, parent, now, *, rejected_copy=None):
    """Two saved redo sends were exhausted on one exact product chain."""
    from services.conversation_binding_service import ConversationBindingError
    from services.product_work import _claims, _saved_current_session_result
    from services.text_task_service import TextTaskService

    active = parent.get("active_session")
    if (parent.get("source") != "internal:listing" or not isinstance(active, dict)
            or not isinstance(parent.get("members"), list)):
        return None
    owner = parent.get("owner")
    closed_failure = (parent.get("outcome") == "failed"
        and parent.get("results_saved") is True
        and parent.get("state") in {"closing", "failed"})
    def exhausted(receipt):
        return _unavailable_session(receipt, now) or bool(
            closed_failure and _saved_current_session_result(receipt))
    final_id = active.get("request_id")
    final = store.read_receipt(db, "text", owner, final_id)
    marker = (final or {}).get(FIELD)
    if (not isinstance(marker, dict) or marker.get("mode") != UNAVAILABLE_SESSION_MODE
            or final.get("_source") != parent["source"]
            or final.get("_product_work_key") != parent.get("key")
            or final.get("_product_work", {}).get("product_ref") != parent.get("product_ref")
            or any(final.get(key) != active.get(key) or not active.get(key) for key in (
                "client_conversation_id", "provider_binding_id", "provider_account_identity"))
            or _redo_sent_count(final) != 1
            or not (exhausted(final) or rejected_copy == final and _saved_current_session_result(final))
            or _claims(final)):
        return None
    predecessor_id = marker.get("original_request_id")
    predecessor = store.read_receipt(db, "text", owner, predecessor_id)
    if not isinstance(predecessor, dict):
        return None
    first = exhausted_prior_child(store, db, owner, predecessor_id, now, historical=True)
    if first and _redo_sent_count(first) == 1 and exhausted(first):
        # R -> sent B -> sent C.
        chain = [predecessor, first, final]
        links = [(predecessor, final)]
    elif not first and _prior_copy_step(predecessor):
        # R -> bound correction B -> new-session C. B, not R, owns C.
        chain = _copy_send_chain(store, db, parent, final)
        if (not chain or len(chain) != 3 or chain[1]["request_id"] != predecessor_id
                or not all(_redo_sent_count(item) == 1 for item in chain)
                or _copy_redo_sends(chain, now) != 2
                or not all(exhausted(item) or _saved_current_session_result(item) for item in chain[:-1])):
            return None
        links = [(predecessor, final)]
    else:
        # R -> never-sent B -> sent C -> sent D. The second switch is
        # permitted only after C's own qualified read, not from its age.
        prior_marker = predecessor.get(FIELD)
        if not isinstance(prior_marker, dict) or prior_marker.get("mode") != UNAVAILABLE_SESSION_MODE:
            return None
        root = store.read_receipt(db, "text", owner, prior_marker.get("original_request_id"))
        first = (exhausted_prior_child(store, db, owner, root["request_id"], now,
                                       historical=True) if isinstance(root, dict) else None)
        if not first and root and "_gallery_recognition" in root:
            # G itself never sent. Its two submitted gallery children each have an
            # exact no-final read. Preserve all three receipts, including UNKNOWN.
            if (not stopped_gallery_send(predecessor, now) or not stopped_gallery_send(final, now)
                    or len(parent["members"]) != 6 or len(parent.get("retired_sessions", [])) != 2
                    or any(not isinstance(r.get("conversation_id"), str) for r in (root, predecessor, final))
                    or len({r["conversation_id"] for r in (root, predecessor, final)}) != 3
                    or not gallery_history(store, db, parent, root, predecessor, now)
                    or TaskStore.text_successors(db, owner, predecessor_id).fetchall() != [(final_id,)]
                    or TaskStore.text_successors(db, owner, final_id).fetchone()):
                return None
            chain = [root, predecessor, final]
        elif not first:
            # A direct R -> C -> D copy has no extra unsent sibling.
            chain = _copy_send_chain(store, db, parent, final)
            if (not str(final["_product_work"].get("step_ref")).startswith("direct-listing.content.copy:")
                    or not root or not chain or len(chain) != 3 or chain[0] != root
                    or chain[1] != predecessor or _copy_redo_sends(chain, now) != 2
                    or not all(_redo_sent_count(item) == 1 for item in chain)
                    or not all(exhausted(item) or _saved_current_session_result(item) for item in chain[:-1])):
                return None
        elif (_redo_sent_count(first) != 0 or _redo_sent_count(predecessor) != 1
                or not exhausted(predecessor)):
            return None
        else:
            chain = [root, first, predecessor, final]
        links = [(root, predecessor), (predecessor, final)]
    root = chain[0]
    root_id = root["request_id"]
    if (any(_claims(receipt) or receipt.get("_product_work_key") != parent.get("key")
            or not isinstance(receipt.get("_product_work"), dict)
            or {key: value for key, value in receipt["_product_work"].items() if key != "step_ref"}
                != {key: value for key, value in final["_product_work"].items() if key != "step_ref"}
            for receipt in chain)
            or not registered_new_session(store, db, owner, predecessor_id, final, now)
            or [member.get("request_id") for member in parent["members"]
                if member.get("request_id") in {receipt["request_id"] for receipt in chain}]
                != [receipt["request_id"] for receipt in chain]):
        return None
    for old, child in links:
        proof = child.get(FIELD)
        saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                           (owner, old["request_id"])).fetchone()
        current = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (owner, child["request_id"])).fetchone()
        if (not isinstance(proof, dict) or proof.get("mode") != UNAVAILABLE_SESSION_MODE
                or not saved or not current
                or proof.get("original_request_id") != old["request_id"]
                or proof.get("child_request_id") != child["request_id"]
                or proof.get("original_input_hash") != saved[0]
                or child.get("_supersedes_request_id") != old["request_id"]
                or child.get("_supersedes_input_hash") != saved[0]
                or not order_link(old, child)
                or not any(isinstance(row, dict) and row.get("request_id") == old["request_id"]
                    and row.get("client_conversation_id") == old.get("client_conversation_id")
                    for row in parent["retired_sessions"])):
            return None
        try:
            old_body = store.load_input(old["_input_ref"])
            body = store.load_input(child["_input_ref"])
            if old is predecessor and "_gallery_recognition" in root:
                _validate_handoff_input(store, db, owner, {**old, "_gallery_continuation": old_body["messages"]},
                                        saved[0], parent, child, body, False)
            bound_copy_proven = _bound_copy_step_proven(
                store, db, owner, old["request_id"], old, parent, old_body)
            if (not _unavailable_step(old["request_id"], old["_product_work"].get("step_ref"),
                                      child["request_id"], child["_product_work"].get("step_ref"),
                                      bound_copy_proven=bound_copy_proven)
                    or TextTaskService._submission_identity(owner, body) != (child["request_id"], current[0])
                    or body.get(FIELD) != proof):
                return None
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            return None
    return tuple(receipt["request_id"] for receipt in chain)


def _later_members_safe(store, db, parent, original_id, now, *, historical=False):
    """A saved image after the text cursor need not force a new text turn."""
    from services.product_work import _claims
    members = parent["members"]
    index = next((i for i, item in enumerate(members)
                  if item.get("kind") == "text" and item.get("request_id") == original_id), None)
    if index is None:
        return False
    exhausted = exhausted_prior_child(store, db, parent["owner"], original_id, now,
                                      historical=historical)
    for member in members[index + 1:]:
        if member.get("kind") not in {"text", "image"}:
            return False
        row = store.read_receipt(db, member["kind"], parent["owner"], member["request_id"])
        if (row and member["kind"] == "text"
                and row.get("_supersedes_request_id") == original_id
                and isinstance(row.get(FIELD), dict)
                and row[FIELD].get("original_request_id") == original_id):
            continue
        if (row and member["kind"] == "text" and exhausted
                and row.get("request_id") == exhausted.get("request_id")):
            continue
        if (not row or row.get("_product_work_key") != parent["key"]
                or row.get("status") != ("succeeded" if member["kind"] == "text" else "success")
                or row.get("upstream_unfinished") or row.get("upstream_outcome") == "unknown"
                or _claims(row)):
            return False
    return True


def _bound_copy_step_proven(store, db, owner, original_id, original, parent, retained):
    """Prove the saved copy step kept by the closed combined-copy derivation."""
    from services.conversation_binding_service import ConversationBindingError
    from services.category_directory_derivation import derive_retained_input
    from services.text_task_service import TextTaskService

    old_id = original.get("_supersedes_request_id")
    step = original.get("_product_work", {}).get("step_ref")
    copy_step_prefix = "direct-listing.content.copy:"
    if (not isinstance(old_id, str) or not old_id or old_id == original_id
            or not isinstance(step, str) or not step.startswith(copy_step_prefix)
            or not step[len(copy_step_prefix):]
            or original.get("_supersedes_input_hash") is None
            or original.get("_supersedes_no_final") is not True
                and original.get("_supersedes_incomplete") is not True
            or original.get("_supersedes_no_final") is True
                and original.get("_supersedes_incomplete") is True
            or not isinstance(original.get("_derived_input"), dict)
            or original["_derived_input"].get("kind") != "combined_copy_compact_v1"):
        return False
    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                     (owner, old_id)).fetchone()
    if not row or original["_supersedes_input_hash"] != row[0]:
        return False
    old = json.loads(row[1])
    if (old.get("_source") != parent["source"]
            or old.get("_product_work_key") != parent["key"]
            or old.get("_product_work") != original.get("_product_work")
            or old.get("_supersedes_request_id")
            or any(not old.get(k) or old.get(k) != original.get(k) for k in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "model"))
            or type(old.get("_sequence")) is not int
            or type(original.get("_sequence")) is not int
            or old["_sequence"] >= original["_sequence"]):
        return False
    try:
        old_body = store.load_input(old["_input_ref"])
        if TextTaskService._submission_identity(owner, old_body) != (old_id, row[0]):
            return False
        fields = ("provider_binding_id", "provider_account_identity",
                  "client_conversation_id", "model", "product_work")
        if (any(old_body.get(key) != old.get(
                "_product_work" if key == "product_work" else key) for key in fields)
                or any(retained.get(key) != original.get(
                    "_product_work" if key == "product_work" else key) for key in fields)):
            return False
        expected, audit = derive_retained_input(
            old_body, original_id, old_id, {"kind": "combined_copy_compact_v1"},
            no_final=original.get("_supersedes_no_final") is True,
            incomplete=original.get("_supersedes_incomplete") is True)
    except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
        return False
    if (retained != expected
            or original["_derived_input"] != {**audit, "original_input_hash": row[0]}):
        return False
    return True


def _missing_copy_correction(store, db, owner, child, now, *, historical=False):
    """Only a first switch whose exact preceding attributes were omitted."""
    from services.product_work import _missing_copy_attributes
    from services.advanced_session_successor import _idle

    marker = child.get(FIELD)
    if (not isinstance(marker, dict) or marker.get("mode") != UNAVAILABLE_SESSION_MODE
            or child.get("status") != "succeeded" or not _idle(child, now)
            or not isinstance(child.get("_product_work"), dict) or not child.get("_product_work_key")
            or child["_product_work"].get("step_ref") != "direct-listing.content.copy:" + str(child.get("request_id"))):
        return None
    parent = store.runtime(db, child["_product_work_key"])
    if (not isinstance(parent, dict) or parent.get("owner") != owner or parent.get("results_saved") is not False
            or not isinstance(parent.get("members"), list) or not isinstance(parent.get("retired_sessions"), list)):
        return None
    members = parent["members"][:-1] if historical else parent["members"]
    if (len(members) < 3 or members[-1]["request_id"] != child["request_id"]
            or members[-2]["request_id"] != marker.get("original_request_id")
            or any(m["kind"] != "text" or m["owner"] != owner for m in members[-3:])):
        return None
    chain = _copy_send_chain(store, db, parent, child)
    if (not chain or len(chain) != 2 or _copy_redo_sends(chain, now) != 1
            or any(_redo_sent_count(row) != 1 for row in chain)
            or child.get("_supersedes_request_id") != chain[0]["request_id"]
            or not any(r.get("request_id") == chain[0]["request_id"]
                       and r.get("client_conversation_id") == chain[0].get("client_conversation_id")
                       and r.get("archive_status") == "confirmed" for r in parent["retired_sessions"])):
        return None
    old = chain[0]
    attributes = store.read_receipt(db, "text", owner, members[-3]["request_id"])
    if (not attributes or not _idle(attributes, now) or attributes.get("_source") != parent["source"]
            or attributes.get("_product_work_key") != parent["key"]
            or attributes.get("request_id") != members[-3]["request_id"]
            or (attributes.get("_product_work") or {}).get("step_ref") != members[-3]["step_ref"]
            or attributes.get("parent_message_id") != (old.get("_submission_parent_message_id")
                or old.get("request_parent_message_id"))):
        return None
    return _missing_copy_attributes(child, attributes, old)


def _archived_gallery_branch(store, owner, original, previous):
    """A frozen repair may branch at the gallery, not the most recent reply.

    Require every intervening repair to form one complete, saved, immutable
    chain. They are sibling work, not part of this request's prompt.
    """
    from services.text_task_service import TextTaskService as Text

    gallery = "direct-listing.gallery.review:"
    repair = "direct-listing.generic.recovery:"
    if (len(previous) < 2 or not original["_product_work"]["step_ref"].startswith(repair)
            or not previous[0][0]["step_ref"].startswith(gallery)
            or previous[0][1]["parent_message_id"] != original["parent_message_id"]):
        reject()
    cursor = original["parent_message_id"]
    seen = {cursor}
    for member, prior, digest in previous[1:]:
        try:
            frozen = store.load_input(prior["_input_ref"])
        except (OSError, ValueError, KeyError, TypeError):
            reject()
        if (not member["step_ref"].startswith(repair)
                or prior.get("_source") != original["_source"]
                or prior.get("request_id") != member["request_id"]
                or prior.get("parent_message_id") in seen or not isinstance(frozen, dict)
                or frozen.get("product_work") != prior["_product_work"]
                or not Text._workbench_input_at_parent(owner, member["request_id"], digest, prior, frozen, cursor)
                # Older receipts store a missing request parent as "". The
                # original hashed input above must still point to this reply.
                or prior.get("_submission_parent_message_id") not in (None, cursor)
                or prior.get("request_parent_message_id") not in (None, "", cursor)):
            reject()
        cursor = prior["parent_message_id"]
        seen.add(cursor)


def _queued_source(store, db, owner, rid, digest, old, child_id, *, now, completed_read=False):
    """Only a never-claimed listing turn or its exact committed replacement."""
    from services.product_work import (_cancel_unsent_eligible, _cancelled_unsent_step,
        _key, _saved_current_session_result, admission_control)
    from services.task_store import _send_hold_eligible
    from services.text_task_service import TextTaskService as Text

    from services.account_exit import archived_exit, covered_by_archive

    meta = old.get("_product_work")
    from services.account_state_lock import AccountStateBusy
    try:
        departed = archived_exit(store, db, old, queued_owner=owner)
    except AccountStateBusy:
        reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if old.get("_listing_program") and ((old.get("status") == "queued" and not child_id)
                                        or (old.get("status") == "cancelled" and child_id)):
        from services.listing_program import queued_handoff_context
        parent = store.runtime(db, old.get("_product_work_key", ""))
        try:
            transfer = queued_handoff_context(store, db, owner, old, parent or {}, child_id, departed=departed)
        except (ValueError, KeyError, TypeError, OSError):
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        old["_archived_account_exit"] = departed
        old["_queued_transfer"] = transfer
        return digest, old, parent
    if not old.get("_listing_program") and review_handoff(old):
        from services.retired_image_handoff import legacy_review_context
        parent = store.runtime(db, old.get("_product_work_key", ""))
        transfer = legacy_review_context(store, db, owner, old, parent or {}, now, child_id=child_id)
        if transfer is not None:
            old["_archived_account_exit"] = departed
            old["_legacy_retired_review"] = True
            old["_queued_transfer"] = transfer
            return digest, old, parent
    steps = ("direct-listing.content.copy:", "direct-listing.generic.recovery:", "direct-listing.gallery.review:")
    # A re-added login must block fresh work, but cannot revoke the proof
    # behind an already saved replacement. Only a read-only GET can use it.
    archived_read = False
    if completed_read and child_id and old.get("status") == "cancelled":
        child = store.read_receipt(db, "text", owner, child_id)
        archived_read = (db.execute("PRAGMA query_only").fetchone()[0] == 1
                         and _saved_current_session_result(child)
                         and not child.get("_recovery_paused") and not child.get("_send_hold")
                         and child.get("_supersedes_request_id") == rid
                         and covered_by_archive(store, db, old, queued_owner=owner))
    if departed or archived_read:
        steps += ("direct-listing.procurement.source-facts:", "direct-listing.content.attributes:")
    if (not isinstance(meta, dict) or not isinstance(meta.get("product_ref"), str)
            or not str(meta.get("step_ref")).startswith(steps)
            or old.get("_source") != "internal:listing" or old.get("request_id") != rid
            or old.get("_send_hold") or old.get("_recovery_paused")
            or old.get("_product_work_key") != _key("internal:listing", owner, meta["product_ref"])
            or not all(isinstance(old.get(k), str) and old[k] for k in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "model"))
            or old.get("_requested_account_identity") not in (None, old["provider_account_identity"])):
        reject()
    parent = store.runtime(db, old["_product_work_key"])
    member = dict(kind="text", owner=owner, request_id=rid, step_ref=meta.get("step_ref"))
    if (not isinstance(parent, dict) or parent.get("key") != old["_product_work_key"]
            or parent.get("owner") != owner or parent.get("source") != old["_source"]
            or parent.get("product_ref") != meta["product_ref"]
            or parent.get("state") not in {"queued", "active"} or parent.get("results_saved")
            or admission_control(parent)["state"] != "active" or parent.get("active_session")
            or not isinstance(parent.get("members"), list) or parent["members"].count(member) != 1):
        reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    members = parent["members"]
    index = members.index(member)
    if (any(old.get(k) is not None and old[k] is not False
            for k in ("_executing", "upstream_submission_started", "upstream_unfinished"))
            or old.get("_claim_id") is not None or old.get("_claim_until") not in (None, 0)
            or old.get("_send_sequence") not in (None, 0) or old.get("_send_count") not in (None, 0)):
        reject()
    if old["status"] == "queued":
        if (index != len(members) - 1 or child_id or not _send_hold_eligible(old)
                or not _cancel_unsent_eligible(old, archived_owner=owner if departed else None)
                or not old["_execution_timeline"]):
            reject()
    elif (not child_id or index + 1 >= len(members)
          or members[index + 1] != {**member, "request_id": child_id}
          or not _cancelled_unsent_step(store, db, parent, member, old, allow_historical=False)):
        reject()
    try:
        body = store.load_input(old["_input_ref"])
    except (OSError, ValueError, KeyError, TypeError):
        reject()
    if (not isinstance(body, dict) or body.get("model") != old["model"]
            or body.get("product_work") != meta or not isinstance(body.get("messages"), list)
            or not body["messages"] or not Text._bound_workbench_retained_input(owner, rid, digest, old, body)
            or old.get("parent_message_id") != body.get("parent_message_id")):
        reject()
    # A new conversation cannot rely on invisible messages in the old one.
    # Require the exact successful text history and its submitted cursor.
    refs, images, previous = [], [], []
    cursor = None
    for m in members[:index]:
        if m.get("owner") != owner or m.get("kind") not in {"text", "image"}:
            reject()
        if m["kind"] == "image":
            images.append(m["request_id"])
            continue
        saved = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                           (owner, m["request_id"])).fetchone()
        prior = json.loads(saved[1]) if saved else None
        if (not _saved_current_session_result(prior) or prior.get("_product_work_key") != parent["key"]
                or (prior.get("_product_work") or {}).get("step_ref") != m.get("step_ref")
                or not prior.get("parent_message_id") or prior.get("_recovery_paused")
                or any(prior.get(k) != old[k] for k in ("provider_binding_id",
                    "provider_account_identity", "conversation_id", "client_conversation_id"))):
            reject()
        cursor = prior["parent_message_id"]
        previous.append((m, prior, saved[0]))
        refs.append({"request_id": m["request_id"], "input_hash": saved[0],
                     "result_sha256": hashlib.sha256(prior["content"].encode()).hexdigest()})
    if not refs:
        reject()
    if cursor != body["parent_message_id"]:
        if not (departed or archived_read) or images:
            reject()
        _archived_gallery_branch(store, owner, old, previous)
        refs = refs[:1]
    history = []
    _context(store, db, owner, parent, refs, history=history)
    _image_context(store, db, owner, parent, images)
    old["_archived_account_exit"] = departed
    old["_queued_transfer"] = {"messages": history + body["messages"], "context_refs": refs,
                               "image_task_ids": images, "thinking_effort": body.get("thinking_effort")}
    return digest, old, parent


def source(store, db, owner, original_id, now, *, input_hash=None, mode=None,
           allow_late_original=False, prepare_copy=False, failed_copy_result=None, gallery_preview=None,
           gallery_child_id=None, gallery_read=False, allow_queued=False, registered_child=None,
           completed_read=False):
    from services.advanced_session_successor import _idle, has_independent_hold
    from services.product_work import admission_control
    from services.text_task_service import TextTaskService

    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                     (owner, original_id)).fetchone()
    if not row or input_hash is not None and row[0] != input_hash:
        reject()
    original = json.loads(row[1])
    original.pop("_verified_gallery", None)
    original.pop("_gallery_continuation", None)
    original.pop("_queued_transfer", None)
    original.pop("_length_transfer", None)
    original.pop("_legacy_retired_review", None)
    original.pop("_archived_account_exit", None)
    if allow_queued and original.get("status") in {"queued", "cancelled"}:
        if mode is not None or failed_copy_result is not None:
            reject()
        return _queued_source(store, db, owner, original_id, row[0], original, registered_child,
                              now=now, completed_read=completed_read)
    non_text = _non_text_recognition(original)
    correction = (_missing_copy_correction(store, db, owner, original, now,
                                           historical=allow_late_original)
                  if prepare_copy or failed_copy_result is not None else None)
    if failed_copy_result is not None and (
            mode != UNAVAILABLE_SESSION_MODE or failed_copy_result != correction):
        reject()
    if correction:
        mode = UNAVAILABLE_SESSION_MODE
    # A cursor refusal is not an ordinary unavailable session. Recheck the
    # original proof for this exact child at registration and at every guard.
    gallery = (mode == UNAVAILABLE_SESSION_MODE and "_gallery_recognition" in original
               and (gallery_preview is not None or gallery_child_id is not None))
    if mode == UNAVAILABLE_SESSION_MODE and original.get("_listing_program") and gallery_child_id:
        from services import listing_program
        if listing_program._length_rejected(original):
            from services.account_exit import _key as archive_key
            # Only the program that owns the held step can register a new chat.
            # Rebuild it from the ordered original receipts on every later read.
            token = listing_program._registering.get() or {}
            if (registered_child != gallery_child_id and
                    (registered_child or not token.get("length") or token.get("child") != gallery_child_id
                     or token.get("key") != original.get("_product_work_key"))):
                reject()
            parent = store.runtime(db, original["_product_work_key"])
            if (not parent or not _idle(original, now)
                    or not registered_child and store.runtime(db, archive_key(original))
                    or not completed_read and admission_control(parent)["state"] != "active"):
                reject()
            original["_length_transfer"] = listing_program.queued_handoff_context(
                store, db, owner, original, parent, registered_child, length=True)
            return row[0], original, parent
    unavailable = mode == UNAVAILABLE_SESSION_MODE and (
        gallery or _unavailable_session(original, now) or allow_late_original or correction is not None)
    if (mode == UNAVAILABLE_SESSION_MODE and not unavailable
            or TextTaskService._stale_copy_cursor(original) and not allow_late_original
            or original.get("_source") != "internal:listing"
            or original.get("_route", "chat") != "chat"
            or original.get("_operation", "text") != "text"
            or original.get("_forward_protocol") or original.get("_public_session_ref")
            or original.get("status") not in ({"unknown", "failed", "succeeded"}
                if unavailable and (allow_late_original or correction) else {"unknown", "failed"}
                if unavailable else {"succeeded", "failed"})
            or original.get("upstream_unfinished") and not (allow_late_original
                or unavailable and original.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL")
            or original.get("upstream_outcome") == "unknown" and not unavailable
            or any(not isinstance(original.get(key), str) or not original[key] for key in (
                "request_id", "client_conversation_id", "provider_binding_id",
                "provider_account_identity", "_product_work_key", "_input_ref", "model"))
            or not unavailable and not original.get("conversation_id")):
        reject()
    if unavailable:
        pass
    elif original["status"] == "succeeded":
        if (original.get("_upstream_terminal") is False
                or not isinstance(original.get("content"), str) or not original["content"].strip()):
            reject()
    elif not non_text and (original.get("error_code") != "MODEL_NOT_FOUND"
          or original.get("original_failure_phase") != "stream_open"
          or original.get("original_http_status") != 404
          or original.get("upstream_outcome") != "rejected"
          or original.get("_submission_started") is not True
          or any(key in original for key in ("content", "result", "data"))):
        reject()
    parent = store.runtime(db, original["_product_work_key"])
    if (not isinstance(parent, dict) or parent.get("owner") != owner
            or parent.get("source") != "internal:listing"
            or parent.get("state") not in {"queued", "active"}
            or admission_control(parent).get("state") != "active"
            or not isinstance(parent.get("members"), list)
            or original.get("_product_work_key") != parent.get("key")
            or not isinstance(original.get("_product_work"), dict)
            or original["_product_work"].get("product_ref") != parent.get("product_ref")
            or {"kind": "text", "owner": owner, "request_id": original_id,
                "step_ref": original["_product_work"].get("step_ref")} not in parent["members"]):
        reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if not _idle(original, now) and not allow_late_original:
        # The preview may race a previous version's still-live lease, or
        # a verified recovery reader may finish ahead of its sender. Never
        # admit a child here. Only advertise a temporary read failure for
        # that exact, finite sender window, with no independent hold.
        until, claim = original.get("_claim_until"), original.get("_claim_id")
        if (prepare_copy and not unavailable and original.get("status") == "succeeded"
                and original.get("upstream_outcome") == "completed"
                and original.get("_submission_started") is True
                and isinstance(claim, str) and claim and type(until) in (int, float)
                and math.isfinite(until) and now < until
                and (original.get("_executing") is False and original.get("_turn_reserved") is False
                     or original.get("_executing") is True
                     and isinstance(original.get("_recovered_final_sender"), dict)
                     and original["_recovered_final_sender"].get("claim_id") == claim)
                and not has_independent_hold(original)):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        reject()
    if mode == UNAVAILABLE_SESSION_MODE:
        active = parent.get("active_session")
        prior_sends = _prior_redo_sends(store, db, owner, original, parent, now,
                                        historical=allow_late_original, active_id=gallery_child_id)
        if prior_sends is None or prior_sends >= 2:
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        prior = TaskStore.text_successors(db, owner, original_id).fetchall()
        exhausted = exhausted_prior_child(store, db, owner, original_id, now,
                                          historical=allow_late_original)
        if (len(prior) > (2 if exhausted else 1)
                or active and active.get("request_id") != original_id
                and active.get("request_id") not in {item[0] for item in prior}
                or not prior and len(parent.get("retired_sessions", [])) >= 2):
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if not _later_members_safe(store, db, parent, original_id, now,
                               historical=allow_late_original):
        reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    try:
        retained = store.load_input(original["_input_ref"])
        if TextTaskService._submission_identity(owner, retained) != (original_id, row[0]):
            reject()
    except (OSError, ValueError, TypeError, KeyError):
        reject()
    if (mode == UNAVAILABLE_SESSION_MODE and isinstance(original.get(FIELD), dict)
            and original[FIELD].get("mode") == UNAVAILABLE_SESSION_MODE
            and str(original["_product_work"].get("step_ref")).startswith("direct-listing.gallery.review:")):
        ancestor = store.read_receipt(db, "text", owner, original[FIELD]["original_request_id"])
        if ancestor and "_gallery_recognition" in ancestor:
            if not prior and (not active or active.get("request_id") != original_id):
                reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
            original["_gallery_continuation"] = retained["messages"]
    if gallery:
        from services.product_work import _gallery_evidence
        chain = _gallery_evidence(store, db, owner, original, now, retained=(original_id, row[0], retained),
                                  gallery_read=gallery_read)
        if (not chain or original.get(FIELD) or prior_sends != 0
                or not prior and (len(parent["members"]) != 4 or parent.get("results_saved") is not False or active)
                or prior and (prior != [(gallery_child_id,)] or not active
                              or active.get("request_id") != gallery_child_id)):
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        if gallery_preview is not None:
            gallery_preview.extend(chain)
        if gallery_child_id is not None:
            original["_verified_gallery"] = (chain, retained["messages"])
    if correction:
        if original.get(FIELD) != retained.get(FIELD):
            reject()
        original["_missing_copy_result"] = correction
    stale = original.get("_stale_parent_result")
    if stale and unavailable:
        if (not isinstance(stale, dict) or stale.get("product_version") != parent.get("version", 1)
                or stale.get("request_message_id") != original.get("request_message_id")
                or parent.get("results_saved") is not False or original.get("manual_result")
                or any(not retained.get(k) or retained[k] != original.get(k) for k in (
                    "client_conversation_id", "provider_binding_id", "provider_account_identity",
                    "conversation_id", "model"))
                or retained.get("parent_message_id") != (original.get("_submission_parent_message_id")
                    or original.get("request_parent_message_id"))
                or retained.get("product_work") != original.get("_product_work")
                or not allow_late_original and (
                    original.get("_attempt_reason") != "ORIGINAL_RESULT_NO_FINAL"
                    or original.get("recovery_reason") != "REQUEST_RESULT_NOT_FOUND"
                    or original.get("parent_message_id") != retained.get("parent_message_id")
                    or parent["members"][-1]["request_id"] != original_id)):
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if mode == UNAVAILABLE_SESSION_MODE:
        # Local, request-scoped proof only; this field is never persisted.
        original["_handoff_bound_copy_step_proven"] = _bound_copy_step_proven(
            store, db, owner, original_id, original, parent, retained)
    return row[0], original, parent


def _codex_fallback_context(store, db, owner, parent, receipt, body):
    """Accept only a saved native fallback with its server-owned origin chain."""
    from services.conversation_binding_service import ConversationBindingError
    from services.codex_text_fallback import validate_prepared

    original_id = receipt.get("_codex_fallback_of")
    if (not isinstance(original_id, str) or not original_id
            or receipt.get("_codex_origin_request_id") != original_id
            or receipt.get("_codex_fallback_protocol") != "codex-responses-v1"
            or receipt.get("_route") != "codex"
            or receipt.get("_operation") != "text"
            or receipt.get("_forward_protocol") != "codex"
            or receipt.get("upstream_outcome") != "completed"
            or receipt.get("_upstream_terminal") is not True
            or not isinstance(receipt.get("_codex_response_id"), str)
            or not receipt["_codex_response_id"]
            or body.get("_codex_fallback_of") != original_id
            or body.get("_codex_origin_request_id") != original_id
            or body.get("_codex_fallback_protocol") != "codex-responses-v1"
            or body.get("product_work") != receipt.get("_product_work")):
        return False
    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                     (owner, original_id)).fetchone()
    if not row:
        return False
    original = json.loads(row[1])
    if (original.get("_product_work_key") != parent["key"]
            or original.get("_product_work") != receipt.get("_product_work")
            or original.get("_source") != parent["source"]
            or receipt.get("_codex_fallback_input_hash") != row[0]):
        return False
    try:
        validate_prepared(store, db, owner, body)
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return False
    return True


def _context(store, db, owner, parent, references, *, allow_codex_fallback=False, history=None):
    from services.advanced_session_successor import retained_context_input
    from services.product_work import _claims
    from services.text_task_service import TextTaskService

    if (not isinstance(references, list) or not 1 <= len(references) <= 8
            or any(not isinstance(r, dict) or set(r) != {"request_id", "input_hash", "result_sha256"}
                   or any(not isinstance(value, str) or not value for value in r.values())
                   for r in references)
            or len({r["request_id"] for r in references}) != len(references)):
        reject()
    last_cursor = None
    for ref in references:
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, ref["request_id"])).fetchone()
        if not row or row[0] != ref["input_hash"]:
            reject()
        receipt = json.loads(row[1])
        content = receipt.get("content")
        if (receipt.get("_product_work_key") != parent["key"]
                or receipt.get("_source") != parent["source"]
                or TextTaskService._stale_copy_cursor(receipt)
                or receipt.get("status") != "succeeded" or receipt.get("_upstream_terminal") is False
                or receipt.get("_submission_started") is not True
                or _claims(receipt) or receipt.get("upstream_unfinished")
                or not isinstance(content, str) or not content.strip()
                or hashlib.sha256(content.encode()).hexdigest() != ref["result_sha256"]):
            reject()
        try:
            body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            reject()
        if (TextTaskService._submission_identity(owner, body) != (ref["request_id"], row[0])
                or not (retained_context_input(owner, ref["request_id"], row[0], receipt, body)
                        or allow_codex_fallback and _codex_fallback_context(
                            store, db, owner, parent, receipt, body))):
            reject()
        if history is not None:
            if (not isinstance(body.get("messages"), list) or not body["messages"]
                    or (body.get("parent_message_id") or None) != last_cursor):
                reject()
            history.extend(body["messages"])
            history.append({"role": "assistant", "content": content})
            last_cursor = receipt["parent_message_id"]


def _image_context(store, db, owner, parent, task_ids):
    from services.generation_completion import successful
    if (not isinstance(task_ids, list) or len(task_ids) > 8
            or any(not isinstance(item, str) or not item or len(item) > 300 for item in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        reject()
    for task_id in task_ids:
        receipt = store.read_receipt(db, "image", owner, task_id)
        if (not successful("image", receipt)
                or receipt.get("_product_work_key") != parent["key"]
                or receipt.get("upstream_unfinished")
                or receipt.get("upstream_outcome") == "unknown"):
            reject()


def body_from_source(original_id, digest, original, parent, payload,
                     target_identity, binding_id):
    from services.product_work import normalize_product_work
    from services.text_task_service import TextTaskService

    child_id = payload.get("client_request_id")
    metadata = normalize_product_work(payload.get("product_work"))
    non_text = _non_text_recognition(original)
    unavailable = payload.get("mode") == UNAVAILABLE_SESSION_MODE
    refs = payload.get("context_refs")
    gallery = original.get("_verified_gallery")
    if gallery or "_gallery_continuation" in original:
        if gallery:
            (first, _, _), messages = gallery
            if (not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], dict)
                    or refs[0].get("request_id") != first["request_id"]
                    or refs[0].get("result_sha256") != original["_gallery_recognition"]["accepted_content_sha256"]):
                reject()
            messages = [*messages, {"role": "assistant", "content": first["content"]}]
        else:
            messages = original["_gallery_continuation"]
            if refs != original[FIELD]["context_refs"]:
                reject()
        if (not unavailable or target_identity != original["provider_account_identity"]
                or payload.get("image_task_ids") or payload.get("thinking_effort") != "standard"
                or not isinstance(child_id, str) or not metadata
                or metadata.get("step_ref") != "direct-listing.gallery.review:" + child_id
                or not isinstance(messages, list) or not messages
                or payload.get("messages") != [*messages,
                    {"role": "user", "content": "Continue this product's current gallery review in this new session using the source material above."}]):
            reject()
    queued = original.get("_queued_transfer")
    transfer = queued or original.get("_length_transfer")
    if transfer:
        if (metadata != original["_product_work"]
                or payload.get("mode") != (QUEUED_MODE if queued else UNAVAILABLE_SESSION_MODE)
                or not queued and (target_identity != original["provider_account_identity"]
                                   or binding_id == original["provider_binding_id"])
                or payload.get("expected_product_work_version") != parent.get("version", 1)
                or any(payload.get(k) != v for k, v in transfer.items())):
            reject()
    correction = original.get("_missing_copy_result")
    if (correction != payload.get("failed_copy_result") or correction and (
            not isinstance(refs, list) or not any(isinstance(ref, dict)
                and ref.get("request_id") == correction["attributes_request_id"]
                and ref.get("result_sha256") == correction["attributes_result_sha256"] for ref in refs))):
        reject()
    original_step = original["_product_work"].get("step_ref")
    next_step = metadata.get("step_ref") if metadata else None
    unavailable_step = _unavailable_step(
        original_id, original_step, child_id, next_step,
        bound_copy_proven=original.get("_handoff_bound_copy_step_proven") is True)
    if (not isinstance(child_id, str) or not child_id.strip() or child_id != child_id.strip()
            or len(child_id) > 200 or child_id == original_id
            or not isinstance(target_identity, str) or not target_identity
            or target_identity == original["provider_account_identity"] and not (non_text or unavailable)
            or not isinstance(binding_id, str) or not binding_id
            or metadata is None or metadata["product_ref"] != parent["product_ref"]
            or metadata.get("fairness") != parent.get("fairness")
            or unavailable and not unavailable_step
            or not unavailable and (next_step == original_step) != (original["status"] == "failed" or bool(queued))
            or original["status"] == "succeeded" and not unavailable and original_id not in {
                ref.get("request_id") for ref in payload.get("context_refs", []) if isinstance(ref, dict)}
            or not isinstance(payload.get("messages"), list) or not payload["messages"]
            or not isinstance(refs, list) or (len(refs) > 8 and not (transfer and original.get("_listing_program")))
            or not (non_text or unavailable) and not refs
            or not TextTaskService._json_exportable(payload["messages"])):
        reject()
    marker = {"protocol": PROTOCOL, "original_request_id": original_id,
              "original_input_hash": digest, "child_request_id": child_id,
              "target_account_ref": payload["target_account_ref"],
              "target_account_identity": target_identity,
              "child_client_conversation_id": client_conversation_id(original_id, child_id),
              "context_refs": deepcopy(payload["context_refs"]),
              **({"failed_copy_result": correction} if correction else {}),
              "image_task_ids": deepcopy(payload.get("image_task_ids", [])),
              "product_work": metadata,
              **({"mode": payload["mode"],
                  "expected_product_work_version": payload["expected_product_work_version"]}
                 if unavailable or queued else {"mode": NON_TEXT_MODE} if non_text else {})}
    body = {"client_request_id": child_id,
            "client_conversation_id": marker["child_client_conversation_id"],
            "model": original["model"], "messages": deepcopy(payload["messages"]),
            "provider_binding_id": binding_id,
            "provider_account_identity": target_identity,
            "product_work": metadata,
            "supersedes_request_id": original_id,
            "_requested_account_ref": payload["target_account_ref"],
            FIELD: marker}
    if payload.get("thinking_effort") is not None:
        body["thinking_effort"] = payload["thinking_effort"]
    return body


def order_link(previous, child):
    marker = child.get(FIELD)
    return bool(isinstance(marker, dict) and marker.get("protocol") == PROTOCOL
        and marker.get("original_request_id") == previous.get("request_id")
        and child.get("_supersedes_request_id") == previous.get("request_id")
        and child.get("_supersedes_input_hash") == marker.get("original_input_hash")
        and marker.get("child_request_id") == child.get("request_id")
        and marker.get("child_client_conversation_id") == child.get("client_conversation_id")
        and child.get("client_conversation_id") == client_conversation_id(previous["request_id"], child["request_id"])
        and marker.get("target_account_identity") == child.get("provider_account_identity")
        and child.get("_requested_account_ref") == marker.get("target_account_ref")
        and child.get("_requested_account_identity") == marker.get("target_account_identity")
        and (child.get("provider_account_identity") != previous.get("provider_account_identity")
             or marker.get("mode") == NON_TEXT_MODE and _non_text_recognition(previous)
             or marker.get("mode") == UNAVAILABLE_SESSION_MODE)
        and child.get("model") == previous.get("model")
        and child.get("_source") == previous.get("_source") == "internal:listing"
        and child.get("_product_work_key") == previous.get("_product_work_key")
        and child.get("_product_work") == marker.get("product_work"))


def gallery_history(store, db, parent, original, child, now):
    """Prove the frozen first switch even after its child has itself retired."""
    from services.conversation_binding_service import ConversationBindingError
    from services.product_work import _gallery_evidence
    owner, rid = parent["owner"], original["request_id"]
    try:
        marker = child[FIELD]
        if (not order_link(original, child) or marker.get("mode") != UNAVAILABLE_SESSION_MODE
                or marker.get("expected_product_work_version") != parent.get("version", 1)
                or original.get("_product_work_key") != parent["key"]
                or TaskStore.text_successors(db, owner, rid).fetchall() != [(child["request_id"],)]):
            return
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()[0]
        retained = store.load_input(original["_input_ref"])
        chain = _gallery_evidence(store, db, owner, original, now, retired=True,
                                  retained=(rid, digest, retained))
        if chain:
            verified = {**original, "_verified_gallery": (chain, retained["messages"])}
            _validate_handoff_input(store, db, owner, verified, digest, parent, child, None, False)
            return chain
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError, AttributeError):
        return


def gallery_archive_chain(store, db, parent, old, current, now):
    """None for ordinary archive, A/B/C for G, empty tuple for its stopped first child."""
    owner = parent["owner"]
    old_is_gallery = "_gallery_recognition" in old
    if not old_is_gallery:
        if (not isinstance(old.get(FIELD), dict)
                or old[FIELD].get("mode") != UNAVAILABLE_SESSION_MODE
                or not str((old.get("_product_work") or {}).get("step_ref")).startswith("direct-listing.gallery.review:")):
            return None
        root = store.read_receipt(db, "text", owner, old.get("_supersedes_request_id"))
        if not root or "_gallery_recognition" not in root:
            return None
    from services.product_work import _saved_current_session_result
    if (current["request_id"] != parent["active_session"]["request_id"]
            or not (_saved_current_session_result(current) or stopped_gallery_send(current, now)
                    and exhausted_listing_handoff_failure(store, db, parent, now))):
        reject()
    previous = validate(store, db, owner, current, now, require_target_current=False)
    if old_is_gallery and current.get("_supersedes_request_id") == old["request_id"]:
        return previous["_verified_gallery"][0]
    if not previous.get("_gallery_continuation") or not _unavailable_session(previous, now):
        reject()
    if not old_is_gallery:
        if previous["request_id"] != old["request_id"]:
            reject()
        return ()
    chain = gallery_history(store, db, parent, old, previous, now)
    if not chain:
        reject()
    return chain


@contextmanager
def handoff_read(store):
    """Close the receipt snapshot before inspecting current account authority.

    A concurrent claim holds the account lock through COMMIT. A SQLite reader
    waiting for that lock would prevent the very same COMMIT. Only the read
    phase is split. Registration and the final send keep their atomic guards.
    """
    pending = []

    def check(protocol, owner, child, now):
        original = protocol.validate(store, db, owner, child, now, require_target_current=False)
        pending.append((protocol, original, child))
        return original

    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN DEFERRED")
        yield db, check
    for protocol, original, child in pending:
        protocol.check_current_accounts(original, child)


def check_current_accounts(old, child, *, registering=False):
    from services.account_service import account_service
    from services.model_service import model_catalog_service

    marker = child[FIELD]
    unavailable = marker.get("mode") == UNAVAILABLE_SESSION_MODE
    non_text = _non_text_recognition(old)
    if not registering and (unavailable or non_text) and child.get("_submission_started") is not True:
        eligibility = original_bound_model_eligibility(old)
        same_account = child.get("provider_account_identity") == old["provider_account_identity"]
        if (same_account and old.get("_length_transfer") and eligibility["state"] == "unknown"
                and eligibility["reason"] == "catalog_unavailable"):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        if (unavailable and (not same_account or eligibility["state"] != "eligible")
                or not unavailable and (same_account and eligibility["state"] != "eligible"
                    or not same_account and not migration_allowed(eligibility, non_text=non_text))):
            reject("CHAT_ACCOUNT_HANDOFF_ORIGINAL_CHANGED")
    try:
        identity = account_service.resolve_public_chat_account(marker["target_account_ref"])
        account_reason = account_service.inspect_bound_text_model_account(
            child["provider_binding_id"], identity, old["model"])
        model_reason, _observed_at, _route = model_catalog_service.inspect_prepared_bound_model(
            identity, old["model"])
    except (RuntimeError, ValueError, KeyError):
        reject("CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
    if (not registering and child.get("_submission_started") is False and old.get("_length_transfer")
            and identity == marker["target_account_identity"] and account_reason == "ready"
            and model_reason == "catalog_unavailable"):
        reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
    if (identity != marker["target_account_identity"] or account_reason != "ready"
            or model_reason != "listed"):
        reject("CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")


def validate(store, db, owner, child, now, *, body=None, registering=False,
             require_target_current=True, closing_review=False, completed_read=False):
    marker = child.get(FIELD)
    marker_shapes = ({
            "protocol", "original_request_id", "original_input_hash", "child_request_id",
            "target_account_ref", "target_account_identity", "child_client_conversation_id",
            "context_refs", "image_task_ids", "product_work"}, {
            "protocol", "original_request_id", "original_input_hash", "child_request_id",
            "target_account_ref", "target_account_identity", "child_client_conversation_id",
            "context_refs", "image_task_ids", "product_work", "mode"},
            {"protocol", "original_request_id", "original_input_hash", "child_request_id",
               "target_account_ref", "target_account_identity", "child_client_conversation_id",
               "context_refs", "image_task_ids", "product_work", "mode",
               "expected_product_work_version"})
    marker_shapes += (marker_shapes[-1] | {"failed_copy_result"},)
    if (not isinstance(marker, dict) or set(marker) not in marker_shapes
            or any(not isinstance(marker[key], str) or not marker[key] for key in (
                "protocol", "original_request_id", "original_input_hash", "child_request_id",
                "target_account_ref", "target_account_identity", "child_client_conversation_id"))):
        reject()
    original_id = marker.get("original_request_id")
    unavailable = marker.get("mode") == UNAVAILABLE_SESSION_MODE
    if unavailable and not registering:
        # The original result reader may acquire a fresh lease after this
        # child was registered. Wait for that exact read instead of turning a
        # temporarily non-idle predecessor into a permanent invalid child.
        prior = store.read_receipt(db, "text", owner, original_id)
        lease = (prior or {}).get("recovery_lease_until")
        if (isinstance(prior, dict) and prior.get("recovery_claim_id")
                and type(lease) in (int, float) and lease > now
                and child.get("_supersedes_request_id") == original_id):
            reject("CHAT_SUPERSEDE_PREDECESSOR_BUSY")
    switched = unavailable and not registering and registered_new_session(
        store, db, owner, original_id, child, now, closing_review=closing_review)
    queued = marker.get("mode") == QUEUED_MODE
    digest, old, parent = source(store, db, owner, original_id, now,
        input_hash=marker.get("original_input_hash"), mode=None if queued else marker.get("mode"),
        allow_queued=queued, registered_child=child["request_id"] if (queued or unavailable) and not registering else None,
        completed_read=completed_read and not registering and not require_target_current,
        gallery_child_id=child.get("request_id"), failed_copy_result=marker.get("failed_copy_result"),
        allow_late_original=unavailable and not registering and (
            late_child_observed(child) or switched))
    non_text = _non_text_recognition(old)
    if (queued != bool(old.get("_queued_transfer"))
            or (marker.get("mode") == NON_TEXT_MODE) != non_text
            or (unavailable or queued) != ("expected_product_work_version" in marker)
            or (unavailable or queued) and (type(marker.get("expected_product_work_version")) is not int
                                or marker["expected_product_work_version"] < 1)):
        reject()
    if unavailable:
        active = parent.get("active_session")
        expected = marker["expected_product_work_version"]
        if parent.get("version", 1) != expected:
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        if registering:
            if active and active.get("request_id") != original_id:
                reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        elif (not isinstance(active, dict)
                or active.get("request_id") != child.get("request_id")
                or active.get("client_conversation_id") != child.get("client_conversation_id")
                or active.get("provider_binding_id") != child.get("provider_binding_id")
                or active.get("provider_account_identity") != child.get("provider_account_identity")
                or active.get("product_version") != expected):
            reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if registering:
        eligibility = original_bound_model_eligibility(old)
        same_account = child.get("provider_account_identity") == old["provider_account_identity"]
        if (unavailable and (not same_account or eligibility["state"] != "eligible")
                or not unavailable and (same_account and (not non_text or eligibility["state"] != "eligible")
                    or not same_account and not migration_allowed(eligibility, non_text=non_text))):
            reject("CHAT_ACCOUNT_HANDOFF_ORIGINAL_NOT_BLOCKED")
    if not order_link(old, child):
        reject()
    children = TaskStore.text_successors(db, owner, original_id).fetchall()
    exhausted = (exhausted_prior_child(store, db, owner, original_id, now,
        historical=switched)
        if unavailable else None)
    expected_children = ({exhausted["request_id"]} if exhausted else set())
    if not registering:
        expected_children.add(child["request_id"])
    if len(children) != len(expected_children) or {item[0] for item in children} != expected_children:
        reject("CHAT_ACCOUNT_HANDOFF_CONFLICT")
    if registering and not _later_members_safe(store, db, parent, original_id, now):
        reject("CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    _validate_handoff_input(store, db, owner, old, digest, parent, child, body, registering)
    if require_target_current:
        check_current_accounts(old, child, registering=registering)
    return old


def _validate_handoff_input(store, db, owner, old, digest, parent, child, body, registering):
    from services.text_task_service import TextTaskService
    original_id, marker = old["request_id"], child[FIELD]
    unavailable = marker.get("mode") == UNAVAILABLE_SESSION_MODE
    queued = marker.get("mode") == QUEUED_MODE
    non_text = _non_text_recognition(old)
    if body is None:
        try:
            body = store.load_input(child["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            reject()
    payload = {"client_request_id": child["request_id"],
               "target_account_ref": marker["target_account_ref"],
               "context_refs": marker["context_refs"],
               "failed_copy_result": marker.get("failed_copy_result"),
               "image_task_ids": marker["image_task_ids"],
               "product_work": marker["product_work"],
               "messages": body.get("messages"),
               "thinking_effort": body.get("thinking_effort"),
               **({"mode": marker["mode"],
                   "expected_product_work_version": marker["expected_product_work_version"]}
                  if unavailable or queued else {})}
    if not queued and not old.get("_length_transfer"):
        if payload["context_refs"] or not (non_text or unavailable):
            _context(store, db, owner, parent, payload["context_refs"], allow_codex_fallback=unavailable)
        _image_context(store, db, owner, parent, payload["image_task_ids"])
    expected = body_from_source(original_id, digest, old, parent, payload,
                                marker["target_account_identity"], child["provider_binding_id"])
    if body != expected or marker != expected[FIELD]:
        reject()
    saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                       (owner, child["request_id"])).fetchone()
    if saved and TextTaskService._submission_identity(owner, body) != (child["request_id"], saved[0]):
        reject()
    if not registering and (child.get("_product_work_key") != old["_product_work_key"]
                            or type(child.get("_sequence")) is not int
                            or child["_sequence"] <= old.get("_sequence", 0)):
        reject()
