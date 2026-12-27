"""Strict local evidence for a bounded, explicitly authorized successor.

This module only classifies saved receipts.  It neither reads the upstream
conversation nor grants a send.  A caller must repeat the check under the
registration and final send transactions.
"""

from __future__ import annotations

import hashlib
import json
import math
import copy


MAX_EXTRA_REQUESTS = 2
FIELD = "_confirmed_terminal_successor"


def attempt_id(owner: str, kind: str, original_id: str, ordinal: int) -> str:
    if kind not in {"text", "image"} or ordinal not in {1, 2}:
        raise ValueError("invalid confirmed-terminal attempt")
    digest = hashlib.sha256(
        (owner + "\0" + kind + "\0" + original_id + "\0" + str(ordinal)).encode()
    ).hexdigest()
    return "completion-confirmed-" + digest


def _no_live_owner(receipt: dict, now: float) -> bool:
    if receipt.get("_executing") is not False or receipt.get("_turn_reserved") is not False:
        return False
    if any(receipt.get(field) for field in (
        "_recovery_paused", "_recovery_suppressed", "_send_hold", "waiting",
        "recovery_claim_id", "_recovery_claim_id",
    )):
        return False
    for claim, lease in (("_claim_id", "_claim_until"),
                         ("recovery_claim_id", "recovery_lease_until"),
                         ("_recovery_claim_id", "_recovery_claim_until")):
        until = receipt.get(lease)
        if receipt.get(claim) and (type(until) not in (int, float) or until > now):
            return False
        if until is not None and (type(until) not in (int, float) or not math.isfinite(until) or until > now):
            return False
    return True


def _listing_end_flag(receipt: dict) -> bool:
    # Older internal text recovery wrote a verified per-message end but
    # omitted the redundant unfinished flag. Never override a stored value.
    # The caller still verifies the full end evidence and all live claims.
    if "upstream_unfinished" in receipt:
        return receipt["upstream_unfinished"] is False
    return bool(receipt.get("_source") == "internal:listing"
                and receipt.get("_route") == "chat" and receipt.get("_operation") == "text"
                and not receipt.get("_public_session_ref")
                and isinstance(receipt.get("_product_work"), dict)
                and receipt["_product_work"].get("product_ref") and receipt["_product_work"].get("step_ref")
                and receipt.get("_product_work_key")
                and receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                and receipt.get("upstream_outcome") == "unknown"
                and receipt.get("recovery_requires_new_conversation") is False
                and all(isinstance(receipt.get(key), str) and receipt[key].strip() for key in (
                    "client_conversation_id", "provider_binding_id", "provider_account_identity")))


def saved_text_terminal_kind(receipt: dict, now: float, *, saved_successor: bool = False) -> str | None:
    """Positive exact-turn terminal without usable text; never infer from age."""
    if (not isinstance(receipt, dict) or not _no_live_owner(receipt, now)
            or receipt.get("_route", "chat") != "chat"
            or receipt.get("_operation", "text") != "text"
            or receipt.get("_forward_protocol") or receipt.get("_submission_started") is not True
            or not _listing_end_flag(receipt)
            or receipt.get("_upstream_terminal") is not True
            or receipt.get("content") or receipt.get("result")
            or receipt.get("upstream_outcome") == "completed"):
        return None
    evidence = receipt.get("_turn_end_evidence")
    if (not isinstance(evidence, dict)
            or set(evidence) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
            or any(not isinstance(evidence.get(key), str) or not evidence[key]
                   for key in ("conversation_id", "request_message_id", "final_message_id"))
            or evidence["conversation_id"] != receipt.get("conversation_id")
            or evidence["request_message_id"] != receipt.get("request_message_id")
            or evidence["final_message_id"] == evidence["request_message_id"]
            or type(evidence["observed_at"]) not in (int, float)
            or not math.isfinite(evidence["observed_at"])
            or not 0 < evidence["observed_at"] <= now):
        return None
    if (receipt.get("status") == "unknown"
            and receipt.get("recovery_reason") == "REQUEST_RESULT_TERMINAL_EMPTY"):
        return "terminal_empty"
    # A later unsuccessful conversation read records its own diagnostics and
    # can clear recovery_reason. Only an already saved successor may use the
    # two original per-message proofs. This cannot authorize a new retry.
    if (not saved_successor or receipt.get("status") != "unknown"
            or receipt.get("_source") != "internal:listing" or receipt.get("_public_session_ref")
            or not receipt.get("_product_work_key") or not isinstance(receipt.get("_product_work"), dict)
            or receipt.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or receipt.get("upstream_outcome") != "unknown" or receipt.get("upstream_unfinished") is not False
            or receipt.get("recovery_reason") is not None or receipt.get("recovery_requires_new_conversation") is not False
            or receipt.get("recovery_phase") != "conversation_detail"
            or receipt.get("recovery_error_code") != "RECOVERY_READ_FAILED"):
        return None
    from services.receipt_inputs import safe_empty_reply_evidence
    empty = safe_empty_reply_evidence(receipt.get("_empty_reply_evidence"), receipt)
    if (empty and empty["observed_at"] <= now
            and empty["final_message_id"] == evidence["final_message_id"]):
        return "terminal_empty"
    return None


def _saved_late_original(kind: str, receipt: dict, now: float) -> bool:
    if (not _no_live_owner(receipt, now) or receipt.get("_submission_started") is not True
            or receipt.get("upstream_unfinished") is not False):
        return False
    if kind == "text":
        return bool(receipt.get("status") == "succeeded"
                    and receipt.get("upstream_outcome") == "completed"
                    and isinstance(receipt.get("content"), str)
                    and receipt["content"].strip())
    return bool(kind == "image" and receipt.get("status") == "success"
                and receipt.get("upstream_outcome") == "generated"
                and receipt.get("data")
                and (receipt.get("result_file_ids") or receipt.get("result_sediment_ids")))


def text_body(store, db, owner: str, root_id: str, root_hash: str,
              ordinal: int, now: float, *, max_extra_requests: int,
              require_active: bool = True, allow_late_root_success: bool = False,
              saved_successor: bool = False) -> dict:
    """Rebuild the same frozen listing input under the current parent turn."""
    from services.conversation_binding_service import ConversationBindingError
    from services.product_work import admission_control
    from services.text_task_service import TextTaskService

    def reject():
        raise ConversationBindingError("confirmed terminal stage changed",
                                       code="CHAT_CONFIRMED_TERMINAL_INVALID")

    if type(max_extra_requests) is not int or max_extra_requests not in (1, 2) or not 1 <= ordinal <= max_extra_requests:
        reject()
    root_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                          (owner, root_id)).fetchone()
    if not root_row or root_row[0] != root_hash:
        reject()
    root = json.loads(root_row[1])
    product = root.get("_product_work")
    parent = store.runtime(db, root.get("_product_work_key", ""))
    parent_state_allowed = bool(isinstance(parent, dict) and (
        parent.get("state") == "active" and admission_control(parent).get("state") == "active"
        if require_active else parent.get("state") in {"active", "closing", "closed"}
        or saved_successor and parent.get("state") == parent.get("outcome") == "completed"))
    if (root.get("request_id") != root_id or root.get("_source") != "internal:listing"
            or root.get("_route", "chat") != "chat" or root.get("_operation", "text") != "text"
            or root.get("_forward_protocol") or root.get("_public_session_ref")
            or root.get("_completion") or root.get("_completion_of")
            or root.get("_supersedes_request_id")
            or not (saved_text_terminal_kind(root, now, saved_successor=saved_successor) or allow_late_root_success
                    and _saved_late_original("text", root, now))
            or not isinstance(product, dict) or not isinstance(parent, dict)
            or parent.get("owner") != owner or parent.get("source") != root["_source"]
            or not parent_state_allowed
            or parent.get("product_ref") != product.get("product_ref")
            or not any(member.get("kind") == "text" and member.get("owner") == owner
                       and member.get("request_id") == root_id
                       and member.get("step_ref") == product.get("step_ref")
                       for member in parent.get("members", []))):
        reject()
    try:
        retained = store.load_input(root["_input_ref"])
        if (TextTaskService._submission_identity(owner, retained) != (root_id, root_hash)
                or retained.get("product_work") != product
                or any(retained.get(key) for key in (
                    "supersedes_request_id", FIELD, "_public_session_ref", "_forward"))):
            reject()
    except (OSError, ValueError, TypeError, KeyError):
        reject()
    physical = ("provider_binding_id", "provider_account_identity",
                "conversation_id", "parent_message_id")
    if all(key not in retained for key in physical):
        # A first turn freezes its business input before a physical Chat
        # binding exists.  Only its exact, later-bound receipt can supply the
        # three stable physical fields; the child parent comes from the
        # positively ended original turn below.
        if (root.get("binding_status") != "bound"
                or any(not isinstance(root.get(key), str) or not root[key] for key in (
                    "provider_binding_id", "provider_account_identity",
                    "conversation_id", "request_message_id"))
                or root.get("client_conversation_id") != retained.get("client_conversation_id")
                or root.get("model") != retained.get("model")
                or root.get("_requested_account_identity") not in (
                    None, root.get("provider_account_identity"))):
            reject()
        bound_fields = {key: root[key] for key in physical[:3]}
    elif all(key in retained for key in physical):
        bound_fields = {}
    else:
        reject()
    preceding = root
    preceding_id, preceding_hash = root_id, root_hash
    for index in range(1, ordinal):
        child_id = attempt_id(owner, "text", root_id, index)
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, child_id)).fetchone()
        if not row:
            reject()
        child = json.loads(row[1])
        marker = child.get(FIELD)
        if (not isinstance(marker, dict) or marker != {
                "root_request_id": root_id, "root_input_hash": root_hash,
                "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
                "ordinal": index, "max_extra_requests": max_extra_requests}
                or child.get("_supersedes_request_id") != preceding_id
                or child.get("_product_work_key") != root["_product_work_key"]
                or child.get("_product_work") != product
                or child.get("_source") != root["_source"]):
            reject()
        preceding, preceding_id, preceding_hash = child, child_id, row[0]
    if (not (saved_text_terminal_kind(preceding, now, saved_successor=saved_successor) or allow_late_root_success
             and preceding_id == root_id and _saved_late_original("text", root, now))
            or any(not preceding.get(key) or preceding.get(key) != root.get(key)
                   for key in ("provider_binding_id", "provider_account_identity",
                               "client_conversation_id", "conversation_id", "model"))):
        reject()
    child_id = attempt_id(owner, "text", root_id, ordinal)
    # This proof also runs inside image send admission. Match the same
    # supersedes field on the existing projection without parsing unrelated bodies.
    existing = store.text_successors(db, owner, preceding_id).fetchmany(2)
    if existing and existing != [(child_id,)]:
        reject()
    marker = {"root_request_id": root_id, "root_input_hash": root_hash,
              "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
              "ordinal": ordinal, "max_extra_requests": max_extra_requests}
    return {**retained, **bound_fields, "client_request_id": child_id,
            "parent_message_id": preceding["_turn_end_evidence"]["final_message_id"],
            "supersedes_request_id": preceding_id, FIELD: marker}


def validate_text_receipt(store, db, owner: str, receipt: dict, now: float) -> dict:
    """Validate the frozen child at registration and again at the send edge."""
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService

    def reject():
        raise ConversationBindingError("confirmed terminal chain changed",
                                       code="CHAT_CONFIRMED_TERMINAL_INVALID")

    marker = receipt.get(FIELD)
    if (not isinstance(marker, dict) or set(marker) != {
            "root_request_id", "root_input_hash", "previous_request_id",
            "previous_input_hash", "ordinal", "max_extra_requests"}):
        reject()
    expected = text_body(store, db, owner, marker["root_request_id"],
                         marker["root_input_hash"], marker["ordinal"], now,
                         max_extra_requests=marker["max_extra_requests"])
    if (expected.get(FIELD) != marker
            or receipt.get("request_id") != expected["client_request_id"]
            or receipt.get("_supersedes_request_id") != marker["previous_request_id"]
            or receipt.get("_supersedes_input_hash") != marker["previous_input_hash"]
            or receipt.get("_submission_parent_message_id") != expected["parent_message_id"]
            or receipt.get("_source") not in (None, "internal:listing")):
        reject()
    body = receipt.get("_confirmed_terminal_body")
    if body is None:
        try:
            body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            reject()
    if (body != expected
            or TextTaskService._submission_identity(owner, body)[0] != receipt["request_id"]):
        reject()
    predecessor = store.read_receipt(db, "text", owner, marker["previous_request_id"])
    if (not predecessor or any(receipt.get(key) != predecessor.get(key)
                               for key in ("provider_binding_id", "provider_account_identity",
                                           "client_conversation_id", "conversation_id", "model"))
            or receipt.get("parent_message_id") not in (None, expected["parent_message_id"])
            or receipt.get("_product_work_key") not in (None, predecessor.get("_product_work_key"))
            or receipt.get("_product_work") not in (None, predecessor.get("_product_work"))):
        reject()
    return predecessor


def blocked_text_successor(store, db, owner, previous, fresh, now):
    """Find only the existing child refused by the old missing-node guard.

    Called under the scheduled reader's transaction. The upstream user node
    was *required* for this kind of continuation, so the old guard stopped
    before its first send. Never infer an unsent request from age or failure.
    """
    from services.conversation_binding_service import ConversationBindingError
    from services.product_work import admission_control, current_product_session
    from services.task_store import original_send_uncertain
    from services.text_task_service import TextTaskService

    ended = fresh.get("_turn_end_evidence")
    empty = fresh.get("_empty_reply_evidence")
    if (not saved_text_terminal_kind(previous, now)
            or not previous.get("request_id") or previous.get("recovery_requires_new_conversation")
            or previous.get("_superseded_by_request_id") or previous.get("_product_unsent_cancelled")
            or not isinstance(ended, dict) or not isinstance(empty, dict)
            or ended != previous["_turn_end_evidence"] or empty != previous.get("_empty_reply_evidence")
            or empty.get("observed_at", now + 1) > now
            or any(ended[k] != empty.get(k) for k in ("conversation_id", "request_message_id", "final_message_id"))
            or empty.get("retry_parent_message_id") != ended["final_message_id"]):
        return None
    marker = previous.get(FIELD)
    if marker is None:
        root_id, ordinal = previous["request_id"], 1
    elif isinstance(marker, dict) and marker.get("ordinal") == 1 and marker.get("max_extra_requests") == 2:
        root_id, ordinal = marker.get("root_request_id"), 2
    else:
        return None
    if not isinstance(root_id, str) or not root_id:
        return None
    child_id = attempt_id(owner, "text", root_id, ordinal)
    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                     (owner, child_id)).fetchone()
    if not row:
        return None
    try:
        child = json.loads(row[1])
        if (not isinstance(child, dict) or child.get("status") != "failed"
                or child.get("error_code") != "CHAT_SUPERSEDE_ORIGINAL_FOUND"
                or child.get("upstream_outcome") != "not_sent"
                or child.get("_submission_started") is not False or child.get("_claim_id") is not None
                or child.get("_source") != "internal:listing" or child.get("_route") != "chat"
                or child.get("_operation") != "text" or child.get("request_id") != child_id
                or not child.get("request_message_id")
                or child.get("request_message_id") == previous["request_message_id"]
                or any(child.get(k) for k in ("_public_session_ref", "_product_unsent_cancelled",
                    "_superseded_by_request_id", "_completion", "_completion_of", "_forward_protocol",
                    "_missing_successor_resume", "_confirmed_terminal_body", "_paused"))
                or not _no_live_owner(child, now) or original_send_uncertain("text", child)
                or [e["stage"] for e in child["_execution_timeline"]] != ["accepted", "execution_claimed"]
                or child.get("_product_work_key") != previous["_product_work_key"]
                or child.get("_product_work") != previous["_product_work"]):
            return None
        parent = store.runtime(db, previous["_product_work_key"])
        members = parent.get("members") if isinstance(parent, dict) else None
        if (not isinstance(members, list) or not members or not isinstance(members[-1], dict)
                or any(members[-1].get(k) != v for k, v in {
                    "owner": owner, "kind": "text", "request_id": child_id,
                    "step_ref": previous["_product_work"]["step_ref"]}.items())
                or parent.get("slot_held") is not True or admission_control(parent)["slot_held"] is not True
                or not current_product_session(parent, child)):
            return None
        body = store.load_input(child["_input_ref"])
        if (TextTaskService._submission_identity(owner, body) != (child_id, row[0])
                or validate_text_receipt(store, db, owner,
                    {**child, "_confirmed_terminal_body": body}, now) != previous):
            return None
        return child
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError, AttributeError):
        # A retired input or changed chain must not discard the original read.
        return None


def saved_image_terminal_kind(receipt: dict, now: float) -> str | None:
    """The local half of the image proof; a fresh exact-chat read is also required."""
    from services.generation_completion import read_only_original_completion

    if (not isinstance(receipt, dict) or not _no_live_owner(receipt, now)
            or receipt.get("status") != "error"
            or str(receipt.get("error_code") or "").lower() not in {
                "content_policy_violation", "no_image_generated"}
            or receipt.get("_submission_started") is not True
            or receipt.get("upstream_unfinished") is not False
            or receipt.get("upstream_outcome") == "generated"
            or receipt.get("binding_status") != "bound"
            or receipt.get("recovery_phase") == "download_image_result"
            or any(receipt.get(key) for key in (
                "data", "result_file_ids", "result_sediment_ids",
                "_pending_image_result_ids", "_pending_image_output",
                "adopted_source_request_message_id", "adopted_source_image_message_id",
            )) or receipt.get("_completion") and not read_only_original_completion(receipt["_completion"])):
        return None
    return "terminal_no_image"


def saved_image_bounded_kind(receipt: dict, now: float) -> str | None:
    """One completed exact-result read with no image or active upstream task.

    This is a local continuation decision. The original upstream outcome stays
    UNKNOWN; neither an age threshold nor an HTTP 404 is a terminal result.
    """
    from services.generation_completion import read_only_original_completion, retry_evidence

    if not isinstance(receipt, dict):
        return None
    failure = receipt.get("last_recovery_failure") or {}
    if (not _no_live_owner(receipt, now)
            or receipt.get("status") != "error"
            or receipt.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or receipt.get("upstream_outcome") != "unknown"
            or receipt.get("upstream_unfinished") is not True
            or receipt.get("_submission_started") is not True
            or receipt.get("recovery_phase") != "read_image_request"
            or not isinstance(failure, dict)
            or failure.get("phase") != "read_image_request"
            or failure.get("type") != "UnrecoverableRead"
            or type(failure.get("at")) not in (int, float)
            or not 0 < failure["at"] <= now
            or receipt.get("_attempt_reason") != "ORIGINAL_IMAGE_NO_FINAL"
            or type(receipt.get("_attempt_finished_at")) not in (int, float)
            or receipt["_attempt_finished_at"] < failure["at"]
            or any(receipt.get(key) for key in (
                "data", "result_file_ids", "result_sediment_ids",
                "_pending_image_result_ids", "_pending_image_output"))
            or receipt.get("_completion") and not read_only_original_completion(receipt["_completion"])):
        return None
    if receipt.get("recovery_requires_new_conversation") is True:
        return "new_session"
    if receipt.get("recovery_requires_new_conversation") is False and retry_evidence(receipt):
        return "same_session"
    return "unavailable"


def image_body(store, db, owner: str, root_id: str, root_hash: str,
               ordinal: int, now: float, *, max_extra_requests: int,
               fresh_proof: dict, require_active: bool = True,
               allow_late_root_success: bool = False,
               proof_kind: str = "terminal_no_image",
               late_conversation_mode: str | None = None) -> dict:
    """Rebuild a fixed image child from the original input and a fresh chat tail."""
    from services.image_task_service import _request_hash
    from services.product_work import admission_control
    from services.work_lifecycle import WorkLifecycleError

    def reject():
        raise WorkLifecycleError("COMPLETION_CONFIRMED_IMAGE_INVALID", 409)

    if (type(max_extra_requests) is not int or max_extra_requests not in (1, 2)
            or type(ordinal) is not int or not 1 <= ordinal <= max_extra_requests
            or not isinstance(fresh_proof, dict)):
        reject()
    root = store.read_receipt(db, "image", owner, root_id)
    if (not root or root.get("id") != root_id or root.get("request_hash") != root_hash
            or root.get("_source") != "internal:listing" or root.get("_completion_of")
            or root.get("_image_thread") or root.get("model") != "gpt-image-2"
            or not isinstance(root.get("_product_work"), dict)):
        reject()
    parent = store.runtime(db, root.get("_product_work_key", ""))
    product = root["_product_work"]
    if (not isinstance(parent, dict)
            or ((parent.get("state") != "active" or admission_control(parent).get("state") != "active")
                if require_active else parent.get("state") not in {"active", "closing", "closed"})
            or parent.get("owner") != owner or parent.get("source") != root["_source"]
            or parent.get("product_ref") != product.get("product_ref")
            or not any(m.get("kind") == "image" and m.get("owner") == owner
                       and m.get("request_id") == root_id and m.get("step_ref") == product.get("step_ref")
                       for m in parent.get("members", []))):
        reject()
    try:
        original = store.load_input(root["_input_ref"])
        if (_request_hash(original["mode"], original["payload"]) != root_hash
                or original["payload"].get("_product_work") != product
                or original["mode"] not in ("generate", "edit")
                or original["payload"].get("image_thread_id")
                or not isinstance(original["payload"].get("upstream_model", ""), str)
                or root.get("upstream_model", "") != original["payload"].get("upstream_model", "").strip()
                or int(original["payload"].get("n") or 1) != 1):
            reject()
    except (KeyError, OSError, ValueError, TypeError):
        reject()
    bounded = proof_kind == "bounded_no_image"
    if proof_kind not in {"terminal_no_image", "bounded_no_image"}:
        reject()
    preceding, preceding_hash, preceding_id = root, root_hash, root_id
    for index in range(1, ordinal):
        child_id = attempt_id(owner, "image", root_id, index)
        child = store.read_receipt(db, "image", owner, child_id)
        marker = (child or {}).get(FIELD)
        expected_marker = {
                "root_request_id": root_id, "root_input_hash": root_hash,
                "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
                "previous_request_message_id": preceding.get("request_message_id"),
                "ordinal": index, "max_extra_requests": max_extra_requests}
        if bounded:
            expected_marker["proof_kind"] = proof_kind
            expected_marker["conversation_mode"] = marker.get("conversation_mode") if isinstance(marker, dict) else None
            if expected_marker["conversation_mode"] not in {"same_session", "new_session"}:
                reject()
        if (not child or marker != expected_marker
                or child.get("_product_work_key") != root["_product_work_key"]
                or child.get("_product_work") != product or child.get("_source") != root["_source"]):
            reject()
        preceding, preceding_hash, preceding_id = child, child.get("request_hash"), child_id
    image_kind = (saved_image_bounded_kind if bounded else saved_image_terminal_kind)
    root_kind = image_kind(root, now)
    preceding_kind = image_kind(preceding, now)
    root_late_success = allow_late_root_success and _saved_late_original("image", root, now)
    preceding_late_success = root_late_success and preceding_id == root_id
    conversation_mode = ("new_session" if bounded and preceding_kind in {"new_session", "unavailable"}
                         else "same_session" if bounded and preceding_kind == "same_session"
                         else late_conversation_mode if bounded and preceding_late_success
                         and late_conversation_mode in {"same_session", "new_session"}
                         else "same_session" if bounded else None)
    if bounded and conversation_mode == "same_session" and not preceding_late_success:
        from services.generation_completion import retry_evidence
        cursor = retry_evidence(preceding)
        if not cursor or cursor["retry_parent_message_id"] != fresh_proof.get("parent_message_id"):
            reject()
    root_valid = (root_kind is not None or root_late_success) if bounded else (
        root_kind == "terminal_no_image" or root_late_success)
    preceding_valid = (preceding_kind in ({"new_session", "unavailable"}
        if conversation_mode == "new_session" else {"same_session"}) or preceding_late_success) if bounded else (
        preceding_kind == "terminal_no_image" or preceding_late_success)
    if (not root_valid or not preceding_valid
            or preceding.get("upstream_model", "") != root.get("upstream_model", "")
            or any(not preceding.get(k) or preceding.get(k) != root.get(k) for k in (
                "provider_binding_id", "provider_account_identity", "model"))
            or (not bounded or preceding_id == root_id) and any(
                not preceding.get(k) or preceding.get(k) != root.get(k)
                for k in ("client_conversation_id", "conversation_id"))
            or fresh_proof.get("source_task_id") != preceding_id
            or conversation_mode != "new_session" and (
                any(fresh_proof.get(k) != preceding.get(k) for k in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id"))
                or fresh_proof.get("source_request_message_id") != preceding.get("request_message_id")
                or not isinstance(fresh_proof.get("parent_message_id"), str)
                or not fresh_proof["parent_message_id"])):
        reject()
    child_id = attempt_id(owner, "image", root_id, ordinal)
    existing = [m for m in parent.get("members", []) if m.get("kind") == "image"
                and m.get("owner") == owner and m.get("step_ref") == product.get("step_ref")]
    permitted = {root_id} | {attempt_id(owner, "image", root_id, i)
                             for i in range(1, (max_extra_requests if not require_active else ordinal) + 1)}
    if any(m.get("request_id") not in permitted for m in existing):
        reject()
    marker = {"root_request_id": root_id, "root_input_hash": root_hash,
              "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
              "previous_request_message_id": preceding.get("request_message_id"),
              "ordinal": ordinal, "max_extra_requests": max_extra_requests}
    if bounded:
        marker.update(proof_kind=proof_kind, conversation_mode=conversation_mode)
    payload = copy.deepcopy(original["payload"])
    if conversation_mode == "new_session":
        if original["mode"] not in {"edit", "generate"} or any(payload.get(k) for k in (
                "image_thread_id", "edit_source_task_id", "edit_source_index")):
            reject()
        images = payload.get("images")
        if original["mode"] == "edit" and (not isinstance(images, list) or not images or any(
                not isinstance(item, tuple) or len(item) != 3 or not isinstance(item[0], bytes)
                or not item[0] for item in images)):
            reject()
        import uuid
        payload["provider_binding_id"] = root["provider_binding_id"]
        payload["provider_account_identity"] = root["provider_account_identity"]
        payload["client_conversation_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL,
            owner + "\0bounded-image\0" + root_id + "\0" + str(ordinal)))
        payload.pop("conversation_id", None)
        payload.pop("parent_message_id", None)
    else:
        payload.update({k: preceding[k] for k in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")})
        payload["parent_message_id"] = fresh_proof["parent_message_id"]
    payload[FIELD] = marker
    return {**original, "payload": payload}


def image_order_link(previous: dict, successor: dict) -> bool:
    marker = successor.get(FIELD)
    if (not isinstance(marker, dict) or type(marker.get("ordinal")) is not int
            or marker["ordinal"] not in (1, 2)
            or not isinstance(marker.get("root_request_id"), str)
            or not isinstance(previous.get("owner_id"), str)):
        return False
    mode = marker.get("conversation_mode") if marker.get("proof_kind") == "bounded_no_image" else None
    bounded_kind = saved_image_bounded_kind(previous, __import__("time").time()) if mode else None
    valid_predecessor = (bounded_kind == "same_session" if mode == "same_session"
                         else bounded_kind in {"new_session", "unavailable"} if mode == "new_session"
                         else saved_image_terminal_kind(previous, __import__("time").time()) == "terminal_no_image")
    physical_link = (successor.get("client_conversation_id") != previous.get("client_conversation_id")
                     and not successor.get("conversation_id") and not successor.get("parent_message_id")
                     if mode == "new_session" else
                     bool(successor.get("parent_message_id") and all(
                         successor.get(k) == previous.get(k) and previous.get(k)
                         for k in ("client_conversation_id", "conversation_id"))))
    if mode == "same_session":
        from services.generation_completion import retry_evidence
        cursor = retry_evidence(previous)
        physical_link = bool(cursor and physical_link
                             and successor.get("parent_message_id") == cursor["retry_parent_message_id"])
    return bool(valid_predecessor
        and marker.get("previous_request_id") == previous.get("id")
        and marker.get("previous_input_hash") == previous.get("request_hash")
        and marker.get("previous_request_message_id") == previous.get("request_message_id")
        and successor.get("id") == attempt_id(previous.get("owner_id"), "image",
            marker.get("root_request_id"), marker.get("ordinal"))
        and successor.get("mode") == previous.get("mode")
        and successor.get("model") == previous.get("model")
        and successor.get("upstream_model", "") == previous.get("upstream_model", "")
        and successor.get("request_hash")
        and physical_link
        and all(successor.get(k) == previous.get(k) and previous.get(k) for k in (
            "provider_binding_id", "provider_account_identity", "model", "_product_work_key", "_source")))


def validate_image_receipt(store, db, owner: str, receipt: dict, now: float) -> None:
    """Final persisted predecessor, body and ProductWork check before image send."""
    from services.image_task_service import _request_hash
    from services.work_lifecycle import WorkLifecycleError

    def reject():
        raise WorkLifecycleError("COMPLETION_CONFIRMED_IMAGE_INVALID", 409)

    marker = receipt.get(FIELD)
    required = {
            "root_request_id", "root_input_hash", "previous_request_id",
            "previous_input_hash", "previous_request_message_id", "ordinal", "max_extra_requests"}
    bounded = marker.get("proof_kind") == "bounded_no_image" if isinstance(marker, dict) else False
    if not isinstance(marker, dict) or set(marker) != (required | ({"proof_kind", "conversation_mode"} if bounded else set())):
        reject()
    try:
        body = store.load_input(receipt["_input_ref"])
        proof = {"source_task_id": marker["previous_request_id"],
                 "source_request_message_id": marker["previous_request_message_id"],
                 "provider_binding_id": receipt["provider_binding_id"],
                 "provider_account_identity": receipt["provider_account_identity"],
                 "client_conversation_id": receipt["client_conversation_id"],
                 "conversation_id": receipt["conversation_id"],
                 "parent_message_id": receipt["parent_message_id"]}
        expected = image_body(store, db, owner, marker["root_request_id"],
            marker["root_input_hash"], marker["ordinal"], now,
            max_extra_requests=marker["max_extra_requests"], fresh_proof=proof,
            proof_kind="bounded_no_image" if bounded else "terminal_no_image")
        if (body != expected or receipt.get("id") != attempt_id(owner, "image",
                marker["root_request_id"], marker["ordinal"])
                or receipt.get("request_hash") != _request_hash(body["mode"], body["payload"])
                or receipt.get("mode") != body["mode"]
                or receipt.get("model") != (body["payload"].get("model") or "gpt-image-2")
                or receipt.get("upstream_model") != body["payload"].get("upstream_model", "").strip()
                or receipt.get("_product_work") != expected["payload"].get("_product_work")
                or receipt.get("_source") != "internal:listing"
                or any(receipt.get(k) != expected["payload"].get(k) for k in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id"))):
            reject()
    except (KeyError, OSError, ValueError, TypeError):
        reject()


def confirmed_chain_resolution(store, db, parent: dict, members: list, now: float,
                               *, allow_bounded_exhausted: bool = False,
                               retired_text_inputs: dict | None = None) -> tuple[set[str], bool]:
    """Waive proven empty predecessors of a saved or exhausted bounded chain.

    ProductWork keeps every request as an archive member.  The predecessor's
    historical UNKNOWN/error is not rewritten; this narrowly proves why its
    result is no longer required when the exact same-step child was saved.
    """
    from services.conversation_binding_service import ConversationBindingError
    from services.image_task_service import _request_hash
    from services.text_task_service import TextTaskService
    from services.work_lifecycle import WorkLifecycleError

    by_id = {(r.get("request_id") or r.get("id")): (m, r) for m, r in members}
    waived: set[str] = set()
    exhausted = False
    for final_member, final in members:
        marker = final.get(FIELD)
        if (not isinstance(marker, dict) or type(marker.get("ordinal")) is not int
                or marker["ordinal"] not in (1, 2)
                or not isinstance(marker.get("root_request_id"), str)):
            continue
        kind, owner = final_member.get("kind"), final_member.get("owner")
        if kind not in {"text", "image"} or owner != parent.get("owner"):
            continue
        retired_text = (kind == "text" and retired_text_inputs is not None and "content" not in final
                        and final.get("_upstream_terminal") is not False)
        final_saved = (final.get("status") == "succeeded" and final.get("upstream_outcome") == "completed"
                       and (retired_text or isinstance(final.get("content"), str) and bool(final["content"].strip()))
                       if kind == "text" else final.get("status") == "success"
                       and final.get("upstream_outcome") == "generated"
                       and bool(final.get("data"))
                       and bool(final.get("result_file_ids") or final.get("result_sediment_ids")))
        max_count = marker.get("max_extra_requests")
        if type(max_count) is not int or max_count not in (1, 2) or marker["ordinal"] > max_count:
            continue
        bounded_image = kind == "image" and marker.get("proof_kind") == "bounded_no_image"
        if kind == "image" and marker.get("proof_kind") not in (None, "bounded_no_image"):
            continue
        final_kind = (saved_text_terminal_kind(final, now) if kind == "text" else
                      saved_image_bounded_kind(final, now) if bounded_image else
                      saved_image_terminal_kind(final, now))
        final_exhausted = (marker["ordinal"] == max_count and final_kind is not None
                           and (not bounded_image or allow_bounded_exhausted))
        if (final_saved and (final.get("_submission_started") is not True
                or final.get("upstream_unfinished") is not False
                or kind == "image" and final.get("binding_status") != "bound")):
            continue
        if not (final_saved or final_exhausted) or not _no_live_owner(final, now):
            continue
        root_id = marker["root_request_id"]
        root_member, root = by_id.get(root_id, (None, None))
        if (not root or root_member.get("kind") != kind
                or root_member.get("step_ref") != final_member.get("step_ref")
                or root.get("_product_work_key") != parent.get("key")
                or final.get("_product_work_key") != parent.get("key")
                or root.get("_source") != parent.get("source")):
            continue
        root_row = (db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                               (owner, root_id)).fetchone() if kind == "text" else None)
        root_hash = root_row[0] if root_row else root.get("request_hash") if kind == "image" else None
        if not isinstance(root_hash, str) or root_hash != marker.get("root_input_hash"):
            continue
        preceding, preceding_hash, preceding_id = root, root_hash, root_id
        chain = [root_id]
        valid = True
        for ordinal in range(1, marker["ordinal"] + 1):
            child_id = attempt_id(owner, kind, root_id, ordinal)
            child_member, child = by_id.get(child_id, (None, None))
            if (not child or child_member.get("kind") != kind
                    or child_member.get("step_ref") != final_member.get("step_ref")
                    or child.get("_product_work_key") != parent.get("key")
                    or child.get("_product_work") != root.get("_product_work")
                    or child.get("_source") != parent.get("source")):
                valid = False
                break
            child_marker = {"root_request_id": root_id, "root_input_hash": root_hash,
                            "previous_request_id": preceding_id,
                            "previous_input_hash": preceding_hash,
                            "ordinal": ordinal, "max_extra_requests": max_count}
            if kind == "image":
                child_marker["previous_request_message_id"] = preceding.get("request_message_id")
                if bounded_image:
                    child_marker.update(proof_kind="bounded_no_image",
                                        conversation_mode=(child.get(FIELD) or {}).get("conversation_mode"))
            if child.get(FIELD) != child_marker:
                valid = False
                break
            try:
                if not retired_text:
                    body = store.load_input(child["_input_ref"])
                if retired_text:
                    # Only the completed product's existing delivery record may
                    # replace the files checked before their atomic retirement.
                    child_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                            (owner, child_id)).fetchone()[0]
                    valid = (retired_text_inputs.get(preceding["_input_ref"]) == ["text", owner, preceding_id]
                             and retired_text_inputs.get(child["_input_ref"]) == ["text", owner, child_id]
                             and child.get("_supersedes_input_hash") == preceding_hash
                             and saved_text_terminal_kind(preceding, now, saved_successor=True) is not None
                             and TextTaskService._supersede_order_link(preceding, child)
                             and store.text_successors(db, owner, preceding_id).fetchmany(2) == [(child_id,)])
                elif kind == "text":
                    expected = text_body(store, db, owner, root_id, root_hash, ordinal, now,
                        max_extra_requests=max_count, require_active=False, saved_successor=final_saved)
                    child_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                        (owner, child_id)).fetchone()[0]
                    valid = (body == expected
                        and TextTaskService._submission_identity(owner, body) == (child_id, child_hash))
                else:
                    proof = {"source_task_id": preceding_id}
                    if child_marker.get("conversation_mode") != "new_session":
                        proof.update(source_request_message_id=preceding.get("request_message_id"),
                                     provider_binding_id=child.get("provider_binding_id"),
                                     provider_account_identity=child.get("provider_account_identity"),
                                     client_conversation_id=child.get("client_conversation_id"),
                                     conversation_id=child.get("conversation_id"),
                                     parent_message_id=body["payload"].get("parent_message_id"))
                    expected = image_body(store, db, owner, root_id, root_hash, ordinal, now,
                        max_extra_requests=max_count, fresh_proof=proof, require_active=False,
                        proof_kind="bounded_no_image" if bounded_image else "terminal_no_image")
                    child_hash = child.get("request_hash")
                    valid = (body == expected
                        and _request_hash(body["mode"], body["payload"]) == child_hash
                        and child.get("upstream_model") == body["payload"].get("upstream_model", "").strip())
            except (ConversationBindingError, WorkLifecycleError, OSError,
                    KeyError, TypeError, ValueError, IndexError):
                valid = False
            if not valid:
                break
            preceding, preceding_hash, preceding_id = child, child_hash, child_id
            chain.append(child_id)
        if valid and chain[-1] == (final.get("request_id") or final.get("id")):
            waived.update(chain if final_exhausted else chain[:-1])
            exhausted = exhausted or bool(final_exhausted)
    return waived, exhausted


def completed_chain_waivers(store, db, parent: dict, members: list, now: float) -> set[str]:
    return confirmed_chain_resolution(store, db, parent, members, now,
        allow_bounded_exhausted=parent.get("outcome") == "failed")[0] | late_original_waivers(
        store, db, parent, members, now)[0]


def _retired_unsent_child(receipt: dict, now: float) -> bool:
    return bool(_no_live_owner(receipt, now)
        and receipt.get("status") in {"failed", "error", "cancelled"}
        and receipt.get("upstream_outcome") in {"not_sent", "not_submitted"}
        and receipt.get("upstream_unfinished") in {None, False}
        and receipt.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
        and receipt.get("_submission_started") is False
        and receipt.get("upstream_submission_started") in {None, False}
        and receipt.get("_last_sent_sequence") is None
        and receipt.get("send_count", 0) == 0
        and not receipt.get("content") and not receipt.get("result")
        and not receipt.get("data") and not receipt.get("result_file_ids"))


def late_original_waivers(store, db, parent: dict, members: list, now: float) -> tuple[set[str], set[str]]:
    """Retire only verified children after the original saved a late result.

    The second set identifies unsent children that must not become the archive
    target merely because their registration sequence is newer.
    """
    from services.conversation_binding_service import ConversationBindingError
    from services.image_task_service import _request_hash
    from services.text_task_service import TextTaskService
    from services.work_lifecycle import WorkLifecycleError

    by_id = {(r.get("request_id") or r.get("id")): (m, r) for m, r in members}
    waived, unsent = set(), set()
    for root_member, root in members:
        kind, owner = root_member.get("kind"), root_member.get("owner")
        if (kind not in {"text", "image"} or owner != parent.get("owner")
                or root.get(FIELD) or not _saved_late_original(kind, root, now)
                or root.get("_product_work_key") != parent.get("key")
                or root.get("_source") != parent.get("source")):
            continue
        root_id = root.get("request_id") or root.get("id")
        root_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                              (owner, root_id)).fetchone() if kind == "text" else None
        root_hash = root_row[0] if root_row else root.get("request_hash") if kind == "image" else None
        if not isinstance(root_hash, str):
            continue
        first_id = attempt_id(owner, kind, root_id, 1)
        first = by_id.get(first_id)
        if not first:
            continue
        first_marker = first[1].get(FIELD)
        max_count = first_marker.get("max_extra_requests") if isinstance(first_marker, dict) else None
        if max_count not in (1, 2) or type(max_count) is not int:
            continue
        chain_waived, chain_unsent = set(), set()
        previous_id, previous_hash, previous = root_id, root_hash, root
        for ordinal in range(1, max_count + 1):
            child_id = attempt_id(owner, kind, root_id, ordinal)
            child_pair = by_id.get(child_id)
            if not child_pair:
                break
            child_member, child = child_pair
            expected_marker = {"root_request_id": root_id, "root_input_hash": root_hash,
                               "previous_request_id": previous_id,
                               "previous_input_hash": previous_hash,
                               "ordinal": ordinal, "max_extra_requests": max_count}
            if kind == "image":
                expected_marker["previous_request_message_id"] = previous.get("request_message_id")
                marker = child.get(FIELD)
                if isinstance(marker, dict) and marker.get("proof_kind") == "bounded_no_image":
                    expected_marker["proof_kind"] = "bounded_no_image"
                    expected_marker["conversation_mode"] = marker.get("conversation_mode")
                    if expected_marker["conversation_mode"] not in {"same_session", "new_session"}:
                        break
            if (child_member.get("kind") != kind
                    or child_member.get("owner") != owner
                    or child_member.get("step_ref") != root_member.get("step_ref")
                    or child.get(FIELD) != expected_marker
                    or child.get("_product_work_key") != parent.get("key")
                    or child.get("_product_work") != root.get("_product_work")
                    or child.get("_source") != root.get("_source")):
                break
            try:
                body = store.load_input(child["_input_ref"])
                if kind == "text":
                    expected = text_body(store, db, owner, root_id, root_hash, ordinal, now,
                        max_extra_requests=max_count, require_active=False,
                        allow_late_root_success=True)
                    row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                     (owner, child_id)).fetchone()
                    valid = bool(row and body == expected and
                        TextTaskService._submission_identity(owner, body) == (child_id, row[0]))
                    child_hash = row[0] if row else None
                else:
                    marker = child[FIELD]
                    proof = {"source_task_id": marker["previous_request_id"],
                             "source_request_message_id": marker["previous_request_message_id"],
                             "provider_binding_id": child["provider_binding_id"],
                             "provider_account_identity": child["provider_account_identity"],
                             "client_conversation_id": child["client_conversation_id"],
                             "conversation_id": child["conversation_id"],
                             "parent_message_id": child["parent_message_id"]}
                    expected = image_body(store, db, owner, root_id, root_hash, ordinal, now,
                        max_extra_requests=max_count, fresh_proof=proof,
                        require_active=False, allow_late_root_success=True,
                        proof_kind=expected_marker.get("proof_kind", "terminal_no_image"),
                        late_conversation_mode=expected_marker.get("conversation_mode"))
                    valid = body == expected and _request_hash(body["mode"], body["payload"]) == child.get("request_hash")
                    child_hash = child.get("request_hash")
            except (ConversationBindingError, WorkLifecycleError, KeyError, OSError,
                    TypeError, ValueError, IndexError):
                valid = False
            if not valid:
                break
            if _retired_unsent_child(child, now):
                chain_waived.add(child_id)
                chain_unsent.add(child_id)
            elif (saved_text_terminal_kind(child, now) if kind == "text"
                  else saved_image_bounded_kind(child, now) if expected_marker.get("proof_kind") == "bounded_no_image"
                  else saved_image_terminal_kind(child, now)):
                chain_waived.add(child_id)
            else:
                break
            previous_id, previous_hash, previous = child_id, child_hash, child
        waived.update(chain_waived)
        unsent.update(chain_unsent)
    return waived, unsent
