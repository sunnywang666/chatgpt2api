"""Strict local evidence for a bounded, explicitly authorized successor.

This module only classifies saved receipts.  It neither reads the upstream
conversation nor grants a send.  A caller must repeat the check under the
registration and final send transactions.
"""

from __future__ import annotations

import hashlib
import json
import math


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


def saved_text_terminal_kind(receipt: dict, now: float) -> str | None:
    """Positive exact-turn terminal without usable text; never infer from age."""
    if (not isinstance(receipt, dict) or not _no_live_owner(receipt, now)
            or receipt.get("_route", "chat") != "chat"
            or receipt.get("_operation", "text") != "text"
            or receipt.get("_forward_protocol") or receipt.get("_submission_started") is not True
            or receipt.get("upstream_unfinished") is not False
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
    return None


def text_body(store, db, owner: str, root_id: str, root_hash: str,
              ordinal: int, now: float, *, max_extra_requests: int) -> dict:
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
    if (root.get("request_id") != root_id or root.get("_source") != "internal:listing"
            or root.get("_route", "chat") != "chat" or root.get("_operation", "text") != "text"
            or root.get("_forward_protocol") or root.get("_public_session_ref")
            or root.get("_completion") or root.get("_completion_of")
            or root.get("_supersedes_request_id")
            or not saved_text_terminal_kind(root, now)
            or not isinstance(product, dict) or not isinstance(parent, dict)
            or parent.get("owner") != owner or parent.get("source") != root["_source"]
            or parent.get("state") != "active" or admission_control(parent).get("state") != "active"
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
    if (not saved_text_terminal_kind(preceding, now)
            or any(not preceding.get(key) or preceding.get(key) != root.get(key)
                   for key in ("provider_binding_id", "provider_account_identity",
                               "client_conversation_id", "conversation_id", "model"))):
        reject()
    child_id = attempt_id(owner, "text", root_id, ordinal)
    existing = db.execute("SELECT id FROM requests WHERE owner=? AND "
                          "json_extract(receipt,'$._supersedes_request_id')=?",
                          (owner, preceding_id)).fetchall()
    if existing and existing != [(child_id,)]:
        reject()
    marker = {"root_request_id": root_id, "root_input_hash": root_hash,
              "previous_request_id": preceding_id, "previous_input_hash": preceding_hash,
              "ordinal": ordinal, "max_extra_requests": max_extra_requests}
    return {**retained, "client_request_id": child_id,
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
