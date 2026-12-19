"""Recognise a local Chat preparation allocation without moving a bound session."""
from collections import Counter
import hashlib

from services import product_work
from services.task_store import original_send_uncertain, recovery_lease_available, scheduling_time


def refused_before_send(owner, request_id, row, now):
    if (row.get("status") != "queued" or row.get("_source") != "internal:listing"
            or not isinstance(request_id, str) or not 0 < len(request_id) <= 200 or request_id.strip() != request_id
            or not isinstance(owner, str) or not owner
            or not row.get("provider_account_identity") or not row.get("_product_work_key")
            or row.get("_route") != "chat" or row.get("_operation") != "text"
            or row.get("request_id") != request_id or row.get("_expected_sends") != 1
            or row.get("upstream_outcome") != "not_sent" or row.get("upstream_unfinished") is not False
            or row.get("_submission_started") is not False or row.get("_claim_id") is not None
            or row.get("_executing") is not False or row.get("_turn_reserved") is not False
            or not recovery_lease_available(row, now) or original_send_uncertain("text", row)):
        return False
    from services.text_task_service import TextTaskService
    if any(row.get(key) for key in (*TextTaskService._RECONCILE_LINK_FIELDS,
            "_requested_account_ref", "_requested_account_identity", "conversation_id", "parent_message_id",
            "request_parent_message_id", "_public_session_ref", "_forward_protocol", "_editable_task_id",
            "_retry_unsent_of", "_send_hold", "_recovery_paused", "_recovery_suppressed", "_completion",
            "_work_key", "_temporary_firstsend_model_trial", "_temporary_chat_second_slot",
            "recovery_claim_id", "error_code")) or any(k.startswith((
                "_codex", "_advanced_session", "_gallery_recognition", "_retry_cursor", "_derived_input",
                "_product_unsent_cancelled", "_submission_parent_message_id")) for k in row):
        return False
    ready = scheduling_time(row.get("_ready_at"))
    until = scheduling_time(row.get("_claim_until"))
    if ready is None or ready > now or until is None or until > now:
        return False
    return refused_claim_history(owner, request_id, row)


def refused_claim_history(owner, request_id, row):
    # Expiry alone is insufficient. Older receipts omit the capacity reason.
    # Require the complete history from acceptance, with every claim refused.
    events = row.get("_execution_timeline", [])
    if (not isinstance(events, list) or len(events) < 3 or len(events) % 2 != 1
            or not all(isinstance(e, dict) and isinstance(e.get("stage"), str) for e in events)
            or events[0]["stage"] != "accepted"):
        return False
    ref = hashlib.sha256((owner + ":" + request_id).encode()).hexdigest()[:24]
    return all(claim["stage"] == "execution_claimed" and failure["stage"] == "pre_submit_failure"
               and failure.get("phase") == "before_submit" and failure.get("request_ref") == ref
               and failure.get("error_type") == "AdmissionLost"
               and failure.get("reason") in (None, "chat_capacity_changed", "account_unavailable")
               for claim, failure in zip(events[1::2], events[2::2]))


def _original_input(store, owner, request_id, row):
    from services.text_task_service import TextTaskService

    try:
        body = store.load_input(row["_input_ref"])
        # The native endpoint historically serialised absent physical fields as null.
        if (not isinstance(body, dict) or set(body) - {
                "client_request_id", "client_conversation_id", "model", "image_model", "messages",
                "thinking_effort", "product_work", "provider_binding_id", "provider_account_identity",
                "conversation_id", "parent_message_id", "supersedes_request_id"}
                or any(body.get(k) is not None for k in ("provider_binding_id", "provider_account_identity",
                       "conversation_id", "parent_message_id", "supersedes_request_id"))
                or body.get("client_request_id") != request_id
                or body.get("client_conversation_id") != row["client_conversation_id"]
                or body.get("model") != row["model"] or body.get("product_work") != row["_product_work"]
                or not isinstance(body.get("messages"), list) or not body["messages"]):
            return False
        return TextTaskService._submission_identity(owner, body)[1]
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return False


def inspect_preparations(store, candidates, start):
    """Read a rotating, bounded slice of immutable envelopes outside all writer locks."""
    if not candidates:
        return {}, 0
    proofs = {}
    count = min(8, len(candidates))
    for offset in range(count):
        owner, rid, row = candidates[(start + offset) % len(candidates)]
        digest = _original_input(store, owner, rid, row)
        if digest:
            proofs[(owner, rid)] = (row, digest)
    return proofs, (start + count) % len(candidates)


def provisional_allocations(db, receipts, parents, accounts, now, account_key, proofs):
    """Recheck original identity, durable hash, claims and ownership inside the claim transaction."""
    if not proofs:
        return set()
    candidates = [(owner, rid, r) for kind, owner, rid, r in receipts
                  if kind == "text" and (owner, rid) in proofs and refused_before_send(owner, rid, r, now)]
    if not candidates:
        return set()
    # Use the existing all-status projection, including completed text and image
    # turns. Neither a missing parent member nor an unrelated owner can free a cursor.
    sessions = Counter(r.get("client_conversation_id") for _, _, _, r in receipts
                       if isinstance(r.get("client_conversation_id"), str))
    products = Counter(r.get("_product_work_key") for _, _, _, r in receipts
                       if isinstance(r.get("_product_work_key"), str))
    provisional = set()
    for owner, rid, row in candidates:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in (
                "_product_work_key", "model", "client_conversation_id", "request_message_id",
                "provider_account_identity", "provider_binding_id", "_input_ref")):
            continue
        before, digest = proofs[(owner, rid)]
        if any(before.get(k) != row.get(k) for k in (
                "_input_ref", "client_conversation_id", "model", "_product_work", "_sequence",
                "provider_account_identity", "provider_binding_id", "request_message_id", "_execution_timeline")):
            continue
        key = row["_product_work_key"]
        work, parent = row.get("_product_work"), parents.get(key)
        if (not isinstance(work, dict) or not isinstance(parent, dict)
                or not all(isinstance(work.get(k), str) and work[k] for k in ("product_ref", "step_ref"))
                or products[key] != 1 or sessions[row["client_conversation_id"]] != 1
                or key != product_work._key(row["_source"], owner, work["product_ref"])
                or parent.get("key") != key or parent.get("owner") != owner
                or parent.get("source") != row["_source"] or parent.get("product_ref") != work["product_ref"]
                or parent.get("state") != "active" or parent.get("active_session") is not None
                or parent.get("results_saved") is not False or parent.get("archive_keys") != []
                or product_work.admission_control(parent)["state"] != "active"
                or not product_work.admission_slot_held(parent)
                or parent.get("members") != [{"kind": "text", "owner": owner, "request_id": rid,
                                              "step_ref": work["step_ref"]}]
                or work != product_work._metadata(parent, work["step_ref"])):
            continue
        matches = [a for a in accounts if a.get("provider_account_identity") == row["provider_account_identity"]]
        if len(matches) != 1 or account_key(matches[0]) != row.get("_account_resource"):
            continue
        bindings = matches[0].get("conversation_binding_ids") or []
        if not isinstance(bindings, list):
            continue
        allocation = matches[0].get("conversation_binding_id") or (bindings[0] if bindings else None)
        if allocation != row["provider_binding_id"]:
            continue
        stored = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
        if stored and stored[0] == digest:
            provisional.add((owner, rid))
    return provisional
