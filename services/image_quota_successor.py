"""Proof helpers for explicit image-quota failover and verified continuations.

This is deliberately not a scheduler: it only recognizes the durable receipt
relationship created by ``GenerationCompletionService``.  In particular, an
ordinary ``NO_IMAGE_GENERATED`` response, an UNKNOWN result, or a caller-made
child is never a failover candidate.
"""
from __future__ import annotations

import copy
import math
import time


FAILURE_REASON = "image_generation_quota_exhausted"
PROTOCOL = "image-quota-failover-v1"


def _id(receipt):
    return (receipt or {}).get("request_id") or (receipt or {}).get("id")


def eligible_original(receipt):
    """Return whether this is the exact, already-observed quota terminal."""
    from services.product_work import _claims
    return bool(
        isinstance(receipt, dict)
        and not _claims(receipt)
        and receipt.get("recovery_phase") != "download_image_result"
        and receipt.get("status") == "error"
        and receipt.get("error_code") == "NO_IMAGE_GENERATED"
        and receipt.get("upstream_outcome") == "failed"
        and receipt.get("upstream_unfinished") is False
        and receipt.get("_authoritative_failure_reason") == FAILURE_REASON
        and receipt.get("_submission_started") is True
        and not any(receipt.get(key) for key in (
            "data", "result_file_ids", "result_sediment_ids", "_pending_image_result_ids",
            "_pending_image_output", "recovery_claim_id", "_recovery_claim_id",
            "_executing", "_turn_reserved", "_recovery_paused", "_recovery_suppressed",
        ))
        and all(isinstance(receipt.get(key), str) and receipt[key] for key in (
            "provider_binding_id", "provider_account_identity",
            "client_conversation_id", "conversation_id", "_product_work_key",
        ))
    )


def attempt_authority(row):
    return {key: row.get(key) or None for key in (
        "provider_binding_id", "provider_account_identity", "client_conversation_id",
        "conversation_id", "parent_message_id")}


def exhaustion(row, now):
    """One proved refusal, not an empty, uncertain or merely slow result."""
    if (not eligible_original(row)
            or not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now) or now <= 0
            or not _id(row) or not row.get("request_hash")):
        raise ValueError("not a confirmed quota refusal")
    return {"attempt_id": _id(row), "request_hash": row["request_hash"],
            "attempt_authority": attempt_authority(row), "exhausted_at": now,
            "restored_at": row.get("_quota_restored_at")}


def excluded_until_refresh(history):
    return {item["attempt_authority"]["provider_account_identity"]: item["exhausted_at"] for item in history}


def quota_refusals(row):
    """An unreadable map is distinct from a first or legacy attempt."""
    if "_quota_exhausted" not in row:
        return {}
    from services.task_store import scheduling_time
    blocked = row["_quota_exhausted"]
    if (isinstance(blocked, dict) and blocked
            and all(isinstance(account, str) and account and type(stamp) in (int, float)
                    and scheduling_time(stamp) for account, stamp in blocked.items())):
        return blocked
    return None


def restored_at(account, exhausted_at, now):
    """A stale positive balance from before the refusal cannot enable a retry."""
    from services.owned_accounts import _parse_observed_at, observed_capacity
    evidence = observed_capacity(account)
    observed = _parse_observed_at(evidence.get("observed_at"))
    if (observed and evidence["state"] == "observed" and evidence["remaining"] > 0
            and exhausted_at < observed.timestamp() <= now):
        return observed.timestamp()
    return None


def eligible_binding(child, excluded):
    if not isinstance(excluded, dict):
        return False
    previous = excluded.get(child.get("provider_account_identity"))
    refreshed = child.get("_quota_restored_at")
    if previous is None:
        return refreshed is None
    return (type(previous) in (int, float) and math.isfinite(previous) and previous > 0
            and type(refreshed) in (int, float) and math.isfinite(refreshed) and refreshed > previous)


def saved_quota_result(row):
    """A completed original image can be used, never treated as a new refusal."""
    from services.product_work import _claims
    return bool(row and row.get("status") == "success" and row.get("upstream_outcome") == "generated"
                and row.get("upstream_unfinished") is False and row.get("_submission_started") is True
                and row.get("binding_status") == "bound" and not _claims(row)
                and isinstance(row.get("data"), list) and row["data"]
                and all(isinstance(row.get(k), str) and row[k] for k in (
                    "client_conversation_id", "conversation_id", "request_message_id", "parent_message_id",
                    "provider_account_identity", "provider_binding_id"))
                and row["request_message_id"] != row["parent_message_id"]
                and not any(row.get(k) for k in ("_recovery_paused", "_recovery_suppressed",
                                                 "_pending_image_result_ids", "_pending_image_output")))


def _preserved_refusal(row, item, for_result):
    if for_result and saved_quota_result(row):
        # A late result can fill an empty answer cursor, but not change the
        # original account, conversation, submitted image or any saved cursor.
        authority = attempt_authority(row)
        if item["attempt_authority"].get("parent_message_id") is None:
            authority["parent_message_id"] = None
        stamp = item["exhausted_at"]
        return (type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0
                and item == {"attempt_id": _id(row), "request_hash": row["request_hash"],
                             "attempt_authority": authority, "exhausted_at": stamp,
                             "restored_at": row.get("_quota_restored_at")})
    return exhaustion(row, item["exhausted_at"]) == item


def unsent_attempt(row):
    return (not row or (row.get("_submission_started") is False
            and not any(row.get(k) for k in ("upstream_submission_started", "data", "result_file_ids",
                "result_sediment_ids", "_pending_image_output", "_pending_image_result_ids", "_recovery_paused",
                "request_message_id", "_request_message_id", "_recovery_claim_id", "recovery_claim_id"))
            and not any(e.get("stage") in {"send_call_started", "send_guard_passed"}
                        for e in row.get("_execution_timeline") or ())
            and (row.get("status") in {"queued", "running"}
                 or row.get("status") == "error" and row.get("upstream_outcome") == "not_sent")))


def readable_reservation(state):
    """Do not let one malformed local reservation abort the receipt scan."""
    if not isinstance(state, dict) or not isinstance(state.get("replacement_id"), str) or not state["replacement_id"]:
        return False
    history = state.get("quota_history")
    return bool(isinstance(history, list) and history
                and all(isinstance(item, dict) and isinstance(item.get("attempt_id"), str)
                        and item["attempt_id"] for item in history))


def quota_result(store, db, root, current):
    """The current submitted turn owns its result. Only a proved unsent or
    quota-refused turn can yield to a prior result. Never reassign a winner.
    """
    state = root.get("_completion") or {}
    if not readable_reservation(state) or not current and state.get("registered_id"):
        return None
    selected = state.get("selected_id")
    if not selected and not saved_quota_result(current):
        if not (unsent_attempt(current) or eligible_original(current)):
            return None
        # Most scheduler ticks have no late image. Do not load the saved
        # image bytes just to discover that all predecessors still failed.
        if not any(saved_quota_result(root if i == 0 else store.read_receipt(
                db, "image", root["owner_id"], item["attempt_id"]))
                for i, item in enumerate(state["quota_history"])):
            return None
    rows = confirmed_history(store, db, root, current=current, registering=current is None, for_result=True)
    if not rows:
        return None
    if selected and selected != _id(current):
        # A later result may complete an already retired attempt. Its saved
        # refusal and final bytes stay on that attempt; selection is immutable.
        if not unsent_attempt(current):
            try:
                if not _preserved_refusal(current, state["retired_refusal"], for_result=True):
                    return None
            except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
                return None
        winner = next((r for r in rows if _id(r) == selected and saved_quota_result(r)), None)
    elif saved_quota_result(current):
        winner = current
    elif unsent_attempt(current) or eligible_original(current):
        winner = next((r for r in reversed(rows) if saved_quota_result(r)
                       and selected in (None, _id(r))), None)
    else:
        return None
    if (not winner or selected not in (None, _id(winner))
            or root.get("_retired_image_handoff") and winner.get("upstream_submission_started") is not True):
        return None
    return rows, winner


def confirmed_history(store, db, root, *, current=None, registering=False, for_result=False, read_only=False):
    """Re-read the same product, ordered attempts and frozen image bytes.

    The original receipt owns the single live reservation. Only a proved
    refused, retired request can move into its history. Never drop a competing
    child, an unseen payload, a pending asset or a changed authority.
    """
    def active_switch(work, origin):
        from services.retired_image_handoff import switch_ready
        return switch_ready(store, db, work, root, time.time(), quota_chain=True, read_only=read_only)
    return _history_rows(store, db, root, current=current, registering=registering, for_result=for_result,
                         verify_retired=active_switch)


def _history_rows(store, db, root, *, current, registering, for_result, verify_retired):
    """Validate saved bytes and order. Only confirmed_history can authorize an active switch."""
    from services.receipt_inputs import _request_hash
    state = root.get("_completion") or {}
    history = state.get("quota_history")
    if "quota_history" not in state:
        return None if current and "_quota_exhausted" in current else []
    try:
        if (not isinstance(history, list) or not history
                or not (eligible_original(root) or for_result and saved_quota_result(root))
                or root.get("_source") != "internal:listing" or root.get("_completion_of")
                or state.get("quota_failover") is not True or state.get("allow_unconfirmed_retry") is not False
                or type(state.get("max_extra_requests")) is not int
                or state["max_extra_requests"] != len(history)
                or not for_result and state.get("selected_id") not in (None, state["replacement_id"])
                or history[0]["attempt_id"] != _id(root)):
            return None
        owner = root["owner_id"]
        work = store.runtime(db, root["_product_work_key"])
        metadata = root["_product_work"]
        if (not work or work["owner"] != owner or work["source"] != root["_source"]
                or work["product_ref"] != metadata["product_ref"]
                or work.get("fairness") != metadata.get("fairness")):
            return None
        ids = [item["attempt_id"] for item in history]
        full = [*ids, state["replacement_id"]]
        if (not all(isinstance(x, str) and x for x in full) or len(full) != len(set(full))
                or (not registering and state.get("registered_id") != full[-1])):
            return None
        members = [m for m in work["members"] if m["step_ref"] == metadata["step_ref"]]
        if root.get("_retired_image_handoff"):
            from services.retired_image_handoff import registration_successor as retired_successor
            from services.account_exit import covered_by_archive
            origin_id = root["_retired_image_handoff"].get("original_id")
            origin = store.read_receipt(db, "image", owner, origin_id)
            if (not origin or root.get("upstream_submission_started") is not True or not retired_successor(origin, root)
                    or not covered_by_archive(store, db, origin, queued_owner=owner)
                    or not verify_retired(work, origin)
                    or not members or members[0].get("request_id") != origin_id):
                return None
            members = members[1:]
        if (any(m.get("kind") != "image" or m.get("owner") != owner for m in members)
                or [m["request_id"] for m in members] != (ids if registering else full)):
            return None
        source = store.load_input(root["_input_ref"])
        seen = set()
        blocked = {}
        bindings = {}
        rows = []
        for i, item in enumerate(history):
            row = root if i == 0 else store.read_receipt(db, "image", owner, ids[i])
            if (not row or not _preserved_refusal(row, item, for_result)
                    or row.get("_send_hold")
                    or type(row.get("_sequence")) is not int
                    or not eligible_binding(row, blocked)
                    or item.get("restored_at") is not None and item["restored_at"] > item["exhausted_at"]
                    or i and (item["exhausted_at"] < history[i - 1]["exhausted_at"]
                              or row["_sequence"] <= rows[-1]["_sequence"]
                              or row.get("_completion_of") != _id(root) or row.get("_completion")
                              or not marker(root, row, for_result=for_result)
                              or ("_quota_exhausted" in row and quota_refusals(row) != blocked)
                              or ("_quota_exhausted" not in row and (i != 1 or row["provider_account_identity"] in blocked)))):
                return None
            binding, account = row["provider_binding_id"], row["provider_account_identity"]
            if bindings.setdefault(binding, account) != account:
                return None
            body = source if i == 0 else store.load_input(row["_input_ref"])
            if (str(body["identity"]["id"]) != owner or body["mode"] != root["mode"]
                    or row["owner_id"] != owner or row["_source"] != root["_source"]
                    or row["_product_work_key"] != root["_product_work_key"]
                    or row["_product_work"] != metadata or row["mode"] != root["mode"]
                    or _request_hash(body["mode"], body["payload"]) != row["request_hash"]
                    or i and body["payload"] != _payload(source["payload"], root, ids[i])
                    or any(row[key] in seen for key in ("client_conversation_id", "conversation_id"))):
                return None
            seen.update((row["client_conversation_id"], row["conversation_id"]))
            blocked[row["provider_account_identity"]] = item["exhausted_at"]
            rows.append(row)
        if current is not None:
            if (not registration_successor(root, current, for_result=for_result)
                    or quota_refusals(current) != blocked
                    or current.get("_completion") or current.get("mode") != root["mode"]
                    or current.get("owner_id") != owner or current.get("_source") != root["_source"]
                    or not registering and current.get("_product_work") != metadata
                    or not eligible_binding(current, blocked)
                    or current.get("provider_binding_id") in bindings and
                       bindings[current["provider_binding_id"]] != current.get("provider_account_identity")
                    or any(current.get(key) in seen for key in ("client_conversation_id", "conversation_id"))):
                return None
            if not registering:
                body = store.load_input(current["_input_ref"])
                if (current.get("_product_work_key") != root["_product_work_key"]
                        or type(current.get("_sequence")) is not int or current["_sequence"] <= rows[-1]["_sequence"]
                        or str(body["identity"]["id"]) != owner or body["mode"] != root["mode"]
                        or body["payload"] != _payload(source["payload"], root, full[-1])
                        or _request_hash(body["mode"], body["payload"]) != current["request_hash"]):
                    return None
        return rows
    except (KeyError, TypeError, AttributeError, ValueError, OSError, OverflowError):
        return None


def prepared_payload(root_payload, root, replacement_id):
    """Derive the one unbound, fresh-conversation input from the saved root."""
    if not isinstance(root_payload, dict) or not eligible_original(root):
        raise ValueError("quota failover original is not eligible")
    return _payload(root_payload, root, replacement_id)


def _payload(root_payload, root, replacement_id):
    payload = copy.deepcopy(root_payload)
    for key in (
        "provider_binding_id", "provider_account_identity", "client_conversation_id",
        "conversation_id", "parent_message_id", "image_thread_id", "_requested_account_ref", "_retired_image_handoff",
    ):
        payload.pop(key, None)
    # ProductWork owns the new session until it is explicitly closed.  This is
    # normally added by ImageTaskService; keeping it in the frozen input makes
    # the completion hand-off byte-for-byte verifiable before that service runs.
    payload["retain_conversation"] = True
    payload.update(
        _completion_of=_id(root),
        _image_quota_failover={
            "protocol": PROTOCOL,
            "original_request_id": _id(root),
            "original_request_hash": root["request_hash"],
            "excluded_account_identity": root["provider_account_identity"],
            "replacement_id": replacement_id,
        },
    )
    return payload


def marker(root, child, *, for_result=False):
    """Read the private marker only after checking the exact parent relation."""
    value = (child or {}).get("_image_quota_failover")
    if not isinstance(value, dict) or set(value) != {
        "protocol", "original_request_id", "original_request_hash",
        "excluded_account_identity", "replacement_id",
    }:
        return None
    if not (eligible_original(root) or for_result and saved_quota_result(root)):
        return None
    if (value.get("protocol") != PROTOCOL
            or value.get("original_request_id") != _id(root)
            or value.get("original_request_hash") != root.get("request_hash")
            or value.get("excluded_account_identity") != root.get("provider_account_identity")
            or value.get("replacement_id") != _id(child)):
        return None
    return value


def is_successor(root, child, *, after_send=False):
    """Validate the one child without treating a new session as same-session."""
    if not registration_successor(root, child):
        return False
    if any(child.get(key) != root.get(key) for key in ("owner_id", "_product_work_key", "_source")):
        return False
    if child.get("_product_work") != root.get("_product_work"):
        return False
    if after_send:
        value = marker(root, child)
        return bool(
            child.get("_submission_started") is True
            and child.get("provider_account_identity")
            and (eligible_binding(child, child["_quota_exhausted"]) if child.get("_quota_exhausted")
                 else child.get("provider_account_identity") != value["excluded_account_identity"])
            and child.get("provider_binding_id")
            and child.get("client_conversation_id")
            and child.get("client_conversation_id") != root.get("client_conversation_id")
            and child.get("conversation_id")
            and child.get("conversation_id") != root.get("conversation_id")
        )
    return True


def registration_successor(root, child, *, for_result=False):
    """The pre-admission relation accepted while the child is still unbound."""
    value = marker(root, child, for_result=for_result)
    if not value:
        return False
    state = root.get("_completion") or {}
    if (child.get("_completion_of") != _id(root)
            or ("quota_history" in state) != ("_quota_exhausted" in child)
            or state.get("quota_failover") is not True
            or state.get("replacement_id") != _id(child)
            or not for_result and state.get("selected_id") not in {None, _id(child)}
            or state.get("max_extra_requests") != (len(state["quota_history"])
                if isinstance(state.get("quota_history"), list) and state["quota_history"] else 1)):
        return False
    return True


def excluded_account(receipt):
    """The scheduler-facing exclusion, valid only for an unsent trusted child."""
    value = (receipt or {}).get("_image_quota_failover")
    if (receipt or {}).get("_quota_exhausted"):
        return None  # Validated at claim and again with the current capability before send.
    if not isinstance(value, dict) or value.get("protocol") != PROTOCOL:
        return None
    excluded = value.get("excluded_account_identity")
    return excluded if isinstance(excluded, str) and excluded else None
