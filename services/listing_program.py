"""One frozen listing, advanced from the pool's committed results.

The calculator receives no accounts, credentials or authority to send. Only
this process chooses the original product, supplies verified bytes and calls
the normal text/image admission paths. Registration and the new program
position commit in the *same* SQLite transaction.
"""
from __future__ import annotations

import base64
from contextvars import ContextVar
from datetime import datetime, timezone
from itertools import zip_longest
import hashlib
import http.client
import os
import socket
import json
import math
import re
import secrets
import sqlite3
import time
import uuid

from services import listing_screen
from services.product_work import (
    _key, _saved_current_image_result, _saved_current_session_result,
    admission_control, locking_product_conversations, normalize_product_work,
)
from services.work_lifecycle import WorkLifecycleError

_SOURCE = "internal:listing"
_PROGRAM = "listing_program:"
_READY = "listing_advance:"
_CURSOR = ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id")
_STEP_KINDS = {"procurement", "category", "gallery", "attributes", "copy", "image", "image_review", "diagnose"}
# This token is process-local and is never accepted from an API request.
_registering = ContextVar("listing_program_registration", default=None)


def _require(condition, code="LISTING_PROGRAM_CONFLICT"):
    if not condition:
        raise WorkLifecycleError(code)


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value)


def _digest(obj):
    if isinstance(obj, dict) and "media" in obj:
        # Preserve the existing canonical JSON, without holding the entire
        # image set a second time as a Unicode string and as UTF-8 bytes.
        digest = hashlib.sha256()
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
        for part in encoder.iterencode(obj):
            digest.update(part.encode())
        return digest.hexdigest()
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _turn_ids(entry):
    if entry.get("retired_image_id"):
        return [entry["rid"], *(entry.get("quota_ids") or [entry["retired_image_id"]])]
    return entry.get("quota_ids") or [entry["rid"]]


_MISSING_DECISION = "DIRECT_LISTING_PROCUREMENT_EVIDENCE_INVALID"
_INCOMPLETE_CONTENT = "POOL_CONTENT_INCOMPLETE"
_GALLERY_SKIP = {"state": "skipped", "code": "DIRECT_LISTING_GALLERY_RETRY_EXHAUSTED"}
_CLARIFY = "source-facts:clarify"
_FULL_CHAT = "你已达到此对话的长度上限，你可以开始新聊天以继续对话。"


def _all_original_batches(state):
    reserved, actual = state["procurement_turns"], state["turns"]
    return (bool(reserved) and len(actual) >= len(reserved) and
            all(entry["stage"] == "procurement" and entry["kind"] == "text"
                and entry["rid"] == slot["request_id"] and entry["step"] == slot["step_id"]
                and entry["step_ref"] == slot["step_ref"]
                for entry, slot in zip(actual, reserved)))


def _original_block(state):
    return (state and state.get("status") == "blocked" and state.get("code") == _MISSING_DECISION
            and "market" not in state and "previous_procurement" not in state
            and len(state["turns"]) == len(state["procurement_turns"]) and _all_original_batches(state))


def _blocked_clarification(state):
    """A saved, unique clarification can only be reconsidered for a final skip."""
    if not isinstance(state, dict) or state.get("status") != "blocked" or state.get("code") != _MISSING_DECISION:
        return False
    previous, turns, reserved = state.get("previous_procurement"), state.get("turns"), state.get("procurement_turns")
    if ("market" in state or "previous_clarification" in state
            or ("previous_procurement" in state and
                (not isinstance(previous, dict) or previous.get("code") != _MISSING_DECISION))
            or not isinstance(turns, list) or not isinstance(reserved, list) or not reserved
            or len(turns) != len(reserved) + 1 or not _all_original_batches(state)):
        return False
    tail = turns[-1]
    return (isinstance(tail, dict) and tail.get("kind") == "text" and tail.get("stage") == "diagnose"
            and tail.get("step") == _CLARIFY and not tail.get("quota_ids"))


def _clarification_block_inputs(store, state):
    previous = state.get("previous_procurement")
    if previous is not None:
        _require(set(previous) == {"code", "evaluated_at", "output", "output_digest"})
    for item in (state, previous) if previous is not None else (state,):
        result = store.load_input(item["output"])
        _require(result == {"state": "blocked", "code": _MISSING_DECISION}
                 and _digest(result) == item["output_digest"])


def _blocked_gallery(state):
    # Discovery only. The same rules that produced each descriptor must
    # independently prove exhaustion from the original answers.
    turns = state and state.get("turns")
    return bool(turns and state.get("status") == "blocked" and state.get("code") == _INCOMPLETE_CONTENT
                and state.get("adopted_first") is True and "market" not in state and "previous_content" not in state
                and all(t["kind"] == "text" for t in turns)
                and [t["stage"] for t in turns[-4:]] == ["diagnose", "gallery", "diagnose", "gallery"])


def incomplete_procurement_keys(store):
    # Once per rules process, also revisit adopted gallery decisions. A
    # gallery probe may only certify a skip, never register another turn.
    with store.connect() as db:
        return [name[len(_PROGRAM):] for name, in db.execute(
            "SELECT t.name FROM task_runtime t JOIN task_runtime p ON p.name=substr(t.name,?) "
            "WHERE t.name GLOB 'listing_program:*' AND json_extract(t.value,'$.status')='blocked' "
            "AND ((json_extract(t.value,'$.code')=? "
            "AND (json_array_length(t.value,'$.turns')=json_array_length(t.value,'$.procurement_turns') "
            "OR (json_array_length(t.value,'$.turns')=json_array_length(t.value,'$.procurement_turns')+1 "
            "AND json_extract(t.value,'$.turns[#-1].kind')='text' "
            "AND json_extract(t.value,'$.turns[#-1].stage')='diagnose' "
            "AND json_extract(t.value,'$.turns[#-1].step')='source-facts:clarify' "
            "AND (json_type(t.value,'$.previous_procurement') IS NULL "
            "OR json_extract(t.value,'$.previous_procurement.code')=?) "
            "AND json_type(t.value,'$.market') IS NULL))) "
            "OR (json_extract(t.value,'$.code')=? AND json_extract(t.value,'$.adopted_first')=1 "
            "AND json_extract(t.value,'$.turns[#-1].stage')='gallery' "
            "AND json_extract(t.value,'$.turns[#-2].stage')='diagnose')) "
            "AND json_extract(p.value,'$.state')='active' "
            "AND coalesce(json_extract(p.value,'$.admission_control.state'),'active')='active' "
            "ORDER BY t.rowid DESC", (len(_PROGRAM) + 1, _MISSING_DECISION, _MISSING_DECISION, _INCOMPLETE_CONTENT))]


def _current_rows(store, db, key, state, *, reservation_account=None):
    """Return the checked history for this snapshot. Only reservations need just the tail."""
    if not state or state.get("status") != "ready":
        return None
    parent = store.runtime(db, key)
    if not state["turns"]:
        return [] if parent is None and reservation_account is None else None
    if (not parent or parent.get("owner") != state["owner"] or parent.get("source") != _SOURCE
            or parent.get("state") != "active" or parent.get("_listing_program") != state["id"]
            or parent.get("fairness") != state["fairness"]
            or admission_control(parent)["state"] != "active"
            or parent.get("members", []) != _program_members(state)):
        return None
    tail = state["turns"][-1]
    last = parent["members"][-1]
    if (last["kind"], last["request_id"], last["step_ref"]) != (tail["kind"], _turn_ids(tail)[-1], tail["step_ref"]):
        return None
    row = _turn_result(store, db, key, state, tail)
    if not _finished(row, tail["kind"], key, state, tail):
        return None
    if reservation_account is not None:
        if row["provider_account_identity"] != reservation_account or tail.get("proof") != _proof(row, tail["kind"]):
            return None
        return [row]
    # An older receipt can have changed while the rules ran. Check every
    # turn, without reopening a signed handoff at the tail a second time.
    _require(tail.get("proof") == _proof(row, tail["kind"]), "LISTING_ORIGINAL_RESULT_CHANGED")
    prefix = _verify_chain(store, db, key, {**state, "turns": state["turns"][:-1]})
    return [*prefix, row]


def _finished(row, kind, key, state, entry):
    if (not row or row.get("_listing_program") != state["id"]
            or row.get("_product_work_key") != key or row.get("_source") != _SOURCE
            or row.get("_product_work", {}).get("step_ref") != entry["step_ref"]
            or (row.get("client_conversation_id") != entry.get("client", state["client"])
                and entry.get("winner_id") != (row.get("id") or row.get("request_id")))
            or row.get("_send_hold") or row.get("_recovery_paused")
            or not all(isinstance(row.get(k), str) and row[k].strip() for k in _CURSOR)):
        return False
    if kind != "text":
        return _saved_current_image_result(row)
    # Older saved, acknowledged procurement turns predate the explicit
    # terminal flag. Only the exact prefix checked in the adoption transaction
    # can carry that exception. A new reply still needs a terminal marker.
    legacy_ack = entry.get("legacy_ack") is True and entry.get("stage") == "procurement"
    # A prepared legacy parent was also matched to the immutable cursor
    # in a following original. No later program step inherits this fact.
    legacy_parent = (entry.get("legacy_parent") is True and entry.get("stage") in
                     ("procurement", "gallery", "attributes", "copy") and bool(entry.get("prepared_input_hash")))
    historical = (state.get("adopted_first") is True and (legacy_ack or legacy_parent)
                  and "_upstream_terminal" not in row and entry.get("proof") == _proof(row, kind))
    from services.listing_sequence import listing_text_ended
    return _saved_current_session_result(row) and (listing_text_ended(row) or historical)


def _proof(row, kind):
    stable = {field: row.get(field) for field in _CURSOR}
    stable["answer"] = row.get("content") if kind == "text" else row.get("data")
    return _digest(stable)


def _name(owner, ref):
    _require(isinstance(owner, str) and owner and isinstance(ref, str)
             and re.fullmatch(r"product-work-v1:[0-9a-f]{64}", ref))
    return _key(_SOURCE, owner, ref)


def _signal_program(db, key, state):
    # Opaque commit-only wakeup. Existing subscribers ignore the distinct key;
    # opted-in subscribers reread and verify the current durable program.
    from services.task_store import _ReceiptConnection
    if isinstance(db, _ReceiptConnection) and isinstance(state.get("owner"), str):
        if db.product_keys is None:
            db.product_keys = {}
        db.product_keys.setdefault((state["owner"], _SOURCE), {})[("program", key)] = (key, None)


def _notify(store, db, key, state, account=None):
    store.set_runtime(db, _PROGRAM + key, state)
    marker = {"id": state["id"], "account": account,
              "tail": _turn_ids(state["turns"][-1])[-1] if state["turns"] else None}
    store.set_runtime(db, _READY + key, marker)
    db.listing_ready = True
    _signal_program(db, key, state)


def _active_parent(store, db, parents, key, program_id):
    # The send guard only reads the current account's active receipts. Fetch
    # its exact parent by key instead of loading every historical product.
    parent = parents.get(key) if parents is not None else store.runtime(db, key)
    if (parent and parent.get("key") == key and parent.get("source") == _SOURCE
            and parent.get("_listing_program") == program_id and parent.get("state") == "active"
            and admission_control(parent)["state"] == "active"):
        return parent
    return None


def _program_member(store, db, parents, kind, owner, rid, row):
    key, program_id = row.get("_product_work_key"), row.get("_listing_program")
    if (not program_id or not key or row.get("_source") != _SOURCE
            or row.get("_send_hold") or row.get("_recovery_paused")):
        return None
    parent = _active_parent(store, db, parents, key, program_id)
    if not parent or parent.get("owner") != owner:
        return None
    tail = (parent.get("members") or [{}])[-1]
    if (tail.get("kind") == kind and tail.get("request_id") == rid and tail.get("owner") == owner
            and tail.get("step_ref") == (row.get("_product_work") or {}).get("step_ref")):
        return parent
    return None


def owns_program_place(store, db, parents, kind, owner, rid, row):
    """Only the current member of an admitted program owns its account place."""
    parent = _program_member(store, db, parents, kind, owner, rid, row)
    return bool(parent and admission_control(parent)["slot_held"])


def resumes_program(store, db, parents, kind, owner, rid, row, texts):
    """An adopted product can have answers before its first physical claim."""
    parent = _program_member(store, db, parents, kind, owner, rid, row)
    if not parent or not row.get("provider_account_identity"):
        return False
    # Every program starts with procurement text. Reuse the scheduler's
    # metadata, including a successful replacement if the first was retired.
    for member in parent["members"][:-1]:
        if not isinstance(member, dict) or member.get("owner") != owner or member.get("kind") != "text":
            continue
        previous = texts.get((owner, member.get("request_id")))
        if (previous and previous.get("status") == "succeeded"
                and previous.get("_product_work_key") == parent["key"]
                and previous.get("_listing_program") == parent["_listing_program"]):
            return True
    return False


# Same finite intervals as the existing procurement original-GET sequence.
# The account pool owns the next step of a program, so no client queues a
# dependent request or checks the stopped original on its behalf.
_ORIGINAL_CHECK_MINUTES = (5, 30, 120, 480)


def due_held_image_original(store, db, owner, rid, row, now, *, held=None):
    """A stopped, unanswered image at the current product step can still arrive late."""
    from services.generation_completion import original_image_read_blocked
    from services.pool_admission import _held_listing_turns
    from services.product_work import current_product_session
    from services.task_store import image_poll_window

    ended, state = row.get("_attempt_finished_at"), row.get("_completion")
    key, account = row.get("_product_work_key"), row.get("provider_account_identity")
    if (type(ended) not in (int, float) or not 0 < ended <= now
            or not isinstance(state, dict) or state.get("state") != "needs_attention"
            or state.get("next_at") is not None or state.get("allow_unconfirmed_retry") is not False
            or state.get("same_request_retry") is not True
            or any(state.get(k) for k in ("replacement_id", "selected_id", "prepared_input", "quota_history",
                                          "quota_failover", "read_only_original"))
            or row.get("status") != "error" or row.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or row.get("_source") != _SOURCE or row.get("id") != rid or row.get("owner_id") != owner
            or row.get("_route", "chat") != "chat" or row.get("_submission_started") is not True
            or not row.get("upstream_unfinished") or original_image_read_blocked(row, now)
            or any(row.get(k) for k in ("_completion_of", "_retired_image_handoff", "_upstream_terminal",
                    "_forward_protocol", "_image_thread", "_archived_account_exit", "_authoritative_failure_reason",
                    "data", "result_file_ids", "result_sediment_ids", "_pending_image_result_ids", "_pending_image_output"))
            or not all(isinstance(row.get(k), str) and row[k].strip() for k in ("client_conversation_id",
                    "provider_binding_id", "provider_account_identity", "conversation_id", "request_message_id",
                    "_product_work_key"))):
        return None
    if row.get("_listing_program"):
        if (state.get("reason") != "COMPLETION_SINGLE_OUTPUT_REQUIRED"
                or row.get("_attempt_reason") not in ("COMPLETION_SINGLE_OUTPUT_REQUIRED", "ORIGINAL_IMAGE_NO_FINAL")
                or row.get("upstream_submission_started") is not True or row.get("upstream_outcome") != "unknown"):
            return None
    elif (state.get("reason") != "COMPLETION_ORIGINAL_END_UNCONFIRMED"
          or row.get("_attempt_reason") != "ORIGINAL_IMAGE_NO_FINAL" or state.get("bound_retry") is not True
          or state.get("max_extra_requests") != 0):
        return None
    prior = row.get("_listing_original_read", {"checks": 0, "at": ended})
    if not isinstance(prior, dict):
        return None
    count, at = prior.get("checks"), prior.get("at")
    if (type(count) is not int or not 0 <= count < len(_ORIGINAL_CHECK_MINUTES)
            or type(at) not in (int, float) or not 0 < at <= now):
        return None
    poll, _, _ = image_poll_window(row, now)
    due = max(ended, at) + _ORIGINAL_CHECK_MINUTES[count] * 60
    if poll is None or max(due, poll) > now:
        return None
    if held is None:
        held = _held_listing_turns(store, db, (key,))
    if held.get((account, key)) != ("image", owner, rid):
        return None
    parent = store.runtime(db, key)
    if (not current_product_session(parent, row) or parent.get("_listing_program") != row.get("_listing_program")
            or parent["members"][-1].get("step_ref") != (row.get("_product_work") or {}).get("step_ref")):
        return None
    if row.get("_listing_program"):
        program = store.runtime(db, _PROGRAM + key)
        if (not program or program.get("id") != row["_listing_program"] or program.get("status") != "waiting"
                or program.get("owner") != owner or not program.get("turns")):
            return None
        tail = program["turns"][-1]
        if (tail.get("kind") != "image" or tail.get("step_ref") != row["_product_work"]["step_ref"]
                or _turn_ids(tail) != [rid] or tail.get("client", program.get("client")) != row["client_conversation_id"]):
            return None
    return count + 1, max(due, poll)

def due_program_original(store, db, owner, rid, row, now):
    """Return the next exact original lookup, never a generation or a new session."""
    from services.pool_admission import unknown_text_result
    from services.task_store import incomplete_recovery_stopped
    from services.text_task_service import TextTaskService

    ended = row.get("_attempt_finished_at")
    # The original reader can stop a submitted, incomplete legacy stream
    # without synthesizing upstream_outcome. Its exact read must remain due.
    legacy_incomplete = ("upstream_outcome" not in row
                         and row.get("recovery_reason") == "REQUEST_RESULT_INCOMPLETE"
                         and incomplete_recovery_stopped(row))
    if (not row.get("_listing_program") or row.get("request_id") != rid
            or row.get("_attempt_reason") not in TextTaskService._BOUNDED_RECOVERY_STOPS.values()
            or (row.get("upstream_outcome") != "unknown" and not legacy_incomplete)
            or not unknown_text_result(row)
            or row.get("_submission_started") is not True or row.get("_route", "chat") != "chat"
            or any(row.get(k) for k in ("_upstream_terminal", "_completion", "_completion_of",
                    "_dependent_original_read", "_work_key", "_forward_protocol", "_executing",
                    "_recovery_paused", "_send_hold", "_archived_account_exit"))
            or not all(isinstance(row.get(k), str) and row[k].strip() for k in (
                "client_conversation_id", "provider_account_identity", "provider_binding_id",
                "conversation_id", "request_message_id", "_product_work_key"))
            or type(ended) not in (int, float) or not 0 < ended <= now
            or not TextTaskService._recovery_due(row, now)):
        return None
    claim = row.get("_claim_id")
    if claim:
        # A stopped incomplete observation can retain its expired sender
        # attribution. This grants only the existing read of that same turn;
        # never clear the claim or re-admit the original for sending.
        until = row.get("_claim_until")
        if (row.get("_attempt_reason") != "ORIGINAL_RESULT_INCOMPLETE"
                or row.get("recovery_reason") != "REQUEST_RESULT_INCOMPLETE"
                or type(claim) is not str or not claim.strip()
                or type(until) not in (int, float) or not math.isfinite(until)
                or not 0 < until <= ended <= now or row.get("_executing") is not False
                or any(row.get(k) for k in ("_recovery_suppressed", "_recovery_claim_id", "_recovery_claim_until",
                                             "_missing_successor_resume", "_superseded_by_request_id", "manual_result"))):
            return None
    prior = row.get("_listing_original_read", {"checks": 0, "at": ended})
    if not isinstance(prior, dict):
        return None
    count, at = prior.get("checks"), prior.get("at")
    if (type(count) is not int or not 0 <= count <= len(_ORIGINAL_CHECK_MINUTES)
            or type(at) not in (int, float) or not 0 < at <= now):
        return None
    # A reader that died after saving its lease never committed an outcome.
    # The old format incremented before reading; the pending format stores
    # the number of completed observations instead.
    if "pending" in prior and prior["pending"] is not True:
        return None
    pending = prior.get("pending") is True
    reader = row.get("recovery_claim_id")
    started, expires = row.get("recovery_claimed_at"), row.get("recovery_lease_until")
    interrupted = (isinstance(reader, str) and bool(reader.strip())
                   and prior.get("claim_id") == reader
                   and type(started) in (int, float) and type(expires) in (int, float)
                   and 0 < at <= started <= expires <= now)
    if pending:
        if not interrupted:
            return None
    elif interrupted and started == at:
        if count == 0:
            return None
        count -= 1
    else:
        interrupted = False
    if count >= len(_ORIGINAL_CHECK_MINUTES):
        return None
    due = max(ended, at) if interrupted else max(ended, at) + _ORIGINAL_CHECK_MINUTES[count] * 60
    # Older reads of a twice-rejected clarification only looked for the
    # replacement. Use one remaining read to check both IDs, without waiting
    # hours for a branch that was never examined. Retry-After still wins above.
    if (due > now and count and "checked_both" not in prior
            and max(ended, at) + _ORIGINAL_CHECK_MINUTES[0] * 60 <= now
            and row.get("original_http_status") == 413 and TextTaskService._late_413_original_scope(row)):
        due = max(ended, at) + _ORIGINAL_CHECK_MINUTES[0] * 60
    if due > now:
        return None
    return (count + 1, due) if current_waiting_text(store, db, owner, rid, row) else None


def current_waiting_text(store, db, owner, rid, row):
    """Match a text turn against both the product and its current physical session."""
    from services.product_work import current_product_session

    key = row["_product_work_key"]
    # An original GET does not occupy a sending place. On resume the parent
    # is active before its next queued generation can compete for a slot.
    parent = _program_member(store, db, None, "text", owner, rid, row)
    if not parent or not current_product_session(parent, row):
        return None
    state = store.runtime(db, _PROGRAM + key)
    if (not state or state.get("id") != row["_listing_program"] or state.get("owner") != owner
            or state.get("status") != "waiting" or not state.get("turns")):
        return None
    tail = state["turns"][-1]
    ids = _turn_ids(tail)
    if (tail.get("kind") != "text" or not isinstance(ids, list) or not ids
            or ids[0] != tail.get("rid") or ids[-1] != rid or len(set(ids)) != len(ids)
            or tail.get("step_ref") != row["_product_work"]["step_ref"]):
        return None
    client = tail.get("client", state.get("client"))
    if len(ids) > 1:
        # Read the active request. Before moving to the next step, _turn_result
        # verifies the full chain including any refused clarification.
        from services.text_account_handoff import FIELD, QUEUED_MODE, UNAVAILABLE_SESSION_MODE, client_conversation_id
        marker = row.get(FIELD) or {}
        client = client_conversation_id(ids[-2], rid)
        length = (len(ids) == 2 and tail["step"] == _CLARIFY and marker.get("mode") == UNAVAILABLE_SESSION_MODE
                  and rid == _text_handoff_id(state, ids[0]))
        if (not length and marker.get("mode") != QUEUED_MODE or marker.get("original_request_id") != ids[-2]
                or marker.get("child_request_id") != rid or marker.get("child_client_conversation_id") != client
                or marker.get("target_account_identity") != row["provider_account_identity"]):
            return None
    return client == row.get("client_conversation_id")


def continuation_places(store, db, parents, deferred):
    """An account place moves from a live save to a ready tail in one commit.

    This is a physical place, also for competing legacy continuations or
    already prepared work. No timeout or workbench acknowledgement is needed.
    Installing the successor clears the marker in its own transaction.
    """
    places = {}
    for name, raw in db.execute("SELECT name,value FROM task_runtime WHERE name GLOB 'listing_advance:*'"):
        key = name[len(_READY):]
        marker = json.loads(raw)
        if key in deferred or not marker.get("account"):
            continue
        parent = _active_parent(store, db, parents, key, marker["id"])
        if not parent or (parent.get("members") or [{}])[-1].get("request_id") != marker["tail"]:
            continue
        control = admission_control(parent)
        if not control["slot_held"]:
            # Resume releases the old lease. Reserve only an exact ready
            # result. A queued, quota-blocked member has no such result.
            state = store.runtime(db, _PROGRAM + key)
            if (control["version"] < 1 or not state or state.get("id") != marker["id"]
                    or _current_rows(store, db, key, state, reservation_account=marker["account"]) is None):
                continue
        places[key] = marker["account"]
    return places


def on_saved(db, kind, owner, rid, row, store=None):
    """Queue only successful, fully retired originals. No remote operation here."""
    from services.task_store import TaskStore
    key = row["_product_work_key"]
    state = TaskStore.runtime(db, _PROGRAM + key)
    if (_original_block(state) or _blocked_clarification(state) or _blocked_gallery(state)) and state["owner"] == owner and rid in _turn_ids(state["turns"][-1]):
        # The normal admission resume notifies this exact committed tail.
        # Keep the old outcome in place until the follow-up actually registers.
        if db.listing_probe_keys is None:
            db.listing_probe_keys = set()
        db.listing_probe_keys.add(key)
        return
    if (not state or state["status"] != "waiting" or state["owner"] != owner
            or not state["turns"]):
        return
    tail = state["turns"][-1]
    if tail["kind"] != kind or rid not in _turn_ids(tail):
        return
    if tail.get("quota_ids") or tail.get("retired_image_id"):
        if store is None:
            if db.listing_probe_keys is None:
                db.listing_probe_keys = set()
            db.listing_probe_keys.add(key)
            return
        row = _turn_result(store, db, key, state, tail)
    if not _finished(row, kind, key, state, tail):
        return
    tail["proof"] = _proof(row, kind)
    tail["savedAt"] = _now()
    state["status"] = "ready"
    _notify(TaskStore, db, key, state, row["provider_account_identity"])


def register_member(store, db, key, parent, member, row):
    """Called at ordinary member insertion, never on an idempotent read."""
    token = _registering.get()
    state = store.runtime(db, _PROGRAM + key)
    if state is None:
        _require(token is None and not parent.get("_listing_program"))
        return
    if token is None and member.get("kind") == "image" and row.get("_retired_image_handoff"):
        from services.retired_image_handoff import registration_successor
        tail = state["turns"][-1] if state.get("turns") else None
        root = store.read_receipt(db, "image", state["owner"], tail["rid"]) if tail else None
        _require(state.get("status") == "waiting" and tail and tail["kind"] == "image"
                 and not tail.get("quota_ids") and not tail.get("retired_image_id")
                 and parent.get("_listing_program") == state["id"] and parent.get("state") == "active"
                 and admission_control(parent)["state"] == "active" and root
                 and root.get("_listing_program") == state["id"] and registration_successor(root, row),
                 "LISTING_PROGRAM_CONFLICT")
        _verify_chain(store, db, key, {**state, "turns": state["turns"][:-1]})
        row["_listing_program"] = state["id"]
        tail["retired_image_id"] = member["request_id"]
        store.set_runtime(db, _PROGRAM + key, state)
        return
    if token and token.get("handoff") and member.get("kind") == "text":
        from services.text_account_handoff import FIELD, QUEUED_MODE, UNAVAILABLE_SESSION_MODE
        tail = state["turns"][-1] if state.get("turns") else None
        marker = row.get(FIELD) or {}
        mode = UNAVAILABLE_SESSION_MODE if token.get("length") else QUEUED_MODE
        _require(token.get("key") == key and state == token.get("state") and tail
                 and state.get("status") == "waiting" and tail["kind"] == "text"
                 and (tail.get("quota_ids") or [tail["rid"]])[-1] == marker.get("original_request_id") and marker.get("mode") == mode
                 and token.get("child") == member["request_id"] and tail["step_ref"] == member["step_ref"]
                 and parent.get("_listing_program") == state["id"] and parent.get("state") == "active"
                 and admission_control(parent)["state"] == "active"
                 and member["request_id"] not in (tail.get("quota_ids") or [tail["rid"]]))
        _verify_chain(store, db, key, {**state, "turns":state["turns"][:-1]})
        row["_listing_program"] = state["id"]
        tail.setdefault("quota_ids", [tail["rid"]]).append(member["request_id"])
        store.set_runtime(db, _PROGRAM + key, state)
        return
    if token is None and member.get("kind") == "image" and row.get("_image_quota_failover"):
        from services.image_quota_successor import confirmed_history, registration_successor
        tail = state["turns"][-1] if state.get("turns") else None
        physical_root = tail.get("retired_image_id") or tail["rid"] if tail else None
        root = store.read_receipt(db, "image", state["owner"], physical_root) if physical_root else None
        _require(state.get("status") == "waiting" and tail and tail["kind"] == "image"
                 and parent.get("_listing_program") == state["id"] and parent.get("state") == "active"
                 and admission_control(parent)["state"] == "active"
                 and root and root.get("_listing_program") == state["id"]
                 and registration_successor(root, row)
                 and confirmed_history(store, db, root, current=row, registering=True),
                 "LISTING_PROGRAM_CONFLICT")
        row["_listing_program"] = state["id"]
        tail.setdefault("quota_ids", [physical_root]).append(member["request_id"])
        store.set_runtime(db, _PROGRAM + key, state)
        return
    _require(token is not None and token["key"] == key and state == token["state"])
    entry = token["entry"]
    if _original_block(state):
        _require(entry["stage"] == "diagnose" and entry["step"] == _CLARIFY and entry["kind"] == "text")
        # Retain the previous decision and every original ID. This change
        # commits together with the ordinary, same-conversation text member.
        state["previous_procurement"] = {k: state.pop(k) for k in ("code", "evaluated_at", "output", "output_digest")}
        state["status"] = "ready"
    _require(_current_rows(store, db, key, state) is not None)
    _require(member == dict(kind=entry["kind"], owner=state["owner"], request_id=entry["rid"],
                            step_ref=entry["step_ref"]))
    _require(parent["key"] == key and parent["owner"] == state["owner"]
             and parent.get("fairness") == state["fairness"] and row["client_conversation_id"] == entry["client"])
    if entry["stage"] == "procurement":
        from services.original_procurement import _scope_key
        require_registration(store.runtime(db, _scope_key(entry["rid"])), state["owner"], entry["rid"])
        store.set_runtime(db, _scope_key(entry["rid"]), {"owner": state["owner"],
                          "state": "consumed", "request_id": entry["rid"]})
    parent["_listing_program"] = row["_listing_program"] = state["id"]
    state["turns"].append(entry)
    state["status"] = "waiting"
    store.set_runtime(db, _PROGRAM + key, state)
    db.execute("DELETE FROM task_runtime WHERE name=?", (_READY + key,))


def _program_members(state):
    members = []
    for entry in state["turns"]:
        members.extend(entry.get("prior_image_members", []))
        members.extend(dict(kind=entry["kind"], owner=state["owner"], request_id=rid, step_ref=entry["step_ref"])
                       for rid in _turn_ids(entry))
    return members


def _turn_result(store, db, key, state, entry):
    root = store.read_receipt(db, entry["kind"], state["owner"], entry["rid"])
    if entry.get("retired_image_id"):
        from services.retired_image_handoff import resolved_originals
        child = store.read_receipt(db, "image", state["owner"], entry["retired_image_id"])
        parent = store.runtime(db, key)
        if entry.get("quota_ids"):
            from services.image_quota_successor import quota_result
            ids = entry["quota_ids"]
            if (not root or not child or not parent or not isinstance(ids, list) or len(ids) < 2
                    or ids[0] != child["id"] or len(ids) != len(set(ids))):
                return None
            current = store.read_receipt(db, "image", state["owner"], ids[-1])
            result = quota_result(store, db, child, current)
            if not result or [row["id"] for row in result[0]] + [ids[-1]] != ids:
                return None
            entry["winner_id"] = result[1]["id"]
            return result[1]
        if not root or not child or not parent or root["id"] not in resolved_originals(store, db, parent, child, time.time()):
            return None
        entry["winner_id"] = child["id"]
        return child
    if not entry.get("quota_ids"):
        return root
    if entry["kind"] == "text":
        from services.text_account_handoff import validate
        from services.conversation_binding_service import ConversationBindingError
        ids = entry["quota_ids"]
        if len(ids) < 2 or len(ids) != len(set(ids)) or ids[0] != entry["rid"]:
            return None
        child = store.read_receipt(db, "text", state["owner"], ids[-1])
        if not child:
            return None
        if (root and root.get("status") == "succeeded" and entry["step"] == _CLARIFY
                and ids == [entry["rid"], _text_handoff_id(state, entry["rid"])]
                and _unsent_length_child(child, root)):
            entry["winner_id"] = ids[0]
            return root
        try:
            validate(store, db, state["owner"], child, time.time(), require_target_current=False, completed_read=True)
        except (ConversationBindingError, ValueError, OSError, KeyError, TypeError):
            return None
        entry["winner_id"] = ids[-1]
        return child
    from services.image_quota_successor import quota_result
    completion = (root or {}).get("_completion") or {}
    history = completion.get("quota_history") or []
    ids = [item.get("attempt_id") for item in history] + [completion.get("replacement_id")]
    if ids != entry["quota_ids"] or not completion.get("selected_id"):
        return None
    current = store.read_receipt(db, "image", state["owner"], ids[-1])
    result = quota_result(store, db, root, current)
    if not result or result[1].get("id") != completion["selected_id"]:
        return None
    winner = result[1]
    entry["winner_id"] = winner["id"]
    return winner


def _verify_chain(store, db, key, state):
    rows = []
    for entry in state["turns"]:
        kind = entry["kind"]
        row = _turn_result(store, db, key, state, entry)
        _require(_finished(row, kind, key, state, entry)
                 and entry.get("proof") == _proof(row, kind), "LISTING_ORIGINAL_RESULT_CHANGED")
        rows.append(row)
    return rows


def retired_image_review_origin(store, db, parent, old, now):
    """Prove this unsent review follows this program's saved retired-account image."""
    from services.retired_image_handoff import resolved_originals
    active = parent.get("active_session")
    state = store.runtime(db, _PROGRAM + parent.get("key", ""))
    turns = state.get("turns") if isinstance(state, dict) else None
    if (not isinstance(active, dict) or not isinstance(turns, list) or len(turns) < 2
            or not all(isinstance(turn, dict) for turn in turns[-2:])
            or not state.get("id") or state.get("id") != parent.get("_listing_program")
            or state.get("owner") != parent.get("owner") or state.get("status") != "waiting"):
        return False
    image, review = turns[-2:]
    ids = review.get("quota_ids") or [review.get("rid")]
    if (image.get("kind") != "image" or not image.get("retired_image_id")
            or review.get("kind") != "text" or not isinstance(ids, list) or not ids
            or ids[-1] != old.get("request_id")):
        return False
    child = _turn_result(store, db, parent["key"], state, image) if image.get("quota_ids") else store.read_receipt(db, "image", parent["owner"], image["retired_image_id"])
    if (not child or not image.get("quota_ids")
            and image["rid"] not in resolved_originals(store, db, parent, child, now)):
        return False
    if len(ids) == 1:
        if (active.get("request_id") != child.get("id")
                or any(active.get(k) != child.get(k) or old.get(k) != child.get(k)
                       for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))
                or old.get("conversation_id") != child.get("conversation_id")
                or old.get("parent_message_id") != child.get("parent_message_id")):
            return False
    elif (active.get("request_id") != old.get("request_id")
          or any(active.get(k) != old.get(k) for k in (
              "provider_binding_id", "provider_account_identity", "client_conversation_id"))):
        return False
    try:
        descriptor = store.load_input(review["descriptor"])
        return _digest(descriptor) == review["descriptor_digest"] and descriptor.get("stage") == "image_review"
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def _clarification_users(old):
    """The original, its historical resend and the optional shorter question, in order."""
    ids = [old["request_message_id"]]
    marker = old.get("_missing_successor_resume")
    if marker:
        if "question" in marker:
            ids.append(marker["prior"]["_missing_successor_resume"]["request_message_id"])
        ids.append(marker["request_message_id"])
    return tuple(ids)


def _full_chat_http(old):
    """An ordinary HTTP 413 says nothing about the length of the conversation.

    The first receipt must itself prove a full chat. Later reservations can
    inherit its diagnostics, so check each actual POST against its own headers.
    """
    from services.text_task_service import TextTaskService
    row = old
    for _ in range(3):
        detail = row.get("original_upstream_error")
        events = row.get("_execution_timeline")
        if not isinstance(events, list) or any(not isinstance(e, dict) or e.get("stage") in (
                "first_output", "stream_finished", "artifact_saved") for e in events):
            return False
        # A replay of the identical question can lose its response body,
        # just like a shortened one. Only the last POST can use its own
        # headers alone. Every earlier refusal must prove a full chat.
        marker = TextTaskService._missing_successor_attempt(row)
        header_only = (row is old and marker is not None and detail in (None, {})
                       and row.get("original_exception_category") == "other")
        exact = (isinstance(detail, dict) and detail.get("code") == "conversation_too_large"
                 and detail.get("message") == _FULL_CHAT
                 and TextTaskService._workbench_derived_mode_eligible(row, "413_request_missing", 0))
        if not (exact or header_only):
            return False
        if "_missing_successor_resume" not in row:
            sent = [e for e in row["_execution_timeline"] if e.get("stage") in (
                "send_call_started", "response_headers_received")]
            return (len(sent) == 2 and sent[0]["stage"] == "send_call_started"
                    and sent[1]["stage"] == "response_headers_received" and sent[1].get("status_code") == 413)
        if not marker or not marker.get("submitted_at"):
            return False
        row = TextTaskService._late_413_original_scope(
            row, short_question="question" in marker, full_chat_replay=header_only)
        if not row:
            return False
    return False


def _length_rejected(old):
    """Only a provider refusal of this unanswered clarification permits a fresh chat."""
    from services.text_task_service import TextTaskService
    reads = old.get("recovery_no_result_reads")
    events = old.get("_execution_timeline")
    if (not old.get("_listing_program") or not TextTaskService._stopped_missing_successor(old)
            or type(reads) is not int or reads < TextTaskService.UNRECOVERABLE_QUALIFIED_READS
            or not all(isinstance(e, dict) for e in events)
            or any(old.get(k) for k in ("_claim_id", "recovery_claim_id", "_recovery_claim_id",
                    "_text_account_handoff", "_supersedes_request_id", "manual_result",
                    "_archived_account_exit", "_send_hold", "_upstream_terminal", "_turn_end_evidence",
                    "content", "result", "data", "result_file_ids", "result_sediment_ids",
                    "_retry_cursor", "upstream_unfinished"))):
        return False
    if old.get("original_http_status") == 413:
        return _full_chat_http(old)
    if "_missing_successor_resume" in old:
        return False
    sent = [e for e in events if e.get("stage") in ("send_call_started", "response_headers_received",
                                                   "first_output", "artifact_saved", "stream_finished")]
    # Pacing records the first nonempty SSE line, even if it is the error
    # event itself. It proves transport activity, not a saved assistant answer.
    if [e["stage"] for e in sent] not in (
            ["send_call_started", "response_headers_received", "stream_finished"],
            ["send_call_started", "response_headers_received", "first_output", "stream_finished"]):
        return False
    stream = sent[-1]
    return (sent[1].get("status_code") == 200 and stream.get("sse_error_event") is True
            and stream.get("sse_parse_errors") == 0 and stream.get("stream_end") == "consumer_closed"
            and isinstance(stream.get("upstream_error"), dict)
            and stream["upstream_error"].get("message") == _FULL_CHAT)


def _unsent_length_child(child, original):
    marker = child.get("_text_account_handoff") or {}
    return (marker.get("mode") == "unavailable_new_session"
            and marker.get("original_request_id") == original["request_id"]
            and marker.get("child_request_id") == child["request_id"]
            and child.get("_listing_program") == original.get("_listing_program")
            and child.get("_product_work_key") == original.get("_product_work_key")
            and child.get("_product_work") == original.get("_product_work")
            and child.get("provider_account_identity") == original["provider_account_identity"]
            and child.get("status") == "failed" and child.get("upstream_outcome") == "not_sent"
            and child.get("error_code") == "CHAT_SUPERSEDE_ORIGINAL_FOUND"
            and child.get("_submission_started") is False
            and not any(child.get(k) for k in ("conversation_id", "content", "_executing", "_turn_reserved")))


def use_late_clarification(store, db, owner, child, previous, result, now):
    """The last pre-send read found the original terminal answer. Keep both
    request records, but continue in the only chat that actually exists."""
    from services.product_work import _save, current_product_session
    from services.text_task_service import TextTaskService
    key = child["_product_work_key"]
    parent = _active_parent(store, db, None, key, child["_listing_program"])
    state = store.runtime(db, _PROGRAM + key)
    rid = previous["request_id"]
    original = store.read_receipt(db, "text", owner, rid)
    if (not parent or not state or state.get("status") != "waiting" or state.get("owner") != owner
            or not state.get("turns") or state["turns"][-1]["step"] != _CLARIFY
            or _turn_ids(state["turns"][-1]) != [rid, child["request_id"]]
            or child["request_id"] != _text_handoff_id(state, rid)
            or parent.get("members") != _program_members(state)
            or not original or {**original, "_length_transfer":previous.get("_length_transfer")} != previous
            or not _length_rejected(original) or not _unsent_length_child(child, original)
            or not current_product_session(parent, child)
            or (parent.get("active_session") or {}).get("request_id") != child["request_id"]):
        return
    retired = parent.get("retired_sessions") or []
    if (len(retired) != 1 or retired[0].get("request_id") != rid
            or retired[0].get("archive_status") != "pending"):
        return
    users = _clarification_users(original)
    winner = (result.get("_turn_end_evidence") or {}).get("request_message_id")
    if winner not in users:
        return
    recovered, error, *_ = TextTaskService._safe_recovery_result(result, {**original, "request_message_id":winner})
    if error or not recovered or not recovered.get("_turn_end_evidence"):
        return
    restored = {**original, **recovered, "status":"succeeded", "upstream_outcome":"completed",
                "error_code":None, "waiting":None, "recovery_next_at":None, "recovery_reason":None,
                "upstream_unfinished":False, "_upstream_terminal":True, "updated_at":now, "finished_at":now}
    if len(users)>1:
        source = "original" if winner == users[0] else "replacement" if winner == users[-1] else "previous"
        restored["_missing_successor_resume"] = {**original["_missing_successor_resume"],
            "state":"recovered", "result_source":source, "recovered_at":now}
    if not _finished(restored, "text", key, state, state["turns"][-1]):
        return
    active = parent["active_session"]
    active.update(request_id=rid, session_epoch=active["session_epoch"] + 1,
                  client_conversation_id=original["client_conversation_id"],
                  provider_binding_id=original["provider_binding_id"])
    parent.pop("retired_sessions")
    _save(store, db, parent)
    store.update_text_result(db, owner, rid, restored)
    on_saved(db, "text", owner, rid, restored, store)


def unused_clarification(store, db, parent, members):
    """Exclude only the never-sent chat whose exact original produced the saved answer."""
    if (not parent.get("_listing_program") or not any(
            row.get("error_code") == "CHAT_SUPERSEDE_ORIGINAL_FOUND" for _, row in members)):
        return set()
    key = parent["key"]
    state = store.runtime(db, _PROGRAM + key)
    if (not state or state.get("id") != parent["_listing_program"]
            or state.get("status") not in {"completed", "skipped"} or parent["members"] != _program_members(state)):
        return set()
    i = len(state["procurement_turns"])
    if len(state["turns"]) <= i:
        return set()
    turn = state["turns"][i]
    if (turn["step"] != _CLARIFY or len(_turn_ids(turn)) != 2 or turn.get("winner_id") != turn["rid"]):
        return set()
    original = _turn_result(store, db, key, state, turn)
    if (_finished(original, "text", key, state, turn) and original["request_id"] == turn["rid"]
            and turn.get("proof") == _proof(original, "text")):
        return {_turn_ids(turn)[1]}
    return set()


def archived_chat_source(store, db, parent):
    """A saved answer in the new chat settles only its rejected question.

    Both chats still require their own ordinary archive acknowledgements.
    """
    if (not parent.get("_listing_program") or parent.get("outcome") != "completed"
            or parent.get("results_saved") is not True or not parent.get("retired_sessions")):
        return None
    key = parent["key"]
    state = store.runtime(db, _PROGRAM + key)
    if (not state or state.get("id") != parent["_listing_program"]
            or state.get("status") not in {"completed","skipped"}):
        return None
    return _resolved_clarification(store, db, parent, state)


def _resolved_clarification(store, db, parent, state, *, verified_rows=None):
    if not parent.get("retired_sessions"):
        return None
    i = len(state["procurement_turns"])
    if len(state["turns"]) <= i:
        return None
    key = parent["key"]
    turn = state["turns"][i]
    ids = _turn_ids(turn)
    if (turn["step"] != _CLARIFY or len(ids) != 2
            or not any(item["request_id"] == ids[0] and item.get("archive_status") in {"pending","confirmed"}
                       for item in parent["retired_sessions"])):
        return None
    original = store.read_receipt(db, "text", parent["owner"], ids[0])
    if not original or not _length_rejected(original):
        return None
    child = verified_rows[i] if verified_rows is not None else _turn_result(store, db, key, state, turn)
    if (_finished(child, "text", key, state, turn) and turn.get("proof") == _proof(child, "text")
            and child["provider_account_identity"] == original["provider_account_identity"]
            and child["conversation_id"] != original["conversation_id"]):
        return ids[0]
    return None


def _text_handoff_id(state, rid):
    return str(uuid.uuid5(uuid.UUID(state["id"]), "text-handoff/" + rid))


def _retained_message(state, entry, descriptor, parts, retained):
    """Recheck the signed turn under the same rules as adoption, then use its exact message."""
    from services.listing_program_adoption import same_original_message
    original = retained["messages"][-1]
    expected = {"role": "user", "content": parts}
    adopted = (state.get("adopted_first") is True and entry["stage"] == "procurement"
               and "prepared_input_hash" not in entry and len(retained["messages"]) == 1)

    def matches():
        return original == expected or adopted and same_original_message(original, expected)

    # Earlier requests used bare image labels. A later turn can use numbered labels.
    if not matches():
        _require("prepared_input_hash" not in entry)
        _format_chat_parts(parts, descriptor)
        _require(matches())
    return original


def queued_handoff_context(store, db, owner, old, parent, child_id=None, *, departed=False, length=False):
    """Rebuild only this program's proved, completed steps as passive context."""
    from services.product_work import _cancel_unsent_eligible, _cancelled_unsent_step
    from services.task_store import _send_hold_eligible
    key = old.get("_product_work_key")
    state = store.runtime(db, _PROGRAM + key) if key else None
    indices = [i for i, item in enumerate((state or {}).get("turns", []))
               if old.get("request_id") in (item.get("quota_ids") or [item.get("rid")])]
    _require(state and state.get("owner") == owner and state.get("status") in ({"waiting", "ready", "completed", "skipped"} if child_id else {"waiting"})
             and state.get("id") == old.get("_listing_program") == parent.get("_listing_program")
             and parent.get("key") == key and parent.get("owner") == owner
             and parent.get("source") == old.get("_source") == _SOURCE
             and parent.get("product_ref") == state.get("ref")
             and old.get("_product_work", {}).get("product_ref") == state.get("ref")
             and parent.get("state") in ({"active", "closing", "completed"} if child_id else {"active"})
             and (child_id or admission_control(parent)["state"] == "active" and
                  (not parent.get("active_session") or retired_image_review_origin(store, db, parent, old, time.time())))
             and len(indices) == 1 and (child_id or indices[0] == len(state["turns"]) - 1)
             and state["turns"][indices[0]]["kind"] == "text"
             and parent.get("members") == _program_members(state))
    turn = state["turns"][indices[0]]
    _require(old.get("_product_work", {}).get("step_ref") == turn["step_ref"]
             and all(isinstance(old.get(k), str) and old[k] for k in
                     ("provider_binding_id", "provider_account_identity", "client_conversation_id", "model")))
    if length:
        _require(_length_rejected(old) and turn["stage"] == "diagnose" and turn["step"] == _CLARIFY
                 and old["request_id"] == turn["rid"] and indices[0] == len(state["procurement_turns"])
                 and _all_original_batches(state)
                 and not any(t.get("quota_ids") for t in state["turns"][:indices[0]])
                 and (turn.get("quota_ids") == [turn["rid"], child_id] and child_id == _text_handoff_id(state, turn["rid"])
                      if child_id else not turn.get("quota_ids") and admission_control(parent)["slot_held"]))
    elif child_id:
        member = dict(kind="text", owner=owner, request_id=old["request_id"], step_ref=turn["step_ref"])
        ids = turn.get("quota_ids") or []
        _require(old["request_id"] in ids and ids.index(old["request_id"]) + 1 < len(ids)
                 and ids[ids.index(old["request_id"]) + 1] == child_id
                 and _cancelled_unsent_step(store, db, parent, member, old, allow_historical=True))
    else:
        _require((turn.get("quota_ids") or [turn["rid"]])[-1] == old["request_id"])
        _require(_send_hold_eligible(old))
        if old["request_id"] != turn["rid"]:
            from services.text_account_handoff import validate
            validate(store, db, owner, old, time.time(), require_target_current=False, completed_read=True)
        _require(_cancel_unsent_eligible(old, archived_owner=owner if departed else None,
                                         program_handoff=old["request_id"] != turn["rid"]))
    prior = {**state, "turns": state["turns"][:indices[0]]}
    rows = _verify_chain(store, db, key, prior)
    _require(rows)
    envelope = store.load_input(state["input"])
    _require(_digest(envelope) == state["digest"] and envelope.get("program_id") == state["id"]
             and envelope.get("product_ref") == state["ref"])
    sources = _sources(envelope["media"], lazy=True)
    # Every shared answer can refer to this same large plan. Reuse just this
    # invocation's authenticated image order. Each step retains its own hash.
    verified_plan = (state["input"], state["digest"], envelope["product_ref"],
                     tuple(item["data"] for item in envelope["media"]))
    messages, refs, images = [], [], []
    screen = None
    for index, (entry, row) in enumerate(zip(prior["turns"], rows, strict=True)):
        descriptor = store.load_input(entry["descriptor"])
        _require(_digest(descriptor) == entry["descriptor_digest"])
        if "prepared_input_hash" in entry:
            # An adopted step retains its original prompt. Its descriptor
            # identifies the receipt and cannot be sent as a new request.
            original = store.read_receipt(db, entry["kind"], owner, entry["rid"])
            _require(original and original.get("_product_work_key") == key
                     and descriptor.get("originalRequestId") == entry["rid"]
                     and original.get("_listing_program") == state["id"])
            body = store.load_input(original["_input_ref"], verified_plan=verified_plan)
            if entry["kind"] == "image":
                from services.receipt_inputs import _request_hash
                _require(_request_hash(body["mode"], body["payload"]) == entry["prepared_input_hash"])
                item = envelope["input"]["procurement"]["preparedContent"]["steps"][-1]
                parts = _prompt_parts(body["payload"]["prompt"], _attachments(item, sources))
            else:
                from services.receipt_inputs import text_request_hash
                _require(text_request_hash(body) == entry["prepared_input_hash"]
                         and body["client_request_id"] == entry["rid"]
                         and len(body["messages"]) == 1 and body["messages"][0]["role"] == "user")
                parts = body["messages"][0]["content"]
        else:
            parts = _prompt_parts(descriptor["prompt"], _attachments(descriptor, sources))
        if entry["kind"] == "image":
            from services.image_thread import saved_image_bytes
            original = saved_image_bytes(row)
            _require(_hash(original) == entry["original_sha256"])
            mime = ("image/png" if original.startswith(b"\x89PNG\r\n\x1a\n") else
                    "image/jpeg" if original.startswith(b"\xff\xd8\xff") else
                    "image/webp" if original.startswith(b"RIFF") and original[8:12] == b"WEBP" else None)
            _require(mime is not None)
            raw = store.load_input(entry["rendered"])["data"]
            _require(_hash(raw) == entry["rendered_sha256"])
            ref = "pool-asset:" + entry["rid"]
            sources[("generated_main", ref)] = (entry["rendered_sha256"], entry["content_type"], raw)
            images.append(row["id"])
            messages.extend([{"role":"user", "content":parts},
                {"role":"user", "content":[{"type":"text", "text":"Saved image from the preceding step:"},
                    {"type":"image_url", "image_url":{"url":"data:" + mime + ";base64," + base64.b64encode(original).decode()}}]}])
            continue
        from services.text_task_service import TextTaskService
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, row["request_id"])).fetchone()
        retained = store.load_input(row["_input_ref"], verified_plan=verified_plan)
        _require(digest and TextTaskService._submission_identity(owner, retained) == (row["request_id"], digest[0]))
        if index == 0 and state.get("queued_selection") == "image-search-v2":
            from services.listing_program_adoption import _inputs, _same_initial_request, selected_message
            first = store.load_input(entry["original_descriptor"])
            slot = envelope["procurement_turns"][0]
            _require(_digest(first) == entry["original_descriptor_digest"]
                     and _same_initial_request(retained, _inputs(envelope, slot, first, sources, None)))
            message = selected_message(envelope, sources, descriptor)
        else:
            message = _retained_message(state, entry, descriptor, parts, retained)
        # Retained inputs are signed templates. Reconstruct what the chat
        # actually saw only after the original template and answer both match.
        if index == 0 and listing_screen.used(row):
            screen = (descriptor["prompt"], listing_screen.guided(row))
        if screen and index < len(state["procurement_turns"]):
            message, = listing_screen.project([message], screen[0], index, len(state["procurement_turns"]), guide=screen[1])
        messages.extend([message, {"role":"assistant", "content":row["content"]}])
        refs.append({"request_id":row["request_id"], "input_hash":digest[0],
                     "result_sha256":hashlib.sha256(row["content"].encode()).hexdigest()})
    body = store.load_input(old["_input_ref"], verified_plan=verified_plan)
    from services.text_task_service import TextTaskService
    digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, old["request_id"])).fetchone()
    _require(digest and TextTaskService._submission_identity(owner, body) == (old["request_id"], digest[0]))
    if length:
        step = store.load_input(turn["descriptor"])
        _require(_digest(step) == turn["descriptor_digest"] and step["stepId"] == _CLARIFY and not step.get("images")
                 and body["messages"] == [{"role":"user", "content":_prompt_parts(step["prompt"], [])}]
                 and body.get("product_work") == old["_product_work"] and not body.get("supersedes_request_id")
                 and old.get("_submission_parent_message_id") == rows[-1]["parent_message_id"]
                 and all(body.get(k) and body[k] == old.get(k) == rows[-1][k]
                         for k in (*_CURSOR, "client_conversation_id"))
                 and all(all(r.get(k) == old.get(k) for k in ("conversation_id", "provider_account_identity",
                             "provider_binding_id", "client_conversation_id")) for r in rows))
        # The signed input remains the historical template. Use the actual
        # last, shortened question alongside the verified original evidence.
        short = (old.get("_missing_successor_resume") or {}).get("question")
        if short:
            body = {**body, "messages":[{"role":"user","content":_prompt_parts(short, [])}]}
    if old["request_id"] != turn["rid"]:
        from services.text_account_handoff import validate
        validate(store, db, owner, old, time.time(), require_target_current=False, completed_read=True)
        # An existing child already carries the complete proved history.
        messages = []
        marker = old["_text_account_handoff"]
        refs, images = marker["context_refs"], marker["image_task_ids"]
    return {"messages":messages + body["messages"], "context_refs":refs, "image_task_ids":images,
            "thinking_effort":body.get("thinking_effort")}


def _view(state):
    return {"program_id": state["id"], "product_ref": state["ref"], "state": state["status"],
            "procurement_turns": state["procurement_turns"], **state["origin"],
            **({"adopted_first": True} if state.get("adopted_first") is True else {}),
            **({"queued_selection": state["queued_selection"]} if "queued_selection" in state else {}),
            "steps": [{"request_id": t["rid"], "kind": t["kind"], "stage": t["stage"],
                       "step_id": t["step"], "saved": "proof" in t} for t in state["turns"]],
            **({"code": state["code"]} if "code" in state else {})}


def _read_view(state):
    return {**_view(state), **({"activation_id": state["token"]} if state["status"] == "prepared" else {})}


def read(store, owner, ref):
    key = _name(owner, ref)
    with store.connect() as db:
        state = store.runtime(db, _PROGRAM + key)
        _require(state and state["owner"] == owner and state["ref"] == ref, "LISTING_PROGRAM_NOT_FOUND")
    return _read_view(state)



def program_notice(parent, state, tail_receipt, owner, source, organization_id):
    """Return only a scoped wakeup hint for a durably adopted program.

    This is not result verification or authority to send. The caller must
    produce released only for a prior hint on the same subscription.
    """
    try:
        if source != _SOURCE or not isinstance(parent, dict) or not isinstance(state, dict):
            return None
        ref, root = state['ref'], state['id']
        key = _name(owner, ref)
        origin, reservations, turns = state['origin'], state['procurement_turns'], state['turns']
        if (not _id(root) or not isinstance(origin, dict) or not _id(origin.get('source_job_id'))
                or not _id(origin.get('source_run_id'))
                or not isinstance(origin.get('source_payload_hash'), str)
                or not re.fullmatch('[a-f0-9]{64}', origin['source_payload_hash'])
                or not isinstance(state.get('digest'), str)
                or not re.fullmatch('[a-f0-9]{64}', state['digest'])
                or not isinstance(state.get('input'), str) or not state['input']
                or not isinstance(reservations, list) or not reservations
                or not isinstance(turns, list) or not turns):
            return None
        first = reservations[0]
        if (not isinstance(first, dict) or first.get('request_id') != root
                or first.get('step_id') not in ('source-facts', 'source-facts-batch:1')
                or first.get('step_ref') != f"direct-listing.procurement.source-facts:{origin['source_job_id']}:{first['step_id']}"
                or turns[0].get('kind') != 'text' or turns[0].get('rid') != root
                or turns[0].get('step') != first['step_id'] or turns[0].get('step_ref') != first['step_ref']):
            return None
        fairness = state['fairness']
        status = state['status']
        if (state.get('owner') != owner or parent.get('owner') != owner
                or parent.get('key') != key or parent.get('source') != source
                or parent.get('product_ref') != ref or parent.get('_listing_program') != root
                or parent.get('fairness') != fairness or not isinstance(fairness, dict)
                or fairness.get('organization_id') != organization_id
                or admission_control(parent)['state'] != 'active'
                or parent.get('members') != _program_members(state)
                or status not in ('waiting', 'ready', 'completed', 'skipped')):
            return None
        last = parent['members'][-1]
        if (not isinstance(tail_receipt, dict) or tail_receipt.get('_recovery_paused')
                or tail_receipt.get('_send_hold') or tail_receipt.get('_source') != source
                or tail_receipt.get('_product_work_key') != key
                or tail_receipt.get('_listing_program') != root
                or (tail_receipt.get('_product_work') or {}).get('product_ref') != ref
                or (tail_receipt.get('_product_work') or {}).get('step_ref') != last['step_ref']
                or (tail_receipt.get('_product_work') or {}).get('fairness') != fairness
                or (tail_receipt.get('request_id') if last['kind'] == 'text' else tail_receipt.get('id')) != last['request_id']):
            return None
        if status in ('waiting', 'ready'):
            if parent.get('state') not in ('active', 'queued') or parent.get('outcome') is not None:
                return None
        else:
            if (parent.get('state') not in ('active', 'closing', 'completed')
                    or not isinstance(state.get('output'), str) or not state['output']
                    or not isinstance(state.get('output_digest'), str)
                    or not re.fullmatch('[a-f0-9]{64}', state['output_digest'])
                    or (parent.get('state') in ('closing', 'completed') and
                        (parent.get('outcome') != 'completed' or parent.get('results_saved') is not True))):
                return None
        notice = {'program_id': root, 'product_ref': ref, 'state': status}
        # A product adopted while Content was already in progress has a
        # separate local owner. Address the last original Content write,
        # even after the pool has moved on to a new physical request.
        prepared = next((turn for turn in reversed(turns)
                         if turn.get('prepared_input_hash') and turn.get('stage') != 'procurement'), None)
        if prepared:
            names = {'gallery': 'gallery.review', 'attributes': 'content.attributes',
                     'copy': 'content.copy', 'image': 'content.image'}
            stage = prepared['stage']
            prefix = f'direct-listing.{names[stage]}:'
            write = prepared['step_ref'].removeprefix(prefix)
            if (not prepared['step_ref'].startswith(prefix) or not _id(write)
                    or not re.fullmatch('[a-f0-9]{64}', prepared['prepared_input_hash'])
                    or prepared['kind'] != ('image' if stage == 'image' else 'text')
                    or (stage != 'image' and write != prepared['rid'])):
                return None
            notice['prepared_content_write_id'] = write
        return notice
    except (AttributeError, KeyError, TypeError, ValueError, WorkLifecycleError):
        return None


def _picture(raw):
    _require(isinstance(raw, str))
    split = re.fullmatch(r"data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=]+)", raw)
    _require(split)
    data = base64.b64decode(split[2], validate=True)
    _require(data and len(data) <= 20 * 1024 * 1024)
    return split[1], data


def _sources(media, *, lazy=False):
    _require(type(media) is list and media)
    lookup = {}
    for image in media:
        _require(type(image) is dict and set(image) == {"sourceImageRef", "url", "sha256", "data"})
        key = (image["sourceImageRef"], image["url"])
        _require(all(isinstance(v, str) and v.strip() for v in key) and key not in lookup)
        if lazy:
            # The entire frozen envelope was validated on creation and its
            # digest is checked on every continuation. Decode only pictures
            # actually referenced by a step, then recheck that picture.
            lookup[key] = (image["sha256"], None, image["data"])
        else:
            mime, data = _picture(image["data"])
            _require(_hash(data) == image["sha256"], "LISTING_INPUT_IMAGE_MISMATCH")
            lookup[key] = (image["sha256"], mime, data)
    return lookup


def _validate(owner, envelope):
    _require(type(envelope) is dict and set(envelope) == {
        "program_id", "product_ref", "fairness", "client_conversation_id",
        "text_model", "copy_model", "copy_effort", "image_model", "image_conversation_model",
        "image_size", "input", "media", "procurement_turns",
    })
    ref = envelope["product_ref"]
    key = _name(owner, ref)
    _require(_id(envelope["program_id"])
             and envelope["client_conversation_id"] == "direct-listing-product:" + ref
             and envelope["image_model"] == "gpt-image-2"
             and envelope["image_size"] == "1152x1536"
             # Old plans pinned Instant. New image conversations use the selected recognition model.
             and envelope["image_conversation_model"] in ("gpt-5-6-instant", envelope["text_model"])
             and envelope["copy_effort"] == ("high" if envelope["copy_model"] == "gpt-5-6-thinking" else "standard")
             and all(isinstance(envelope[key], str) and re.fullmatch(
                 r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", envelope[key])
                 and not re.match(r"(?:auto$|(?:gpt-image|codex)(?:-|$))", envelope[key], re.I)
                 for key in ("text_model", "copy_model")))
    normalize_product_work(dict(product_ref=ref, step_ref="listing", fairness=envelope["fairness"]))
    _require(type(envelope["input"]) is dict and type(envelope["input"].get("content")) is dict)
    job = envelope["input"]["content"]
    _require(_id(job.get("jobId")) and _id(job.get("runId"))
             and isinstance(job.get("payloadHash"), str) and re.fullmatch("[a-f0-9]{64}", job["payloadHash"]))
    turns = envelope["procurement_turns"]
    _require(type(turns) is list and turns)
    for i, turn in enumerate(turns):
        step = "source-facts" if i == len(turns) - 1 else f"source-facts-batch:{i + 1}"
        _require(type(turn) is dict and set(turn) == {"request_id", "step_ref", "step_id"}
                 and _id(turn["request_id"]) and turn["step_id"] == step
                 and turn["step_ref"] == f"direct-listing.procurement.source-facts:{job['jobId']}:{step}")
    _require(turns[0]["request_id"] == envelope["program_id"]
             and len(set(turn["request_id"] for turn in turns)) == len(turns))
    _sources(envelope["media"])
    return key


def _reservation(owner, ref, first):
    return {"state": "program_turn", "owner": owner, "product_ref": ref, "first": first}


def require_registration(permit, owner, rid):
    token = _registering.get()
    _require(token and permit == _reservation(owner, token["state"]["ref"], token["state"]["id"])
             and token["entry"]["rid"] == rid and token["entry"]["stage"] == "procurement"
             and token["state"]["owner"] == owner)


def prepare(store, owner, envelope):
    """Freeze without starting a turn. Repeated delivery can only read the same plan."""
    key = _validate(owner, envelope)
    source = envelope["input"].get("procurement")
    _require(not isinstance(source, dict) or "preparedContent" not in source)
    from services.listing_sequence import _group_scope
    from services.original_procurement import _scope_key
    fingerprint = _digest(envelope)
    record = _PROGRAM + key

    def existing(prior):
        _require(prior["digest"] == fingerprint and prior["owner"] == owner and not prior.get("adopted_first"))
        return _read_view(prior)

    # A replay only needs the receipt, even if there is no space for a second
    # full copy. On a miss the original transaction still resolves races.
    with store.connect() as db:
        prior = store.runtime(db, record)
    if prior is not None:
        return existing(prior)
    # Keep the media-heavy file ASCII. A single emoji in the metadata would
    # otherwise make Python's JSON reader allocate four bytes per base64 byte.
    name = store.save_input(envelope, listing_media=True)
    try:
        with store.transaction() as db:
            prior = store.runtime(db, record)
            if prior is not None:
                return existing(prior)
            else:
                _require(store.runtime(db, key) is None
                         and store.runtime(db, _group_scope(owner, envelope["product_ref"])) is None)
                turns = envelope["procurement_turns"]
                reservation = _reservation(owner, envelope["product_ref"], envelope["program_id"])
                for turn in turns:
                    rid = turn["request_id"]
                    _require(store.runtime(db, _scope_key(rid)) is None and
                             not db.execute("SELECT 1 FROM requests WHERE id=? LIMIT 1", (rid,)).fetchone())
                    store.set_runtime(db, _scope_key(rid), reservation)
                job = envelope["input"]["content"]
                current = dict(id=envelope["program_id"], owner=owner, ref=envelope["product_ref"],
                               origin=dict(source_job_id=job["jobId"], source_run_id=job["runId"],
                                           source_payload_hash=job["payloadHash"]),
                               procurement_turns=turns,
                               client=envelope["client_conversation_id"], fairness=envelope["fairness"],
                               token=secrets.token_hex(16), status="prepared", turns=[],
                               input=name, digest=fingerprint)
                store.set_runtime(db, record, current)
        return _read_view(current)
    finally:
        _clean(store, name, record, "input")


def _clean(store, name, record, field):
    # Never remove a retained original when a commit acknowledgement was lost.
    with store.connect() as db:
        saved = store.runtime(db, record) or {}
    if all(record.get(field) != name for record in
           (saved, saved.get("previous_procurement", {}), saved.get("previous_clarification", {}),
            saved.get("previous_content", {}))) and not any(
            name in (turn.get("descriptor"), turn.get("rendered")) for turn in saved.get("turns", [])):
        (store.input_dir / name).unlink(missing_ok=True)


def activate(store, owner, ref, program_id, activation_id):
    key = _name(owner, ref)
    with store.transaction() as db:
        current = store.runtime(db, _PROGRAM + key)
        _require(current and current["owner"] == owner and current["ref"] == ref and current["id"] == program_id
                 and isinstance(activation_id, str) and secrets.compare_digest(activation_id, current["token"]))
        if current["status"] == "prepared":
            _require(store.runtime(db, key) is None and not current["turns"])
            current["status"] = "ready"
            _notify(store, db, key, current)
        return _view(current)


def _evidence(store, state, envelope, receipts, instant):
    extra = {"queuedSelection": state["queued_selection"]} if "queued_selection" in state else {}
    if "market" in state:
        market = store.load_input(state["market"])
        _require(_digest(market) == state["market_digest"], "LISTING_MARKET_RECEIPT_CHANGED")
        extra["market"] = market
    return {**extra, "input": envelope["input"], "receipts": receipts, "evaluatedAt": instant,
            "identity": {"productRef": state["ref"], "fairness": state["fairness"]},
            "images": [{k: img[k] for k in ("sourceImageRef", "url", "sha256")}
                       for img in envelope["media"]]}


def certificate(store, owner, ref):
    """Prove what actually completed. A read may never render a missing asset."""
    key = _name(owner, ref)
    with store.connect() as db:
        # An archived handoff may be the first read after restart. Only a
        # read-only snapshot may refresh the account view during verification.
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        state = store.runtime(db, _PROGRAM + key)
        _require(state and state["owner"] == owner and state["ref"] == ref
                 and state["status"] in ("completed", "skipped"))
        if "delivered" in state:
            raise WorkLifecycleError("LISTING_PROGRAM_MATERIAL_RELEASED", 410)
        rows = _verify_chain(store, db, key, state)
        _require(all(item["kind"] != "image" or item.get("rendered") for item in state["turns"]))
    result = store.load_input(state["output"])
    envelope = store.load_input(state["input"])
    _require(_digest(result) == state["output_digest"] and result["state"] == state["status"]
             and _digest(envelope) == state["digest"] and envelope["product_ref"] == ref)
    receipts = _history(store, key, state, rows, {}, None)
    if state["status"] == "completed":
        _approved_images(state, result, receipts)
    view = _view(state)
    for step, row, entry in zip(view["steps"], rows, state["turns"], strict=True):
        if entry["kind"] == "image":
            step["original_sha256"] = entry["original_sha256"]
        step.update({k: row[k] for k in _CURSOR}, terminal=True)
        actual = row.get("request_id") if entry["kind"] == "text" else row.get("id")
        if actual != entry["rid"]:
            _require(entry.get("winner_id") == actual and actual in _turn_ids(entry)
                     and row.get("client_conversation_id"))
            retired = entry["kind"] == "image" and bool(entry.get("retired_image_id"))
            _require(retired or entry.get("quota_ids"))
            proof = {"kind": "retired_account_unsent_image" if retired else
                     "queued_unsent_handoff" if entry["kind"] == "text" else "confirmed_image_quota",
                     "original_unsent": bool(retired or entry["kind"] == "text")}
            if retired and actual != entry["retired_image_id"]:
                _require(entry.get("quota_ids") and entry["quota_ids"][0] == entry["retired_image_id"]
                         and actual in entry["quota_ids"])
                proof.update(quota_original_id=entry["retired_image_id"], quota_winner_id=actual)
            if entry["kind"] == "text":
                previous = entry["quota_ids"][-2]
                _require(actual == entry["quota_ids"][-1]
                         and row.get("_text_account_handoff", {}).get("original_request_id") == previous)
                proof["previous_request_id"] = previous
                if row["_text_account_handoff"].get("mode") == "unavailable_new_session":
                    _require(entry["step"] == _CLARIFY and len(entry["quota_ids"]) == 2)
                    proof.update(kind="conversation_length_rejected", original_unsent=False)
            step.update(resolved_request_id=actual, client_conversation_id=row["client_conversation_id"],
                        replacement_proof=proof)
    # Caller replays the rule evidence separately. Keep the transport's
    # immutable model choices out of the calculator's input schema.
    settings = {name: envelope[name] for name in (
        "text_model", "copy_model", "copy_effort", "image_model", "image_conversation_model", "image_size")}
    return {**view, "result": result, "model_settings": settings,
            "evidence": _evidence(store, state, envelope, receipts, state["evaluated_at"])}


def _calculated_image(store, key, state, position, row, descriptor, rules):
    from services.image_thread import saved_image_bytes
    original = saved_image_bytes(row)
    item = state["turns"][position]
    profile = descriptor["context"]["poolWatermarkProfile"]
    _require(profile in ("none", "hair_accessory", "balloon"))
    if not item.get("rendered"):
        _require(rules is not None)
        rendered = rules("image", {"original": base64.b64encode(original).decode(), "watermarkProfile": profile})
        raw = base64.b64decode(rendered["bytes"], validate=True)
        _require(rendered["originalSha256"] == _hash(original) and raw and _hash(raw) == rendered["sha256"]
                 and rendered["contentType"] in ("image/jpeg", "image/png") and rendered["watermarkProfile"] == profile)
        name = store.save_input(dict(data=raw))
        try:
            with store.transaction() as db:
                live = store.runtime(db, _PROGRAM + key)
                _require(live == state and _current_rows(store, db, key, live) is not None)
                item.update(rendered=name, rendered_sha256=rendered["sha256"], original_sha256=_hash(original),
                            content_type=rendered["contentType"])
                store.set_runtime(db, _PROGRAM + key, state)
        finally:
            _clean(store, name, _PROGRAM + key, "output")
    raw = store.load_input(item["rendered"])["data"]
    _require(_hash(raw) == item["rendered_sha256"] and _hash(original) == item["original_sha256"])
    asset = dict(reference="pool-asset:" + item["rid"], sourceImageRef=descriptor["context"]["sourceImageRef"],
                 contentType=item["content_type"], watermarkProfile=profile, sha256=_hash(raw))
    return asset, raw


def _approved_images(state, result, receipts):
    """The immutable material selects a subset of renders. Rejected drafts stay private."""
    images = result["material"]["content"]["images"]
    _require(type(images) is list and images)
    indexed = {t["step"]: (index, t) for index, t in enumerate(state["turns"])}
    _require(len(indexed) == len(state["turns"]) == len(receipts))
    approved = set()
    for chosen in images:
        pos, item = indexed[chosen["imageStepId"]]
        review_pos, review = indexed[chosen["reviewStepId"]]
        asset = chosen["asset"]
        reference = "pool-asset:" + item["rid"]
        judgment = chosen["review"]
        _require(item["kind"] == "image" and item["stage"] == "image" and item["rid"] not in approved
                 and pos < review_pos and review["kind"] == "text" and review["stage"] == "image_review"
                 and asset == receipts[pos]["asset"] and asset["reference"] == reference
                 and asset["sha256"] == item["rendered_sha256"]
                 and receipts[review_pos]["descriptor"]["context"]["generatedAssetReference"] == reference
                 and all(judgment.get(k) is True for k in (
                     "title_rendered", "product_matches_source", "quantity_matches_sale_spec", "aspect_ratio_3_4"))
                 and all(isinstance(judgment.get(k), str) and judgment[k].strip() for k in ("evidence", "rendered_title")),
                 "LISTING_PROGRAM_IMAGE_NOT_APPROVED")
        approved.add(item["rid"])
    return approved


def asset_bytes(store, owner, ref, rid, original=False):
    """Read only the exact pair selected for delivery, never render on a read."""
    from services.image_thread import saved_image_bytes
    key = _name(owner, ref)
    with store.connect() as db:
        db.execute("BEGIN")
        state = store.runtime(db, _PROGRAM + key)
        _require(state and state["owner"] == owner and state["ref"] == ref and state["status"] == "completed")
        if "delivered" in state:
            if not original:
                raise WorkLifecycleError("LISTING_PROGRAM_MATERIAL_RELEASED", 410)
            saved = state["delivered"]["originals"].get(rid)
            matches = [t for t in state["turns"] if t["kind"] == "image" and t["rid"] == rid]
            _require(saved and len(matches) == 1 and matches[0]["original_sha256"] == saved,
                     "LISTING_PROGRAM_IMAGE_NOT_FOUND")
            # Delivery verified the original-to-winner chain before retiring
            # its inputs. Read that exact image by id, never select again.
            winner = matches[0].get("winner_id", rid)
            _require(winner in _turn_ids(matches[0]))
            row = store.read_receipt(db, "image", owner, winner)
            _require(_finished(row, "image", key, state, matches[0])
                     and row["id"] == winner and row["owner_id"] == owner)
            data = saved_image_bytes(row)
            _require(_hash(data) == saved)
            return data
        result = store.load_input(state["output"])
        _require(_digest(result) == state["output_digest"] and result["state"] == "completed")
        selected = [image for image in result["material"]["content"]["images"]
                    if image["asset"]["reference"] == "pool-asset:" + rid]
        _require(len(selected) == 1, "LISTING_PROGRAM_IMAGE_NOT_FOUND")
        chosen = selected[0]
        matches = [t for t in state["turns"] if t["kind"] == "image" and t["rid"] == rid
                   and t["step"] == chosen["imageStepId"] and t.get("rendered")]
        _require(len(matches) == 1 and chosen["asset"]["sha256"] == matches[0]["rendered_sha256"],
                 "LISTING_PROGRAM_IMAGE_NOT_FOUND")
        item = matches[0]
        row = _turn_result(store, db, key, state, item)
        _require(_finished(row, "image", key, state, item) and _proof(row, "image") == item["proof"])
    if original:
        data = saved_image_bytes(row)
        _require(_hash(data) == item["original_sha256"])
    else:
        data = store.load_input(item["rendered"])["data"]
        _require(_hash(data) == item["rendered_sha256"])
    return data


def _history(store, key, state, rows, sources, rules):
    receipts = []
    for position, (entry, row) in enumerate(zip(state["turns"], rows, strict=True)):
        descriptor = store.load_input(entry["descriptor"])
        _require(entry["descriptor_digest"] == _digest(descriptor) and entry["step"] == descriptor["stepId"]
                 and entry["stage"] == descriptor["stage"])
        answer = dict(stepId=entry["step"], descriptor=descriptor, savedAt=entry["savedAt"])
        if entry["kind"] == "image":
            asset, raw = _calculated_image(store, key, state, position, row, descriptor, rules)
            answer.update(asset=asset, result={k: asset[k] for k in ("sourceImageRef", "reference", "sha256")})
            sources[("generated_main", asset["reference"])] = (asset["sha256"], asset["contentType"], raw)
        else:
            answer["result"] = row["content"]
        receipts.append(answer)
    return receipts


def _attachments(step, sources):
    _require(type(step.get("images")) is list and len(step["images"]) <= 32)
    media = []
    for ref in step["images"]:
        key = ref["sourceImageRef"], ref["url"]
        _require(key in sources, "LISTING_ORIGINAL_IMAGE_MISSING")
        digest, mime, data = sources[key]
        _require(ref.get("sha256") == digest, "LISTING_ORIGINAL_IMAGE_CHANGED")
        if mime is None:
            mime, data = _picture(data)
            _require(_hash(data) == digest, "LISTING_INPUT_IMAGE_MISMATCH")
            sources[key] = (digest, mime, data)
        media.append((key[0], mime, data))
    return media


def _format_chat_parts(parts, step):
    # Chat joins text fragments without a separator and sends the pictures
    # in a list. Preserve their position even for adjacent similar labels.
    for index, part in enumerate(parts[1::2], 1):
        part["text"] = f'\nAttached image {index}: {json.dumps(part["text"], ensure_ascii=False)}'
    # Only these two prompts leave required fields such as evidence and
    # repairOfStepId to a separate schema the chat transport cannot see.
    schema = step.get("outputSchema")
    if (step["stage"] not in ("image_review", "diagnose") or step["stepId"] == _CLARIFY
            or not isinstance(schema, dict) or not schema.get("required")):
        return
    instruction = ("Describe the visible evidence in the evidence field." if step["stage"] == "image_review"
                   else "Use the exact failed step ID and error code. Give a concrete correction in one line.")
    parts.append({"type": "text", "text": "\n" + instruction + " Return only JSON matching this response schema:\n"
                  + json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)})


def _prompt_parts(prompt, media):
    content = [{"type": "text", "text": prompt}]
    for label, mime, raw in media:
        content.extend([{"type": "text", "text": label},
                        {"type": "image_url", "image_url": {
                            "url": "data:" + mime + ";base64," + base64.b64encode(raw).decode()}}])
    return content


def _submit(text, images, key, state, step, sources, envelope, cursor):
    from services.content_filter import check_request
    store = text.store
    _require(type(step) is dict and step.get("stage") in _STEP_KINDS
             and isinstance(step.get("prompt"), str) and step["prompt"].strip()
             and isinstance(step.get("stepId"), str) and 0 < len(step["stepId"]) <= 200
             and all(t["step"] != step["stepId"] for t in state["turns"]))
    _require(step["stage"] != "image" or cursor)
    media = _attachments(step, sources)
    check_request(step["prompt"])
    position = len(state["turns"])
    turns = state["procurement_turns"]
    if step["stepId"] == _CLARIFY:
        _require(position == len(turns) and _all_original_batches(state) and step["stage"] == "diagnose"
                 and not media and cursor and "market" not in state)
    if position < len(turns):
        reserved = turns[position]
        _require(step["stage"] == "procurement" and step["stepId"] == reserved["step_id"])
        rid, step_ref = reserved["request_id"], reserved["step_ref"]
    else:
        _require(step["stage"] != "procurement")
        rid = str(uuid.uuid5(uuid.UUID(state["id"]), key + "/" + step["stepId"]))
        step_ref = step["stepId"]
    work = normalize_product_work(dict(product_ref=state["ref"], step_ref=step_ref, fairness=state["fairness"]))
    kind = "image" if step["stage"] == "image" else "text"
    name = store.save_input(step)
    client = cursor.pop("client_conversation_id", state["client"])
    entry = dict(kind=kind, rid=rid, step=step["stepId"], step_ref=step_ref, stage=step["stage"], client=client,
                 descriptor=name, descriptor_digest=_digest(step))
    token = _registering.set(dict(entry=entry, key=key, state=state))
    try:
        _require(not text.admission._stop.is_set())
        if kind == "text":
            content = _prompt_parts(step["prompt"], media)
            frozen_group = position < len(turns) and "original_series_activation" in envelope
            if not frozen_group or "queued_selection" in state:
                _format_chat_parts(content, step)
            body = dict(client_request_id=rid, client_conversation_id=client, **cursor,
                        model=(envelope["copy_model"] if step["stage"] in ("attributes", "copy", "category")
                               else envelope["image_conversation_model"]
                               if step["stage"] == "diagnose" and step["stepId"] != _CLARIFY
                               else envelope["text_model"]),
                        thinking_effort=(envelope["copy_effort"] if step["stage"] in ("attributes", "copy", "category")
                                         else "standard"),
                        product_work=work,
                        messages=[{"role": "user", "content": content}])
            if frozen_group:
                from services.listing_program_adoption import original_group_turn
                body = original_group_turn(store, state, envelope, position, body)
            with locking_product_conversations([body], budget_seconds=0.2):
                text._submit_prepared(state["owner"], body, source=_SOURCE, _program_turn=True)
        else:
            _require(media and images is not None)
            identity = {"id": state["owner"], "role": "admin", "_trusted_source": _SOURCE,
                        "external_image_client": True}
            images.submit_edit(identity, client_task_id=rid, prompt=step["prompt"], model=envelope["image_model"],
                               upstream_model=envelope["image_conversation_model"], size=envelope["image_size"],
                               quality="high",
                               retain_conversation=True, client_conversation_id=client, **cursor,
                               product_work=work, images=[(raw, "source-" + str(i) + "." + mime[6:], mime)
                                                        for i, (_, mime, raw) in enumerate(media)])
    finally:
        _registering.reset(token)
        _clean(store, name, _PROGRAM + key, "descriptor")


def archive_parent(store, db, state):
    """Only the pool's saved terminal result can request its own normal close."""
    key = _name(state["owner"], state["ref"])
    pending = store.runtime(db, _READY + key)
    parent = store.runtime(db, key)
    _require(parent and parent.get("key") == key and parent.get("owner") == state["owner"]
             and parent.get("source") == _SOURCE and parent.get("_listing_program") == state["id"]
             and parent.get("fairness") == state["fairness"] and parent.get("version", 1) == 1
             and store.runtime(db, _PROGRAM + key) == state and state["turns"]
             and state["status"] in ("completed", "skipped")
             and pending and pending.get("id") == state["id"]
             and pending.get("tail") == _turn_ids(state["turns"][-1])[-1]
             and admission_control(parent)["state"] == "active"
             and [(row["kind"], row["owner"], row["request_id"], row["step_ref"]) for row in parent["members"]]
             == [(item["kind"], item["owner"], item["request_id"], item["step_ref"]) for item in _program_members(state)])
    rows = _verify_chain(store, db, key, state)
    resolved = _resolved_clarification(store, db, parent, state, verified_rows=rows)
    # Removal and the normal per-conversation archive work commit together.
    db.execute("DELETE FROM task_runtime WHERE name=?", (_READY + key,))
    return parent, resolved


def _archive_saved(text, images, state):
    from services.product_work import ProductWorkService
    result = text.store.load_input(state["output"])
    _require(_digest(result) == state["output_digest"] and result["state"] == state["status"])
    ProductWorkService(text, images, clock=text.clock)._close(
        None, state["ref"], expected_version=1, saved_program=state)
    return True


class MarketUnavailable(Exception):
    """The original price observation could not be refreshed. No AI retry."""


def _record_market(store, key, state, body, rules):
    # The original procurement answers must be complete. Revalidation in the
    # local reader derives a bounded set of exact SKUs; it never accepts URLs.
    extra = state["turns"][len(state["procurement_turns"]):]
    _require("market" not in state and _all_original_batches(state) and
             (not extra or len(extra) == 1 and extra[0]["kind"] == "text"
              and extra[0]["stage"] == "diagnose" and extra[0]["step"] == _CLARIFY))
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        _require(store.runtime(db, _PROGRAM + key) == state and _current_rows(store, db, key, state) is not None)
    try:
        value = rules("market", body)
        if type(value) is not dict or value.get("state") != "observed" or type(value.get("market")) is not dict:
            raise MarketUnavailable()
        market = value["market"]
        evaluated_at = _now()
        result = rules("next", {**body, "market": market, "evaluatedAt": evaluated_at})
        if (type(result) is not dict or result.get("state") not in ("next", "skipped") or
                result.get("state") == "next" and result["step"]["stage"] == "procurement"):
            # A changed specification or a stale read grants no new authority.
            raise MarketUnavailable()
    except Exception as exc:
        raise MarketUnavailable() from exc
    name = store.save_input(market)
    try:
        with store.transaction() as db:
            live = store.runtime(db, _PROGRAM + key)
            _require(live == state and _current_rows(store, db, key, live) is not None)
            state.update(market=name, market_digest=_digest(market))
            store.set_runtime(db, _PROGRAM + key, state)
    finally:
        _clean(store, name, _PROGRAM + key, "market")
    return result, evaluated_at


def advance_one(text, images, key, rules):
    """Process one acknowledged tail. The rules call holds no DB or account lock."""
    store = text.store
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        state = store.runtime(db, _PROGRAM + key)
        finish_only = state and state["status"] in ("completed", "skipped")
        review = _original_block(state)
        clarified = _blocked_clarification(state)
        gallery = _blocked_gallery(state)
        if finish_only:
            if not store.runtime(db, _READY + key):
                return False
        else:
            ready = {**state, "status": "ready"} if review or clarified or gallery else state
            rows = _current_rows(store, db, key, ready)
            if rows is None:
                return False
    if finish_only:
        return _archive_saved(text, images, state)
    if clarified:
        _clarification_block_inputs(store, state)
    if review or gallery:
        prior = store.load_input(state["output"])
        _require(prior == {"state": "blocked", "code": state["code"]} and _digest(prior) == state["output_digest"])
    envelope = store.load_input(state["input"])
    _require(_digest(envelope) == state["digest"] and envelope["product_ref"] == state["ref"]
             and envelope["program_id"] == state["id"])
    if gallery:
        adopted = envelope["input"].get("procurement", {}).get("preparedContent", {}).get("steps")
        if not adopted or adopted[-1].get("stage") != "gallery":
            return False
    sources = _sources(envelope["media"], lazy=True)
    receipts = _history(store, key, state, rows, sources, rules)
    now = _now()
    body = _evidence(store, state, envelope, receipts, now)
    result = rules("next", body)
    _require(type(result) is dict)
    if clarified and result != {"state": "skipped", "code": "NO_SUPPLIER_SELECTED"}:
        return False
    if gallery and result != _GALLERY_SKIP:
        return False
    if review:
        step = result.get("step")
        if (result.get("state") != "next" or type(step) is not dict or step.get("stage") != "diagnose"
                or step.get("stepId") != _CLARIFY or step.get("images") != []):
            return False
    if result.get("state") == "market_required":
        result, now = _record_market(store, key, state, body, rules)
    if result.get("state") == "next":
        cursor = {k: rows[-1][k] for k in (*_CURSOR, "client_conversation_id")} if rows else {}
        _submit(text, images, key, state, result["step"], sources, envelope, cursor)
        return True
    status = result.get("state")
    _require(status in ("skipped", "completed", "blocked"))
    if status == "completed":
        _require(rows and state["turns"][-1]["stage"] == "image_review" and result.get("material"))
        _approved_images(state, result, receipts)
    else:
        _require(isinstance(result.get("code"), str) and re.fullmatch("[A-Z_0-9]{1,140}", result["code"]))
    name = store.save_input(result)
    try:
        with store.transaction() as db:
            live = store.runtime(db, _PROGRAM + key)
            ready = {**live, "status": "ready"} if live and (clarified or gallery) else live
            _require(live == state and _current_rows(store, db, key, ready) is not None)
            if clarified:
                _clarification_block_inputs(store, live)
                # Preserve this distinct blocked decision without replacing an
                # earlier blocked procurement decision, if one exists.
                state["previous_clarification"] = {k: state[k] for k in ("code", "evaluated_at", "output", "output_digest")}
            if gallery:
                state["previous_content"] = {k: state.pop(k) for k in ("code", "evaluated_at", "output", "output_digest")}
            state.update(status=status, output=name, output_digest=_digest(result), evaluated_at=now)
            if "code" in result:
                state["code"] = result["code"]
            archive = bool(rows) and status in ("completed", "skipped")
            if archive:
                _notify(store, db, key, state)
            else:
                store.set_runtime(db, _PROGRAM + key, state)
                db.execute("DELETE FROM task_runtime WHERE name=?", (_READY + key,))
                _signal_program(db, key, state)
            if rows:
                # A crash before close resumes only the archive.
                _return_place(store, db, store.runtime(db, key))
    finally:
        _clean(store, name, _PROGRAM + key, "output")
    return _archive_saved(text, images, state) if archive else True


def _return_place(store, db, parent):
    """Return execution capacity, never the product's ownership of its history."""
    from services.product_work import _save
    parent["admission_control"] = {**admission_control(parent), "slot_held": False}
    _save(store, db, parent)


def ready_keys(store):
    # Keep the durable answer while paused. A standing marker would otherwise
    # bypass the executor's wait on every scan, including its own wakeups.
    # A first turn has no parent yet. Closing a saved result also needs
    # active admission, even when a restart intervenes before the close.
    with store.connect() as db:
        return [name[len(_READY):] for name, in db.execute(
            "SELECT m.name FROM task_runtime m "
            "JOIN task_runtime s ON s.name=?1 || substr(m.name,?2) "
            "LEFT JOIN task_runtime p ON p.name=substr(m.name,?2) "
            "WHERE m.name GLOB 'listing_advance:*' "
            "AND json_extract(s.value,'$.status') IN ('ready','completed','skipped') "
            "AND coalesce(json_extract(p.value,'$.admission_control.state'),'active')='active' "
            "ORDER BY (json_extract(m.value,'$.tail') IS NULL),m.rowid",
            (_PROGRAM, len(_READY) + 1))]


def retired_turn_id(original_id):
    """Stable physical child. The logical work and original id stay unchanged."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "internal:listing/retired-text/" + original_id))


def _legacy_retired_turn(store, db, key):
    from services.account_exit import covered_by_archive
    from services.text_account_handoff import review_handoff
    from services.task_store import _send_hold_eligible

    parent = store.runtime(db, key)
    if (not parent or parent.get("key") != key or parent.get("source") != _SOURCE
            or parent.get("state") not in ("active", "queued") or parent.get("_listing_program")
            or parent.get("results_saved")
            or admission_control(parent)["state"] != "active" or not parent.get("members")):
        return None
    tail = parent["members"][-1]
    owner = parent["owner"]
    if tail.get("kind") != "text" or tail.get("owner") != owner:
        return None
    old = store.read_receipt(db, "text", owner, tail["request_id"])
    if (not old or old.get("_listing_program") or old.get("_text_account_handoff")
            or old.get("_listing_first") and old.get("_listing_index") == 0
            or parent.get("_listing_series") and parent["_listing_series"] != old.get("_listing_first")
            or old.get("_source") != _SOURCE or old.get("_product_work_key") != key
            or old.get("request_id") != tail["request_id"] or old.get("_send_hold") or old.get("_recovery_paused")
            or old.get("status") != "queued" or not _send_hold_eligible(old)
            or "bound_account_unavailable" not in ((old.get("waiting") or {}).get("reasons") or ())
            or "earlier_group_request_unfinished" in ((old.get("waiting") or {}).get("reasons") or ())):
        return None
    if review_handoff(old):
        # The review can be bound to the replacement image account. Its
        # original copy and exact winner are checked before any handoff.
        if not parent.get("active_session"):
            return None
        return owner, old
    if parent.get("active_session") or not covered_by_archive(store, db, old, queued_owner=owner):
        return None
    return owner, old


def _legacy_waits(db):
    from services.account_exit import _key as archive_key
    from services.text_account_handoff import review_handoff
    from services.task_store import _CLAIM_METADATA, _CLAIM_STATUS

    if not db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'archived-exit:*' LIMIT 1").fetchone():
        return
    # The existing covering index omits answers and media. Only look up the
    # parent and the exact original on an archived, unavailable binding.
    rows = db.execute(f"SELECT {_CLAIM_METADATA} FROM requests INDEXED BY requests_claim_receipt_projection "
        f"WHERE {_CLAIM_STATUS}='queued' AND json_extract({_CLAIM_METADATA},'$._submission_started')=0 "
        f"AND json_extract({_CLAIM_METADATA},'$._source')='internal:listing' "
        f"AND json_extract({_CLAIM_METADATA},'$._listing_program') IS NULL "
        f"AND EXISTS (SELECT 1 FROM json_each({_CLAIM_METADATA},'$.waiting.reasons') "
        "WHERE value='bound_account_unavailable')")
    for raw, in rows:
        row = json.loads(raw)
        key = row.get("_product_work_key")
        if not key or not (review_handoff(row) or db.execute(
                "SELECT 1 FROM task_runtime WHERE name=?", (archive_key(row),)).fetchone()):
            continue
        parent = db.execute("SELECT 1 FROM task_runtime WHERE name=? AND json_extract(value,'$.state') "
            "IN ('active','queued') AND coalesce(json_extract(value,'$.admission_control.state'),'active')='active' "
            "AND json_extract(value,'$.members[#-1].request_id')=?", (key, row.get("request_id"))).fetchone()
        if parent:
            yield key


_LENGTH_ACCOUNT_FAILURES = ("CHAT_ACCOUNT_HANDOFF_ORIGINAL_CHANGED", "CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")


def waiting_text_keys(store):
    # First sends without a physical account belong to ordinary admission.
    # Only a bound queued turn can lose its model or need an account handoff.
    # A saved reply still needs its notification regardless of the binding.
    with store.connect() as db:
        return list(_legacy_waits(db)) + [name[len(_PROGRAM):] for name, in db.execute(
            "SELECT t.name FROM task_runtime t JOIN requests r "
            "ON r.owner=json_extract(t.value,'$.owner') AND r.id=coalesce("
            "json_extract(t.value,'$.turns[#-1].quota_ids[#-1]'),json_extract(t.value,'$.turns[#-1].rid')) "
            "JOIN task_runtime p ON p.name=substr(t.name,?) "
            "WHERE t.name GLOB 'listing_program:*' AND json_extract(t.value,'$.status')='waiting' "
            "AND coalesce(json_extract(p.value,'$.admission_control.state'),'active')='active' "
            "AND json_extract(t.value,'$.turns[#-1].kind')='text' "
            "AND (json_extract(r.receipt,'$.status')='queued' "
            "AND json_extract(r.receipt,'$._submission_started')=0 "
            "AND nullif(json_extract(r.receipt,'$.provider_account_identity'),'') IS NOT NULL "
            "AND nullif(json_extract(r.receipt,'$.provider_binding_id'),'') IS NOT NULL "
            "OR (json_type(r.receipt,'$._submission_started')='false' "
            "AND json_extract(t.value,'$.turns[#-1].step')='source-facts:clarify' "
            "AND json_array_length(json_extract(t.value,'$.turns[#-1].quota_ids'))=2 "
            "AND json_extract(p.value,'$.admission_control.slot_held')=1 "
            "AND (json_extract(r.receipt,'$.status')='failed' "
            "AND json_extract(r.receipt,'$.error_code') IN (?,?) "
            "AND json_extract(r.receipt,'$.upstream_outcome')='not_sent' "
            "OR json_extract(r.receipt,'$.status')='unknown' "
            "AND json_extract(r.receipt,'$.error_code')='CONVERSATION_OUTCOME_UNKNOWN' "
            "AND json_type(r.receipt,'$._claim_id')='text')) "
            "OR (json_extract(r.receipt,'$.status')='unknown' "
            "AND json_extract(r.receipt,'$.original_http_status')=422 "
            "AND json_extract(t.value,'$.turns[#-1].step')='source-facts:clarify' "
            "AND json_array_length(json_extract(t.value,'$.turns[#-1].quota_ids'))=2 "
            "AND json_extract(p.value,'$.admission_control.slot_held')=1) "
            "OR (json_extract(r.receipt,'$.status')='failed' "
            "AND (json_type(r.receipt,'$._missing_successor_resume') IS NULL OR ("
            "json_extract(r.receipt,'$._missing_successor_resume.state')='submitted' "
            "AND ((json_type(r.receipt,'$._missing_successor_resume.prior._missing_successor_resume') IS NULL "
            "AND json_type(r.receipt,'$._listing_original_read.checked_both')='true') "
            "OR json_extract(r.receipt,'$._missing_successor_resume.prior.original_upstream_error.code')='conversation_too_large') "
            "AND json_extract(t.value,'$.turns[#-1].step')='source-facts:clarify')) AND ("
            "(json_extract(r.receipt,'$.original_http_status')=413 "
            "OR EXISTS (SELECT 1 FROM json_each(r.receipt,'$._execution_timeline') stream "
            "WHERE json_extract(stream.value,'$.stage')='stream_finished' "
            "AND json_extract(stream.value,'$.upstream_error.message')=?)) "
            "AND json_extract(r.receipt,'$.recovery_reason')='REQUEST_MESSAGE_NOT_FOUND' "
            "AND json_extract(r.receipt,'$._attempt_reason')='ORIGINAL_REQUEST_MESSAGE_NOT_FOUND' "
            "AND json_extract(t.value,'$.turns[#-1].step')='source-facts:clarify' "
            "OR json_extract(t.value,'$.turns[#-1].step')='source-facts-batch:1' "
            "AND json_extract(r.receipt,'$._attempt_reason')='ORIGINAL_RESULT_NO_FINAL' "
            "AND EXISTS (SELECT 1 FROM json_each(r.receipt,'$._execution_timeline') stream "
            "WHERE json_extract(stream.value,'$.stage')='stream_finished' "
            "AND json_extract(stream.value,'$.upstream_error.message')=?))) "
            "OR json_extract(r.receipt,'$.status')='succeeded' "
            "AND (json_array_length(json_extract(t.value,'$.turns[#-1].quota_ids'))>1 "
            "OR (json_type(r.receipt,'$._turn_end_evidence')='object' "
            "AND json_type(r.receipt,'$._upstream_terminal') IS NULL)))",
            (len(_PROGRAM) + 1, *_LENGTH_ACCOUNT_FAILURES, _FULL_CHAT, listing_screen.MESSAGE_TOO_LONG))]


def additional_quota_checks(store, db, snapshot, rows, receipts, checks, now, *, groups_out=None,
                            prior_rounds=None, waits=None):
    """Include other explicitly depleted accounts in this program's metadata sweep."""
    from services.owned_accounts import _parse_observed_at
    from services.quota_wait import RECHECK_SECONDS, _zero, previous_round_index, round_unknown
    from services.task_store import _send_hold_eligible
    eligible = set()
    for kind, owner, rid, receipt in receipts:
        key = receipt.get("_product_work_key")
        if (kind != "text" or not key or not receipt.get("_listing_program")
                or receipt.get("_source") != _SOURCE or not _send_hold_eligible(receipt)):
            continue
        state, parent = store.runtime(db, _PROGRAM + key), store.runtime(db, key)
        try:
            valid = (isinstance(state, dict) and isinstance(parent, dict)
                     and state.get("owner") == parent.get("owner") == owner
                     and state.get("status") == "waiting" and parent.get("state") == "active"
                     and state.get("turns") and state["turns"][-1].get("kind") == "text"
                     and (state["turns"][-1].get("quota_ids") or [state["turns"][-1]["rid"]])[-1] == rid
                     and state.get("id") == parent.get("_listing_program") == receipt.get("_listing_program")
                     and parent.get("members") == _program_members(state)
                     and admission_control(parent)["state"] == "active")
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            continue
        eligible.add((kind, owner, rid))
    if not eligible:
        return
    accounts = {row.get("provider_account_identity"): row for row in rows}
    prior_index = previous_round_index(prior_rounds)
    previous = {group: set(members) for group, members in prior_index.items()}
    for request in snapshot.requests:
        if ((request.ref.kind, request.ref.owner, request.ref.request_id) not in eligible
                or request.route != "chat" or request.operation != "text" or not request.bound_account
                or request.ready_at is None or request.ready_at > now or not request.payload_saved
                or not request.send_count_valid or any(n.resource.startswith("product_admission_paused:") for n in request.needs)):
            continue
        cohort, complete, unknown = {}, True, False
        group = (request.model, request.operation, request.bound_account)
        pool_group = (request.model, request.operation, "\0program-pool")
        for offer in snapshot.offers:
            if (offer.route, offer.model, offer.operation) != ("chat", request.model, "text"):
                continue
            row = accounts.get(offer.account)
            if not row or row.get("managed_disabled") or row.get("status") in {"禁用", "异常"}:
                continue
            blocked = set(offer.ineligible_reasons) - {"model_limit_zero"}
            if row.get("status") == "限流":
                blocked.discard("account_disabled")
            stamp = _parse_observed_at(row.get("capacity_observed_at"))
            failed_retry = (bool(row.get("capacity_read_failed_at"))
                            and offer.account in (previous.get(group, set()) | previous.get(pool_group, set()))
                            and _zero(row, request.model, allow_read_failure=True))
            if blocked:
                if blocked & {"catalog_unavailable", "identity_not_unique"}:
                    complete = False
                continue
            if (offer.enabled or (not _zero(row, request.model) and not failed_retry)
                    or stamp is None or stamp.timestamp() > now):
                complete = False
                continue
            unknown = (unknown or failed_retry or round_unknown(prior_rounds, group, offer.account, row, index=prior_index)
                       or round_unknown(prior_rounds, pool_group, offer.account, row, index=prior_index))
            due = stamp.timestamp() + RECHECK_SECONDS
            cohort[offer.account] = due
            checks[offer.account] = min(checks.get(offer.account, due), due)
        if groups_out is not None and complete and cohort and request.bound_account in cohort:
            # All of these peers were verified by the existing program sweep.
            # Other programs with a different original binding share this
            # exact model and eligible account pool; strict non-program bound
            # work keeps its own group and is never granted a different turn.
            old = groups_out.get(group)
            entry = groups_out.setdefault(pool_group, {"deadlines": {}, "refs": [], "handled": []})
            entry["deadlines"].update(cohort)
            if request.ref not in entry.setdefault("handled", []):
                entry["handled"].append(request.ref)
            if old is not None:
                moved = [ref for ref in old["refs"] if (ref.kind, ref.owner, ref.request_id) in eligible]
                old["refs"] = [ref for ref in old["refs"] if ref not in moved]
                moved_handled = [ref for ref in old.get("handled", [])
                                 if (ref.kind, ref.owner, ref.request_id) in eligible]
                old["handled"] = [ref for ref in old.get("handled", []) if ref not in moved_handled]
                entry["handled"].extend(ref for ref in moved_handled if ref not in entry["handled"])
                entry["refs"].extend(ref for ref in moved if ref not in entry["refs"])
                other = any(r.route == "chat" and (r.model, r.operation, r.bound_account) == group
                            and (r.ref.kind, r.ref.owner, r.ref.request_id) not in eligible
                            for r in snapshot.requests)
                if not other:
                    groups_out.pop(group, None)
            if unknown:
                if waits is not None:
                    for ref in entry["refs"]:
                        waits.pop(ref, None)
                entry["refs"] = []


def _rejected_screen(text, key, state, old):
    """Use the existing one-time physical replacement on the same original step."""
    from services.account_exit import _key as archive_key
    from services.listing_sequence import _object

    turn, owner = state["turns"][0], state["owner"]
    rid = turn["rid"]
    if (len(state["turns"]) != 1 or turn.get("quota_ids") or turn.get("stage") != "procurement"
            or turn["step"] != "source-facts-batch:1" or rid != old.get("request_id")
            or not listing_screen.rejected(old, text._now()) or not text._recovery_due(old, text._now())):
        return False
    store = text.store
    step = store.load_input(turn["descriptor"])
    body = store.load_input(old["_input_ref"])
    messages = body.get("messages")
    if (not isinstance(messages, list) or len(messages) != 1 or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), list) or not messages[0]["content"]
            or messages[0]["content"][0].get("type") != "text" or _digest(step) != turn["descriptor_digest"]
            or step["stepId"] != turn["step"] or body.get("product_work") != old.get("_product_work")
            or body.get("client_conversation_id") != old.get("client_conversation_id")
            or any(body.get(k) for k in ("supersedes_request_id", "conversation_id", "parent_message_id"))):
        return False
    prompt = messages[0]["content"][0]["text"]
    count = len(state["procurement_turns"])
    if _digest(_object(prompt)) != _digest(_object(step["prompt"])):
        return False
    try:
        # Check the actual wire size, including the batch's attachment labels,
        # before consuming the one replacement of the original request.
        listing_screen.project(messages, step["prompt"], 0, count, guide=True)
    except (ValueError, KeyError, TypeError):
        return False
    identity = text._submission_identity(owner, body)
    with store.transaction() as db:
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
        if (not row or identity != (rid, row[0]) or json.loads(row[1]) != old or text.admission._stop.is_set()
                or store.runtime(db, _PROGRAM + key) != state or store.runtime(db, archive_key(old))
                or not current_waiting_text(store, db, owner, rid, old)
                or not owns_program_place(store, db, None, "text", owner, rid, old)):
            return False
        text._reserve_missing_message(db, owner, rid, old, guided_screen=True)
    return True


def _shorter_question(text, key, state, old, step, rules):
    """Ask the existing calculator for its current form of the same question.

    Only a text-only legacy question repeating the entire SKU list can shrink.
    The original descriptors and all saved replies stay untouched. No model
    or network market lookup is part of this calculation.
    """
    from services.listing_sequence import _object
    turns = state["turns"]
    prompt = _object(step["prompt"])
    if (not rules or set(prompt) != {"task", "context", "rules", "required", "responseRule"}
            or prompt["task"] != "direct_listing_procurement_complete_original_answer"
            or not isinstance(prompt["required"], list) or not prompt["required"]
            or len(turns) != len(state["procurement_turns"]) + 1 or not _all_original_batches(state)
            or "market" in state or any(t.get("quota_ids") for t in turns)):
        return None
    store = text.store
    prefix = {**state, "turns": turns[:-1]}
    with store.connect() as db:
        db.execute("BEGIN")
        if (store.runtime(db, _PROGRAM + key) != state
                or not current_waiting_text(store, db, state["owner"], turns[-1]["rid"], old)):
            return None
        rows = _verify_chain(store, db, key, prefix)
    if any(not row.get(k) or row[k] != old.get(k) for row in rows
           for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")):
        return None
    envelope = store.load_input(state["input"])
    _require(_digest(envelope) == state["digest"] and envelope["product_ref"] == state["ref"]
             and envelope["program_id"] == state["id"])
    receipts = _history(store, key, prefix, rows, {}, rules)
    result = rules("next", _evidence(store, state, envelope, receipts, _now()))
    answer = result.get("step") if isinstance(result, dict) and result.get("state") == "next" else None
    if (not isinstance(answer, dict) or not isinstance(answer.get("prompt"), str)
            or {**answer, "prompt": step["prompt"]} != step):
        return None
    compact = _object(answer["prompt"])
    if (set(compact) == {"task", "context", "responseRule"}
            and all(compact[k] == prompt[k] for k in ("task", "context"))
            and isinstance(compact["responseRule"], str) and compact["responseRule"].strip()
            and len(answer["prompt"].encode()) < len(step["prompt"].encode())):
        return answer["prompt"], rows[-1]
    return None


def prepared_short_question(text, owner, rid, row, body):
    """Rebuild the same short form on execution, including after a restart."""
    key = row["_product_work_key"]
    marker = row["_missing_successor_resume"]
    prior = marker["prior"]
    if (not text._unsent_missing_successor(row) or not text._rejected_question_pair(prior)
            or body.get("product_work") != prior["_product_work"]
            or any(body.get(k) != prior.get(k) or not body.get(k) for k in (*_CURSOR, "client_conversation_id"))):
        return None
    with text.store.connect() as db:
        state = text.store.runtime(db, _PROGRAM + key)
        h = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
    if not h or not state or state.get("status") != "waiting" or state["turns"][-1]["rid"] != rid:
        return None
    tail = state["turns"][-1]
    step = text.store.load_input(tail["descriptor"])
    retained = text.store.load_input(prior["_input_ref"])
    if (_digest(step) != tail["descriptor_digest"] or step["stepId"] != _CLARIFY or step.get("images")
            or retained.get("messages") != body.get("messages")
            or body["messages"] != [{"role": "user", "content": _prompt_parts(step["prompt"], [])}]
            or text._submission_identity(owner, retained) != (rid, h[0])):
        return None
    confirmed = _shorter_question(text, key, state, row, step, getattr(text.admission.listing_executor, "rules", None))
    if not confirmed or confirmed[0] != marker.get("question") or confirmed[1]["parent_message_id"] != body["parent_message_id"]:
        return None
    return {**body, "messages": [{"role": "user", "content": _prompt_parts(confirmed[0], [])}],
            "_rejected_question_parent": confirmed[1]["content"]}


def _rejected_clarification(text, key, state, old, rules=None):
    """A rejected clarification is the same pending step, never another product or question."""
    from services.account_exit import _key as archive_key

    turns, owner = state["turns"], state["owner"]
    tail = turns[-1]
    rid = tail["rid"]
    reads = old.get("recovery_no_result_reads")
    twice = "_missing_successor_resume" in old
    if (len(turns) < 2 or tail.get("step") != _CLARIFY or tail.get("stage") != "diagnose"
            or tail.get("quota_ids") or old.get("request_id") != rid or old.get("_product_work_key") != key
            or not text._stopped_missing_successor(old)
            or not text._workbench_derived_mode_eligible(old, "413_request_missing", text._now())
            or type(reads) is not int or reads < text.UNRECOVERABLE_QUALIFIED_READS
            or twice and not text._rejected_question_pair(old)
            or not text._recovery_due(old, text._now())
            or any(old.get(k) for k in ("_claim_id", "recovery_claim_id", "_recovery_claim_id", "_text_account_handoff",
                     "_supersedes_request_id", "_archived_account_exit", "_send_hold", "_upstream_terminal",
                     "_turn_end_evidence", "content", "result", "data", "result_file_ids", "result_sediment_ids",
                     "_retry_cursor", "upstream_unfinished"))):
        return False
    timeline = old["_execution_timeline"]
    if (not all(isinstance(e, dict) for e in timeline)
            or sum(e.get("stage") == "send_call_started" for e in timeline) != (2 if twice else 1)
            or any(e.get("stage") in ("first_output", "artifact_saved") for e in timeline)):
        return False
    # Only this text-only prompt may be reused. No attachment or earlier
    # round is sent again. Read the immutable input outside the writer.
    store = text.store
    body = store.load_input(old["_input_ref"])
    step = store.load_input(tail["descriptor"])
    if (not isinstance(body, dict) or not isinstance(step, dict) or _digest(step) != tail["descriptor_digest"]
            or step.get("stepId") != _CLARIFY or step.get("images")
            or body.get("messages") != [{"role":"user", "content":_prompt_parts(step["prompt"], [])}]
            or body.get("product_work") != old.get("_product_work") or body.get("supersedes_request_id")
            or any(body.get(k) != old.get(k) or not body.get(k) for k in (*_CURSOR, "client_conversation_id"))
            or old.get("_submission_parent_message_id") not in (None, body["parent_message_id"])):
        return False
    prompt = _shorter_question(text, key, state, old, step, rules) if twice else None
    if twice and not prompt:
        return False
    with store.transaction() as db:
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
        if (not row or json.loads(row[1]) != old or text._submission_identity(owner, body) != (rid, row[0])
                or text.admission._stop.is_set() or store.runtime(db, _PROGRAM + key) != state
                or not current_waiting_text(store, db, owner, rid, old)
                or not owns_program_place(store, db, None, "text", owner, rid, old)
                or store.runtime(db, archive_key(old))):
            return False
        prior = _verify_chain(store, db, key, {**state, "turns":turns[:-1]})[-1]
        if any(prior.get(k) != body[k] for k in (*_CURSOR, "client_conversation_id")):
            return False
        text._reserve_missing_message(db, owner, rid, old, question=prompt[0] if prompt else None)
    return True


def _length_model_ready(text, receipt):
    """A failed turn is absent from normal admission, even after a cold start."""
    from services.text_account_handoff import original_bound_model_eligibility
    observed = original_bound_model_eligibility(receipt)
    if observed.get("reason") == "catalog_unavailable" and not text.admission._stop.is_set():
        # Use the existing model discovery/cache outside any store transaction.
        # A route on some other account is not evidence for this conversation.
        text.admission._types(receipt["model"])
        observed = original_bound_model_eligibility(receipt)
    return observed["state"] == "eligible"


def _continue_full_chat(text, key, state, old):
    from services.content_filter import check_request, request_text
    from services.text_account_handoff import source, original_account_target, UNAVAILABLE_SESSION_MODE
    owner, rid = state["owner"], old["request_id"]
    target = original_account_target(old)
    if not target or not text._recovery_due(old, text._now()) or not _length_model_ready(text, old):
        return False
    child = _text_handoff_id(state, rid)
    token = _registering.set({"handoff":True, "length":True, "key":key, "state":state, "child":child})
    try:
        with text.store.connect() as db:
            db.execute("BEGIN")
            if (text.store.runtime(db, _PROGRAM + key) != state
                    or not current_waiting_text(text.store, db, owner, rid, old)
                    or not owns_program_place(text.store, db, None, "text", owner, rid, old)):
                return False
            digest, checked, parent = source(text.store, db, owner, rid, text._now(),
                mode=UNAVAILABLE_SESSION_MODE, gallery_child_id=child)
        transfer = checked["_length_transfer"]
        payload = {**transfer, "client_request_id":child, "original_input_hash":digest,
                   "target_account_ref":target, "product_work":old["_product_work"],
                   "mode":UNAVAILABLE_SESSION_MODE, "expected_product_work_version":parent.get("version", 1)}
        check_request(request_text(transfer["messages"]))
        _require(not text.admission._stop.is_set())
        text.submit_account_handoff(owner, rid, payload, source=_SOURCE, filtered_messages=transfer["messages"])
        return True
    finally:
        _registering.reset(token)


def _declined_transfer(store, db, key, state, child, now):
    """An unopened, rejected transfer has no assistant turn to occupy an account place.

    Keep the same pending product, session, saved evidence and source request.
    This decision never retries the rejected body or certifies a business result.
    """
    from services.account_exit import _key as archive_key
    from services.pool_admission import unopened_transfer_rejected
    from services.product_work import _no_saved_result
    from services.text_task_service import TextTaskService

    tail, owner = state["turns"][-1], state["owner"]
    cid, rid = child.get("request_id"), tail["rid"]
    marker = child.get("_text_account_handoff") or {}
    if (child.get("status") != "unknown" or child.get("upstream_outcome") != "unknown"
            or child.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            or not unopened_transfer_rejected(child, now)
            or child.get("_submission_started") is not True or not child.get("request_message_id")
            or child.get("_operation", "text") != "text" or child.get("_public_session_ref")
            or not isinstance(marker, dict) or marker.get("mode") != "unavailable_new_session"
            or not isinstance(marker.get("context_refs"), list) or marker.get("image_task_ids")
            or not all(isinstance(r, dict) for r in marker["context_refs"])
            or [r.get("request_id") for r in marker["context_refs"]] != [t["rid"] for t in state["turns"][:-1]]
            or child.get("_executing") is not False or child.get("_turn_reserved") is not False
            or child.get("_claim_id") is not None and not TextTaskService._provably_expired_execution_claim(child, now)
            or not _no_saved_result("text", child) or child.get("_expected_sends") != 1
            or not all(isinstance(child.get(k), str) and child[k].strip() for k in (
                "provider_binding_id", "provider_account_identity", "request_message_id", "_input_ref"))
            or any(child.get(k) for k in ("conversation_id", "parent_message_id", "recovery_claim_id",
                "_recovery_claim_id", "_recovery_paused", "_send_hold", "_turn_end_evidence",
                "_retry_cursor", "_original_result_observation", "manual_result", "_missing_successor_resume", "_result_wait_ended_at",
                "upstream_unfinished", "_attempt_finished_at", "_archived_account_exit"))
            or tail["stage"] != "diagnose" or tail["step"] != _CLARIFY or "proof" in tail
            or "winner_id" in tail or "market" in state or not _all_original_batches(state)
            or len(state["turns"]) != len(state["procurement_turns"]) + 1
            or tail.get("quota_ids") != [rid, cid] or cid != _text_handoff_id(state, rid)):
        return False
    parent = store.runtime(db, key)
    if (not parent or not current_waiting_text(store, db, owner, cid, child)
            or state.get("ref") != parent.get("product_ref") or not parent.get("slot_held")
            or not admission_control(parent)["slot_held"] or parent.get("members") != _program_members(state)
            or (parent.get("active_session") or {}).get("request_id") != cid
            or parent.get("outcome") or parent.get("results_saved") or parent.get("cleanup_pending")):
        return False
    original = store.read_receipt(db, "text", owner, rid)
    if (not original or not _length_rejected(original) or store.runtime(db, archive_key(original))
            or original.get("_source") != _SOURCE or not original.get("conversation_id")
            or original.get("request_id") != rid or original.get("_recovery_paused") or original.get("_recovery_suppressed")
            or original.get("_listing_program") != state["id"] or original.get("_product_work_key") != key
            or original.get("_product_work") != child.get("_product_work")
            or original.get("provider_account_identity") != child.get("provider_account_identity")
            or original.get("provider_binding_id") == child.get("provider_binding_id")
            or any(_turn_ids(t) != [t["rid"]] for t in state["turns"][:-1])):
        return False
    # Only plain, already saved text turns can precede this transfer. No
    # media, reconstruction, model lookup or network operation in the writer.
    try:
        _verify_chain(store, db, key, {**state, "turns": state["turns"][:-1]})
    except WorkLifecycleError:
        return False
    return parent


def _retire_declined_transfer(text, key, state, child):
    store, owner, cid = text.store, state["owner"], child["request_id"]
    with store.transaction() as db:
        now = text._now()
        if (text.admission._stop.is_set() or store.runtime(db, _PROGRAM + key) != state
                or store.read_receipt(db, "text", owner, cid) != child):
            return False
        parent = _declined_transfer(store, db, key, state, child, now)
        if not parent:
            return False
        text._record_rejected_turn(child, now, "CONVERSATION_INPUT_REJECTED")
        store.write_receipt(db, "text", owner, cid, child)
        _return_place(store, db, parent)
    return True


def _restore_length_child(text, key, state, child):
    """A catalog check or local preparation interrupted a registered first send."""
    from services.account_exit import _key as archive_key
    from services.conversation_binding_service import ConversationBindingError
    from services import text_account_handoff as handoff

    store, owner, tail = text.store, state["owner"], state["turns"][-1]
    rid = tail["rid"]
    if (tail["step"] != _CLARIFY or tail["stage"] != "diagnose" or text.admission._stop.is_set()
            or not (handoff._idle_failed_handoff(child, text._now(), errors=_LENGTH_ACCOUNT_FAILURES)
                    or handoff.expired_unopened_handoff(owner, child, text._now()))
            or child.get("conversation_id") or child.get("parent_message_id")
            or child.get("result_file_ids") or child.get("result_sediment_ids")
            or child.get("request_id") != _text_handoff_id(state, rid)
            or tail.get("quota_ids") != [rid, child["request_id"]]
            or not _length_model_ready(text, child)):
        return False
    cid = child["request_id"]
    try:
        with handoff.handoff_read(store) as (db, check):
            original = store.read_receipt(db, "text", owner, rid)
            parent = store.runtime(db, key)
            if (not original or not _length_rejected(original)
                    or not current_waiting_text(store, db, owner, cid, child)
                    or not owns_program_place(store, db, None, "text", owner, cid, child)
                    or not text._recovery_due(original, text._now())):
                return False
            checked = check(handoff, owner, child, text._now())
            if not checked.get("_length_transfer"):
                return False
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return False
    # Only the registered child can change here. Its claim and send paths repeat
    # the full conversation proof, including the late-answer read.
    with store.transaction() as db:
        current = store.read_receipt(db, "text", owner, cid)
        if (current != child or store.runtime(db, key) != parent or store.runtime(db, _PROGRAM + key) != state
                or store.read_receipt(db, "text", owner, rid) != original
                or store.runtime(db, archive_key(original))
                or text.admission._stop.is_set()):
            return False
        if current["status"] == "unknown":
            text.admission._resume_unopened_listing(current)
            current["_executing"] = False
        text._requeue_verified_handoff(db, owner, current)
    return True


def recover_waiting_text(text, key, *, rules=None):
    """Resume a held program using its recorded turn and account evidence."""
    store = text.store
    if text.admission._stop.is_set():
        return False
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        state = store.runtime(db, _PROGRAM + key)
        if state is None:
            pending = _legacy_retired_turn(store, db, key)
            if not pending:
                return False
            owner, old = pending
        else:
            if state.get("status") != "waiting" or not state.get("turns"):
                return False
            # This name can predate a pause or the replacement of a program.
            # Do not start even the account review on a stale discovery.
            parent = store.runtime(db, key)
            if not parent or parent.get("_listing_program") != state.get("id"):
                return False
            tail = state["turns"][-1]
            if tail["kind"] != "text":
                return False
            ids = tail.get("quota_ids") or [tail["rid"]]
            owner = state["owner"]
            old = store.read_receipt(db, "text", owner, ids[-1])
            if admission_control(parent)["state"] != "active":
                # The handoff of a queued input is a new submission. An
                # observation of an existing attempt is simply a no-op.
                if old and old.get("status") == "queued" and old.get("_submission_started") is False:
                    raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_PAUSED")
                return False
            from services.account_exit import _key as archive_key
            archived = old and store.runtime(db, archive_key(old))
    if state and len(ids) == 2 and old and old.get("status") in ("failed", "unknown") and not archived:
        if old.get("_submission_started") is True:
            return old.get("original_http_status") == 422 and _retire_declined_transfer(text, key, state, old)
        return _restore_length_child(text, key, state, old)
    if state and len(ids) == 1 and old and old.get("status") == "failed" and not archived:
        if tail["step"] == "source-facts-batch:1":
            return _rejected_screen(text, key, state, old)
        if tail["step"] == _CLARIFY and _length_rejected(old):
            return _continue_full_chat(text, key, state, old)
        return _rejected_clarification(text, key, state, old, rules)
    if state and len(ids) == 1 and old and old.get("status") == "succeeded":
        # A final may be saved after the startup pass or while the original
        # sender is still retiring. Reuse the same local notification once
        # the original reader proof is complete, even with no new client GET.
        if ("_upstream_terminal" not in old and old.get("_turn_end_evidence")
                and _finished(old, "text", key, state, tail)):
            from services.listing_sequence import restore_recovered_answer
            restore_recovered_answer(store, (key, owner, ids[0]), text.admission._stop, background=True)
        return False
    if state and len(ids) > 1 and old and old.get("status") == "succeeded":
        with store.transaction() as db:
            child = store.read_receipt(db, "text", owner, ids[-1])
            if child and store.runtime(db, _PROGRAM + key) == state:
                on_saved(db, "text", owner, ids[-1], child, store)
        return False
    if not old or old.get("status") != "queued" or old.get("_submission_started") is not False:
        return False
    from services.text_account_handoff import review_handoff
    review = not state and review_handoff(old)
    refs = []
    if review:
        from services.text_account_handoff import original_bound_model_eligibility
        if original_bound_model_eligibility(old).get("reason") != "model_quota_exhausted":
            return False
        from services.retired_image_handoff import legacy_review_context
        with store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            transfer = legacy_review_context(store, db, owner, old, store.runtime(db, key) or {}, text._now())
        if not transfer:
            return False
        refs = transfer["context_refs"]
    if state and not archived:
        # The ordinary queue can have hundreds of healthy turns waiting
        # for a slot. Never rebuild all their media to ask about a model.
        from services.text_account_handoff import migration_allowed, original_bound_model_eligibility
        if not migration_allowed(original_bound_model_eligibility(old), non_text=False):
            return False
    offer = text.read_account_handoff(owner, old["request_id"], source=_SOURCE, for_submission=True)
    eligibility = offer.get("original_bound_model_eligibility") or {}
    if (offer.get("mode") != "queued_unsent" or eligibility.get("state") != "blocked"
            or eligibility.get("reason") not in {"model_quota_exhausted", "model_not_listed", "account_retired"}
            or not state and eligibility.get("reason") != ("model_quota_exhausted" if review else "account_retired")
            or not offer.get("targets")):
        return False
    child = (_text_handoff_id(state, old["request_id"]) if state
             else retired_turn_id(old["request_id"]))
    payload = {"client_request_id":child, "original_input_hash":offer["original_input_hash"],
               "target_account_ref":offer["targets"][0]["target_account_ref"], "messages":[], "context_refs":refs,
               "product_work":offer["product_work"], "mode":"queued_unsent",
               "expected_product_work_version":offer["expected_product_work_version"]}
    from services.content_filter import check_request, request_text
    _, messages = text.queued_handoff_messages(owner, old["request_id"], payload, source=_SOURCE)
    check_request(request_text(messages))
    token = _registering.set({"handoff":True, "key":key, "state":state, "child":child} if state else None)
    try:
        _require(not text.admission._stop.is_set())
        text.submit_account_handoff(owner, old["request_id"], payload, source=_SOURCE, filtered_messages=messages)
    finally:
        _registering.reset(token)
    return True


class ListingExecutor:
    """Run pure boundary calculations independently of model workers and observers."""

    def __init__(self, text, images, rules):
        self.text = text
        self.images = images
        self.rules = rules
        self._running = set()
        self._retry = {}
        self._waiting_probe = set()
        self._errors = {}
        self.signal = text.store._local_order.listing_signal
        order = text.store._local_order
        with order.condition:
            if order.listing_answers is None:
                order.listing_answers = {}

    def share_one_answer(self):
        """Only consume committed answers. A file failure must not retry the model."""
        order = self.text.store._local_order
        with order.condition:
            if not order.listing_answers:
                return False
            turn = next(iter(order.listing_answers))
            key = order.listing_answers.pop(turn)
        try:
            from services.listing_media import share_saved
            share_saved(self.text.store, turn)
        except Exception as exc:
            if isinstance(exc, BlockingIOError) or (
                isinstance(exc, sqlite3.OperationalError)
                and getattr(exc, "sqlite_errorcode", 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            ):
                # Leave only the file work at the back of the queue. Yield
                # until the next scheduler tick instead of spinning on it.
                with order.condition:
                    order.listing_answers.setdefault(turn, key)
                return False
            from utils.log import logger
            logger.warning({"event": "listing_input_retained", "reason": type(exc).__name__})
        return True

    def _share_saved(self):
        while not self.text.admission._stop.is_set() and self.share_one_answer():
            pass

    def _has_active_answer(self):
        order = self.text.store._local_order
        with order.condition:
            if not order.listing_answers:
                return False
            turn, key = next(iter(order.listing_answers.items()))
        # A pause can commit between the reply and the next scheduler tick.
        with self.text.store.connect(busy_timeout_secs=0.05) as db:
            parent = self.text.store.runtime(db, key)
        if parent and admission_control(parent)["state"] == "active":
            return True
        with order.condition:
            order.listing_answers.pop(turn, None)
            if order.listing_answers:
                self.signal.set()
        return False

    def deferred(self):
        with self.text.admission._worker_lock:
            now = time.monotonic()
            return {key for key, deadline in self._retry.items()
                    if deadline > now and key not in self._waiting_probe}

    def run(self):
        admission = self.text.admission
        outstanding = None
        rules_socket = None
        sharing = None
        last_ready = last_waiting = None
        waiting = []
        next_wait_scan = 0.0
        next_lane = 0
        while not admission._stop.is_set():
            self.signal.clear()
            try:
                # A committed answer has its own durable marker. Dispatch it
                # before looking for older turns that may need recovery.
                ready = ready_keys(self.text.store)
                with self.text.store._local_order.condition:
                    results = set(self.text.store._local_order.listing_result_keys)
                # Workbench can replace just the calculator while the pool
                # keeps running. Discover previously blocked answers once
                # on the new socket, even when the old rule returned 200.
                current_socket = rules_socket
                if self.rules is local_rules:
                    try:
                        sock = os.stat(_SOCKET, follow_symlinks=False)
                        current_socket = (sock.st_dev, sock.st_ino, sock.st_ctime_ns)
                    except OSError:
                        pass
                if outstanding is None or current_socket != rules_socket:
                    # A ready answer can be saving the old calculator's
                    # decision as we scan. Keep its notification until that
                    # worker returns, even if the commit removes its marker.
                    with admission._worker_lock:
                        finishing = self._running.intersection(ready)
                    blocked = incomplete_procurement_keys(self.text.store)
                    outstanding = [*finishing.difference(blocked), *blocked]
                    rules_socket = current_socket
                # A full cycle can outlast the retry delay. Start after the
                # last item actually dispatched, including under ready traffic.
                def rotate(items, last):
                    pos = items.index(last) + 1 if last in items else 0
                    return items[pos:] + items[:pos]
                waiting = rotate(waiting, last_waiting)
                ready = rotate(ready, last_ready)
                # A completed reply, a restart check and a retired turn must
                # still get a worker when ready work never empties. Alternate
                # the first choice too, in case just one worker is free.
                lanes = (ready, waiting, sorted(results), outstanding[-1:])
                order = [(next_lane + i) % len(lanes) for i in range(len(lanes))]
                keys = {}
                for row in zip_longest(*(lanes[i] for i in order)):
                    for lane, key in zip(order, row):
                        if key is not None:
                            keys.setdefault(key, lane)
                first = True
            except (ValueError, OSError, sqlite3.Error):
                admission._stop.wait(1.0)
                continue
            dispatched = set()
            for key, lane in keys.items():
                if admission._stop.is_set():
                    return
                with admission._worker_lock:
                    if len(self._running) >= 4:
                        break
                    if (key in self._running or self._retry.get(key, 0) > time.monotonic()
                            and not (key in self._waiting_probe and (key in ready or key in results))):
                        continue
                    self._running.add(key)
                    probe = key in results or bool(outstanding and outstanding[-1] == key)
                    callback = self._process_probe if probe else self.process
                    if not admission._start_worker("listing-result", callback, key):
                        self._running.discard(key)
                        return
                    dispatched.add(key)
                    if first:
                        next_lane = (lane + 1) % len(lanes)
                        first = False
                    if key in ready:
                        last_ready = key
                    elif key in waiting:
                        last_waiting = key
                    # The calculator is running again; reserve its handoff
                    # before another admission can observe the old backoff.
                    if outstanding and outstanding[-1] == key:
                        outstanding.pop()
                    self._retry.pop(key, None)
                    self._waiting_probe.discard(key)
                    with self.text.store._local_order.condition:
                        self.text.store._local_order.listing_result_keys.discard(key)
            # Dispatch normal work first. Parsing a large plan must not delay
            # unrelated products. Join this worker on shutdown like the others.
            try:
                if not (sharing and sharing.is_alive()) and self._has_active_answer():
                    sharing = admission._start_worker("listing-saved-pictures", self._share_saved)
            except (sqlite3.Error, ValueError, OSError):
                pass  # The committed answer stays pending until the next tick.
            # Refresh only the names of possible recovery jobs, never a
            # decision to send. Both advance_one and recover_waiting_text
            # reread the product. Completions may wake this loop many times
            # per second; they should not each scan all historical programs.
            # A request just registered by this pass belongs to ordinary
            # admission. Do not immediately schedule another worker to probe it.
            waiting = [key for key in waiting if key not in dispatched]
            if not admission._stop.is_set() and time.monotonic() >= next_wait_scan:
                try:
                    refreshed = [key for key in waiting_text_keys(self.text.store) if key not in dispatched]
                    if set(refreshed).difference(waiting):
                        self.signal.set()
                    waiting = refreshed
                except (ValueError, OSError, sqlite3.Error):
                    waiting = []
                next_wait_scan = time.monotonic() + 1.0
            # A stream of local notifications cannot postpone the next
            # discovery of a commit from another service process.
            self.signal.wait(max(0.0, min(1.0, next_wait_scan - time.monotonic())))

    def _process_probe(self, key):
        self.process(key, probe=True)

    def process(self, key, *, probe=False):
        admission = self.text.admission
        defer_probe = False
        delay = 0
        waiting_probe = False
        wake_admission = True
        try:
            if not advance_one(self.text, self.images, key, self.rules):
                waiting_probe = True
                # A read-only model check did not free or claim a place.
                # Saved replies notify this executor on commit. A registered
                # handoff needs ordinary admission immediately.
                wake_admission = recover_waiting_text(self.text, key, rules=self.rules)
                delay = 5
                if wake_admission and admission.listing_executor is self and admission._thread is not None:
                    admission.continue_held(key)
            elif admission.listing_executor is self and admission._thread is not None:
                # The next turn is durable. Continue it here without waiting
                # for unrelated first sends or their model discovery to finish.
                admission.continue_held(key)
        except MarketUnavailable:
            # Exclude just this product from reservations while prices recover.
            delay = 300
            self._errors[key] = "MarketUnavailable"
        except Exception as exc:
            # Input corruption, an unavailable calculator or a competing
            # transition leaves the exact original pending. Never retry an
            # upstream submission here. Do not log payloads or supplier data.
            delay = 5
            self._errors[key] = type(exc).__name__
            # The original outcome has no ready marker. Keep only this
            # read notification across transient SQLite/socket failures.
            defer_probe = probe and (isinstance(exc, (sqlite3.OperationalError, ConnectionError, TimeoutError,
                                                      http.client.HTTPException))
                                     or getattr(exc, "code", None) == "LISTING_CALCULATOR_UNAVAILABLE")
        finally:
            with admission._worker_lock:
                if defer_probe:
                    with self.text.store._local_order.condition:
                        self.text.store._local_order.listing_result_keys.add(key)
                if delay:
                    self._retry[key] = time.monotonic() + delay
                    if waiting_probe:
                        self._waiting_probe.add(key)
                    else:
                        self._waiting_probe.discard(key)
                else:
                    self._errors.pop(key, None)
                    self._retry.pop(key, None)
                self._running.discard(key)
            self.signal.set()
            if wake_admission:
                admission.wake()


def stop_program(store, db, parent, outcome):
    key = parent["key"]
    state = store.runtime(db, _PROGRAM + key)
    _require(state and state["id"] == parent["_listing_program"])
    if state["status"] not in ("completed", "skipped"):
        state["status"] = outcome
        store.set_runtime(db, _PROGRAM + key, state)
    db.execute("DELETE FROM task_runtime WHERE name=?", (_READY + key,))



# A private Unix socket, never a client-selected network location. The peer
# runs the same immutable commerce rules as the approved workbench image, in
# a separate process with no credentials, storage access or external network.
_SOCKET = "/run/pool-rules/listing.sock"
_MAX_REPLY = 40 * 1024 * 1024


class _PrivateRulesConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        try:
            self.sock.connect(_SOCKET)
        except FileNotFoundError as exc:
            raise ConnectionError("LISTING_CALCULATOR_UNAVAILABLE") from exc


def local_rules(action, payload):
    _require(action in ("next", "image", "market"))
    connection = _PrivateRulesConnection("localhost", timeout=30)
    try:
        body = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        _require(len(body) <= _MAX_REPLY, "LISTING_CALCULATOR_INPUT_TOO_LARGE")
        connection.request("POST", "/" + action, body=body,
                           headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        _require(response.status == 200 and response.getheader("Content-Type") == "application/json",
                 "LISTING_CALCULATOR_UNAVAILABLE")
        data = response.read(_MAX_REPLY + 1)
        _require(len(data) <= _MAX_REPLY and data, "LISTING_CALCULATOR_REPLY_INVALID")
        decoded = json.loads(data)
        _require(type(decoded) is dict)
        return decoded
    finally:
        connection.close()


def configured_executor(text, images):
    if os.environ.get("POOL_LISTING_PROGRAM") == "1":
        return ListingExecutor(text, images, local_rules)
    return None
