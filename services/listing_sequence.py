"""Autonomous, acknowledgement-gated supplier image batches for one listing.

Only the original submitter supplies instructions. The answer can unlock the
next frozen turn, never select an account, add a prompt or create a request.
"""
from __future__ import annotations

import json
import re

from services.original_procurement import _CURSOR, _SOURCE, _STEP, _input_images, _validate_turn
from services.product_work import _key, admission_control, locking_product_conversations
from services.work_lifecycle import WorkLifecycleError

_PREFIX = "listing_series:"
_ACK = 'Do not decide yet. Reply exactly with {"received":true} and wait for the remaining images.'


def _require(condition):
    if not condition:
        raise WorkLifecycleError("PROCUREMENT_SERIES_CONFLICT")


def _object(text):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError
        return dict(items)
    try:
        result = json.loads(text, object_pairs_hook=unique)
    except (TypeError, ValueError, RecursionError):
        return {}
    return result if type(result) is dict else {}


def _validate(owner, turns, source):
    _require(type(turns) is list)
    _validate_turns(owner, turns, source, len(turns))


def _validate_turns(owner, turns, source, count, visit=None):
    # Offline review supplies an iterator so even a long series only needs
    # one image batch at a time. Submission still requires a concrete list.
    _require(source == _SOURCE and isinstance(owner, str) and owner and count >= 2)
    prefix = None
    ids = set()
    labels = set()
    for index, turn in enumerate(turns, 1):
        _require(type(turn) is dict and type(turn.get("product_work")) is dict)
        rid = turn.get("client_request_id")
        _require(isinstance(rid, str) and rid not in ids and all(turn.get(k) is None for k in _CURSOR))
        ids.add(rid)
        work = turn.get("product_work") or {}
        step = _STEP.fullmatch(work.get("step_ref", ""))
        _require(step and step[2] == (None if index == count else str(index)))
        if prefix is None:
            prefix = step[1]
            first = {key: turn[key] for key in ("product_work", "client_conversation_id", "model")}
        _require(prefix == step[1] and work.get("product_ref") == first["product_work"]["product_ref"]
                 and work.get("fairness") == first["product_work"].get("fairness")
                 and turn.get("client_conversation_id") == first["client_conversation_id"]
                 and turn.get("model") == first["model"])
        _validate_turn(turn, rid, None, source, planned_batch=index)
        content = turn["messages"][0]["content"]
        prompt = _object(content[0]["text"])
        _require(len(content) <= 33 and type(prompt.get("batch")) is int and prompt["batch"] == index
                 and type(prompt.get("batchCount")) is int and prompt["batchCount"] == count)
        # Validate every image, without computing unused proposal digests.
        refs = [label for label, _, _ in _input_images(turn)]
        _require(len(set(refs)) == len(refs) and not labels.intersection(refs))
        labels.update(refs)
        if prompt.get("task") == "direct_listing_procurement_fine_screen_batch":
            _require(prompt.get("batchImageRefs") == refs and type(prompt.get("instructions")) is dict
                     and prompt["instructions"].get("task") == "direct_listing_procurement_fine_screen")
            final_rule = "Return the complete combined result described in instructions."
        else:
            _require(index > 1 and prompt.get("task") == "direct_listing_procurement_fine_screen_more_images"
                     and type(prompt.get("images")) is list and all(type(i) is dict for i in prompt["images"])
                     and [i.get("attachmentRef") for i in prompt["images"]] == refs)
            final_rule = "This is the last batch. Return the complete combined result described in the batch 1 instructions."
        _require(prompt.get("responseRule") == (final_rule if index == count else _ACK))
        if visit is not None:
            visit(index, turn)
    _require(len(ids) == count)


def used_template(body, client, frozen_hash):
    """Recover only the original encoding covered by the preactivation hash."""
    from itertools import combinations
    from services.receipt_inputs import text_request_hash

    template = {k: v for k, v in body.items() if k not in _CURSOR}
    template["client_conversation_id"] = client
    # The original HTTP body may have omitted cursor fields or set them
    # explicitly to null. Never choose a shape without the original hash.
    for count in range(len(_CURSOR) + 1):
        for fields in combinations(_CURSOR, count):
            value = {**template, **dict.fromkeys(fields)}
            if text_request_hash(value) == frozen_hash:
                return value
    _require(False)


def _submission(service, owner, turns, source):
    _require(service.admission is not None)
    _validate(owner, turns, source)
    entries = [list(service._submission_identity(owner, turn)) for turn in turns]
    # The immutable request hash of each message is checked again when used.
    # File I/O for later attachments stays outside the SQLite writer.
    with service.store.connect() as db:
        prior = service.store.read_receipt(db, "text", owner, entries[0][0])
    if prior:
        _require(prior.get("_listing_series") == entries and prior.get("_source") == source)
        return entries, service._public(prior)
    return entries, None


def preview(service, owner, turns, source):
    return _submission(service, owner, turns, source)[1]


def _stage_view(permit):
    return {"state": "prepared", "activation_id": permit["activation_id"],
            "request_ids": [entry[0] for entry in permit["entries"]], "product_ref": permit["product_ref"]}


def _child(owner, first):
    return {"state": "series_child", "owner": owner, "first": first}


def require_unreserved_text(store, db, owner, rid):
    """The requests primary key is independent of the route and product metadata."""
    from services.original_procurement import _ID, _scope_key
    if re.fullmatch(_ID, rid):
        permit = store.runtime(db, _scope_key(rid))
        if permit and permit.get("owner") == owner:
            if permit.get("state") == "program_turn":
                from services.listing_program import require_registration
                require_registration(permit, owner, rid)
            _require(permit.get("state") not in ("prepared_series", "activated_series", "series_child"))


def _group_scope(owner, ref):
    # Reserve the product during the short inert phase without making it
    # visible to the scheduler. It is replaced atomically by the live parent.
    return "prepared_listing:" + _key(_SOURCE, owner, ref)


def _pending(store, db, owner, rid):
    from services.original_procurement import live_ticket
    permit = _prepared_snapshot(store, db, owner, rid)
    _require(live_ticket(store, permit))
    return permit


def _prepared_snapshot(store, db, owner, rid):
    from services.original_procurement import _scope_key
    permit = store.runtime(db, _scope_key(rid))
    _require(permit and permit.get("state") == "prepared_series" and permit.get("owner") == owner
             and permit.get("request_id") == rid and permit.get("source") == _SOURCE
             and not store.read_receipt(db, "text", owner, rid)
             and store.runtime(db, _group_scope(owner, permit["product_ref"])) == rid
             and all(store.runtime(db, _scope_key(item)) == _child(owner, rid)
                     for item, _ in permit["entries"][1:]))
    return permit


def prepare(service, owner, turns, source):
    """Save all inputs before the first dispatch is armed. This cannot create a task."""
    import secrets
    from services.original_procurement import _scope_key, arm_scope
    entries, prior = _submission(service, owner, turns, source)
    _require(prior is None)
    store, rid = service.store, entries[0][0]
    ref = turns[0]["product_work"]["product_ref"]
    with store.connect() as db:
        if store.runtime(db, _scope_key(rid)) is not None:
            existing = _pending(store, db, owner, rid)
            _require(existing["entries"] == entries and existing["product_ref"] == ref)
            return _stage_view(existing)
    refs = []
    try:
        for turn in turns:
            refs.append(store.save_input(turn, listing_turn=True))
        with store.transaction() as db:
            if store.runtime(db, _scope_key(rid)) is not None:
                existing = _pending(store, db, owner, rid)
                _require(existing["entries"] == entries and existing["product_ref"] == ref)
                return _stage_view(existing)
            _require(not store.runtime(db, _key(source, owner, ref))
                     and store.runtime(db, _group_scope(owner, ref)) is None
                     and store.runtime(db, "listing_program:" + _key(_SOURCE, owner, ref)) is None)
            store.set_runtime(db, _group_scope(owner, ref), rid)
            for item, _ in entries:
                _require(store.runtime(db, _scope_key(item)) is None
                         and not db.execute("SELECT 1 FROM requests WHERE id=? LIMIT 1", (item,)).fetchone())
                if item != rid:
                    store.set_runtime(db, _scope_key(item), _child(owner, rid))
            permit = {"state": "prepared_series", "owner": owner, "source": source,
                      "request_id": rid, "product_ref": ref, "entries": entries, "inputs": refs,
                      "activation_id": secrets.token_hex(16)}
            arm_scope(store, db, permit)
        return _stage_view(permit)
    finally:
        # A lost commit acknowledgement must never delete another submitter's
        # retained inputs, or a group that was activated in the meantime.
        with store.connect() as db:
            keep = store.runtime(db, _scope_key(rid)) or {}
            saved = store.read_receipt(db, "text", owner, rid) or {}
        if refs and keep.get("inputs") != refs and saved.get("_input_ref") != refs[0]:
            for name in refs:
                (store.input_dir / name).unlink(missing_ok=True)


def pending(service, owner, rid):
    from services.original_procurement import _ID
    _require(isinstance(rid, str) and re.fullmatch(_ID, rid))
    with service.store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN DEFERRED")
        return _stage_view(_pending(service.store, db, owner, rid))


def activate(service, owner, claim, source):
    """Consume only the pre-existing frozen group. No caller input can reconstruct a lost group."""
    _require(source == _SOURCE and service.admission is not None)
    ids = claim["request_ids"]
    rid = ids[0]
    with service.store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN DEFERRED")
        accepted = service.store.read_receipt(db, "text", owner, rid)
        if accepted:
            _require(accepted.get("_listing_activation") == claim and accepted.get("_source") == source)
            return service._public(accepted)
        # Another activation can spend its ticket before its receipt commits.
        # Use the database snapshot only for loading the frozen inputs. In the
        # existing registration transaction attach() either returns that same
        # receipt or requires the live ticket before inserting anything.
        permit = _prepared_snapshot(service.store, db, owner, rid)
    _require(_stage_view(permit) == claim)
    try:
        turns = [service.store.load_input(name) for name in permit["inputs"]]
    except (OSError, TypeError, ValueError):
        _require(False)
    _validate(owner, turns, source)
    _require(permit["entries"] == [list(service._submission_identity(owner, turn)) for turn in turns])
    with locking_product_conversations([turns[0]]):
        return service._submit_prepared(owner, turns[0], source=source,
                                        _series=(permit["entries"], permit["inputs"][1:]), _activation=permit)


def submit(service, owner, turns, source):
    entries, prior = _submission(service, owner, turns, source)
    if prior is not None:
        return prior
    first = turns[0]
    refs = []
    try:
        for body in turns[1:]:
            refs.append(service.store.save_input(body, listing_turn=True))
        with locking_product_conversations([first]):
            return service._submit_prepared(owner, first, source=source, _series=(entries, refs))
    finally:
        # A concurrent submitter may have committed the identical plan first.
        # Remove only our unused private copies, never a committed input.
        with service.store.connect() as db:
            saved = service.store.read_receipt(db, "text", owner, entries[0][0])
        if not saved or saved.get("_listing_inputs") != refs:
            for name in refs:
                (service.store.input_dir / name).unlink(missing_ok=True)


def listing_text_ended(row):
    """A completed stream and an exact final from the original GET both end a turn."""
    if "_upstream_terminal" in row:
        return row["_upstream_terminal"] is True
    # The bound result reader persists its branch proof, not a streaming
    # marker. Never infer a final from status, a timeout or a partial answer.
    if (row.get("_source") != _SOURCE or not row.get("_turn_end_evidence")
            or row.get("status") != "succeeded" or row.get("upstream_outcome") != "completed"
            or row.get("_executing") is not False or row.get("_turn_reserved") is not False
            or row.get("_submission_started") is not True or row.get("upstream_unfinished")
            or any(row.get(k) for k in ("_send_hold", "_recovery_paused", "_recovery_suppressed",
                                         "recovery_claim_id", "_recovery_claim_id", "error_code", "manual_result"))
            or row.get("parent_message_id") in (row.get("_submission_parent_message_id"),
                                                 row.get("request_parent_message_id"))):
        return False
    from services.text_task_service import TextTaskService
    # A rejected clarification retains the first message ID for audit, but
    # a recovered answer must end the exact user node that was accepted.
    target = row
    if row.get("_listing_program") and row.get("_missing_successor_resume"):
        target = TextTaskService._missing_successor_recovery_receipt(row, saved_result=True) or row
    verified, error, _, _ = TextTaskService._safe_recovery_result(row, target)
    return not error and bool((verified or {}).get("_turn_end_evidence"))


def recovered_answer_tails(store):
    """Replay local result notifications missed by older readers, once at startup."""
    # Start at *current* product tails, not the receipt or input history.
    # Keep the scan read-only. The ordinary resume hook rechecks the exact
    # member in its existing transaction and never submits a model request.
    with store.connect(busy_timeout_secs=0.2) as db:
        return db.execute(
            "SELECT p.name, r.owner, r.id FROM task_runtime p JOIN requests r "
            "ON r.owner=json_extract(p.value,'$.owner') "
            "AND r.id=json_extract(p.value,'$.members[#-1].request_id') "
            "WHERE p.name GLOB 'product_work:*' AND json_extract(p.value,'$.source')=? "
            "AND json_extract(p.value,'$.state')='active' "
            "AND coalesce(json_extract(p.value,'$.admission_control.state'),'active')='active' "
            "AND json_extract(p.value,'$.members[#-1].kind')='text' "
            "AND (json_extract(p.value,'$._listing_program') IS NOT NULL "
            "OR json_extract(p.value,'$._listing_series') IS NOT NULL) "
            "AND json_extract(r.receipt,'$._product_work_key')=p.name "
            "AND json_extract(r.receipt,'$.status')='succeeded' "
            "AND json_type(r.receipt,'$._turn_end_evidence')='object' "
            "AND json_type(r.receipt,'$._upstream_terminal') IS NULL", (_SOURCE,)
        ).fetchall()


def restore_recovered_answer(store, candidate, stop, *, background=False):
    import time
    key, owner, rid = candidate
    # The allocation loop only tries opportunistically. A dedicated result
    # worker can wait its turn behind an image commit without blocking
    # allocation or holding a database lock. Keep stop checks at 50 ms.
    deadline = time.monotonic() + (5 if background else 0.05)
    with store.transaction(busy_timeout_secs=0.05, writer_deadline=deadline, cancelled=stop) as db:
        parent = store.runtime(db, key)
        if (not parent or parent.get("state") != "active" or parent.get("source") != _SOURCE
                or parent.get("owner") != owner or parent.get("results_saved")
                or not (parent.get("_listing_program") or parent.get("_listing_series"))
                or admission_control(parent)["state"] != "active" or not parent.get("members")):
            return
        tail = parent["members"][-1]
        if tail.get("kind") == "text" and tail.get("request_id") == rid:
            store.signal_product_tail(db, parent)


def _ready(current):
    if (current.get("status") != "succeeded" or current.get("_source") != _SOURCE
            or current.get("_executing") is not False or current.get("_turn_reserved") is not False
            or current.get("_send_hold") or current.get("_recovery_paused") or current.get("upstream_unfinished")
            or not listing_text_ended(current) or current.get("upstream_outcome") != "completed"
            or current.get("_submission_started") is not True or current.get("_recovery_claim_id")
            or current.get("recovery_claim_id") or current.get("_listing_more") is not True):
        return False
    return procurement_acknowledged(current.get("content"))


def procurement_acknowledged(content):
    if not isinstance(content, str):
        return False
    # Match procurementReply's whole-message envelopes. A partial snippet or
    # prose containing an acknowledgement cannot authorize another message.
    raw = content.strip()
    wrapped = (re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n[ \t]*```", raw, re.I | re.ASCII)
               or re.fullmatch(r"<escape>([\s\S]*)</escape>", raw))
    ack = _object(wrapped[1].strip() if wrapped else raw)
    return set(ack) == {"received"} and ack["received"] is True


def record_answer(db, owner, request_id, current):
    """Use the same commit as the result. The indexed range contains ready tails only."""
    key = current["_product_work_key"]
    if not _ready(current):
        return
    from services.task_store import TaskStore
    parent = TaskStore.runtime(db, key)
    if (not parent or parent.get("state") != "active" or parent.get("results_saved")
            or admission_control(parent)["state"] != "active"
            or parent.get("_listing_series") != current.get("_listing_first")
            or (parent.get("members") or [{}])[-1].get("request_id") != request_id):
        return
    plan = dict(owner=owner, key=key, index=current["_listing_index"],
                first=current["_listing_first"], current=request_id, account=current["provider_account_identity"])
    db.execute("INSERT OR IGNORE INTO task_runtime(name,value) VALUES(?,?)",
               (_PREFIX + key, json.dumps(plan)))


def attach_archived_successor(store, db, owner, old, receipt, metadata):
    """Only a validated, never-sent replacement can inherit a series.
    The normal retirement and cancellation transaction remains authoritative.
    """
    if not old.get("_listing_first"):
        return
    handoff = receipt.get("_text_account_handoff") or {}
    index = old.get("_listing_index")
    first = old["_listing_first"]
    head = store.read_receipt(db, "text", owner, first)
    key = old.get("_product_work_key")
    parent = store.runtime(db, key)
    _require(head and parent and key and head.get("_product_work_key") == key
             and parent.get("owner") == owner and parent.get("source") == _SOURCE
             and parent.get("state") == "active" and admission_control(parent)["state"] == "active"
             and (parent.get("members") or [{}])[-1].get("request_id") == old["request_id"]
             and handoff.get("mode") == "queued_unsent" and old.get("_archived_account_exit") is True
             and handoff.get("original_request_id") == old["request_id"]
             and metadata == old.get("_product_work") == handoff.get("product_work")
             and old.get("_submission_started") is False and old.get("_listing_replacement") is None
             and type(index) is int and 0 < index < len(head["_listing_series"])
             and head["_listing_series"][index][0] == old["request_id"]
             and old.get("_listing_more") is (index + 1 < len(head["_listing_series"]))
             and (not old["_listing_more"] or parent.get("_listing_series") == first))
    receipt.update(_listing_first=first, _listing_index=index, _listing_more=old["_listing_more"],
                   _listing_replacement=receipt["request_id"])


def _current_session(store, db, plan, head, current):
    """Re-validate the stored cancellation and replacement on later dispatch."""
    from services.text_account_handoff import order_link
    owner = plan["owner"]
    entries = head["_listing_series"]
    alias = current.get("_listing_replacement")
    if not alias:
        _require(current["request_id"] == entries[plan["index"]][0]
                 and head["client_conversation_id"] == current["client_conversation_id"])
        return current["client_conversation_id"]
    child = store.read_receipt(db, "text", owner, alias)
    index = (child or {}).get("_listing_index")
    _require(type(index) is int and 0 < index <= plan["index"] and child["_listing_first"] == plan["first"])
    old = store.read_receipt(db, "text", owner, entries[index][0])
    _require(old and old.get("_listing_first") == plan["first"] and old["_listing_index"] == index
             and old.get("status") == "cancelled" and old.get("error_code") == "PRODUCT_WORK_STEP_CANCELLED"
             and old.get("upstream_outcome") == "not_sent" and old.get("_submission_started") is False
             and (child.get("_text_account_handoff") or {}).get("mode") == "queued_unsent"
             and order_link(old, child) and child.get("_product_work_key") == plan["key"]
             and child.get("_listing_replacement") == alias and _ready(child)
             and current["request_id"] == (alias if index == plan["index"] else entries[plan["index"]][0])
             and all(current.get(k) == child.get(k) for k in (
                 "client_conversation_id", "provider_binding_id", "provider_account_identity", "conversation_id")))
    return child["client_conversation_id"]


def _next(store, db, plan):
    owner, key, index = plan["owner"], plan["key"], plan["index"]
    head = store.read_receipt(db, "text", owner, plan["first"])
    current = store.read_receipt(db, "text", owner, plan["current"])
    parent = store.runtime(db, key)
    if not head or not current or not parent:
        return
    if (not _ready(current) or current.get("_product_work_key") != key
            or current.get("request_id") != plan["current"] or current.get("_listing_index") != index
            or current.get("_listing_first") != plan["first"] or parent.get("_listing_series") != plan["first"]
            or parent.get("state") != "active" or parent.get("owner") != owner or parent.get("source") != _SOURCE
            or admission_control(parent)["state"] != "active" or not parent.get("slot_held")
            or (parent.get("members") or [{}])[-1].get("request_id") != plan["current"]):
        return
    cursor = {field: current.get(field) for field in _CURSOR}
    if not all(isinstance(s, str) and s.strip() for s in cursor.values()):
        return
    entries = head["_listing_series"]
    _require(head.get("_source") == _SOURCE and head.get("_product_work_key") == key
             and entries[0][0] == plan["first"]
             and head["model"] == current["model"])
    client = _current_session(store, db, plan, head, current)
    return (entries[index+1], head["_listing_inputs"][index], cursor, len(entries), client,
            current.get("_listing_replacement"))


def attach(service, db, owner, receipt, body, previous, series, continuation, activation=None):
    """Check and advance the program cursor in the ordinary receipt transaction."""
    from services.original_procurement import _scope_key
    rid = receipt["request_id"]
    if activation is not None:
        _require(series is not None and continuation is None)
        if previous:
            _require(previous.get("_listing_activation") == _stage_view(activation))
        else:
            _require(_pending(service.store, db, owner, rid) == activation
                     and activation["entries"] == series[0] and activation["inputs"][1:] == series[1])
            db.execute("DELETE FROM task_runtime WHERE name=?", (_group_scope(owner, activation["product_ref"]),))
            receipt["_listing_activation"] = _stage_view(activation)
            service.store.set_runtime(db, _scope_key(rid), {"state": "activated_series", "owner": owner, "request_id": rid})
    elif continuation is not None:
        child = service.store.runtime(db, _scope_key(rid))
        if child is not None:
            _require(not previous and child == _child(owner, continuation[0]["first"]))
            db.execute("DELETE FROM task_runtime WHERE name=?", (_scope_key(rid),))
    work = body.get("product_work")
    if series is None and continuation is None:
        return
    if not work or receipt.get("_route") != "chat":
        _require(series is None and continuation is None)
        return
    key = _key(_SOURCE, owner, work["product_ref"])
    store = service.store
    slot = _PREFIX + key
    existing = store.runtime(db, slot)
    if series is not None:
        entries, refs = series
        if previous:
            _require(previous.get("_listing_series") == entries and previous.get("_source") == _SOURCE)
            return
        _require(existing is None and not store.runtime(db, key))
        for item, _ in entries[1:]:
            expected = _child(owner, rid) if activation else None
            _require(store.runtime(db, _scope_key(item)) == expected
                     and not db.execute("SELECT 1 FROM requests WHERE owner=? AND id=?", (owner, item)).fetchone())
        receipt.update(_listing_first=rid, _listing_index=0, _listing_series=entries,
                       _listing_inputs=refs, _listing_more=True)
    elif continuation is not None:
        plan, evidence = continuation
        _require(not previous and existing == plan and plan["owner"] == owner and plan["key"] == key
                 and _next(store, db, plan) == evidence and rid == evidence[0][0])
        index = plan["index"] + 1
        receipt.update(_listing_first=plan["first"], _listing_index=index, _listing_more=index + 1 < evidence[3])
        _require(body["client_conversation_id"] == evidence[4])
        if evidence[5]:
            receipt["_listing_replacement"] = evidence[5]
        db.execute("DELETE FROM task_runtime WHERE name=?", (slot,))


def ready_answers(db):
    return [raw for raw, in db.execute("SELECT value FROM task_runtime WHERE name GLOB 'listing_series:*'")]


def protect_just_committed(db, parents, seen, handoffs, now):
    """Fence only this dispatch decision if an answer beat us to the writer.

    The next admission turn consumes the durable tail. No listener, expiry or
    WB acknowledgement is involved. A tail already inspected but blocked by
    a pause, a changed input or an unavailable conversation consumes no slot.
    """
    import math
    changed = False
    for raw in ready_answers(db):
        if raw in seen:
            continue
        plan = json.loads(raw)
        parent = parents.get(plan["key"])
        if (parent and parent.get("_listing_series") == plan["first"] and parent.get("state") == "active"
                and admission_control(parent)["state"] == "active"
                and (parent.get("members") or [{}])[-1].get("request_id") == plan["current"]):
            handoffs.setdefault(plan["account"], []).append(math.nextafter(now, math.inf))
            changed = True
    return changed


def advance(service):
    """Consume committed answers, without calling the client or the external model."""
    from services.conversation_binding_service import ConversationBindingError
    store = service.store
    with store.connect() as db:
        ready = ready_answers(db)
    for raw in ready:
        if service.admission is None or service.admission._stop.is_set():
            return
        try:
            plan = json.loads(raw)
            with store.connect() as db:
                db.execute("BEGIN")
                evidence = _next(store, db, plan)
            if evidence is None:
                continue
            entry, filename, cursor, _, client, _ = evidence
            template = store.load_input(filename)
            owner = plan["owner"]
            _require(list(service._submission_identity(owner, template)) == entry)
            # The precommitted template may belong to a legacy work with no
            # fairness metadata. Never reconstruct it from today's subscriber.
            _validate_turn(template, entry[0], None, _SOURCE, planned_batch=plan["index"] + 2)
            body = {**template, **cursor, "client_conversation_id": client}
            with locking_product_conversations([body], budget_seconds=0.2):
                if service.admission._stop.is_set():
                    return
                service._submit_prepared(owner, body, source=_SOURCE, _series_next=(plan, evidence))
            # The successor now owns its own canonical body, including the
            # physical cursor. This UUID-named staging file has no other user.
            (store.input_dir / filename).unlink(missing_ok=True)
        except (ConversationBindingError, ValueError, OSError, TypeError, KeyError, IndexError):
            # Never substitute another input or replay the previous message.
            # A single paused or contended product cannot block independent work.
            continue
    return set(ready)
