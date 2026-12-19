"""Autonomous, acknowledgement-gated supplier image batches for one listing.

Only the original submitter supplies instructions. The answer can unlock the
next frozen turn, never select an account, add a prompt or create a request.
"""
from __future__ import annotations

import json

from services.original_procurement import _CURSOR, _SOURCE, _STEP, _input_identity, _validate_turn, validate_original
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
    _require(source == _SOURCE and isinstance(owner, str) and owner and type(turns) is list and len(turns) >= 2)
    first = turns[0]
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
        _require(step and step[2] == (None if index == len(turns) else str(index)))
        if prefix is None:
            prefix = step[1]
        _require(prefix == step[1] and work.get("product_ref") == first["product_work"]["product_ref"]
                 and work.get("fairness") == first["product_work"].get("fairness")
                 and turn.get("client_conversation_id") == first["client_conversation_id"]
                 and turn.get("model") == first["model"])
        _validate_turn(turn, rid, None, source, planned_batch=index)
        content = turn["messages"][0]["content"]
        prompt = _object(content[0]["text"])
        _require(len(content) <= 33 and type(prompt.get("batch")) is int and prompt["batch"] == index
                 and type(prompt.get("batchCount")) is int and prompt["batchCount"] == len(turns))
        _input_identity(turn)  # reject unreadable data URLs before accepting the first turn
        refs = [label["text"] for label in content[1::2]]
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
        _require(prompt.get("responseRule") == (final_rule if index == len(turns) else _ACK))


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


def submit(service, owner, turns, source):
    entries, prior = _submission(service, owner, turns, source)
    if prior is not None:
        return prior
    first = turns[0]
    refs = []
    try:
        for body in turns[1:]:
            refs.append(service.store.save_input(body))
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


def _ready(current):
    if (current.get("status") != "succeeded" or current.get("_source") != _SOURCE
            or current.get("_executing") is not False or current.get("_turn_reserved") is not False
            or current.get("_send_hold") or current.get("_recovery_paused") or current.get("upstream_unfinished")
            or current.get("_upstream_terminal") is not True or current.get("upstream_outcome") != "completed"
            or current.get("_submission_started") is not True or current.get("_recovery_claim_id")
            or current.get("recovery_claim_id") or current.get("_listing_more") is not True):
        return False
    ack = _object(current.get("content"))
    return set(ack) == {"received"} and ack["received"] is True


def record_answer(db, owner, request_id, current):
    """Use the same commit as the result. The indexed range contains ready tails only."""
    key = current["_product_work_key"]
    if not _ready(current):
        return
    from services.task_store import TaskStore
    parent = TaskStore.runtime(db, key)
    if (not parent or admission_control(parent)["state"] != "active"
            or parent.get("_listing_series") != current.get("_listing_first")
            or (parent.get("members") or [{}])[-1].get("request_id") != request_id):
        return
    plan = dict(owner=owner, key=key, index=current["_listing_index"],
                first=current["_listing_first"], current=request_id, account=current["provider_account_identity"])
    db.execute("INSERT OR IGNORE INTO task_runtime(name,value) VALUES(?,?)",
               (_PREFIX + key, json.dumps(plan)))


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
             and entries[index][0] == plan["current"] and entries[0][0] == plan["first"]
             and head["client_conversation_id"] == current["client_conversation_id"]
             and head["model"] == current["model"])
    return entries[index+1], head["_listing_inputs"][index], cursor, len(entries)


def attach(service, db, owner, receipt, body, previous, series, continuation):
    """Check and move the program cursor in the same transaction as the ordinary receipt."""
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
    rid = receipt["request_id"]
    if series is not None:
        entries, refs = series
        if previous:
            _require(previous.get("_listing_series") == entries and previous.get("_source") == _SOURCE)
            return
        _require(existing is None and not store.runtime(db, key))
        for item, _ in entries[1:]:
            _require(not db.execute("SELECT 1 FROM requests WHERE owner=? AND id=?", (owner, item)).fetchone())
        receipt.update(_listing_first=rid, _listing_index=0, _listing_series=entries,
                       _listing_inputs=refs, _listing_more=True)
    elif continuation is not None:
        plan, evidence = continuation
        _require(not previous and existing == plan and plan["owner"] == owner and plan["key"] == key
                 and _next(store, db, plan) == evidence and rid == evidence[0][0])
        index = plan["index"] + 1
        receipt.update(_listing_first=plan["first"], _listing_index=index, _listing_more=index + 1 < evidence[3])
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
            entry, filename, cursor, _ = evidence
            template = store.load_input(filename)
            owner = plan["owner"]
            _require(list(service._submission_identity(owner, template)) == entry)
            body = {**template, **cursor}
            validate_original(body, entry[0], plan["current"], _SOURCE)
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
