"""Inspect an exact Workbench selection and optionally register its prior review.

Run with python -m scripts.review_original_procurement --database PATH.
stdin contains owner and candidates returned by inspect-procurement-intake.
The default is a SQLite read-only transaction. An authorized --apply requires
the independent reviewed snapshot as 'review' on the same input. It writes
only per-request permissions, never a receipt, a task, a claim or a signal.
"""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

from services.original_procurement import _ID, _SOURCE, _STEP, _require, arm_scope, review_scope
from services.task_store import TaskStore, _CLAIM_METADATA
from services.work_lifecycle import WorkLifecycleError


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(items):
    _require(isinstance(items, list) and 0 < len(items) <= 500)
    for row in items:
        _require(isinstance(row, dict) and set(row) == {"request_id", "previous_id", "organization_id",
                 "product_ref", "step_ref", "prepared_at_ms", "input"})
        previous = row["previous_id"]
        step = _STEP.fullmatch(row["step_ref"])
        _require(step and re.fullmatch(_ID, row["request_id"])
                 and re.fullmatch("product-work-v1:[a-f0-9]{64}", row["product_ref"])
                 and re.fullmatch("[a-f0-9]{64}", row["input"])
                 and isinstance(row["organization_id"], str) and row["organization_id"].strip()
                 and type(row["prepared_at_ms"]) is int and row["prepared_at_ms"] > 0)
        if previous is None:
            _require(step[2] in (None, "1"))
        else:
            _require(re.fullmatch(_ID, previous) and step[2] != "1")
    _require(len({r["organization_id"] for r in items}) == 1)
    for field in ("request_id", "product_ref", "step_ref"):
        _require(len({r[field] for r in items}) == len(items))
    _require(not {r["request_id"] for r in items}.intersection(r["previous_id"] for r in items))


def _predates_sequence(kind, created, first_ms):
    if type(created) in (float, int):
        return 0 < created * 1000 < first_ms
    # The old image writer stored local wall time to the second, without
    # its UTC offset. Even the latest possible instant must predate the
    # selection. Never use this imprecise time as either sequence anchor.
    if (kind != "image" or not isinstance(created, str)
            or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}", created)):
        return False
    try:
        wall = datetime.fromisoformat(created).replace(tzinfo=timezone.utc).timestamp()
    except (ValueError, OverflowError, OSError):
        return False
    # Valid UTC offsets are strictly less than a day in either direction.
    return 0 < wall and (wall + 86400 + 1) * 1000 < first_ms


def _legacy_images(db):
    # A legacy import can change these rows without advancing acceptance_sequence.
    # Bind their identities, clocks, aliases and send state, without reading image data.
    return db.execute(
        f"SELECT task_key,{_CLAIM_METADATA} FROM image_requests INDEXED BY image_requests_claim_receipt_projection "
        f"WHERE json_type({_CLAIM_METADATA},'$._sequence') IS NOT 'integer' ORDER BY task_key"
    ).fetchall()


def _inventory(folder):
    # Only immutable JSON files can carry inputs. In-progress binary image
    # outputs have no authority over the original text request.
    found = {}
    with os.scandir(folder) as files:
        for file in files:
            if file.name.endswith(".json"):
                _require(file.is_file(follow_symlinks=False))
                st = file.stat(follow_symlinks=False)
                found[file.name] = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns, st.st_nlink)
    return found


def _receipt_row(db, kind, owner, rid):
    if kind == "text":
        return db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
    _require(kind == "image")
    return db.execute("SELECT NULL,receipt FROM image_requests WHERE task_key=?", (owner + ":" + rid,)).fetchone()


def _validated_turn_hash(turn):
    """Stream the same canonical JSON as text_request_hash after _validate.

    Only image URLs in the single ordered message are elided from the small
    JSON buffer. They contain plain ASCII data URLs. A matching field in
    unrelated metadata or a value requiring escaping uses the normal encoder.
    """
    from services.receipt_inputs import text_request_bytes, text_request_hash

    message, = turn["messages"]
    content = list(message["content"])
    urls = []
    for index in range(2, len(content), 2):
        url = content[index]["image_url"]["url"]
        if not (url.isascii() and url.isprintable()) or '"' in url or "\\" in url:
            return text_request_hash(turn)
        urls.append(url)
        content[index] = {**content[index], "image_url": {"url": None}}
    pieces = text_request_bytes({**turn, "messages": [{**message, "content": content}]}).split(b'"url":null')
    if len(pieces) != len(urls) + 1:
        return text_request_hash(turn)
    digest = hashlib.sha256(pieces[0])
    for url, tail in zip(urls, pieces[1:]):
        digest.update(b'"url":"')
        digest.update(url.encode("ascii"))
        digest.update(b'"')
        digest.update(tail)
    return digest.hexdigest()


def _retained_inputs(store, db, series, reservations, files, first_ms, canonical, tracked, refs, clients, steps,
                     *, media):
    """Resolve *additional* private inputs through their durable owners.

    A pending template is not a receipt or a sequence anchor. Only accept it
    for a disjoint product after recomputing the original stored digest.
    """
    from services import listing_program as program, listing_sequence
    from services.listing_program_adoption import _layout
    from services.original_procurement import _scope_key
    from services.receipt_inputs import text_request_hash, verified_retryable_empty, _request_hash

    owned = set()
    records = {}
    committed = {}

    def submission_identity(owner, body):
        request_id = body.get("client_request_id")
        _require(owner and isinstance(request_id, str) and request_id == request_id.strip() and 0 < len(request_id) <= 200)
        return request_id, text_request_hash(body)

    # Supplier turns can each contain a full batch of inline images. Decode
    # those packed JSON documents from bytes once, keeping the same private
    # file checks, unpacker, validation and canonical request hashes.
    def read_turn(handle):
        from pydantic_core import from_json
        return from_json(handle.buffer.read(), allow_inf_nan=False, cache_strings="keys")

    def reserve(name):
        _require(name in files and name not in canonical and name not in owned and files[name][-1] == 1)
        owned.add(name)
        return name

    def load(name):
        return read_input(reserve(name))

    def read_input(name, *, turn=False):
        value = store.load_input(name, read_json=read_turn) if turn else store.load_input(name)
        _require(type(value) is dict)
        payload = value.get("payload", {})
        for content in (value, payload):
            _require(isinstance(content, dict) and content.get("client_request_id") not in tracked
                     and content.get("client_conversation_id") not in clients)
            for field in ("product_work", "_product_work"):
                work = content.get(field) or {}
                _require(work.get("product_ref") not in refs and work.get("step_ref") not in steps)
        return value

    def snapshot(kind, owner, rid):
        row = _receipt_row(db, kind, owner, rid)
        _require(row and (kind == "image" or row[0]))
        committed[kind, owner, rid] = row
        return json.loads(row[1])

    def original_row(owner, rid):
        receipt = snapshot("text", owner, rid)
        _require(receipt.get("_source") == _SOURCE and receipt.get("request_id") == rid)
        return receipt

    def used_template(owner, rid, entries, index, ref):
        # advance() removes a template only after inserting the corresponding
        # original with a cursor. Reconstruct that template from the committed
        # input, never from the current model, another product or a retry.
        from services.original_procurement import _CURSOR
        from services.product_work import _key
        child_id, frozen_hash = entries[index]
        child = original_row(owner, child_id)
        key = _key(_SOURCE, owner, ref)
        _require(child["_listing_first"] == rid and type(child["_listing_index"]) is int
                 and child["_listing_index"] == index and child["_listing_more"] is (index + 1 < len(entries))
                 and child["_product_work_key"] == key and child["_input_ref"] in canonical)
        prior_id = entries[index - 1][0]
        alias = child.get("_listing_replacement")
        if alias:
            changed = original_row(owner, alias)
            at = changed["_listing_index"]
            _require(type(at) is int and 0 < at < index)
            original_row(owner, entries[at][0])
            if at == index - 1:
                prior_id = alias
        previous = original_row(owner, prior_id)
        _require(listing_sequence._ready(previous) and previous["_listing_first"] == rid
                 and previous["_listing_index"] == index - 1 and type(previous["_listing_index"]) is int
                 and previous["_product_work_key"] == key and previous.get("_listing_replacement") == alias)
        head = original_row(owner, rid)
        plan = {"owner": owner, "first": rid, "index": index - 1, "key": key}
        client = listing_sequence._current_session(store, db, plan, head, previous)
        return (child["_input_ref"], child_id, committed["text", owner, child_id][0], child["_product_work"],
                {k: previous[k] for k in _CURSOR}, client, head["client_conversation_id"], frozen_hash)

    def read_used(owner, record):
        name, child_id, digest, work, cursor, client, initial_client, frozen_hash = record
        body = store.load_input(name, read_json=read_turn)
        _require(submission_identity(owner, body) == (child_id, digest) and body["product_work"] == work
                 and all(isinstance(body[k], str) and body[k].strip() and body[k] == v for k, v in cursor.items())
                 and body["client_conversation_id"] == client)
        return listing_sequence.used_template(body, initial_client, frozen_hash)

    def check_series(owner, entries, ref, head, templates):
        def turns():
            if head is not None:
                yield store.load_input(head, read_json=read_turn)
            for template in templates:
                yield read_input(template, turn=True) if isinstance(template, str) else read_used(owner, template)

        def match(index, turn):
            rid = turn["client_request_id"]
            _require(ref == turn["product_work"]["product_ref"] and rid not in tracked
                     and turn["product_work"]["step_ref"] not in steps
                     and entries[index - 1] == [rid, _validated_turn_hash(turn)])

        _require(ref not in refs)
        listing_sequence._validate_turns(owner, turns(), _SOURCE, len(entries), match)

    for (owner, rid), (head, entries, inputs, ref) in series.items():
        _require(head in canonical and head in files and entries[0][0] == rid)
        _require(len(entries) == len(inputs) + 1 and len(set(inputs)) == len(inputs))
        templates = [reserve(name) if name in files else used_template(owner, rid, entries, index, ref)
                     for index, name in enumerate(inputs, 1)]
        names = [head, *(item if isinstance(item, str) else item[0] for item in templates)]
        media[owner, rid] = (check_series, (owner, entries, ref, head, templates), [files[key] for key in names])

    # These reservations can own a second file even after their child was
    # committed. Verify the precise source and bytes of the extra input.
    # The fact that a receipt mentions a filename is not sufficient.
    for kind, owner, rid, slot, name in reservations:
        _require(name not in canonical)
        if name not in files or files[name][-2] < first_ms * 1_000_000:
            continue
        from services.generation_completion import GenerationCompletionService
        from services import image_quota_successor, retired_image_handoff
        root = snapshot(kind, owner, rid)
        state = root[slot]
        retired = slot == retired_image_handoff.ROOT_FIELD
        child_id = state["attempt_id" if retired else "replacement_id"]
        _require(isinstance(child_id, str) and child_id not in tracked and child_id != rid
                 and re.fullmatch(("retired-image-" if retired else "completion-") + "[0-9a-f]{32}", child_id)
                 and root["_input_ref"] in canonical and not root.get("_completion_of"))
        original = store.load_input(root["_input_ref"])
        prepared = load(name)
        if kind == "image":
            _require(root["owner_id"] == owner and original["identity"]["id"] == owner
                     and root["id"] == rid and root["request_hash"] == _request_hash(original["mode"], original["payload"]))
            original_payload, payload = original["payload"], prepared["payload"]
        else:
            _require(root["request_id"] == rid and submission_identity(owner, original)
                     == (rid, committed[kind, owner, rid][0]))
            original_payload, payload = original, prepared
        for value in (original_payload, payload):
            work = value.get("product_work") or {}
            _require(value.get("client_request_id") not in tracked and value.get("client_conversation_id") not in clients
                     and work.get("product_ref") not in refs and work.get("step_ref") not in steps)
        if retired:
            _require(kind == "image")
            expected = retired_image_handoff.prepared_body(original, root, child_id)
            marker = {**expected["payload"][retired_image_handoff.FIELD], "prepared_input": name}
            if "registered" in state:
                child = snapshot("image", owner, child_id)
                _require(retired_image_handoff.registration_successor(root, child)
                         and child["_input_ref"] in canonical and store.load_input(child["_input_ref"]) == prepared
                         and child["request_hash"] == _request_hash(prepared["mode"], payload))
                marker["registered"] = True
            _require(state == marker)
        elif state.get("quota_failover"):
            _require(kind == "image" and state["quota_failover"] is True)
            expected = {**original, "payload": image_quota_successor._payload(original_payload, root, child_id)}
        else:
            expected = GenerationCompletionService.prepared_body(
                kind, rid, root, child_id, original,
                retryable_empty=kind == "text" and verified_retryable_empty(root))
        _require(prepared == expected)
        if not retired:
            # Registration writes a second, canonical input. If there is a
            # child, prove that this reservation belongs to that exact row.
            # Recheck its presence and raw receipt at the write boundary too.
            identity = kind, owner, child_id
            row = committed[identity] = _receipt_row(db, *identity)
            if row is None:
                _require("registered_id" not in state and state.get("selected_id") != child_id)
                continue
            child = json.loads(row[1])
            _require(child.get("_completion_of") == rid and child["_input_ref"] in canonical
                     and store.load_input(child["_input_ref"]) == prepared)
            if kind == "text":
                _require(child["request_id"] == child_id
                         and submission_identity(owner, prepared) == (child_id, row[0]))
            else:
                _require(child["id"] == child_id and child["owner_id"] == owner
                         and child["request_hash"] == _request_hash(prepared["mode"], payload))
                if state.get("quota_failover"):
                    _require(image_quota_successor.registration_successor(root, child, for_result=True)
                             and child["_image_quota_failover"] == payload["_image_quota_failover"]
                             and ("quota_history" not in state or state.get("registered_id") == child_id))

    def check_program(owner, name, raw):
        state = json.loads(raw)
        body = read_input(state["input"])
        _require(name == program._PROGRAM + _layout(owner, body)[0] and program._digest(body) == state["digest"]
                 and state["ref"] == body["product_ref"] and state["client"] == body["client_conversation_id"]
                 and state["id"] == body["program_id"] and state["fairness"] == body["fairness"]
                 and state["procurement_turns"] == body["procurement_turns"]
                 and all(t["request_id"] not in tracked and t["step_ref"] not in steps for t in body["procurement_turns"]))

    for name, raw in db.execute("""SELECT name,value FROM task_runtime WHERE name GLOB 'listing_program:*'
        OR (name GLOB 'original_procurement:*' AND json_extract(value,'$.state')='prepared_series')"""):
        state = json.loads(raw)
        owner, ref = state["owner"], state.get("ref") or state.get("product_ref")
        _require(owner and ref and ref not in refs)
        records[name] = raw
        if name.startswith("original_procurement:"):
            rid = state["request_id"]
            _require(name == _scope_key(rid) and state["source"] == _SOURCE and state["entries"][0][0] == rid
                     and store.runtime(db, listing_sequence._group_scope(owner, ref)) == rid)
            templates = [reserve(key) for key in state["inputs"]]
            media[name] = (check_series, (owner, state["entries"], ref, None, templates), [files[key] for key in templates])
            continue

        filename = reserve(state["input"])
        media[name] = (check_program, (owner, name, raw), [files[filename]])
        if "previous_procurement" in state:
            previous = state["previous_procurement"]
            position = len(state["procurement_turns"])
            _require(len(state["turns"]) > position and program._all_original_batches(state)
                     and state["turns"][position]["step"] == program._CLARIFY
                     and state["turns"][position]["stage"] == "diagnose"
                     and previous["code"] == program._MISSING_DECISION)
            prior = load(previous["output"])
            _require(prior == {"state": "blocked", "code": previous["code"]}
                     and program._digest(prior) == previous["output_digest"])
        for field in ("market", "output"):
            if field in state:
                _require(program._digest(load(state[field])) == state[field + "_digest"])
        for turn in state["turns"]:
            descriptor = load(turn["descriptor"])
            _require(turn["rid"] not in tracked and turn["step_ref"] not in steps and turn["client"] not in clients
                     and program._digest(descriptor) == turn["descriptor_digest"]
                     and descriptor["stepId"] == turn["step"] and descriptor["stage"] == turn["stage"])
            if "rendered" in turn:
                raw_image = load(turn["rendered"])
                _require(turn["kind"] == "image" and set(raw_image) == {"data"}
                         and program._hash(raw_image["data"]) == turn["rendered_sha256"])
    def retired_input(owner, root, work, origin):
        # This proves historical file ownership only. Asking whether a live
        # account may switch would initialize the scheduler in a read-only CLI.
        from services.account_exit import _key as archive_key
        from services.retired_image_handoff import ROOT_FIELD, prepared_body, _child_identity
        _require(snapshot("image", owner, origin["id"]) == origin and origin["owner_id"] == owner
                 and origin["_input_ref"] in canonical and root["_input_ref"] in canonical
                 and origin.get("_submission_started") is False and not origin.get("upstream_submission_started")
                 and work["key"] == root["_product_work_key"] and origin["_sequence"] < root["_sequence"])
        for key in (archive_key(origin), work["key"]):
            raw = db.execute("SELECT value FROM task_runtime WHERE name=?", (key,)).fetchone()
            _require(raw and raw[0])
            records[key] = raw[0]
        source = store.load_input(origin["_input_ref"])
        stored = store.load_input(root["_input_ref"])
        prepared = store.load_input(origin[ROOT_FIELD]["prepared_input"])
        return (source["identity"]["id"] == owner and origin["request_hash"] == _request_hash(source["mode"], source["payload"])
                and _child_identity(origin, root, prepared)
                and stored == prepared == prepared_body(source, origin, root["id"]))

    # A later quota refusal replaces the pointer on the root. The former
    # template remains on disk. It can be associated only with the single
    # canonical, refused child proven by the complete quota history.
    old_children = set()
    for name in files.keys() - canonical - owned:
        if files[name][-2] < first_ms * 1_000_000:
            continue
        from services.image_quota_successor import _history_rows
        body = load(name)
        payload = body["payload"]
        marker = payload["_image_quota_failover"]
        owner, rid, child_id = body["identity"]["id"], marker["original_request_id"], marker["replacement_id"]
        _require(all(isinstance(value, str) and value for value in (owner, rid, child_id))
                 and (owner, child_id) not in old_children and rid not in tracked and child_id not in tracked)
        root = snapshot("image", owner, rid)
        state = root["_completion"]
        _require(state.get("quota_history") and state["replacement_id"] != child_id)
        previous = _history_rows(store, db, root, current=None, registering=not state.get("registered_id"),
                                 for_result=True, verify_retired=lambda work, origin: retired_input(owner, root, work, origin))
        _require(previous)
        for row in previous:
            _require(snapshot("image", owner, row["id"]) == row)
        matches = [row for row in previous[1:] if row["id"] == child_id]
        _require(len(matches) == 1 and matches[0].get("_image_quota_failover") == marker
                 and matches[0]["_input_ref"] in canonical and store.load_input(matches[0]["_input_ref"]) == body)
        old_children.add((owner, child_id))

    return owned, records, committed


def _series_link(receipt):
    return (receipt["_input_ref"], receipt["_listing_series"], receipt["_listing_inputs"],
            receipt["_product_work"]["product_ref"])


def _ledger(store, db, owner, items, review, media):
    # Check the authoritative posting order across both media types. A new
    # unrelated receipt after a restore cannot re-create the reviewed range.
    first = min(row["prepared_at_ms"] for row in items)
    last = max(row["prepared_at_ms"] for row in items)
    active = store.runtime(db, "acceptance_sequence", 0)
    through = review["through"] if review is not None else active
    _require(type(through) is int and type(active) is int and 0 < through <= active)
    tracked = {row["request_id"] for row in items}
    refs = {row["product_ref"] for row in items}
    steps = {row["step_ref"] for row in items}
    clients = {"direct-listing-product:" + ref for ref in refs}
    # Capture names beside the SQLite snapshot. A large receipt scan can
    # otherwise expose the file of a later writer but not its owning row.
    folder = store.input_dir
    _require(folder.is_dir() and not folder.is_symlink())
    files = _inventory(folder)
    canonical, order, lower, anchors, series, reservations = set(), {}, [], [], {}, []
    org = items[0]["organization_id"]
    for kind, principal, rid, receipt in store._projected_receipts(db, "", ()):
        work = receipt.get("_product_work") or {}
        _require(rid not in tracked and work.get("step_ref") not in steps)
        for key in ("request_id", "id", "_supersedes_request_id", "_previous_request_id", "_retry_unsent_of",
                    "_codex_fallback_of", "_completion_of", "_same_session_retry_of"):
            _require(receipt.get(key) not in tracked)
        key, seq, when = receipt.get("_input_ref"), receipt.get("_sequence"), receipt.get("created_at")
        if key:
            _require(key not in canonical)
            canonical.add(key)
        for slot in ("_completion", "_retired_image_reservation"):
            extra = (receipt.get(slot) or {}).get("prepared_input")
            if extra:
                reservations.append((kind, principal, rid, slot, extra))
        if "_listing_inputs" in receipt:
            _require(kind == "text" and receipt.get("_source") == _SOURCE and receipt.get("_listing_first") == rid)
            series[principal, rid] = _series_link(receipt)
        if type(seq) is not int:
            _require(seq is None and _predates_sequence(kind, when, first))
            continue
        _require(0 < seq <= active and seq not in order)
        order[seq] = [seq, kind, principal, rid, key]
        if type(when) in (int, float) and seq <= through:
            if when * 1000 < first:
                lower.append(seq)
            if (when * 1000 > last and kind == "text" and principal == owner and key
                    and receipt.get("_source") == _SOURCE
                    and (work.get("fairness") or {}).get("organization_id") == org):
                anchors.append((seq, rid))
    _require(lower and anchors)
    start = max(lower)
    _require(start <= through and active - start < len(order))
    _require(all(i in order and order[i][4] for i in range(start, active + 1)))
    _require(canonical <= files.keys())
    try:
        auxiliary, records, committed = _retained_inputs(store, db, series, reservations, files, first, canonical,
                                                          tracked, refs, clients, steps, media=media)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, WorkLifecycleError):
        _require(False)
    # Even an unlinked file may still identify the original. A newer orphan
    # or an unreadable input requires separate reconciliation, never a replay.
    for name in files.keys() - canonical - auxiliary:
        _require(files[name][-1] == 1 and files[name][-2] < first * 1_000_000)
        body = store.load_input(name)
        _require(isinstance(body, dict))
        work = body.get("product_work") or {}
        _require(body.get("client_request_id") not in tracked and body.get("client_conversation_id") not in clients
                 and work.get("product_ref") not in refs and work.get("step_ref") not in steps)
    anchor_seq, anchor = max(anchors)
    _require(anchor_seq > start)
    images = _legacy_images(db)
    evidence = {"first": start, "through": through,
                "ledger": _hash([[order[i] for i in range(start, through+1)], images]),
                "selection": _hash([owner, items])}
    if review is not None:
        _require(review == evidence)
    return evidence, anchor, active, images, files, records, series, committed


def review_intake(path, envelope, *, apply=False, media_window=None):
    owner, items = envelope["owner"], envelope["candidates"]
    _require(isinstance(owner, str) and owner.strip() and set(envelope) <= {"owner", "candidates", "review"})
    _validate(items)
    seen = envelope.get("review")
    _require(not apply or isinstance(seen, dict))
    _require(path.is_file() and not path.is_symlink())
    store = TaskStore(path)
    uri = path.resolve().as_uri()
    # Only the private operator command supplies these values. It obtains them
    # from successful read-only invocations for the same instance, deployment,
    # ordered selection and ledger. No public task can supply a checked input.
    windowed = media_window is not None
    if windowed:
        _require(type(media_window) is list and len(media_window) <= 1024
                 and all(isinstance(token, str) and re.fullmatch("[0-9a-f]{64}", token) for token in media_window)
                 and len(set(media_window)) == len(media_window) and (not media_window or isinstance(seen, dict)))
    earlier = set(media_window or ())
    deadline = time.monotonic() + 45
    # Always rebuild owners, reservations, order and file inventory. In a
    # window reuse only the exact previous validation arguments (including
    # consumed originals), their file identities and this checked selection.
    # A grant still reads any last-minute changes, as in a one-shot review.
    checked = {}
    for snapshot in range(3):
        media = {}
        # Only a read-only page may restart once, within the original budget.
        # A changing inventory cannot prove absence or grant a permission.
        initial_page = windowed and not apply and snapshot == 0
        directory_mtime = store.input_dir.lstat().st_mtime_ns if initial_page else None
        with closing(sqlite3.connect(uri+"?mode=ro", uri=True, timeout=5)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            version = db.execute("PRAGMA data_version").fetchone() if initial_page else None
            try:
                evidence, anchor, active, images, files, records, series, committed = _ledger(
                    store, db, owner, items, seen, media)
            except (WorkLifecycleError, FileNotFoundError):
                db.rollback()
                if not initial_page or time.monotonic() >= deadline:
                    raise
                # prepare() stages a file before its SQLite transaction.
                # Release this reader, then give that writer a chance to
                # publish the owner. No lock or approval is held here.
                if store.input_dir.lstat().st_mtime_ns != directory_mtime:
                    until = min(deadline, time.monotonic() + 0.5)
                    while db.execute("PRAGMA data_version").fetchone() == version and time.monotonic() < until:
                        time.sleep(0.025)
                elif db.execute("PRAGMA data_version").fetchone() == version:
                    raise
                continue
            if windowed:
                tokens = {key: _hash([evidence, key, task[1], task[2]]) for key, task in media.items()}
            pending = {key: task for key, task in media.items()
                       if checked.get(key) != task[1:] and (not windowed or tokens[key] not in earlier)}
            if not pending:
                proposed = [review_scope(store, db, owner, item, anchor) for item in items]
                break
        # At most one catch-up for groups added during the initial scan.
        # Never issue approval from the snapshot preceding a media read.
        _require(snapshot < 2)
        try:
            for key, (validate, args, stats) in pending.items():
                validate(*args)
                checked[key] = (args, stats)
                if windowed and not apply and (len(checked) >= 48 or time.monotonic() >= deadline):
                    break
        except FileNotFoundError:
            # A normal advance commits the next original turn and removes
            # its template. Reconstruct it only from a new committed receipt.
            if initial_page and time.monotonic() < deadline and store.input_dir.lstat().st_mtime_ns != directory_mtime:
                checked.clear()
                continue
            _require(False)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, WorkLifecycleError):
            _require(False)
        if windowed and not apply:
            # This result cannot authorize anything. A subsequent inspection
            # must find no remaining work in a fresh database snapshot.
            return {"state": "checking", "count": len(items), "review": evidence,
                    "checked": [tokens[key] for key in checked]}
    if not apply:
        return {"state": "inspected", "count": len(items), "review": evidence}
    with ExitStack() as rollback, closing(sqlite3.connect(uri+"?mode=rw", uri=True, timeout=5)) as db:
        db.execute("BEGIN IMMEDIATE")
        _require(store.runtime(db, "acceptance_sequence", 0) == active and _legacy_images(db) == images)
        for item, permit in zip(items, proposed):
            _require(review_scope(store, db, owner, item, anchor) == permit)
            _require(not db.execute("SELECT 1 FROM requests WHERE id=? LIMIT 1", (item["request_id"],)).fetchone())
            ticket = arm_scope(store, db, permit)
            rollback.callback(ticket.unlink, missing_ok=True)
        # A freeze can create a file before the SQLite transaction. Compare
        # again after the proposals, without doing media IO under the writer.
        for name, value in records.items():
            _require(db.execute("SELECT value FROM task_runtime WHERE name=?", (name,)).fetchone() == (value,))
        for identity, row in committed.items():
            _require(_receipt_row(db, *identity) == row)
        for (principal, rid), frozen in series.items():
            _require(_series_link(store.read_receipt(db, "text", principal, rid)) == frozen)
        with store.input_directory(review=True) as directory:
            _require(_inventory(directory) == files)
            db.commit()
            rollback.pop_all()
    return {"state": "reviewed", "reviewed": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--media-window", action="store_true", help="resume checked inputs from the private operator")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(512_001)
        _require(len(raw) <= 512_000)
        envelope = json.loads(raw)
        _require(isinstance(envelope, dict))
        window = envelope.pop("checked") if args.media_window else None
        _require(not args.media_window or type(window) is list)
        print(json.dumps(review_intake(args.database, envelope, apply=args.apply, media_window=window)))
    except (WorkLifecycleError, OSError, sqlite3.Error, KeyError, TypeError, ValueError, AttributeError):
        print("PROCUREMENT_ORIGINAL_UNPROVEN", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
