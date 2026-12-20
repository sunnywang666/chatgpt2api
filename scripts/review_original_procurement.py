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


def _retained_inputs(store, db, series, files, canonical, tracked, refs, clients, steps):
    """Resolve *additional* private inputs through their durable owners.

    A pending template is not a receipt or a sequence anchor. Only accept it
    for a disjoint product after recomputing the original stored digest.
    """
    from services import listing_program as program, listing_sequence
    from services.listing_program_adoption import _layout
    from services.original_procurement import _scope_key
    from services.text_task_service import TextTaskService

    owned = set()
    records = {}

    def load(name):
        _require(name in files and name not in canonical and name not in owned and files[name][-1] == 1)
        owned.add(name)
        value = store.load_input(name)
        _require(type(value) is dict)
        work = value.get("product_work") or {}
        _require(value.get("client_request_id") not in tracked and value.get("client_conversation_id") not in clients
                 and work.get("product_ref") not in refs and work.get("step_ref") not in steps)
        return value

    def check_series(owner, entries, turns, ref):
        listing_sequence._validate(owner, turns, _SOURCE)
        _require(ref not in refs and ref == turns[0]["product_work"]["product_ref"]
                 and entries == [list(TextTaskService._submission_identity(owner, turn)) for turn in turns]
                 and all(turn["client_request_id"] not in tracked and turn["product_work"]["step_ref"] not in steps
                         for turn in turns))

    for (owner, rid), (head, entries, inputs, ref) in series.items():
        _require(head in canonical and head in files and entries[0][0] == rid)
        check_series(owner, entries, [store.load_input(head)] + [load(name) for name in inputs], ref)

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
            check_series(owner, state["entries"], [load(key) for key in state["inputs"]], ref)
            continue

        body = load(state["input"])
        _require(name == program._PROGRAM + _layout(owner, body)[0] and program._digest(body) == state["digest"]
                 and state["ref"] == body["product_ref"] and state["client"] == body["client_conversation_id"]
                 and state["id"] == body["program_id"] and state["fairness"] == body["fairness"]
                 and state["procurement_turns"] == body["procurement_turns"]
                 and all(t["request_id"] not in tracked and t["step_ref"] not in steps for t in body["procurement_turns"]))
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
    return owned, records


def _series_link(receipt):
    return (receipt["_input_ref"], receipt["_listing_series"], receipt["_listing_inputs"],
            receipt["_product_work"]["product_ref"])


def _ledger(store, db, owner, items, review):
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
    canonical, order, lower, anchors, series = set(), {}, [], [], {}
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
    folder = store.input_dir
    _require(folder.is_dir() and not folder.is_symlink())
    files = _inventory(folder)
    _require(canonical <= files.keys())
    try:
        auxiliary, records = _retained_inputs(store, db, series, files, canonical, tracked, refs, clients, steps)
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
    return evidence, anchor, active, images, files, records, series


def review_intake(path, envelope, *, apply=False):
    owner, items = envelope["owner"], envelope["candidates"]
    _require(isinstance(owner, str) and owner.strip() and set(envelope) <= {"owner", "candidates", "review"})
    _validate(items)
    seen = envelope.get("review")
    _require(not apply or isinstance(seen, dict))
    _require(path.is_file() and not path.is_symlink())
    store = TaskStore(path)
    uri = path.resolve().as_uri()
    with closing(sqlite3.connect(uri+"?mode=ro", uri=True, timeout=5)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        evidence, anchor, active, images, files, records, series = _ledger(store, db, owner, items, seen)
        proposed = [review_scope(store, db, owner, item, anchor) for item in items]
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
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(512_001)
        _require(len(raw) <= 512_000)
        print(json.dumps(review_intake(args.database, json.loads(raw), apply=args.apply)))
    except (WorkLifecycleError, OSError, sqlite3.Error, KeyError, TypeError, ValueError, AttributeError):
        print("PROCUREMENT_ORIGINAL_UNPROVEN", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
