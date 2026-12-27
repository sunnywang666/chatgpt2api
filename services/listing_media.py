"""Reclaim duplicate listing pictures after the original answer was committed.

Both the idle dispatcher and the offline page reader use this implementation.
The receipt and the plan remain immutable. No model or network operations.
"""
from __future__ import annotations

from contextlib import closing
import gzip
import json
import os
import sqlite3
import stat
import uuid

from services import listing_program as program
from services.product_work import _CANCELLED_UNSENT_STEP, product_lifecycle
from services.text_account_handoff import FIELD, QUEUED_MODE, order_link
from services.receipt_inputs import (_listing_check as check, _request_hash, listing_image_urls,
                                    pack_answered_pictures, restore_listing_step, text_request_hash)
from services.task_store import LISTING_STREAM_LIMIT, _unpack, _unpack_input


def _saved(store, db, kind, owner, rid):
    row = store.read_receipt(db, kind, owner, rid)
    if (not row or row.get("_source") != program._SOURCE or not row.get("_input_ref")
            or row.get("_upstream_terminal", True) is not True
            or any(row.get(k) for k in ("_recovery_paused", "_send_hold", "_recovery_suppressed",
                                        "manual_result", "error_code"))
            or not all(isinstance(row.get(k), str) and row[k].strip() for k in program._CURSOR)):
        return None
    if kind == "text":
        if (row.get("request_id") != rid or not program._saved_current_session_result(row)
                or row["parent_message_id"] in (row.get("request_parent_message_id"),
                                                 row.get("_submission_parent_message_id"))):
            return None
        digest, = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
    else:
        if (kind != "image" or row.get("id") != rid or row.get("owner_id") != owner
                or not program._saved_current_image_result(row)):
            return None
        digest = row["request_hash"]
    return row, digest


def _selection(store, db, kind, owner, rid):
    current = _saved(store, db, kind, owner, rid)
    if not current:
        return None
    row, digest = current
    work = row.get("_product_work")
    if not isinstance(work, dict) or not work.get("product_ref"):
        return None
    ref = work["product_ref"]
    key = program._key(program._SOURCE, owner, ref)
    if row.get("_product_work_key") != key:
        return None
    parent = store.runtime(db, key)
    if (not parent or parent.get("key") != key or parent.get("owner") != owner
            or parent.get("product_ref") != ref or parent.get("source") != program._SOURCE
            or parent.get("fairness") != work.get("fairness") or parent.get("material_released")
            or program.admission_control(parent)["state"] != "active"):
        return None
    members = parent.get("members", [])
    member = dict(kind=kind, owner=owner, request_id=rid, step_ref=work["step_ref"])
    if members.count(member) != 1:
        return None
    first = members[0]
    plan = store.runtime(db, program._PROGRAM + key)
    proof = program._proof(row, kind)
    if plan:
        if (plan.get("owner") != owner or plan.get("ref") != ref or not plan.get("id")
                or row.get("_listing_program") != plan["id"] or parent.get("_listing_program") != plan["id"]
                or plan.get("fairness") != work.get("fairness")):
            return None
        # A formerly standalone first turn can already supply later turns.
        # It must remain a literal even after its product joins a program.
        if plan.get("adopted_first") and first == member and len(members) > 1:
            return None
        entries = [e for e in plan["turns"] if e["kind"] == kind and e["step_ref"] == work["step_ref"]
                   and rid in program._turn_ids(e) and e.get("proof") == proof]
        if len(entries) != 1:
            return None
        source = ("plan", plan["input"], plan["digest"])
        source_id = plan["id"]
    elif kind == "text" and (row.get(FIELD) or {}).get("mode") == QUEUED_MODE:
        # A fresh conversation can include images that existed only on the
        # withdrawn, never-sent input. Leave that exact original untouched.
        source_id = row.get("_supersedes_request_id")
        original = store.read_receipt(db, "text", owner, source_id)
        if (not original or not order_link(original, row) or original.get("_product_work") != work
                or original.get("_executing") or original.get("_turn_reserved")
                or original.get("status") != "cancelled" or original.get("_submission_started") is not False
                or original.get("upstream_outcome") != "not_sent" or original.get("upstream_unfinished") is not False
                or original.get("error_code") != "PRODUCT_WORK_STEP_CANCELLED"
                or {**member, "request_id": source_id} not in members[:members.index(member)]):
            return None
        cancellation = original.get(_CANCELLED_UNSENT_STEP) or {}
        original_hash, = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                    (owner, source_id)).fetchone()
        if (cancellation.get("parent_key") != key or cancellation.get("request_hash") != original_hash
                or original_hash != row.get("_supersedes_input_hash")):
            return None
        source = ("text", original["_input_ref"], original_hash)
    else:
        # A legacy product uses only its original first text. Never promote
        # a later turn, an unsuccessful request, or someone else's reply.
        if (parent.get("_listing_program") or row.get("_listing_program") or first == member
                or first.get("kind") != "text" or first.get("owner") != owner):
            return None
        source_id = first["request_id"]
        answer = _saved(store, db, "text", owner, source_id)
        if not answer:
            return None
        anchor, original_hash = answer
        original_work = anchor.get("_product_work") or {}
        if (anchor.get("_product_work_key") != key or original_work.get("product_ref") != ref
                or original_work.get("step_ref") != first["step_ref"]
                or original_work.get("fairness") != work.get("fairness") or anchor.get("_listing_program")):
            return None
        source = ("text", anchor["_input_ref"], original_hash)
    check(source[1] != row["_input_ref"])
    return row["_input_ref"], digest, work, proof, source, source_id


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            st.st_mode, st.st_uid, st.st_gid, st.st_nlink)


def _stat(folder, name):
    check(isinstance(name, str) and len(name) == 37 and name.endswith(".json")
          and not set(name[:-5]).difference("0123456789abcdef"))
    st = os.stat(name, dir_fd=folder, follow_symlinks=False)
    check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
          and stat.S_IMODE(st.st_mode) == 0o600)
    return st


def _snapshot(db, store, turn):
    db.execute("BEGIN")
    try:
        return _selection(store, db, *turn)
    finally:
        db.rollback()


def _publish(store, db, turn, choice, folder, before, source_stat, encoded):
    name, _, _, _, source, _ = choice
    free = os.fstatvfs(folder)
    check(free.f_bavail * free.f_frsize > 2 * len(encoded))
    temp = "." + uuid.uuid4().hex + ".partial"
    fd = os.open(temp, os.O_RDWR | os.O_NOFOLLOW | os.O_EXCL | os.O_CREAT, 0o600, dir_fd=folder)
    created = os.fstat(fd)
    try:
        with os.fdopen(fd, "w+b") as out:
            out.write(encoded)
            out.flush()
            os.utime(fd, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.fsync(fd)
            out.seek(0)
            check(out.read() == encoded)
            staged = os.fstat(fd)
            check((staged.st_mode, staged.st_uid, staged.st_gid, staged.st_nlink)
                  == (before.st_mode, before.st_uid, before.st_gid, 1))
        # The same directory section as intake review and the original
        # compactor. No encoding, file reads or waiting for writers in it.
        db.execute("BEGIN")
        try:
            check(_selection(store, db, *turn) == choice)
            # As in the original compactor, retain the last read through
            # rename. A WAL snapshot would allow a concurrent pause to commit.
            check(db.execute("PRAGMA journal_mode").fetchone()[0] in ("delete", "truncate", "persist"))
            with store.input_directory(review=True) as locked:
                check(os.path.samestat(os.fstat(folder), os.fstat(locked)))
                check(_identity(_stat(locked, name)) == _identity(before))
                check(_identity(_stat(locked, source[1])) == _identity(source_stat))
                check(_identity(os.stat(temp, dir_fd=locked, follow_symlinks=False)) == _identity(staged))
                os.replace(temp, name, src_dir_fd=locked, dst_dir_fd=locked)
                created = None
        finally:
            db.rollback()
        os.fsync(folder)
        check(os.path.samestat(staged, _stat(folder, name)))
    finally:
        if created is not None:
            try:
                if os.path.samestat(created, os.stat(temp, dir_fd=folder, follow_symlinks=False)):
                    os.unlink(temp, dir_fd=folder)
            except FileNotFoundError:
                pass


def share(store, db, turn, folder, *, apply, expected=None):
    """Use a current read-only snapshot. Never rewrite a receipt or its source."""
    choice = _snapshot(db, store, turn)
    if expected is not None:
        # A historical preview can pin the exact target and its source.
        # Do not act on a later, independently valid choice for this turn.
        check(apply and choice is not None and choice == expected[0])
    if choice is None:
        return "not_applicable", 0
    kind, owner, rid = turn
    name, digest, work, _, source, source_id = choice
    before = _stat(folder, name)
    if expected is not None:
        check(before.st_size == expected[1])
    packed = store._packed_input(name, json.load)
    if packed[0] == "listing_step":
        # An identical copy of the source is not the committed dependency.
        check(len(packed) == 2 and type(packed[1]) is list
              and packed[1][:5] == [*source, kind, digest])
        body = store.load_input(name)
        _verify(body, kind, owner, rid, work, digest)
        check(_identity(_stat(folder, name)) == _identity(before))
        return "already_shared", 0
    if before.st_size > LISTING_STREAM_LIMIT:
        return "size", 0
    body = _unpack_input(packed)
    _verify(body, kind, owner, rid, work, digest)
    if (kind == "text" and not any(isinstance(s.get("url"), str) and s["url"].startswith("data:image/")
                                  for s in listing_image_urls(body))
            or kind == "image" and not body["payload"].get("images")):
        return "distinct", 0
    source_stat = _stat(folder, source[1])
    original = _unpack_input(store._packed_input(source[1], json.load))
    check(original["program_id" if source[0] == "plan" else "client_request_id"] == source_id)
    compact = pack_answered_pictures(original, source, body, kind, digest)
    if compact is None:
        return "distinct", 0
    encoded = json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    check(len(encoded) <= LISTING_STREAM_LIMIT)
    decoded = json.loads(encoded)
    check(restore_listing_step(decoded[1], lambda _: original, _unpack, LISTING_STREAM_LIMIT) == body)
    if len(encoded) >= 256 * 1024:
        encoded = gzip.compress(encoded, compresslevel=1, mtime=0)
    saved = before.st_size - len(encoded)
    if saved <= 0:
        return "no_reduction", 0
    if not apply:
        return "eligible", saved
    if expected is not None:
        check(len(encoded) == expected[2])
    _publish(store, db, turn, choice, folder, before, source_stat, encoded)
    check(store.load_input(name) == body)
    return "shared", saved


def _verify(body, kind, owner, rid, work, digest):
    if kind == "text":
        check(body.get("client_request_id") == rid and body.get("product_work") == work
              and text_request_hash(body) == digest)
    else:
        check(body["identity"]["id"] == owner and body["payload"].get("_product_work") == work
              and _request_hash(body["mode"], body["payload"]) == digest)


def _resolved_input(store, db, kind, owner, rid):
    """A superseded member from an already proven, closed program only."""
    row = store.read_receipt(db, kind, owner, rid)
    if (not row or row.get("_source") != program._SOURCE or not row.get("_input_ref")
            or row.get("upstream_unfinished") is not False or row.get("_upstream_terminal", True) is not True
            or any(row.get(k) for k in ("_executing", "_turn_reserved", "_recovery_paused", "_send_hold",
                                        "manual_result", "_recovery_claim_id", "recovery_claim_id"))):
        return None
    if kind == "text":
        if (row.get("request_id") != rid or row.get("status") != "cancelled"
                or row.get("upstream_outcome") != "not_sent" or row.get("_submission_started") is not False):
            return None
        digest, = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
    else:
        if (row.get("owner_id") != owner or row.get("id") != rid or row.get("status") not in ("error", "success", "queued")
                or row["status"] == "queued" and row.get("_submission_started") is not False):
            return None
        digest = row["request_hash"]
    return row, digest


def _completed_inputs(store, db, owner, key, version, *, delivered=False):
    parent = store.runtime(db, key)
    lifecycle = product_lifecycle(parent) if parent else None
    if (not parent or parent.get("source") != program._SOURCE or parent.get("owner") != owner
            or parent.get("key") != key or parent.get("version", 1) != version
            or parent.get("state") != "completed" or parent.get("outcome") != "completed"
            or not lifecycle["answers_saved"] or not lifecycle["conversation_closed"]
            or parent.get("_listing_series") or parent.get("material_released") or not parent.get("members")):
        return None
    control = lifecycle["admission_control"]
    if control["state"] != "active" or control["slot_held"]:
        return None
    ref = parent["product_ref"]
    if key != program._key(program._SOURCE, owner, ref):
        return None
    # Program evidence and generated assets have their own files; none
    # may be mistaken for an individual model request. Recovery chains can
    # still need their original bodies to verify an account handoff.
    plan = store.runtime(db, program._PROGRAM + key)
    if plan or parent.get("_listing_program"):
        if (not plan or not plan.get("id") or plan["id"] != parent.get("_listing_program")
                or plan["owner"] != owner or plan["ref"] != ref or plan["status"] not in ("completed", "skipped")
                or plan.get("fairness") != parent.get("fairness") or not plan.get("turns")
                or any(t.get("prior_image_members") or (not delivered and (
                    t.get("quota_ids") or t.get("retired_image_id"))) for t in plan["turns"])
                or program._program_members(plan) != parent["members"]):
            return None
        program._verify_chain(store, db, key, plan)
    # Only the final delivery may consume a replacement chain. Verification
    # above reconstructs each winner and its rejected or unsent predecessors.
    history = {(t["kind"], rid) for t in plan["turns"] if t.get("quota_ids") or t.get("retired_image_id")
               for rid in program._turn_ids(t)} if delivered and plan else set()
    inputs = {}
    for member in parent["members"]:
        kind, rid = member["kind"], member["request_id"]
        if member["owner"] != owner or kind not in ("text", "image"):
            return None
        saved = _saved(store, db, kind, owner, rid)
        if not saved and (kind, rid) in history:
            saved = _resolved_input(store, db, kind, owner, rid)
        if not saved:
            return None
        row, digest = saved
        work = row.get("_product_work") or {}
        name = row["_input_ref"]
        if (row.get("_product_work_key") != key or row.get("_listing_program") != parent.get("_listing_program")
                or name in inputs or work.get("product_ref") != ref
                or work.get("fairness") != parent.get("fairness") or work.get("step_ref") != member["step_ref"]):
            return None
        inputs[name] = (kind, rid, work, digest)
    if plan and (any(name in inputs for name in (plan["input"], plan["output"], plan.get("market")))
                 or any(t.get(field) in inputs for t in plan["turns"] for field in ("descriptor", "rendered"))):
        return None
    return inputs


def backup_retired_files(store, db, owner, key):
    """Identify only files the existing product lifecycle can retire.

    Use the same saved-result proof as the file worker, or the already
    committed delivery authority. Never infer delivery from a closed product.
    Returned names are scoped to this product, not a global missing-file waiver.
    """
    parent = store.runtime(db, key)
    if not parent or parent.get("owner") != owner or parent.get("key") != key:
        return {}, set()
    version = parent.get("version", 1)
    inputs = _completed_inputs(store, db, owner, key, version)
    if inputs:
        return {name: (kind, owner, rid) for name, (kind, rid, _, _) in inputs.items()}, set()
    work_delivery = parent.get('work_delivery')
    if parent.get('material_released') is True and isinstance(work_delivery, dict):
        request = work_delivery.get('request') or {}
        retired = work_delivery.get('retired_inputs')
        members = parent.get('members') or []
        if (request.get('product_ref') != parent.get('product_ref')
                or request.get('fairness') != parent.get('fairness')
                or request.get('expected_version') != version or not isinstance(retired, dict)
                or parent.get('source') != program._SOURCE or parent.get('_listing_program')):
            raise ValueError('invalid delivered work')
        result = {}
        for name, identity in retired.items():
            if (not isinstance(identity, list) or len(identity) != 3 or identity[1] != owner
                    or not any((m.get('kind'), m.get('owner'), m.get('request_id')) == tuple(identity)
                               for m in members)):
                raise ValueError('invalid retired work input')
            row = store.read_receipt(db, *identity)
            if not row or row.get('_product_work_key') != key or row.get('_input_ref') != name:
                raise ValueError('retired work input changed')
            result[name] = tuple(identity)
        return result, set()
    plan = store.runtime(db, program._PROGRAM + key)
    if not isinstance(plan, dict) or not isinstance(plan.get("delivered"), dict):
        return {}, set()
    delivered = plan["delivered"]
    originals = delivered.get("originals")
    if not isinstance(originals, dict):
        return {}, set()
    from services.listing_delivery import _bound
    request = dict(program_id=plan.get("id"), fairness=plan.get("fairness"),
                   origin=plan.get("origin"), activation_id=plan.get("token"),
                   state=plan.get("status"), version=version, originals=list(originals.values()))
    # This is the same authorization and complete-product check used when the
    # delivery was saved, including the committed release and exact members.
    _bound(store, db, owner, plan.get("ref"), request)
    names = {plan["input"], plan["output"]}
    if plan.get("market"):
        names.add(plan["market"])
    for turn in plan["turns"]:
        names.add(turn["descriptor"])
        if turn["kind"] == "image":
            names.add(turn["rendered"])
    input_names = {}
    for member in parent["members"]:
        kind, rid = member["kind"], member["request_id"]
        if member["owner"] != owner or kind not in ("text", "image"):
            raise ValueError("invalid delivered product member")
        row = store.read_receipt(db, kind, owner, rid)
        if (not row or row.get("_product_work_key") != key or row.get("_source") != program._SOURCE
                or row.get("_listing_program") != plan["id"] or not row.get("_input_ref")):
            raise ValueError("invalid delivered product receipt")
        if row["_input_ref"] in input_names:
            raise ValueError("duplicate delivered input")
        input_names[row["_input_ref"]] = kind, owner, rid
    return input_names, names


def _retire_completed(store, db, folder, owner, key, version):
    # Keep the first literal until every dependent input has been verified
    # and removed. A crash leaves a readable prefix for an idempotent retry.
    db.execute("BEGIN")
    try:
        inputs = _completed_inputs(store, db, owner, key, version)
    finally:
        db.rollback()
    if not inputs:
        return "not_applicable", 0
    files = {}
    for name, (kind, rid, work, digest) in inputs.items():
        try:
            before = _stat(folder, name)
        except FileNotFoundError:
            continue
        _verify(store.load_input(name), kind, owner, rid, work, digest)
        files[name] = before
    if not files:
        return "retired", 0
    # Use the compactor's final read and directory lock. No writer can
    # commit a pause or resume between this check and the last unlink.
    db.execute("BEGIN")
    try:
        if _completed_inputs(store, db, owner, key, version) != inputs:
            return "not_applicable", 0
        check(db.execute("PRAGMA journal_mode").fetchone()[0] in ("delete", "truncate", "persist"))
        with store.input_directory(review=True) as locked:
            check(os.path.samestat(os.fstat(folder), os.fstat(locked)))
            for name, before in files.items():
                check(_identity(_stat(locked, name)) == _identity(before))
            for name in reversed(files):
                os.unlink(name, dir_fd=locked)
    finally:
        db.rollback()
    os.fsync(folder)
    return "retired", sum(st.st_size for st in files.values())


def share_saved(store, turn):
    uri = store.path.absolute().as_uri() + "?mode=ro"
    # Only the independent file worker waits for a busy SQLite reader.
    # It owns no account, send slot, directory lock or scheduler mutex.
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
        db.execute("PRAGMA query_only=ON")
        folder = os.open(store.input_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if turn[0] == "completed":
                return _retire_completed(store, db, folder, *turn[1:])
            return share(store, db, turn, folder, apply=True)
        finally:
            os.close(folder)
