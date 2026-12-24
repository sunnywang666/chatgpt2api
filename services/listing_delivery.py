"""Retire one acknowledged listing delivery, independently of its model slot."""
import os
import secrets

from services import listing_media as media, listing_program as program
from services.product_work import confirmed_product_archives
from services.work_lifecycle import WorkLifecycleError


def _check(value):
    if not value:
        raise WorkLifecycleError("LISTING_DELIVERY_CONFLICT")


def _bound(store, db, owner, ref, request):
    key = program._name(owner, ref)
    state = store.runtime(db, program._PROGRAM + key)
    parent = store.runtime(db, key)
    program._require(state and parent and state["ref"] == ref and state["owner"] == owner
                     and parent["owner"] == owner, "LISTING_PROGRAM_NOT_FOUND")
    _check(parent["key"] == key and parent["source"] == program._SOURCE and parent["product_ref"] == ref
           and state["id"] == parent["_listing_program"] == request["program_id"]
           and request["fairness"] == parent["fairness"] == state["fairness"]
           and state["origin"] == request["origin"]
           and isinstance(state.get("token"), str) and secrets.compare_digest(state["token"], request["activation_id"])
           and state["status"] == request["state"] and state["status"] in ("completed", "skipped")
           and type(request["version"]) is int and parent.get("version", 1) == request["version"]
           and parent["state"] == parent["outcome"] == "completed" and parent["results_saved"] is True
           and parent["cleanup_pending"] is parent["slot_held"] is False
           and parent.get("members") and parent["members"] == program._program_members(state))
    control = program.admission_control(parent)
    _check(control["state"] == "active" and not control["slot_held"]
           and ("admission_control" not in parent or parent["admission_control"] == control))
    if "delivered" in state:
        _check(parent.get("material_released") is True and sorted(state["delivered"]["originals"].values()) == sorted(request["originals"]))
    else:
        _check(not parent.get("material_released"))
        # An old completed projection must not hide an outstanding archive.
        keys = parent.get("archive_keys")
        members = [(m, store.read_receipt(db, m["kind"], owner, m["request_id"])) for m in parent["members"]]
        archives = confirmed_product_archives(store, db, parent, request["version"], keys, members)
        _check(archives)
        for session in parent.get("retired_sessions", ()):
            if session.get("archive_status") == "confirmed":
                continue
            # An unsent review can share the image's already archived chat.
            # There is no separate archive for a turn without a physical chat.
            old = next((r for m, r in members if m["request_id"] == session.get("request_id")), None)
            _check(old and old.get("status") == "cancelled" and old.get("upstream_outcome") == "not_sent"
                   and old.get("_submission_started") is False)
            if session.get("archive_status") == "cursor_unavailable":
                _check(not old.get("conversation_id") and not old.get("parent_message_id"))
            else:
                _check(session.get("archive_status") == "pending" and any(
                    all(old.get(k) and a["target"].get(k) == old[k]
                        for k in ("conversation_id", "provider_account_identity", "provider_binding_id")) for a in archives))
    return parent, state


def _files(store, folder, state, inputs):
    # Only files created privately by this program. A model input can already
    # have been retired on archive. No external path is accepted from HTTP.
    names = [state["input"], state["output"]]
    if state.get("market"):
        names.append(state["market"])
    for turn in state["turns"]:
        names.append(turn["descriptor"])
        if turn["kind"] == "image":
            names.append(turn["rendered"])
    _check(len(names) == len(set(names)) and not set(names).intersection(inputs))
    files = {name: list(media._identity(media._stat(folder, name))) for name in names}
    for name, (kind, rid, work, digest) in inputs.items():
        try:
            info = media._stat(folder, name)
        except FileNotFoundError:
            continue
        media._verify(store.load_input(name), kind, state["owner"], rid, work, digest)
        files[name] = list(media._identity(info))
    return files


def _snapshot(store, owner, ref, request):
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        parent, state = _bound(store, db, owner, ref, request)
        if "delivered" in state:
            return
        inputs = media._completed_inputs(store, db, owner, parent["key"], request["version"], delivered=True)
        _check(inputs)
    # Large assets and certificate replay stay outside the receipt writer.
    with store.input_directory() as folder:
        files = _files(store, folder, state, inputs)
        proof = program.certificate(store, owner, ref)
        _check(proof["program_id"] == state["id"] and proof["state"] == request["state"])
        approved = {}
        if state["status"] == "completed":
            turns = {t["step"]: t for t in state["turns"]}
            for image in proof["result"]["material"]["content"]["images"]:
                item = turns[image["imageStepId"]]
                approved[item["rid"]] = item["original_sha256"]
        _check(sorted(approved.values()) == sorted(request["originals"]))
    return parent, state, inputs, files, approved


def _verify_files(folder, files, *, pending=False):
    found = []
    for name, identity in files.items():
        try:
            before = media._stat(folder, name)
        except FileNotFoundError:
            if pending:
                continue
            raise
        _check(list(media._identity(before)) == identity)
        found.append(name)
    return found


def _save_release(store, owner, ref, request, snapshot):
    before, plan, inputs, files, approved = snapshot
    with store.transaction() as db:
        parent, state = _bound(store, db, owner, ref, request)
        if "delivered" in state:
            return
        _check(parent == before and state == plan
               and media._completed_inputs(store, db, owner, parent["key"], request["version"], delivered=True) == inputs)
        with store.input_directory(review=True) as folder:
            _verify_files(folder, files)
            for member in parent["members"]:
                kind, rid = member["kind"], member["request_id"]
                row = store.read_receipt(db, kind, owner, rid)
                if kind == "text":
                    row.pop("content", None)
                else:
                    for item in row.get("data") or ():
                        item.pop("revised_prompt", None)
                store.write_receipt(db, kind, owner, rid, row)
            parent["material_released"] = True
            state["delivered"] = {"originals": approved, "pending": files}
            store.set_runtime(db, parent["key"], parent)
            store.set_runtime(db, program._PROGRAM + parent["key"], state)


def release_material(store, owner, ref, **request):
    """After commit an identical retry may finish only the original inodes."""
    snapshot = _snapshot(store, owner, ref, request)
    if snapshot:
        _save_release(store, owner, ref, request, snapshot)
    with store.transaction() as db:
        parent, state = _bound(store, db, owner, ref, request)
        pending = state["delivered"].get("pending")
        if pending:
            with store.input_directory(review=True) as folder:
                for name in _verify_files(folder, pending, pending=True):
                    os.unlink(name, dir_fd=folder)
                os.fsync(folder)
            del state["delivered"]["pending"]
            store.set_runtime(db, program._PROGRAM + parent["key"], state)
    return {"program_id": request["program_id"], "product_ref": ref, "released": True}
