"""Retire one acknowledged listing delivery, independently of its model slot."""
import os
import secrets

from services import listing_media as media, listing_program as program
from services.product_work import confirmed_product_archives, product_lifecycle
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


def _matches_review_delivery(request, members):
    """Bind the final decision to the exact ordered review turns, without their text."""
    import re
    ids = request.get('review_request_ids')
    prefix = 'direct-listing.content.main-image-review:'
    reviews = [m for m, _ in members if m['kind'] == 'text' and m['step_ref'].startswith(prefix)]
    return (request.get('state') == 'skipped'
            and request.get('skip_reason') == 'DIRECT_LISTING_MAIN_IMAGE_REVIEW_REPAIR_EXHAUSTED'
            and request.get('originals') == [] and isinstance(ids, list) and bool(ids)
            and all(isinstance(rid, str) and re.fullmatch(
                r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', rid) for rid in ids)
            and ids == [m['request_id'] for m in reviews] and len(ids) == len(set(ids))
            and all(m['step_ref'] == prefix + m['request_id'] for m in reviews))


def _retired_work_delivery(parent):
    """Only a committed (or atomically committing) delivery can outlive its inputs."""
    lifecycle = product_lifecycle(parent)
    delivery = parent.get('work_delivery')
    request = delivery.get('request') if isinstance(delivery, dict) else None
    if (isinstance(request, dict) and lifecycle['material_released']
            and parent.get('source') == 'internal:listing' and not parent.get('_listing_program')
            and not parent.get('_listing_series') and lifecycle['answers_saved']
            and lifecycle['conversation_closed']
            and request.get('product_ref') == parent['product_ref']
            and request.get('fairness') == parent['fairness']
            and type(request.get('expected_version')) is int
            and request['expected_version'] == parent.get('version', 1)):
        return delivery
    return None


def retired_review_delivery(parent, members):
    delivery = _retired_work_delivery(parent)
    return bool(delivery and parent.get('state') == parent.get('outcome') == 'failed'
                and _matches_review_delivery(delivery['request'], members))


def retired_text_inputs(parent):
    delivery = _retired_work_delivery(parent)
    if (delivery and parent.get('state') == parent.get('outcome') == 'completed'
            and delivery['request'].get('state') == 'completed' and delivery['request'].get('originals')
            and isinstance(delivery.get('retired_inputs'), dict)):
        return delivery['retired_inputs']
    return None


def _bound_work(service, db, identity, request):
    from services.product_work import (_claims, _saved_current_session_result,
                                       confirmed_product_archives)
    _check(identity.get('_trusted_source') == 'internal:listing')
    parent = service._load(db, identity, request['product_ref'])
    lifecycle = product_lifecycle(parent)
    _check(parent.get('version', 1) == request['expected_version']
           and parent.get('fairness') == request['fairness']
           and parent.get('source') == 'internal:listing'
           and not parent.get('_listing_program') and not parent.get('_listing_series')
           and parent.get('state') == parent.get('outcome') == (
               'completed' if request['state'] == 'completed' else 'failed')
           and lifecycle['answers_saved'] and lifecycle['conversation_closed'] and parent.get('members'))
    control = lifecycle['admission_control']
    _check(control['state'] == 'active' and not control['slot_held']
           and ('admission_control' not in parent or parent['admission_control'] == control))
    prior = parent.get('work_delivery')
    if prior is not None:
        _check(parent.get('material_released') is True and prior.get('request') == request)
        return parent, None
    _check(not parent.get('material_released'))
    members = service._members(db, parent)
    confirmed = set()
    if request['state'] == 'completed' and any(m['kind'] == 'text' and r.get('status') == 'unknown'
                                               for m, r in members):
        from services.confirmed_terminal_attempt import confirmed_chain_resolution
        confirmed, exhausted = confirmed_chain_resolution(service.store, db, parent, members, float(service.clock()))
        _check(not exhausted)

    def finished(member, row):
        if (member['kind'] == 'text' and member['request_id'] in confirmed
                and row.get('status') == row.get('upstream_outcome') == 'unknown'):
            from services.confirmed_terminal_attempt import saved_text_terminal_kind
            return saved_text_terminal_kind(row, float(service.clock()), saved_successor=True) is not None
        # A fully saved text reply may omit this optional flag. Only the
        # same session's actual result can establish completion.
        return (not _claims(row) and row.get('status') in ('succeeded', 'success', 'failed', 'error', 'cancelled')
                and row.get('upstream_outcome') != 'unknown'
                and (row.get('upstream_unfinished') is False
                     or member['kind'] == 'text' and 'upstream_unfinished' not in row
                     and _saved_current_session_result(row)))

    _check(all(finished(member, row)
               and not any(row.get(k) for k in ('_recovery_paused', '_recovery_suppressed', '_send_hold',
                                                '_pending_image_output', '_pending_image_result_ids'))
               and (not row.get('_completion') or isinstance(row['_completion'], dict)
                    and row['_completion'].get('state') in ('completed', 'result_ready'))
               for member, row in members))
    archives = confirmed_product_archives(service.store, db, parent, request['expected_version'],
                                          parent.get('archive_keys'), members)
    _check(archives is not None and (archives or not any(r.get('conversation_id') for _, r in members)))
    _check(not service._reasons(db, parent, members, parent['outcome']))
    if request['state'] == 'skipped':
        _check(_matches_review_delivery(request, members)
               and all(_saved_current_session_result(row) for m, row in members
                       if m['kind'] == 'text' and m['request_id'] in request['review_request_ids']))
    else:
        _check(not request.get('skip_reason') and request.get('review_request_ids') is None
               and bool(request['originals']))
    return parent, members


def _local_original(item):
    """Only inline bytes or a local replica; no upstream or WebDAV calls."""
    import base64
    import stat
    from services.image_result import saved_image_source
    from services.image_storage_service import _local_image_path
    value = saved_image_source(item)
    if isinstance(value, bytes):
        return value
    path = _local_image_path(value)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as handle:
        _check(stat.S_ISREG(os.fstat(handle.fileno()).st_mode))
        value = handle.read()
    _check(bool(value))
    return value


def _finish_work(service, identity, request):
    store = service.store
    try:
        with store.transaction() as db:
            live, _ = _bound_work(service, db, identity, request)
            pending = live['work_delivery'].get('pending') or {}
            if pending:
                with store.input_directory(review=True) as folder:
                    for name in _verify_files(folder, pending, pending=True):
                        os.unlink(name, dir_fd=folder)
                    os.fsync(folder)
                live['work_delivery'].pop('pending', None)
                store.set_runtime(db, live['key'], live)
    except OSError:
        raise WorkLifecycleError('LISTING_DELIVERY_CLEANUP_PENDING', 503) from None
    return dict(product_ref=request['product_ref'], version=request['expected_version'], released=True)


def _work_inputs(store, db, parent, members, *, locked_folder=None):
    """Verify every owned input and reject any reference outside this product."""
    import json
    from contextlib import nullcontext
    from services.task_store import _CLAIM_METADATA, _REVIEWED_TICKET, _WORK_INPUTS
    old = media._completed_inputs(store, db, parent['owner'], parent['key'], parent.get('version', 1)) or {}
    inputs, files = {}, {}
    _check(store.input_dir.exists())
    context = store.input_directory() if locked_folder is None else nullcontext(locked_folder)
    with context as folder:
        for member, row in members:
            kind, rid = member['kind'], member['request_id']
            name, work = row.get('_input_ref'), row.get('_product_work')
            _check(isinstance(name, str) and name not in inputs and isinstance(work, dict)
                   and work.get('product_ref') == parent['product_ref']
                   and work.get('fairness') == parent['fairness'] and work.get('step_ref') == member['step_ref'])
            if kind == 'text':
                saved = db.execute('SELECT request_hash FROM requests WHERE owner=? AND id=?',
                                   (parent['owner'], rid)).fetchone()
                _check(saved and isinstance(saved[0], str) and bool(saved[0]))
                digest = saved[0]
            else:
                digest = row.get('request_hash')
                _check(isinstance(digest, str) and bool(digest))
            inputs[name] = (kind, rid, work, digest)
            try:
                before = media._stat(folder, name)
            except FileNotFoundError:
                # Historical completed-input retirement can predate this ack.
                _check(old.get(name) == inputs[name])
                continue
            files[name] = list(media._identity(before))
    names = json.dumps(list(inputs))
    # Look up all aliases, including prepared replacements held by other
    # tasks. A matching name is never sufficient proof of ownership.
    owned = {(m['kind'], m['owner'], m['request_id']) for m, _ in members}
    for table, kind in (('requests', 'text'), ('image_requests', 'image')):
        owner = 'owner' if kind == 'text' else "json_extract(receipt,'$.owner_id')"
        rid = 'id' if kind == 'text' else "json_extract(receipt,'$.id')"
        for field, expr in _WORK_INPUTS.items():
            detail = expr if field == 'input' else _CLAIM_METADATA
            for who, request_id, raw in db.execute(
                    f"SELECT {owner},{rid},{detail} FROM {table} "
                    f"WHERE {expr} IS NOT NULL AND {expr} IN (SELECT value FROM json_each(?))", (names,)):
                if field == 'input':
                    _check(raw in inputs and (kind, request_id) == inputs[raw][:2] and who == parent['owner'])
                    continue
                row = json.loads(raw)
                _check((kind, who, request_id) in owned and row.get('_product_work_key') == parent['key']
                       and (field != '_completion' or row[field].get('state') in ('completed', 'result_ready')))
    _check(not db.execute(
        f"SELECT 1 FROM task_runtime WHERE {_REVIEWED_TICKET} AND "
        "json_extract(value,'$.anchor_input') IN (SELECT value FROM json_each(?)) LIMIT 1",
        (names,)).fetchone())
    return inputs, files


def _closure_without_inputs(service, db, parent, inputs):
    """Check existing closure proofs with the to-be-retired files unavailable."""
    import copy
    class ReadWithoutRetired:
        def __getattr__(self, name):
            return getattr(service.store, name)
        def load_input(self, name, **kwargs):
            if name in inputs:
                raise FileNotFoundError('retired product input')
            return service.store.load_input(name, **kwargs)
    shadow = copy.copy(service)
    shadow.store = ReadWithoutRetired()
    try:
        _check(not shadow._reasons(db, parent, shadow._members(db, parent), parent['outcome']))
    except (FileNotFoundError, KeyError, ValueError):
        raise WorkLifecycleError('LISTING_DELIVERY_INPUT_REQUIRED') from None


def release_work_material(service, identity, *, product_ref, expected_version, fairness, state, originals,
                          skip_reason=None, review_request_ids=None):
    import base64
    import hashlib
    import re
    from services.product_work import _saved_current_image_result
    _check(state in ('completed', 'skipped') and type(expected_version) is int and expected_version >= 1
           and isinstance(originals, list) and len(originals) <= 100
           and all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in originals)
           and len(set(originals)) == len(originals))
    request = dict(product_ref=product_ref, expected_version=expected_version, fairness=fairness,
                   state=state, originals=originals, skip_reason=skip_reason, review_request_ids=review_request_ids)
    store = service.store
    with store.connect() as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        parent, members = _bound_work(service, db, identity, request)
        eligible, files = _work_inputs(store, db, parent, members) if members is not None else (None, None)
    if members is None:
        return _finish_work(service, identity, request)
    # Parse large saved inputs outside a SQLite snapshot and writer lock.
    with store.input_directory() as folder:
        for name, (kind, rid, work, digest) in eligible.items():
            if name in files:
                media._verify(store.load_input(name), kind, parent['owner'], rid, work, digest)
                _check(list(media._identity(media._stat(folder, name))) == files[name])
    found, copies = set(), {}
    for member, row in members:
        if member['kind'] != 'image':
            continue
        if state == 'skipped' and row.get('status') == 'success' and row.get('data'):
            _check(_saved_current_image_result(row))
        if not _saved_current_image_result(row):
            # An inline result can have no remote file identifier. For a
            # completed delivery only, its local bytes must match a digest
            # verified by the Workbench. It cannot authorize any model turn.
            if not (state == 'completed' and row.get('status') == 'success'
                    and row.get('upstream_outcome') == 'generated'
                    and row.get('upstream_unfinished') is False and row.get('_submission_started') is True
                    and row.get('binding_status') == 'bound' and row.get('data')
                    and all(isinstance(part, dict) and part.get('b64_json') for part in row['data'])):
                continue
        for index, item in enumerate(row['data']):
            try:
                raw = _local_original(item)
            except Exception:
                if state == 'skipped':
                    raise WorkLifecycleError('LISTING_DELIVERY_IMAGE_UNAVAILABLE') from None
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in originals:
                found.add(digest)
            if digest in originals or state == 'skipped':
                # Preserve the approved originals (and all saved skip images)
                # against later local image-directory retention.
                if not item.get('b64_json'):
                    copies[(member['request_id'], index)] = base64.b64encode(raw).decode('ascii')
    _check(found == set(originals))
    with store.transaction() as db:
        with store.input_directory(review=True) as locked_folder:
            live, current = _bound_work(service, db, identity, request)
            if current is None:
                raise WorkLifecycleError('LISTING_DELIVERY_RETRY')
            _check(live == parent and current == members)
            current_inputs, current_files = _work_inputs(store, db, live, current, locked_folder=locked_folder)
            _check(current_inputs == eligible and current_files == files)
            for member, row in current:
                changed = False
                if member['kind'] == 'text' and row.get('status') == 'succeeded':
                    if 'content' in row:
                        row.pop('content')
                        changed = True
                elif member['kind'] == 'image':
                    for index, item in enumerate(row.get('data') or []):
                        if (member['request_id'], index) in copies:
                            item['b64_json'] = copies[member['request_id'], index]
                            changed = True
                        missing = object()
                        if item.pop('revised_prompt', missing) is not missing:
                            changed = True
                if changed:
                    store.write_receipt(db, member['kind'], member['owner'], member['request_id'], row)
            retired = {name: [kind, live['owner'], rid] for name, (kind, rid, _, _) in eligible.items()}
            live['material_released'] = True
            live['work_delivery'] = {'request': request, 'retired_inputs': retired, 'pending': files}
            # Recheck the exact post-delivery state before committing anything.
            # A failed check still rolls back every redaction and keeps the inputs.
            _closure_without_inputs(service, db, live, eligible)
            store.set_runtime(db, live['key'], live)
            # Keep the exclusive file lock through the receipt commit.
            db.commit()
    return _finish_work(service, identity, request)
