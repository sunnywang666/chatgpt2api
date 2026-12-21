"""Conditional registration for an unacknowledged Workbench procurement turn.

All upstream execution starts from a committed request and ProductWork member.
The absence decision and the ordinary insert share the same SQLite writer.
An existing id never enters the retry, supersede or not-started branches.
"""
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile

from services.product_work import _key, _saved_current_session_result
from services.task_store import _CLAIM_METADATA
from services.work_lifecycle import WorkLifecycleError

_ID = r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}"
_STEP = re.compile(r"(direct-listing\.procurement\.source-facts:" + _ID + r":)source-facts(?:-batch:([1-9][0-9]*))?")
_CURSOR = ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id")
_SOURCE = "internal:listing"


class IntakeSnapshotChanged(Exception):
    """No receipt has been inserted. Only the local read proof is stale."""


def _require(value):
    if not value:
        raise WorkLifecycleError("PROCUREMENT_ORIGINAL_UNPROVEN")


def validate_original(body, request_id, previous_id, source):
    return _validate_turn(body, request_id, previous_id, source)


def _validate_turn(body, request_id, previous_id, source, *, planned_batch=None):
    work = body.get("product_work") or {}
    ref = work.get("product_ref", "")
    match = _STEP.fullmatch(work.get("step_ref", ""))
    _require(source == _SOURCE and re.fullmatch(_ID, request_id)
             and request_id == body.get("client_request_id")
             and re.fullmatch(r"product-work-v1:[a-f0-9]{64}", ref)
             and body.get("client_conversation_id") == "direct-listing-product:" + ref
             and match and (work.get("fairness") or planned_batch is not None and "fairness" not in work)
             and body.get("thinking_effort") == "standard"
             and body.get("model", "").strip() and body.get("image_model", "gpt-image-2") == "gpt-image-2"
             and set(body) <= {"client_request_id", "client_conversation_id", "messages", "model",
                                "image_model", "thinking_effort", "product_work", *_CURSOR})
    batch = match[2]
    if planned_batch is not None:
        _require(previous_id is None and (batch is None or batch == str(planned_batch))
                 and all(body.get(k) is None for k in _CURSOR))
    elif previous_id is None:
        _require(batch in (None, "1") and all(body.get(k) is None for k in _CURSOR))
    else:
        _require(re.fullmatch(_ID, previous_id) and previous_id != request_id and batch != "1"
                 and all(isinstance(body.get(k), str) and body[k].strip() for k in _CURSOR))
    messages = body.get("messages")
    _require(isinstance(messages, list) and len(messages) == 1
             and set(messages[0]) == {"role", "content"} and messages[0]["role"] == "user")
    content = messages[0]["content"]
    _require(isinstance(content, list) and len(content) >= 3 and len(content) % 2 == 1)
    for i, piece in enumerate(content):
        _require(isinstance(piece, dict))
        if i == 0 or i % 2:
            _require(set(piece) == {"type", "text"} and piece["type"] == "text"
                     and isinstance(piece["text"], str) and piece["text"].strip())
        else:
            _require(set(piece) == {"type", "image_url"} and piece["type"] == "image_url"
                     and isinstance(piece["image_url"], dict) and set(piece["image_url"]) == {"url"}
                     and isinstance(piece["image_url"]["url"], str)
                     and re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,.", piece["image_url"]["url"]))
    return match


def _scope_key(rid):
    return "original_procurement:" + rid


def _input_images(body):
    import pybase64

    content = body["messages"][0]["content"]
    for label, image in zip(content[1::2], content[2::2]):
        header, encoded = image["image_url"]["url"].split(",", 1)
        try:
            value = pybase64.b64decode(encoded, validate=True)
        except ValueError:
            _require(False)
        _require(value)
        yield label["text"], header[5:-7], value


def _input_identity(body):
    # Match the original Workbench image digests, without storing another
    # copy of prompts, image data, conversations or account identities.
    import hashlib

    content = body["messages"][0]["content"]
    images = [[label, mime, hashlib.sha256(value).hexdigest()]
              for label, mime, value in _input_images(body)]
    return {
        "request_id": body["client_request_id"], "client": body["client_conversation_id"],
        "work": body["product_work"], "model": body["model"],
        "prompt_sha256": hashlib.sha256(content[0]["text"].encode()).hexdigest(),
        "images": images, "cursor": [body.get(k) for k in _CURSOR],
    }


def _signature(identity):
    # Ordered UTF-8 scalars shared with the Workbench. Object key order,
    # default JSON whitespace and escaped Unicode cannot affect the result.
    import hashlib
    work = identity["work"]
    fair = work["fairness"]
    values = [identity["request_id"], identity["client"], work["product_ref"], work["step_ref"],
              fair["organization_id"], fair["subject_id"], fair["root_workflow_id"], identity["model"],
              identity["prompt_sha256"], identity["images"], identity["cursor"]]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def request_proposal(identity, previous_id, prepared_at_ms):
    work = identity["work"]
    return {"request_id": identity["request_id"], "previous_id": previous_id, "prepared_at_ms": prepared_at_ms,
            "organization_id": work["fairness"]["organization_id"], "product_ref": work["product_ref"],
            "step_ref": work["step_ref"], "input": _signature(identity)}


def _ticket(store, nonce):
    # A restoration of both the ledger and retained inputs must not recreate
    # a spent grant. This empty, private one-use file exists only in the
    # running deployment, outside the persistent data directory. Loss of the
    # runtime directory fails closed and requires a new independent review.
    _require(isinstance(nonce, str) and re.fullmatch("[a-f0-9]{64}", nonce))
    directory = Path(tempfile.gettempdir()).resolve()
    _require(not directory.is_relative_to(store.path.resolve().parent))
    return directory / ("original-procurement-" + nonce)


def arm_scope(store, db, permit):
    _require(db.in_transaction and not store.runtime(db, _scope_key(permit["request_id"])))
    nonce = secrets.token_hex(32)
    ticket = _ticket(store, nonce)
    os.close(os.open(ticket, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
    try:
        store.set_runtime(db, _scope_key(permit["request_id"]), {**permit, "ticket": nonce})
    except Exception:
        ticket.unlink(missing_ok=True)
        raise
    return ticket


def spend_scope(store, db, permit):
    # Last instruction before the ordinary registration commit. An abort
    # here invalidates the local permission, never dispatching the request.
    _require(db.in_transaction)
    try:
        ticket = _ticket(store, permit["ticket"])
        ticket.unlink()
        parent = os.open(ticket.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except OSError:
        _require(False)


def live_ticket(store, permit):
    try:
        info = _ticket(store, permit.get("ticket")).lstat()
    except (OSError, WorkLifecycleError):
        return False
    return (stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1 and info.st_size == 0 and info.st_uid == os.getuid())


def original_scope(store, db, owner, rid):
    """Private local recovery admission. A timestamp or 404 never opens it."""
    permit = _reviewed_scope(store, db, owner, rid)
    return permit if permit and live_ticket(store, permit) else None


def _reviewed_scope(store, db, owner, rid):
    permit = store.runtime(db, _scope_key(rid))
    if (not isinstance(permit, dict) or permit.get("state") != "reviewed"
            or permit.get("owner") != owner or permit.get("request_id") != rid):
        return None
    anchor = store.read_receipt(db, "text", owner, permit["anchor_id"])
    if (not anchor or anchor.get("_source") != _SOURCE or anchor.get("_input_ref") != permit["anchor_input"]
            or anchor.get("_sequence") != permit["anchor_sequence"]
            or store.runtime(db, "acceptance_sequence", 0) < permit["through"]):
        return None
    return permit


def review_scope(store, db, owner, item, anchor_id):
    """Construct a local proposal, never an authorization from an HTTP argument.

    The offline operator binds a checked pair of original ledgers to each
    exact turn. Only an independently approved recovery can persist proposals.
    """
    rid, prepared_at_ms = item["request_id"], item["prepared_at_ms"]
    anchor = store.read_receipt(db, "text", owner, anchor_id)
    _require(anchor and anchor.get("_source") == _SOURCE and anchor.get("request_id") == anchor_id
             and anchor.get("_product_work", {}).get("fairness", {}).get("organization_id")
             == item["organization_id"]
             and anchor["created_at"] * 1000 > prepared_at_ms and anchor.get("_input_ref")
             and type(anchor.get("_sequence")) is int)
    _require(not store.runtime(db, _scope_key(rid)))
    return {"request_id": rid, "owner": owner, "state": "reviewed", "input": item["input"],
            "previous_id": item["previous_id"], "prepared_at_ms": prepared_at_ms,
            "anchor_id": anchor_id, "anchor_input": anchor["_input_ref"], "anchor_sequence": anchor["_sequence"],
            "through": store.runtime(db, "acceptance_sequence", 0)}


def _check_aliases(store, db, body):
    """Read all original aliases outside the writer lock, including other owners.

    A newly committed acceptance invalidates this proof before registration.
    The matching parent and its actual current cursor are read again under
    the same writer transaction as the insertion.
    """
    rid = body["client_request_id"]
    work = body["product_work"]
    ref = work["product_ref"]
    client = body["client_conversation_id"]
    seq = store.runtime(db, "acceptance_sequence", 0)
    _require(not db.execute("SELECT 1 FROM requests WHERE id=? LIMIT 1", (rid,)).fetchone())
    meta = _CLAIM_METADATA
    field = lambda path: f"json_extract({meta},'$.{path}')"
    links = ",".join(field(k) for k in ("request_id", "id", "_supersedes_request_id",
                                       "_retry_unsent_of", "_previous_request_id", "_codex_fallback_of",
                                       "_completion_of", "_same_session_retry_of"))
    where = (f" WHERE ? IN ({links}) OR {field('client_conversation_id')}=? OR "
             f"{field('_product_work.product_ref')}=? OR {field('_product_work.step_ref')}=?")
    rows = store._projected_receipts(db, where, (rid, client, ref, work["step_ref"]))
    matches = db.execute("""
        SELECT name FROM task_runtime
        WHERE name GLOB 'product_work:*' AND (
            json_extract(value,'$.product_ref')=? OR
            EXISTS(SELECT 1 FROM json_each(task_runtime.value,'$.members') step
                   WHERE json_extract(step.value,'$.request_id')=?
                      OR json_extract(step.value,'$.step_ref')=?)) LIMIT 2
    """, (ref, rid, work["step_ref"])).fetchall()
    return seq, rows, [row[0] for row in matches]


def preparation(store, db, owner, body, previous_id, prepared_at_ms):
    rid = body["client_request_id"]
    if store.read_receipt(db, "text", owner, rid):
        return None  # Only an exact already-persisted reply can be returned.
    # An overlapping registration can spend the file before its receipt
    # becomes visible to this snapshot. The writer returns that exact
    # receipt or requires a live ticket in verify_original before inserting.
    permit = _reviewed_scope(store, db, owner, rid)
    _require(permit and (permit["previous_id"], permit["prepared_at_ms"]) == (previous_id, prepared_at_ms)
             and permit["input"] == _signature(_input_identity(body)))
    return permit, _check_aliases(store, db, body)


def verify_original(store, db, owner, body, source, previous_id, prepared_at_ms, proof):
    """Only the ordinary insertion transaction can consume a reviewed original."""
    rid = body["client_request_id"]
    step = validate_original(body, rid, previous_id, source)
    work = body["product_work"]
    ref, fair = work["product_ref"], work["fairness"]
    client = body["client_conversation_id"]
    key = _key(source, owner, ref)
    _require(proof and db.in_transaction)
    permit, (seq, rows, names) = proof
    _require(permit == original_scope(store, db, owner, rid)
             and permit["previous_id"] == previous_id and permit["prepared_at_ms"] == prepared_at_ms)
    if seq != store.runtime(db, "acceptance_sequence", 0):
        raise IntakeSnapshotChanged
    parent = store.runtime(db, key)
    _require(names == ([] if previous_id is None else [key]))
    _require((parent is None) == (previous_id is None))
    members = (parent or {}).get("members", [])
    ids = {m["request_id"] for m in members}
    _require(len(rows) == len(members) == len(ids) and rid not in ids)
    for kind, principal, row_id, receipt in rows:
        other = receipt.get("_product_work") or {}
        _require(kind == "text" and principal == owner and row_id in ids and receipt.get("request_id") == row_id
                 and receipt.get("_source") == source and receipt.get("_product_work_key") == key
                 and other.get("product_ref") == ref and other.get("fairness") == fair
                 and other.get("step_ref") != work["step_ref"]
                 and receipt.get("client_conversation_id") == client)
    # If any later check fails this change is rolled back with the receipt.
    store.set_runtime(db, _scope_key(rid), {"state": "consumed", "request_id": rid})
    if previous_id is None:
        return
    _require(parent.get("owner") == owner and parent.get("source") == source
             and parent.get("product_ref") == ref and parent.get("key") == key and members)
    control = parent.get("admission_control") or {}
    _require(parent.get("state") == "active" and parent.get("fairness") == fair
             and parent.get("version", 1) == 1 and control.get("state") == "active"
             and not any(parent.get(k) for k in ("results_saved", "cleanup_pending", "outcome",
                                                  "active_session", "retired_sessions"))
             and members[-1]["request_id"] == previous_id
             and (step[2] is None or int(step[2]) == len(members) + 1))
    for number, member in enumerate(members, 1):
        expected = step[1] + "source-facts-batch:" + str(number)
        _require(member["kind"] == "text" and member["owner"] == owner and member["step_ref"] == expected)
        row = store.read_receipt(db, "text", owner, member["request_id"])
        _require(_saved_current_session_result(row)
                 and row["_product_work"]["step_ref"] == expected
                 and row.get("model") == body["model"]
                 and all(row.get(k) == body[k] for k in _CURSOR[:-1]))
    _require(row.get("parent_message_id") == body["parent_message_id"])
