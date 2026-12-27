"""Opt-in product ownership over original text/image receipts in task_runtime.

A product retains ownership until its durable conversation archives are confirmed,
except for a proved no-conversation model rejection returned to the queue.
The legacy slot_held flag tracks that ownership, not a generation-capacity unit.
Each actual request is admitted against account resources by PoolAdmission.
Independent admission_control retains a product AI slot between its steps.
No result, input hash, request sequence or ordinary work identity is replaced.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from services.work_lifecycle import WorkLifecycleError, _blocked, _same_conversation
from services.task_store import TaskStore, lease_may_be_live


def _ref(value):
    if (not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 200
            or any(ord(c) < 32 for c in value)):
        raise WorkLifecycleError("PRODUCT_WORK_REFERENCE_INVALID", 400)
    return value


def normalize_product_work(value):
    if value is None:
        return None
    if (not isinstance(value, dict) or not {"product_ref", "step_ref"} <= set(value)
            or set(value) - {"product_ref", "step_ref", "fairness"}):
        raise WorkLifecycleError("PRODUCT_WORK_INVALID", 400)
    result = {k: _ref(value[k]) for k in ("product_ref", "step_ref")}
    if "fairness" in value:
        fair = value["fairness"]
        keys = {"organization_id", "subject_id", "root_workflow_id"}
        if (not isinstance(fair, dict) or set(fair) != keys
                or any(not isinstance(v, str) or not v or len(v) > 200
                       or any(ord(c) < 33 or ord(c) == 127 for c in v) for v in fair.values())):
            raise WorkLifecycleError("PRODUCT_WORK_FAIRNESS_INVALID", 400)
        result["fairness"] = dict(fair)
    return result


def _metadata(parent, step_ref):
    metadata = {"product_ref": parent["product_ref"], "step_ref": step_ref}
    if parent.get("fairness") is not None:
        metadata["fairness"] = parent["fairness"]
    return metadata


def fair_subject(parent):
    """Use the same org/person lane as company requests, never the service key."""
    fair = parent.get("fairness")
    if fair is None:
        return None
    normalize_product_work(_metadata(parent, "fairness-validation"))
    identity = json.dumps([fair["organization_id"], fair["subject_id"]],
                          separators=(",", ":"), ensure_ascii=True)
    return "company:" + hashlib.sha256(identity.encode()).hexdigest()


def require_product_source(identity):
    source = identity.get("_trusted_source")
    if identity.get("role") != "admin" or source not in {"internal:wb-to-ozon", "internal:ozon-to-wb", "internal:listing", "internal:content"}:
        raise WorkLifecycleError("PRODUCT_WORK_SOURCE_REQUIRED", 403)
    return source


def _physical_lock_keys(receipts):
    if any(r.get("conversation_id") and not r.get("provider_account_identity") for r in receipts):
        raise WorkLifecycleError("PRODUCT_WORK_BINDING_REQUIRED")
    return sorted({(r["provider_account_identity"], r["conversation_id"]) for r in receipts
                   if r.get("provider_account_identity") and r.get("conversation_id")})


@contextmanager
def locking_product_conversations(receipts, *, budget_seconds=60.0):
    """Serialize ownership and raw archive for a physical conversation.

    Call outside SQLite transactions. Reuse the account service's in-process
    mutex map, with a separate namespace from generation's client cursor locks.
    The default remains the normal 60-second ProductWork lock budget; archive
    execution passes its already bounded archive-chain budget explicitly.
    """
    from services.account_service import account_service
    from services.request_context import bounded_lock, operation_deadline
    if (type(budget_seconds) not in (int, float) or not math.isfinite(budget_seconds)
            or budget_seconds <= 0):
        raise ValueError("finite product conversation lock budget required")
    keys = _physical_lock_keys(list(receipts))
    with operation_deadline(time.monotonic() + float(budget_seconds)), ExitStack() as stack:
        locks = [account_service.conversation_binding_lock("product-archive:" + account, conversation)
                 for account, conversation in keys]
        seen = set()
        for lock in locks:
            if id(lock) not in seen:
                stack.enter_context(bounded_lock(lock))
                seen.add(id(lock))
        yield


def _has_physical(receipt):
    return bool(receipt.get("conversation_id") and (receipt.get("provider_account_identity") or receipt.get("provider_binding_id")))


def _source(receipt):
    return receipt.get("_scheduling_owner") or receipt.get("_source")


_CANCELLED_UNSENT_STEP = "_product_unsent_cancelled"


def _cancel_unsent_eligible(receipt, *, archived_owner=None, program_handoff=False):
    """Keep this narrow: it is a local withdrawal before any model turn."""
    if not _unsent(receipt) or "_gallery_recognition" in receipt:
        return False
    if receipt.get("_submission_started") is not False or receipt.get("_turn_reserved") is not False:
        return False
    if receipt.get("_work_key") or any(receipt.get(key) for key in (
            "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
            "_retry_cursor", "_same_session_retry_of", "_previous_request_id",
            "_terminal_empty_correction_of", "_forward_protocol", "_forward")):
        return False
    if any(key.startswith(("_supersedes", "_codex", "recovery_", "_recovery"))
           and not (program_handoff and key in {"_supersedes_request_id", "_supersedes_input_hash"})
           for key in receipt):
        return False
    timeline = receipt.get("_execution_timeline")
    if timeline is not None and (not isinstance(timeline, list)
                                 or any(not isinstance(item, dict) or item.get("stage") != "accepted" for item in timeline)):
        # Only an explicitly withdrawn, archived account can transfer a
        # bound turn whose every claim was refused before the send.
        from services.first_turn_allocation import refused_claim_history
        from services.task_store import _send_hold_eligible
        if (not archived_owner or not receipt.get("request_id")
                or receipt.get("_expected_sends") != 1 or receipt.get("_executing") is not False
                or receipt.get("upstream_outcome") != "not_sent" or receipt.get("upstream_unfinished") is not False
                or not receipt.get("request_parent_message_id")
                or receipt["request_parent_message_id"] != receipt.get("_submission_parent_message_id")
                or not _send_hold_eligible(receipt)
                or not refused_claim_history(archived_owner, receipt["request_id"], receipt)):
            return False
    if any(key in receipt for key in ("content", "result", "data", "result_file_ids", "result_sediment_ids",
                                      "response_id", "original_upstream_response_ids", "original_upstream_error",
                                      "original_http_status", "original_exception_category", "original_failure_phase",
                                      "original_upstream_request_stage", "finished_at")):
        return False
    return not any(receipt.get(key) for key in (
        "_attempt_started_at", "_attempt_finished_at", "_last_sent_sequence", "_send_sequence",
        "_attempt_reason", "upstream_submission_started", "_upstream_terminal",
        "_execution_wait_ended_at"))


def record_unsent_cancellation(store, db, parent, receipt, digest, now):
    """Called under the writer transaction after validating the unsent step."""
    receipt.update(status="cancelled", error_code="PRODUCT_WORK_STEP_CANCELLED",
                   upstream_outcome="not_sent", upstream_unfinished=False,
                   **{_CANCELLED_UNSENT_STEP: {"parent_key": parent["key"],
                       "parent_version": parent.get("version", 1), "request_hash": digest,
                       "cancelled_at": float(now)}})
    store.write_receipt(db, "text", parent["owner"], receipt["request_id"], receipt)


def _input_matches_cancelled_member(store, owner, member, receipt, request_hash, *, body=None):
    """Check only fields that the immutable original actually supplied."""
    try:
        from services.conversation_binding_service import ConversationBindingError
        from services.text_task_service import TextTaskService
        if body is None:
            body = store.load_input(receipt["_input_ref"])
        if TextTaskService._submission_identity(owner, body) != (member["request_id"], request_hash):
            return False
    except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
        return False
    metadata = receipt.get("_product_work")
    if body.get("product_work") != metadata:
        return False
    for field in ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                  "conversation_id", "parent_message_id"):
        if field in body and body[field] != receipt.get(field):
            return False
    return True


def _closed_cancellation_cycle(store, db, parent, member, version):
    """A cancelled step remains a resolved historical member after resume."""
    closures = [row for row in parent.get("previous_closures", [])
                if isinstance(row, dict) and row.get("version") == version]
    if len(closures) != 1:
        return False
    closure = closures[0]
    if closure.get("outcome") != "completed" or closure.get("results_saved") is not True:
        return False
    members = closure.get("members")
    current = {(item.get("kind"), item.get("owner"), item.get("request_id")): item
               for item in parent.get("members", []) if isinstance(item, dict)}
    if (not isinstance(members, list) or not members or sum(item == member for item in members) != 1
            or any(not isinstance(item, dict)
                   or current.get((item.get("kind"), item.get("owner"), item.get("request_id"))) != item
                   for item in members)):
        return False
    keys = closure.get("archive_keys")
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        return False
    originals = {}
    for item in members:
        receipt = store.read_receipt(db, item["kind"], item["owner"], item["request_id"])
        if not receipt:
            return False
        originals[(item["kind"], item["owner"], item["request_id"])] = receipt
    for key in keys:
        child = store.runtime(db, key)
        archive = (child or {}).get("archive") or {}
        original = originals.get(((child or {}).get("kind"), (child or {}).get("owner"),
                                  (child or {}).get("last_request_id")))
        if (not child or child.get("key") != key
                or child.get("_product_archive_parent") != parent["key"]
                or child.get("_product_archive_version", 1) != version or child.get("version") != version
                or archive.get("version") != version or archive.get("status") != "confirmed"
                or archive.get("desired") is not True or archive.get("claim")
                or archive.get("request_id") != child.get("last_request_id") or not original
                or any(not original.get(field) or child.get("target", {}).get(field) != original[field]
                       for field in ("provider_binding_id", "provider_account_identity", "conversation_id"))):
            return False
    return True


def _cancelled_unsent_step(store, db, parent, member, receipt, *, allow_historical=True, body=None):
    """Revalidate the one durable local cancellation proof before consuming it."""
    proof = receipt.get(_CANCELLED_UNSENT_STEP)
    if not isinstance(proof, dict) or set(proof) != {"parent_key", "parent_version", "request_hash", "cancelled_at"}:
        return False
    version = parent.get("version", 1)
    if (member.get("kind") != "text" or member.get("owner") != parent.get("owner")
            or member.get("request_id") != receipt.get("request_id")
            or receipt.get("_product_work_key") != parent.get("key")
            or _source(receipt) != parent.get("source")
            or receipt.get("_product_work") != _metadata(parent, member.get("step_ref"))
            or receipt.get("status") != "cancelled"
            or receipt.get("error_code") != "PRODUCT_WORK_STEP_CANCELLED"
            or receipt.get("upstream_outcome") != "not_sent"
            or receipt.get("upstream_unfinished") is not False
            or proof.get("parent_key") != parent.get("key")
            or type(proof.get("parent_version")) is not int
            or not isinstance(proof.get("request_hash"), str) or not proof["request_hash"]
            or type(proof.get("cancelled_at")) not in (int, float)
            or not math.isfinite(proof["cancelled_at"])):
        return False
    proof_version = proof["parent_version"]
    if proof_version != version:
        if not allow_historical or proof_version > version or not _closed_cancellation_cycle(
                store, db, parent, member, proof_version):
            return False
    row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                     (member["owner"], member["request_id"])).fetchone()
    if not row or row[0] != proof["request_hash"]:
        return False
    if not _input_matches_cancelled_member(store, member["owner"], member, receipt, row[0], body=body):
        return False
    original = dict(receipt)
    original.pop(_CANCELLED_UNSENT_STEP, None)
    original.pop("error_code", None)
    original["status"] = "queued"
    if _cancel_unsent_eligible(original):
        return True
    if original.get("_listing_program") and original.get("_text_account_handoff"):
        from services.conversation_binding_service import ConversationBindingError
        try:
            from services.text_account_handoff import validate
            validate(store, db, member["owner"], original, time.time(),
                     require_target_current=False, completed_read=True)
            if _cancel_unsent_eligible(original, program_handoff=True):
                return True
            from services.account_exit import covered_by_archive
            if (covered_by_archive(store, db, original, queued_owner=member["owner"])
                    and _cancel_unsent_eligible(original, archived_owner=member["owner"], program_handoff=True)):
                return True
        except (ConversationBindingError, ValueError, OSError, KeyError, TypeError):
            return False
    from services.account_exit import covered_by_archive
    return (covered_by_archive(store, db, original, queued_owner=member["owner"])
            and _cancel_unsent_eligible(original, archived_owner=member["owner"]))


def cancelled_unsent_public(store, db, owner, request_hash, receipt):
    """Return the small caller-verifiable cancellation record, or nothing."""
    key = receipt.get("_product_work_key")
    parent = store.runtime(db, key) if isinstance(key, str) else None
    if not parent or parent.get("owner") != owner:
        return None
    member = next((item for item in parent.get("members", [])
                   if item.get("kind") == "text" and item.get("owner") == owner
                   and item.get("request_id") == receipt.get("request_id")), None)
    if not member or not _cancelled_unsent_step(store, db, parent, member, receipt):
        return None
    proof = receipt[_CANCELLED_UNSENT_STEP]
    if proof["request_hash"] != request_hash:
        return None
    return {"request_id": receipt["request_id"], "product_ref": parent["product_ref"],
            "parent_version": proof["parent_version"], "request_hash": proof["request_hash"],
            "cancelled_at": proof["cancelled_at"], "code": "PRODUCT_WORK_STEP_CANCELLED",
            "upstream_outcome": "not_sent"}


def _key(source, owner, ref):
    raw = json.dumps([source, owner, ref], separators=(",", ":"))
    return "product_work:" + hashlib.sha256(raw.encode()).hexdigest()


def pending_turn_page(store, owner, source, organization_id, after, limit=32, *,
                      include_programs=False, saved_programs_only=False):
    """Rejoin open tails and recent releases after a lost archive event.
    A subscriber reconnects within 240 seconds. The original owner's durable
    archive CHECK also covers an outage longer than this replay window.
    """
    saved, extra = "", ()
    if saved_programs_only:
        if not include_programs:
            raise ValueError("program replay requires an opted-in subscription")
        # A product can still be active between committing its final result
        # and closing the conversation. Only look up those programs with a durable
        # advance marker. Never read every historical program on reconnect.
        from services.listing_program import _PROGRAM, _READY
        saved = """
              AND json_type(value,'$._listing_program')='text'
              AND ((json_extract(value,'$.state') IN ('closing','completed')
                    AND json_extract(value,'$.results_saved')=1 AND json_extract(value,'$.outcome')='completed')
                   OR name IN (
                     SELECT substr(m.name,?) FROM task_runtime m
                     JOIN task_runtime s ON s.name=? || substr(m.name,?)
                     WHERE m.name GLOB ? AND json_extract(s.value,'$.status') IN ('completed','skipped')))"""
        extra = (len(_READY) + 1, _PROGRAM, len(_READY) + 1, _READY + "*")
    with store.connect() as db:
        return db.execute(
            """
            SELECT name,CASE WHEN json_extract(value,'$.state')='completed' THEN 'archive:' ELSE '' END
                   ||json_extract(value,'$.members[#-1].kind'),
                   json_extract(value,'$.members[#-1].request_id')
            FROM task_runtime WHERE name GLOB 'product_work:*' AND name>?
              AND json_extract(value,'$.owner')=? AND json_extract(value,'$.source')=?
              AND (json_extract(value,'$.state') IN ('active','queued') OR (? AND json_extract(value,'$.state')='closing' AND json_type(value,'$._listing_program')='text') OR (
                   json_extract(value,'$.state')='completed' AND json_extract(value,'$.outcome')='completed'
                   AND json_type(value,'$.updated_at') IN ('real','integer') AND json_extract(value,'$.updated_at')>=?))
              AND coalesce(json_extract(value,'$.admission_control.state'),'active')='active'
              AND coalesce(json_extract(value,'$.fairness.organization_id'),?)=?
            """ + saved + " ORDER BY name LIMIT ?",
            (after, owner, source, include_programs, time.time() - 300,
             organization_id, organization_id, *extra, limit)).fetchall()


def current_turn(store, db, owner, source, organization_id, kind, request_id, *, archived=False):
    """A late notification never confers authority over a new session or another product."""
    if kind not in ("text", "image") or not isinstance(request_id, str) or not request_id:
        return None
    receipt = store.read_receipt(db, kind, owner, request_id)
    if not receipt or _source(receipt) != source or receipt.get("_recovery_paused") or receipt.get("_send_hold"):
        return None
    work = receipt.get("_product_work")
    if (not isinstance(work, dict) or not isinstance(work.get("product_ref"), str)
            or not isinstance(work.get("step_ref"), str)):
        return None
    key = _key(source, owner, work["product_ref"])
    if receipt.get("_product_work_key") != key:
        return None
    parent = store.runtime(db, key)
    if (not parent or parent.get("key") != key or parent.get("owner") != owner or parent.get("source") != source
            or parent.get("product_ref") != work["product_ref"]
            or parent.get("state") not in (("completed",) if archived else ("active", "queued"))
            or admission_control(parent)["state"] != "active"
            or parent.get("fairness") != work.get("fairness")
            or (parent.get("fairness") or {}).get("organization_id", organization_id) != organization_id
            or not current_product_session(parent, receipt) or not parent.get("members")):
        return None
    if archived and (parent.get("outcome") != "completed" or parent.get("results_saved") is not True
                     or parent.get("slot_held") is not False or parent.get("cleanup_pending") is not False):
        return None
    tail = parent["members"][-1]
    if (tail.get("owner"), tail.get("kind"), tail.get("request_id"), tail.get("step_ref")) != (
            owner, kind, request_id, work["step_ref"]):
        return None
    return receipt


def state_snapshot(store, db, *, keys=None):
    if keys is None:
        return TaskStore.dashboard_runtime(db, "product_work:%")
    wanted = [key for key in keys if isinstance(key, str)]
    result = {}
    for offset in range(0, len(wanted), 500):
        page = wanted[offset:offset + 500]
        result.update(TaskStore.dashboard_runtime(db, "product_work:%", keys=page))
    return result


def _save(store, db, parent):
    store.set_runtime(db, parent["key"], parent)


def admission_control(parent):
    """Return the durable product-admission state without reusing lifecycle slots.

    Older parents deliberately have no admission marker.  They are not counted
    merely because they retained a lifecycle/archive owner; the admission
    transaction recognizes a genuinely live legacy claim separately.
    """
    value = parent.get("admission_control")
    if (isinstance(value, dict) and value.get("state") in {"active", "pausing", "paused"}
            and type(value.get("version")) is int and value["version"] >= 0
            and type(value.get("slot_held")) is bool):
        return dict(value)
    return {"state": "active", "version": 0, "slot_held": False}


def admission_slot_held(parent):
    return admission_control(parent)["slot_held"]


def product_lifecycle(parent):
    """Read the four existing lifecycle facts without conflating their meaning.

    A saved result is not proof that Workbench has complete sale material.
    The admission marker is the execution slot; ``slot_held`` is the separate
    conversation-ownership marker.  Actual archive and delivery evidence is
    still checked by the callers before any external or destructive action.
    """
    control = admission_control(parent)
    return {
        "answers_saved": parent.get("results_saved") is True,
        "execution_slot_held": control["slot_held"],
        "admission_control": control,
        "conversation_closed": (parent.get("state") in ("completed", "failed", "cancelled")
                                and parent.get("slot_held") is False
                                and parent.get("cleanup_pending") is False),
        "material_released": parent.get("material_released") is True,
    }


def _live_product_claim(receipt, now):
    """Keep executing or reserved work until the original lease has demonstrably ended."""
    until = receipt.get("_claim_until")
    return bool(receipt.get("status") == "running" and receipt.get("_claim_id")
                and lease_may_be_live(until, now)
                and (receipt.get("_executing") or receipt.get("_turn_reserved")))


def legacy_live_admission(parent, receipts, now):
    """Compatibility count for a pre-marker parent that is actually executing."""
    return ("admission_control" not in parent and parent.get("state") == "active"
            and any(_live_product_claim(receipt, now) for receipt in receipts))


def release_quota_waits(store, db, parents, receipts, waiting, *, now=None):
    """Keep the current product step, return only its execution slot.

    A zero balance on one member never frees a sibling that is executing,
    waiting for a remote result, or independently ready to start.
    """
    if not waiting:
        return
    depleted = {(ref.kind, ref.owner, ref.request_id) for ref in waiting}
    by_key = {}
    for kind, owner, rid, row in receipts:
        key = row.get("_product_work_key")
        if isinstance(key, str) and (kind, owner, rid) in depleted:
            by_key[key] = {}
    if not by_key:
        return
    for kind, owner, rid, row in receipts:
        key = row.get("_product_work_key")
        if isinstance(key, str) and key in by_key:
            by_key[key][(kind, owner, rid)] = row
    for key, rows in by_key.items():
        parent = parents.get(key)
        if not parent or parent.get("state") != "active" or not admission_slot_held(parent):
            continue
        control = admission_control(parent)
        if control["state"] != "active":
            continue
        members = parent.get("members")
        if (not isinstance(members, list) or len(rows) != len(members)
                or any(not isinstance(m, dict) or m.get("owner") != parent.get("owner")
                       or any(not isinstance(m.get(field), str) for field in ("kind", "owner", "request_id"))
                       for m in members)
                or {(m["kind"], m["owner"], m["request_id"]) for m in members} != set(rows)):
            continue
        retired_originals = set()
        from services.retired_image_handoff import pending_original, pending_quota_original
        for ref, child in rows.items():
            if ref in depleted and child.get("_retired_image_handoff"):
                original_id = pending_original(store, db, parent, child, time.time() if now is None else now)
                if original_id:
                    retired_originals.add(("image", parent["owner"], original_id))
            elif ref in depleted and child.get("_image_quota_failover"):
                original_id = pending_quota_original(store, db, parent, child)
                if original_id:
                    retired_originals.add(("image", parent["owner"], original_id))
        if any(_claims(row) or row.get("upstream_unfinished") or row.get("upstream_outcome") == "unknown"
               or (ref not in depleted and row.get("status") not in
                   {"succeeded", "success", "failed", "error", "cancelled"} and ref not in retired_originals)
               for ref, row in rows.items()):
            continue
        parent["admission_control"] = {**control, "slot_held": False}
        _save(store, db, parent)


def reconcile_paused_admission_slots(store, db, receipts=None, *, now=None, parents=None):
    """Finish an explicit pause once its already-live lease has ended.

    This is intentionally called from the existing admission transaction.  It
    never releases active/UNKNOWN work and it never infers a pause from old
    recovery flags or archive state.
    """
    now = time.time() if now is None else float(now)
    by_member = None
    changed = 0
    parents = state_snapshot(store, db) if parents is None else parents
    for key, parent in parents.items():
        control = admission_control(parent)
        if ("admission_control" not in parent or control["state"] != "pausing"
                or control["slot_held"] is not True):
            continue
        if by_member is None:
            rows = store.receipts(db) if receipts is None else receipts
            by_member = {(kind, owner, request_id): receipt
                         for kind, owner, request_id, receipt in rows if isinstance(receipt, dict)}
        members = parent.get("members")
        if not isinstance(members, list) or not members:
            continue
        receipts = []
        for member in members:
            if (not isinstance(member, dict) or member.get("kind") not in {"text", "image"}
                    or member.get("owner") != parent.get("owner")
                    or not isinstance(member.get("request_id"), str) or not member["request_id"]
                    or not isinstance(member.get("step_ref"), str) or not member["step_ref"]):
                break
            receipt = by_member.get((member["kind"], member["owner"], member["request_id"]))
            if (not receipt or receipt.get("_product_work_key") != key
                    or _source(receipt) != parent.get("source")):
                break
            receipts.append(receipt)
        if len(receipts) != len(members) or any(_live_product_claim(receipt, now) for receipt in receipts):
            continue
        parent["admission_control"] = {**control, "state": "paused", "slot_held": False}
        _save(store, db, parent)
        changed += 1
    return changed


def _attached(store, db, receipt):
    key = receipt.get("_product_work_key")
    if not isinstance(key, str) or not key:
        if receipt.get("_product_work") is not None:
            raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
        return None
    parent = store.runtime(db, key)
    if not parent or parent.get("source") != _source(receipt):
        raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
    return parent


def current_product_session(parent, receipt):
    if parent.get("_retired_image_pending") and receipt.get("id") == parent["_retired_image_pending"]:
        return bool(receipt.get("_retired_image_handoff"))
    if parent.get("_quota_pending") and receipt.get("id") == parent["_quota_pending"]:
        return bool(receipt.get("_quota_exhausted"))
    active = parent.get("active_session")
    return not isinstance(active, dict) or all(receipt.get(key) == active.get(key) for key in (
        "client_conversation_id", "provider_binding_id", "provider_account_identity"))


def quota_switch_ready(store, db, parent, receipt):
    """A new session may not retire a sibling that still owns the old one."""
    if parent.get("_retired_image_pending") == receipt.get("id") and receipt.get("_retired_image_handoff"):
        from services.retired_image_handoff import switch_ready
        return bool(db is not None and switch_ready(store, db, parent, receipt, time.time()))
    if not (parent.get("_quota_pending") and parent["_quota_pending"] == receipt.get("id")):
        return True
    return session_can_retire(store, db, parent, receipt["id"])


def session_can_retire(store, db, parent, replacing_id):
    """Both a forward switch and a late result must wait for sibling turns."""
    if db is None or not isinstance(parent.get("active_session"), dict):
        return False
    for member in parent["members"]:
        if member["kind"] == "image" and member["request_id"] == replacing_id:
            continue
        row = store.read_receipt(db, member["kind"], parent["owner"], member["request_id"])
        if (not row or member["owner"] != parent["owner"] or row.get("_product_work_key") != parent["key"]):
            return False
        if (current_product_session(parent, row)
                and (_claims(row) or row.get("status") in {"queued", "running", "not_started"}
                     or row.get("upstream_unfinished") or row.get("upstream_outcome") == "unknown"
                     and not row.get("_attempt_finished_at"))):
            return False
    return True


def before_send(store, db, receipt):
    parent = _attached(store, db, receipt)
    if parent and not current_product_session(parent, receipt):
        raise WorkLifecycleError("PRODUCT_WORK_SESSION_RETIRED")
    if not parent and _has_physical(receipt):
        for _, _, _, other in store.product_work_conversation_receipts(db, receipt):
            if other.get("_product_work_key") and _same_conversation(receipt, other):
                raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")
    if parent:
        member = next((item for item in parent.get("members", [])
                       if item.get("kind") == "text" and item.get("owner") == parent.get("owner")
                       and item.get("request_id") == receipt.get("request_id")), None)
        if receipt.get(_CANCELLED_UNSENT_STEP):
            if not member or not _cancelled_unsent_step(store, db, parent, member, receipt):
                raise WorkLifecycleError("PRODUCT_WORK_CANCEL_STEP_PROOF_INVALID")
            raise WorkLifecycleError("PRODUCT_WORK_STEP_CANCELLED")
    control = admission_control(parent) if parent else None
    if parent and (parent["state"] != "active" or not parent.get("slot_held")
                   or control["state"] != "active" or not control["slot_held"]):
        raise WorkLifecycleError("PRODUCT_WORK_NOT_ACTIVE")
    if parent:
        _check_physical(store, db, receipt, parent["key"])
        if receipt.get("_advanced_session") is not None:
            members = []
            for item in parent.get("members", []):
                row = store.read_receipt(db, item["kind"], item["owner"], item["request_id"])
                if not row:
                    raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
                members.append((item, row))
            if not _advanced_session_child(store, db, parent, receipt, members, time.time(), after_send=False,
                                           require_binding=True, require_conversation=False):
                raise WorkLifecycleError("PRODUCT_WORK_ADVANCED_SESSION_INVALID")
        if parent.get("_quota_pending") and receipt.get("id") == parent["_quota_pending"]:
            if not quota_switch_ready(store, db, parent, receipt):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            # The old session is still authoritative while the new account
            # is queued or only preparing. Commit the move with before_send.
            old = parent["active_session"]
            parent["active_session"] = {
                "request_id": receipt["id"], "product_version": parent.get("version", 1),
                "session_epoch": old.get("session_epoch", 0) + 1,
                **{k: receipt[k] for k in ("client_conversation_id", "provider_binding_id",
                                           "provider_account_identity")}}
            del parent["_quota_pending"]
            _save(store, db, parent)
        if parent.get("_retired_image_pending") and receipt.get("id") == parent["_retired_image_pending"]:
            from services.retired_image_handoff import switch_ready
            if not switch_ready(store, db, parent, receipt, time.time()):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            marker = receipt["_retired_image_handoff"]
            old = store.read_receipt(db, "image", parent["owner"], marker["original_id"])
            active = parent["active_session"]
            retired = parent.setdefault("retired_sessions", [])
            if (not old or not isinstance(retired, list) or any(not isinstance(row, dict) for row in retired)
                    or any(row.get("request_id") == old["id"] for row in retired)):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            retired.append({"request_id": old["id"], "client_conversation_id": old["client_conversation_id"],
                            "archive_status": "confirmed", "created_at": time.time()})
            parent["active_session"] = {"request_id": receipt["id"], "product_version": parent.get("version", 1),
                "session_epoch": active.get("session_epoch", 0) + 1, **{k: receipt[k] for k in (
                    "client_conversation_id", "provider_binding_id", "provider_account_identity")}}
            del parent["_retired_image_pending"]
            _save(store, db, parent)
    return parent


def record_slot(store, db, receipt, held=True):
    parent = _attached(store, db, receipt)
    if parent and held and not current_product_session(parent, receipt):
        raise WorkLifecycleError("PRODUCT_WORK_SESSION_RETIRED")
    if parent and held and parent["state"] not in {"queued", "active"}:
        raise WorkLifecycleError("PRODUCT_WORK_NOT_ACTIVE")
    if parent and held:
        control = admission_control(parent)
        if control["state"] != "active":
            raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_PAUSED")
        _check_physical(store, db, receipt, parent["key"])
    if parent and held:
        if not quota_switch_ready(store, db, parent, receipt):
            raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
        parent.update(state="active", slot_held=True,
                      admission_control={**control, "slot_held": True})
        _save(store, db, parent)
    # Ordinary turn completion/failure does not release product ownership.
    return parent


def _check_physical(store, db, receipt, key):
    if not _has_physical(receipt):
        return
    candidates = (store.product_work_conversation_receipts(db, receipt)
                  if isinstance(receipt.get("conversation_id"), str) else store.claim_receipts(db))
    for _, _, _, other in candidates:
        if (_same_conversation(receipt, other) and other.get("_product_work_key")
                and other["_product_work_key"] != key):
            raise WorkLifecycleError("PRODUCT_WORK_CONVERSATION_CONFLICT")


def _codex_product_bridge(receipt):
    forward = receipt.get("_forward_protocol")
    fallback = receipt.get("_codex_fallback_of")
    continuation = receipt.get("_codex_continue_of")
    rejected_retry = receipt.get("_codex_rejected_retry_of")
    return bool(
        receipt.get("_route") == "codex"
        and forward == "codex"
        and receipt.get("_codex_fallback_protocol") == "codex-responses-v1"
        and isinstance(receipt.get("_codex_origin_request_id"), str)
        and bool(receipt.get("_codex_origin_request_id"))
        and sum(bool(marker) for marker in (fallback, continuation, rejected_retry)) == 1
        and isinstance(receipt.get("_codex_fallback_input_hash"), str)
    )


def _codex_bridge_successor(store, db, owner, previous, receipt):
    rid = previous.get("request_id") or previous.get("id")
    if not rid or not _codex_product_bridge(receipt):
        return False
    saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
    if not saved or saved[0] != receipt.get("_codex_fallback_input_hash"):
        return False
    if receipt.get("_codex_fallback_of") == rid:
        return bool(
            previous.get("status") == "failed"
            and previous.get("error_code") == "MODEL_NOT_FOUND"
            and previous.get("upstream_outcome") == "rejected"
            and previous.get("_submission_started") is True
            and previous.get("_route", "chat") == "chat"
            and previous.get("_operation", "text") == "text"
            and not previous.get("_forward_protocol")
            and receipt.get("_codex_origin_request_id") == rid
        )
    if receipt.get("_codex_rejected_retry_of") == rid:
        return bool(
            previous.get("_codex_fallback_of")
            and not previous.get("_codex_continue_of")
            and not previous.get("_codex_rejected_retry_of")
            and _codex_product_bridge(previous)
            and receipt.get("_codex_origin_request_id") == previous.get("_codex_origin_request_id")
        )
    return bool(
        receipt.get("_codex_continue_of") == rid
        and _codex_product_bridge(previous)
        and receipt.get("_codex_origin_request_id") == previous.get("_codex_origin_request_id")
    )


def _adopted_recognition_waivers(store, db, parent, members):
    """Honor an internal listing's saved adoption of an earlier rejected attempt.

    The later successful Codex child already resolves its direct Chat parent.
    This handles only the separate first recognition step whose accepted
    replacement the listing worker explicitly names at product close.
    """
    entries = parent.get("adopted_recognition_rejections") or []
    if parent.get("source") != "internal:listing":
        return set()
    by_id = {m["request_id"]: (m, r) for m, r in members if m["kind"] == "text"}
    waived = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
                "first_request_id", "rejected_request_id", "accepted_request_id", "accepted_content_sha256"}:
            return set()
        first_id, rejected_id, accepted_id = (entry[k] for k in (
            "first_request_id", "rejected_request_id", "accepted_request_id"))
        if len({first_id, rejected_id, accepted_id}) != 3 or any(
                rid not in by_id for rid in (first_id, rejected_id, accepted_id)):
            return set()
        first_member, first = by_id[first_id]
        rejected_member, rejected = by_id[rejected_id]
        accepted_member, accepted = by_id[accepted_id]
        prefix = "direct-listing.accessory.recognition:"
        if (not first_member["step_ref"].startswith(prefix)
                or not rejected_member["step_ref"].startswith(prefix)
                or first_member["step_ref"] == rejected_member["step_ref"]
                or accepted_member["step_ref"] != rejected_member["step_ref"]
                or not _rejected_without_conversation("text", first)
                or not _rejected_without_conversation("text", rejected)
                or _claims(first) or _claims(rejected) or _claims(accepted)
                or first.get("client_conversation_id") != rejected.get("client_conversation_id")
                or not first.get("client_conversation_id")
                or not _saved_current_session_result(accepted)
                or hashlib.sha256(accepted["content"].encode()).hexdigest() != entry["accepted_content_sha256"]
                or not _codex_bridge_successor(store, db, parent["owner"], rejected, accepted)):
            return set()
        from services.conversation_binding_service import ConversationBindingError
        try:
            from services.text_task_service import TextTaskService
            first_input = store.load_input(first["_input_ref"])
            rejected_input = store.load_input(rejected["_input_ref"])
            first_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                    (parent["owner"], first_id)).fetchone()
            rejected_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                       (parent["owner"], rejected_id)).fetchone()
            if (not first_hash or not rejected_hash
                    or TextTaskService._submission_identity(parent["owner"], first_input) != (first_id, first_hash[0])
                    or TextTaskService._submission_identity(parent["owner"], rejected_input) != (rejected_id, rejected_hash[0])):
                return set()
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
            return set()
        if (not isinstance(first_input, dict) or not isinstance(rejected_input, dict)
                or first_input.get("client_request_id") != first_id
                or rejected_input.get("client_request_id") != rejected_id
                or first_input.get("model") != rejected_input.get("model")
                or not isinstance(first_input.get("model"), str)
                or first_input.get("client_conversation_id") != rejected_input.get("client_conversation_id")
                or any(body.get(field) not in (None, receipt.get(field))
                       for body, receipt in ((first_input, first), (rejected_input, rejected))
                       for field in ("provider_binding_id", "provider_account_identity"))
                or first_input.get("product_work") != _metadata(parent, first_member["step_ref"])
                or rejected_input.get("product_work") != _metadata(parent, rejected_member["step_ref"])):
            return set()
        waived.add(first_id)
    return waived


def _adopted_recognition_input(value):
    if value is None:
        return None
    if not isinstance(value, list) or not 1 <= len(value) <= 8:
        raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID", 400)
    rows = []
    seen = set()
    keys = {"first_request_id", "rejected_request_id", "accepted_request_id", "accepted_content_sha256"}
    for row in value:
        if not isinstance(row, dict) or set(row) != keys:
            raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID", 400)
        try:
            first, rejected, accepted = (_ref(row[k]) for k in (
                "first_request_id", "rejected_request_id", "accepted_request_id"))
        except WorkLifecycleError as exc:
            raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID", 400) from exc
        digest = row["accepted_content_sha256"]
        if (len({first, rejected, accepted}) != 3 or first in seen
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID", 400)
        seen.add(first)
        rows.append({"first_request_id": first, "rejected_request_id": rejected,
                     "accepted_request_id": accepted, "accepted_content_sha256": digest})
    return rows


def _rejected_chat_replaced(store, db, owner, receipt, members):
    rid = receipt.get("request_id") or receipt.get("id")
    if rid and receipt.get("status") == "failed":
        from services.text_account_successor import FIELD, validate
        from services.text_account_handoff import FIELD as HANDOFF_FIELD, validate as validate_handoff
        from services.conversation_binding_service import ConversationBindingError
        for _member, child in members:
            if (child.get("_supersedes_request_id") != rid
                    or child.get("status") != "succeeded" or not child.get(FIELD)):
                continue
            try:
                validate(store, db, owner, child, time.time(), require_target_current=False)
                return True
            except ConversationBindingError:
                continue
        for _member, child in members:
            if (child.get("_supersedes_request_id") != rid
                    or child.get("status") != "succeeded" or not child.get(HANDOFF_FIELD)):
                continue
            try:
                validate_handoff(store, db, owner, child, time.time(), require_target_current=False)
                return True
            except (ConversationBindingError, OSError, ValueError, KeyError, TypeError):
                # This chat remains unresolved. Let the normal per-product
                # hold apply instead of aborting the whole archive selection.
                continue
    return bool(
        rid
        and receipt.get("status") == "failed"
        and receipt.get("error_code") == "MODEL_NOT_FOUND"
        and receipt.get("upstream_outcome") == "rejected"
        and receipt.get("_submission_started") is True
        and receipt.get("_route", "chat") == "chat"
        and any(_codex_bridge_successor(store, db, owner, receipt, child)
                for _, child in members if child.get("_codex_fallback_of") == rid)
    )


def _unsent_retry_successor(store, db, owner, previous, receipt, now, *, registering=False):
    """Prove a retained-input retry of an exact, never-sent bound request."""
    from services.text_task_service import TextTaskService
    from services.conversation_binding_service import ConversationBindingError
    original_id, child_id = previous.get("request_id"), receipt.get("request_id")
    if (not original_id or not child_id or original_id == child_id
            or receipt.get("_retry_unsent_of") != original_id
            or not previous.get("_source") or receipt.get("_source") != previous["_source"]
            or any(not previous.get(k) or receipt.get(k) != previous[k] for k in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
            or type(previous.get("_sequence")) is not int
            or type(receipt.get("_sequence")) is not int
            or not 0 < previous["_sequence"] < receipt["_sequence"]):
        return False
    root_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                          (owner, original_id)).fetchone()
    child_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                           (owner, child_id)).fetchone()
    children = db.execute("SELECT id FROM requests WHERE owner=? AND "
                          "(json_extract(receipt,'$._retry_unsent_of')=? OR "
                          "json_extract(receipt,'$._supersedes_request_id')=?)",
                          (owner, original_id, original_id)).fetchall()
    if (not root_row or receipt.get("_retry_unsent_input_hash") != root_row[0]
            or (children != [(child_id,)] and not (registering and not children))
            or not registering and not child_row):
        return False
    try:
        retained = store.load_input(previous["_input_ref"])
        body = store.load_input(receipt["_input_ref"])
        envelope = {key: body.get(key) for key in TextTaskService.RETRY_UNSENT_FIELDS}
        expected = TextTaskService._unsent_retry_body_at(
            owner, original_id, root_row[0], previous, retained, envelope, child_id, now=now)
        return bool(body == expected
                    and (child_row is None or TextTaskService._submission_identity(owner, body) == (child_id, child_row[0]))
                    and (registering or receipt.get("_product_work") == body.get("product_work")))
    except (OSError, ValueError, TypeError, KeyError, ConversationBindingError, WorkLifecycleError):
        return False


def _invalid_image_input_chain(store, db, parent, receipt, members):
    """One successful server-derived image omission can retire only its source."""
    marker = receipt.get("_workbench_derived_input")
    if not isinstance(marker, dict) or marker.get("mode") != "invalid_image_input":
        return None
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService
    child_id, original_id = receipt.get("request_id"), receipt.get("_supersedes_request_id")
    if (not isinstance(child_id, str) or not isinstance(original_id, str) or child_id == original_id
            or receipt.get("status") != "succeeded" or receipt.get("upstream_outcome") != "completed"
            or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
            or receipt.get("upstream_unfinished") or _claims(receipt)):
        return None
    original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                              (parent["owner"], original_id)).fetchone()
    child_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                           (parent["owner"], child_id)).fetchone()
    if not original_row or not child_row or receipt.get("_supersedes_input_hash") != original_row[0]:
        return None
    try:
        original = json.loads(original_row[1])
        original_body = store.load_input(original["_input_ref"])
        child_body = store.load_input(receipt["_input_ref"])
        expected = TextTaskService._workbench_derived_body_from_stored(
            original_body, original_id, original_row[0], child_body, verify_invalid_images=False)
        marker = TextTaskService._workbench_derived_marker(
            original_input_hash=original_row[0], child_input_hash=child_row[0],
            mode="invalid_image_input", derivation_kind="omit_invalid_inline_image_v1",
            omit_image_parts=expected[TextTaskService._WORKBENCH_DERIVED_MARKER]["omit_image_parts"],
        )
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return None
    if (child_body != expected or receipt.get(TextTaskService._WORKBENCH_DERIVED_MARKER) != marker
            or not TextTaskService._invalid_image_input_successor_source(original)
            or TextTaskService._submission_identity(parent["owner"], original_body) != (original_id, original_row[0])
            or TextTaskService._submission_identity(parent["owner"], child_body) != (child_id, child_row[0])
            or not TextTaskService._supersede_order_link(original, receipt)):
        return None
    keys = ("_product_work_key", "provider_binding_id", "provider_account_identity",
            "client_conversation_id", "conversation_id")
    if (any(not original.get(key) or original.get(key) != receipt.get(key) for key in keys)
            or any(item.get("_product_work_key") != parent["key"] or _source(item) != parent["source"]
                   for item in (original, receipt))):
        return None
    children = db.execute(
        "SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._supersedes_request_id')=?",
        (parent["owner"], original_id),
    ).fetchall()
    if children != [(child_id,)]:
        return None
    original_member = next((member for member, row in members
                            if member.get("kind") == "text" and row.get("request_id") == original_id), None)
    child_member = next((member for member, row in members
                         if member.get("kind") == "text" and row.get("request_id") == child_id), None)
    if not original_member or not child_member:
        return None
    return {"original": original, "successor": receipt, "archive": receipt,
            "archive_member": child_member, "members": [original, receipt]}


def _successor(store, db, owner, previous, receipt):
    from services.generation_completion import same_session_retry
    if same_session_retry(previous, receipt):
        return True
    if receipt.get("_retired_image_handoff"):
        from services.retired_image_handoff import registration_successor
        return registration_successor(previous, receipt)
    if (receipt.get("_confirmed_terminal_successor") is not None
            and previous.get("mode") in {"generate", "edit"}):
        from services.confirmed_terminal_attempt import image_order_link
        return image_order_link(previous, receipt)
    if _unsent_retry_successor(store, db, owner, previous, receipt, time.time(), registering=True):
        return True
    if previous.get("mode") in {"generate", "edit"} and receipt.get("mode") in {"generate", "edit"}:
        from services.image_quota_successor import registration_successor
        if registration_successor(previous, receipt):
            return True
    rid = previous.get("request_id") or previous.get("id")
    if receipt.get("_terminal_empty_correction_of") == rid:
        from services.text_task_service import TextTaskService
        proof = TextTaskService._verified_retryable_empty(previous)
        return bool(proof and receipt.get("_previous_request_id") == rid
                    and receipt.get("_submission_parent_message_id") == proof["retry_parent_message_id"]
                    and receipt.get("_work_key") == previous.get("_work_key")
                    and _same_conversation(previous, receipt))
    if receipt.get("_supersedes_request_id") == rid:
        from services.text_task_service import TextTaskService
        saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)).fetchone()
        return bool(saved and saved[0] == receipt.get("_supersedes_input_hash")
                    and TextTaskService._supersede_order_link(previous, receipt))
    if _codex_bridge_successor(store, db, owner, previous, receipt):
        return True
    return False


def _quota_failover_chain(store, db, parent, root, child, members):
    """Recognize one saved, successful fresh-account image replacement."""
    if root.get("mode") not in {"generate", "edit"} or child.get("mode") != root.get("mode"):
        return None
    state = root.get("_completion") or {}
    if "quota_history" in state:
        from services.image_quota_successor import quota_result, unsent_attempt
        if parent.get("key") != root.get("_product_work_key") or _claims(child):
            return None
        if state.get("replacement_id") != child.get("id"):
            # A reservation may never have reached registration when a
            # previous image arrived. No synthetic member is needed to close.
            history = state["quota_history"]
            if (state.get("registered_id") or not state.get("selected_id")
                    or not isinstance(history, list) or not history or not isinstance(history[-1], dict)
                    or history[-1].get("attempt_id") != child.get("id")
                    or store.read_receipt(db, "image", parent["owner"], state.get("replacement_id"))):
                return None
            child = None
        resolved = quota_result(store, db, root, child)
        if not resolved:
            return None
        history, selected = resolved
        if selected is not child and (
                state.get("selected_id") != selected["id"] or child and unsent_attempt(child) and (
                    child.get("upstream_outcome") != "not_sent"
                    or child.get("error_code") != "COMPLETION_ORIGINAL_RECOVERED")):
            return None
        return {"original": root, "successor": selected, "history": history,
                "exhausted": [r for r in (*history, child) if r and r["id"] != selected["id"]]}
    try:
        from services.image_quota_successor import is_successor, prepared_payload, confirmed_history
        history = confirmed_history(store, db, root, current=child)
        if history is None:
            return None
        root_body = store.load_input(root["_input_ref"])
        child_body = store.load_input(child["_input_ref"])
        expected = prepared_payload(root_body["payload"], root, child.get("request_id") or child.get("id"))
    except (OSError, ValueError, TypeError, KeyError, ImportError):
        return None
    if (not is_successor(root, child, after_send=True)
            or child_body.get("mode") != root.get("mode") or child_body.get("payload") != expected
            or child.get("status") != "success" or child.get("upstream_outcome") != "generated"
            or child.get("upstream_unfinished") is not False or not child.get("data")
            or child.get("binding_status") != "bound" or _claims(child)
            or _unresolved(child, [row for _, row in members])):
        return None
    root_member = next((member for member, row in members if row is root), None)
    child_member = next((member for member, row in members if row is child), None)
    if (not root_member or not child_member
            or root_member.get("kind") != "image" or child_member.get("kind") != "image"
            or root_member.get("step_ref") != child_member.get("step_ref")
            or root.get("_product_work") != _metadata(parent, root_member["step_ref"])
            or child.get("_product_work") != _metadata(parent, child_member["step_ref"])):
        return None
    return {"original": root, "successor": child, "exhausted": history or [root]}


def _advanced_session_child(store, db, parent, receipt, members, now, *, after_send=False,
                            require_binding=True, require_conversation=True,
                            require_product_binding=True, all_receipts=None):
    """Return the one proved replacement living in a fresh physical session.

    Unlike the ordinary no-final successor, this is not an inference from a
    local cursor.  The text-side helper owns the frozen old-session proof and
    input hashes.  ProductWork adds only its durable ownership, membership and
    physical-close rules.  In particular, a later success on the old request
    may not retarget a close once the child has crossed its send boundary.
    """
    marker = receipt.get("_advanced_session")
    if not isinstance(marker, dict):
        return None
    try:
        from services.conversation_binding_service import ConversationBindingError
        from services.advanced_session_successor import validate_successor, source_eligible
        original = validate_successor(store, db, parent["owner"], receipt, now,
                                      after_send=after_send, all_receipts=all_receipts)
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError, ImportError):
        # The helper raises a transport-contract error for a bad frozen proof;
        # malformed or unavailable evidence is never a ProductWork waiver.
        return None
    original_id = receipt.get("_supersedes_request_id")
    child_id = receipt.get("request_id")
    if (not isinstance(original, dict) or not isinstance(original_id, str) or not original_id
            or not isinstance(child_id, str) or not child_id or original_id == child_id
            or original.get("request_id") != original_id):
        return None
    if not after_send and not source_eligible(original, now):
        return None
    by_request = {row.get("request_id"): (member, row) for member, row in members
                  if member.get("kind") == "text" and isinstance(row.get("request_id"), str)}
    original_member = by_request.get(original_id)
    child_member = by_request.get(child_id)
    if not original_member or not child_member or child_member[1] != receipt:
        return None
    original_member, stored_original = original_member
    child_member, _stored_child = child_member
    metadata = _metadata(parent, child_member.get("step_ref"))
    original_physical = ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")
    child_binding = receipt.get("provider_binding_id")
    child_conversation = receipt.get("conversation_id")
    child_is_fresh = (receipt.get("provider_account_identity") == original.get("provider_account_identity")
                      and receipt.get("client_conversation_id") != original.get("client_conversation_id")
                      and (not require_binding or isinstance(child_binding, str) and bool(child_binding)
                           and child_binding != original.get("provider_binding_id"))
                      and (not require_conversation or isinstance(child_conversation, str) and bool(child_conversation)
                           and child_conversation != original.get("conversation_id")))
    if (stored_original != original
            or original_member.get("owner") != parent["owner"]
            or child_member.get("owner") != parent["owner"]
            or original_member.get("step_ref") != child_member.get("step_ref")
            or original.get("_product_work_key") != parent["key"]
            or receipt.get("_product_work_key") not in ({parent["key"]} if require_product_binding else {None, parent["key"]})
            or _source(original) != parent["source"] or _source(receipt) != parent["source"]
            or original.get("_product_work") != metadata
            or (receipt.get("_product_work") != metadata if require_product_binding
                else receipt.get("_product_work") is not None and receipt.get("_product_work") != metadata)
            or not all(isinstance(original.get(key), str) and original[key] for key in original_physical)
            or not child_is_fresh):
        return None
    # A migration is a one-child handoff, never a generic same-step fork.
    children = db.execute(
        "SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._supersedes_request_id')=?",
        (parent["owner"], original_id),
    ).fetchall()
    known = {row[0] for row in children}
    if known not in ({child_id}, set()):
        return None
    return {"original": original, "original_member": original_member,
            "successor": receipt, "successor_member": child_member,
            "archive": receipt, "archive_member": child_member, "tail": []}


def _advanced_session_registration(store, db, parent, previous, receipt, member, now):
    """Validate the one same-step child before it is durably attached."""
    if not isinstance(receipt.get("_advanced_session"), dict):
        return False
    members = [(item, store.read_receipt(db, item["kind"], item["owner"], item["request_id"]))
               for item in parent.get("members", [])]
    if any(row is None for _, row in members):
        return False
    return bool(_advanced_session_child(store, db, parent, receipt,
                                        [*members, (member, receipt)], now, after_send=False,
                                        require_binding=False, require_conversation=False,
                                        require_product_binding=False)
                and previous.get("request_id") == receipt.get("_supersedes_request_id"))


def ensure_product_work(store, db, kind, owner, request_id, receipt, product_work, *, source=None):
    metadata = normalize_product_work(product_work)
    if metadata is None:
        if not _has_physical(receipt):
            return None
        for _, _, _, other in store.work_binding_candidates(db, receipt["conversation_id"], product=True):
            if other.get("_product_work_key") and _same_conversation(receipt, other):
                raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")
        return None
    if (receipt.get("_work_key") or receipt.get("_public_session_ref") or receipt.get("_image_thread")
            or receipt.get("_route", receipt.get("route", "chat")) != "chat"
            or receipt.get("_forward_protocol") or receipt.get("_editable_task_id") or receipt.get("_editable_kind")
            or receipt.get("_editable") or receipt.get("_forward")
            or kind == "text" and receipt.get("_operation", "text") != "text") and not _codex_product_bridge(receipt):
        raise WorkLifecycleError("PRODUCT_WORK_LEGACY_REQUIRED")
    owner = str(owner)
    source = source or _source(receipt)
    if not source or source != _source(receipt) or kind not in {"text", "image"}:
        raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT")
    if metadata.get("fairness") is not None and source not in {
            "internal:listing", "internal:content", "internal:wb-to-ozon", "internal:ozon-to-wb"}:
        raise WorkLifecycleError("PRODUCT_WORK_SOURCE_REQUIRED", 403)
    key = _key(source, owner, metadata["product_ref"])
    if receipt.get("_product_work_key") not in {None, key}:
        raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
    _check_physical(store, db, receipt, key)
    parent = store.runtime(db, key)
    if not parent and source == "internal:listing":
        from services.listing_sequence import _group_scope
        if store.runtime(db, _group_scope(owner, metadata["product_ref"])) is not None:
            raise WorkLifecycleError("PROCUREMENT_SERIES_ACTIVE")
    member = {"kind": kind, "owner": owner, "request_id": request_id, "step_ref": metadata["step_ref"]}
    new_session = False
    session_switch = False
    if parent:
        if parent["owner"] != owner or parent["source"] != source:
            raise WorkLifecycleError("PRODUCT_WORK_OWNER_CONFLICT")
        if parent.get("fairness") != metadata.get("fairness"):
            raise WorkLifecycleError("PRODUCT_WORK_FAIRNESS_CONFLICT")
        existing = [m for m in parent["members"] if (m["kind"], m["owner"], m["request_id"]) == (kind, owner, request_id)]
        if existing:
            if existing != [member]:
                raise WorkLifecycleError("PRODUCT_WORK_STEP_CONFLICT")
            receipt.update(_product_work_key=key, _product_work=metadata)
            return parent
        if parent.get("_listing_series") and receipt.get("_listing_first") != parent["_listing_series"]:
            raise WorkLifecycleError("PROCUREMENT_SERIES_ACTIVE")
        active = parent.get("active_session")
        handoff = receipt.get("_text_account_handoff")
        retired_image = receipt.get("_retired_image_handoff") if kind == "image" else None
        image_marker = receipt.get("_confirmed_terminal_successor") if kind == "image" else None
        image_switch = (isinstance(image_marker, dict)
                        and image_marker.get("proof_kind") == "bounded_no_image"
                        and image_marker.get("conversation_mode") == "new_session")
        new_session = (isinstance(handoff, dict) and handoff.get("mode") == "unavailable_new_session") or image_switch
        session_switch = new_session or bool(active and isinstance(handoff, dict))
        rotating = kind == "image" and bool(receipt.get("_quota_exhausted"))
        if parent.get("_quota_pending") and (rotating or session_switch or retired_image):
            raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
        if active and not session_switch and not rotating and not retired_image and any(receipt.get(field) != active.get(field) for field in (
                "client_conversation_id", "provider_binding_id", "provider_account_identity")):
            raise WorkLifecycleError("PRODUCT_WORK_SESSION_RETIRED")
        if session_switch:
            old_id = (image_marker.get("previous_request_id") if image_switch
                      else handoff.get("original_request_id"))
            old_receipt = store.read_receipt(db, "image" if image_switch else "text", owner, old_id)
            retired = parent.get("retired_sessions", [])
            retired_image_review = False
            if active and not new_session and isinstance(handoff, dict) and handoff.get("mode") == "queued_unsent" and old_receipt:
                if parent.get("_listing_program"):
                    from services.listing_program import retired_image_review_origin
                    retired_image_review = retired_image_review_origin(store, db, parent, old_receipt, time.time())
                else:
                    from services.retired_image_handoff import legacy_review_context
                    retired_image_review = legacy_review_context(store, db, owner, old_receipt, parent, time.time()) is not None
            no_session_ids = set()
            if retired_image_review and parent.get("_listing_program"):
                from services.listing_program import _PROGRAM
                listing = store.runtime(db, _PROGRAM + key)
                no_session_ids = set(listing["turns"][-1].get("quota_ids", [])[1:-1])
            if (new_session and not image_switch and (type(handoff.get("expected_product_work_version")) is not int
                    or handoff["expected_product_work_version"] != parent.get("version", 1))
                    or not old_receipt or old_receipt.get("_product_work_key") != key
                    or old_receipt.get("client_conversation_id") == receipt.get("client_conversation_id")
                    or active and (any(active.get(field) != old_receipt.get(field) for field in (
                        "client_conversation_id", "provider_binding_id", "provider_account_identity"))
                        if image_switch else active.get("request_id") != old_id and not retired_image_review)
                    or not isinstance(retired, list)
                    or sum(row.get("archive_status") != "confirmed" and not (
                               row.get("archive_status") == "cursor_unavailable" and row.get("request_id") in no_session_ids)
                               for row in retired
                               if isinstance(row, dict)) >= 2
                    or any(not isinstance(row, dict) for row in retired)):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            if image_switch and not active:
                # Legacy ProductWork rows have no active_session.  The old
                # image is the switch source only if no other unretired member
                # can own a different physical Chat session.  A missing
                # active_session is not proof of a unique current session.
                def same_chat(left, right):
                    return all(left.get(field) and left[field] == right.get(field)
                               for field in ("provider_binding_id", "provider_account_identity",
                                             "client_conversation_id", "conversation_id"))

                old_members = [m for m in parent.get("members", [])
                               if m.get("kind") == "image" and m.get("owner") == owner
                               and m.get("request_id") == old_id]
                if len(old_members) != 1:
                    raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
                archived = []
                for row in retired:
                    if row.get("archive_status") != "confirmed":
                        continue
                    archived_members = [m for m in parent["members"]
                                        if m.get("request_id") == row.get("request_id")]
                    if len(archived_members) != 1:
                        continue
                    previous = archived_members[0]
                    saved = store.read_receipt(db, previous["kind"], previous["owner"], previous["request_id"])
                    if (saved and saved.get("_product_work_key") == key
                            and saved.get("client_conversation_id") == row.get("client_conversation_id")
                            and _has_physical(saved)):
                        archived.append(saved)
                for prior in parent.get("members", []):
                    if prior is old_members[0]:
                        continue
                    other = store.read_receipt(db, prior["kind"], prior["owner"], prior["request_id"])
                    if not other or other.get("_product_work_key") != key:
                        raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
                    if _live_product_claim(other, time.time()):
                        raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
                    if not _has_physical(other):
                        no_chat_result = (_saved_current_session_result(other)
                            or _saved_current_image_result(other)
                            or other.get("status") in {"failed", "error", "cancelled"}
                            and other.get("upstream_outcome") in {
                                "rejected", "failed", "not_sent", "not_submitted"}
                            and other.get("upstream_unfinished") is False
                            and (other.get("upstream_outcome") in {"rejected", "failed"}
                                 or other.get("_submission_started") is False)
                            and not _claims(other))
                        if not (_unsent(other) or no_chat_result):
                            raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
                        continue
                    if (not same_chat(other, old_receipt)
                            and not any(same_chat(other, saved) for saved in archived)):
                        raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
        if parent["state"] not in {"queued", "active"}:
            raise WorkLifecycleError("PRODUCT_WORK_NOT_ACTIVE")
        same_step = [m for m in parent["members"] if m["step_ref"] == member["step_ref"]]
        if same_step:
            while same_step:
                old = same_step[-1]
                previous = store.read_receipt(db, old["kind"], old["owner"], old["request_id"])
                if (old["kind"] == "text" and previous
                        and _cancelled_unsent_step(store, db, parent, old, previous)):
                    same_step.pop()
                    continue
                break
            if not same_step:
                raise WorkLifecycleError("PRODUCT_WORK_STEP_CONFLICT")
            old = same_step[-1]
            previous = store.read_receipt(db, old["kind"], old["owner"], old["request_id"])
            advanced_registration = bool(
                old["kind"] == kind and previous
                and _advanced_session_registration(store, db, parent, previous, receipt, member, time.time())
            )
            exhausted_handoff = False
            if (old["kind"] == kind == "text" and previous and new_session
                    and isinstance(handoff, dict)
                    and handoff.get("mode") == "unavailable_new_session"):
                from services.text_account_handoff import exhausted_prior_child
                exhausted = exhausted_prior_child(store, db, owner, handoff.get("original_request_id"), time.time())
                exhausted_handoff = bool(exhausted and exhausted["request_id"] == old["request_id"]
                    and previous.get("_supersedes_request_id") == handoff.get("original_request_id"))
            if rotating:
                from services.image_quota_successor import confirmed_history
                root = store.read_receipt(db, "image", owner, receipt["_completion_of"])
                chain = confirmed_history(store, db, root, registering=True, current=receipt) if root else None
                if (not chain or metadata != root.get("_product_work") or previous != chain[-1]
                        or (active and not current_product_session(parent, previous))):
                    raise WorkLifecycleError("PRODUCT_WORK_STEP_CONFLICT")
                if active:
                    parent["_quota_pending"] = request_id
            elif (old["kind"] != kind or not previous
                    or not advanced_registration and not exhausted_handoff
                    and not _successor(store, db, owner, previous, receipt)):
                raise WorkLifecycleError("PRODUCT_WORK_STEP_CONFLICT")
            if retired_image:
                if parent.get("_retired_image_pending") or (active and any(
                        active.get(field) != previous.get(field) for field in (
                            "client_conversation_id", "provider_binding_id", "provider_account_identity"))):
                    raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
                if not active:
                    parent["active_session"] = {"request_id": previous["id"], "product_version": parent.get("version", 1),
                        "session_epoch": 0, **{field: previous[field] for field in (
                            "client_conversation_id", "provider_binding_id", "provider_account_identity")}}
                parent["_retired_image_pending"] = request_id
        elif rotating:
            raise WorkLifecycleError("PRODUCT_WORK_STEP_CONFLICT")
    else:
        parent = {"key": key, "owner": owner, "source": source, "product_ref": metadata["product_ref"],
                  "state": "queued", "slot_held": False, "members": [], "archive_keys": [],
                  "results_saved": False, "outcome": None, "cleanup_pending": False,
                  "created_at": time.time(),
                  "admission_control": {"state": "active", "version": 0, "slot_held": False}}
        if metadata.get("fairness") is not None:
            parent["fairness"] = metadata["fairness"]
    if parent and session_switch:
        parent.setdefault("retired_sessions", []).append({
            "request_id": old_id, "client_conversation_id": old_receipt["client_conversation_id"],
            "archive_status": "pending" if old_receipt.get("conversation_id") else "cursor_unavailable",
            "created_at": time.time()})
        prior_epoch = (active.get("session_epoch") if isinstance(active, dict)
                       and type(active.get("session_epoch")) is int else 0)
        parent["active_session"] = {"request_id": request_id,
            "client_conversation_id": receipt["client_conversation_id"],
            "provider_binding_id": receipt["provider_binding_id"],
            "provider_account_identity": receipt["provider_account_identity"],
            "product_version": parent.get("version", 1),
            "session_epoch": max(len(parent["retired_sessions"]) + 1, prior_epoch + 1)}
    store.invalidate_product_tail(db, parent)
    if source == "internal:listing" and (not parent["members"] or parent.get("_listing_program")):
        from services.listing_program import register_member
        register_member(store, db, key, parent, member, receipt)
    parent["members"].append(member)
    if receipt.get("_listing_more"):
        parent["_listing_series"] = receipt["_listing_first"]
    elif receipt.get("_listing_first"):
        parent.pop("_listing_series", None)
    receipt.update(_product_work_key=key, _product_work=metadata)
    _save(store, db, parent)
    return parent


def _claims(receipt):
    if any(receipt.get(k) for k in ("_executing", "recovery_claim_id", "_recovery_claim_id", "_turn_reserved")):
        return True
    # PoolAdmission keeps the original claim ID for outcome attribution after
    # execute() exits. A terminal receipt with both explicit retirement flags
    # cannot pass its send guard (which requires status=running). An ambiguous
    # claim, or a running/queued task, still blocks regardless of wall-clock TTL.
    retired = (receipt.get("status") in {"succeeded", "success", "failed", "error", "cancelled"}
               and receipt.get("_executing") is False and receipt.get("_turn_reserved") is False)
    return bool(receipt.get("_claim_id") and not retired)


def _saved_direct_image_turn(store, parent, member, row):
    """Older direct results skipped the file-ID callback that retired the turn."""
    return (row.get("_turn_reserved") is True and row.get("_executing") is False
            and not row.get("_completion") and _saved_listing_image(store, parent, member, row))


def _saved_listing_image(store, parent, member, row):
    if (member.get("kind") != "image"
            or parent.get("source") != "internal:listing" or parent.get("state") != "active"
            or parent.get("outcome") or admission_control(parent)["state"] != "active"
            or row.get("id") != member.get("request_id") or row.get("owner_id") != member.get("owner")
            or row.get("status") != "success" or row.get("upstream_outcome") != "generated"
            or row.get("upstream_unfinished") is not False or row.get("_submission_started") is not True
            or row.get("binding_status") != "bound"
            or any(row.get(field) for field in (
                "recovery_claim_id", "_recovery_claim_id", "_recovery_paused", "_recovery_suppressed",
                "_pending_image_result_ids", "_pending_image_output", "_completion_of",
                "error", "error_code", "recovery_error_code", "recovery_phase"))
            or not all(isinstance(row.get(field), str) and row[field].strip() for field in (
                "_claim_id", "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "request_message_id", "parent_message_id"))):
        return False
    from services.image_result import saved_images_available
    from services.image_task_service import _request_hash
    try:
        stored = store.load_input(row["_input_ref"])
        mode, payload = stored["mode"], stored["payload"]
        return bool(mode in {"generate", "edit"} and mode == row.get("mode")
                    and row.get("_product_work") == payload.get("_product_work") == _metadata(parent, member["step_ref"])
                    and row.get("request_hash") == _request_hash(mode, payload)
                    and all(not payload.get(field) or payload[field] == row[field] for field in (
                        "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id"))
                    and saved_images_available(row))
    except (AttributeError, OSError, ValueError, TypeError, KeyError):
        return False


def _reviewed_original_image(store, parent, members, now):
    """A saved original and its exact later review can outlive the old sender.

    Expiry alone is insufficient. The last turn must have answered from this
    image's own cursor after that lease ended, with no competing result.
    """
    if len(members) < 2 or members[-2][0]["kind"] != "image" or members[-1][0]["kind"] != "text":
        return False
    (member, image), (tail, answer) = members[-2:]
    state = image.get("_completion")
    if (image.get("_executing") is not True or image.get("_turn_reserved") is not False
            or not isinstance(state, dict) or state.get("state") != "result_ready"
            or state.get("selected_id") != member["request_id"] or state.get("next_at") is not None
            or state.get("bound_retry") is not True or state.get("same_request_retry") is not True
            or state.get("allow_unconfirmed_retry") is not False or type(state.get("max_extra_requests")) is not int
            or state["max_extra_requests"] != 0
            or state.get("replacement_id") or state.get("prepared_input")
            or any(row.get("_completion_of") == member["request_id"] for _, row in members)
            or not _advanced_session_terminal(answer, now)
            or answer.get("request_id") != tail["request_id"] or answer.get("binding_status") != "bound"
            or answer.get("_submission_parent_message_id") != image.get("parent_message_id")
            or answer.get("request_parent_message_id") != image.get("parent_message_id")
            or not all(image.get(k) == answer.get(k) for k in (
                "conversation_id", "client_conversation_id", "provider_binding_id", "provider_account_identity"))):
        return False
    end = answer.get("_turn_end_evidence")
    if (not isinstance(end, dict) or not end.get("conversation_id")
            or end["conversation_id"] != answer.get("conversation_id")
            or not end.get("request_message_id") or end["request_message_id"] != answer.get("request_message_id")
            or not end.get("final_message_id") or end["final_message_id"] != answer.get("parent_message_id")
            or end["request_message_id"] == end["final_message_id"]):
        return False
    lease, selected, reviewed = image.get("_claim_until"), state.get("selected_at"), end.get("observed_at")
    return (all(type(t) in (float, int) and math.isfinite(t) and 0 < t <= now for t in (lease, selected, reviewed))
            and max(lease, selected) < reviewed and _saved_listing_image(store, parent, member, image))


def _no_saved_result(kind, receipt):
    """Return whether a rejected original has no result to preserve.

    Presence, rather than truthiness, is deliberate for text receipts: an empty
    saved response is still evidence that this is no longer the no-conversation
    rejection case.  Image result references likewise remain protected.
    """
    if "content" in receipt or "result" in receipt or "data" in receipt:
        return False
    if receipt.get("result_file_ids") or receipt.get("result_sediment_ids"):
        return False
    from services.task_store import pending_image_result_ids
    return not pending_image_result_ids(receipt)


def _rejected_without_conversation(kind, receipt):
    """Recognize the narrow terminal rejection that never obtained a Chat."""
    from services.conversation_binding_service import is_model_not_found_rejection
    return bool(
        kind == "text"
        and receipt.get("status") == "failed"
        and receipt.get("error_code") == "MODEL_NOT_FOUND"
        and receipt.get("upstream_outcome") == "rejected"
        and receipt.get("_submission_started") is True
        and not receipt.get("conversation_id")
        and not _claims(receipt)
        and not receipt.get("upstream_unfinished")
        and _no_saved_result(kind, receipt)
        and is_model_not_found_rejection(receipt)
    )


def release_rejected_product_slots(store, db, receipts=None, *, parents=None):
    """Return only stale no-conversation model rejections to the product queue.

    This runs inside PoolAdmission's existing claim transaction.  It changes
    only the parent allocation; original receipts, their request IDs, outcome
    evidence and retired claim IDs remain untouched for a later authorized
    successor.  `receipts` is the claim transaction's current read set so this
    check cannot miss an attached queued or UNKNOWN member.
    """
    rows = list(store.receipts(db) if receipts is None else receipts)
    # Only a model rejection can release a slot here. For each possible
    # product still examine every sibling, including conflicting extra rows.
    candidates = {r.get("_product_work_key") for kind, _, _, r in rows
                  if kind == "text" and isinstance(r, dict) and r.get("error_code") == "MODEL_NOT_FOUND"
                  and isinstance(r.get("_product_work_key"), str)}
    if not candidates:
        return 0
    attached = {}
    for kind, owner, request_id, receipt in rows:
        key = receipt.get("_product_work_key") if isinstance(receipt, dict) else None
        if isinstance(key, str) and key in candidates:
            attached.setdefault(key, []).append((kind, owner, request_id, receipt))
    released = 0
    parents = state_snapshot(store, db) if parents is None else parents
    for key, parent in parents.items():
        if (key not in candidates or not isinstance(parent, dict) or parent.get("key") != key
                or parent.get("state") != "active" or parent.get("slot_held") is not True
                or parent.get("results_saved") is not False or parent.get("outcome") is not None
                or parent.get("cleanup_pending") is not False or parent.get("archive_keys") != []):
            continue
        members = parent.get("members")
        if not isinstance(members, list) or not members:
            continue
        expected = set()
        valid_members = True
        for member in members:
            if (not isinstance(member, dict) or member.get("kind") not in {"text", "image"}
                    or not isinstance(member.get("owner"), str) or not isinstance(member.get("request_id"), str)
                    or not isinstance(member.get("step_ref"), str)):
                valid_members = False
                break
            expected.add((member["kind"], member["owner"], member["request_id"]))
        actual = {(kind, owner, request_id) for kind, owner, request_id, _ in attached.get(key, [])}
        if not valid_members or len(expected) != len(members) or actual != expected:
            continue
        receipts = []
        for kind, owner, request_id, receipt in attached[key]:
            if (not isinstance(receipt, dict) or receipt.get("_product_work_key") != key
                    or _source(receipt) != parent.get("source") or owner != parent.get("owner")
                    or not _rejected_without_conversation(kind, receipt)):
                receipts = []
                break
            receipts.append(receipt)
        if not receipts:
            continue
        parent.update(state="queued", slot_held=False)
        _save(store, db, parent)
        released += 1
    return released


def _unsent(receipt):
    return (receipt.get("status") == "queued" and receipt.get("upstream_outcome") in {None, "not_sent", "not_submitted"}
            and not any(receipt.get(k) for k in ("_submission_started", "upstream_submission_started",
                                                 "_attempt_started_at"))
            and receipt.get("_last_sent_sequence") is None
            and type(receipt.get("send_count", 0)) is int and receipt.get("send_count", 0) == 0
            and not receipt.get("upstream_unfinished")
            and receipt.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
            and not _claims(receipt))


def _completed_session_turn(receipt):
    return bool(receipt and receipt.get("status") == "succeeded"
        and receipt.get("upstream_outcome") == "completed"
        and receipt.get("_upstream_terminal") is not False
        and not receipt.get("upstream_unfinished")
        and receipt.get("_submission_started") is True
        and not _claims(receipt))


def _saved_current_session_result(receipt):
    return bool(_completed_session_turn(receipt)
                and isinstance(receipt.get("content"), str) and receipt["content"].strip())


def _retired_session_result(receipt):
    return _completed_session_turn(receipt) and "content" not in receipt


def _saved_current_image_result(receipt):
    return bool(receipt and receipt.get("status") == "success"
        and receipt.get("upstream_outcome") == "generated"
        and receipt.get("upstream_unfinished") is False
        and receipt.get("_submission_started") is True
        and receipt.get("binding_status") == "bound"
        and receipt.get("data")
        and (receipt.get("result_file_ids") or receipt.get("result_sediment_ids"))
        and not _claims(receipt))


def _failed_review_turns(store, db, parent, members, now, proof=None):
    """Only a consumed, retried-but-unsent review can retire its own old turn."""
    from services.advanced_session_successor import _idle
    from services.text_account_handoff import failed_review_resume_at, order_link, registered_new_session
    active = parent.get("active_session")
    if (not isinstance(active, dict) or not members
            or admission_control(parent)["state"] != "active"
            or active.get("product_version") != parent.get("version", 1)):
        return set()
    member, child = members[-1]
    resumed_at = failed_review_resume_at(child, now)
    if (resumed_at is None or member["kind"] != "text"
            or member["request_id"] != active.get("request_id")
            or child.get("request_id") != member["request_id"]
            or member["step_ref"] != child["_product_work"]["step_ref"]
            or child.get("conversation_id") or child.get("parent_message_id")
            or child.get("manual_result")
            or child["_text_account_handoff"].get("expected_product_work_version") != active["product_version"]):
        return set()
    if proof is not None:
        if proof != {"request_id": child["request_id"], "resumed_at": resumed_at}:
            return set()
    elif not (parent.get("state") in {"closing", "failed"}
              and parent.get("outcome") == "failed" and parent.get("results_saved") is True):
        return set()
    old_id = child.get("_supersedes_request_id")
    old = next((r for m, r in members if m["kind"] == "text" and m["request_id"] == old_id
                and m["step_ref"] == "direct-listing.content.main-image-review:" + m["request_id"]), None)
    if (not old or old.get("request_id") != old_id or not _idle(old, now)
            or old.get("upstream_unfinished")
            or old.get("manual_result") or not old.get("conversation_id") or not old.get("parent_message_id")
            or old.get("provider_account_identity") != child.get("provider_account_identity")
            or not order_link(old, child)
            or not registered_new_session(store, db, parent["owner"], old_id, child, now, closing_review=True)
            or any(_claims(r) or r.get("_recovery_paused") or r.get("_send_hold") for _, r in members)
            or any(r.get("archive_claim") or (r.get("request_id") != old_id
                   and r.get("archive_status") != "confirmed") for r in parent["retired_sessions"])):
        return set()
    if proof is not None:
        # Use the registration identity/hash checks without demanding working
        # model capacity for a close that cannot send.
        from services.text_account_handoff import validate
        from services.conversation_binding_service import ConversationBindingError
        try:
            validate(store, db, parent["owner"], child, now, require_target_current=False,
                     closing_review=True)
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
            return set()
    return {old_id, child["request_id"]}


def _missing_copy_attributes(child, attributes, old):
    """The same reviewed answers must bind both a correction and a failed close."""
    from services.text_account_handoff import FIELD, UNAVAILABLE_SESSION_MODE
    from services.text_task_service import TextTaskService

    if (not _saved_current_session_result(child) or not _saved_current_session_result(attributes)
            or not isinstance(attributes.get("_product_work"), dict)
            or not str(attributes["_product_work"].get("step_ref")).startswith("direct-listing.content.attributes:")
            or TextTaskService._stale_copy_cursor(attributes)
            or any(row.get(k) for row in (attributes, child) for k in (
                "manual_result", "_recovery_paused", "_send_hold"))):
        return None
    marker = child.get(FIELD)
    if not isinstance(marker, dict) or marker.get("mode") != UNAVAILABLE_SESSION_MODE:
        return None
    if (not old or type(attributes.get("_sequence")) is not int or type(old.get("_sequence")) is not int
            or attributes["_sequence"] >= old["_sequence"]
            or not all(old.get(k) and old[k] == attributes.get(k) for k in (
                "conversation_id", "provider_account_identity", "provider_binding_id", "client_conversation_id"))
            or not isinstance(marker.get("context_refs"), list)
            or any(not isinstance(ref, dict) or ref.get("request_id") == attributes["request_id"]
                   for ref in marker["context_refs"])):
        return None
    return {"request_id": child["request_id"],
            "result_sha256": hashlib.sha256(child["content"].encode()).hexdigest(),
            "attributes_request_id": attributes["request_id"],
            "attributes_result_sha256": hashlib.sha256(attributes["content"].encode()).hexdigest()}


def _failed_copy_turns(store, db, parent, members, now, proof):
    """Bind the listing decision to both saved answers. An unseen late answer cannot match."""
    from services.conversation_binding_service import ConversationBindingError
    from services.text_account_handoff import (FIELD, exhausted_listing_handoff_failure,
                                               saved_copy_redo_budget, validate)

    by_id = {m["request_id"]: r for m, r in members if m["kind"] == "text"}
    child = by_id.get((parent.get("active_session") or {}).get("request_id"))
    attributes_id = proof.get("attributes_request_id")
    attributes = by_id.get(attributes_id) if isinstance(attributes_id, str) else None
    marker = (child or {}).get(FIELD)
    old = by_id.get(marker.get("original_request_id")) if isinstance(marker, dict) else None
    if (proof != _missing_copy_attributes(child, attributes, old)
            or any(row.get("archive_status") != "confirmed" for row in parent.get("retired_sessions", []))):
        return ()
    if not parent.get("outcome"):
        try:
            validate(store, db, parent["owner"], child, now, require_target_current=False)
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
            return ()
    budget = saved_copy_redo_budget(store, db, parent, child, now)
    if budget.get("redo_sends", budget.get("redo_sends_upper_bound")) != 2:
        return ()
    return exhausted_listing_handoff_failure(store, db, parent, now, rejected_copy=child)


def _retired_session_claim(store, db, parent, old, child, now):
    """A saved, registered successor can outlive the old sender's claim ID.

    Keep the UNKNOWN receipt and its audit identity. Ordinary claims, other
    readers and an expired lease without a finished lookup still block.
    """
    if not _claims(old):
        return False
    from services.text_account_handoff import registered_new_session
    marker = child.get("_text_account_handoff")
    ended, expiry = old.get("_attempt_finished_at"), old.get("_claim_until")
    if (old.get("status") != "unknown" or not old.get("_claim_id") or old.get("manual_result")
            or type(ended) not in (int, float) or type(expiry) not in (int, float) or not 0 < expiry <= ended <= now
            or admission_control(parent)["state"] != "active" or not isinstance(marker, dict)
            or not _saved_current_session_result(child) or child.get("_supersedes_request_id") != old.get("request_id")
            or marker.get("child_request_id") != child.get("request_id")
            or marker.get("expected_product_work_version") != parent.get("version", 1)
            or marker.get("child_client_conversation_id") != child.get("client_conversation_id")
            or child.get("_source") != parent.get("source") or not old.get("provider_account_identity")
            or child.get("provider_account_identity") != old["provider_account_identity"]
            or not registered_new_session(store, db, parent["owner"], old["request_id"], child, now)):
        return True
    row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                     (parent["owner"], old["request_id"])).fetchone()
    return not row or row[0] != marker.get("original_input_hash")


def _retired_session_waivers(store, db, parent, members, now, outcome=None):
    """Resolve only old UNKNOWN turns with a confirmed archive and saved tail."""
    retired = parent.get("retired_sessions", [])
    active = parent.get("active_session")
    if not isinstance(active, dict) or not isinstance(retired, list) or not retired:
        return set()
    if outcome == "failed" and parent.get("results_saved") is True:
        failed_review = _failed_review_turns(store, db, parent, members, now)
        if failed_review:
            return failed_review
    by_id = {row.get("request_id"): row for member, row in members if member.get("kind") == "text"}
    current = by_id.get(active.get("request_id"))
    from services.text_account_handoff import exhausted_listing_handoff_failure
    failed_chain = (exhausted_listing_handoff_failure(store, db, parent, now)
                    if outcome == "failed" else None)
    if (not current or current.get("client_conversation_id") != active.get("client_conversation_id")
            or current.get("provider_binding_id") != active.get("provider_binding_id")
            or current.get("provider_account_identity") != active.get("provider_account_identity")
            or not (_saved_current_session_result(current) or failed_chain
                    and current.get("request_id") == failed_chain[-1])):
        return set()
    waived = set()
    for row in retired:
        if not isinstance(row, dict):
            return set()
        old_id = row.get("request_id")
        old = by_id.get(old_id)
        # A bounded failed handoff can have been submitted without ever
        # receiving a physical Chat cursor.  There is no conversation to
        # archive in that case; every physical retired session still needs a
        # confirmed archive readback.
        no_physical_failed_turn = bool(failed_chain and old_id in failed_chain[:-1]
            and old and not old.get("conversation_id") and not old.get("parent_message_id")
            and not _claims(old))
        if (row.get("archive_status") != "confirmed"
                and not (row.get("archive_status") == "cursor_unavailable"
                         and no_physical_failed_turn)):
            return set()
        children = [child for child in by_id.values() if child.get("_supersedes_request_id") == old_id
                    and isinstance(child.get("_text_account_handoff"), dict)]
        if (not old or len(children) != 1 or old.get("_product_work_key") != parent["key"]
                or _retired_session_claim(store, db, parent, old, children[0], now)):
            return set()
        child = children[0]
        marker = child["_text_account_handoff"]
        if marker.get("mode") not in (None, "terminal_non_text_recognition", "unavailable_new_session"):
            return set()
        saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                           (parent["owner"], old_id)).fetchone()
        if (not saved or marker.get("original_input_hash") != saved[0]
                or marker.get("original_request_id") != old_id
                or marker.get("child_request_id") != child.get("request_id")
                or marker.get("mode") == "unavailable_new_session"
                   and marker.get("expected_product_work_version") != parent.get("version", 1)
                or old.get("client_conversation_id") != row.get("client_conversation_id")
                or child.get("client_conversation_id") != marker.get("child_client_conversation_id")
                or child.get("_product_work_key") != parent["key"]
                or child.get("_product_work", {}).get("product_ref") != parent.get("product_ref")
                or child.get("_source") != parent.get("source")):
            return set()
        if marker.get("mode") == "unavailable_new_session":
            if "_gallery_recognition" in old:
                from services.text_account_handoff import gallery_history
                chain = gallery_history(store, db, parent, old, child, now)
                if not chain or not (_saved_current_session_result(current)
                                     or failed_chain and failed_chain[0] == old_id):
                    return set()
                waived.update(r["request_id"] for r in chain[1:])
            waived.add(old_id)
            from services.text_account_handoff import exhausted_prior_child
            exhausted = exhausted_prior_child(store, db, parent["owner"], old_id, now,
                                               historical=True)
            if (exhausted and exhausted.get("request_id") in by_id
                    and exhausted.get("_product_work_key") == parent["key"]
                    and exhausted.get("_product_work") == child.get("_product_work")
                    and child.get("_product_work") == old.get("_product_work")):
                waived.add(exhausted["request_id"])
            if failed_chain and old_id in failed_chain[:-1] and all(
                    request_id in by_id for request_id in failed_chain):
                waived.update(failed_chain)
    return waived


def _unresolved(receipt, members):
    # Correction proof is shared with existing lifecycle, but never overrides
    # an ordinary execution or recovery lease or a paused unresolved branch.
    if _claims(receipt):
        return True
    if (receipt.get("status") in {"failed", "error"}
            and receipt.get("upstream_outcome") not in {"failed", "completed", "not_sent", "not_submitted", "unknown"}
            and receipt.get("_upstream_terminal") is not True):
        return True
    unknown = (receipt.get("status") == "unknown" or receipt.get("upstream_outcome") == "unknown"
               or receipt.get("upstream_unfinished") or receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN")
    if unknown and (receipt.get("_recovery_paused") or receipt.get("_recovery_suppressed")):
        return True
    if unknown and receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN" and not (
            receipt.get("upstream_outcome") == "unknown" or receipt.get("status") == "unknown" or receipt.get("upstream_unfinished")):
        return True
    return _blocked(receipt, members=members)


def _failed_reconciled_no_final_waivers(store, db, parent, members, now, *, registration=False):
    """Keep one saved recognition and close its two exhausted sent retries as failed."""
    return _recognition_pair(store, db, parent, members, now, registration=registration)


def _recognition_pair(store, db, parent, members, now, *, registration=False, retained_history=False,
                      withdrawn=False):
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService

    if parent.get("source") != "internal:listing":
        return set()
    step_prefix = "direct-listing.accessory.recognition:"
    by_id = {member["request_id"]: (member, receipt) for member, receipt in members
             if member["kind"] == "text"}

    def stopped(receipt):
        timeline = receipt.get("_execution_timeline")
        stages = [item.get("stage") for item in timeline] if isinstance(timeline, list) and all(
            isinstance(item, dict) for item in timeline) else []
        finished = stages.count("task_finished") == 1
        if withdrawn and "task_finished" not in stages:
            # execute() retires the sender before best-effort outcome logging.
            # Only the withdrawn-C path can use B's two persisted local stops.
            # The original result remains unknown and must pass the live guard.
            wait, attempt = receipt.get("_execution_wait_ended_at"), receipt.get("_attempt_finished_at")
            finished = (receipt.get("_executing") is False and receipt.get("_turn_reserved") is False
                        and receipt.get("_claim_id") is None and receipt.get("_claim_until") is None
                        and receipt.get("recovery_reason") == "REQUEST_RESULT_NOT_FOUND"
                        and type(wait) in (int, float) and type(attempt) in (int, float)
                        and 0 < wait <= attempt <= now)
        sent = (finished and receipt.get("upstream_unfinished") is not True
            and receipt.get("_submission_started") is True
            and receipt.get("_expected_sends") == 1
            and receipt.get("_last_sent_sequence") is not None
            and receipt.get("send_count") in (None, 1)
            and all(stages.count(stage) == 1 for stage in (
                "send_call_started", "response_headers_received", "first_output"))
            and not _claims(receipt))
        if retained_history and receipt.get("status") == "succeeded":
            from services.text_account_handoff import _recovered_review_final
            ended = receipt.get("_attempt_finished_at")
            return bool(sent and not receipt.get("upstream_unfinished") and not receipt.get("_public_session_ref")
                and type(receipt.get("_last_sent_sequence")) is int and receipt["_last_sent_sequence"] == 0
                and type(receipt.get("send_count")) is int and receipt["send_count"] == 1
                and type(receipt.get("_execution_wait_ended_at")) in (int, float)
                and 0 < receipt["_execution_wait_ended_at"] <= now
                and receipt.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
                and type(ended) in (int, float) and 0 < ended <= now
                and type(receipt.get("recovery_no_result_reads")) is int and receipt["recovery_no_result_reads"] >= 3
                and type(receipt.get("recovery_attempt")) is int and receipt["recovery_attempt"] > 0
                and not receipt.get("error_code") and not receipt.get("recovery_reason")
                and not any(key in receipt for key in ("result", "data"))
                and _recovered_review_final(receipt))
        return bool(sent and receipt.get("status") == "failed"
            and receipt.get("error_code") == "RESULT_UNRECOVERABLE"
            and receipt.get("upstream_outcome") == "unknown"
            and receipt.get("_upstream_terminal") is not True
            and not any(key in receipt for key in ("content", "result", "data"))
            and TextTaskService._no_final_successor_source(receipt, now))

    if withdrawn:
        # This is not a sent successor pair. Only the registered gallery
        # caller supplies this ordered, identity-checked A/B/C/G group.
        from services.task_store import send_hold_control
        (_, first), (_, second), (member, third), _ = members
        hold_at = third.get("_send_hold_updated_at")
        anchor = first.get("parent_message_id")
        ended = second.get("_execution_wait_ended_at")
        if (send_hold_control(third) != {"state": "held", "version": 1}
                or type(hold_at) not in (int, float) or not 0 < hold_at <= now
                or third.get("_submission_parent_message_id") is not None
                or type(ended) not in (int, float) or not 0 < ended <= now
                or type(second.get("_last_sent_sequence")) is not int or second["_last_sent_sequence"] != 0
                or third.get("_reconciled_queued_successor") or third.get("_reconciled_attempt_step")
                or third.get("parent_message_id") != anchor or third.get("request_parent_message_id") != anchor
                or first.get("_supersedes_request_id") or not _saved_current_session_result(first)
                or first.get("_expected_sends") != 1 or first.get("_last_sent_sequence") is None
                or first.get("send_count") not in (None, 1)
                or second.get("_supersedes_request_id") or not stopped(second)
                or second.get("parent_message_id") != anchor or second.get("_submission_parent_message_id") not in (None, anchor)
                or second.get("recovery_next_at") is not None or second.get("_public_session_ref")
                or second.get("model") != third.get("model") or not second.get("model")
                or not TextTaskService._strict_successor_sequence(first, second)
                or not TextTaskService._strict_successor_sequence(second, third)):
            return set()
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                         (parent["owner"], second["request_id"])).fetchone()
        try:
            body = store.load_input(second["_input_ref"])
            other = store.load_input(third["_input_ref"])
            if (row and isinstance(body, dict) and isinstance(other, dict)
                    and _cancelled_unsent_step(store, db, parent, member, third, allow_historical=False, body=other)
                    and hold_at <= third[_CANCELLED_UNSENT_STEP]["cancelled_at"] <= now
                    and TextTaskService._submission_identity(parent["owner"], body) == (second["request_id"], row[0])
                    and body.get("parent_message_id") == anchor and body.get("model") == second["model"]
                    and TextTaskService._same_recognition_inputs(store, db, parent["owner"], third, second, other, body)):
                return {second["request_id"]}
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError) as exc:
            if registration and isinstance(exc, OSError):
                raise ConversationBindingError("input read unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from None
        return set()

    waived = set()
    for member, child in members:
        if (member["kind"] != "text"
                or member.get("step_ref") != step_prefix + str(member.get("request_id"))
                or child.get(TextTaskService._RECONCILED_QUEUED_SUCCESSOR) is not True
                or child.get(TextTaskService._RECONCILED_ATTEMPT_STEP) is not True
                or child.get("_supersedes_no_final") is not True
                or child.get("_supersedes_incomplete") is True
                or not stopped(child)):
            continue
        original_id = child.get("_supersedes_request_id")
        original_pair = by_id.get(original_id)
        if not original_pair:
            continue
        original_member, original = original_pair
        late_original = retained_history and original.get("status") == "succeeded"
        if (not stopped(original) or original.get("_supersedes_request_id")
                or original_member.get("step_ref") != step_prefix + original_id
                or not _same_conversation(original, child)
                or not TextTaskService._strict_successor_sequence(original, child)
                or not late_original and not TextTaskService._supersede_order_link(original, child)):
            continue
        earlier = [(prior_member, prior) for prior_member, prior in members
                   if prior_member["kind"] == "text"
                   and prior_member.get("step_ref") == step_prefix + str(prior_member.get("request_id"))
                   and prior_member["request_id"] not in {original_id, child["request_id"]}
                   and prior.get("client_conversation_id") == original.get("client_conversation_id")
                   and _same_conversation(prior, original)
                   and type(prior.get("_sequence")) is int
                   and prior["_sequence"] < original.get("_sequence", 0)]
        if len(earlier) != 1:
            continue
        first_member, first = earlier[0]
        if (not _saved_current_session_result(first)
                or first.get("_supersedes_request_id")
                or first.get("_expected_sends") != 1
                or first.get("_last_sent_sequence") is None
                or first.get("send_count") not in (None, 1)):
            continue
        root_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                              (parent["owner"], original_id)).fetchone()
        # Every valid listing successor is attached to this exact ProductWork
        # by ensure_product_work. Reuse its already-validated members instead
        # of scanning all receipts for this owner at each close/readback.
        children = [row["request_id"] for _, row in members if row.get("_supersedes_request_id") == original_id
                    or row.get("_codex_fallback_of") == original_id]
        grandchildren = any(row.get("_supersedes_request_id") == child["request_id"]
                            or row.get("_codex_fallback_of") == child["request_id"]
                            for _, row in members)
        if (not root_row or children != [child["request_id"]] or grandchildren
                or child.get("_supersedes_input_hash") != root_row[0]
                or not isinstance(first.get("_product_work"), dict)
                or first["_product_work"].get("product_ref") != parent.get("product_ref")
                or first["_product_work"].get("step_ref") != first_member["step_ref"]):
            continue
        try:
            root_body = store.load_input(original["_input_ref"])
            if late_original:
                # Recovery replaces B's result cursor. Its frozen input still names A.
                if (not isinstance(root_body, dict) or root_body.get("parent_message_id") != first["parent_message_id"]
                        or original.get("_submission_parent_message_id") not in (None, first["parent_message_id"])
                        or child.get("_supersedes_request_message_id") != original["request_message_id"]):
                    continue
                TextTaskService._validate_reconciled_queued_inputs(
                    store, db, parent["owner"], child, original, root_row[0], root_body)
            else:
                TextTaskService._validate_reconciled_queued_successor(
                    store, db, parent["owner"], child, original, root_row[0], root_body, now,
                    propagate_input_io=registration)
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError) as exc:
            if registration and isinstance(exc, OSError):
                raise ConversationBindingError("input read unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from None
            continue
        waived.update((original_id, child["request_id"]))
    return waived


def gallery_recognition_chain(store, db, owner, gallery, now, *, receipts=None, acknowledge=False, registration=False):
    """One adopted first answer, its stopped pair and the original, distinct review."""
    return _gallery_evidence(store, db, owner, gallery, now, receipts=receipts,
                             acknowledge=acknowledge, registration=registration)


def _gallery_evidence(store, db, owner, gallery, now, *, receipts=None, acknowledge=False, registration=False,
                      retained=None, retired=False, gallery_read=False):
    """The private retained-input read shares evidence, never admission or acknowledgement."""
    from services.pool_admission import unfinished
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService
    proof = gallery.get("_gallery_recognition")
    key = gallery.get("_product_work_key")
    parent = store.runtime(db, key) if isinstance(key, str) else None
    if (not isinstance(proof, dict) or not isinstance(parent, dict) or parent.get("owner") != owner
            or not isinstance(parent.get("members"), list) or parent.get("key") != key
            or parent.get("source") != "internal:listing" or gallery.get("_supersedes_request_id")
            or gallery.get("_completion_of") or gallery.get("_retry_unsent_of")):
        return
    # A verified original response can exist despite a local pre-send
    # refusal. Never invent a sender or advance a send sequence to close it.
    recovered = (gallery.get("status") == "succeeded" and gallery.get("_submission_started") is False
                 and gallery.get("_upstream_terminal") is True and gallery.get("upstream_outcome") == "completed"
                 and not _claims(gallery) and not gallery.get("upstream_unfinished")
                 and gallery.get("_submission_parent_message_id") is None
                 and gallery.get("_last_sent_sequence") is None and not gallery.get("send_count")
                 and gallery.get("_turn_end_evidence")
                 and not TextTaskService._safe_recovery_result(gallery, gallery)[1])
    saved = recovered or _saved_current_session_result(gallery)
    # A lost registration acknowledgement during a submitted wait grants
    # neither another send nor an exemption for completion or scheduling.
    sent_ack = acknowledge and gallery.get("_submission_started") is True
    if retained is not None:
        if (gallery.get("error_code") != "CHAT_SUPERSEDE_CURSOR_CHANGED"
                or not TextTaskService._public_not_submitted(gallery, gallery_read=gallery_read)
                or type(gallery.get("_expected_sends")) is not int or gallery["_expected_sends"] != 1
                or gallery.get("_advanced_session") or gallery.get("_attempt_started_at") is not None):
            return
    if not saved and not sent_ack:
        # Historical checks must survive the final archive readback. Live
        # registration and retained-input reads never set retired.
        closing = (retired and parent.get("results_saved") is True and parent.get("outcome") in {"completed", "failed"}
                   and (parent.get("state") == "closing" or parent.get("state") == parent["outcome"]
                        and parent.get("slot_held") is False and parent.get("cleanup_pending") is False))
        if ((not closing and parent.get("state") not in {"queued", "active"})
                or admission_control(parent)["state"] != "active"
                or (retained is None and gallery.get("status") not in {"queued", "running"})
                or gallery.get("_submission_started") is not False
                or gallery.get("_last_sent_sequence") is not None or gallery.get("send_count", 0) != 0
                or any(gallery.get(k) for k in ("content", "result", "data", "upstream_submission_started",
                                                "recovery_claim_id", "_recovery_claim_id", "recovery_lease_until"))
                or gallery.get("status") == "queued" and not _unsent(gallery)):
            return
    first_id, third_id, review_id = proof.get("accepted_request_id"), proof.get("original_request_id"), gallery.get("request_id")
    if not all(isinstance(rid, str) and rid for rid in (first_id, third_id, review_id)):
        return
    third = store.read_receipt(db, "text", owner, third_id) or {}
    second_id = third.get("_supersedes_request_id")
    recognition = "direct-listing.accessory.recognition:"
    withdrawn = third.get("status") == "cancelled"
    if withdrawn:
        prior = [m.get("request_id") for m in parent["members"]
                 if isinstance(m, dict) and str(m.get("step_ref")).startswith(recognition)
                 and m.get("request_id") not in (first_id, third_id)]
        if retained is not None or len(prior) != 1 or second_id is not None:
            return
        second_id = prior[0]
    ids = (first_id, second_id, third_id, review_id)
    if not isinstance(second_id, str) or not second_id or len(set(ids)) != 4:
        return
    first = store.read_receipt(db, "text", owner, first_id) or {}
    second = store.read_receipt(db, "text", owner, second_id) or {}
    chain = first, second, third
    if any(isinstance(m, dict) and str(m.get("step_ref")).startswith(recognition)
           and m.get("request_id") not in (first_id, second_id, third_id) for m in parent["members"]):
        return
    members = []
    for rid, r in zip(ids, (*chain, gallery)):
        step = ("direct-listing.gallery.review:" if r is gallery else recognition) + rid
        member = {"owner": owner, "request_id": rid, "step_ref": step, "kind": "text"}
        if (parent["members"].count(member) != 1 or r.get("request_id") != rid or r.get("_product_work_key") != key
                or r.get("_product_work") != _metadata(parent, step) or r.get("_source") != "internal:listing"
                or r.get("_route", "chat") != "chat" or r.get("_operation", "text") != "text"
                or r.get("_send_hold") and not (r is third and withdrawn)
                or any(r.get(k) for k in ("_recovery_paused", "_recovery_suppressed", "_forward_protocol",
                                          "_completion", "_completion_of", "_work_key", "_manual_result", "manual_result"))
                or any(not r.get(k) or r[k] != gallery.get(k) for k in ("provider_binding_id", "provider_account_identity",
                                                                          "client_conversation_id", "conversation_id"))
                or not isinstance(r.get("request_message_id"), str) or not r["request_message_id"]):
            return
        members.append((member, r))
    # Only a live recovery read is retryable here. Missing or inconsistent
    # evidence cannot authorize reconciliation, cancellation or a new send.
    if registration and any(type(until) in (int, float) and math.isfinite(until) and until > now
                            for r in chain for until in (r.get("recovery_lease_until"), r.get("_recovery_claim_until"))):
        raise ConversationBindingError("recognition read in progress", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
    anchor = first.get("parent_message_id")
    # A late B alone can come from a branch missing C. Only an independently
    # recovered C on the exact B edge can vouch for this read-only history.
    history = retained is not None and third.get("status") == "succeeded"
    if history:
        finals = [r.get("parent_message_id") for r in (second, third) if r.get("status") == "succeeded"]
        if (third.get("request_parent_message_id") != second["request_message_id"]
                or not all(isinstance(value, str) and value for value in finals)
                or len(set(finals)) != len(finals) or anchor in finals
                or any(r["request_message_id"] in finals for r in (*chain, gallery))):
            return
    if (not isinstance(anchor, str) or not anchor.strip() or second.get("request_parent_message_id") != anchor
            or not withdrawn and (third.get("_submission_parent_message_id") != anchor
                                  or not isinstance(third.get("request_parent_message_id"), str)
                                  or not third["request_parent_message_id"].strip()
                                  or third["request_parent_message_id"] == anchor)
            or not TextTaskService._strict_successor_sequence(third, gallery)
            or len({r["request_message_id"] for r in (*chain, gallery)}) != 4
            or _recognition_pair(store, db, parent, members, now, registration=registration,
                                 retained_history=history, withdrawn=withdrawn) != (
                                     {second_id} if withdrawn else {second_id, third_id})
            or not isinstance(first.get("content"), str)
            or hashlib.sha256(first["content"].encode()).hexdigest() != proof.get("accepted_content_sha256")):
        return
    if any(_advanced_session_original_live(item, now) for item in chain):
        return
    if recovered:
        if gallery.get("request_parent_message_id") != anchor or gallery.get("parent_message_id") == anchor:
            return
    elif saved or sent_ack:
        if (gallery.get("_last_sent_sequence") is None or not gallery.get("request_parent_message_id")
                or not gallery.get("_submission_parent_message_id") or gallery["_submission_parent_message_id"] == anchor):
            return
    elif gallery.get("parent_message_id") != anchor:
        return
    try:
        if retained is not None:
            from services.advanced_session_successor import retained_context_input
            request_id, digest, original = retained
            # First check: only the frozen answer. Second: both prepared cursors must name C itself.
            prepared = gallery.get("_submission_parent_message_id"), gallery.get("request_parent_message_id")
            tail = third["request_message_id"]
            source = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, first_id)).fetchone()
            if (prepared not in ((None, anchor), (tail, tail)) or tail == anchor
                    or not isinstance(original, dict) or not gallery.get("model")
                    or original.get("model") != gallery["model"]
                    or not TextTaskService._workbench_input_at_parent(owner, request_id, digest, gallery, original, anchor)):
                return
            first_input = store.load_input(first["_input_ref"])
            if (not source or not isinstance(first_input, dict)
                    or not retained_context_input(owner, first_id, source[0], first, first_input)):
                return
        else:
            original = store.load_input(gallery["_input_ref"])
            stored = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, review_id)).fetchone()
            if (not stored or not isinstance(original, dict)
                    or TextTaskService._submission_identity(owner, original) != (review_id, stored[0])):
                return
        if (original.get("product_work") != gallery["_product_work"] or original.get("parent_message_id") != anchor
                or any(original.get(k) != gallery[k] for k in ("provider_binding_id", "provider_account_identity",
                                                               "client_conversation_id", "conversation_id"))):
            return
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError) as exc:
        if registration and isinstance(exc, OSError):
            raise ConversationBindingError("input read unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from None
        return
    if not saved and not sent_ack:
        if receipts is None:
            receipts = store.successor_conflict_receipts(db, owner, third_id, gallery, ())
        for kind, who, rid, other in receipts:
            if kind == "text" and who == owner and rid in ids:
                continue
            if (_same_conversation(other, gallery) and (unfinished(kind, other) or _claims(other))
                    or who == owner and (other.get("_supersedes_request_id") in (third_id, second_id)
                                         or other.get("_codex_fallback_of") in (third_id, second_id))):
                return
    return chain


def _completed_gallery_waivers(store, db, parent, members, now):
    waived = set()
    for member, r in members:
        if member["kind"] == "text" and r.get("_gallery_recognition") and r.get("status") == "succeeded":
            chain = gallery_recognition_chain(store, db, parent["owner"], r, now)
            if chain:
                waived.update(t["request_id"] for t in chain[1:] if t.get("status") != "cancelled")
    return waived


def _manual_followup_waivers(store, db, parent, members):
    """Retire only an UNKNOWN root whose adopted cursor has a strict saved tail.

    The original receipt remains UNKNOWN and is never rewritten.  This is a
    product-close exception, analogous to the existing owned-successor
    exceptions: it requires a stored, identity-checked manual cursor and one
    later successful text/image chain whose immutable inputs name that cursor.
    """
    from services.text_task_service import TextTaskService
    waived = set()
    for member, original in members:
        if member.get("kind") != "text" or original.get("_product_work_key") != parent.get("key"):
            continue
        manual = TextTaskService._manual_result(original)
        if not manual or original.get("upstream_outcome") != "unknown" or _claims(original):
            continue
        later = []
        conflicting_tail = False
        for tail_member, tail in members:
            if tail.get("_product_work_key") != parent.get("key") or tail_member.get("request_id") == member.get("request_id"):
                continue
            if (tail.get("provider_account_identity") != manual.get("provider_account_identity")
                    or tail.get("conversation_id") != manual.get("conversation_id")
                    or type(tail.get("_sequence")) is not int or tail["_sequence"] <= original.get("_sequence", 0)):
                continue
            # Logical client/binding aliases cannot make a same physical
            # conversation tail disappear into the manual-only path.
            if any(tail.get(key) != manual.get(key) for key in (
                    "provider_binding_id", "client_conversation_id")):
                conflicting_tail = True
                break
            later.append((tail["_sequence"], tail_member, tail))
        later.sort(key=lambda item: item[0])
        if conflicting_tail or any(left[0] == right[0] for left, right in zip(later, later[1:])):
            continue
        if not later:
            # The explicit manual final is itself the adopted terminal cursor.
            # Archive revalidates that exact current head; do not force an
            # otherwise pointless generated successor merely to close work.
            waived.add(original.get("request_id"))
            continue
        cursor = manual["parent_message_id"]
        valid = True
        for _sequence, tail_member, tail in later:
            kind = tail_member.get("kind")
            text_ok = (kind == "text" and tail.get("status") == "succeeded"
                       and tail.get("upstream_outcome") == "completed"
                       and isinstance(tail.get("content"), str) and tail["content"].strip())
            image_ok = (kind == "image" and tail.get("status") == "success"
                        and tail.get("upstream_outcome") == "generated" and tail.get("binding_status") == "bound"
                        and isinstance(tail.get("data"), list) and bool(tail["data"]))
            if (not (text_ok or image_ok) or _claims(tail) or tail.get("_executing") is True
                    or tail.get("upstream_unfinished") is True or not isinstance(tail.get("parent_message_id"), str)
                    or not tail["parent_message_id"]):
                valid = False
                break
            try:
                stored = store.load_input(tail["_input_ref"])
                payload = stored["payload"] if kind == "image" else stored
            except (OSError, ValueError, TypeError, KeyError):
                valid = False
                break
            if (payload.get("parent_message_id") != cursor
                    or any(payload.get(key) != manual.get(key) for key in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))):
                valid = False
                break
            cursor = tail["parent_message_id"]
        if valid:
            waived.add(original.get("request_id"))
    return waived


def _missing_node_chain(store, db, parent, receipt, members, now):
    """Return the one terminal R/P/C/A4 chain which can retire R and P.

    The text service owns the immutable request/input/hash proof.  Product
    lifecycle adds only the live terminal-result and ownership constraints
    needed before an UNKNOWN historical root can stop blocking close/archive.
    """
    from services.text_task_service import TextTaskService

    if (receipt.get("status") != "succeeded"
            or receipt.get("upstream_outcome") != "completed"
            or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
            or not TextTaskService._missing_node_model_rejection_retry_consumed(
                store, db, parent["owner"], receipt)):
        return None
    parent_id = receipt.get("_supersedes_request_id")
    rejected = store.read_receipt(db, "text", parent["owner"], parent_id)
    original_id = rejected.get("_supersedes_request_id") if rejected else None
    original = store.read_receipt(db, "text", parent["owner"], original_id) if isinstance(original_id, str) else None
    image_id = receipt.get(TextTaskService.MISSING_NODE_RETRY_FIELD)
    image = store.read_receipt(db, "image", parent["owner"], image_id) if isinstance(image_id, str) else None
    if not (original and rejected and image
            and TextTaskService._rejected_missing_node_successor_source(
                store, db, parent["owner"], rejected, now)):
        return None
    chain = (original, rejected, receipt, image)
    keys = ("_product_work_key", "provider_binding_id", "provider_account_identity",
            "client_conversation_id", "conversation_id")
    if any(any(item.get(key) != original.get(key) or not item.get(key) for key in keys) for item in chain):
        return None
    if any(item.get("_product_work_key") != parent["key"] for item in chain):
        return None
    if (image.get("status") != "success" or image.get("upstream_outcome") != "generated"
            or image.get("upstream_unfinished") is not False or image.get("binding_status") != "bound"
            or not isinstance(image.get("data"), list) or not image["data"]
            or not isinstance(image.get("parent_message_id"), str) or not image["parent_message_id"]
            or image.get("_missing_node_retry_request_parent_message_id") != receipt.get("parent_message_id")):
        return None
    # Do not turn this narrow exception into a generic cleanup of paused,
    # claimed, completion-owned, or later-mutated historical work.
    controls = ("_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of")
    # R/P are only retired through the immutable successor proof.  Preserve
    # their existing no-claim constraint; only successful result receipts may
    # retain the normal attribution claim after execution has ended.
    if original.get("_claim_id") or rejected.get("_claim_id"):
        return None
    # Terminal receipts deliberately retain their old admission claim for
    # attribution.  `_claims` recognizes that retired claim while retaining
    # the block for executing, reserved, or otherwise ambiguous turns.
    if any(_claims(item) or any(item.get(key) for key in controls) for item in chain):
        return None
    sequence = [item.get("_sequence") for item in chain]
    if not all(type(value) is int and value > 0 for value in sequence) or not sequence[0] < sequence[1] < sequence[3] < sequence[2]:
        return None
    member_ids = {(member["kind"], row.get("request_id") or row.get("id")) for member, row in members}
    expected_ids = {("text", original_id), ("text", parent_id),
                    ("text", receipt.get("request_id")), ("image", image_id)}
    if not expected_ids <= member_ids:
        return None
    # C is intentionally newer than A4 because A4 was queued first.  Keep
    # earlier members as historical work; then accept only a linear later text
    # chain whose immutable inputs start at A4's resulting cursor.  This
    # preserves the original R/P/C/A4 proof but archives the actual latest
    # safe cursor.  A parallel, unproved, or non-text later member remains an
    # ambiguity rather than a reason to retire an UNKNOWN root.
    later = []
    for member, other in members:
        kind = member["kind"]
        other_id = other.get("request_id") or other.get("id")
        if (kind, other_id) not in expected_ids and _same_conversation(other, receipt):
            if type(other.get("_sequence")) is not int:
                return None
            if other["_sequence"] <= receipt["_sequence"]:
                continue
            later.append((other["_sequence"], member, other))
    later.sort(key=lambda item: item[0])
    if any(left[0] == right[0] for left, right in zip(later, later[1:])):
        return None
    successors = []
    cursor = image["parent_message_id"]
    for _, member, other in later:
        kind = member["kind"]
        other_id = other.get("request_id") or other.get("id")
        if not isinstance(other_id, str) or not other_id:
            return None
        if (kind != "text"
                or other.get("status") != "succeeded"
                or other.get("upstream_outcome") != "completed"
                or not isinstance(other.get("content"), str) or not other["content"].strip()
                or not isinstance(other.get("parent_message_id"), str) or not other["parent_message_id"]
                or other.get("request_parent_message_id") not in (None, "", cursor)
                or _claims(other) or any(other.get(key) for key in controls)
                or _unresolved(other, [row for _, row in members])):
            return None
        if any(other.get(key) != original.get(key) or not other.get(key) for key in keys):
            return None
        try:
            row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (parent["owner"], other_id)).fetchone()
            body = store.load_input(other["_input_ref"])
            if not row or TextTaskService._submission_identity(parent["owner"], body) != (other_id, row[0]):
                return None
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return None
        if (other.get("_product_work") != _metadata(parent, member["step_ref"])
                or body.get("product_work") != other.get("_product_work")
                or body.get("parent_message_id") != cursor
                or any(body.get(key) != image.get(key) for key in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))):
            return None
        successors.append((member, other))
        cursor = other["parent_message_id"]
    if successors:
        archive_member, archive = successors[-1]
    else:
        archive_member = next((member for member, row in members
                               if member["kind"] == "image" and row.get("id") == image_id), None)
        archive = image
    if not isinstance(archive_member, dict):
        return None
    return {"original": original, "rejected": rejected, "continue": receipt, "image": image,
            "archive": archive, "archive_member": archive_member}


def _normal_product_tail(store, db, parent, member, tail, previous, used_steps, now, *, pending=False, capacity=False):
    """Validate the frozen normal step, independent of business text semantics."""
    from services.text_task_service import TextTaskService
    from services.conversation_binding_service import ConversationBindingError
    try:
        body = store.load_input(tail["_input_ref"])
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                         (parent["owner"], member["request_id"])).fetchone()
        identity = TextTaskService._submission_identity(parent["owner"], body)
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return False
    keys = ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")
    metadata = _metadata(parent, member["step_ref"])
    if (not row or member["kind"] != "text" or member["owner"] != parent["owner"]
            or tail.get("request_id") != member["request_id"]
            or not isinstance(tail.get("request_message_id"), str) or not tail["request_message_id"]
            or identity != (member["request_id"], row[0])
            or tail.get("_product_work_key") != parent["key"] or _source(tail) != parent["source"]
            or tail.get("_source") != previous.get("_source")
            or tail.get("_product_work") != metadata or body.get("product_work") != metadata
            or member["step_ref"] in used_steps
            or any(not previous.get(key) or tail.get(key) != previous[key] or body.get(key) != previous[key]
                   for key in keys)
            or body.get("parent_message_id") != previous.get("parent_message_id")
            or tail.get("request_parent_message_id") != previous.get("parent_message_id")
            or tail.get("_submission_parent_message_id", body.get("parent_message_id")) != previous.get("parent_message_id")
            or type(tail.get("_sequence")) is not int
            or tail["_sequence"] <= previous.get("_sequence", 0)
            or tail.get("_route", "chat") != "chat" or tail.get("_operation", "text") != "text"
            or tail.get("_forward_protocol") or tail.get("_public_session_ref")
            or any(tail.get(key) for key in ("_supersedes_request_id", "_codex_fallback_of", "_derived_input",
                       TextTaskService._WORKBENCH_DERIVED_MARKER, "_completion", "_completion_of",
                       "_same_session_retry_of", "_retry_unsent_of", "_terminal_empty_correction_of",
                       "_recovery_paused", "_recovery_suppressed", "recovery_claim_id", "_recovery_claim_id")
                   if not capacity or key not in {"recovery_claim_id", "_recovery_claim_id"})
            or any(body.get(key) is not None for key in ("supersedes_request_id", "derived_input",
                       "continue_after_incomplete", "continue_after_no_final", TextTaskService._WORKBENCH_DERIVED_MARKER))):
        return False
    if pending:
        return (tail.get("status") in {"queued", "running"} and tail.get("_submission_started") is False
                and tail.get("parent_message_id") == previous.get("parent_message_id")
                and not tail.get("_send_hold"))
    if capacity and tail.get("status") in {"running", "unknown"}:
        # This releases only the already completed predecessor's local slot.
        # The sent leaf keeps its own execution/UNKNOWN occupancy and never
        # becomes a completed lifecycle member through this projection.
        return (tail.get("_submission_started") is True
                and type(tail.get("_last_sent_sequence")) is int
                and tail["_last_sent_sequence"] >= 0)
    ended = tail.get("_turn_end_evidence")
    recovered_terminal = (isinstance(ended, dict)
        and set(ended) == {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
        and ended["conversation_id"] == tail.get("conversation_id")
        and ended["request_message_id"] == tail.get("request_message_id")
        and ended["final_message_id"] == tail.get("parent_message_id")
        and ended["request_message_id"] != ended["final_message_id"]
        and type(ended["observed_at"]) in {int, float} and math.isfinite(ended["observed_at"])
        and 0 < ended["observed_at"] <= now)
    return (tail.get("status") == "succeeded" and tail.get("upstream_outcome") == "completed"
            and tail.get("_submission_started") is True
            and isinstance(tail.get("content"), str) and bool(tail["content"].strip())
            and tail.get("upstream_unfinished") is not True
            and (tail.get("_upstream_terminal") is True or recovered_terminal)
            and not _claims(tail) and not tail.get("_executing") and not tail.get("_turn_reserved"))


def _image_product_tail(store, parent, member, tail, previous, used_steps, proof, *, quota_terminal=False,
                        selected_completion=False):
    """Validate one saved image tail observed by the original-reader proof."""
    from services.image_task_service import _request_hash
    try:
        stored = store.load_input(tail["_input_ref"])
        payload, mode = stored["payload"], stored["mode"]
    except (OSError, ValueError, TypeError, KeyError):
        return False
    keys = ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")
    result_ids = [value for values in (tail.get("result_file_ids"), tail.get("result_sediment_ids"))
                  if isinstance(values, list) for value in values]
    metadata = _metadata(parent, member["step_ref"])
    if quota_terminal:
        from services.image_quota_successor import eligible_original
        result_ready = eligible_original(tail)
    else:
        result_ready = (tail.get("status") == "success" and tail.get("upstream_outcome") == "generated"
                        and isinstance(tail.get("data"), list) and bool(tail["data"])
                        and bool(result_ids) and all(isinstance(value, str) and value for value in result_ids))
    return bool(
        member.get("kind") == "image" and member.get("owner") == parent.get("owner")
        and tail.get("id") == member.get("request_id")
        and tail.get("request_message_id") == proof["request_message_id"]
        and tail.get("parent_message_id") == proof["final_message_id"]
        and tail.get("_product_work_key") == parent.get("key") and _source(tail) == parent.get("source")
        and tail.get("_source") == previous.get("_source")
        and tail.get("_product_work") == metadata and payload.get("_product_work") == metadata
        and member.get("step_ref") not in used_steps
        and all(previous.get(key) and tail.get(key) == previous[key] and payload.get(key) == previous[key]
                for key in keys)
        and payload.get("parent_message_id") == previous.get("parent_message_id")
        and mode in {"generate", "edit"} and tail.get("request_hash") == _request_hash(mode, payload)
        and type(tail.get("_sequence")) is int and tail["_sequence"] > previous.get("_sequence", 0)
        and result_ready
        and tail.get("upstream_unfinished") is False and tail.get("binding_status") == "bound"
        and tail.get("_submission_started") is True
        and not _claims(tail) and not tail.get("_executing") and not tail.get("_turn_reserved")
        and not any(tail.get(key) for key in ("_recovery_paused", "_recovery_suppressed",
                                               "_completion_of"))
        and (quota_terminal or selected_completion or not tail.get("_completion"))
    )


def _completed_image_replaces_unsent(store, parent, member, old, candidate_member, candidate):
    """A saved identical image resolves one terminal attempt that never sent.

    Compare the frozen image input, allowing only the registered attempt step
    to differ. UNKNOWN, pending completion work and foreign history stay held.
    """
    completion = old.get("_completion")
    if completion and not (isinstance(completion, dict)
            and completion.get("state") == "needs_attention" and completion.get("next_at") is None
            and completion.get("same_request_retry") is True and completion.get("bound_retry") is True
            and completion.get("allow_unconfirmed_retry") is False and completion.get("max_extra_requests") == 0
            and completion.get("reason") == "COMPLETION_ORIGINAL_NOT_RETRYABLE"
            and not completion.get("replacement_id") and not completion.get("selected_id")):
        return False
    if (member.get("kind") != "image" or candidate_member.get("kind") != "image"
            or old.get("status") != "error" or old.get("upstream_outcome") != "not_submitted"
            or old.get("_submission_started") is not False or old.get("upstream_submission_started") is not False
            or old.get("upstream_unfinished") is not False
            or _claims(old) or _claims(candidate)
            or any(old.get(k) or candidate.get(k) for k in (
                "_send_hold", "_recovery_paused", "_recovery_suppressed", "_executing", "_turn_reserved"))
            or any(old.get(k) for k in ("data", "result_file_ids", "result_sediment_ids",
                "_pending_image_result_ids", "_pending_image_output", "_completion_of"))
            or candidate.get("_completion") or candidate.get("_completion_of")
            or candidate.get("status") != "success" or candidate.get("upstream_outcome") != "generated"
            or candidate.get("upstream_unfinished") is not False
            or candidate.get("_submission_started") is not True or candidate.get("binding_status") != "bound"
            or not isinstance(candidate.get("data"), list) or not candidate["data"]
            or not (candidate.get("result_file_ids") or candidate.get("result_sediment_ids"))
            or type(old.get("_sequence")) is not int or type(candidate.get("_sequence")) is not int
            or old["_sequence"] >= candidate["_sequence"]):
        return False
    return _same_frozen_image_attempt_input(store, parent, member, old, candidate_member, candidate)


def _same_frozen_image_attempt_input(store, parent, member, old, candidate_member, candidate):
    """Compare registered image inputs, ignoring only their distinct step refs."""
    from services.image_task_service import _request_hash

    inputs = []
    for ref, item in ((member, old), (candidate_member, candidate)):
        try:
            saved = store.load_input(item["_input_ref"])
            payload, mode = saved["payload"], saved["mode"]
            metadata = _metadata(parent, ref["step_ref"])
            if (ref.get("owner") != parent["owner"] or item.get("owner_id") != parent["owner"]
                    or ref.get("request_id") != item.get("id")
                    or str(saved["identity"]["id"]) != parent["owner"]
                    or item.get("_product_work_key") != parent["key"] or _source(item) != parent["source"]
                    or item.get("_product_work") != metadata or payload.get("_product_work") != metadata
                    or mode not in {"generate", "edit"} or item.get("mode") != mode
                    or item.get("request_hash") != _request_hash(mode, payload)
                    or any(not item.get(k) or item[k] != payload.get(k) for k in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))):
                return False
            inputs.append((mode, {k:v for k,v in payload.items() if k != "_product_work"}))
        except (KeyError, TypeError, ValueError, OSError):
            return False
    return inputs[0] == inputs[1]


def _unsent_image_history_before_correction(store, parent, member, old,
                                           current_member, current, previous, used_steps, now):
    """An expired, explicitly unsent attempt cannot advance the proven cursor.

    Keep its receipt and stale reservation untouched. Only the identical bound
    correction may pass it; UNKNOWN, results and live/recovery claims still block.
    """
    until = old.get("_claim_until")
    completion = current.get("_completion")
    if (not isinstance(completion, dict) or completion.get("state") != "checking_original"
            or completion.get("bound_retry") is not True or completion.get("same_request_retry") is not True
            or completion.get("allow_unconfirmed_retry") is not False
            or type(completion.get("max_extra_requests")) is not int or completion["max_extra_requests"] != 0
            or completion.get("replacement_id") or completion.get("selected_id")
            or current.get("status") != "running" or current.get("_executing") is not True
            or any(current.get(k) for k in ("_completion_of", "data", "result_file_ids",
                "result_sediment_ids", "_pending_image_result_ids", "_pending_image_output"))):
        return False
    for key in ("recovery_lease_until", "_recovery_claim_until"):
        lease = old.get(key)
        if lease is not None and (type(lease) not in (int, float)
                                 or not math.isfinite(lease) or not 0 <= lease <= now):
            return False
    if (member.get("kind") != "image" or current_member.get("kind") != "image"
            or not member.get("step_ref") or member["step_ref"] in used_steps
            or member["step_ref"] == current_member.get("step_ref")
            or type(old.get("_sequence")) is not int
            or not previous.get("_sequence", 0) < old["_sequence"] < current["_sequence"]
            or old.get("status") != "error" or old.get("error_code") != "RESULT_UNRECOVERABLE"
            or old.get("upstream_outcome") != "not_submitted"
            or old.get("_submission_started") is not False
            or old.get("upstream_submission_started") is not False
            or old.get("upstream_unfinished") is not False or old.get("_executing") is not False
            or type(until) not in (int, float) or not math.isfinite(until) or not 0 <= until <= now
            or old.get("_turn_reserved") is not True
            or not isinstance(old.get("_claim_id"), str) or not old["_claim_id"].strip()
            or any(old.get(k) for k in ("recovery_claim_id", "_recovery_claim_id", "_send_hold",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
                "data", "result_file_ids", "result_sediment_ids", "_pending_image_result_ids",
                "_pending_image_output"))
            or current.get("_submission_started") is not False
            or current.get("upstream_submission_started") is not False
            or previous.get("parent_message_id") != current.get("parent_message_id")
            or old.get("parent_message_id") != current.get("parent_message_id")):
        return False
    return _same_frozen_image_attempt_input(store, parent, member, old, current_member, current)


def _completed_image_history_tail(store, parent, member, old, candidate_member, candidate,
                                  previous, used_steps):
    """Prove a saved image is the exact terminal successor of retired image input.

    The older image must be an explicit never-sent terminal attempt.  The
    saved image then has to be a normal next product turn from ``previous``;
    this keeps the historical exception from becoming a general image-tail
    waiver when a cursor, frozen input, session, or result changes.
    """
    if (member.get("step_ref") in used_steps or candidate_member.get("step_ref") in used_steps
            or type(old.get("_sequence")) is not int or type(candidate.get("_sequence")) is not int
            or old["_sequence"] <= previous.get("_sequence", 0)
            or candidate["_sequence"] <= old["_sequence"]
            or not _completed_image_replaces_unsent(
                store, parent, member, old, candidate_member, candidate)):
        return False
    return _normal_image_history_tail(store, parent, candidate_member, candidate,
                                      previous, used_steps)


def _normal_image_history_tail(store, parent, member, tail, previous, used_steps):
    """Validate a completed image that needs no retired-attempt bridge."""
    try:
        stored = store.load_input(tail["_input_ref"])
        if (stored["mode"] != tail.get("mode")
                or str(stored["identity"]["id"]) != parent.get("owner")):
            return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    if tail.get("_send_hold"):
        return False
    proof = {
        "request_message_id": tail.get("request_message_id"),
        "final_message_id": tail.get("parent_message_id"),
    }
    if (not all(isinstance(value, str) and value for value in proof.values())
            or proof["request_message_id"] == proof["final_message_id"]):
        return False
    return _image_product_tail(store, parent, member, tail, previous, used_steps, proof)


def _saved_bound_image_correction_tail(store, parent, member, tail, previous, used_steps, now):
    """Recognize one saved, self-selected bound retry as a finished image tail.

    This is narrower than a general completion result: the already-saved image
    selected itself after its one same-request bound retry.  It cannot select a
    replacement, schedule another request, or carry live recovery controls.
    """
    completion = tail.get("_completion")
    allowed = {"state", "started_at", "allow_unconfirmed_retry", "max_extra_requests", "next_at",
               "bound_retry", "same_request_retry", "selected_id", "selected_at"}
    request_id = tail.get("request_id") or tail.get("id")
    if (not isinstance(completion, dict) or set(completion) - allowed
            or completion.get("state") != "result_ready"
            or completion.get("bound_retry") is not True or completion.get("same_request_retry") is not True
            or completion.get("allow_unconfirmed_retry") is not False
            or type(completion.get("max_extra_requests")) is not int
            or completion["max_extra_requests"] != 0 or completion.get("next_at") is not None
            or completion.get("selected_id") != request_id
            or any(type(completion.get(key)) not in {int, float}
                   or not math.isfinite(completion[key]) or completion[key] <= 0
                   for key in ("started_at", "selected_at"))
            or completion["started_at"] > completion["selected_at"]
            or completion["selected_at"] > now
            or tail.get("_completion_of") or tail.get("upstream_submission_started") is not True
            or tail.get("binding_status") != "bound"
            or tail.get("parent_message_id") == previous.get("parent_message_id")
            or any(tail.get(key) for key in ("_send_hold", "_recovery_paused", "_recovery_suppressed"))):
        return False
    try:
        stored = store.load_input(tail["_input_ref"])
        if (stored["mode"] != tail.get("mode")
                or str(stored["identity"]["id"]) != parent.get("owner")):
            return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    proof = {"request_message_id": tail.get("request_message_id"),
             "final_message_id": tail.get("parent_message_id")}
    if (not all(isinstance(value, str) and value for value in proof.values())
            or proof["request_message_id"] == proof["final_message_id"]):
        return False
    return _image_product_tail(store, parent, member, tail, previous, used_steps, proof,
                               selected_completion=True)


def _expired_unsent_image_before_saved_correction(store, parent, member, old,
                                                   candidate_member, candidate, previous,
                                                   used_steps, now):
    """Allow only a proved never-sent image attempt before its saved correction."""
    from services.task_store import _SEND_EVIDENCE_STAGES

    until = old.get("_claim_until")
    timeline = old.get("_execution_timeline")
    if (member.get("kind") != "image" or candidate_member.get("kind") != "image"
            or not member.get("step_ref") or member["step_ref"] in used_steps
            or member["step_ref"] == candidate_member.get("step_ref")
            or type(old.get("_sequence")) is not int
            or not previous.get("_sequence", 0) < old["_sequence"] < candidate.get("_sequence", 0)
            or old.get("status") != "error" or old.get("error_code") != "RESULT_UNRECOVERABLE"
            or old.get("upstream_outcome") != "not_submitted"
            or old.get("_submission_started") is not False
            or old.get("upstream_submission_started") is not False
            or old.get("upstream_unfinished") is not False or old.get("_executing") is not False
            or old.get("recovery_retryable") is not True
            or old.get("_turn_reserved") is not True
            or old.get("parent_message_id") != previous.get("parent_message_id")
            or not isinstance(old.get("_claim_id"), str) or not old["_claim_id"].strip()
            or type(until) not in {int, float} or not math.isfinite(until) or not 0 <= until <= now
            or old.get("binding_status") != "bound"
            or old.get("_last_sent_sequence") is not None
            or (old.get("send_count") is not None
                and (type(old["send_count"]) is not int or old["send_count"] != 0))
            or (timeline is not None and (not isinstance(timeline, list)
                # Finishing a local, explicitly unsent failure is not a send.
                # Unknown/successful finishes or any output remain barriers.
                or any(not isinstance(item, dict) or (
                    item.get("stage") in _SEND_EVIDENCE_STAGES and not (
                        item.get("stage") == "task_finished"
                        and item.get("task_status") in {"failed", "error"}
                        and (item.get("image_count") is None
                             or type(item["image_count"]) is int and item["image_count"] == 0)))
                       for item in timeline)))
            or any(old.get(key) for key in ("recovery_claim_id", "_recovery_claim_id", "_send_hold",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of", "data",
                "result_file_ids", "result_sediment_ids", "_pending_image_result_ids",
                "_pending_image_output"))):
        return False
    for key in ("recovery_lease_until", "_recovery_claim_until"):
        lease = old.get(key)
        if lease is not None and (type(lease) not in {int, float}
                                  or not math.isfinite(lease) or not 0 <= lease <= now):
            return False
    return _same_frozen_image_attempt_input(store, parent, member, old, candidate_member, candidate)


def _retired_unsent_images_before_saved_correction(store, parent, members, previous,
                                                   candidate_member, candidate, used_steps, now):
    """Return the exact local never-sent segment immediately before a saved tail.

    Reader evidence contains only physical Chat turns. A never-sent image has
    no such turn, so retain it only when its registered ProductWork receipt is
    strictly bounded between the previous observed cursor and the saved image.
    """
    if type(previous.get("_sequence")) is not int or type(candidate.get("_sequence")) is not int:
        return None
    rows = []
    for member, receipt in members:
        sequence = receipt.get("_sequence")
        if (not _same_conversation(receipt, candidate)
                or type(sequence) is not int
                or not previous["_sequence"] < sequence < candidate["_sequence"]):
            continue
        rows.append((sequence, member, receipt))
    rows.sort(key=lambda item: item[0])
    steps = [member.get("step_ref") for _, member, _ in rows]
    if (any(left[0] == right[0] for left, right in zip(rows, rows[1:]))
            or any(member.get("kind") != "image" for _, member, _ in rows)
            or any(not isinstance(step, str) or not step for step in steps)
            or len(set(steps)) != len(steps)
            or candidate_member.get("step_ref") in steps
            or not all(_expired_unsent_image_before_saved_correction(
                store, parent, member, receipt, candidate_member, candidate,
                previous, used_steps, now) for _, member, receipt in rows)):
        return None
    return [(member, receipt) for _, member, receipt in rows]


def _advanced_image_tail_rows(store, db, parent, later, previous, used_steps, now):
    """Extend an observed image tail using only completed local ProductWork history."""
    rows, retired = [], []
    index = 0
    while index < len(later):
        _, member, tail = later[index]
        if member.get("kind") == "text":
            if not _normal_product_tail(store, db, parent, member, tail, previous, used_steps, now):
                return None
            rows.append((member, tail))
            used_steps.add(member["step_ref"])
            previous = tail
            index += 1
            continue
        if member.get("kind") == "image" and _normal_image_history_tail(
                store, parent, member, tail, previous, used_steps):
            rows.append((member, tail))
            used_steps.add(member["step_ref"])
            previous = tail
            index += 1
            continue
        if member.get("kind") == "image" and _saved_bound_image_correction_tail(
                store, parent, member, tail, previous, used_steps, now):
            rows.append((member, tail))
            used_steps.add(member["step_ref"])
            previous = tail
            index += 1
            continue
        candidate_index = None
        for candidate_index in range(index + 1, len(later)):
            _, candidate_member, candidate = later[candidate_index]
            retired_rows = later[index:candidate_index]
            if (candidate_member.get("kind") != "image"
                    or any(retired_member.get("kind") != "image"
                           for _, retired_member, _ in retired_rows)):
                candidate_index = None
                break
            steps = [retired_member.get("step_ref") for _, retired_member, _ in retired_rows]
            if (any(not isinstance(step, str) or not step for step in steps)
                    or len(set(steps)) != len(steps)
                    or candidate_member.get("step_ref") in steps
                    or not _saved_bound_image_correction_tail(
                        store, parent, candidate_member, candidate, previous, used_steps, now)
                    or not all(_expired_unsent_image_before_saved_correction(
                        store, parent, retired_member, retired_tail, candidate_member, candidate,
                        previous, used_steps, now) for _, retired_member, retired_tail in retired_rows)):
                candidate_index = None
                continue
            break
        if candidate_index is None:
            return None
        for _, retired_member, retired_tail in later[index:candidate_index]:
            rows.append((retired_member, retired_tail))
            retired.append(retired_tail)
            used_steps.add(retired_member["step_ref"])
        _, candidate_member, candidate = later[candidate_index]
        rows.append((candidate_member, candidate))
        used_steps.add(candidate_member["step_ref"])
        previous = candidate
        index = candidate_index + 1
    return rows, retired


def _completed_quota_image_tail(store, db, parent, member, root, previous, used_steps, proof, members):
    """Bridge an observed quota terminal to its one saved fresh-account result."""
    from services.image_task_service import _request_hash
    completion = root.get("_completion") or {}
    if completion.get("state") not in {"result_ready", "completed"}:
        return None
    original_won = completion.get("selected_id") == root.get("id")
    if not _image_product_tail(store, parent, member, root, previous, used_steps, proof,
                               quota_terminal=not original_won, selected_completion=original_won):
        return None
    children = [(m, r) for m, r in members if r.get("_completion_of") == root.get("id")]
    if not children:
        # A persisted reservation can be interrupted before even its first
        # replacement is registered. Only a verified original may close it.
        from services.image_quota_successor import quota_result
        if (original_won and not completion.get("registered_id") and completion.get("replacement_id")
                and not store.read_receipt(db, "image", parent["owner"], completion["replacement_id"])
                and quota_result(store, db, root, None)):
            return [(member, root)]
        return None
    _, child = children[-1]
    chain = _quota_failover_chain(store, db, parent, root, child, members)
    if not chain or completion.get("selected_id") != chain["successor"].get("id"):
        return None
    expected = list(chain.get("history", chain["exhausted"])[1:])
    if child.get("id") == completion.get("replacement_id"):
        expected.append(child)
    if [row for _, row in children] != expected:
        return None
    previous_sequence = root["_sequence"]
    for child_member, row in children:
        if (type(row.get("_sequence")) is not int or row["_sequence"] <= previous_sequence
                or child_member.get("kind") != "image" or child_member.get("owner") != parent["owner"]
                or child_member.get("request_id") != row.get("id")
                or child_member.get("step_ref") != member.get("step_ref")):
            return None
        previous_sequence = row["_sequence"]
    if original_won:
        return [*children, (member, root)]
    selected = chain["successor"]
    child = next((r for m, r in children if r.get("id") == selected.get("id")), None)
    if not child:
        return None
    try:
        stored = store.load_input(child["_input_ref"])
        valid_input = (str(stored["identity"]["id"]) == parent["owner"]
                       and child.get("request_hash") == _request_hash(stored["mode"], stored["payload"]))
    except (KeyError, ValueError, TypeError, OSError):
        return None
    result_ids = [value for values in (child.get("result_file_ids"), child.get("result_sediment_ids"))
                  if isinstance(values, list) for value in values]
    if (not valid_input or not result_ids or not all(isinstance(value, str) and value for value in result_ids)
            or not all(isinstance(child.get(key), str) and child[key] for key in (
                "request_message_id", "parent_message_id"))
            or child["request_message_id"] == child["parent_message_id"]
            or type(child.get("_sequence")) is not int or child["_sequence"] <= root["_sequence"]
            or any(child.get(key) for key in ("_send_hold", "_recovery_paused", "_recovery_suppressed",
                                               "_completion", "recovery_claim_id", "_recovery_claim_id"))):
        return None
    return ([(member, root)] + [(m, r) for m, r in children if r is not child]
            + [(m, r) for m, r in children if r is child])


def advanced_continuation_required(store, db, receipt):
    """A normal later step cannot bypass an unresolved incomplete predecessor."""
    if receipt.get("_supersedes_request_id") or not receipt.get("_product_work_key"):
        return False
    parent = store.runtime(db, receipt["_product_work_key"])
    if not parent:
        return False
    for member in parent.get("members", []):
        if member["kind"] != "text":
            continue
        child = store.read_receipt(db, "text", member["owner"], member["request_id"]) or {}
        if child.get("_supersedes_incomplete") is not True:
            continue
        if type(receipt.get("_sequence")) is not int or type(child.get("_sequence")) is not int:
            return True
        if receipt["_sequence"] <= child["_sequence"]:
            continue
        original = store.read_receipt(db, "text", member["owner"], child.get("_supersedes_request_id")) or {}
        if original.get("status") != "succeeded" and original.get("_upstream_terminal") is not True:
            return True
    return False


def image_follows_saved_empty_retry(store, db, owner, image, original, now):
    """Use the same bounded empty-turn proof as close, then prove the exact path to this image."""
    from services.confirmed_terminal_attempt import confirmed_chain_resolution, saved_text_terminal_kind
    from services.text_task_service import TextTaskService

    key = image.get("_product_work_key")
    metadata = original.get("_product_work")
    step = metadata.get("step_ref") if isinstance(metadata, dict) else None
    if (not key or not step or original.get("_product_work_key") != key
            or image.get("_source") != "internal:listing" or original.get("_source") != image["_source"]):
        return False
    parent = store.runtime(db, key)
    if (not parent or parent.get("key") != key or parent.get("owner") != owner
            or parent.get("state") != "active" or admission_control(parent)["state"] != "active"):
        return False
    members = [m for m in parent.get("members", []) if m.get("step_ref") == step]
    if len(members) not in (2, 3):
        return False
    chain = []
    for m in members:
        if m.get("kind") != "text" or m.get("owner") != owner:
            return False
        row = store.read_receipt(db, "text", owner, m["request_id"])
        if (not row or row.get("request_id") != m["request_id"] or row.get("_product_work") != _metadata(parent, step)
                or any(not row.get(k) or row[k] != image.get(k) for k in (
                    "_source", "_product_work_key", "provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id"))
                or any(row.get(k) for k in ("_completion", "_completion_of", "_forward_protocol", "_public_session_ref"))):
            return False
        if chain:
            previous = chain[-1][1]
            if (not saved_text_terminal_kind(previous, now, saved_successor=row.get("status") == "succeeded")
                    or not TextTaskService._strict_successor_sequence(previous, row)
                    or not isinstance(row.get("_confirmed_terminal_successor"), dict)
                    or row.get("_supersedes_input_hash") != row["_confirmed_terminal_successor"].get("previous_input_hash")
                    or row.get("_supersedes_request_id") != previous["request_id"]
                    or row.get("_submission_parent_message_id") != previous["_turn_end_evidence"]["final_message_id"]):
                return False
        chain.append((m, row))
    child = chain[-1][1]
    if (not _advanced_session_terminal(child, now, require_end_evidence=True)
            or not child.get("parent_message_id") or not child.get("request_message_id")
            or not TextTaskService._strict_successor_sequence(child, image)):
        return False
    resolved, exhausted = confirmed_chain_resolution(store, db, parent, chain, now)
    return (not exhausted and original.get("request_id") in resolved
            and resolved == {m["request_id"] for m in members[:-1]}
            and completed_text_image_continuation(store, db, owner, image, child, now))


def completed_text_image_continuation(store, db, owner, image, child, now):
    """Prove normal completed text steps between an owned replacement and image.

    Called only after the original/replacement relation has been verified.
    This is send admission, not a rewrite or close of the UNKNOWN original.
    Read only this ProductWork's registered members and their frozen inputs.
    """
    from services.image_task_service import _request_hash

    parent = store.runtime(db, image.get("_product_work_key", ""))
    if (not parent or parent.get("owner") != owner or parent.get("source") != child.get("_source")
            or parent.get("state") != "active" or admission_control(parent)["state"] != "active"
            or type(child.get("_sequence")) is not int or type(image.get("_sequence")) is not int
            or _advanced_session_original_live(child, now)
            or any(child.get(k) for k in ("_send_hold", "_recovery_paused", "_completion", "_completion_of"))):
        return False
    members = parent.get("members", [])
    image_members = [m for m in members if m.get("kind") == "image" and m.get("request_id") == image.get("id")]
    child_members = [m for m in members if m.get("kind") == "text" and m.get("request_id") == child.get("request_id")]
    if (len(image_members) != 1 or len(child_members) != 1
            or any(m.get("owner") != owner for m in (*image_members, *child_members))
            or child.get("_product_work") != _metadata(parent, child_members[0]["step_ref"])
            or image.get("_product_work") != _metadata(parent, image_members[0]["step_ref"])):
        return False
    try:
        stored = store.load_input(image["_input_ref"])
        payload = stored["payload"]
        if (stored["mode"] != image.get("mode")
                or _request_hash(stored["mode"], payload) != image.get("request_hash")
                or str(stored["identity"]["id"]) != owner
                or payload.get("_product_work") != image.get("_product_work")
                or any(not image.get(k) or payload.get(k) != image[k] for k in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id", "parent_message_id"))):
            return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    later = []
    for member in members:
        if member == image_members[0]:
            continue
        if member.get("owner") != owner:
            return False
        tail = store.read_receipt(db, member["kind"], owner, member["request_id"])
        if not tail or type(tail.get("_sequence")) is not int:
            return False
        if tail["_sequence"] <= child["_sequence"]:
            continue
        if tail["_sequence"] >= image["_sequence"]:
            return False
        later.append((tail["_sequence"], member, tail))
    later.sort(key=lambda item: item[0])
    previous = child
    used_steps = {child_members[0]["step_ref"]}
    index = 0
    while index < len(later):
        _, member, tail = later[index]
        if member.get("kind") == "text":
            if (any(tail.get(k) for k in ("_send_hold", "_completion", "_completion_of"))
                    or not _normal_product_tail(store, db, parent, member, tail, previous, used_steps, now)):
                return False
            previous = tail
            used_steps.add(member["step_ref"])
            index += 1
            continue

        if member.get("kind") == "image" and _normal_image_history_tail(
                store, parent, member, tail, previous, used_steps):
            previous = tail
            used_steps.add(member["step_ref"])
            index += 1
            continue

        # A historical never-sent image may precede its one saved identical
        # result.  Consume only a consecutive registered image segment: a
        # text step, a second saved image, or any unproved member still blocks
        # the final correction image at the physical-conversation guard.
        candidate_index = None
        for candidate_index in range(index + 1, len(later)):
            _, candidate_member, candidate = later[candidate_index]
            retired = later[index:candidate_index]
            if (candidate_member.get("kind") != "image"
                    or any(retired_member.get("kind") != "image"
                           for _, retired_member, _ in retired)):
                candidate_index = None
                break
            retired_steps = [retired_member.get("step_ref") for _, retired_member, _ in retired]
            if (any(not isinstance(step, str) or not step for step in retired_steps)
                    or len(set(retired_steps)) != len(retired_steps)
                    or candidate_member.get("step_ref") in retired_steps):
                candidate_index = None
                break
            if all(_completed_image_history_tail(
                    store, parent, retired_member, retired_tail,
                    candidate_member, candidate, previous, used_steps)
                   for _, retired_member, retired_tail in retired):
                break
        else:
            candidate_index = None
        if candidate_index is None:
            # There may be terminal never-sent attempts after the last saved
            # review, before this correction. They have no answer to consume
            # and must all prove the same frozen input/cursor as this request.
            suffix_steps = [m.get("step_ref") for _, m, _ in later[index:]]
            return bool(image_members[0]["step_ref"] not in used_steps
                        and all(isinstance(step, str) and step for step in suffix_steps)
                        and len(set(suffix_steps)) == len(suffix_steps)
                        and all(_unsent_image_history_before_correction(
                            store, parent, m, old, image_members[0], image,
                            previous, used_steps, now) for _, m, old in later[index:]))
        _, candidate_member, candidate = later[candidate_index]
        for _, retired_member, retired_tail in later[index:candidate_index]:
            used_steps.add(retired_member["step_ref"])
        used_steps.add(candidate_member["step_ref"])
        previous = candidate
        index = candidate_index + 1
    return bool(image_members[0]["step_ref"] not in used_steps
                and previous.get("parent_message_id") == image.get("parent_message_id"))


def advanced_continuation_chain(store, db, receipt, now, *, derived_child=None, proof=None):
    """Read-only send proof for one new normal step after an owned completed chain."""
    if receipt.get("_supersedes_request_id"):
        return None
    key = receipt.get("_product_work_key", "")
    if proof is None:
        proof = compact_capacity_evidence(store, db, [key]).get(key)
    if not proof or proof.parent["key"] != key or proof.parent["state"] != "active":
        return None
    parent, members = proof.parent, proof.members
    for _, candidate in members:
        if candidate.get("_supersedes_incomplete"):
            chain = _no_final_successor_chain(store, db, parent, candidate, members, now,
                                              pending=receipt, derived_child=derived_child, capacity_proof=proof)
            if chain and chain["advanced_by_own_successor"]:
                return chain
    return None


def advanced_derived_continuation_chain(store, db, receipt, now, *, proof=None):
    """Recheck a registered invalid-image child after an owned completed prefix."""
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService

    marker = receipt.get(TextTaskService._WORKBENCH_DERIVED_MARKER)
    if (not isinstance(marker, dict) or marker.get("mode") != "invalid_image_input"
            or receipt.get("status") not in {"queued", "running"}
            or receipt.get("_submission_started") is not False
            or not isinstance(receipt.get("_supersedes_request_id"), str)):
        return None
    # The owner comes from the ProductWork record, never the caller body.
    parent = store.runtime(db, receipt.get("_product_work_key", ""))
    root = (store.read_receipt(db, "text", parent["owner"], receipt["_supersedes_request_id"])
            if parent else None)
    if (not parent or not root or root.get("_product_work_key") != parent["key"]
            or root.get("status") != "failed" or root.get("error_code") != "INVALID_IMAGE_INPUT"
            or root.get("upstream_outcome") != "not_sent"
            or root.get("_submission_started") is not False):
        return None
    matching = [member for member in parent.get("members", [])
                if member.get("kind") == "text" and member.get("owner") == parent["owner"]
                and member.get("request_id") == receipt.get("request_id")]
    if (len(matching) != 1 or receipt.get("_product_work_key") != parent["key"]
            or _source(receipt) != parent["source"]
            or receipt.get("_product_work") != _metadata(parent, matching[0].get("step_ref"))):
        return None
    try:
        TextTaskService._validate_supersede(store, db, parent["owner"], receipt, now)
        body = store.load_input(receipt["_input_ref"])
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                         (parent["owner"], receipt["request_id"])).fetchone()
        if (not row or TextTaskService._submission_identity(parent["owner"], body)
                != (receipt["request_id"], row[0])
                or body.get("product_work") != receipt.get("_product_work")):
            return None
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return None
    return advanced_continuation_chain(store, db, {**root, "status": "queued"}, now,
                                       derived_child=receipt, proof=proof)


def advanced_derived_continuation_required(store, db, receipt):
    """Only a later derived step behind an incomplete predecessor needs this proof."""
    from services.text_task_service import TextTaskService

    marker = receipt.get(TextTaskService._WORKBENCH_DERIVED_MARKER)
    if not isinstance(marker, dict) or marker.get("mode") != "invalid_image_input":
        return False
    parent = store.runtime(db, receipt.get("_product_work_key", ""))
    root = (store.read_receipt(db, "text", parent["owner"], receipt.get("_supersedes_request_id"))
            if parent else None)
    if (not root or root.get("_product_work_key") != parent["key"]
            or type(root.get("_sequence")) is not int):
        return False
    keys = ("provider_binding_id", "provider_account_identity",
            "client_conversation_id", "conversation_id")
    return any(
        member.get("kind") == "text"
        and member.get("owner") == parent["owner"]
        and (child := store.read_receipt(db, "text", member["owner"], member["request_id"])) is not None
        and child.get("_supersedes_incomplete") is True
        and type(child.get("_sequence")) is int and child["_sequence"] < root["_sequence"]
        and (old := store.read_receipt(db, "text", parent["owner"],
                                      child.get("_supersedes_request_id"))) is not None
        and old.get("_product_work_key") == parent["key"]
        and old.get("_source") == parent["source"]
        and (old.get("status") == "succeeded" or old.get("status") == "unknown"
             and old.get("recovery_reason") == "REQUEST_CONVERSATION_ADVANCED")
        and all(old.get(key) and old[key] == root.get(key) for key in keys)
        for member in parent.get("members", []))


@dataclass(frozen=True)
class _CompactProduct:
    parent: dict
    members: list
    links: dict
    conflicts: list


def compact_capacity_evidence(store, db, product_keys):
    """Recheck each registered prefix once against the same transaction's conflicts."""
    products = []
    for key in product_keys:
        parent = store.runtime(db, key)
        if (not parent or parent.get("key") != key or parent.get("state") not in {"active", "closing", "completed"}
                or admission_control(parent)["state"] != "active"):
            continue
        members = []
        for member in parent.get("members", []):
            receipt = store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
            if (not receipt or member["owner"] != parent["owner"]
                    or receipt.get("_product_work_key") != parent["key"] or _source(receipt) != parent["source"]):
                break
            members.append((member, receipt))
        else:
            if any(r.get("_supersedes_incomplete") is True and r.get("status") == "succeeded"
                   for _, r in members):
                products.append((parent, members))
    if not products:
        return {}
    # Include every member's conversation, even an image tail on another
    # account. A filtered send snapshot cannot prove absence of conflicts.
    conflicts = store.conversation_receipts(db, (r for _, members in products for _, r in members))
    sources = {(parent["owner"], value) for parent, members in products
               for member, row in members if member.get("kind") == "text"
               for value in (row.get("request_id"), row.get("_supersedes_request_id"))
               if isinstance(value, str)}
    links = store.text_successor_links(db, keys=sources)
    return {parent["key"]: _CompactProduct(parent, members, links, conflicts)
            for parent, members in products}


def advanced_capacity_originals(store, db, product_key, now, *, proof=None):
    """Recompute completed-prefix capacity transfer without changing UNKNOWN."""
    if proof is None:
        proof = compact_capacity_evidence(store, db, [product_key]).get(product_key)
    if not proof or proof.parent["key"] != product_key:
        return set()
    parent, members = proof.parent, proof.members
    released = set()
    for _, child in members:
        if child.get("_supersedes_incomplete") is not True or child.get("status") != "succeeded":
            continue
        chain = _no_final_successor_chain(store, db, parent, child, members, now, capacity_proof=proof)
        if not chain and parent["state"] == "active":
            # At most one registered sent leaf can follow the completed prefix.
            leaves = [leaf for member, leaf in members
                      if member["kind"] == "text" and leaf.get("_submission_started") is True
                      and not leaf.get("_supersedes_request_id")
                      and type(leaf.get("_sequence")) is int]
            latest = max((leaf["_sequence"] for leaf in leaves), default=0)
            leaves = [leaf for leaf in leaves if leaf["_sequence"] == latest]
            if len(leaves) == 1:
                chain = _no_final_successor_chain(store, db, parent, child, members, now,
                                                  capacity_tail=leaves[0], capacity_proof=proof)
        if chain and chain["advanced_by_own_successor"]:
            released.add((parent["owner"], chain["original"]["request_id"]))
    return released


def advanced_session_required(receipt):
    """Whether this queued receipt claims the new-session exception."""
    return isinstance(receipt.get("_advanced_session"), dict)


def advanced_session_send_ready(store, db, receipt, now):
    """Planner recheck for an unsent fresh-session child."""
    if not advanced_session_required(receipt):
        return False
    parent = store.runtime(db, receipt.get("_product_work_key", ""))
    if (not parent or parent.get("state") not in {"queued", "active"}
            or admission_control(parent).get("state") != "active"):
        return False
    members = []
    for member in parent.get("members", []):
        row = store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
        if not row:
            return False
        members.append((member, row))
    return bool(_advanced_session_child(store, db, parent, receipt, members, now, after_send=False,
                                        require_binding=False, require_conversation=False))


def advanced_session_chain(store, db, receipt, now, *, require_binding=False, require_conversation=False):
    """Rebuild the one registered fresh-session relation for claim/send guards."""
    if not advanced_session_required(receipt):
        return None
    parent = store.runtime(db, receipt.get("_product_work_key", ""))
    if not parent:
        return None
    members = []
    for member in parent.get("members", []):
        row = store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
        if not row:
            return None
        members.append((member, row))
    return _advanced_session_child(store, db, parent, receipt, members, now, after_send=False,
                                   require_binding=require_binding,
                                   require_conversation=require_conversation)


def _advanced_session_original_live(receipt, now):
    """True only for a root that can still reach a real send/result edge."""
    if receipt.get("_executing") is True or receipt.get("_turn_reserved") is True:
        return True
    for claim, until in (("_claim_id", "_claim_until"),
                         ("recovery_claim_id", "recovery_lease_until"),
                         ("_recovery_claim_id", "_recovery_claim_until")):
        value = receipt.get(until)
        if receipt.get(claim):
            if type(value) not in (int, float) or not math.isfinite(value) or value > now:
                return True
        elif value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value > now):
            return True
    return False


def advanced_session_capacity_originals(store, db, product_key, now, *, all_receipts=None):
    """Project the old UNKNOWN turn onto its one proved fresh-session child.

    This is capacity accounting only.  A queued/running/UNKNOWN/succeeded child
    replaces the old local turn for occupancy; a failed child immediately loses
    the projection, so it cannot silently create another retry or erase the
    old recovery obligation.
    """
    parent = store.runtime(db, product_key)
    if (not parent or parent.get("state") not in {"queued", "active", "closing", "completed"}
            or admission_control(parent)["state"] != "active"):
        return set()
    members = []
    for member in parent.get("members", []):
        receipt = store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
        if (not receipt or member.get("owner") != parent.get("owner")
                or receipt.get("_product_work_key") != parent.get("key")
                or _source(receipt) != parent.get("source")):
            return set()
        members.append((member, receipt))
    released = set()
    for _member, child in members:
        if not advanced_session_required(child):
            continue
        submitted = child.get("_submission_started") is True
        # An unsubmitted queued child is the only pre-send case.  Once it is
        # submitted, the child's own running/UNKNOWN turn is counted normally.
        # A failed child is deliberately excluded, restoring the old UNKNOWN.
        if (child.get("status") not in ({"queued", "running"} if not submitted
                                         else {"running", "unknown", "succeeded"})):
            continue
        chain = _advanced_session_child(store, db, parent, child, members, now, after_send=submitted,
                                        require_binding=False, require_conversation=False,
                                        all_receipts=all_receipts)
        if chain and not _advanced_session_original_live(chain["original"], now):
            released.add((parent["owner"], chain["original"]["request_id"]))
    return released


def _advanced_session_terminal(receipt, now, *, require_end_evidence=False):
    ended = receipt.get("_turn_end_evidence")
    recovered_terminal = (isinstance(ended, dict)
        and set(ended) == {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
        and ended.get("conversation_id") == receipt.get("conversation_id")
        and ended.get("request_message_id") == receipt.get("request_message_id")
        and ended.get("final_message_id") == receipt.get("parent_message_id")
        and ended.get("final_message_id") != ended.get("request_message_id")
        and type(ended.get("observed_at")) in {int, float}
        and math.isfinite(ended["observed_at"]) and 0 < ended["observed_at"] <= now)
    return bool(receipt.get("status") == "succeeded"
                and receipt.get("upstream_outcome") == "completed"
                and receipt.get("_submission_started") is True
                and isinstance(receipt.get("content"), str) and receipt["content"].strip()
                and receipt.get("upstream_unfinished") is not True
                and (recovered_terminal or not require_end_evidence and receipt.get("_upstream_terminal") is True)
                and not _claims(receipt) and not receipt.get("_executing")
                and not receipt.get("_turn_reserved"))


def advanced_session_close_chain(store, db, parent, receipt, members, now):
    """Return a saved child plus its normal fresh-session tail, if any.

    This is intentionally narrower than ordinary continuation handling: it
    waives only the exact old UNKNOWN root and never aliases its physical
    conversation to the child.  The old conversation therefore remains owned
    and recoverable but is excluded from automatic archive targets.
    """
    chain = _advanced_session_child(store, db, parent, receipt, members, now, after_send=True)
    if not chain or not _advanced_session_terminal(receipt, now):
        return None
    child_member = chain["successor_member"]
    child_sequence = receipt.get("_sequence")
    if type(child_sequence) is not int:
        return None
    tail_rows = []
    candidates = [(member, row) for member, row in members
                  if member.get("kind") == "text" and _same_conversation(row, receipt)
                  and row.get("request_id") != receipt.get("request_id")]
    later = [(member, row) for member, row in candidates
             if type(row.get("_sequence")) is int and row["_sequence"] > child_sequence]
    if len(later) != len(candidates):
        return None
    previous = receipt
    used_steps = {child_member.get("step_ref")}
    for member, tail in sorted(later, key=lambda item: item[1]["_sequence"]):
        if not _normal_product_tail(store, db, parent, member, tail, previous, used_steps, now):
            return None
        tail_rows.append((member, tail))
        used_steps.add(member.get("step_ref"))
        previous = tail
    archive_member, archive = tail_rows[-1] if tail_rows else (child_member, receipt)
    return {**chain, "tail": [row for _, row in tail_rows], "archive": archive,
            "archive_member": archive_member,
            "members": [chain["original"], receipt, *(row for _, row in tail_rows)]}


def _no_final_successor_chain(store, db, parent, receipt, members, now, *, pending=None, capacity_tail=None,
                              derived_child=None, capacity_proof=None):
    """Resolve one saved successor using the exact original recovery proof.

    Close and archive re-read frozen inputs, hashes, ownership and live
    controls after the successor has completed. Send admission may nominate
    one unsent member; capacity projection may nominate one already-sent leaf.
    Neither nomination makes that member a completed lifecycle waiver.
    """
    from services.category_directory_derivation import derive_retained_input
    from services.conversation_binding_service import ConversationBindingError
    from services.text_task_service import TextTaskService

    continuation = pending if pending is not None else capacity_tail
    successor_id = receipt.get("request_id")
    original_id = receipt.get("_supersedes_request_id")
    incomplete = receipt.get("_supersedes_incomplete") is True
    if (not isinstance(successor_id, str) or not successor_id
            or not isinstance(original_id, str) or not original_id or successor_id == original_id
            or (receipt.get("_supersedes_no_final") is True) == incomplete
            or receipt.get("status") != "succeeded"
            or receipt.get("upstream_outcome") != "completed"
            or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
            or receipt.get("upstream_unfinished")):
        return None
    original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                              (parent["owner"], original_id)).fetchone()
    successor_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                               (parent["owner"], successor_id)).fetchone()
    if not original_row or not successor_row or receipt.get("_supersedes_input_hash") != original_row[0]:
        return None
    try:
        original = json.loads(original_row[1])
        original_body = store.load_input(original["_input_ref"])
        successor_body = store.load_input(receipt["_input_ref"])
        original_identity = TextTaskService._submission_identity(parent["owner"], original_body)
        successor_identity = TextTaskService._submission_identity(parent["owner"], successor_body)
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return None
    ancestors = []
    if original.get("_supersedes_request_id"):
        if incomplete:
            return None
        try:
            native_chain = TextTaskService._native_no_final_successor_source(
                store, db, parent["owner"], original, now,
                successor_id=successor_id, successor_sequence=receipt.get("_sequence"))
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
            return None
        if not native_chain:
            return None
        ancestors = [native_chain["original"], native_chain["parent"]]
    advanced_by_own_successor = False
    if incomplete:
        # Child success never terminates the original. Only the original
        # reader's exact persisted terminal-empty proof can waive UNKNOWN;
        # a nonempty original success needs no waiver in the first place.
        ended = original.get("_turn_end_evidence")
        original_ended = bool(
            original.get("status") in {"unknown", "failed"}
            and original.get("error_code") in {"CONVERSATION_OUTCOME_UNKNOWN", "RESULT_UNRECOVERABLE"}
            and original.get("recovery_reason") == "REQUEST_RESULT_TERMINAL_EMPTY"
            and original.get("_upstream_terminal") is True
            and isinstance(ended, dict)
            and set(ended) == {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
            and all(isinstance(ended.get(key), str) and ended[key].strip() for key in (
                "conversation_id", "request_message_id", "final_message_id"))
            and ended["conversation_id"] == original.get("conversation_id")
            and ended["request_message_id"] == original.get("request_message_id")
            and ended["final_message_id"] != ended["request_message_id"]
            and type(ended.get("observed_at")) in {int, float}
            and math.isfinite(ended["observed_at"]) and 0 < ended["observed_at"] <= now)
        # This is deliberately not another terminal-result case.  The bound
        # original reader may prove that its still-UNKNOWN branch advanced to
        # this exact, locally-owned compact child.  Keep the original UNKNOWN
        # and use that branch observation only as a ProductWork close waiver.
        advanced = original.get("_completed_successor_evidence")
        successor_ended = receipt.get("_turn_end_evidence")
        advanced_fields = {"conversation_id", "request_message_id", "successor_request_message_id",
                           "successor_final_message_id", "observed_at"}
        tail_steps = advanced.get("tail_steps") if isinstance(advanced, dict) else None
        parent_field = "successor_request_parent_message_id"
        if isinstance(advanced, dict) and parent_field in advanced:
            advanced_fields.add(parent_field)
        valid_tail_steps = (
            tail_steps is None
            or isinstance(tail_steps, list) and 1 <= len(tail_steps) <= 32
            and all(isinstance(step, dict) and set(step) == {"request_message_id", "final_message_id"}
                    and all(isinstance(step.get(key), str) and step[key].strip()
                            for key in ("request_message_id", "final_message_id"))
                    and step["request_message_id"] != step["final_message_id"]
                    for step in tail_steps)
            and len({value for step in tail_steps for value in step.values()}) == 2 * len(tail_steps)
        )
        advanced_by_own_successor = bool(
            original.get("status") == "unknown"
            and original.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
            and original.get("recovery_reason") == "REQUEST_CONVERSATION_ADVANCED"
            and original.get("upstream_outcome") in {None, "unknown"}
            and original.get("upstream_unfinished") is False
            and original.get("_upstream_terminal") is not True
            and not original.get("_turn_end_evidence")
            and isinstance(advanced, dict)
            and set(advanced) == advanced_fields | ({"tail_steps"} if tail_steps is not None else set())
            and valid_tail_steps
            and (parent_field not in advanced or isinstance(advanced[parent_field], str)
                 and bool(advanced[parent_field].strip())
                 and advanced[parent_field] == receipt.get("request_parent_message_id"))
            and (not tail_steps or parent_field in advanced)
            and all(isinstance(advanced.get(key), str) and advanced[key].strip() for key in (
                "conversation_id", "request_message_id", "successor_request_message_id",
                "successor_final_message_id"))
            and advanced["conversation_id"] == original.get("conversation_id")
            and advanced["request_message_id"] == original.get("request_message_id")
            and advanced["successor_request_message_id"] == receipt.get("request_message_id")
            and advanced["successor_final_message_id"] == receipt.get("parent_message_id")
            and advanced["successor_request_message_id"] != advanced["request_message_id"]
            and advanced["successor_final_message_id"] != advanced["successor_request_message_id"]
            and (tail_steps is None or not any(
                value in {advanced["request_message_id"], advanced["successor_request_message_id"],
                          advanced["successor_final_message_id"]}
                for step in tail_steps for value in step.values()))
            and type(advanced.get("observed_at")) in {int, float}
            and math.isfinite(advanced["observed_at"]) and 0 < advanced["observed_at"] <= now
            and isinstance(successor_ended, dict)
            and set(successor_ended) == {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
            and all(isinstance(successor_ended.get(key), str) and successor_ended[key].strip() for key in (
                "conversation_id", "request_message_id", "final_message_id"))
            and successor_ended["conversation_id"] == receipt.get("conversation_id")
            and successor_ended["request_message_id"] == receipt.get("request_message_id")
            and successor_ended["final_message_id"] == receipt.get("parent_message_id")
            and successor_ended["final_message_id"] != successor_ended["request_message_id"]
            and type(successor_ended.get("observed_at")) in {int, float}
            and math.isfinite(successor_ended["observed_at"])
            and 0 < successor_ended["observed_at"] <= advanced["observed_at"])
    else:
        original_ended = (original.get("status") == "failed"
                          and original.get("error_code") == "RESULT_UNRECOVERABLE"
                          and not original.get("_upstream_terminal")
                          and TextTaskService._no_final_successor_source(original, now))
    if (original.get("request_id") != original_id
            or not (original_ended or advanced_by_own_successor)
            or (original.get("upstream_outcome") not in {None, "unknown"} if advanced_by_own_successor
                else original.get("upstream_outcome") != "unknown")
            or original.get("_supersedes_no_final") is True
            or original.get("upstream_unfinished")
            or any(key in original for key in ("content", "result", "data"))
            or original.get("result_file_ids") or original.get("result_sediment_ids")
            or original_identity != (original_id, original_row[0])
            or successor_identity != (successor_id, successor_row[0])):
        return None
    controls = ("_executing", "_turn_reserved", "recovery_claim_id", "_recovery_claim_id",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of")
    chain_members = [*ancestors, original, receipt]
    def has_claim(item):
        if incomplete and item is original and item.get("_claim_id"):
            until = item.get("_claim_until")
            if (isinstance(item["_claim_id"], str) and type(until) in {int, float}
                    and math.isfinite(until) and until <= now
                    and item.get("_executing") is False and item.get("_turn_reserved") is False):
                return _claims({**item, "_claim_id": None})
        return _claims(item)
    if (any(has_claim(item) or any(item.get(key) for key in controls) for item in chain_members)
            or _unresolved(receipt, [row for _, row in members])):
        return None
    keys = ("_product_work_key", "provider_binding_id", "provider_account_identity",
            "client_conversation_id", "conversation_id")
    if (any(any(item.get(key) != original.get(key) or not item.get(key) for key in keys)
            for item in chain_members)
            or any(item.get("_product_work_key") != parent["key"] for item in chain_members)
            or any(_source(item) != parent["source"] for item in chain_members)
            or advanced_by_own_successor and any(item.get("_source") != parent["source"] for item in chain_members)):
        return None
    if any(any(body.get(key) != item.get(key) for key in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
            for item, body in ((original, original_body), (receipt, successor_body))):
        return None
    if (type(original.get("_sequence")) is not int or type(receipt.get("_sequence")) is not int
            or original["_sequence"] <= 0 or receipt["_sequence"] <= original["_sequence"]
            or not TextTaskService._supersede_order_link(original, receipt)):
        return None
    if ((original_body.get("supersedes_request_id") and not ancestors)
            or original_body.get("continue_after_no_final") is not None
            or original_body.get("continue_after_incomplete") is not None
            or original_body.get("derived_input") is not None):
        return None
    audit = receipt.get("_derived_input")
    workbench_audit = receipt.get(TextTaskService._WORKBENCH_DERIVED_MARKER)
    reconciled = receipt.get(TextTaskService._RECONCILED_QUEUED_SUCCESSOR) is True
    if reconciled:
        if incomplete or ancestors or audit is not None:
            return None
        try:
            TextTaskService._validate_reconciled_queued_successor(
                store, db, parent["owner"], receipt, original, original_row[0], original_body, now,
            )
        except ConversationBindingError:
            return None
    elif workbench_audit is not None:
        # Workbench may supply the business text/model only.  The child still
        # has to rederive from the retained original and the fixed provenance
        # marker; ProductWork never accepts a caller-created chain proof.
        expected_mode = "incomplete" if incomplete else "no_final"
        if (audit is not None or ancestors or not isinstance(workbench_audit, dict)
                or workbench_audit.get("mode") != expected_mode):
            return None
        try:
            expected_body = TextTaskService._workbench_derived_body_from_stored(
                original_body, original_id, original_row[0], successor_body,
            )
            expected_audit = TextTaskService._workbench_derived_marker(
                original_input_hash=original_row[0], child_input_hash=successor_row[0],
                mode=expected_mode,
                derivation_kind=expected_body[TextTaskService._WORKBENCH_DERIVED_MARKER]["derivation_kind"],
            )
        except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
            return None
        if workbench_audit != expected_audit or successor_body != expected_body:
            return None
    elif audit is not None:
        allowed = {"combined_copy_compact_v1"} if incomplete else {
            "attributes_required_only_v4", "combined_copy_compact_v1"}
        if ancestors or not isinstance(audit, dict) or audit.get("kind") not in allowed:
            return None
        try:
            expected_body, expected_audit = derive_retained_input(
                original_body, successor_id, original_id, {"kind": audit["kind"]},
                no_final=not incomplete, incomplete=incomplete)
        except (ConversationBindingError, ValueError, TypeError, KeyError):
            return None
        if audit != {**expected_audit, "original_input_hash": original_row[0]} or successor_body != expected_body:
            return None
    elif incomplete or successor_body != {**original_body, "client_request_id": successor_id,
                            "supersedes_request_id": original_id, "continue_after_no_final": True}:
        return None
    # Include conflicting children and descendants even after they reach a
    # terminal state. Non-admission callers always read the current transaction.
    links = (capacity_proof.links if capacity_proof is not None else
             store.text_successor_links(db, keys={(parent["owner"], original_id),
                                                  (parent["owner"], successor_id)}))
    if (links.get((parent["owner"], original_id)) != {successor_id}
            or advanced_by_own_successor and links.get((parent["owner"], successor_id))):
        return None
    tail_rows = []
    retired_image_rows = []
    archive_member = next((member for member, row in members
                           if member["kind"] == "text" and row.get("request_id") == successor_id), None)
    archive = receipt
    if advanced_by_own_successor and (tail_steps or continuation is not None):
        if (not isinstance(receipt.get("_product_work"), dict)
                or not isinstance(receipt["_product_work"].get("step_ref"), str)):
            return None
    if advanced_by_own_successor and tail_steps:
        member_by_request = {}
        for member, row in members:
            if member["kind"] in {"text", "image"}:
                member_by_request.setdefault(row.get("request_message_id"), []).append((member, row))
        previous = receipt
        used_steps = {receipt["_product_work"]["step_ref"]}
        for proof_index, proof in enumerate(tail_steps):
            found = member_by_request.get(proof["request_message_id"], [])
            if len(found) != 1:
                return None
            member, tail = found[0]
            tail_valid = (_normal_product_tail(store, db, parent, member, tail, previous, used_steps, now)
                          if member["kind"] == "text" else _image_product_tail(
                              store, parent, member, tail, previous, used_steps, proof))
            quota_tail = None
            retired_before_saved = None
            if not tail_valid and member["kind"] == "image":
                if _saved_bound_image_correction_tail(
                        store, parent, member, tail, previous, used_steps, now):
                    retired_before_saved = _retired_unsent_images_before_saved_correction(
                        store, parent, members, previous, member, tail, used_steps, now)
                elif proof_index == len(tail_steps) - 1:
                    quota_tail = _completed_quota_image_tail(
                        store, db, parent, member, tail, previous, used_steps, proof, members)
            if (tail.get("parent_message_id") != proof["final_message_id"]
                    or not (tail_valid or quota_tail or retired_before_saved is not None)
                    or _unresolved(tail, [row for _, row in members])):
                return None
            if retired_before_saved is not None:
                tail_rows.extend(retired_before_saved)
                retired_image_rows.extend(row for _, row in retired_before_saved)
                used_steps.update(member["step_ref"] for member, _ in retired_before_saved)
            tail_rows.extend(quota_tail or [(member, tail)])
            used_steps.add(member["step_ref"])
            previous = tail_rows[-1][1]
        archive_member, archive = tail_rows[-1]
    if tail_rows and archive_member["kind"] == "image":
        # A saved review is authoritative without another read of the old
        # text turn (which cannot observe a quota child's new account).
        observed_ids = {m["request_id"] for m, _ in tail_rows}
        later = [(member, tail) for member, tail in members
                 if member["kind"] in {"text", "image"} and _same_conversation(tail, archive)
                 and member["request_id"] not in observed_ids
                 and type(tail.get("_sequence")) is int and tail["_sequence"] > archive["_sequence"]
                 and (continuation is None or tail.get("request_id") != continuation.get("request_id"))]
        extended = _advanced_image_tail_rows(
            store, db, parent, sorted(
                ((tail.get("_sequence") or 0, member, tail) for member, tail in later),
                key=lambda item: item[0]), archive, used_steps, now)
        if extended is None:
            return None
        added, retired = extended
        retired_image_rows.extend(retired)
        tail_rows.extend(added)
        if added:
            archive_member, archive = added[-1]
    if not isinstance(archive_member, dict):
        return None
    if continuation is not None:
        pending_member = next((member for member, row in members
                               if member["kind"] == "text" and row.get("request_id") == continuation.get("request_id")), None)
        used_steps = {item["_product_work"]["step_ref"] for item in [receipt, *(row for _, row in tail_rows)]}
        if (not advanced_by_own_successor or not pending_member
                or "successor_request_parent_message_id" not in advanced
                or sum(row.get("request_message_id") == continuation.get("request_message_id")
                       for member, row in members if member["kind"] == "text") != 1
                or not _normal_product_tail(store, db, parent, pending_member, continuation, archive,
                                            used_steps, now, pending=pending is not None,
                                            capacity=capacity_tail is not None)):
            return None
    chain_members.extend(row for _, row in tail_rows)
    member_ids = {(member["kind"], row.get("request_id") or row.get("id")) for member, row in members}
    chain_member_ids = {("text", item["request_id"]) for item in [*ancestors, original, receipt]}
    chain_member_ids.update((member["kind"], row.get("request_id") or row.get("id"))
                            for member, row in tail_rows)
    if not chain_member_ids <= member_ids:
        return None
    if advanced_by_own_successor:
        chain_ids = {("text", parent["owner"], item["request_id"])
                     for item in [*ancestors, original, receipt]}
        chain_ids.update((member["kind"], member["owner"], row.get("request_id") or row.get("id"))
                         for member, row in tail_rows)
        if continuation is not None:
            chain_ids.add(("text", parent["owner"], continuation["request_id"]))
        if derived_child is not None:
            chain_ids.add(("text", parent["owner"], derived_child["request_id"]))
        registered = {(member["kind"], member["owner"], member["request_id"]) for member, _ in members}
        all_rows = (capacity_proof.conflicts if capacity_proof is not None else store.conversation_receipts(
            db, [receipt, *(r for _, r in tail_rows)]))
        all_receipts = [other for _, _, _, other in all_rows]
        controls = ("_executing", "_turn_reserved", "recovery_claim_id", "_recovery_claim_id",
                    "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of")
        # A finished, registered step before the original is historical work,
        # not a competing successor. Everything else in the same physical
        # conversation remains a conflict, including another owner's receipt.
        def safe_predecessor(kind, owner, request_id, other):
            ended = other.get("_turn_end_evidence")
            recovered_terminal = (isinstance(ended, dict)
                and set(ended) == {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
                and ended.get("conversation_id") == other.get("conversation_id")
                and ended.get("request_message_id") == other.get("request_message_id")
                and ended.get("final_message_id") == other.get("parent_message_id")
                and ended.get("final_message_id") != ended.get("request_message_id")
                and type(ended.get("observed_at")) in {int, float}
                and math.isfinite(ended["observed_at"]) and 0 < ended["observed_at"] <= now)
            return bool(
                (kind, owner, request_id) in registered
                and owner == parent["owner"]
                and type(other.get("_sequence")) is int
                and other["_sequence"] > 0 and other["_sequence"] < original["_sequence"]
                and other.get("status") in {"succeeded", "success"}
                and other.get("upstream_outcome") == "completed"
                and other.get("upstream_unfinished") is not True
                and (other.get("_upstream_terminal") is True or recovered_terminal)
                and not _claims(other)
                and not any(other.get(key) for key in controls)
                and not _unresolved(other, all_receipts))
        def safe_unsent_image(kind, owner, request_id, other):
            member = next((m for m, _ in members if (m["kind"], m["owner"], m["request_id"])
                           == (kind, owner, request_id)), None)
            return bool(member and any(_completed_image_replaces_unsent(
                store, parent, member, other, m, r) for m, r in tail_rows if m["kind"] == "image"))
        if any(any(_same_conversation(other, linked) for linked in [receipt, *(r for _, r in tail_rows)])
               and (kind, owner, request_id) not in chain_ids
               and not safe_predecessor(kind, owner, request_id, other)
               and not safe_unsent_image(kind, owner, request_id, other)
               for kind, owner, request_id, other in all_rows):
            return None
    member_refs = {member["request_id"]: member for member, _ in members if member["kind"] == "text"}
    metadata = original_body.get("product_work")
    attempt_steps = reconciled and receipt.get(TextTaskService._RECONCILED_ATTEMPT_STEP) is True
    if attempt_steps:
        # The registered pair retains two attempt-addressed members. Each must
        # still match its own frozen input and the same durable parent.
        for item, body in ((original, original_body), (receipt, successor_body)):
            item_metadata = body.get("product_work")
            if (not isinstance(item_metadata, dict)
                    or item_metadata != _metadata(parent, member_refs[item["request_id"]].get("step_ref"))
                    or item.get("_product_work") != item_metadata):
                return None
    elif (not isinstance(metadata, dict) or metadata != _metadata(parent, metadata.get("step_ref"))
            or any(item.get("_product_work") != metadata
                   or member_refs[item["request_id"]].get("step_ref") != metadata.get("step_ref")
                   for item in [*ancestors, original, receipt])):
        return None
    if ancestors:
        text_chain = [*ancestors, original, receipt]
        if any(not TextTaskService._supersede_order_link(previous, successor)
               for previous, successor in zip(text_chain, text_chain[1:])):
            return None
        member_refs = {member["request_id"]: member for member, _ in members if member["kind"] == "text"}
        for item in text_chain:
            member = member_refs.get(item["request_id"])
            if not member:
                return None
            metadata = _metadata(parent, member["step_ref"])
            if item.get("_product_work") != metadata or original_body.get("product_work") != metadata:
                return None
    return {"original": original, "successor": receipt, "tail": [row for _, row in tail_rows],
            "tail_members": [member for member, _ in tail_rows],
            "archive": archive, "archive_member": archive_member,
            "resolved": [*ancestors, original, *retired_image_rows],
            "advanced_by_own_successor": advanced_by_own_successor}


def _advanced_archive_tails(chain, members):
    """Keep a distinct last proved member for each physical account/session."""
    ids = {(m["kind"], m["request_id"]) for m in chain.get("tail_members", [])}
    ids.add(("text", chain["successor"]["request_id"]))
    targets = {}
    for member, receipt in members:
        if (member["kind"], member["request_id"]) in ids:
            key = receipt["provider_account_identity"], receipt["conversation_id"]
            previous = targets.get(key)
            if previous is None or receipt["_sequence"] > previous[1]["_sequence"]:
                targets[key] = member, receipt
    return targets


def _codex_rejected_retry_chain(store, db, parent, receipt, members):
    """Return P/D/E only after the registered retry has a saved final result."""
    retry_id = receipt.get("request_id")
    rejected_id = receipt.get("_codex_rejected_retry_of")
    controls = ("_executing", "_turn_reserved", "recovery_claim_id", "_recovery_claim_id",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
                "upstream_unfinished")
    leases = ("recovery_claimed_at", "recovery_lease_until", "_recovery_claim_until")
    if (not isinstance(retry_id, str) or not retry_id or not isinstance(rejected_id, str) or not rejected_id
            or receipt.get("status") != "succeeded" or receipt.get("upstream_outcome") != "completed"
            or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
            or _claims(receipt) or any(receipt.get(key) for key in controls)
            or any(receipt.get(key) is not None for key in leases)
            or _unresolved(receipt, [row for _, row in members])):
        return None
    row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (parent["owner"], retry_id)).fetchone()
    if not row:
        return None
    try:
        from services.conversation_binding_service import ConversationBindingError
        from services.codex_text_fallback import validate_prepared_rejected_retry
        from services.text_task_service import TextTaskService
        body = store.load_input(receipt["_input_ref"])
        if TextTaskService._submission_identity(parent["owner"], body) != (retry_id, row[0]):
            return None
        validate_prepared_rejected_retry(store, db, parent["owner"], body, receipt=receipt)
        rejected = store.read_receipt(db, "text", parent["owner"], rejected_id)
        original_id = rejected.get("_codex_fallback_of") if rejected else None
        original = store.read_receipt(db, "text", parent["owner"], original_id) if isinstance(original_id, str) else None
    except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
        return None
    chain = (original, rejected, receipt)
    if (not all(isinstance(item, dict) for item in chain)
            or any(item.get("_product_work_key") != parent["key"] or _source(item) != parent["source"] for item in chain)
            or any(_claims(item) or any(item.get(key) for key in controls)
                   or any(item.get(key) is not None for key in leases) for item in chain)
            or any(item.get("_product_work") != _metadata(parent,
                        next((member["step_ref"] for member, row in members
                              if row.get("request_id") == item.get("request_id")), None))
                   for item in chain)):
        return None
    try:
        for item in chain:
            row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (parent["owner"], item["request_id"])).fetchone()
            saved = store.load_input(item["_input_ref"])
            if not row or TextTaskService._submission_identity(parent["owner"], saved) != (item["request_id"], row[0]):
                return None
            if saved.get("product_work") != item.get("_product_work"):
                return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    sequence = [item.get("_sequence") for item in chain]
    if not all(type(value) is int and value > 0 for value in sequence) or not sequence[0] < sequence[1] < sequence[2]:
        return None
    member_ids = {(member["kind"], row.get("request_id") or row.get("id")) for member, row in members}
    if not {("text", item["request_id"]) for item in chain} <= member_ids:
        return None
    return {"original": original, "rejected": rejected, "retry": receipt, "resolved": [original, rejected]}


def confirmed_product_archives(store, db, parent, version, keys, members):
    """Read confirmed child receipts tied to this cycle's original members."""
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        return None
    originals = {(m["kind"], m["owner"], m["request_id"]): r for m, r in members}
    archives = []
    for key in keys:
        row = store.runtime(db, key)
        if not row:
            return None
        archive = row.get("archive") or {}
        original = originals.get((row.get("kind"), row.get("owner"), row.get("last_request_id")))
        if (row.get("key") != key or row.get("_product_archive_parent") != parent["key"]
                or row.get("_product_archive_version", 1) != version or row.get("version") != version
                or archive.get("version") != version or archive.get("status") != "confirmed"
                or archive.get("desired") is not True or archive.get("claim")
                or archive.get("request_id") != row.get("last_request_id") or not original
                or any(not original.get(k) or row.get("target", {}).get(k) != original[k] for k in (
                    "provider_binding_id", "provider_account_identity", "conversation_id"))):
            return None
        archives.append(row)
    return archives


class ProductWorkService:
    def __init__(self, text_service, image_service, *, clock=time.time):
        self.text, self.images, self.store, self.clock = text_service, image_service, text_service.store, clock

    def product_capacity_limit(self):
        admission = getattr(self.text, "admission", None)
        read = getattr(admission, "product_capacity_limit", None)
        # Lightweight legacy adapters may expose product work but not a pool;
        # zero is safer than advertising an invented admission capacity.
        return int(read()) if callable(read) else 0

    def observe_product_capacity_limit(self, timings):
        admission = getattr(self.text, "admission", None)
        read = getattr(admission, "observe_product_capacity_limit", None)
        return int(read(timings)) if callable(read) else self.product_capacity_limit()

    def _load(self, db, identity, product_ref):
        source = require_product_source(identity)
        key = _key(source, str(identity["id"]), _ref(product_ref))
        parent = self.store.runtime(db, key)
        if not parent:
            raise WorkLifecycleError("PRODUCT_WORK_NOT_FOUND", 404)
        if parent["owner"] != str(identity["id"]) or parent["source"] != source:
            raise WorkLifecycleError("PRODUCT_WORK_OWNER_CONFLICT", 403)
        return parent

    def _members(self, db, parent, *, saved_turns=None):
        result = []
        for member in parent["members"]:
            receipt = self.store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
            if (not receipt or receipt.get("_product_work_key") != parent["key"]
                    or _source(receipt) != parent["source"] or member["owner"] != parent["owner"]):
                raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
            # A read may show a proven finished turn. Persist only with the
            # caller's successful, version-checked close, in this transaction.
            if saved_turns and _saved_direct_image_turn(self.store, parent, member, receipt):
                receipt = {**receipt, "_turn_reserved": False}
                if saved_turns == "close":
                    self.store.write_receipt(db, "image", member["owner"], member["request_id"], receipt)
            result.append((member, receipt))
        if saved_turns and _reviewed_original_image(self.store, parent, result, float(self.clock())):
            member, image = result[-2]
            # Clear the expired claim in the same transaction as the close.
            # A late callback must fail its existing claim comparison.
            image = {**image, "_executing": False, "_claim_id": None, "_claim_until": None}
            result[-2] = (member, image)
            if saved_turns == "close":
                self.store.write_receipt(db, "image", member["owner"], member["request_id"], image)
        return result

    def _admission_members(self, db, parent):
        """Read exact members for admission control, preserving missing rows as missing."""
        members, missing = [], False
        if not isinstance(parent.get("members"), list):
            raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
        for member in parent["members"]:
            if (not isinstance(member, dict) or member.get("kind") not in {"text", "image"}
                    or member.get("owner") != parent["owner"]
                    or not isinstance(member.get("request_id"), str) or not member["request_id"]
                    or not isinstance(member.get("step_ref"), str) or not member["step_ref"]):
                raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
            receipt = self.store.read_receipt(db, member["kind"], member["owner"], member["request_id"])
            if receipt is None:
                missing = True
                continue
            if (receipt.get("_product_work_key") != parent["key"]
                    or _source(receipt) != parent["source"]):
                raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
            members.append((member, receipt))
        return members, missing

    def _admission_projection(self, parent, *, complete):
        return {"protocol": "product-work-admission-v1", "product_ref": parent["product_ref"],
                "state": parent["state"], "version": parent.get("version", 1),
                "admission_control": admission_control(parent),
                "member_receipts_complete": complete}

    def _missing_node_chains(self, db, parent, members):
        chains = {}
        now = float(self.clock())
        for _, receipt in members:
            chain = _missing_node_chain(self.store, db, parent, receipt, members, now)
            if chain:
                chains[receipt["request_id"]] = chain
        return chains

    def _closed_missing_node_chains(self, db, parent, members):
        """Revalidate resolved historical chains within their confirmed cycle.

        A later step may legitimately advance the same conversation after
        resume. It must not erase the prior closure's R/P resolution proof,
        nor let that old A4 cursor override the new step's archive target.
        Only member identities are saved; all evidence/claims are reread now.
        """
        chains = {}
        current = {(m["kind"], m["owner"], m["request_id"]): (m, r) for m, r in members}
        for closure in parent.get("previous_closures", []):
            version = closure.get("version")
            saved_members, keys = closure.get("members"), closure.get("archive_keys")
            if (type(version) is not int or not 1 <= version < parent.get("version", 1)
                    or closure.get("outcome") != "completed" or closure.get("results_saved") is not True
                    or not isinstance(saved_members, list) or not saved_members
                    or not isinstance(keys, list) or not keys):
                continue
            previous = []
            for member in saved_members:
                if not isinstance(member, dict):
                    break
                found = current.get(tuple(member.get(k) for k in ("kind", "owner", "request_id")))
                if not found or found[0] != member:
                    break
                previous.append(found)
            if len(previous) != len(saved_members):
                continue
            archives = confirmed_product_archives(self.store, db, parent, version, keys, previous)
            if archives is None:
                continue
            for request_id, chain in self._missing_node_chains(db, parent, previous).items():
                archive = chain["archive"]
                if any(row.get("kind") == chain["archive_member"]["kind"]
                       and row.get("last_request_id") == chain["archive_member"]["request_id"]
                       and row.get("owner") == parent["owner"]
                       and all(row.get("target", {}).get(k) == archive.get(k) for k in (
                           "provider_binding_id", "provider_account_identity", "conversation_id"))
                       for row in archives):
                    chains[request_id] = chain
        return chains

    def _missing_node_waivers(self, db, parent, members):
        waived = set()
        chains = self._missing_node_chains(db, parent, members)
        chains.update(self._closed_missing_node_chains(db, parent, members))
        for chain in chains.values():
            waived.update(chain[name]["request_id"] for name in ("original", "rejected"))
        return waived

    def _no_final_successor_waivers(self, db, parent, members):
        waived = set()
        now = float(self.clock())
        for _, receipt in members:
            chain = _no_final_successor_chain(self.store, db, parent, receipt, members, now)
            if chain:
                waived.update(item.get("request_id") or item.get("id") for item in chain["resolved"]
                              if isinstance(item.get("request_id") or item.get("id"), str))
        return waived

    def _unsent_retry_waivers(self, db, parent, members):
        """A saved successful retry resolves only its proved unsent original."""
        by_id = {m["request_id"]: (m, r) for m, r in members if m["kind"] == "text"}
        waived = set()
        for member, receipt in by_id.values():
            original = by_id.get(receipt.get("_retry_unsent_of"))
            if not original:
                continue
            original_member, previous = original
            if (receipt.get("status") != "succeeded" or receipt.get("upstream_outcome") != "completed"
                    or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
                    or receipt.get("upstream_unfinished") or _claims(receipt)
                    or any(row.get("_product_work_key") != parent["key"]
                           or row.get("_product_work") != _metadata(parent, item["step_ref"])
                           for item, row in ((member, receipt), (original_member, previous)))
                    or not _unsent_retry_successor(self.store, db, parent["owner"], previous, receipt, float(self.clock()))):
                continue
            waived.add(previous["request_id"])
        return waived

    def _invalid_image_input_chains(self, db, parent, members):
        return {chain["original"]["request_id"]: chain
                for _member, receipt in members
                if (chain := _invalid_image_input_chain(self.store, db, parent, receipt, members))}

    def _invalid_image_input_waivers(self, db, parent, members):
        return set(self._invalid_image_input_chains(db, parent, members))

    def _owned_advanced_successor_chains(self, db, parent, members):
        """Return only compact children proven by the original-reader branch proof."""
        chains = {}
        now = float(self.clock())
        for _, receipt in members:
            chain = _no_final_successor_chain(self.store, db, parent, receipt, members, now)
            if chain and chain.get("advanced_by_own_successor"):
                chains[receipt["request_id"]] = chain
        return chains

    def _advanced_session_chains(self, db, parent, members):
        """Return only saved fresh-session replacements for this parent."""
        chains = {}
        now = float(self.clock())
        for _, receipt in members:
            if not advanced_session_required(receipt):
                continue
            chain = advanced_session_close_chain(self.store, db, parent, receipt, members, now)
            if chain:
                chains[receipt["request_id"]] = chain
        return chains

    def _advanced_session_waivers(self, db, parent, members):
        return {chain["original"]["request_id"]
                for chain in self._advanced_session_chains(db, parent, members).values()}

    def _advanced_session_retired_originals(self, parent, members):
        """Old conversations that a registered new-session request may never archive.

        This is deliberately weaker than a close waiver: malformed/failed
        children do not resolve the old UNKNOWN or permit a successful close,
        but they must not turn a failed/cancelled close into an archive of the
        human-discussion conversation they were created to leave behind.
        """
        by_id = {row.get("request_id"): (member, row) for member, row in members
                 if member.get("kind") == "text" and isinstance(row.get("request_id"), str)}
        retired = []
        for child_member, child in members:
            marker = child.get("_advanced_session")
            original_id = child.get("_supersedes_request_id")
            if child_member.get("kind") != "text" or not isinstance(marker, dict) or not isinstance(original_id, str):
                continue
            found = by_id.get(original_id)
            if not found:
                continue
            original_member, original = found
            proof = marker
            if (original_member.get("owner") != parent.get("owner")
                    or child_member.get("owner") != parent.get("owner")
                    or original_member.get("step_ref") != child_member.get("step_ref")
                    or original.get("_product_work_key") != parent.get("key")
                    or child.get("_product_work_key") != parent.get("key")
                    or _source(original) != parent.get("source") or _source(child) != parent.get("source")
                    or proof.get("original_request_id") != original_id
                    or proof.get("child_request_id") != child.get("request_id")
                    or proof.get("original_account_identity") != original.get("provider_account_identity")
                    or proof.get("original_binding_id") != original.get("provider_binding_id")
                    or proof.get("original_conversation_id") != original.get("conversation_id")
                    or proof.get("product_work") != original.get("_product_work")
                    or proof.get("product_work") != child.get("_product_work")
                    or not original.get("conversation_id")):
                continue
            retired.append(original)
        return retired

    @staticmethod
    def _advanced_session_marker_conflict(members, retired):
        """A broken migration marker must block close, never restore old archive."""
        retired_ids = {receipt.get("request_id") for receipt in retired}
        for _member, receipt in members:
            if advanced_session_required(receipt):
                original_id = receipt.get("_supersedes_request_id")
                if not isinstance(original_id, str) or original_id not in retired_ids:
                    return True
        return False

    def _codex_rejected_retry_waivers(self, db, parent, members):
        waived = set()
        for _, receipt in members:
            chain = _codex_rejected_retry_chain(self.store, db, parent, receipt, members)
            if chain:
                waived.update(item["request_id"] for item in chain["resolved"])
        return waived

    def archive_turns_ready(self, db, child, members):
        """Check outcome and per-turn archive eligibility together."""
        parent = self.store.runtime(db, child["_product_archive_parent"])
        if not parent:
            return False
        owned = self._members(db, parent)
        # A single decision uses one snapshot of the members and the signed
        # handoff. The next claim, send guard or acknowledgement checks anew.
        resolved = None
        if parent.get("_listing_program") and parent.get("retired_sessions"):
            from services.listing_program import archived_chat_source
            resolved = archived_chat_source(self.store, db, parent)
        if parent.get("state") == "closing":
            reasons = self._reasons(db, parent, owned, parent["outcome"], resolved_chat=resolved)
            if reasons:
                raise WorkLifecycleError(reasons[0])
        waived = self._missing_node_waivers(db, parent, owned)
        waived.update(self._no_final_successor_waivers(db, parent, owned))
        waived.update(self._unsent_retry_waivers(db, parent, owned))
        waived.update(self._invalid_image_input_waivers(db, parent, owned))
        waived.update(self._codex_rejected_retry_waivers(db, parent, owned))
        waived.update(_adopted_recognition_waivers(self.store, db, parent, owned))
        waived.update(self._advanced_session_waivers(db, parent, owned))
        waived.update(_manual_followup_waivers(self.store, db, parent, owned))
        waived.update(_completed_gallery_waivers(self.store, db, parent, owned, float(self.clock())))
        waived.update(_retired_session_waivers(self.store, db, parent, owned, float(self.clock()),
                                              parent.get("outcome")))
        if resolved:
            waived.add(resolved)
        if parent.get("outcome") == "failed":
            waived.update(_failed_reconciled_no_final_waivers(
                self.store, db, parent, owned, float(self.clock())))
        from services.confirmed_terminal_attempt import completed_chain_waivers
        waived.update(completed_chain_waivers(self.store, db, parent, owned, float(self.clock())))
        from services.retired_image_handoff import resolved_originals
        for _member, receipt in owned:
            if receipt.get("_retired_image_handoff"):
                waived.update(resolved_originals(self.store, db, parent, receipt, float(self.clock())))
        for member, receipt in owned:
            if receipt.get(_CANCELLED_UNSENT_STEP) and not _cancelled_unsent_step(
                    self.store, db, parent, member, receipt):
                return False
        return not any(_blocked(receipt, members=members)
                       and (receipt.get("request_id") or receipt.get("id")) not in waived
                       for receipt in members)

    def _reasons(self, db, parent, members, outcome=None, *, failed_review=(), failed_copy=(), resolved_chat=None):
        outcome = outcome or parent.get("outcome")
        reasons = set()
        receipts = [r for _, r in members]
        chains = self._missing_node_chains(db, parent, members)
        chains.update(self._closed_missing_node_chains(db, parent, members))
        waived = set(failed_review)
        waived.update(failed_copy[:-1])
        if self._advanced_session_marker_conflict(
                members, self._advanced_session_retired_originals(parent, members)):
            reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
        valid_continues = set()
        for chain in chains.values():
            waived.update(chain[name]["request_id"] for name in ("original", "rejected"))
            valid_continues.add(chain["continue"]["request_id"])
        waived.update(self._no_final_successor_waivers(db, parent, members))
        waived.update(self._unsent_retry_waivers(db, parent, members))
        waived.update(self._invalid_image_input_waivers(db, parent, members))
        waived.update(self._codex_rejected_retry_waivers(db, parent, members))
        waived.update(_adopted_recognition_waivers(self.store, db, parent, members))
        waived.update(self._advanced_session_waivers(db, parent, members))
        waived.update(_manual_followup_waivers(self.store, db, parent, members))
        waived.update(_completed_gallery_waivers(self.store, db, parent, members, float(self.clock())))
        retired = _retired_session_waivers(self.store, db, parent, members, float(self.clock()), outcome)
        if parent.get("state") in {"failed", "completed"} and any(
                "_gallery_recognition" in r and r.get("request_id") in retired for r in receipts):
            archives = confirmed_product_archives(self.store, db, parent, parent.get("version", 1), parent.get("archive_keys"), members)
            if not archives or not any(a["last_request_id"] == parent["active_session"]["request_id"] for a in archives):
                reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
        waived.update(retired)
        from services.text_account_handoff import exhausted_listing_handoff_failure
        failed_handoff = failed_copy or (exhausted_listing_handoff_failure(
            self.store, db, parent, float(self.clock())) if outcome == "failed" else None)
        if outcome == "failed":
            waived.update(_failed_reconciled_no_final_waivers(
                self.store, db, parent, members, float(self.clock())))
        from services.confirmed_terminal_attempt import confirmed_chain_resolution, late_original_waivers
        retired_inputs = None
        if outcome == "completed" and parent.get("material_released") is True:
            from services.listing_delivery import retired_text_inputs
            retired_inputs = retired_text_inputs(parent)
        confirmed_waived, confirmed_exhausted = confirmed_chain_resolution(
            self.store, db, parent, members, float(self.clock()),
            allow_bounded_exhausted=outcome == "failed", retired_text_inputs=retired_inputs)
        waived.update(confirmed_waived)
        waived.update(late_original_waivers(self.store, db, parent, members, float(self.clock()))[0])
        if parent.get("_listing_program"):
            from services.listing_program import unused_clarification
            waived.update(unused_clarification(self.store, db, parent, members))
        # A strict quota terminal is retained for audit and old-session
        # archive, but its one proved fresh-account child resolves that exact
        # ProductWork step.  No generic error/UNKNOWN is waived here.
        delivered = set()
        if parent.get("material_released") and parent.get("state") == outcome == "completed":
            # A completed delivery is irreversible. Its verified replacement
            # chain no longer has request files for a fresh handoff replay.
            from services import listing_program as program
            plan = self.store.runtime(db, program._PROGRAM + parent["key"])
            if (plan and plan.get("delivered") and plan["id"] == parent.get("_listing_program")
                    and plan["owner"] == parent["owner"] and program._program_members(plan) == parent["members"]):
                delivered = {rid for entry in plan["turns"] for rid in program._turn_ids(entry)
                             if rid != entry.get("winner_id", entry["rid"])}
        by_id = {(row.get("request_id") or row.get("id")): row for _member, row in members}
        for _member, child in members:
            original_id = child.get("_completion_of")
            root = by_id.get(original_id)
            if root and (quota := _quota_failover_chain(self.store, db, parent, root, child, members)):
                waived.update(item["id"] for item in quota["exhausted"])
        from services.retired_image_handoff import resolved_originals
        for _member, child in members:
            if child.get("_retired_image_handoff"):
                waived.update(resolved_originals(self.store, db, parent, child, float(self.clock())))
        for member, old in members:
            if member["kind"] == "image" and any(_completed_image_replaces_unsent(
                    self.store, parent, member, old, cm, child) for cm, child in members if cm["kind"] == "image"):
                waived.add(member["request_id"])
        from services.text_task_service import TextTaskService
        for member, receipt in members:
            receipt_id = receipt.get("request_id") or receipt.get("id")
            if (receipt_id in delivered and receipt.get("upstream_unfinished") is False
                    and receipt.get("_listing_program") == parent["_listing_program"]
                    and not any(receipt.get(k) for k in ("_executing", "_turn_reserved", "_recovery_paused", "_send_hold"))):
                continue
            cancelled_unsent = _cancelled_unsent_step(self.store, db, parent, member, receipt)
            if receipt.get(_CANCELLED_UNSENT_STEP) and not cancelled_unsent:
                reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
                continue
            if cancelled_unsent:
                continue
            if outcome == "cancelled" and _unsent(receipt):
                continue
            # A registered C is never an ordinary successful tail.  If one of
            # its R/P/A4 facts changes later, retain the product rather than
            # silently choosing the normal max-sequence archive target.
            if (receipt.get(TextTaskService.MISSING_NODE_RETRY_FIELD)
                    and receipt_id not in valid_continues):
                reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
            # The completed-read proof also accepts inactive parents. The
            # ordinary replacement check below requires active permission.
            replaced = bool(resolved_chat and receipt_id == resolved_chat and member["kind"] == "text"
                            and receipt.get("status") == "failed" and admission_control(parent)["state"] == "active")
            if not replaced:
                replaced = _rejected_chat_replaced(self.store, db, member["owner"], receipt, members)
            if not replaced and receipt_id not in waived and _unresolved(receipt, receipts):
                reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
            status = receipt.get("status")
            if outcome == "completed" and status not in {"succeeded", "success"}:
                if not (replaced or receipt_id in waived
                        or status in {"unknown", "failed", "error"} and not _unresolved(receipt, receipts)
                        and (receipt.get("upstream_outcome") == "unknown" or receipt.get("upstream_unfinished"))):
                    reasons.add("PRODUCT_WORK_RESULT_REQUIRED")
            if (outcome in {"failed", "cancelled"} and receipt_id not in waived
                    and status not in {"succeeded", "success", "failed", "error", "cancelled"}):
                reasons.add("PRODUCT_WORK_TURN_UNFINISHED")
        # A trusted listing caller may save a business review rejection after
        # every Provider result was saved; the business skip is its own outcome.
        text_result = _saved_current_session_result
        if outcome == "failed" and parent.get("material_released") is True:
            from services.listing_delivery import retired_review_delivery
            if retired_review_delivery(parent, members):
                text_result = _retired_session_result
        business_failed_after_success = outcome == "failed" and bool(members) and all(
            text_result(receipt) if member["kind"] == "text" else
            _saved_current_image_result(receipt) if member["kind"] == "image" else False
            for member, receipt in members)
        if (outcome == "failed" and not confirmed_exhausted and not failed_handoff
                and not business_failed_after_success
                and not any(r.get("status") in {"failed", "error"} for r in receipts)):
            reasons.add("PRODUCT_WORK_FAILURE_REQUIRED")
        for kind, owner, rid, receipt in self.store.conversation_receipts(db, receipts):
            if any(_same_conversation(receipt, own) for own in receipts):
                if receipt.get("_product_work_key") != parent["key"]:
                    # Archiving even another owner's completed conversation is
                    # outside this parent. Adoption must include exact originals.
                    reasons.add("PRODUCT_WORK_CONVERSATION_CONFLICT")
        return sorted(reasons, key=lambda reason: (reason != "PRODUCT_WORK_TURN_UNFINISHED", reason))

    def _projection(self, db, parent):
        members = self._members(db, parent, saved_turns="read")
        control = product_lifecycle(parent)["admission_control"]
        # GET remains read-only, but must not report a completed pause lease as
        # live.  The next admission transaction persists this same transition.
        if (control["state"] == "pausing"
                and not any(_live_product_claim(receipt, float(self.clock())) for _member, receipt in members)):
            control = {**control, "state": "paused", "slot_held": False}
        archives = [self.store.runtime(db, key) for key in parent.get("archive_keys", [])]
        confirmed = sum(bool(row and (row.get("archive") or {}).get("status") == "confirmed") for row in archives)
        reasons = self._reasons(db, parent, members)
        if parent["state"] == "closing" and confirmed != len(archives):
            reasons.append("PRODUCT_WORK_ARCHIVE_PENDING")
        projected_members = []
        for member, receipt in members:
            item = {"kind": member["kind"], "request_id": member["request_id"],
                    "step_ref": member["step_ref"], "status": receipt.get("status")}
            if member["kind"] == "text" and receipt.get(_CANCELLED_UNSENT_STEP):
                row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                 (member["owner"], member["request_id"])).fetchone()
                if row:
                    proof = cancelled_unsent_public(self.store, db, member["owner"], row[0], receipt)
                    if proof:
                        item["cancelled_unsent"] = proof
            projected_members.append(item)
        return {"protocol": "product-work-v1", "product_ref": parent["product_ref"], "state": parent["state"],
                "version": parent.get("version", 1),
                **({"active_session": {key: parent["active_session"][key]
                    for key in ("request_id", "client_conversation_id", "product_version", "session_epoch")}}
                   if isinstance(parent.get("active_session"), dict) else {}),
                "retired_sessions": [{"request_id": row["request_id"],
                    "archive_status": row["archive_status"],
                    **({"archive_error_code": row["archive_error_code"]}
                       if row.get("archive_error_code") else {})}
                    for row in parent.get("retired_sessions", []) if isinstance(row, dict)],
                "slot_held": bool(parent["slot_held"]), "results_saved": bool(parent.get("results_saved")),
                "outcome": parent.get("outcome"), "cleanup_pending": bool(parent.get("cleanup_pending")),
                "admission_control": control,
                "members": projected_members,
                "archive": {"total": len(archives), "confirmed": confirmed, "pending": len(archives) - confirmed},
                "blocked_reasons": sorted(set(reasons))}

    def get(self, identity, product_ref):
        # A product projection spans parent, member and conflict receipts.  Hold
        # one deferred snapshot for those reads, but never acquire the store's
        # writer transaction merely to render it.  `query_only` applies only to
        # this short-lived connection; schema initialization happens before it.
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                return self._projection(db, self._load(db, identity, product_ref))
            finally:
                # End an explicit read transaction before connection teardown on
                # both the normal and exceptional paths.
                if db.in_transaction:
                    db.rollback()

    def get_admission(self, identity, product_ref):
        """Read the real CAS version without treating a missing member as healthy work."""
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                parent = self._load(db, identity, product_ref)
                _members, missing = self._admission_members(db, parent)
                return self._admission_projection(parent, complete=not missing)
            finally:
                if db.in_transaction:
                    db.rollback()

    def archive_retired_session(self, identity, product_ref, request_id, expected_version):
        """Archive only a replaced physical chat after its saved successor succeeds.

        The receipt and the ProductWork stay intact. A lost upstream answer
        leaves a durable pending claim; retry reads the same chat's archive
        state through the existing cursor-fenced archive operation.
        """
        if type(expected_version) is not int or expected_version < 1:
            raise WorkLifecycleError("PRODUCT_WORK_VERSION_INVALID", 400)
        _ref(request_id)
        now = float(self.clock())
        with self.store.transaction() as db:
            parent = self._load(db, identity, product_ref)
            if parent.get("version", 1) != expected_version or parent.get("state") not in {"queued", "active"}:
                raise WorkLifecycleError("PRODUCT_WORK_VERSION_CONFLICT")
            retired = [row for row in parent.get("retired_sessions", [])
                       if isinstance(row, dict) and row.get("request_id") == request_id]
            if len(retired) != 1 or not isinstance(parent.get("active_session"), dict):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            row = retired[0]
            if row.get("archive_status") == "confirmed":
                return self._projection(db, parent)
            active = parent["active_session"]
            owned = self._members(db, parent)
            by_id = {member["request_id"]: member["kind"] for member, _receipt in owned}
            kind = by_id.get(active["request_id"])
            if kind not in {"text", "image"} or by_id.get(request_id) != kind:
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY")
            current = self.store.read_receipt(db, kind, parent["owner"], active["request_id"])
            old = self.store.read_receipt(db, kind, parent["owner"], request_id)
            if kind == "image":
                from services.confirmed_terminal_attempt import confirmed_chain_resolution, attempt_id, FIELD
                resolved, _exhausted = confirmed_chain_resolution(
                    self.store, db, parent, owned, now)
                old_marker = (old or {}).get(FIELD) or {}
                root_id = old_marker.get("root_request_id") or request_id
                old_ordinal = old_marker.get("ordinal", 0)
                if type(old_ordinal) is not int:
                    raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY")
                if active["request_id"] not in {attempt_id(parent["owner"], "image", root_id, n)
                                                     for n in (1, 2)}:
                    raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY")
                candidates = [receipt for member, receipt in owned
                    if member["kind"] == "image" and _saved_current_image_result(receipt)
                    and (receipt.get(FIELD) or {}).get("root_request_id") == root_id
                    and (receipt.get(FIELD) or {}).get("proof_kind") == "bounded_no_image"
                    and type((receipt.get(FIELD) or {}).get("ordinal")) is int
                    and (receipt.get(FIELD) or {})["ordinal"] > old_ordinal
                    and current and all(receipt.get(field) == current.get(field) and current.get(field)
                        for field in ("client_conversation_id", "provider_binding_id",
                                      "provider_account_identity", "conversation_id"))]
                if len(candidates) == 1:
                    current = candidates[0]
                result_saved = len(candidates) == 1 and request_id in resolved
            else:
                from services.text_account_handoff import exhausted_listing_handoff_failure
                failed_chain = exhausted_listing_handoff_failure(self.store, db, parent, now)
                result_saved = (_saved_current_session_result(current)
                    or bool(failed_chain and request_id in failed_chain[:-1]
                            and failed_chain[-1] == active["request_id"]))
            if (not current or not old or current.get("_product_work_key") != parent["key"]
                    or old.get("_product_work_key") != parent["key"]
                    or current.get("client_conversation_id") != active.get("client_conversation_id")
                    or current.get("provider_binding_id") != active.get("provider_binding_id")
                    or current.get("provider_account_identity") != active.get("provider_account_identity")
                    or old.get("client_conversation_id") != row.get("client_conversation_id")
                    or not result_saved or (_claims(old) if kind == "image"
                                            else _retired_session_claim(self.store, db, parent, old, current, now))):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY")
            gallery_chain = None
            if kind == "text":
                from services.text_account_handoff import gallery_archive_chain
                from services.conversation_binding_service import ConversationBindingError
                try:
                    gallery_chain = gallery_archive_chain(self.store, db, parent, old, current, now)
                except (ConversationBindingError, ValueError, KeyError, TypeError, OSError):
                    raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY") from None
            if not all(isinstance(old.get(key), str) and old[key] for key in (
                    "provider_binding_id", "provider_account_identity", "conversation_id",
                    "client_conversation_id", "parent_message_id" if gallery_chain != () else "request_message_id")):
                row["archive_status"] = "cursor_unavailable"
                _save(self.store, db, parent)
                return self._projection(db, parent)
            if (old["provider_account_identity"] == current.get("provider_account_identity")
                    and old["conversation_id"] == current.get("conversation_id")):
                raise WorkLifecycleError("PRODUCT_WORK_SESSION_CONFLICT")
            claim = row.get("archive_claim")
            if isinstance(claim, dict) and type(claim.get("until")) in (int, float) and claim["until"] > now:
                raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_IN_FLIGHT")
            nonce = str(uuid.uuid4())
            row["archive_claim"] = {"nonce": nonce, "until": now + 600}
            row["archive_status"] = "in_flight"
            row["archive_requested_at"] = row.get("archive_requested_at") or now
            _save(self.store, db, parent)
        from services.conversation_binding_service import conversation_binding_service
        success = False
        failure_code = None
        try:
            with locking_product_conversations([old], budget_seconds=300):
                with self.store.connect() as db:
                    db.execute("PRAGMA query_only=ON")
                    latest = self.store.read_receipt(db, kind, parent["owner"], request_id)
                    latest_parent = self.store.runtime(db, parent["key"])
                    if (not latest or any(latest.get(key) != old.get(key) for key in (
                            "provider_binding_id", "provider_account_identity", "conversation_id",
                            "client_conversation_id", "parent_message_id"))
                            or not latest_parent or (next((entry for entry in
                                latest_parent.get("retired_sessions", []) if entry.get("request_id") == request_id),
                                {}).get("archive_claim") or {}).get("nonce") != nonce):
                        raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
                    options = {}
                    if gallery_chain is not None:
                        child = self.store.read_receipt(db, kind, parent["owner"], active["request_id"])
                        if (latest != old or child != current or latest_parent.get("active_session") != active
                                or latest_parent.get("version", 1) != expected_version
                                or gallery_archive_chain(self.store, db, latest_parent, latest, child,
                                                         float(self.clock())) != gallery_chain):
                            raise WorkLifecycleError("PRODUCT_WORK_SESSION_NOT_READY")
                        options["gallery_chain"] = gallery_chain
                result = conversation_binding_service.set_archived(old, True, **options)
                success = result.get("archived") is True
        except Exception as exc:
            # The upstream PATCH may have succeeded even when its response was
            # lost. Preserve pending and use a later exact-chat readback.
            failure_code = getattr(exc, "code", None) or "PRODUCT_WORK_ARCHIVE_UNCONFIRMED"
        with self.store.transaction() as db:
            parent = self._load(db, identity, product_ref)
            rows = [item for item in parent.get("retired_sessions", [])
                    if isinstance(item, dict) and item.get("request_id") == request_id]
            if len(rows) != 1 or (rows[0].get("archive_claim") or {}).get("nonce") != nonce:
                raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
            row = rows[0]
            row.pop("archive_claim", None)
            row["archive_status"] = "confirmed" if success else "pending"
            if not success:
                row["archive_error_code"] = failure_code or "PRODUCT_WORK_ARCHIVE_UNCONFIRMED"
            else:
                row.pop("archive_error_code", None)
            if success:
                row["archive_confirmed_at"] = float(self.clock())
            _save(self.store, db, parent)
            return self._projection(db, parent)

    def cancel_step(self, identity, product_ref, request_id, expected_version):
        if type(expected_version) is not int or expected_version < 1:
            raise WorkLifecycleError("PRODUCT_WORK_VERSION_INVALID", 400)
        _ref(request_id)
        with self.store.transaction() as db:
            parent = self._load(db, identity, product_ref)
            version = parent.get("version", 1)
            if version != expected_version:
                raise WorkLifecycleError("PRODUCT_WORK_VERSION_CONFLICT")
            members = self._members(db, parent)
            selected = next(((member, receipt) for member, receipt in members
                             if member["kind"] == "text" and member["request_id"] == request_id), None)
            if not selected:
                raise WorkLifecycleError("PRODUCT_WORK_REQUEST_NOT_FOUND", 404)
            member, receipt = selected
            if _cancelled_unsent_step(self.store, db, parent, member, receipt, allow_historical=False):
                result = self._projection(db, parent)
                row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                 (member["owner"], member["request_id"])).fetchone()
                proof = cancelled_unsent_public(self.store, db, member["owner"], row[0], receipt) if row else None
                if proof:
                    result["cancelled_unsent"] = proof
                return result
            if parent.get("state") not in {"queued", "active"}:
                raise WorkLifecycleError("PRODUCT_WORK_NOT_ACTIVE")
            if receipt.get(_CANCELLED_UNSENT_STEP):
                raise WorkLifecycleError("PRODUCT_WORK_CANCEL_STEP_PROOF_INVALID")
            if not _cancel_unsent_eligible(receipt):
                raise WorkLifecycleError("PRODUCT_WORK_CANCEL_STEP_NOT_UNSENT")
            if (receipt.get("request_id") != member["request_id"]
                    or receipt.get("_product_work") != _metadata(parent, member["step_ref"])):
                raise WorkLifecycleError("PRODUCT_WORK_CANCEL_STEP_INPUT_INVALID")
            row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (member["owner"], member["request_id"])).fetchone()
            if not row or not _input_matches_cancelled_member(self.store, member["owner"], member, receipt, row[0]):
                raise WorkLifecycleError("PRODUCT_WORK_CANCEL_STEP_INPUT_INVALID") from None
            record_unsent_cancellation(self.store, db, parent, receipt, row[0], self.clock())
            result = self._projection(db, parent)
            result["cancelled_unsent"] = cancelled_unsent_public(self.store, db, member["owner"], row[0], receipt)
            return result

    def resume(self, identity, product_ref, expected_version):
        """Reopen a saved, archived product without sending or reserving a turn.

        The physical lock is shared with archive execution and attachment. A
        delayed archive worker must revalidate its old parent version under
        that lock before it can touch the original conversation.
        """
        if type(expected_version) is not int or expected_version < 1:
            raise WorkLifecycleError("PRODUCT_WORK_VERSION_INVALID", 400)

        def scope(db, parent):
            receipts = [receipt for _, receipt in self._members(db, parent)]
            return _physical_lock_keys(receipts), [tuple(receipt.get(k) for k in (
                "provider_binding_id", "client_conversation_id", "provider_account_identity", "conversation_id"))
                for receipt in receipts]

        with self.store.connect() as db:
            expected_scope = scope(db, self._load(db, identity, product_ref))
        lock_receipts = [{"provider_account_identity": account, "conversation_id": conversation}
                         for account, conversation in expected_scope[0]]
        with locking_product_conversations(lock_receipts):
            with self.store.transaction() as db:
                parent = self._load(db, identity, product_ref)
                version = parent.get("version", 1)
                # A repeated request observes its already-created cycle even
                # after that cycle closes. It must never reopen it again.
                if version == expected_version + 1 and parent.get("resumed_from_version") == expected_version:
                    return self._projection(db, parent)
                if version != expected_version:
                    raise WorkLifecycleError("PRODUCT_WORK_VERSION_CONFLICT")
                if parent.get("material_released"):
                    raise WorkLifecycleError("LISTING_PROGRAM_MATERIAL_RELEASED", 410)
                if parent["state"] != "completed" or parent.get("outcome") != "completed":
                    raise WorkLifecycleError("PRODUCT_WORK_RESUME_NOT_COMPLETED")
                if parent.get("results_saved") is not True:
                    raise WorkLifecycleError("PRODUCT_WORK_RESULTS_SAVE_REQUIRED")
                if scope(db, parent) != expected_scope:
                    raise WorkLifecycleError("PRODUCT_WORK_BINDING_CHANGED")
                members = self._members(db, parent)
                reasons = self._reasons(db, parent, members, "completed")
                if reasons:
                    raise WorkLifecycleError(reasons[0])
                keys = parent.get("archive_keys", [])
                archives = confirmed_product_archives(self.store, db, parent, version, keys, members)
                if (parent.get("cleanup_pending") or parent.get("slot_held")
                        or not keys and any(r.get("conversation_id") for _, r in members)
                        or archives is None):
                    raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_PENDING")
                parent.setdefault("previous_closures", []).append({"version": version, **{
                    key: parent.get(key) for key in ("outcome", "results_saved", "results_saved_at",
                                                     "archive_keys", "updated_at")},
                    "members": [dict(member) for member in parent["members"]]})
                # Reopening preserves lifecycle/physical ownership.  It
                # creates no admission reservation: the queued successor must
                # reacquire that independently in PoolAdmission's claim.
                control = admission_control(parent)
                parent.update(version=version + 1, resumed_from_version=version, state="active",
                              slot_held=True, results_saved=False, outcome=None, cleanup_pending=False,
                              admission_control={**control, "state": "active", "slot_held": False},
                              archive_keys=[], updated_at=float(self.clock()))
                parent.pop("results_saved_at", None)
                _save(self.store, db, parent)
                return self._projection(db, parent)

    def adopt(self, identity, product_ref, members):
        source, owner = require_product_source(identity), str(identity["id"])
        _ref(product_ref)
        if not isinstance(members, list) or not members:
            raise WorkLifecycleError("PRODUCT_WORK_MEMBERS_INVALID", 400)
        seen = set()
        for member in members:
            if (not isinstance(member, dict) or set(member) != {"kind", "request_id", "step_ref"}
                    or member["kind"] not in {"text", "image"}):
                raise WorkLifecycleError("PRODUCT_WORK_MEMBERS_INVALID", 400)
            _ref(member["request_id"])
            _ref(member["step_ref"])
            identity_key = member["kind"], member["request_id"]
            if identity_key in seen:
                raise WorkLifecycleError("PRODUCT_WORK_MEMBERS_INVALID", 400)
            seen.add(identity_key)

        def originals(db):
            rows = []
            for member in members:
                receipt = self.store.read_receipt(db, member["kind"], owner, member["request_id"])
                if not receipt:
                    raise WorkLifecycleError("PRODUCT_WORK_REQUEST_NOT_FOUND", 404)
                if _source(receipt) != source:
                    raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT", 403)
                rows.append(receipt)
            return rows

        def lock_scope(db, rows):
            # Include alternate saved bindings for the same physical conversation
            # so a legacy archive through an alias cannot race ownership adoption.
            related = rows + [r for _, _, _, r in self.store.conversation_receipts(db, rows)
                              if any(_same_conversation(r, own) for own in rows)]
            keys = _physical_lock_keys(related)
            anchors = [tuple(r.get(k) for k in ("provider_binding_id", "client_conversation_id",
                                               "provider_account_identity", "conversation_id")) for r in rows]
            return sorted(keys), anchors

        # Match raw archive/first attachment: physical lifecycle lock, then
        # optional legacy cursor lock, then SQLite. Never wait inside SQLite.
        with self.store.connect() as db:
            expected_scope = lock_scope(db, originals(db))
        lock_receipts = [{"provider_account_identity": account, "conversation_id": conversation}
                         for account, conversation in expected_scope[0]]
        with locking_product_conversations(lock_receipts):
            with self.store.transaction() as db:
                current = originals(db)
                if lock_scope(db, current) != expected_scope:
                    raise WorkLifecycleError("PRODUCT_WORK_BINDING_CHANGED")
                parent = None
                for member, receipt in zip(members, current):
                    rid, step = member["request_id"], member["step_ref"]
                    parent = ensure_product_work(self.store, db, member["kind"], owner, rid, receipt,
                        {"product_ref": product_ref, "step_ref": step}, source=source)
                    if (not _unsent(receipt) and not _rejected_without_conversation(member["kind"], receipt)
                            and parent["state"] in {"queued", "active"}):
                        # This is lifecycle/physical ownership evidence only.
                        # Adoption never reserves the new product-capacity
                        # marker; a future send claims it atomically.
                        parent.update(state="active", slot_held=True)
                        _save(self.store, db, parent)
                    self.store.write_receipt(db, member["kind"], owner, rid, receipt)
                return self._projection(db, parent)

    def close(self, identity, product_ref, results_saved=True, outcome="completed", expected_version=None,
              adopted_recognition_rejections=None, failed_review_resume=None, failed_copy_result=None):
        return self._close(identity, product_ref, results_saved, outcome, expected_version,
                           adopted_recognition_rejections, failed_review_resume, failed_copy_result)

    def deliver(self, identity, **request):
        from services.listing_delivery import release_work_material
        try:
            return release_work_material(self, identity, **request)
        except WorkLifecycleError:
            raise
        except BlockingIOError:
            raise WorkLifecycleError("LISTING_DELIVERY_BUSY", 503) from None
        except (OSError, ValueError, KeyError, TypeError):
            raise WorkLifecycleError("LISTING_DELIVERY_INPUT_REQUIRED") from None

    def _close(self, identity, product_ref, results_saved=True, outcome="completed", expected_version=None,
               adopted_recognition_rejections=None, failed_review_resume=None, failed_copy_result=None,
               *, saved_program=None):
        if outcome not in {"completed", "failed", "cancelled"}:
            raise WorkLifecycleError("PRODUCT_WORK_OUTCOME_INVALID", 400)
        if results_saved is not True:
            raise WorkLifecycleError("PRODUCT_WORK_RESULTS_SAVE_REQUIRED", 400)
        if expected_version is not None and (type(expected_version) is not int or expected_version < 1):
            raise WorkLifecycleError("PRODUCT_WORK_VERSION_INVALID", 400)
        if failed_review_resume is not None and (expected_version is None or outcome != "failed"):
            raise WorkLifecycleError("PRODUCT_WORK_CLOSE_CONFLICT")
        if failed_copy_result is not None and (expected_version is None or outcome != "failed"
                or failed_review_resume is not None or not isinstance(failed_copy_result, dict)):
            raise WorkLifecycleError("PRODUCT_WORK_CLOSE_CONFLICT")
        adopted = _adopted_recognition_input(adopted_recognition_rejections)
        if adopted is not None and outcome != "completed":
            raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID", 400)
        with ExitStack() as authority, self.store.transaction() as db:
            resolved_chat = None
            if saved_program is None:
                parent = self._load(db, identity, product_ref)
            else:
                from services.listing_program import archive_parent
                if identity is not None or outcome != "completed" or product_ref != saved_program["ref"]:
                    raise WorkLifecycleError("LISTING_PROGRAM_CONFLICT")
                parent, resolved_chat = archive_parent(self.store, db, saved_program)
            version = parent.get("version", 1)
            if expected_version is None and version > 1:
                raise WorkLifecycleError("PRODUCT_WORK_VERSION_REQUIRED")
            if expected_version is not None and expected_version != version:
                raise WorkLifecycleError("PRODUCT_WORK_VERSION_CONFLICT")
            if parent.get("_listing_program") and outcome == "completed":
                progress = self.store.runtime(db, "listing_program:" + parent["key"])
                if (not progress or progress["id"] != parent["_listing_program"]
                        or progress["status"] not in ("completed", "skipped")):
                    raise WorkLifecycleError("LISTING_PROGRAM_ACTIVE")
            if parent.get("_listing_series") and outcome == "completed":
                raise WorkLifecycleError("PROCUREMENT_SERIES_ACTIVE")
            members = None
            failed_copy = ()
            if failed_copy_result is not None:
                members = self._members(db, parent, saved_turns="close")
                failed_copy = _failed_copy_turns(self.store, db, parent, members,
                                                 float(self.clock()), failed_copy_result)
                if not failed_copy:
                    raise WorkLifecycleError("PRODUCT_WORK_CLOSE_CONFLICT")
            existing = parent.get("adopted_recognition_rejections")
            if adopted is not None and existing is not None and adopted != existing:
                raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_CONFLICT")
            if parent.get("outcome"):
                if adopted is not None and existing is None:
                    raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_CONFLICT")
                if parent["outcome"] != outcome or parent["results_saved"] != results_saved:
                    raise WorkLifecycleError("PRODUCT_WORK_CLOSE_CONFLICT")
                if failed_review_resume is not None:
                    from services.text_account_handoff import failed_review_resume_at
                    child_id = (parent.get("active_session") or {}).get("request_id")
                    child = self.store.read_receipt(db, "text", parent["owner"], child_id)
                    if (not child or failed_review_resume != {"request_id": child_id,
                            "resumed_at": failed_review_resume_at(child, float(self.clock()))}):
                        raise WorkLifecycleError("PRODUCT_WORK_CLOSE_CONFLICT")
                # An interrupted cleanup may leave a prefix of local inputs.
                # A repeated close can retire those files without replaying any turn.
                self.store.retire_completed_inputs(db, parent)
                return self._projection(db, parent)
            if adopted is not None:
                parent["adopted_recognition_rejections"] = adopted
            if members is None:
                members = self._members(db, parent, saved_turns="close")
            if adopted is not None and len(_adopted_recognition_waivers(self.store, db, parent, members)) != len(adopted):
                raise WorkLifecycleError("PRODUCT_WORK_RECOGNITION_PROOF_INVALID")
            failed_review = set()
            if failed_review_resume is not None:
                failed_review = _failed_review_turns(
                    self.store, db, parent, members, float(self.clock()), failed_review_resume)
                if not failed_review:
                    raise WorkLifecycleError("PRODUCT_WORK_TURN_UNFINISHED")
            reasons = self._reasons(db, parent, members, outcome, failed_review=failed_review,
                                    failed_copy=failed_copy, resolved_chat=resolved_chat)
            if reasons:
                raise WorkLifecycleError(reasons[0])
            targets = {}
            chains = self._missing_node_chains(db, parent, members)
            invalid_image_chains = self._invalid_image_input_chains(db, parent, members)
            advanced_chains = self._owned_advanced_successor_chains(db, parent, members)
            advanced_session_chains = self._advanced_session_chains(db, parent, members)
            retired_advanced_session_originals = self._advanced_session_retired_originals(parent, members)
            chain_member_ids = set()
            advanced_chain_members = {}
            advanced_session_members = {}
            special_targets = {}
            members_by_identity = {(member["kind"], member["request_id"]): (member, receipt)
                                   for member, receipt in members}
            for chain in chains.values():
                chain_member_ids.update(("text", chain[name]["request_id"])
                                        for name in ("original", "rejected", "continue"))
                chain_member_ids.add(("image", chain["image"]["id"]))
                archive_member, archive = chain["archive_member"], chain["archive"]
                chain_member_ids.add((archive_member["kind"], archive_member["request_id"]))
                canonical = (archive["provider_account_identity"], archive["conversation_id"])
                target = archive_member["kind"], archive_member["request_id"]
                if canonical in special_targets and special_targets[canonical] != target:
                    raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
                special_targets[canonical] = target
            for chain in invalid_image_chains.values():
                # Only replace the failed original in the ordinary latest-member
                # selection. Later normal product steps on this conversation
                # must still win their established sequence comparison.
                chain_member_ids.add(("text", chain["original"]["request_id"]))
            for chain in advanced_chains.values():
                archive_member, archive = chain["archive_member"], chain["archive"]
                for item in (chain["original"], chain["successor"]):
                    identity = ("text", item["request_id"])
                    chain_member_ids.add(identity)
                    advanced_chain_members[identity] = chain
                for member, item in zip(chain.get("tail_members", []), chain["tail"]):
                    identity = (member["kind"], item.get("request_id") or item.get("id"))
                    chain_member_ids.add(identity)
                    advanced_chain_members[identity] = chain
                for canonical, (archive_member, archive) in _advanced_archive_tails(chain, members).items():
                    target = archive_member["kind"], archive_member["request_id"]
                    if canonical in special_targets and special_targets[canonical] != target:
                        raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
                    special_targets[canonical] = target
            for chain in advanced_session_chains.values():
                archive_member, archive = chain["archive_member"], chain["archive"]
                for item in chain["members"]:
                    advanced_session_members[("text", item["request_id"])] = chain
                canonical = archive["provider_account_identity"], archive["conversation_id"]
                target = archive_member["kind"], archive_member["request_id"]
                if canonical in special_targets and special_targets[canonical] != target:
                    raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
                special_targets[canonical] = target
            chains.update(advanced_chains)
            chains.update(invalid_image_chains)
            from services.confirmed_terminal_attempt import late_original_waivers
            _, late_unsent = late_original_waivers(self.store, db, parent, members, float(self.clock()))
            if parent.get("_listing_program"):
                from services.listing_program import unused_clarification
                late_unsent.update(unused_clarification(self.store, db, parent, members))
            adopted_waived = _adopted_recognition_waivers(self.store, db, parent, members)
            retired_waived = _retired_session_waivers(self.store, db, parent, members,
                                                      float(self.clock()), outcome)
            from services.text_account_handoff import exhausted_listing_handoff_failure
            failed_handoff = (exhausted_listing_handoff_failure(
                self.store, db, parent, float(self.clock())) if outcome == "failed" else None)
            unarchivable_failed_turns = set(failed_handoff or ())
            retired_archived = [receipt for member, receipt in members
                if member["request_id"] in retired_waived and any(
                    isinstance(row, dict) and row.get("archive_status") == "confirmed"
                    and row.get("request_id") == member["request_id"]
                    and row.get("client_conversation_id") == receipt.get("client_conversation_id")
                    for row in parent.get("retired_sessions", []))]
            for member, receipt in members:
                identity = member["kind"], member["request_id"]
                if member["request_id"] in adopted_waived:
                    continue
                session_chain = advanced_session_members.get(identity)
                if session_chain:
                    member, receipt = members_by_identity[(session_chain["archive_member"]["kind"],
                                                           session_chain["archive_member"]["request_id"])]
                elif any(_same_conversation(receipt, original)
                         for original in retired_advanced_session_originals):
                    # The old physical session can contain a completed gallery
                    # and non-product human discussion. Retain all receipts and
                    # ownership, but never turn this product close into an
                    # archive mutation of that conversation.
                    continue
                elif any(_same_conversation(receipt, original)
                         for original in retired_archived):
                    # Its explicit per-session archive already has a confirmed
                    # readback.  Do not request the same physical archive again.
                    continue
                if identity in chain_member_ids:
                    chain = chains.get(receipt.get("request_id"))
                    if chain is None:
                        chain = advanced_chain_members.get(identity)
                    if not chain:
                        continue
                    if chain.get("advanced_by_own_successor"):
                        physical = receipt["provider_account_identity"], receipt["conversation_id"]
                        member, receipt = _advanced_archive_tails(chain, members)[physical]
                    else:
                        member, receipt = members_by_identity[(chain["archive_member"]["kind"],
                                                               chain["archive_member"]["request_id"])]
                if _cancelled_unsent_step(self.store, db, parent, member, receipt):
                    continue
                if member["request_id"] in late_unsent:
                    continue
                if _unsent(receipt) and outcome == "cancelled":
                    receipt.update(status="cancelled", error_code="PRODUCT_WORK_CANCELLED")
                    self.store.write_receipt(db, member["kind"], member["owner"], member["request_id"], receipt)
                conversation = receipt.get("conversation_id")
                if conversation:
                    account = receipt.get("provider_account_identity") or receipt.get("provider_binding_id")
                    if not account or not receipt.get("provider_binding_id"):
                        raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_REQUIRED")
                    from services.account_exit import archived_exit
                    from services.account_state_lock import AccountStateBusy
                    try:
                        departed = archived_exit(self.store, db, receipt, commit=authority)
                    except AccountStateBusy:
                        raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_AUTHORITY_BUSY", 503) from None
                    if departed:
                        # This exact product session was archived and reread
                        # before removal. Never reacquire a deleted login.
                        continue
                    if receipt.get("_retired_image_reservation"):
                        # A returned old identity cannot be silently used to
                        # re-archive a session already retired for the child.
                        raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_AUTHORITY_CHANGED")
                    canonical = next((key for key, (_, other) in targets.items() if _same_conversation(receipt, other)),
                                     (account, conversation))
                    if canonical in special_targets and (member["kind"], member["request_id"]) != special_targets[canonical]:
                        continue
                    previous = targets.get(canonical)
                    if (canonical in special_targets or previous is None
                            or receipt.get("_sequence", 0) > previous[1].get("_sequence", 0)):
                        targets[canonical] = member, receipt
                elif _codex_product_bridge(receipt):
                    continue
                elif _rejected_chat_replaced(self.store, db, member["owner"], receipt, members):
                    continue
                elif (member["kind"] == "text" and member["request_id"] in unarchivable_failed_turns
                      and not _claims(receipt) and not receipt.get("conversation_id")
                      and not receipt.get("parent_message_id")
                      and receipt.get("_submission_started") is True):
                    # The exact exhausted failed chain has no physical Chat
                    # for this turn.  Keep its UNKNOWN receipt and do not
                    # invent an archive target.
                    continue
                elif (receipt.get("_submission_started") or receipt.get("upstream_submission_started")
                      or receipt.get("upstream_outcome") not in {"not_sent", "not_submitted"}
                      and not (outcome == "cancelled" and receipt.get("status") == "cancelled")):
                    raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_REQUIRED")
            now = float(self.clock())
            control = admission_control(parent)
            # AI completion releases product admission before archive or later
            # publication work.  The lifecycle slot stays intact until the
            # existing archive closeout decides otherwise.
            self.store.invalidate_product_tail(db, parent)
            if parent.get("_listing_program") and outcome != "completed":
                from services.listing_program import stop_program
                stop_program(self.store, db, parent, outcome)
            if parent.pop("_listing_series", None):
                db.execute("DELETE FROM task_runtime WHERE name=?", ("listing_series:" + parent["key"],))
            parent.update(state="closing", outcome=outcome, results_saved=True, results_saved_at=now,
                          cleanup_pending=bool(targets), updated_at=now,
                          admission_control={**control, "slot_held": False})
            for canonical, (member, receipt) in targets.items():
                archive_identity = [parent["key"], canonical]
                if version > 1:
                    archive_identity.append(version)
                digest = hashlib.sha256(json.dumps(archive_identity).encode()).hexdigest()
                key = "work:product_archive:" + digest
                child = {"key": key, "_product_archive_parent": parent["key"], "kind": member["kind"],
                         "_product_archive_version": version,
                         "owner": member["owner"], "last_request_id": member["request_id"], "work_ref": canonical[1],
                         "target": {k: receipt.get(k) for k in ("provider_binding_id", "provider_account_identity", "conversation_id")},
                         "state": "completed", "slot_held": False, "version": version, "updated_at": now,
                         "archive": {"status": "pending", "desired": True, "version": version, "request_id": member["request_id"],
                                     "requested_at": now, "next_at": now, "attempts": 0}}
                self.store.set_runtime(db, key, child)
                parent["archive_keys"].append(key)
            if not targets:
                parent.update(state=outcome, slot_held=False, cleanup_pending=False)
                self.store.retire_completed_inputs(db, parent)
            _save(self.store, db, parent)
            # The internal program close has no projection consumer. The
            # ordinary interactive close still returns the full updated view.
            result = None if saved_program is not None else self._projection(db, parent)
        admission = getattr(self.text, "admission", None)
        if admission:
            admission.wake()
        return result

    def admission_control(self, identity, product_ref, paused, expected_version):
        """CAS pause/resume for admission only; never sends or reserves a turn."""
        if type(paused) is not bool or type(expected_version) is not int or expected_version < 0:
            raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_VERSION_INVALID", 400)
        with self.store.transaction() as db:
            parent = self._load(db, identity, product_ref)
            control = admission_control(parent)
            if control["version"] != expected_version:
                raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_VERSION_CONFLICT")
            members, missing = self._admission_members(db, parent)
            if missing:
                # A lost receipt may hide a claimed or already-sent operation.
                # Only a parent with no held lifecycle/admission slot can be
                # stopped; the missing row remains missing and cannot resume.
                if (not paused or parent.get("state") not in {"queued", "active"}
                        or parent.get("slot_held") or control["slot_held"]
                        or control["state"] == "pausing"
                        or any(_live_product_claim(row, float(self.clock())) for _member, row in members)):
                    raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
                if control["state"] == "active":
                    parent["admission_control"] = {
                        "state": "paused", "version": control["version"] + 1, "slot_held": False}
                    _save(self.store, db, parent)
                    self.store.invalidate_product_tail(db, parent)
                return self._admission_projection(parent, complete=False)
            if paused:
                if control["state"] in {"pausing", "paused"}:
                    return self._projection(db, parent)
                live = any(_live_product_claim(receipt, float(self.clock())) for _member, receipt in members)
                parent["admission_control"] = {
                    "state": "pausing" if live else "paused",
                    "version": control["version"] + 1,
                    # A pre-marker parent can already have a genuine live
                    # claim.  Preserve that occupancy through the lease even
                    # though it had no durable marker before this control.
                    "slot_held": bool(live),
                }
            else:
                if control["state"] == "active":
                    return self._projection(db, parent)
                if control["state"] == "pausing":
                    # Never turn a still-live paused lease into an unheld
                    # active product: its original worker can still reach the
                    # send edge.  Once the lease is observably over, this
                    # exact versioned resume may normalize the pause and
                    # compete for capacity normally in the same transaction.
                    if any(_live_product_claim(receipt, float(self.clock())) for _member, receipt in members):
                        raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_PAUSING")
                    # Normalize this transient state in the same transaction
                    # without consuming a version, then honor this exact CAS
                    # resume as paused(version) -> active(version + 1).
                    control = {**control, "state": "paused", "slot_held": False}
                if control["state"] != "paused" or control["slot_held"]:
                    raise WorkLifecycleError("PRODUCT_WORK_ADMISSION_PAUSING")
                # Resume authorizes the existing durable parent to compete for
                # a new admission slot; it cannot revive a paused send claim.
                parent["admission_control"] = {
                    "state": "active", "version": control["version"] + 1, "slot_held": False,
                }
            _save(self.store, db, parent)
            if paused:
                if parent.get("_listing_series"):
                    db.execute("DELETE FROM task_runtime WHERE name=?", ("listing_series:" + parent["key"],))
                self.store.invalidate_product_tail(db, parent)
            else:
                self.store.signal_product_tail(db, parent)
            return self._projection(db, parent)

    def load_archive_target(self, db, child):
        parent = self.store.runtime(db, child["_product_archive_parent"])
        if (not parent or parent["state"] != "closing" or child["key"] not in parent["archive_keys"]
                or child.get("_product_archive_version", 1) != parent.get("version", 1)):
            raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_CONFLICT")
        members = self._members(db, parent)
        if not self.archive_turns_ready(db, child, [receipt for _, receipt in members]):
            raise WorkLifecycleError("WORK_TURN_UNFINISHED")
        for chain in self._missing_node_chains(db, parent, members).values():
            archive_member, archive = chain["archive_member"], chain["archive"]
            if (child["target"].get("provider_account_identity") == archive["provider_account_identity"]
                    and child["target"].get("conversation_id") == archive["conversation_id"]
                    and (child["kind"], child["last_request_id"]) != (archive_member["kind"], archive_member["request_id"])):
                raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
        for chain in self._owned_advanced_successor_chains(db, parent, members).values():
            physical = child["target"].get("provider_account_identity"), child["target"].get("conversation_id")
            target = _advanced_archive_tails(chain, members).get(physical)
            if target and (child["kind"], child["last_request_id"]) != (target[0]["kind"], target[0]["request_id"]):
                raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
        receipt = self.store.read_receipt(db, child["kind"], child["owner"], child["last_request_id"])
        if not receipt or any(receipt.get(k) != v for k, v in child["target"].items()):
            raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_BINDING_CHANGED")
        return receipt, child, [r for _, r in members]

    def archive_confirmed(self, db, child):
        parent = self.store.runtime(db, child["_product_archive_parent"])
        if (not parent or parent["state"] != "closing" or child["key"] not in parent["archive_keys"]
                or child.get("_product_archive_version", 1) != parent.get("version", 1)):
            return
        if parent.get("_listing_program") and parent.get("retired_sessions") and child["kind"] == "text":
            from services.listing_program import archived_chat_source
            for row in parent["retired_sessions"]:
                if (row["request_id"] == child["last_request_id"] and row["archive_status"] == "pending"
                        and row["request_id"] == archived_chat_source(self.store, db, parent)):
                    row.update(archive_status="confirmed", archive_confirmed_at=float(self.clock()))
                    _save(self.store, db, parent)
        if parent.get("outcome") == "failed" and child["kind"] == "text":
            for row in parent.get("retired_sessions", []):
                if (row.get("request_id") == child["last_request_id"] and row.get("archive_status") == "pending"
                        and row["request_id"] in _failed_review_turns(
                            self.store, db, parent, self._members(db, parent), float(self.clock()))):
                    row.update(archive_status="confirmed", archive_confirmed_at=float(self.clock()))
                    _save(self.store, db, parent)
        if all((self.store.runtime(db, key) or {}).get("archive", {}).get("status") == "confirmed"
               for key in parent["archive_keys"]):
            parent.update(state=parent["outcome"], slot_held=False, cleanup_pending=False, updated_at=float(self.clock()))
            _save(self.store, db, parent)
            self.store.signal_archive_complete(db, parent)
