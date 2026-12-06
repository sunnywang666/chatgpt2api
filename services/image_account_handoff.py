"""A saved text result may lead to one fresh-account image step.

The image prompt and source bytes remain the caller's frozen image request.
This module verifies its saved context and physical account lineage at both
registration and the final send guard; it never creates a text turn.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re

from services.image_thread import ImageThreadError

PROTOCOL = "image-account-handoff-v1"
FIELD = "_image_account_handoff"
INPUT_FIELD = "image_account_handoff_v1"
_APPROVED_BLOCKS = frozenset({"model_not_listed", "model_quota_exhausted"})


def reject(code="IMAGE_ACCOUNT_HANDOFF_INVALID"):
    raise ImageThreadError(code)


def client_conversation_id(original_id: str, task_id: str) -> str:
    return "image-account-handoff:" + hashlib.sha256((original_id + "\0" + task_id).encode()).hexdigest()


def _source(store, db, owner, original_id, input_hash, now, *, child_id=None):
    from services.advanced_session_successor import _idle
    from services.conversation_binding_service import ConversationBindingError
    from services.product_work import admission_control, _claims
    from services.text_account_handoff import source as text_source
    from services.text_task_service import TextTaskService

    if child_id is None:
        try:
            digest, original, parent = text_source(store, db, owner, original_id, now,
                                                    input_hash=input_hash)
        except ConversationBindingError:
            reject()
    else:
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, original_id)).fetchone()
        if not row or row[0] != input_hash:
            reject()
        digest, original = row[0], json.loads(row[1])
        parent = store.runtime(db, original.get("_product_work_key", ""))
        if (original.get("request_id") != original_id
                or original.get("_source") != "internal:listing"
                or original.get("_route", "chat") != "chat"
                or original.get("_operation", "text") != "text"
                or original.get("_forward_protocol") or original.get("_public_session_ref")
                or original.get("status") != "succeeded"
                or original.get("upstream_outcome") != "completed"
                or original.get("upstream_unfinished")
                or original.get("_upstream_terminal") is False
                or not _idle(original, now)
                or not isinstance(original.get("content"), str) or not original["content"].strip()
                or any(not isinstance(original.get(k), str) or not original[k] for k in (
                    "request_id", "client_conversation_id", "provider_binding_id",
                    "provider_account_identity", "conversation_id", "_product_work_key", "_input_ref", "model"))
                or not isinstance(parent, dict) or parent.get("owner") != owner
                or parent.get("source") != "internal:listing"
                or parent.get("state") not in {"queued", "active"}
                or admission_control(parent).get("state") != "active"
                or not isinstance(parent.get("members"), list)
                or not isinstance(original.get("_product_work"), dict)
                or original["_product_work"].get("product_ref") != parent.get("product_ref")
                or original["_product_work"].get("fairness") != parent.get("fairness")):
            reject()
        members = parent["members"]
        index = next((i for i, item in enumerate(members)
                      if item == {"kind": "text", "owner": owner, "request_id": original_id,
                                  "step_ref": original["_product_work"].get("step_ref")}), None)
        if index is None:
            reject()
        child_seen = False
        for member in members[index + 1:]:
            if not isinstance(member, dict):
                reject()
            if (member.get("kind") == "image" and member.get("owner") == owner
                    and member.get("request_id") == child_id):
                if child_seen:
                    reject()
                child_seen = True
                continue
            if member.get("kind") not in {"text", "image"}:
                reject()
            receipt = store.read_receipt(db, member["kind"], owner, member["request_id"])
            if (not receipt or receipt.get("_product_work_key") != parent["key"]
                    or receipt.get("status") != ("succeeded" if member["kind"] == "text" else "success")
                    or receipt.get("upstream_unfinished") or receipt.get("upstream_outcome") == "unknown"
                    or _claims(receipt)):
                reject()
        if not child_seen:
            reject()
        try:
            retained = store.load_input(original["_input_ref"])
            if TextTaskService._submission_identity(owner, retained) != (original_id, digest):
                reject()
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            reject()
    if original.get("status") != "succeeded" or original.get("upstream_outcome") != "completed":
        reject()
    return digest, original, parent


def _target(original, account_ref, image_model, *, bound_identity=None, binding_id=None):
    from services.account_service import account_service
    from services.model_service import model_catalog_service

    try:
        identity = account_service.resolve_image_account(account_ref)
        if identity == original["provider_account_identity"]:
            reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        choices = account_service.text_successor_targets(original["model"], original["provider_account_identity"])
        if account_ref not in {item["target_account_ref"] for item in choices}:
            reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        rows = [item for item in account_service.list_accounts()
                if account_service.pool_account_ref(item) == account_ref
                and account_service._stable_account_identity(item) == identity]
        if (len(rows) != 1 or account_service.image_account_capacity(rows[0], image_model) <= 0
                or model_catalog_service.prepared_bound_model_route_at_send(identity, original["model"]) is None):
            reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        if bound_identity is not None and bound_identity != identity:
            reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        if binding_id and account_service.get_bound_account_identity(binding_id) != identity:
            reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        return identity
    except (RuntimeError, ValueError, KeyError, TypeError):
        reject("IMAGE_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")


def _context(store, db, owner, parent, marker):
    from services.conversation_binding_service import ConversationBindingError
    from services.text_account_handoff import _context as text_context, _image_context

    references = marker["context_refs"]
    if (not isinstance(references, list) or not any(
            isinstance(item, dict) and item.get("request_id") == marker["original_text_request_id"]
            and item.get("input_hash") == marker["original_input_hash"]
            and item.get("result_sha256") == marker["original_result_sha256"] for item in references)):
        reject()
    try:
        text_context(store, db, owner, parent, references)
        _image_context(store, db, owner, parent, marker["image_task_ids"])
    except ConversationBindingError:
        reject()


def _marker(payload, task_id, original, target_identity):
    from services.product_work import normalize_product_work
    source = payload.get(INPUT_FIELD)
    if (not isinstance(source, dict) or set(source) != {
            "original_text_request_id", "original_input_hash", "original_result_sha256",
            "target_account_ref", "context_refs", "image_task_ids"}
            or any(not isinstance(source.get(key), str) or not source[key]
                   for key in ("original_text_request_id", "original_input_hash",
                               "original_result_sha256", "target_account_ref"))
            or not re.fullmatch(r"[0-9a-f]{64}", source["original_input_hash"])
            or not re.fullmatch(r"[0-9a-f]{64}", source["original_result_sha256"])
            or source["target_account_ref"] != payload.get("_requested_account_ref")
            or any(payload.get(key) for key in ("provider_binding_id", "provider_account_identity",
                "client_conversation_id", "conversation_id", "parent_message_id", "image_thread_id",
                "edit_source_task_id", "edit_source_index"))
            or payload.get("model") != "gpt-image-2" or payload.get("mask")
            or payload.get("_scheduling") is not None):
        reject()
    product = normalize_product_work(payload.get("_product_work"))
    if (product is None or product.get("step_ref") != "direct-listing.content.image:" + task_id
            or product.get("product_ref") != original["_product_work"].get("product_ref")):
        reject("IMAGE_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    if original["model"] != payload.get("upstream_model"):
        reject()
    return {"protocol": PROTOCOL, "original_text_request_id": source["original_text_request_id"],
            "original_input_hash": source["original_input_hash"],
            "original_result_sha256": source["original_result_sha256"],
            "target_account_ref": source["target_account_ref"],
            "target_account_identity": target_identity,
            "client_task_id": task_id,
            "client_conversation_id": client_conversation_id(source["original_text_request_id"], task_id),
            "context_refs": deepcopy(source["context_refs"]),
            "image_task_ids": deepcopy(source["image_task_ids"]),
            "product_work": product, "upstream_model": original["model"]}


def prepare_registration(store, db, owner, task_id, payload, now):
    from services.text_account_handoff import original_bound_model_eligibility

    source = payload.get(INPUT_FIELD)
    if not isinstance(source, dict):
        reject()
    digest, original, parent = _source(store, db, owner,
        source.get("original_text_request_id"), source.get("original_input_hash"), now)
    if (hashlib.sha256(original["content"].encode()).hexdigest()
            != source.get("original_result_sha256")):
        reject()
    eligibility = original_bound_model_eligibility(original)
    if eligibility["state"] != "blocked" or eligibility["reason"] not in _APPROVED_BLOCKS:
        reject("IMAGE_ACCOUNT_HANDOFF_ORIGINAL_NOT_BLOCKED")
    target_identity = _target(original, source.get("target_account_ref"), payload.get("model"))
    marker = _marker(payload, task_id, original, target_identity)
    if (marker["product_work"].get("fairness") != parent.get("fairness")
            or parent.get("source") != "internal:listing"):
        reject("IMAGE_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
    _context(store, db, owner, parent, marker)
    existing = db.execute("SELECT receipt FROM image_requests WHERE "
        "json_extract(receipt,'$._image_account_handoff.original_text_request_id')=?",
        (marker["original_text_request_id"],)).fetchall()
    if any(json.loads(row[0]).get("owner_id") == owner for row in existing):
        reject("IMAGE_ACCOUNT_HANDOFF_CONFLICT")
    return marker


def validate_before_send(store, db, owner, task, now):
    from services.text_account_handoff import original_bound_model_eligibility
    from services.image_task_service import _request_hash

    marker = task.get(FIELD)
    if not isinstance(marker, dict) or set(marker) != {
            "protocol", "original_text_request_id", "original_input_hash", "original_result_sha256",
            "target_account_ref", "target_account_identity", "client_task_id",
            "client_conversation_id", "context_refs", "image_task_ids", "product_work", "upstream_model"}:
        reject()
    digest, original, parent = _source(store, db, owner, marker["original_text_request_id"],
        marker["original_input_hash"], now, child_id=task.get("id"))
    if (marker["protocol"] != PROTOCOL or marker["client_task_id"] != task.get("id")
            or marker["client_conversation_id"] != task.get("client_conversation_id")
            or marker["client_conversation_id"] != client_conversation_id(original["request_id"], task["id"])
            or digest != marker["original_input_hash"]
            or hashlib.sha256(original["content"].encode()).hexdigest() != marker["original_result_sha256"]
            or task.get("model") != "gpt-image-2" or task.get("mode") != "edit"
            or task.get("upstream_model") != original["model"]
            or task.get("_product_work") != marker["product_work"]
            or task.get("_product_work_key") != parent["key"]
            or task.get("_source") != "internal:listing"
            or task.get("_requested_account_ref") != marker["target_account_ref"]
            or task.get("_requested_account_identity") != marker["target_account_identity"]
            or task.get("provider_account_identity") != marker["target_account_identity"]
            or not task.get("provider_binding_id")
            or task.get("conversation_id") or task.get("parent_message_id")):
        reject()
    eligibility = original_bound_model_eligibility(original)
    if eligibility["state"] != "blocked" or eligibility["reason"] not in _APPROVED_BLOCKS:
        reject("IMAGE_ACCOUNT_HANDOFF_ORIGINAL_NOT_BLOCKED")
    _context(store, db, owner, parent, marker)
    _target(original, marker["target_account_ref"], task["model"],
            bound_identity=task["provider_account_identity"], binding_id=task["provider_binding_id"])
    rows = db.execute("SELECT receipt FROM image_requests WHERE "
        "json_extract(receipt,'$._image_account_handoff.original_text_request_id')=?",
        (marker["original_text_request_id"],)).fetchall()
    if len([row for row in rows if json.loads(row[0]).get("owner_id") == owner]) != 1:
        reject("IMAGE_ACCOUNT_HANDOFF_CONFLICT")
    try:
        body = store.load_input(task["_input_ref"])
        payload = body["payload"]
        if (body.get("mode") != "edit" or payload.get(INPUT_FIELD) != {
                key: marker[key] for key in ("original_text_request_id", "original_input_hash",
                    "original_result_sha256", "target_account_ref", "context_refs", "image_task_ids")}
                or _request_hash("edit", payload) != task.get("request_hash")):
            reject()
    except (OSError, ValueError, TypeError, KeyError):
        reject()
    return original
