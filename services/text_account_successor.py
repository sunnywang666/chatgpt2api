"""One same-model, different-account successor for a proved pre-Chat rejection.

Only the trusted listing endpoint constructs this body. The original request,
input and result stay immutable; this module never reads or sends upstream.
"""
from copy import deepcopy
import hashlib
import json

from services.conversation_binding_service import ConversationBindingError

PROTOCOL = "text-account-successor-v1"
FIELD = "_text_account_successor"


def reject(code="CHAT_ACCOUNT_SUCCESSOR_INVALID"):
    raise ConversationBindingError("account successor evidence changed", code=code)


def client_conversation_id(original_id, child_id):
    return "account-successor:" + hashlib.sha256((original_id + "\0" + child_id).encode()).hexdigest()


def source(store, db, owner, original_id, *, input_hash=None):
    from services.text_task_service import TextTaskService
    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                     (owner, original_id)).fetchone()
    if not row or input_hash is not None and row[0] != input_hash:
        reject()
    original = json.loads(row[1])
    if (not TextTaskService._rejected_chat_successor_source(original)
            or original.get("_source") != "internal:listing"
            or original.get("_supersedes_request_id")
            or original.get("conversation_id") or original.get("parent_message_id")
            or not all(isinstance(original.get(k), str) and original[k] for k in (
                "request_id", "client_conversation_id", "provider_account_identity", "provider_binding_id",
                "_input_ref", "_product_work_key"))
            or not isinstance(original.get("_product_work"), dict)):
        reject()
    parent = store.runtime(db, original["_product_work_key"])
    if (not isinstance(parent, dict) or parent.get("owner") != owner
            or parent.get("source") != "internal:listing"
            or not parent.get("members")
            or {"kind": "text", "owner": owner, "request_id": original_id,
                "step_ref": original["_product_work"].get("step_ref")} not in parent["members"]):
        reject("CHAT_ACCOUNT_SUCCESSOR_PRODUCT_CONFLICT")
    try:
        retained = store.load_input(original["_input_ref"])
        if TextTaskService._submission_identity(owner, retained) != (original_id, row[0]):
            reject()
    except (OSError, ValueError, TypeError, KeyError):
        reject()
    if (not isinstance(retained.get("messages"), list) or not retained["messages"]
            or retained.get("model") != original.get("model")
            or retained.get("client_conversation_id") != original["client_conversation_id"]
            or retained.get("product_work") != original["_product_work"]):
        reject()
    return row[0], original, retained


def body_from_source(original_id, digest, original, retained, child_id, target_ref,
                     target_identity, binding_id):
    if (not isinstance(child_id, str) or not child_id.strip() or child_id != child_id.strip()
            or len(child_id) > 200 or child_id == original_id
            or not isinstance(target_ref, str) or not target_ref
            or not isinstance(target_identity, str) or not target_identity
            or target_identity == original["provider_account_identity"]
            or not isinstance(binding_id, str) or not binding_id):
        reject()
    marker = {"protocol": PROTOCOL, "original_request_id": original_id,
              "original_input_hash": digest, "child_request_id": child_id,
              "target_account_ref": target_ref, "target_account_identity": target_identity,
              "child_client_conversation_id": client_conversation_id(original_id, child_id)}
    body = deepcopy(retained)
    for field in ("provider_binding_id", "provider_account_identity", "conversation_id",
                  "parent_message_id", "_requested_account_ref", "_requested_account_identity"):
        body.pop(field, None)
    body.update(client_request_id=child_id, supersedes_request_id=original_id,
                client_conversation_id=marker["child_client_conversation_id"],
                provider_binding_id=binding_id, provider_account_identity=target_identity,
                _requested_account_ref=target_ref, **{FIELD: marker})
    return body


def order_link(previous, successor):
    """Pure lineage predicate used by the planner and ProductWork."""
    from services.text_task_service import TextTaskService
    marker = successor.get(FIELD)
    old_id, child_id = previous.get("request_id"), successor.get("request_id")
    return bool(
        isinstance(marker, dict)
        and set(marker) == {"protocol", "original_request_id", "original_input_hash",
                            "child_request_id", "target_account_ref", "target_account_identity",
                            "child_client_conversation_id"}
        and marker.get("protocol") == PROTOCOL
        and TextTaskService._rejected_chat_successor_source(previous)
        and old_id and child_id and old_id != child_id
        and successor.get("_supersedes_request_id") == old_id == marker["original_request_id"]
        and successor.get("_supersedes_input_hash") == marker["original_input_hash"]
        and child_id == marker["child_request_id"]
        and successor.get("client_conversation_id") == marker["child_client_conversation_id"]
        and marker["child_client_conversation_id"] == client_conversation_id(old_id, child_id)
        and successor.get("model") == previous.get("model")
        and successor.get("provider_account_identity") == marker["target_account_identity"]
        and successor.get("_requested_account_identity") == marker["target_account_identity"]
        and successor.get("_requested_account_ref") == marker["target_account_ref"]
        and marker["target_account_identity"] != previous.get("provider_account_identity")
        and successor.get("provider_binding_id") != previous.get("provider_binding_id")
        and (not successor.get("conversation_id") and not successor.get("parent_message_id")
             if successor.get("_submission_started") is not True else
             not successor.get("parent_message_id") or bool(successor.get("conversation_id")))
        and successor.get("_source") == previous.get("_source") == "internal:listing"
        and successor.get("_product_work") == previous.get("_product_work")
        and not any(successor.get(k) for k in ("_advanced_session", "_forward_protocol",
            "_public_session_ref", "_completion", "_completion_of", "_retry_unsent_of"))
    )


def check_current_accounts(old, successor):
    from services.account_service import account_service
    from services.model_service import model_catalog_service

    marker = successor[FIELD]
    try:
        identity = account_service.resolve_public_chat_account(marker["target_account_ref"])
        account_reason = account_service.inspect_bound_text_model_account(
            successor["provider_binding_id"], identity, old["model"])
        model_reason, _observed_at, _route = model_catalog_service.inspect_prepared_bound_model(identity, old["model"])
    except (RuntimeError, ValueError, KeyError):
        reject("CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE")
    if (identity != marker["target_account_identity"] or account_reason != "ready"
            or model_reason != "listed"):
        reject("CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE")


def validate(store, db, owner, successor, now, *, body=None, registering=False,
             require_target_current=True):
    from services.text_task_service import TextTaskService
    from services.product_work import admission_control
    marker = successor.get(FIELD)
    if not isinstance(marker, dict):
        reject()
    old_id = marker.get("original_request_id")
    digest, old, retained = source(store, db, owner, old_id,
                                  input_hash=marker.get("original_input_hash"))
    if not order_link(old, successor):
        reject()
    child_id = successor["request_id"]
    children = db.execute("SELECT id FROM requests WHERE owner=? AND "
                          "json_extract(receipt,'$._supersedes_request_id')=?",
                          (owner, old_id)).fetchall()
    if children != ([(child_id,)] if not registering else []):
        reject("CHAT_ACCOUNT_SUCCESSOR_CONFLICT")
    if registering:
        parent = store.runtime(db, old["_product_work_key"])
        if (parent.get("state") not in {"queued", "active"}
                or admission_control(parent).get("state") != "active"
                or parent["members"][-1]["request_id"] != old_id):
            reject("CHAT_ACCOUNT_SUCCESSOR_PRODUCT_CONFLICT")
    if body is None:
        try:
            body = store.load_input(successor["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            reject()
    expected = body_from_source(old_id, digest, old, retained, child_id,
        marker["target_account_ref"], marker["target_account_identity"], successor["provider_binding_id"])
    if body != expected or successor.get(FIELD) != expected[FIELD]:
        reject()
    saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, child_id)).fetchone()
    if saved and TextTaskService._submission_identity(owner, body) != (child_id, saved[0]):
        reject()
    if require_target_current:
        check_current_accounts(old, successor)
    if not registering and (successor.get("_product_work_key") != old["_product_work_key"]
                            or type(successor.get("_sequence")) is not int
                            or successor["_sequence"] <= old.get("_sequence", 0)):
        reject()
    return old
