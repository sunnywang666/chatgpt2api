"""Explicit departure of a disabled account after archive readback.

Only the administrative withdrawal path can supply the two fresh inventories.
A missing login, a rate limit and a temporary operator hold are not authority
to move work. No credentials or chat contents are kept in this record.
"""
import hashlib
import json
import time
from contextlib import ExitStack, contextmanager


def _key(receipt):
    if receipt.get("_source") != "internal:listing":
        return None
    fields = [receipt.get(k) for k in ("_product_work_key", "provider_account_identity",
                                       "provider_binding_id", "conversation_id")]
    if not all(isinstance(v, str) and v for v in fields):
        return None
    return "archived-exit:" + hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _bindings(account):
    aliases = account.get("conversation_binding_ids") or []
    if not isinstance(aliases, list) or not all(isinstance(v, str) and v for v in aliases):
        raise ValueError("ACCOUNT_EXIT_BINDING_INVALID")
    primary = account.get("conversation_binding_id")
    return set(aliases) | ({primary} if primary else set())


@contextmanager
def _authority(*, loaded):
    from services.account_service import account_service
    from services.account_state_lock import AccountStateBusy
    from services.pool_admission import PoolAdmission
    guard = account_service.admission_transaction()
    # Never reload a JSON file while holding the shared receipt writer.
    acquired = (guard.acquire_loaded(timeout=PoolAdmission.WRITER_ACCOUNT_WAIT_SECS) if loaded
                else guard.acquire(timeout=PoolAdmission.CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS))
    if not acquired:
        raise AccountStateBusy("account exit authority changed or busy")
    try:
        if getattr(account_service, "_account_commit_uncertain", False):
            raise AccountStateBusy("account exit authority uncertain")
        yield account_service
    finally:
        guard.release()


def _disabled_account(account):
    from services.account_service import account_service
    bindings = _bindings(account)
    rows = [a for a in account_service.admission_accounts()
            if a.get("provider_account_identity") == account.get("provider_account_identity")
            or a.get("access_token") == account.get("access_token")
            or (account.get("account_id") and a.get("account_id") == account["account_id"])
            or not bindings.isdisjoint(_bindings(a))]
    if (not account.get("provider_account_identity") or not account.get("access_token")
            or len(rows) != 1 or rows[0].get("status") != "禁用" or account.get("status") != "禁用"
            or any(rows[0].get(field) != account.get(field) for field in (
                "provider_account_identity", "account_id", "access_token", "conversation_binding_id", "conversation_binding_ids"))):
        raise ValueError("ACCOUNT_EXIT_IDENTITY_CHANGED")
    return rows[0]


def record_archived_work(store, account, *, archived, visible):
    """Persist only the observed physical archive, never an AI result or a release."""
    with _authority(loaded=False):
        row = _disabled_account(account)
    identity = row["provider_account_identity"]
    bindings = _bindings(row)
    if (not bindings or not isinstance(archived, set) or not isinstance(visible, set)
            or not all(isinstance(i, str) and i.strip() == i and i for i in archived | visible)
            or not archived.isdisjoint(visible)):
        raise ValueError("ACCOUNT_EXIT_INVENTORY_INVALID")
    keys = {}
    with ExitStack() as commit, store.transaction() as db:
        now = time.time()
        for table in ("requests", "image_requests"):
            rows = db.execute(f"""SELECT json_remove(receipt,'$.content','$.data') FROM {table}
                INDEXED BY {table}_claim_receipt_projection
                WHERE json_extract(receipt,'$.provider_account_identity')=?""", (identity,))
            for raw, in rows:
                item = json.loads(raw)
                if (item.get("status") in {"running", "processing", "in_progress", "generating"}
                        or any(float(item.get(field) or 0) > now for field in
                               ("_claim_until", "recovery_lease_until", "_recovery_claim_until"))):
                    raise ValueError("ACCOUNT_EXIT_IN_FLIGHT")
                chat = item.get("conversation_id")
                if not chat:
                    continue
                if chat not in archived or item.get("provider_binding_id") not in bindings:
                    raise ValueError("ACCOUNT_EXIT_ARCHIVE_REQUIRED")
                key = _key(item)
                if key:
                    seq = item.get("_sequence")
                    if type(seq) is not int or seq < 1:
                        raise ValueError("ACCOUNT_EXIT_SEQUENCE_REQUIRED")
                    keys[key] = max(keys.get(key, 0), seq)
        # Only hold the file lock for the final comparison and commit.
        commit.enter_context(_authority(loaded=True))
        _disabled_account(account)
        for key, newest in keys.items():
            existing = store.runtime(db, key)
            if existing is None:
                store.set_runtime(db, key, {"archived_at": now, "last_sequence": newest})
            elif not isinstance(existing, dict) or existing.get("last_sequence") != newest:
                raise ValueError("ACCOUNT_EXIT_INVENTORY_CHANGED")
    return len(keys)


def _draft_after_archive(store, db, owner, receipt, last):
    """An unsubmitted next step can follow the last archived answer.

    Only the handoff path may use this. It checks the frozen input and
    history again. Never advance the inventory or treat a new send as archived.
    """
    from services.product_work import (_CANCELLED_UNSENT_STEP, _cancel_unsent_eligible,
        _saved_current_image_result, _saved_current_session_result)
    from services.task_store import _send_hold_eligible

    draft = receipt
    if receipt.get("status") == "cancelled":
        # The caller also verifies the original cancellation against the
        # exact child and parent version in the same transaction.
        if (receipt.get("error_code") != "PRODUCT_WORK_STEP_CANCELLED"
                or not isinstance(receipt.get(_CANCELLED_UNSENT_STEP), dict)):
            return False
        draft = dict(receipt, status="queued")
        draft.pop(_CANCELLED_UNSENT_STEP)
        draft.pop("error_code")
    if (not _send_hold_eligible(draft) or not _cancel_unsent_eligible(draft, archived_owner=owner)
            or draft.get("_send_hold") or not draft.get("parent_message_id")
            or draft.get("_sequence") > store.runtime(db, "acceptance_sequence", 0)):
        return False
    parent = store.runtime(db, draft["_product_work_key"])
    if not isinstance(parent, dict) or parent.get("owner") != owner:
        return False
    latest = 0
    saved_cursor = False
    for member in parent.get("members") or []:
        if not isinstance(member, dict) or member.get("owner") != owner or member.get("kind") not in ("text", "image"):
            return False
        if member["kind"] == "text" and member.get("request_id") == draft.get("request_id"):
            return saved_cursor and latest == last
        prior = store.read_receipt(db, member["kind"], owner, member.get("request_id"))
        if not prior:
            return False
        if _key(prior) != _key(draft):
            continue
        seq = prior.get("_sequence")
        saved = _saved_current_session_result if member["kind"] == "text" else _saved_current_image_result
        if (type(seq) is not int or not latest < seq <= last or not saved(prior)
                or prior.get("client_conversation_id") != draft.get("client_conversation_id")):
            return False
        latest = seq
        if member["kind"] == "text" and prior.get("parent_message_id") == draft["parent_message_id"]:
            saved_cursor = True
    return False


def covered_by_archive(store, db, receipt, *, queued_owner=None):
    """Actual use of a chat after the inventory is never covered."""
    key = _key(receipt)
    proof = store.runtime(db, key) if key else None
    if (not isinstance(proof, dict) or type(proof.get("archived_at")) not in (int, float)
            or not 0 < proof["archived_at"] <= time.time()
            or type(proof.get("last_sequence")) is not int or proof["last_sequence"] <= 0
            or type(receipt.get("_sequence")) is not int or receipt["_sequence"] <= 0):
        return False
    return (receipt["_sequence"] <= proof["last_sequence"]
            or bool(queued_owner and _draft_after_archive(store, db, queued_owner, receipt, proof["last_sequence"])))


def archived_exit(store, db, receipt, *, commit=None, queued_owner=None):
    """One exact product and physical conversation. Inert while the login exists."""
    if not covered_by_archive(store, db, receipt, queued_owner=queued_owner):
        return False
    # A read-only preview can refresh after another process removed a login.
    # On a writable connection, acquire_loaded must instead reject a stale view.
    read_only = commit is None and db.execute("PRAGMA query_only").fetchone()[0] == 1
    with ExitStack() as local:
        accounts = (commit if commit is not None else local).enter_context(_authority(loaded=not read_only))
        return not any(a.get("provider_account_identity") == receipt["provider_account_identity"]
                       or receipt["provider_binding_id"] in _bindings(a)
                       for a in accounts.admission_accounts())
