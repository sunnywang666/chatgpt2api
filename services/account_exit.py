"""Explicit departure of a disabled account after archive readback.

Only the administrative withdrawal path can supply the two fresh inventories.
A missing login, a rate limit and a temporary operator hold are not authority
to move work. No credentials or chat contents are kept in this record.
"""
import hashlib
import json
import time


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
    row = _disabled_account(account)
    identity = row["provider_account_identity"]
    bindings = _bindings(row)
    if (not bindings or not isinstance(archived, set) or not isinstance(visible, set)
            or not all(isinstance(i, str) and i.strip() == i and i for i in archived | visible)
            or not archived.isdisjoint(visible)):
        raise ValueError("ACCOUNT_EXIT_INVENTORY_INVALID")
    keys = {}
    with store.transaction() as db:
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
        _disabled_account(account)
        for key, newest in keys.items():
            existing = store.runtime(db, key)
            if existing is None:
                store.set_runtime(db, key, {"archived_at": now, "last_sequence": newest})
            elif not isinstance(existing, dict) or existing.get("last_sequence") != newest:
                raise ValueError("ACCOUNT_EXIT_INVENTORY_CHANGED")
    return len(keys)


def covered_by_archive(store, db, receipt):
    """A later use of the same chat is outside the observed inventory."""
    key = _key(receipt)
    proof = store.runtime(db, key) if key else None
    return (isinstance(proof, dict) and type(proof.get("archived_at")) in (int, float)
            and 0 < proof["archived_at"] <= time.time()
            and type(proof.get("last_sequence")) is int and type(receipt.get("_sequence")) is int
            and 0 < receipt["_sequence"] <= proof["last_sequence"])


def archived_exit(store, db, receipt):
    """One exact product and physical conversation. Inert while the login exists."""
    from services.account_service import account_service
    if not covered_by_archive(store, db, receipt):
        return False
    return not any(a.get("provider_account_identity") == receipt["provider_account_identity"]
                   or receipt["provider_binding_id"] in _bindings(a)
                   for a in account_service.admission_accounts())
