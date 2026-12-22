"""One retained same-model request after a typed rejection, on a new account."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import ai
from services.account_service import account_service, AccountService
from services.conversation_binding_service import ConversationBindingError
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService
from services.request_context import current_request
from services.text_task_service import TextTaskService
from test.test_pool_admission import Clock, build


@pytest.fixture
def h(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        {"access_token": "old-token", "account_id": "old-physical", "provider_account_identity": "old-account",
         "conversation_binding_ids": ["old-binding"], "type": "Free", "status": "正常",
         "source_type": "web", "capacity_observed_at": now},
        {"access_token": "new-token", "account_id": "new-physical", "provider_account_identity": "new-account",
         "conversation_binding_ids": ["new-binding"], "type": "Plus", "status": "正常",
         "source_type": "web", "capacity_observed_at": now},
    ]
    (tmp_path / "accounts.json").write_text(json.dumps(rows))
    clock = Clock()
    accounts, store, admission = build(tmp_path, clock)
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1000.0, None) if identity == "new-account" else ("model_not_listed", 1000.0, None))
    monkeypatch.setattr(account_service, "text_successor_targets", accounts.text_successor_targets)
    monkeypatch.setattr(account_service, "resolve_public_chat_account", accounts.resolve_public_chat_account)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", accounts.inspect_bound_text_model_account)
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("new-binding", "new-account") if kw == {
                            "text_model": "fixture-model", "requested_account_identity": "new-account"} else None)
    def runner(body, on_cursor):
        current_request.get().before_send()
        on_cursor({"conversation_id": "new-chat", "parent_message_id": "new-answer"})
        return {"content": "new answer", "conversation_id": "new-chat", "parent_message_id": "new-answer"}
    service = TextTaskService(store.path, runner=runner,
                              clock=clock, admission=admission)
    admission.register("text", lambda ctx, body: service._run(ctx.owner, ctx.request_id, body))
    old = {"client_request_id": "old", "client_conversation_id": "old-client", "model": "fixture-model",
           "provider_binding_id": "old-binding", "provider_account_identity": "old-account",
           "messages": [{"role": "user", "content": "retained prompt"}],
           "product_work": {"product_ref": "one-product", "step_ref": "recognition"}}
    service.submit("owner", old, source="internal:listing")
    with store.transaction() as db:
        r = store.read_receipt(db, "text", "owner", "old")
        r.update(status="failed", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                 _submission_started=True, _executing=False, _turn_reserved=False,
                 original_failure_phase="stream_open", original_exception_category="http",
                 original_upstream_request_stage="conversation", original_http_status=404,
                 original_upstream_error_form="detail_text",
                 original_upstream_error={"message": "Model not found"})
        store.write_receipt(db, "text", "owner", "old", r)
        digest = db.execute("SELECT request_hash FROM requests WHERE id='old'").fetchone()[0]
    target = AccountService.pool_account_ref(rows[1])
    return service, store, target, digest


def test_one_new_account_child_retains_input_and_idempotent(h):
    service, store, target, digest = h
    pre = service.read_account_successor("owner", "old", source="internal:listing")
    assert pre["original_input_hash"] == digest
    assert pre["targets"][0]["target_account_ref"] == target
    payload = {"client_request_id": "child", "original_input_hash": digest,
               "target_account_ref": target}
    first = service.submit_account_successor("owner", "old", payload, source="internal:listing")
    again = service.submit_account_successor("owner", "old", payload, source="internal:listing")
    assert first["request_id"] == again["request_id"] == "child"
    assert not first["existing"] and again["existing"]
    assert first["client_conversation_id"] == again["client_conversation_id"] != "old-client"
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        child = store.read_receipt(db, "text", "owner", "child")
        retained = store.load_input(child["_input_ref"])
        count = db.execute("SELECT count(*) FROM requests").fetchone()[0]
    assert count == 2 and old["status"] == "failed" and "content" not in old
    assert child["provider_account_identity"] == "new-account"
    assert child["model"] == old["model"] == "fixture-model"
    assert retained["messages"] == [{"role": "user", "content": "retained prompt"}]
    assert not retained.get("conversation_id") and not retained.get("parent_message_id")
    assert child["_product_work_key"] == old["_product_work_key"]
    with pytest.raises(ConversationBindingError, match="already exists"):
        service.submit_account_successor("owner", "old",
            {**payload, "client_request_id": "fork"}, source="internal:listing")


def test_unknown_or_wrong_owner_never_allocates(h):
    service, store, target, digest = h
    with pytest.raises(ConversationBindingError):
        service.submit_account_successor("foreign", "old", {"client_request_id": "child",
            "original_input_hash": digest, "target_account_ref": target}, source="internal:listing")
    with store.transaction() as db:
        r = store.read_receipt(db, "text", "owner", "old")
        r.update(status="unknown", upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN")
        store.write_receipt(db, "text", "owner", "old", r)
    with pytest.raises(ConversationBindingError):
        service.submit_account_successor("owner", "old", {"client_request_id": "child",
            "original_input_hash": digest, "target_account_ref": target}, source="internal:listing")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


@pytest.mark.parametrize("concurrent_claim", [False, True])
def test_registered_child_is_claimed_and_passes_original_send_guard(h, monkeypatch, concurrent_claim):
    service, store, target, digest = h
    service.submit_account_successor("owner", "old", {"client_request_id": "child",
        "original_input_hash": digest, "target_account_ref": target}, source="internal:listing")
    context = service.admission.claim_next()
    assert context is not None and context.request_id == "child"
    if concurrent_claim:
        resolve = account_service.resolve_public_chat_account
        attempted = []
        def observing_account(ref):
            if not attempted:
                attempted.append(ref)
                # A different writer must be able to finish before the reader
                # waits for the live account. The final send has its own guard.
                with store.transaction(busy_timeout_secs=0.5) as db:
                    store.set_runtime(db, "other-claim", {"ok": True})
            return resolve(ref)
        monkeypatch.setattr(account_service, "resolve_public_chat_account", observing_account)
    service.admission.execute(context)
    if concurrent_claim:
        assert attempted == [target]
        with store.connect() as db:
            assert store.runtime(db, "other-claim") == {"ok": True}
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        child = store.read_receipt(db, "text", "owner", "child")
    assert old["status"] == "failed" and "content" not in old
    assert child["status"] == "succeeded" and child["content"] == "new answer"
    assert child["conversation_id"] == "new-chat"
    recovered = service.read_account_successor("owner", "old", source="internal:listing")
    assert recovered["existing"] == {"request_id": "child", "status": "succeeded",
        "client_conversation_id": child["client_conversation_id"],
        "target_account_ref": target,
        "account_binding": {"provider_binding_id": "new-binding",
                            "provider_account_identity": "new-account"}}
    product = ProductWorkService(service, None, clock=service.clock)
    projection = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                             "one-product")
    assert "PRODUCT_WORK_RESULT_REQUIRED" not in projection["blocked_reasons"]
    closed = product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                           "one-product", expected_version=projection["version"])
    assert closed["state"] in {"closing", "completed"}
    assert closed["archive"]["total"] == 1


def test_trusted_http_get_recovers_lost_post_result(h, monkeypatch):
    service, _store, target, digest = h
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI(); app.include_router(ai.create_router())
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/old/account-successor"
        before = client.get(url)
        assert before.status_code == 200 and before.json()["original_input_hash"] == digest
        post = client.post(url, json={"client_request_id": "child", "original_input_hash": digest,
                                      "target_account_ref": target})
        assert post.status_code == 200, post.text
        recovered = client.get(url)
        assert recovered.status_code == 200
        assert recovered.json()["existing"]["request_id"] == "child"
        assert recovered.json()["existing"]["account_binding"] == post.json()["account_binding"]
        assert recovered.json()["existing"]["client_conversation_id"] == post.json()["client_conversation_id"]
        assert client.post(url, json={"client_request_id": "fork", "original_input_hash": digest,
                                      "target_account_ref": target}).status_code == 409
        assert client.post(url, json={"client_request_id": "child", "original_input_hash": digest,
                                      "target_account_ref": target, "messages": []}).status_code == 422


def test_concurrent_distinct_ids_admit_only_one_child(h):
    service, store, target, digest = h
    def attempt(child_id):
        try:
            return service.submit_account_successor("owner", "old", {
                "client_request_id": child_id, "original_input_hash": digest,
                "target_account_ref": target}, source="internal:listing")["request_id"]
        except ConversationBindingError as exc:
            return exc.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["child-a", "child-b"]))
    assert len([value for value in outcomes if value.startswith("child-")]) == 1
    assert "CHAT_ACCOUNT_SUCCESSOR_CONFLICT" in outcomes
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


def test_stale_target_catalog_does_not_register_child(h, monkeypatch):
    service, store, target, digest = h
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_a: ("catalog_unavailable", None, None))
    assert service.read_account_successor("owner", "old", source="internal:listing")["targets"] == []
    with pytest.raises(ConversationBindingError) as exc:
        service.submit_account_successor("owner", "old", {"client_request_id": "child",
            "original_input_hash": digest, "target_account_ref": target}, source="internal:listing")
    assert exc.value.code == "CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
