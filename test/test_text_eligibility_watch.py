"""A watched original never sends, forks or silently revives a paused product."""
import pytest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import ai
from api import support
from services.account_service import AccountService, account_service
from services.conversation_binding_service import ConversationBindingError
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService
from services.storage.json_storage import JSONStorageBackend
from test.test_text_account_handoff import h


def _watch(h, monkeypatch):
    service, store, _target, digest, _context = h
    rows = account_service.admission_accounts()
    original = next(row for row in rows if row["provider_account_identity"] == "old-account")
    # The fixture owns an isolated account service; share its exact local
    # methods, never the process-wide production pool or upstream transport.
    accounts = AccountService(JSONStorageBackend(store.path.parent / "accounts.json"))
    monkeypatch.setattr(account_service, "inspect_bound_chat_for_watch", accounts.inspect_bound_chat_for_watch)
    monkeypatch.setattr(account_service, "_bound_chat_token_for_watch", accounts._bound_chat_token_for_watch)
    monkeypatch.setattr(account_service, "refresh_bound_chat_for_watch", accounts.refresh_bound_chat_for_watch)
    catalog = {"state": "catalog_unavailable"}
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, _model: (catalog["state"], 1000.0, None)
                        if identity == "old-account" else ("listed", 1000.0, None))
    calls = []
    def observe(token, identity, model):
        calls.append((token, identity, model))
        catalog["state"] = "listed"
        return {"state": "listed", "reason": "listed", "observed_at": service.clock(),
                "retry_after": None}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", observe)
    body = {"original_input_hash": digest,
            "product_work": {"product_ref": "one-product", "step_ref": "recognition"}}
    return service, store, body, calls, catalog


def test_interrupted_catalog_probe_releases_only_its_watch_and_resumes_immediately(h, monkeypatch):
    from services.account_state_lock import background_read_stop, BackgroundReadStopped
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    stop = Event()
    with monkeypatch.context() as patch:
        def interrupted(_token):
            assert background_read_stop.get() is stop
            stop.set()
            raise BackgroundReadStopped("drain")

        patch.setattr(model_catalog_service, "observe_bound_model_for_watch",
                      type(model_catalog_service).observe_bound_model_for_watch.__get__(model_catalog_service))
        patch.setattr(model_catalog_service, "_active_accounts",
                      lambda: {"old-account": ("old-token", "Plus", "active", "fixture")})
        patch.setattr(model_catalog_service, "_fetch_models", interrupted)
        assert watch.observe_due(stop_event=stop) == 0
    assert stop.is_set() and background_read_stop.get() is None
    assert watch.observe_due(stop_event=stop) == 0
    assert calls == []
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 0
    assert watch.observe_due(stop_event=Event()) == 1
    assert calls == [("old-token", "old-account", "fixture-model")]
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 1
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "saved recognition"


def test_registered_original_observes_once_and_wakes_once(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    first = watch.register("owner", "first", body, source="internal:listing")
    assert first["state"] == "watching" and first["ready_version"] == 0
    assert watch.register("owner", "first", body, source="internal:listing") == first
    assert watch.observe_due(max_groups=2) == 1
    ready = watch.read("owner", "first", source="internal:listing")
    assert ready["state"] == "ready" and ready["ready_version"] == 1
    assert calls == [("old-token", "old-account", "fixture-model")]
    assert watch.observe_due(max_groups=2) == 0
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 1
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
        original = store.read_receipt(db, "text", "owner", "first")
    assert original["content"] == "saved recognition"


def test_pause_suspends_without_upstream_and_original_resume_rearms(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    assert watch.register("owner", "first", body, source="internal:listing")["state"] == "watching"
    work = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    paused = work.admission_control(identity, "one-product", True, 0)
    assert paused["admission_control"]["state"] == "paused"
    assert watch.observe_due() == 0
    suspended = watch.read("owner", "first", source="internal:listing")
    assert suspended["state"] == "suspended"
    service.clock.now += 301
    assert watch.observe_due() == 0
    assert watch.read("owner", "first", source="internal:listing")["version"] == suspended["version"]
    assert calls == []
    resumed = work.admission_control(identity, "one-product", False,
                                     paused["admission_control"]["version"])
    assert resumed["admission_control"]["state"] == "active"
    assert watch.register("owner", "first", body, source="internal:listing")["state"] == "watching"
    assert watch.observe_due() == 1
    assert len(calls) == 1


def test_foreign_owner_cannot_read_or_register_original(h, monkeypatch):
    service, _store, body, _calls, _catalog = _watch(h, monkeypatch)
    with pytest.raises(ConversationBindingError):
        service.eligibility_watch.register("other", "first", body, source="internal:listing")
    with pytest.raises(ConversationBindingError):
        service.eligibility_watch.read("other", "first", source="internal:listing")


def test_unknown_original_cannot_become_a_model_watch(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", "first")
        receipt.update(status="unknown", upstream_outcome="unknown")
        store.write_receipt(db, "text", "owner", "first", receipt)
    with pytest.raises(ConversationBindingError):
        service.eligibility_watch.register("owner", "first", body, source="internal:listing")
    assert service.eligibility_watch.read("owner", "first", source="internal:listing") is None
    assert calls == []


def test_owner_restores_same_account_then_idempotent_watch_rearms(h, monkeypatch):
    service, _store, body, calls, _catalog = _watch(h, monkeypatch)
    accounts = account_service.inspect_bound_chat_for_watch.__self__
    accounts.update_account("old-token", {"managed_disabled": True}, quiet=True)
    watch = service.eligibility_watch
    first = watch.register("owner", "first", body, source="internal:listing")
    assert first["state"] == "owner_required" and first["ready_version"] == 0
    assert watch.observe_due() == 0 and calls == []
    # This represents a separate authorized owner action, never the watcher.
    accounts.update_account("old-token", {"managed_disabled": False, "status": "正常"}, quiet=True)
    rearmed = watch.register("owner", "first", body, source="internal:listing")
    assert rearmed["state"] == "watching"
    assert watch.observe_due() == 1
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 1


def test_watch_refresh_never_password_relogs_or_enables_account(tmp_path, monkeypatch):
    path = tmp_path / "accounts.json"
    path.write_text('[{"access_token":"old","refresh_token":"saved","password":"secret",'
                    '"user_id":"person","account_id":"11111111-1111-4111-8111-111111111111","provider_account_identity":"same",'
                    '"conversation_binding_ids":["bound"],"source_type":"web","type":"Plus","status":"异常"}]')
    accounts = AccountService(JSONStorageBackend(path))
    revision = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")["revision"]
    calls = []
    monkeypatch.setattr(accounts, "_password_re_login_thread", lambda *_: calls.append("password"))
    monkeypatch.setattr(accounts, "_request_access_token_refresh",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("app_session_terminated")))
    result = accounts.refresh_bound_chat_for_watch("bound", "same", revision)
    assert result == {"state": "owner_required", "reason": "reauthorization_required"}
    assert calls == []
    accounts.update_account("old", {"managed_disabled": True}, quiet=True)
    assert accounts.refresh_bound_chat_for_watch("bound", "same", revision)["reason"] in {
        "account_identity_changed", "operator_disabled"}
    assert calls == []
    assert accounts.inspect_bound_text_model_account("bound", "same", "fixture-model") == "operator_disabled"


def test_watch_refresh_rejects_disabled_during_network_before_token_write(tmp_path, monkeypatch):
    path = tmp_path / "accounts.json"
    path.write_text('[{"access_token":"old","refresh_token":"saved",'
                    '"user_id":"person","account_id":"11111111-1111-4111-8111-111111111111","provider_account_identity":"same",'
                    '"conversation_binding_ids":["bound"],"source_type":"web","status":"异常"}]')
    accounts = AccountService(JSONStorageBackend(path))
    revision = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")["revision"]
    monkeypatch.setattr(accounts, "_request_access_token_refresh",
                        lambda *_: {"access_token": "new", "refresh_token": "rotated"})
    def verified(_token):
        accounts.update_account("old", {"managed_disabled": True}, quiet=True)
        return ("person", "11111111-1111-4111-8111-111111111111"), {"status": "正常"}
    monkeypatch.setattr(accounts, "_verified_chat_info", verified)
    result = accounts.refresh_bound_chat_for_watch("bound", "same", revision)
    assert result == {"state": "owner_required", "reason": "operator_disabled"}
    assert accounts.inspect_bound_text_model_account("bound", "same", "fixture-model") == "operator_disabled"
    assert "new" not in accounts._accounts


def test_watch_refresh_accepts_verified_same_account_oauth_rotation(tmp_path, monkeypatch):
    path = tmp_path / "accounts.json"
    workspace = "11111111-1111-4111-8111-111111111111"
    path.write_text('[{"access_token":"old","refresh_token":"saved",'
                    f'"user_id":"person","account_id":"{workspace}","provider_account_identity":"same",'
                    '"conversation_binding_ids":["bound"],"source_type":"web","type":"Plus","status":"异常"}]')
    accounts = AccountService(JSONStorageBackend(path))
    revision = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")["revision"]
    monkeypatch.setattr(accounts, "_request_access_token_refresh",
                        lambda *_: {"access_token": "new", "refresh_token": "rotated"})
    monkeypatch.setattr(accounts, "_verified_chat_info",
                        lambda _token: (("person", workspace), {"status": "正常"}))
    assert accounts.refresh_bound_chat_for_watch("bound", "same", revision) == {
        "state": "observed", "reason": "same_account_authorization_refreshed"}
    assert accounts.inspect_bound_text_model_account("bound", "same", "fixture-model") == "ready"
    assert accounts._bound_chat_token_for_watch("bound", "same", revision) is None
    fresh = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")
    assert accounts._bound_chat_token_for_watch("bound", "same", fresh["revision"]) == "new"


def test_watch_refresh_rejects_binding_removed_during_network(tmp_path, monkeypatch):
    path = tmp_path / "accounts.json"
    workspace = "11111111-1111-4111-8111-111111111111"
    path.write_text('[{"access_token":"old","refresh_token":"saved",'
                    f'"user_id":"person","account_id":"{workspace}","provider_account_identity":"same",'
                    '"conversation_binding_ids":["bound"],"source_type":"web","type":"Plus","status":"异常"}]')
    accounts = AccountService(JSONStorageBackend(path))
    revision = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")["revision"]
    monkeypatch.setattr(accounts, "_request_access_token_refresh",
                        lambda *_: {"access_token": "new", "refresh_token": "rotated"})
    def verified(_token):
        accounts.update_account("old", {"conversation_binding_ids": ["rebound"]}, quiet=True)
        return ("person", workspace), {"status": "正常"}
    monkeypatch.setattr(accounts, "_verified_chat_info", verified)
    result = accounts.refresh_bound_chat_for_watch("bound", "same", revision)
    assert result["state"] == "owner_required" and result["reason"] == "binding_unavailable"
    assert "new" not in accounts._accounts


def test_missing_stable_principal_never_exchanges_refresh_token(tmp_path, monkeypatch):
    path = tmp_path / "accounts.json"
    path.write_text('[{"access_token":"old","refresh_token":"saved",'
                    '"provider_account_identity":"same","conversation_binding_ids":["bound"],'
                    '"source_type":"web","status":"异常"}]')
    accounts = AccountService(JSONStorageBackend(path))
    revision = accounts.inspect_bound_chat_for_watch("bound", "same", "fixture-model")["revision"]
    monkeypatch.setattr(accounts, "_request_access_token_refresh",
                        lambda *_: (_ for _ in ()).throw(AssertionError("network must not run")))
    assert accounts.refresh_bound_chat_for_watch("bound", "same", revision) == {
        "state": "owner_required", "reason": "account_identity_changed"}


def test_same_physical_account_and_model_share_one_observation(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    second = {"client_request_id": "second", "client_conversation_id": "second-client",
              "model": "fixture-model", "provider_binding_id": "old-binding",
              "provider_account_identity": "old-account",
              "messages": [{"role": "user", "content": "second product"}],
              "product_work": {"product_ref": "two-product", "step_ref": "recognition"}}
    service.submit("owner", second, source="internal:listing")
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", "second")
        receipt.update(status="succeeded", upstream_outcome="completed", content="second result",
                       conversation_id="second-chat", parent_message_id="second-answer",
                       _submission_started=True, _upstream_terminal=True,
                       _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "second", receipt)
        digest = db.execute("SELECT request_hash FROM requests WHERE id='second'").fetchone()[0]
    second_body = {"original_input_hash": digest,
                   "product_work": {"product_ref": "two-product", "step_ref": "recognition"}}
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    watch.register("owner", "second", second_body, source="internal:listing")
    assert watch.observe_due(max_groups=2) == 2
    assert len(calls) == 1
    assert watch.read("owner", "second", source="internal:listing")["ready_version"] == 1


def test_model_429_retains_retry_after_as_observation_delay(h, monkeypatch):
    service, _store, body, calls, _catalog = _watch(h, monkeypatch)
    def rate_limited(token, identity, model):
        calls.append((token, identity, model))
        return {"state": "unknown", "reason": "catalog_rate_limited", "retry_after": 7}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", rate_limited)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    assert watch.observe_due() == 1
    result = watch.read("owner", "first", source="internal:listing")
    assert result["state"] == "watching" and result["ready_version"] == 0
    assert result["next_observe_at"] == service.clock() + 7
    assert watch.observe_due() == 0 and len(calls) == 1


def _register_other_product(service, store, request_id):
    product = f"product-{request_id}"
    service.submit("owner", {
        "client_request_id": request_id, "client_conversation_id": f"client-{request_id}",
        "model": "fixture-model", "provider_binding_id": "old-binding",
        "provider_account_identity": "old-account",
        "messages": [{"role": "user", "content": product}],
        "product_work": {"product_ref": product, "step_ref": "recognition"},
    }, source="internal:listing")
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", request_id)
        receipt.update(status="succeeded", upstream_outcome="completed", content="saved",
                       conversation_id=f"chat-{request_id}", parent_message_id=f"answer-{request_id}",
                       _submission_started=True, _upstream_terminal=True,
                       _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", request_id, receipt)
        digest = db.execute("SELECT request_hash FROM requests WHERE id=?", (request_id,)).fetchone()[0]
    service.eligibility_watch.register("owner", request_id, {
        "original_input_hash": digest,
        "product_work": {"product_ref": product, "step_ref": "recognition"},
    }, source="internal:listing")


def test_actual_429_deadline_is_shared_with_new_same_account_product(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    def rate_limited(token, identity, model):
        calls.append((token, identity, model))
        return {"state": "unknown", "reason": "catalog_rate_limited", "retry_after": 3600}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", rate_limited)
    watch.register("owner", "first", body, source="internal:listing")
    assert watch.observe_due() == 1
    deadline = service.clock() + 3600
    assert watch.read("owner", "first", source="internal:listing")["next_observe_at"] == deadline
    _register_other_product(service, store, "later")
    assert watch.next_due_at() == deadline
    assert watch.observe_due() == 0 and len(calls) == 1
    service.clock.now += 3599
    assert watch.observe_due() == 0 and len(calls) == 1
    assert watch.next_due_at() == deadline
    service.clock.now += 1
    assert watch.observe_due(max_groups=1) == 2
    assert len(calls) == 2


def test_group_fanout_is_bounded_and_preserves_future_due(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    due_ids = ["first"]
    for index in range(9):
        request_id = f"due-{index}"
        _register_other_product(service, store, request_id)
        due_ids.append(request_id)
    _register_other_product(service, store, "future")
    from services.text_eligibility_watch import _key, MAX_MARKERS_PER_PAGE
    with store.transaction() as db:
        future = store.runtime(db, _key("owner", "future"))
        future["next_observe_at"] = service.clock() + 1000
        store.set_runtime(db, _key("owner", "future"), future)
    page_counts = []
    apply_page = watch._apply_page
    def record_page(*args):
        result = apply_page(*args)
        page_counts.append(result[0])
        return result
    monkeypatch.setattr(watch, "_apply_page", record_page)
    assert watch.observe_due(max_groups=1) == len(due_ids)
    assert len(calls) == 1
    assert page_counts[:2] == [MAX_MARKERS_PER_PAGE, len(due_ids) - MAX_MARKERS_PER_PAGE]
    assert sum(watch.read("owner", request_id, source="internal:listing")["state"] == "ready"
               for request_id in due_ids) == len(due_ids)
    assert watch.read("owner", "future", source="internal:listing")["next_observe_at"] == service.clock() + 1000
    assert watch.observe_due(max_groups=1) == 0 and len(calls) == 1
    assert watch.read("owner", "future", source="internal:listing")["state"] == "watching"


def test_registration_during_network_does_not_borrow_earlier_proof(h, monkeypatch):
    service, store, body, calls, catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    def observe(token, identity, model):
        calls.append((token, identity, model))
        _register_other_product(service, store, "during-network")
        catalog["state"] = "listed"
        return {"state": "listed", "reason": "listed", "observed_at": service.clock()}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", observe)
    assert watch.observe_due(max_groups=1) == 1
    assert watch.read("owner", "first", source="internal:listing")["state"] == "ready"
    assert watch.read("owner", "during-network", source="internal:listing")["state"] == "watching"
    assert len(calls) == 1


def test_paged_observation_resumes_after_interruption_without_second_directory_get(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    for index in range(9):
        _register_other_product(service, store, f"due-{index}")
    apply_page = watch._apply_page
    pages = 0
    def interrupted_page(*args):
        nonlocal pages
        pages += 1
        if pages == 2:
            raise RuntimeError("watcher process stopped between transactions")
        return apply_page(*args)
    monkeypatch.setattr(watch, "_apply_page", interrupted_page)
    with pytest.raises(RuntimeError, match="between transactions"):
        watch.observe_due(max_groups=1)
    assert len(calls) == 1
    assert watch.next_due_at() == service.clock() + 30
    service.clock.now += 31
    from services.text_eligibility_watch import TextEligibilityWatch
    from services.model_service import ModelCatalogService
    import services.model_service as model_module
    accounts = account_service.inspect_bound_chat_for_watch.__self__
    fresh_catalog = ModelCatalogService(accounts, clock=service.clock)
    assert fresh_catalog.inspect_prepared_bound_model("old-account", "fixture-model")[0] == "catalog_unavailable"
    monkeypatch.setattr(model_module, "model_catalog_service", fresh_catalog)
    restarted_watch = TextEligibilityWatch(store, clock=service.clock)
    assert restarted_watch.observe_due(max_groups=1) == 2
    assert len(calls) == 1
    assert all(restarted_watch.read("owner", rid, source="internal:listing")["state"] == "ready"
               for rid in ["first", *(f"due-{index}" for index in range(9))])


def test_paged_proof_stops_on_credential_change_before_later_members(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    ids = ["first"]
    for index in range(9):
        request_id = f"due-{index}"
        _register_other_product(service, store, request_id)
        ids.append(request_id)
    accounts = account_service.inspect_bound_chat_for_watch.__self__
    apply_page = watch._apply_page
    pages = 0
    def changed_after_page(*args):
        nonlocal pages
        result = apply_page(*args)
        pages += 1
        if pages == 1:
            accounts.update_account("old-token", {"refresh_token": "rotated"}, quiet=True)
        return result
    monkeypatch.setattr(watch, "_apply_page", changed_after_page)
    assert watch.observe_due(max_groups=1) == 8
    assert len(calls) == 1
    assert sum(watch.read("owner", rid, source="internal:listing")["state"] == "ready"
               for rid in ids) == 8
    assert sum(watch.read("owner", rid, source="internal:listing")["state"] == "watching"
               for rid in ids) == 2


def test_paged_proof_stops_on_plan_change_before_later_members(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    ids = ["first"]
    for index in range(9):
        request_id = f"due-{index}"
        _register_other_product(service, store, request_id)
        ids.append(request_id)
    accounts = account_service.inspect_bound_chat_for_watch.__self__
    apply_page = watch._apply_page
    pages = 0
    def plan_changed_after_page(*args):
        nonlocal pages
        result = apply_page(*args)
        pages += 1
        if pages == 1:
            accounts.update_account("old-token", {"type": "Free"}, quiet=True)
        return result
    monkeypatch.setattr(watch, "_apply_page", plan_changed_after_page)
    assert watch.observe_due(max_groups=1) == 8
    assert len(calls) == 1
    assert sum(watch.read("owner", rid, source="internal:listing")["state"] == "ready"
               for rid in ids) == 8
    assert sum(watch.read("owner", rid, source="internal:listing")["state"] == "watching"
               for rid in ids) == 2

    # Free is eligible on its own observed directory, without rechecking
    # members that already received their original proof.
    assert watch.observe_due(max_groups=1) == 2
    assert len(calls) == 2
    assert all(watch.read("owner", rid, source="internal:listing")["ready_version"] == 1
               for rid in ids)


def test_account_change_during_directory_read_cannot_create_ready_proof(h, monkeypatch):
    service, _store, body, calls, catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    accounts = account_service.inspect_bound_chat_for_watch.__self__
    def changed_during_read(token, identity, model):
        calls.append((token, identity, model))
        catalog["state"] = "listed"
        accounts.update_account("old-token", {"managed_disabled": True}, quiet=True)
        return {"state": "listed", "reason": "listed", "observed_at": service.clock()}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", changed_during_read)
    assert watch.observe_due(max_groups=1) == 0
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 0
    assert len(calls) == 1


def test_paged_proof_rechecks_each_product_work_before_adoption(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    ids = ["first"]
    for index in range(9):
        request_id = f"due-{index}"
        _register_other_product(service, store, request_id)
        ids.append(request_id)
    work = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    apply_page = watch._apply_page
    pages = 0
    paused_id = None
    def pause_between_pages(*args):
        nonlocal pages, paused_id
        result = apply_page(*args)
        pages += 1
        if pages == 1:
            paused_id = next(rid for rid in ids if watch.read("owner", rid, source="internal:listing")["state"] == "watching")
            work.admission_control(identity, f"product-{paused_id}", True, 0)
        return result
    monkeypatch.setattr(watch, "_apply_page", pause_between_pages)
    assert watch.observe_due(max_groups=1) == len(ids)
    assert len(calls) == 1
    assert watch.read("owner", paused_id, source="internal:listing")["state"] == "suspended"


def test_durable_group_lease_prevents_parallel_network_reads(h, monkeypatch):
    service, store, body, calls, catalog = _watch(h, monkeypatch)
    entered, release = Event(), Event()
    def observe(token, identity, model):
        calls.append((token, identity, model))
        entered.set()
        assert release.wait(3)
        catalog["state"] = "listed"
        return {"state": "listed", "reason": "listed", "retry_after": None}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", observe)
    watch = service.eligibility_watch
    watch.register("owner", "first", body, source="internal:listing")
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(watch.observe_due)
        assert entered.wait(3)
        assert watch.observe_due() == 0
        assert len(calls) == 1
        release.set()
        assert future.result(timeout=3) == 1
    assert watch.read("owner", "first", source="internal:listing")["ready_version"] == 1


def test_pause_resume_during_network_invalidates_old_observation(h, monkeypatch):
    service, _store, body, _calls, catalog = _watch(h, monkeypatch)
    watch = service.eligibility_watch
    work = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    def observe(_token, _identity, _model):
        paused = work.admission_control(identity, "one-product", True, 0)
        work.admission_control(identity, "one-product", False,
                               paused["admission_control"]["version"])
        catalog["state"] = "listed"
        return {"state": "listed", "reason": "listed", "retry_after": None}
    monkeypatch.setattr(model_catalog_service, "observe_bound_model_for_watch", observe)
    watch.register("owner", "first", body, source="internal:listing")
    assert watch.observe_due() == 1
    result = watch.read("owner", "first", source="internal:listing")
    assert result["state"] == "watching" and result["ready_version"] == 0
    assert result["reason"] == "product_work_resumed"


def test_trusted_registration_and_pure_get_keep_original_identity(h, monkeypatch):
    service, store, body, calls, _catalog = _watch(h, monkeypatch)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI(); app.include_router(ai.create_router())
    url = "/api/conversation-bindings/text-requests/first/eligibility-watch"
    with TestClient(app) as client:
        assert client.post(url, json=body).status_code == 200
        assert client.post(url, json=body).json()["version"] == 1
        assert client.get("/api/conversation-bindings/text-requests/first/account-handoff").json()[
            "eligibility_watch"]["state"] == "watching"
        assert client.post(url, json={**body, "extra": True}).status_code == 422
        assert client.post(url.replace("first", "other"), json=body).status_code == 404
    assert calls == []
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_short_watch_wakes_do_not_repeat_legacy_all_account_refresh(monkeypatch, tmp_path):
    from services.text_task_service import text_task_service
    calls = []
    # Supply real local candidates so test order cannot decide whether
    # admission has already bound a watcher to the process-wide service.
    accounts = AccountService(JSONStorageBackend(tmp_path / "accounts.json"))
    accounts.add_accounts(["one", "depleted"])
    accounts.update_account("depleted", {"limits_progress": [{"feature_name": "image_gen", "remaining": 0}]}, quiet=True)
    accounts.bind_capacity_watcher(lambda: None, lambda _identity: True)
    monkeypatch.setattr(support, "account_service", accounts)
    monkeypatch.setattr(accounts, "list_limited_tokens", lambda: ["depleted"])
    monkeypatch.setattr(accounts, "list_normal_tokens", lambda: ["one"])
    monkeypatch.setattr(support.account_service, "list_expiring_access_tokens", lambda: [])
    monkeypatch.setattr(support.account_service, "list_refresh_token_keepalive_tokens", lambda: [])
    refreshed = Event()

    def refresh(tokens):
        calls.append(tuple(tokens))
        refreshed.set()

    monkeypatch.setattr(support.account_service, "refresh_accounts", refresh)
    monkeypatch.setattr(text_task_service.eligibility_watch, "observe_due",
                        lambda **_kwargs: calls.append("watch"))
    monkeypatch.setattr(text_task_service.eligibility_watch, "next_due_at", lambda: None)
    class ThreeTicks:
        count = 0
        def is_set(self):
            return self.count >= 3
        def wait(self, _seconds):
            # Give the background refresh its first turn before advancing
            # through the remaining simulated ticks and stopping the watcher.
            if not self.count:
                refreshed.wait(2)
            self.count += 1
    worker = support.start_limited_account_watcher(ThreeTicks())
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert [call for call in calls if isinstance(call, tuple)] == [("one",)]
    assert calls.count("watch") == 3
