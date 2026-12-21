"""API/receipt integration with no upstream calls or controller threads."""
import asyncio
import json
import threading
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api import ai, image_tasks, product_works
from api.image_inputs import _payload_from_fields
from services.text_task_service import TextTaskService
from services.image_task_service import ImageTaskService, _request_hash
from services.product_work import ProductWorkService
from services.work_lifecycle import WorkLifecycleError, WorkLifecycleService
from test.test_original_operation_budget import local_upstream


IDENTITY = {"id": "owner", "role": "admin", "_trusted_source": "internal:wb-to-ozon"}
META = {"product_ref": "org/batch/product/rev1", "step_ref": "title"}
FAIR_META = {**META, "fairness": {"organization_id": "company", "subject_id": "alice",
                              "root_workflow_id": "root-a"}}


@pytest.fixture
def services(tmp_path):
    admission = SimpleNamespace(wake=Mock())
    text = TextTaskService(tmp_path / "tasks.sqlite3", admission=admission, runner=Mock())
    images = ImageTaskService(tmp_path / "images.json", store=text.store, admission=admission,
                              generation_handler=Mock(), edit_handler=Mock())
    return text, images, ProductWorkService(text, images)


def text_body(rid="text-1", metadata=META):
    return {"client_request_id": rid, "client_conversation_id": "original-client",
            "messages": [{"role": "user", "content": "original task"}],
            **({"product_work": metadata} if metadata is not None else {})}


def image_submit(images, rid="image-1", metadata=None, identity=IDENTITY):
    return images.submit_generation(identity, client_task_id=rid, prompt="original image", model="gpt-image-2",
                                    size=None, product_work=metadata)


def test_mixed_acceptance_shares_parent_without_generic_work_or_upstream(services):
    text, images, product = services
    first = text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    second = image_submit(images, metadata={**META, "step_ref": "main-image"})
    state = product.get(IDENTITY, META["product_ref"])
    assert state["state"] == "queued" and not state["slot_held"]
    assert {(m["kind"], m["request_id"]) for m in state["members"]} == {("text", "text-1"), ("image", "image-1")}
    assert first["product_work"] == {"protocol": "product-work-v1", **META}
    assert second["product_work"]["product_ref"] == META["product_ref"]
    with text.store.connect() as db:
        rows = list(text.store.receipts(db))
        assert len({r["_product_work_key"] for _, _, _, r in rows}) == 1
        assert not any(r.get("_work_key") for _, _, _, r in rows)
        image = text.store.read_receipt(db, "image", "owner", "image-1")
        assert text.store.load_input(image["_input_ref"])["payload"]["retain_conversation"] is True
    text.runner.assert_not_called(); images.generation_handler.assert_not_called()


def test_manual_text_cursor_can_start_bound_product_image_without_rewriting_unknown_original(services, monkeypatch):
    text, images, product = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    manual = {
        "status": "succeeded", "source": "manual_followup", "original_request_id": "text-1",
        "provider_binding_id": "binding", "provider_account_identity": "account",
        "client_conversation_id": "original-client", "conversation_id": "manual-conversation",
        "source_request_message_id": "manual-user", "source_message_id": "manual-final",
        "parent_message_id": "manual-final", "content": "approved title", "adopted_at": 1.0,
    }
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "owner", "text-1")
        original.update(status="unknown", upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        request_message_id="original-user", request_parent_message_id="root",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="manual-conversation", parent_message_id="original-cursor",
                        manual_result=manual)
        text.store.write_receipt(db, "text", "owner", "text-1", original)
    # Manual-only is an explicit adopted terminal cursor, not a fabricated
    # original success; ProductWork may close it through a fresh archive read.
    assert "PRODUCT_WORK_TURN_UNFINISHED" not in product.get(IDENTITY, META["product_ref"])["blocked_reasons"]
    copy_body = {**text_body("manual-copy", {**META, "step_ref": "copy"}),
                 **{key: manual[key] for key in (
                     "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")},
                 "parent_message_id": manual["parent_message_id"]}
    text.submit("owner", copy_body, source=IDENTITY["_trusted_source"])
    with text.store.transaction() as db:
        copy = text.store.read_receipt(db, "text", "owner", "manual-copy")
        copy.update(status="succeeded", upstream_outcome="completed", content="approved copy",
                    parent_message_id="copy-final", _submission_started=True, _upstream_terminal=True)
        text.store.write_receipt(db, "text", "owner", "manual-copy", copy)
    image = images.submit_generation(
        IDENTITY, client_task_id="manual-main-image", prompt="main image", model="gpt-image-2", size=None,
        product_work={**META, "step_ref": "main-image"},
        **{key: manual[key] for key in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id",
            "conversation_id")}, parent_message_id="copy-final",
    )
    with text.store.connect() as db:
        original = text.store.read_receipt(db, "text", "owner", "text-1")
        image_row = text.store.read_receipt(db, "image", "owner", "manual-main-image")
        saved_payload = text.store.load_input(image_row["_input_ref"])["payload"]
    assert original["status"] == "unknown" and original["upstream_outcome"] == "unknown"
    assert original["parent_message_id"] == "original-cursor" and original["manual_result"] == manual
    assert image["status"] == "queued" and saved_payload["parent_message_id"] == "copy-final"
    assert saved_payload["conversation_id"] == "manual-conversation"
    # The generic text tail then image form one strict same-conversation chain.
    with text.store.transaction() as db:
        image_row = text.store.read_receipt(db, "image", "owner", "manual-main-image")
        image_row.update(status="success", upstream_outcome="generated", binding_status="bound",
                         data=[{"b64_json": "aW1hZ2U="}], upstream_unfinished=False,
                         parent_message_id="image-final")
        text.store.write_receipt(db, "image", "owner", "manual-main-image", image_row)
    closing = product.close(IDENTITY, META["product_ref"], expected_version=1)
    assert closing["state"] == "closing" and closing["archive"]["pending"] == 1
    # Exercise the generic archive worker/ack, not only close's pending state.
    def archive_image(owner, request_id, archived):
        assert (owner, request_id, archived) == ("owner", "manual-main-image", True)
        with text.store.connect() as db:
            row = text.store.read_receipt(db, "image", owner, request_id)
        assert row["parent_message_id"] == "image-final"
        return {"request_id": request_id, "conversation_id": "manual-conversation", "archived": True}
    monkeypatch.setattr(images, "archive_product_work", archive_image)
    lifecycle = WorkLifecycleService(text, images)
    assert lifecycle.process_one()
    done = product.get(IDENTITY, META["product_ref"])
    assert done["state"] == "completed" and not done["slot_held"] and not done["cleanup_pending"]
    assert done["archive"] == {"total": 1, "confirmed": 1, "pending": 0}
    with text.store.connect() as db:
        after = text.store.read_receipt(db, "text", "owner", "text-1")
    assert after == original


@pytest.mark.parametrize("scenario", ["normal", "lost_readback", "changed_source", "alias_tail"])
def test_manual_only_product_archive_uses_verified_source_and_recovers_confirmation(services, monkeypatch, scenario):
    import services.conversation_binding_service as bindings
    from services.openai_backend_api import OpenAIBackendAPI
    from services.product_work import record_slot
    from test.test_stalled_text_diagnostics import manual_followup_document

    text, images, product = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "owner", "text-1")
        original.update(status="unknown", upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        request_message_id="original-user", request_parent_message_id="root",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="manual-conversation", parent_message_id="original-cursor")
        record_slot(text.store, db, original)
        text.store.write_receipt(db, "text", "owner", "text-1", original)
    state = SimpleNamespace(document=manual_followup_document(original), patches=0, lose=False)
    state.document["mapping"]["original-user"]["parent"] = "root"

    class Backend:
        base_url = "https://fixture.invalid"
        set_conversation_archived = OpenAIBackendAPI.set_conversation_archived
        def __init__(self, **_):
            self.session = SimpleNamespace(patch=self.patch)
        def _headers(self, _path, headers):
            return headers
        def _get_conversation(self, conversation_id, **_):
            assert conversation_id == "manual-conversation"
            if state.lose:
                state.lose = False
                raise TimeoutError("archive PATCH succeeded; readback interrupted")
            return deepcopy(state.document)
        def patch(self, url, **kwargs):
            assert url.endswith("/conversation/manual-conversation")
            assert kwargs["json"] == {"is_archived": True}
            state.patches += 1
            state.document["is_archived"] = True
            state.lose = scenario == "lost_readback" and state.patches == 1
            return SimpleNamespace(status_code=200)
        def close(self):
            pass

    accounts = Mock()
    accounts.get_bound_account_identity.return_value = "account"
    accounts.get_bound_text_access_token.return_value = "fixture-token"
    accounts.conversation_binding_lock.side_effect = lambda *_: nullcontext()
    monkeypatch.setattr(bindings, "account_service", accounts)
    monkeypatch.setattr(bindings, "OpenAIBackendAPI", Backend)
    # The real manual service validates the fake transport's document and
    # writes the result; the test does not inject a trusted manual_result.
    result = text.recover_manual_followup("owner", "text-1", provider_binding_id="binding",
        provider_account_identity="account", client_conversation_id="original-client")
    assert result["manual_result"]["source_message_id"] == "manual-final"
    with text.store.connect() as db:
        adopted = text.store.read_receipt(db, "text", "owner", "text-1")
    if scenario == "alias_tail":
        foreign = {**text_body("alias-copy", {**META, "step_ref": "alias-copy"}),
                   "provider_binding_id": "other-binding", "provider_account_identity": "account",
                   "client_conversation_id": "other-alias", "conversation_id": "manual-conversation",
                   "parent_message_id": "unrelated-parent"}
        text.submit("owner", foreign, source=IDENTITY["_trusted_source"])
        with text.store.transaction() as db:
            tail = text.store.read_receipt(db, "text", "owner", "alias-copy")
            tail.update(status="succeeded", upstream_outcome="completed", content="other answer",
                        parent_message_id="other-final", _upstream_terminal=True)
            text.store.write_receipt(db, "text", "owner", "alias-copy", tail)
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
            product.close(IDENTITY, META["product_ref"], expected_version=1)
        assert state.patches == 0
        return
    if scenario == "changed_source":
        state.document["mapping"]["manual-final"]["message"]["content"]["parts"] = ["changed answer"]
    closing = product.close(IDENTITY, META["product_ref"], expected_version=1)
    assert closing["state"] == "closing" and closing["slot_held"]
    clock = [product.clock()]
    lifecycle = WorkLifecycleService(text, images, clock=lambda: clock[0])
    assert lifecycle.process_one()
    current = product.get(IDENTITY, META["product_ref"])
    if scenario == "changed_source":
        assert current["state"] == "closing" and current["slot_held"]
        assert current["archive"]["confirmed"] == 0 and state.patches == 0
    else:
        if scenario == "lost_readback":
            assert current["state"] == "closing" and current["slot_held"]
            assert current["archive"]["confirmed"] == 0 and state.patches == 1
            clock[0] += 300
            # Recreate the worker against the same durable state: its next
            # precheck confirms the already archived source without PATCH.
            lifecycle = WorkLifecycleService(text, images, clock=lambda: clock[0])
            assert lifecycle.process_one()
        done = product.get(IDENTITY, META["product_ref"])
        assert done["state"] == "completed" and not done["slot_held"] and not done["cleanup_pending"]
        assert done["archive"] == {"total": 1, "confirmed": 1, "pending": 0}
        assert state.patches == 1
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "owner", "text-1") == adopted


def test_original_ids_remain_idempotent_and_changed_product_conflicts(services):
    text, images, product = services
    source = IDENTITY["_trusted_source"]
    text.submit("owner", text_body(), source=source)
    text.submit("owner", text_body(), source=source)
    image_submit(images, metadata={**META, "step_ref": "image"})
    image_submit(images, metadata={**META, "step_ref": "image"})
    assert len(product.get(IDENTITY, META["product_ref"])["members"]) == 2
    from services.conversation_binding_service import ConversationBindingError
    with pytest.raises(ConversationBindingError, match="different input"):
        text.submit("owner", text_body(metadata={**META, "product_ref": "different"}), source=source)
    with pytest.raises(ValueError, match="different immutable"):
        image_submit(images, metadata={**META, "product_ref": "different", "step_ref": "image"})
    with pytest.raises(WorkLifecycleError) as exc:
        text.validate_submission("owner", text_body(), source="internal:content")
    assert exc.value.code == "PRODUCT_WORK_SOURCE_CONFLICT"
    with pytest.raises(WorkLifecycleError) as exc:
        image_submit(images, metadata={**META, "step_ref": "image"},
                     identity={**IDENTITY, "_trusted_source": "internal:content"})
    assert exc.value.code == "PRODUCT_WORK_SOURCE_CONFLICT"


def test_optional_contract_preserves_legacy_payload_and_rejects_null_extra_fields():
    model = ai.ConversationBindingTextRequest(client_conversation_id="c", messages=[])
    assert "product_work" not in model.model_dump()
    for bad in (None, {}, {**META, "priority": 100}, {**META, "step_ref": 1}):
        with pytest.raises(ValidationError):
            ai.ConversationBindingTextRequest(client_conversation_id="c", messages=[], product_work=bad)
        with pytest.raises(ValidationError):
            image_tasks.ImageGenerationTaskRequest(client_task_id="i", prompt="p", product_work=bad)
    payload = {"prompt": "p", "model": "gpt-image-2"}
    assert _request_hash("generate", payload) != _request_hash("generate", {**payload, "_product_work": META})
    for encoded in (META, json.dumps(META)):
        parsed = _payload_from_fields({"prompt": "p", "product_work": encoded})
        assert parsed["product_work"] == META
    assert "product_work" not in _payload_from_fields({"prompt": "p"})


def test_explicit_product_never_falls_back_without_admission_or_source(services):
    text, images, _ = services
    with pytest.raises(WorkLifecycleError) as exc:
        text.submit("owner", text_body(), source="key:owner")
    assert exc.value.status == 403
    with pytest.raises(WorkLifecycleError) as exc:
        image_submit(images, metadata=META, identity={**IDENTITY, "role": "user"})
    assert exc.value.status == 403
    text.admission = images.admission = None
    for call in (lambda: text.submit("owner", text_body(), source=IDENTITY["_trusted_source"]),
                 lambda: image_submit(images, metadata=META)):
        with pytest.raises(WorkLifecycleError) as exc:
            call()
        assert exc.value.code == "PRODUCT_WORK_UNAVAILABLE"
    with text.store.connect() as db:
        assert not list(text.store.receipts(db))


def test_parent_api_strict_auth_and_durable_close(services, monkeypatch):
    text, _, service = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    assert client.get("/api/product-works/capabilities").status_code == 403
    caps = client.get("/api/product-works/capabilities", headers=headers)
    assert caps.json()["shared_capacity_scope"] == "provider"
    assert caps.json()["capacity_source"] == "eligible_chat_turn_total"
    assert caps.json()["admission_scope"] == "product"
    assert caps.json()["product_count_limit"] == 0
    assert caps.json()["retained_products_consume_capacity"] is False
    assert caps.json()["admission_control"] is True
    assert caps.json()["resume"] is True
    assert caps.json()["cancel_unsent_text_step"] is True
    assert caps.headers["cache-control"] == "private, no-store"
    status = client.get("/api/product-works", params={"product_ref": META["product_ref"]}, headers=headers)
    assert status.json()["members"][0]["request_id"] == "text-1"
    assert status.json()["version"] == 1
    for invalid in ({"results_saved": 1}, {"results_saved": False}, {"results_saved": True, "priority": 3}):
        assert client.post("/api/product-works/close", headers=headers,
            json={"product_ref": META["product_ref"], **invalid}).status_code == 422
    assert client.post("/api/product-works/close", headers=headers,
        json={"product_ref": META["product_ref"], "results_saved": True}).status_code == 409
    cancel = client.post("/api/product-works/close", headers=headers,
        json={"product_ref": META["product_ref"], "results_saved": True, "outcome": "cancelled"})
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["state"] == "cancelled"
    assert text.read("owner", "text-1")["status"] == "cancelled"


def test_capabilities_held_admission_lock_does_not_freeze_unrelated_event_loop_response(monkeypatch):
    """A capacity lock may wait, but it must not occupy the ASGI event loop."""
    async def exercise():
        capacity_lock = threading.Lock()
        entered_capacity_read = threading.Event()
        capacity_finished = threading.Event()
        fallback_released = threading.Event()
        gate_released = threading.Event()
        capacity_lock.acquire()

        class BlockingService:
            def product_capacity_limit(self):
                entered_capacity_read.set()
                with capacity_lock:
                    capacity_finished.set()
                    return 7

        monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
        monkeypatch.setattr(product_works, "get_product_work_service", lambda: BlockingService())
        app = FastAPI()

        @app.get("/event-loop-alive")
        async def event_loop_alive():
            return {"alive": True}

        app.include_router(product_works.create_router())

        def emergency_release():
            # A regression must fail instead of indefinitely wedging the test
            # event loop while it waits in the synchronous capacity lock.
            if not capacity_finished.is_set() and not gate_released.is_set():
                fallback_released.set()
                capacity_lock.release()
                gate_released.set()

        watchdog = threading.Timer(1.0, emergency_release)
        watchdog.start()
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                capability = asyncio.create_task(client.get(
                    "/api/product-works/capabilities", headers={"x-workbench-consumer": "wb-to-ozon"},
                ))
                assert await asyncio.to_thread(entered_capacity_read.wait, 0.5)
                assert not fallback_released.is_set()
                heartbeat = await asyncio.wait_for(client.get("/event-loop-alive"), timeout=0.25)
                assert heartbeat.json() == {"alive": True}
                assert not capacity_finished.is_set()
                capacity_lock.release()
                gate_released.set()
                response = await asyncio.wait_for(capability, timeout=0.5)
            assert response.status_code == 200
            assert response.json()["product_count_limit"] == 7
            assert not fallback_released.is_set()
        finally:
            watchdog.cancel()
            if not gate_released.is_set() and not capacity_finished.is_set():
                capacity_lock.release()

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [None, "identity", "settings", "account", "read"])
def test_capability_probe_separates_thread_identity_and_lock_waits(monkeypatch, failure):
    from services import pool_admission

    clock = [100.0]
    logs = []
    probe = "c9eb244a-c480-4b82-8d95-1676ea89151a"
    secret = "authorization-and-provider-body-must-not-be-logged"

    def advance(seconds):
        clock[0] += seconds

    @contextmanager
    def guard(name, seconds):
        advance(seconds)
        if failure == name:
            raise RuntimeError(secret)
        yield

    admission = object.__new__(pool_admission.PoolAdmission)
    admission._settings_guard = lambda: guard("settings", 0.011)
    admission._account_guard = lambda: guard("account", 0.017)
    admission._settings = lambda: {"chat_account_concurrency": 2}

    def rows():
        advance(0.023)
        if failure == "read":
            raise RuntimeError(secret)
        return []

    admission._rows = rows
    service = ProductWorkService(SimpleNamespace(admission=admission, store=None), None)

    def identity(*args, **kwargs):
        advance(0.005)
        if failure == "identity":
            raise WorkLifecycleError("AUTH_REQUIRED", 403)
        return IDENTITY

    async def threadpool(fn, *args):
        advance(0.003)
        return fn(*args)

    monkeypatch.setattr(product_works, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool_admission, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(product_works, "run_in_threadpool", threadpool)
    monkeypatch.setattr(product_works, "require_identity", identity)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    monkeypatch.setattr(product_works.logger, "info", lambda entry: logs.append(deepcopy(entry)))
    app = FastAPI(); app.include_router(product_works.create_router())
    response = TestClient(app, raise_server_exceptions=False).get(
        "/api/product-works/capabilities",
        headers={"x-workbench-consumer": "wb-to-ozon", "x-workbench-capability-probe": probe,
                 "Authorization": secret},
    )
    expected_status = 403 if failure == "identity" else 500 if failure else 200
    assert response.status_code == expected_status
    assert len(logs) == 2
    assert [x["stage"] for x in logs] == ["received", "completed"]
    assert all(x["probe_id"] == probe for x in logs)
    complete = logs[1]
    assert complete["status"] == expected_status
    assert complete["threadpool_wait_ms"] == pytest.approx(3)
    assert complete["identity_ms"] == pytest.approx(5)
    if failure != "identity":
        assert complete["settings_lock_wait_ms"] == pytest.approx(11)
    if failure not in {"identity", "settings"}:
        assert complete["account_lock_wait_ms"] == pytest.approx(17)
    if failure not in {"identity", "settings", "account"}:
        assert complete["capacity_read_ms"] == pytest.approx(23)
    if not failure:
        assert response.json()["product_count_limit"] == 0
        assert complete["duration_ms"] == pytest.approx(59)
    assert secret not in json.dumps(logs)
    assert "Authorization" not in json.dumps(logs)


@pytest.mark.parametrize("probe", [None, "private-token", " c9eb244a-c480-4b82-8d95-1676ea89151a",
                                  "c9eb244ac4804b828d951676ea89151a"])
def test_capability_probe_missing_or_invalid_is_not_reflected(services, monkeypatch, probe):
    logs = []
    monkeypatch.setattr(product_works.logger, "info", lambda entry: logs.append(deepcopy(entry)))
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: services[2])
    app = FastAPI(); app.include_router(product_works.create_router())
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    if probe is not None:
        headers["x-workbench-capability-probe"] = probe
    response = TestClient(app).get("/api/product-works/capabilities", headers=headers)
    assert response.status_code == 200
    assert all(entry["probe_id"] is None for entry in logs)
    assert "x-workbench-capability-probe" not in response.headers
    if probe is not None:
        assert probe not in json.dumps(logs)


def test_capability_logging_failure_does_not_change_read(services, monkeypatch):
    def broken_log(entry):
        raise RuntimeError("logger unavailable")
    monkeypatch.setattr(product_works.logger, "info", broken_log)
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: services[2])
    app = FastAPI(); app.include_router(product_works.create_router())
    response = TestClient(app).get("/api/product-works/capabilities",
                                  headers={"x-workbench-consumer": "wb-to-ozon"})
    assert response.status_code == 200
    assert response.json()["product_count_limit"] == 0


def test_capacity_api_does_not_block_settings_or_report_false_zero_while_accounts_are_locked(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from test.test_pool_admission import build
    accounts, store, admission = build(tmp_path)
    service = ProductWorkService(SimpleNamespace(admission=admission, store=store), None)
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI()
    app.include_router(product_works.create_router())
    with TestClient(app) as client, ThreadPoolExecutor(1) as executor:
        def request():
            return client.get("/api/product-works/capabilities", headers={"x-workbench-consumer": "wb-to-ozon"})

        with accounts.admission_transaction():
            response = executor.submit(request).result(timeout=2)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "PRODUCT_WORK_UNAVAILABLE"
        assert "product_count_limit" not in response.json()
        resumed = request()
        assert resumed.status_code == 200
        assert resumed.json()["product_count_limit"] == 0  # The actual empty file has now been read.


@pytest.mark.parametrize("wrapped", [False, True])
def test_capability_probe_preserves_no_argument_legacy_capacity_reader(monkeypatch, wrapped):
    calls = []
    def read():
        calls.append(True)
        return 6
    legacy = SimpleNamespace(product_capacity_limit=read)
    service = ProductWorkService(SimpleNamespace(store=None, admission=legacy), None) if wrapped else legacy
    logs = []
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    monkeypatch.setattr(product_works.logger, "info", lambda entry: logs.append(deepcopy(entry)))
    app = FastAPI(); app.include_router(product_works.create_router())
    response = TestClient(app).get("/api/product-works/capabilities", headers={
        "x-workbench-consumer": "wb-to-ozon",
        "x-workbench-capability-probe": "c9eb244a-c480-4b82-8d95-1676ea89151a",
    })
    assert response.status_code == 200
    assert response.json()["product_count_limit"] == 6
    assert len(calls) == 1
    assert logs[-1]["stage"] == "completed"
    assert "account_lock_wait_ms" not in logs[-1]


def test_capabilities_complete_while_unrelated_shared_settings_guard_is_held(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from services.config import ConfigStore
    from services.pool_admission import PoolAdmission

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auth-key": "fixture-only"}))
    config = ConfigStore(path)
    admission = object.__new__(PoolAdmission)
    admission.settings = config.resource_settings
    admission.accounts = SimpleNamespace(admission_transaction=nullcontext, admission_accounts=lambda: [])
    service = ProductWorkService(SimpleNamespace(admission=admission, store=None), None)
    logs = []
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    monkeypatch.setattr(product_works.logger, "info", lambda entry: logs.append(deepcopy(entry)))
    app = FastAPI(); app.include_router(product_works.create_router())
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        with config.resource_settings_guard():
            future = executor.submit(client.get, "/api/product-works/capabilities", headers={
                "x-workbench-consumer": "wb-to-ozon",
                "x-workbench-capability-probe": "c9eb244a-c480-4b82-8d95-1676ea89151a",
            })
            response = future.result(timeout=2)
            assert response.status_code == 200
            assert response.json()["product_count_limit"] == 0
            assert logs[-1]["stage"] == "completed"


def test_capability_probe_keeps_concurrent_and_late_completion_correlated(monkeypatch):
    logs = []
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    count_lock = threading.Lock()
    calls = [0]
    probes = ["c9eb244a-c480-4b82-8d95-1676ea89151a", "bd743fa3-db84-43da-84a1-dbb81cfe5910"]

    class Service:
        def product_capacity_limit(self):
            with count_lock:
                calls[0] += 1
                first = calls[0] == 1
            if first:
                entered.set()
                assert release.wait(2), "test did not release first reader"
            return 7

    def log(entry):
        logs.append(deepcopy(entry))
        if entry.get("probe_id") == probes[0] and entry.get("stage") == "completed":
            finished.set()

    monkeypatch.setattr(product_works.logger, "info", log)
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: Service())
    app = FastAPI(); app.include_router(product_works.create_router())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            def headers(probe):
                return {"x-workbench-consumer": "wb-to-ozon", "x-workbench-capability-probe": probe}
            first = asyncio.create_task(client.get("/api/product-works/capabilities", headers=headers(probes[0])))
            try:
                assert await asyncio.to_thread(entered.wait, 0.5)
                second = await asyncio.wait_for(client.get("/api/product-works/capabilities",
                                                           headers=headers(probes[1])), 0.5)
                assert second.status_code == 200
                assert not finished.is_set()
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            finally:
                release.set()
            assert await asyncio.to_thread(finished.wait, 0.5)

    asyncio.run(exercise())
    for probe in probes:
        entries = [e for e in logs if e["probe_id"] == probe]
        assert [e["stage"] for e in entries] == ["received", "completed"]
        assert entries[-1]["status"] == 200
        assert entries[-1]["duration_ms"] >= entries[-1]["threadpool_wait_ms"]


def test_admission_control_route_uses_separate_zero_based_cas(services, monkeypatch):
    text, _, service = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    base = {"product_ref": META["product_ref"], "paused": True, "expected_version": 0}
    for invalid in ({"paused": 1}, {"expected_version": -1}, {"expected_version": True},
                    {"expected_version": "0"}, {"extra": True}):
        assert client.post("/api/product-works/admission-control", headers=headers,
                           json={**base, **invalid}).status_code == 422
    paused = client.post("/api/product-works/admission-control", headers=headers, json=base)
    assert paused.status_code == 200
    assert paused.headers["cache-control"] == "private, no-store"
    assert paused.json()["admission_control"] == {"state": "paused", "version": 1, "slot_held": False}
    stale = client.post("/api/product-works/admission-control", headers=headers, json=base)
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "PRODUCT_WORK_ADMISSION_VERSION_CONFLICT"
    resumed = client.post("/api/product-works/admission-control", headers=headers,
                          json={**base, "paused": False, "expected_version": 1})
    assert resumed.status_code == 200
    assert resumed.json()["admission_control"] == {"state": "active", "version": 2, "slot_held": False}


def test_missing_member_has_admission_only_read_without_lifecycle_projection(services, monkeypatch):
    text, _images, service = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    with text.store.transaction() as db:
        db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("owner", "text-1"))
    monkeypatch.setattr(product_works, "require_identity", lambda *_a, **_k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    path = "/api/product-works?product_ref=org%2Fbatch%2Fproduct%2Frev1"
    ordinary = client.get(path, headers=headers)
    assert ordinary.status_code == 409
    assert ordinary.json()["detail"]["code"] == "PRODUCT_WORK_BINDING_CONFLICT"
    admission = client.get(path + "&admission_only=true", headers=headers)
    assert admission.status_code == 200
    assert admission.headers["cache-control"] == "private, no-store"
    assert admission.json() == {"protocol": "product-work-admission-v1",
                                "product_ref": META["product_ref"], "state": "queued", "version": 1,
                                "admission_control": {"state": "active", "version": 0,
                                                      "slot_held": False},
                                "member_receipts_complete": False}


def test_cancel_step_route_rejects_unauthorized_or_expanded_scope_without_mutation(services, monkeypatch):
    text, images, service = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    identity = [IDENTITY]
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: identity[0])
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    payload = {"product_ref": META["product_ref"], "request_id": "text-1", "expected_version": 1}

    def saved_rows():
        with text.store.connect() as db:
            return (list(db.execute("SELECT * FROM requests ORDER BY owner,id")),
                    list(db.execute("SELECT * FROM task_runtime ORDER BY name")))

    before = saved_rows()
    assert client.post("/api/product-works/cancel-step", json=payload).status_code == 403
    identity[0] = {**IDENTITY, "role": "user"}
    assert client.post("/api/product-works/cancel-step", headers=headers, json=payload).status_code == 403
    identity[0] = {**IDENTITY, "id": "other-owner"}
    assert client.post("/api/product-works/cancel-step", headers=headers, json=payload).status_code == 404
    identity[0] = IDENTITY
    for patch in ({"expected_version": True}, {"expected_version": "1"}, {"expected_version": 0},
                  {"request_id": " text-1"}, {"request_id": "text-1\n"}, {"product_ref": ""},
                  {"kind": "image"}, {"messages": []}, {"outcome": "cancelled"},
                  {"provider_account_identity": "other"}, {"supersedes_request_id": "old"}):
        assert client.post("/api/product-works/cancel-step", headers=headers,
                           json={**payload, **patch}).status_code == 422
    for omitted in payload:
        assert client.post("/api/product-works/cancel-step", headers=headers,
                           json={k: v for k, v in payload.items() if k != omitted}).status_code == 422
    stale = client.post("/api/product-works/cancel-step", headers=headers,
                        json={**payload, "expected_version": 2})
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "PRODUCT_WORK_VERSION_CONFLICT"
    assert saved_rows() == before
    text.runner.assert_not_called(); images.generation_handler.assert_not_called()


@pytest.mark.parametrize("metadata", [META, FAIR_META])
def test_cancel_step_route_returns_same_verified_proof_as_original_read(services, monkeypatch, metadata):
    text, images, service = services
    text.submit("owner", text_body(metadata=metadata), source=IDENTITY["_trusted_source"])
    text.submit("owner", text_body("text-2", {**metadata, "step_ref": "another-step"}),
                source=IDENTITY["_trusted_source"])
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    payload = {"product_ref": META["product_ref"], "request_id": "text-1", "expected_version": 1}
    response = client.post("/api/product-works/cancel-step", headers=headers, json=payload)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    state = response.json()
    proof = state["cancelled_unsent"]
    assert set(proof) == {"request_id", "product_ref", "parent_version", "request_hash", "cancelled_at",
                          "code", "upstream_outcome"}
    assert proof["request_id"] == "text-1" and proof["product_ref"] == META["product_ref"]
    assert proof["code"] == "PRODUCT_WORK_STEP_CANCELLED" and proof["upstream_outcome"] == "not_sent"
    assert state["state"] == "queued" and not state["results_saved"]
    assert {m["request_id"]: m["status"] for m in state["members"]} == {
        "text-1": "cancelled", "text-2": "queued"}
    assert text.read("owner", "text-1")["cancelled_unsent"] == proof
    assert client.post("/api/product-works/cancel-step", headers=headers, json=payload).json() == state
    text.runner.assert_not_called(); images.generation_handler.assert_not_called()


@pytest.mark.parametrize("metadata", [META, FAIR_META])
def test_resume_route_requires_source_and_version_and_fences_close(services, monkeypatch, metadata):
    text, images, service = services
    text.submit("owner", text_body(metadata=metadata), source=IDENTITY["_trusted_source"])
    # API transport checks use a completed no-conversation parent; actual
    # archive proof/cursors and concurrency are exercised by service tests.
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: service)
    app = FastAPI(); app.include_router(product_works.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    payload = {"product_ref": META["product_ref"], "expected_version": 1}
    assert client.post("/api/product-works/resume", json=payload).status_code == 403
    for invalid in ({}, {"expected_version": True}, {"expected_version": "1"},
                    {"expected_version": 0}, {"expected_version": 1, "priority": 1}):
        assert client.post("/api/product-works/resume", headers=headers,
                           json={"product_ref": META["product_ref"], **invalid}).status_code == 422
    response = client.post("/api/product-works/resume", headers=headers, json=payload)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "PRODUCT_WORK_RESUME_NOT_COMPLETED"
    with text.store.transaction() as db:
        receipt = text.store.read_receipt(db, "text", "owner", "text-1")
        receipt.update(status="succeeded", content="saved original", upstream_outcome="completed")
        text.store.write_receipt(db, "text", "owner", "text-1", receipt)
        parent = text.store.runtime(db, receipt["_product_work_key"])
        parent.update(state="completed", outcome="completed", results_saved=True, slot_held=False)
        text.store.set_runtime(db, parent["key"], parent)
    resumed = client.post("/api/product-works/resume", headers=headers, json=payload)
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["version"] == 2
    assert resumed.headers["cache-control"] == "private, no-store"
    assert client.post("/api/product-works/resume", headers=headers, json=payload).json() == resumed.json()
    for expected, code in ((None, "PRODUCT_WORK_VERSION_REQUIRED"), (1, "PRODUCT_WORK_VERSION_CONFLICT")):
        closed = client.post("/api/product-works/close", headers=headers, json={
            "product_ref": META["product_ref"], "results_saved": True,
            **({"expected_version": expected} if expected is not None else {})})
        assert closed.status_code == 409
        assert closed.json()["detail"]["code"] == code
    text.runner.assert_not_called(); images.generation_handler.assert_not_called()


def test_adoption_keeps_successful_original_hash_input_and_generation_count(services):
    text, _, service = services
    source = IDENTITY["_trusted_source"]
    text.submit("owner", text_body(metadata=None), source=source)
    text._update("owner", "text-1", status="succeeded", content="saved original", send_count=1,
                 _submission_started=True, upstream_outcome="completed")
    with text.store.connect() as db:
        before = db.execute("SELECT request_hash,receipt FROM requests WHERE id='text-1'").fetchone()
    adopted = service.adopt(IDENTITY, META["product_ref"], [{"kind": "text", "request_id": "text-1", "step_ref": "title"}])
    assert adopted["slot_held"]
    with text.store.connect() as db:
        after = db.execute("SELECT request_hash,receipt FROM requests WHERE id='text-1'").fetchone()
    assert before[0] == after[0]
    original, changed = json.loads(before[1]), json.loads(after[1])
    for key in ("_product_work_key", "_product_work"):
        changed.pop(key)
    assert original == changed
    assert text.submit("owner", text_body(metadata=None), source=source)["content"] == "saved original"
    text.runner.assert_not_called()


@pytest.mark.parametrize("metadata", [META, FAIR_META])
def test_actual_submission_routes_share_parent_and_project_metadata(services, monkeypatch, metadata):
    text, images, product = services
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(image_tasks, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    monkeypatch.setattr(image_tasks, "image_task_service", images)
    async def no_review(*args):
        return None
    monkeypatch.setattr(ai, "filter_or_log", no_review)
    monkeypatch.setattr(image_tasks, "filter_or_log", no_review)
    app = FastAPI(); app.include_router(ai.create_router()); app.include_router(image_tasks.create_router())
    client = TestClient(app)
    headers = {"x-workbench-consumer": "wb-to-ozon"}
    response = client.post("/api/conversation-bindings/text", headers=headers, json=text_body(metadata=metadata))
    assert response.status_code == 200, response.text
    image = client.post("/api/image-tasks/generations", headers=headers,
        json={"client_task_id": "image-route", "prompt": "main image", "product_work": {**metadata, "step_ref": "image"}})
    assert image.status_code == 200, image.text
    assert image.json()["product_work"]["product_ref"] == META["product_ref"]
    assert len(product.get(IDENTITY, META["product_ref"])["members"]) == 2
    wrong_source = client.post("/api/conversation-bindings/text", headers={"x-workbench-consumer": "content"}, json=text_body(metadata=metadata))
    assert wrong_source.status_code == 403, wrong_source.text
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: {**IDENTITY, "role": "user"})
    monkeypatch.setattr(image_tasks, "require_identity", lambda *a, **k: {**IDENTITY, "role": "user"})
    rejected = client.post("/api/conversation-bindings/text", headers=headers,
                           json=text_body("forged", metadata))
    assert rejected.status_code == 501
    assert rejected.json()["detail"]["code"] == "SERVICE_OPERATION_UNAVAILABLE"
    assert client.post("/api/image-tasks/generations", headers=headers, json={
        "client_task_id": "forged-image", "prompt": "p", "product_work": metadata}).status_code == 403
    with text.store.connect() as db:
        rows = list(text.store.receipts(db))
    assert len(rows) == 2
    assert all(row[3]["_product_work"].get("fairness") == metadata.get("fairness") for row in rows)
    text.runner.assert_not_called(); images.generation_handler.assert_not_called()


def test_product_original_receipts_outlive_legacy_image_retention(services):
    text, images, product = services
    image_submit(images, metadata=META)
    with text.store.transaction() as db:
        receipt = text.store.read_receipt(db, "image", "owner", "image-1")
        receipt.update(status="success", data=[{"url": "saved.png"}], updated_at="2001-01-01 00:00:00")
        text.store.write_receipt(db, "image", "owner", "image-1", receipt)
    assert images.list_tasks(IDENTITY, ["image-1"])["missing_ids"] == []
    assert product.get(IDENTITY, META["product_ref"])["members"][0]["status"] == "success"


def test_raw_archive_cannot_bypass_product_close_or_repeat_completed_archive(services, monkeypatch):
    text, _, _ = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}
    text._update("owner", "text-1", **bound)
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    archive = Mock()
    monkeypatch.setattr(ai.conversation_binding_service, "archive", archive)
    app = FastAPI(); app.include_router(ai.create_router())
    client = TestClient(app)
    for state in ("active", "closing", "completed"):
        with text.store.transaction() as db:
            receipt = text.store.read_receipt(db, "text", "owner", "text-1")
            parent = text.store.runtime(db, receipt["_product_work_key"])
            parent["state"] = state
            text.store.set_runtime(db, parent["key"], parent)
        response = client.post("/api/conversation-bindings/archive", json=bound)
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["code"] == "PRODUCT_WORK_REQUIRED"
    archive.assert_not_called()


def test_raw_archive_rechecks_product_adopted_while_waiting(services, monkeypatch):
    from services.request_context import current_archive_guard, current_archive_read_owner
    text, _, _ = services
    text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    sent, archive_owners = [], []

    def waiting_archive(payload):
        archive_owners.append(current_archive_read_owner.get())
        text._update("owner", "text-1", **bound)
        current_archive_guard.get()()
        sent.append(payload)
        return {"archived": True}

    monkeypatch.setattr(ai.conversation_binding_service, "archive", waiting_archive)
    app = FastAPI(); app.include_router(ai.create_router())
    response = TestClient(app).post("/api/conversation-bindings/archive", json=bound)
    assert response.status_code == 409 and not sent
    assert len(archive_owners) == 1 and archive_owners[0].startswith("direct-archive:")


@pytest.mark.parametrize("takeover", ["none", "before_claim", "during_read"])
def test_legacy_cursor_archive_is_durable_before_it_is_confirmed(services, monkeypatch, takeover):
    from services.account_service import account_service
    from services.request_context import current_archive_guard, current_archive_read_owner
    from services.work_lifecycle import direct_archive_read_owner
    text, images, _ = services
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    monkeypatch.setattr(account_service, "get_bound_account_identity", lambda binding: "account")
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}
    if takeover != "none":
        text.submit("owner", text_body(), source=IDENTITY["_trusted_source"])
    calls = []

    def archive(payload):
        assert payload == bound and current_archive_read_owner.get() == direct_archive_read_owner(bound)
        if takeover == "during_read":
            text._update("owner", "text-1", **bound)
        current_archive_guard.get()()
        calls.append(payload)
        if len(calls) == 1:
            return {**bound, "conversation_id": "different-chat", "archived": True}
        return {**bound, "archived": True}

    monkeypatch.setattr(ai.conversation_binding_service, "archive", archive)
    app = FastAPI(); app.include_router(ai.create_router())
    client = TestClient(app)
    path = "/api/conversation-bindings/archive?defer=true"
    for _ in range(2):
        response = client.post(path, json=bound)
        assert response.status_code == 202 and response.json() == {**bound, "accepted": True}
    key = "work:" + direct_archive_read_owner(bound)
    with text.store.connect() as db:
        queued = text.store.runtime(db, key)
    assert queued["slot_held"] is False and queued["archive"]["status"] == "pending"
    assert not calls
    assert client.post(path, json={**bound, "client_conversation_id": "other"}).status_code == 409
    if takeover == "before_claim":
        text._update("owner", "text-1", **bound)
    now = queued["updated_at"] + 1
    WorkLifecycleService(text, images, clock=lambda: now).process_one()
    if takeover != "none":
        assert not calls and client.post(path, json=bound).status_code == 409
        return
    assert calls == [bound]
    assert client.post(path, json=bound).status_code == 202
    assert not WorkLifecycleService(text, images, clock=lambda: now).process_one()
    assert WorkLifecycleService(text, images, clock=lambda: now + 10).process_one()
    with text.store.connect() as db:
        assert text.store.runtime(db, key)["archive"]["status"] == "confirmed"
    replay = client.post(path, json=bound)
    assert replay.status_code == 202 and replay.json() == {**bound, "accepted": True}
    assert not WorkLifecycleService(text, images, clock=lambda: now + 600).process_one()
    assert calls == [bound, bound]


def test_queued_legacy_archive_does_not_interrupt_a_new_turn(services, monkeypatch):
    from services.account_service import account_service
    from services.work_lifecycle import queue_direct_archive
    text, images, _ = services
    monkeypatch.setattr(account_service, "get_bound_account_identity", lambda binding: "account")
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}
    queue_direct_archive(text, "owner", bound)
    text.submit("owner", text_body(metadata=None), source=IDENTITY["_trusted_source"])
    text._update("owner", "text-1", **{**bound, "client_conversation_id": "alias"}, status="running")
    archive = Mock()
    monkeypatch.setattr(ai.conversation_binding_service, "archive", archive)
    assert not WorkLifecycleService(text, images).process_one()
    archive.assert_not_called()


def test_unowned_raw_archive_keeps_legacy_behavior(services, monkeypatch):
    from services.request_context import current_archive_guard, current_archive_read_owner
    text, _, _ = services
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}
    expected_payloads = (bound, bound, {**bound, "parent_message_id": "different-answer"})

    archive_owners = []

    def archive(payload):
        archive_owners.append(current_archive_read_owner.get())
        current_archive_guard.get()()
        assert payload == expected_payloads[len(archive_owners) - 1]
        return {**payload, "archived": True}

    monkeypatch.setattr(ai.conversation_binding_service, "archive", archive)
    app = FastAPI(); app.include_router(ai.create_router())
    client = TestClient(app)
    for payload in expected_payloads:
        response = client.post("/api/conversation-bindings/archive", json=payload)
        assert response.status_code == 200 and response.json()["archived"] is True
    assert archive_owners[0] == archive_owners[1]
    assert archive_owners[0].startswith("direct-archive:")
    assert archive_owners[2].startswith("direct-archive:")
    assert archive_owners[2] != archive_owners[0]


@pytest.mark.parametrize(("precheck_delay", "expected_status", "expected_methods"), [
    (90.0, 200, ["GET", "PATCH", "GET"]),
    (241.0, 503, []),
])
def test_raw_archive_http_entry_keeps_full_budget_through_paced_precheck(
        services, local_upstream, monkeypatch, precheck_delay, expected_status, expected_methods):
    """A raw archive's physical lock must not shorten its verified 240s chain."""
    import services.account_request_pacing as pacing
    import services.request_context as request_context

    text, _, _ = services
    state = local_upstream
    now = [1000.0]
    monkeypatch.setattr(pacing.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pacing.time, "time", lambda: now[0])
    monkeypatch.setattr(request_context.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pacing.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    request_owners = []
    clock_request = pacing.AccountRequestClock.request

    def observe_archive_owner(self, send, method, url, **kwargs):
        request_owners.append(request_context.current_archive_read_owner.get())
        return clock_request(self, send, method, url, **kwargs)

    monkeypatch.setattr(pacing.AccountRequestClock, "request", observe_archive_owner)

    # Instantiate the real shared account clock, then make the archive's
    # precheck wait longer than the old 60-second product-lock deadline.
    state.backend("fixture-token")
    clock = next(iter(pacing._clocks.values()))
    with clock.lock:
        clock.cooldown_until = now[0] + precheck_delay
        clock._save()

    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "original-client", "conversation_id": "original",
             "parent_message_id": "final"}
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    app = FastAPI(); app.include_router(ai.create_router())
    response = TestClient(app).post("/api/conversation-bindings/archive", json=bound)

    assert response.status_code == expected_status, response.text
    assert [method for method, _ in state.calls] == expected_methods
    if expected_status == 200:
        assert response.json()["archived"] is True
        assert now[0] >= 1090.0
        assert len(request_owners) == 3
        assert request_owners[0].startswith("direct-archive:")
        assert request_owners == [request_owners[0]] * 3
    else:
        assert response.json()["detail"]["code"] == "CONVERSATION_ARCHIVE_UNCONFIRMED"
        assert now[0] == 1000.0
    assert all(attempt["deadline"] <= 1240.0 for attempt in state.transport_attempts)
    assert all((sum(attempt["timeout"]) if isinstance(attempt["timeout"], tuple) else attempt["timeout"]) <= 240
               for attempt in state.transport_attempts)


@pytest.mark.parametrize("kind", ["text", "image"])
def test_first_bound_product_waits_for_raw_archive_even_with_another_client_alias(services, monkeypatch, kind):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    from services.account_service import account_service
    from services.request_context import current_archive_guard
    text, images, product = services
    entered, release, attachment_waiting = Event(), Event(), Event()
    physical_lock = Lock()
    attempts = []

    class ObservedLock:
        def acquire(self, *args, **kwargs):
            attempts.append(1)
            if len(attempts) > 1:
                attachment_waiting.set()
            return physical_lock.acquire(*args, **kwargs)

        def release(self):
            physical_lock.release()

        def __enter__(self):
            self.acquire()

        def __exit__(self, *args):
            self.release()

    def canonical_lock(binding, conversation):
        assert (binding, conversation) == ("product-archive:account", "original-chat")
        return ObservedLock()

    monkeypatch.setattr(account_service, "conversation_binding_lock", canonical_lock)
    monkeypatch.setattr(ai, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(ai, "text_task_service", text)
    bound = {"provider_binding_id": "binding", "provider_account_identity": "account",
             "client_conversation_id": "archive-alias", "conversation_id": "original-chat",
             "parent_message_id": "original-answer"}

    def archive(payload):
        current_archive_guard.get()()
        entered.set()
        assert release.wait(3)
        current_archive_guard.get()()
        return {**payload, "archived": True}

    def attach():
        original = {**bound, "client_conversation_id": "actual-client"}
        if kind == "text":
            return text.submit("owner", {**text_body(), **original}, source=IDENTITY["_trusted_source"])
        return images.submit_generation(IDENTITY, client_task_id="image-1", prompt="original",
            model="gpt-image-2", size=None, product_work=META, **original)

    monkeypatch.setattr(ai.conversation_binding_service, "archive", archive)
    app = FastAPI(); app.include_router(ai.create_router())
    client = TestClient(app)
    with ThreadPoolExecutor(max_workers=2) as pool:
        archiving = pool.submit(client.post, "/api/conversation-bindings/archive", json=bound)
        try:
            assert entered.wait(3)
            attaching = pool.submit(attach)
            assert attachment_waiting.wait(3)
            with text.store.connect() as db:
                assert not list(text.store.receipts(db))
        finally:
            release.set()
        assert archiving.result(timeout=3).status_code == 200
        assert attaching.result(timeout=3)["product_work"]["product_ref"] == META["product_ref"]
    assert product.get(IDENTITY, META["product_ref"])["state"] == "queued"


def test_protocol_only_negotiation_never_waits_for_account_capacity(monkeypatch):
    calls = []
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: IDENTITY)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: SimpleNamespace(
        product_capacity_limit=lambda: calls.append(1) or 6))
    app = FastAPI()
    app.include_router(product_works.create_router())
    with TestClient(app) as client:
        path = "/api/product-works/capabilities"
        headers = {"x-workbench-consumer": "listing"}
        assert client.get(path + "?protocol_only=true").status_code == 403
        contract = client.get(path + "?protocol_only=true", headers=headers)
        assert contract.status_code == 200
        assert contract.json()["protocol"] == "product-work-v1"
        assert "product_count_limit" not in contract.json()
        assert "product_program_saved_procurement" not in contract.json()
        assert "product_program_prepared_content" not in contract.json()
        assert "product_program_prepared_image" not in contract.json()
        assert "product_program_media_stream" not in contract.json()
        assert calls == []
        assert client.get(path, headers=headers).json()["product_count_limit"] == 6
        assert calls == [1]
        monkeypatch.setattr(product_works, "get_product_work_service", lambda: SimpleNamespace(
            text=SimpleNamespace(admission=SimpleNamespace(listing_executor=object()))))
        active = client.get(path + "?protocol_only=true", headers=headers)
        assert active.status_code == 200
        assert active.json()["product_program_saved_procurement"] is True
        assert active.json()["product_program_prepared_content"] is True
        assert active.json()["product_program_prepared_image"] is True
        assert active.json()["product_program_media_stream"] is True
        assert "product_program_defer_prefetch" not in active.json()
        admission = SimpleNamespace(listing_executor=object(), defer_listing_prefetch=lambda: True)
        monkeypatch.setattr(product_works, "get_product_work_service", lambda: SimpleNamespace(
            text=SimpleNamespace(admission=admission)))
        assert client.get(path + "?protocol_only=true", headers=headers).json()["product_program_defer_prefetch"] is True
        admission.listing_executor = None
        assert "product_program_defer_prefetch" not in client.get(path + "?protocol_only=true", headers=headers).json()
        assert calls == [1]
        assert active.json()["product_program_prefix"] is True
        assert active.json()["product_program_series"] is True
        assert calls == [1]
