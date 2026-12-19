import copy
import json
from datetime import datetime, timezone
import pytest

from services.image_quota_successor import (
    FAILURE_REASON,
    excluded_account,
    eligible_original,
    is_successor,
    prepared_payload,
    registration_successor,
)
from services.generation_completion import GenerationCompletionService
from services.work_lifecycle import WorkLifecycleService


def root():
    return {
        "request_id": "original", "request_hash": "immutable-original", "owner_id": "owner",
        "status": "error", "error_code": "NO_IMAGE_GENERATED", "upstream_outcome": "failed",
        "upstream_unfinished": False, "_authoritative_failure_reason": FAILURE_REASON,
        "_submission_started": True, "provider_binding_id": "old-binding",
        "provider_account_identity": "old-account", "client_conversation_id": "old-client",
        "conversation_id": "old-conversation", "_product_work_key": "product-work",
        "_product_work": {"product_ref": "P", "step_ref": "image"}, "_source": "internal:listing",
    }


def child(original, *, sent=False, account="new-account"):
    replacement_id = "completion-child"
    payload = prepared_payload({"prompt": "persisted prompt", "model": "gpt-image-2"}, original, replacement_id)
    result = {
        "request_id": replacement_id, "owner_id": "owner", "_completion_of": "original",
        "_image_quota_failover": payload["_image_quota_failover"], "_product_work_key": "product-work",
        "_product_work": original["_product_work"], "_source": "internal:listing",
        "_submission_started": sent,
    }
    original["_completion"] = {"quota_failover": True, "replacement_id": replacement_id,
                               "max_extra_requests": 1, "selected_id": None}
    if sent:
        result.update(provider_account_identity=account, provider_binding_id="new-binding",
                      client_conversation_id="new-client", conversation_id="new-conversation")
    return result


def test_strict_terminal_only_derives_one_unbound_portable_generate_child():
    original = root()
    assert eligible_original(original)
    payload = prepared_payload({"prompt": "persisted prompt", "provider_binding_id": "forged"}, original, "completion-child")
    assert payload["prompt"] == "persisted prompt"
    assert not {"provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"} & payload.keys()
    assert payload["_image_quota_failover"]["excluded_account_identity"] == "old-account"
    original["upstream_unfinished"] = True
    assert not eligible_original(original)


def test_only_marked_child_can_cross_account_and_never_reuse_old_account():
    original = root()
    candidate = child(original)
    assert registration_successor(original, candidate)
    assert excluded_account(candidate) == "old-account"
    assert not is_successor(original, candidate, after_send=True)
    candidate = child(original, sent=True)
    assert is_successor(original, candidate, after_send=True)
    candidate["provider_account_identity"] = "old-account"
    assert not is_successor(original, candidate, after_send=True)


def test_unknown_or_ordinary_no_image_never_gets_a_quota_successor_marker():
    original = root()
    original["_authoritative_failure_reason"] = None
    assert not eligible_original(original)
    original = root()
    original.update(status="unknown", upstream_outcome="unknown")
    assert not eligible_original(original)


def test_image_receipt_id_is_accepted_as_the_durable_request_identity():
    original = root()
    original["id"] = original.pop("request_id")
    candidate = child(original, sent=True)
    candidate["id"] = candidate.pop("request_id")
    assert is_successor(original, candidate, after_send=True)


def _quota_fixture(tmp_path, monkeypatch, upstream_model="", *, legacy_turns=1):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import api.generation_completion as api
    from services.image_task_service import ImageTaskService
    from test.test_unknown_turn_recovery import migration

    text, admission, _backend, _legacy = migration(tmp_path, count=legacy_turns)
    accounts_path = tmp_path / "accounts.json"
    accounts = json.loads(accounts_path.read_text())
    for index, account in enumerate(accounts):
        account.update(limits_progress=[{"feature_name": "image_gen", "remaining": 9}],
                       capacity_observed_at=datetime.now(timezone.utc).isoformat())
        if index == 1:
            account["limits_progress"][0]["remaining"] = 0
    accounts_path.write_text(json.dumps(accounts))
    images = ImageTaskService(tmp_path / "images.json", admission=admission, store=text.store)
    service = GenerationCompletionService(text, images, WorkLifecycleService(text, images, clock=admission.clock),
                                          clock=admission.clock)
    admin = {"id": "admin", "role": "admin", "external_image_client": True,
             "_trusted_source": "internal:listing"}
    source = (b"\x89PNG\r\n\x1a\noriginal-main-image", "main.png", "image/png")
    mask = (b"\x89PNG\r\n\x1a\noriginal-mask", "mask.png", "image/png")
    images.submit_edit(admin, client_task_id="legacy-2344", prompt="keep this main product image",
                       model="gpt-image-2", size=None, images=[source], masks=[mask], upstream_model=upstream_model,
                       product_work={"product_ref": "P-2344", "step_ref": "main-image"})
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "image", "admin", "legacy-2344")
        root.update(retain_receipt=False, status="error", error_code="NO_IMAGE_GENERATED",
                    upstream_outcome="failed", upstream_unfinished=False, _submission_started=True,
                    _authoritative_failure_reason="image_generation_quota_exhausted",
                    provider_binding_id="binding-0", provider_account_identity="account-0",
                    client_conversation_id="old-client", conversation_id="old-conversation",
                    request_message_id="old-request")
        parent = text.store.runtime(db, root["_product_work_key"])
        parent.update(state="active", slot_held=True)
        text.store.set_runtime(db, parent["key"], parent)
        text.store.write_receipt(db, "image", "admin", "legacy-2344", root)
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    from types import SimpleNamespace
    from api.company_requests import company_request_boundary
    from api.external_images import external_image_boundary
    monkeypatch.setattr("api.support.config", SimpleNamespace(auth_key="test-only-quota-admin"))
    app = FastAPI(); app.include_router(api.create_router("image")); app.include_router(api.create_router("text"))
    app.middleware("http")(external_image_boundary)
    app.middleware("http")(company_request_boundary)
    client = TestClient(app, raise_server_exceptions=False, headers={"Authorization": "Bearer test-only-quota-admin"})
    return text, admission, images, service, admin, source, mask, client


@pytest.mark.parametrize("review_retry", [False, True])
@pytest.mark.parametrize("upstream_model", ["", "gpt-5-5-extended"])
def test_legacy_admin_edit_quota_api_reuses_saved_bytes_on_new_account_then_closes_both_sessions(tmp_path, monkeypatch, review_retry, upstream_model):
    """API -> frozen edit bytes -> alternate-account admission -> close/archive."""
    import api.generation_completion as api
    from api.company_requests import PREFIX
    from api.support import require_identity
    from services.product_work import ProductWorkService

    text, admission, images, service, admin, source, mask, client = _quota_fixture(
        tmp_path, monkeypatch, upstream_model)
    accounts_path = tmp_path / "accounts.json"
    company_headers = {"X-Workbench-Company-Org": "org", "X-Workbench-Company-User": "user",
                       "X-Workbench-Expected-User": "user",
                       "X-Workbench-Company-Connector": "1f084f01-d4b2-4080-8bce-b926f31cc454"}
    path = "/api/image-tasks/legacy-2344/completion"
    for url, headers in ((PREFIX + path, company_headers), (path, {"X-Workbench-Image-Client": "1"})):
        assert client.post(url, json={"action": "quota_failover"}, headers=headers).status_code == 403
        assert client.get(url + "?action=quota_failover", headers=headers).status_code == 403
    no_child = client.get(path + "?action=quota_failover")
    assert no_child.status_code == 409 and no_child.json()["detail"]["code"] == "COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED"
    real_submit = images._submit
    rejected_submit = []
    monkeypatch.setattr(images, "_submit", lambda *_args, **_kwargs: rejected_submit.append(True))
    with text.store.connect() as db:
        baseline = copy.deepcopy(text.store.read_receipt(db, "image", "admin", "legacy-2344"))
    def rejected(**changes):
        with text.store.transaction() as db:
            text.store.write_receipt(db, "image", "admin", "legacy-2344", {**baseline, **changes})
        return client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert rejected(status="unknown", upstream_outcome="unknown").status_code == 409
    assert rejected(_authoritative_failure_reason=None).status_code == 409
    assert rejected(_source="public").status_code == 403
    assert rejected(_completion={"quota_failover": True, "replacement_id": "forged", "max_extra_requests": 1}).status_code == 409
    monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: {**admin, "id": "foreign"})
    assert client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"}).status_code == 404
    monkeypatch.setattr(api, "require_identity", require_identity)
    with text.store.transaction() as db:
        text.store.write_receipt(db, "image", "admin", "legacy-2344", baseline)
    with text.store.connect() as db:
        multi_input = text.store.load_input(baseline["_input_ref"])
    multi_input["payload"]["n"] = 2
    multi_ref = text.store.save_input(multi_input)
    multiple = rejected(_input_ref=multi_ref)
    assert multiple.status_code == 409
    assert multiple.json()["detail"]["code"] == "COMPLETION_SINGLE_OUTPUT_REQUIRED"
    with text.store.transaction() as db:
        text.store.write_receipt(db, "image", "admin", "legacy-2344", baseline)
    assert rejected_submit == []
    monkeypatch.setattr(images, "_submit", real_submit)
    # A process loss after the durable prepared input, before child acceptance,
    # leaves exactly one reserved ID; the repeat must submit that same input.
    monkeypatch.setattr(images, "_submit", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("interrupted")))
    interrupted = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert interrupted.status_code == 500
    with text.store.connect() as db:
        reserved = text.store.read_receipt(db, "image", "admin", "legacy-2344")["_completion"]["replacement_id"]
    monkeypatch.setattr(images, "_submit", real_submit)
    response = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert response.status_code == 200, response.text
    attempt_id = response.json()["attempt_id"]
    assert attempt_id == reserved
    assert response.json()["created"] is True and response.json()["status"] == "queued"
    assert client.post("/api/chat-requests/legacy-2344/completion", json={"action": "quota_failover"}).status_code == 400
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "image", "admin", attempt_id)
        frozen = text.store.load_input(child["_input_ref"])
    assert frozen["mode"] == "edit" and frozen["payload"]["images"] == [source]
    assert frozen["payload"]["mask"] == [mask] and frozen["payload"]["n"] == 1
    assert frozen["payload"].get("upstream_model") == upstream_model
    assert not {"provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"} & frozen["payload"].keys()
    with text.store.connect() as db:
        queued_before = (copy.deepcopy(text.store.read_receipt(db, "image", "admin", "legacy-2344")),
                         copy.deepcopy(text.store.read_receipt(db, "image", "admin", attempt_id)))
    queued_read = client.get("/api/image-tasks/legacy-2344/completion?action=quota_failover")
    assert queued_read.status_code == 200 and queued_read.json()["attempt_id"] == attempt_id
    assert {k: v for k, v in response.json().items() if k not in {"created", "existing"}} == {k: v for k, v in queued_read.json().items() if k not in {"created", "existing"}}
    assert queued_read.json()["product_work"] == {"protocol": "product-work-v1", "product_ref": "P-2344", "step_ref": "main-image"}
    assert queued_read.json()["attempt_authority"] == {key: None for key in (
        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id")}
    with text.store.connect() as db:
        assert queued_before == (text.store.read_receipt(db, "image", "admin", "legacy-2344"),
                                 text.store.read_receipt(db, "image", "admin", attempt_id))
    def image_handler(payload):
        from services.request_context import current_request
        context = current_request.get()
        context.before_send()
        assert payload["provider_account_identity"] == "account-1"
        assert payload["prompt"] == "keep this main product image"
        assert payload["upstream_model"] == upstream_model
        assert payload["images"] == [source] and payload["mask"] == [mask]
        assert not payload.get("conversation_id")
        assert not payload.get("parent_message_id")
        context.release_turn()  # The paced upstream transport releases its request turn.
        return {"data": [{"b64_json": "c2F2ZWQ="}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "new-conversation", "_parent_message_id": "new-parent"}
    images.edit_handler = image_handler
    def finish(context, body):
        images._run_task("admin:" + context.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2")
    admission.register("image", finish)
    # No eligible second account initially: child remains the one queued row.
    assert admission.claim_next() is None
    accounts = json.loads(accounts_path.read_text())
    accounts[1]["limits_progress"][0]["remaining"] = 9
    accounts[1]["capacity_observed_at"] = datetime.now(timezone.utc).isoformat()
    accounts_path.write_text(json.dumps(accounts))
    context = admission.claim_next()
    assert context and context.request_id == attempt_id
    bound_read = client.get(path + "?action=quota_failover")
    assert bound_read.status_code == 200
    assert bound_read.json()["attempt_authority"]["provider_account_identity"] == "account-1"
    admission.execute(context)
    selected = service.read("image", admin, "legacy-2344")
    assert selected["selected_id"] == attempt_id
    repeated = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert repeated.status_code == 200 and repeated.json()["attempt_id"] == attempt_id
    assert repeated.json()["existing"] is True and repeated.json()["created"] is False
    assert repeated.json()["status"] == "succeeded"
    archive_tail = (_complete_unsent_review_retry(client, text, admission, attempt_id, monkeypatch)
                    if review_retry else attempt_id)
    product = ProductWorkService(text, images, clock=admission.clock)
    closed = product.close(admin, "P-2344")
    assert closed["archive"]["total"] == 2 and closed["state"] == "closing"
    closing_repeat = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert closing_repeat.status_code == 200 and closing_repeat.json()["attempt_id"] == attempt_id
    archived = []
    def archive(owner, request_id, value):
        with text.store.connect() as db:
            target = (text.store.read_receipt(db, "image", owner, request_id)
                      or text.store.read_receipt(db, "text", owner, request_id))
        archived.append((request_id, value))
        return {"request_id": request_id, "conversation_id": target["conversation_id"], "archived": value}
    images.archive_product_work = archive
    text.archive_product_work = archive
    for _ in range(8):
        service.lifecycle.process_one()
        if product.get(admin, "P-2344")["state"] == "completed":
            break
    assert {request_id for request_id, value in archived if value} == {"legacy-2344", archive_tail}
    completed = product.get(admin, "P-2344")
    assert completed["state"] == "completed" and completed["archive"] == {"total": 2, "confirmed": 2, "pending": 0}
    final_repeat = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert final_repeat.status_code == 200 and final_repeat.json()["attempt_id"] == attempt_id
    closed_read = client.get("/api/image-tasks/legacy-2344/completion?action=quota_failover")
    assert closed_read.status_code == 200 and closed_read.json()["attempt_authority"] == {
        "provider_binding_id": "binding-1", "provider_account_identity": "account-1",
        "client_conversation_id": closed_read.json()["attempt_authority"]["client_conversation_id"],
        "conversation_id": "new-conversation", "parent_message_id": "new-parent",
    }
    with text.store.connect() as db:
        original = text.store.read_receipt(db, "image", "admin", "legacy-2344")
    assert original["status"] == "error" and original["error_code"] == "NO_IMAGE_GENERATED"


def _complete_unsent_review_retry(client, text, admission, image_id, monkeypatch):
    from services.conversation_binding_service import ConversationBindingError, conversation_binding_service
    from services.request_context import current_request
    with text.store.connect() as db:
        image = text.store.read_receipt(db, "image", "admin", image_id)
    metadata = {"product_ref": "P-2344", "step_ref": "direct-listing.content.main-image-review:review-Q"}
    authority = {k: image[k] for k in ("provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id", "parent_message_id")}
    body = {"client_request_id": "review-Q", "model": "fixture-text", **authority,
            "messages": [{"role": "user", "content": "review the saved image"}], "product_work": metadata}
    def fail_before_send(_body, on_cursor):
        raise ConversationBindingError("fixture stale parent", code="CONVERSATION_BINDING_MISMATCH")
    text.runner = fail_before_send
    admission.register("text", lambda ctx, value: text._run(ctx.owner, ctx.request_id, value))
    text.submit("admin", body, source="internal:listing")
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == "review-Q"
    admission.execute(ctx)
    admission.clock.now += 1000  # Retire the historical lease, without clearing the failed original.
    with text.store.connect() as db:
        original = text.store.read_receipt(db, "text", "admin", "review-Q")
    assert original["upstream_outcome"] == "not_sent" and original["_submission_started"] is False
    monkeypatch.setattr(conversation_binding_service, "bound_unsent_retry_cursor", lambda _r, **_kwargs: authority)
    path = "/api/chat-requests/review-Q/completion"
    missing = client.get(path + "?action=retry")
    assert missing.status_code == 404 and missing.json()["detail"]["code"] == "TASK_ATTEMPT_NOT_FOUND"
    response = client.post(path, json={"action": "retry"})
    assert response.status_code == 200, response.text
    retry_id = response.json()["attempt_id"]
    assert client.post(path, json={"action": "retry"}).json()["attempt_id"] == retry_id
    def finish_review(value, on_cursor):
        assert value["product_work"] == metadata and value["messages"] == body["messages"]
        current_request.get().before_send()
        return {"content": "review saved", "parent_message_id": "review-final"}
    text.runner = finish_review
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == retry_id
    admission.execute(ctx)
    admission.update_claim(ctx, _claim_id=None, _claim_until=0, _turn_reserved=False)
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "admin", "review-Q") == original
        saved = text.store.read_receipt(db, "text", "admin", retry_id)
        assert saved["status"] == "succeeded" and saved["content"] == "review saved"
    result = client.get(path + "?action=retry")
    assert result.json()["attempt_id"] == retry_id and result.json()["result_ready"] is True
    return retry_id



QUOTA_PATH = "/api/image-tasks/legacy-2344/completion"
QUOTA_START = {"action": "quota_failover", "continue_on_quota": True}
QUOTA_READ = QUOTA_PATH + "?action=quota_failover&continue_on_quota=true"


def _rotation(tmp_path, monkeypatch, *, count=3, active_session=False, legacy_turns=0, declines=1):
    import time
    text, admission, images, service, admin, source, mask, client = _quota_fixture(
        tmp_path, monkeypatch, legacy_turns=legacy_turns)
    admission.clock.now = time.time()
    admission.generation_completion = service
    accounts_path = tmp_path / "accounts.json"
    rows = json.loads(accounts_path.read_text())[:count]
    rows[0]["capacity_observed_at"] = datetime.fromtimestamp(admission.clock() - 5, timezone.utc).isoformat()
    for i in range(1, count):
        account = copy.deepcopy(rows[0])
        account.update(access_token=f"fixture-{i}", account_id=f"physical-{i}",
                       provider_account_identity=f"account-{i}", conversation_binding_ids=[f"binding-{i}"])
        if i < len(rows):
            rows[i] = account
        else:
            rows.append(account)
    accounts_path.write_text(json.dumps(rows))
    if active_session:
        with text.store.transaction() as db:
            root = text.store.read_receipt(db, "image", "admin", "legacy-2344")
            parent = text.store.runtime(db, root["_product_work_key"])
            parent["active_session"] = {"request_id": "legacy-2344", "session_epoch": 2,
                "product_version": parent.get("version", 1),
                **{k: root[k] for k in ("client_conversation_id", "provider_binding_id", "provider_account_identity")}}
            text.store.set_runtime(db, parent["key"], parent)

    def read(rid):
        with text.store.connect() as db:
            return text.store.read_receipt(db, "image", "admin", rid)

    calls = []
    def finish(context, body):
        assert body["payload"]["images"] == [source] and body["payload"]["mask"] == [mask]
        assert body["payload"]["prompt"] == "keep this main product image"
        context.before_send()
        account = read(context.request_id)["provider_account_identity"]
        calls.append((context.request_id, account))
        context.release_turn()
        common = dict(upstream_unfinished=False, conversation_id="session-" + context.request_id,
                      parent_message_id="answer-" + context.request_id, request_message_id="user-" + context.request_id)
        if len(calls) <= declines:
            admission.update_claim(context, status="error", error_code="NO_IMAGE_GENERATED",
                                   upstream_outcome="failed", _authoritative_failure_reason=FAILURE_REASON, **common)
        else:
            admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
                                   result_file_ids=["file-winner"], upstream_outcome="generated", **common)

    admission.register("image", finish)
    return service, admission, client, read, calls, admin


@pytest.mark.parametrize("active_session", [False, True])
def test_quota_pool_rotates_twice_without_another_client_request_and_archives_every_session(
        tmp_path, monkeypatch, active_session):
    import time
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=active_session)
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.text
    first_id = response.json()["attempt_id"]
    # Only the original submission is made. No GET, external retry, artificial
    # process_one, clock jump or manual scheduler tick can advance this case.
    admission.start()
    try:
        until = time.monotonic() + 8
        while time.monotonic() < until:
            if len(calls) == 2 and read(calls[1][0]).get("status") == "success" and not read(calls[1][0]).get("_executing"):
                break
            time.sleep(.025)
    finally:
        admission.stop(timeout=3)
    assert len(calls) == 2 and calls[0][0] == first_id, (calls, read("legacy-2344").get("_completion"))
    assert {a for _, a in calls} == {"account-1", "account-2"}
    second_id = calls[1][0]
    assert first_id != second_id
    assert eligible_original(read(first_id)) and eligible_original(read("legacy-2344"))
    selected = client.get(QUOTA_READ)
    assert selected.status_code == 200
    result = selected.json()
    assert result["original_id"] == "legacy-2344" and result["attempt_id"] == second_id
    assert result["status"] == "succeeded" and result["result_ready"]
    assert [x["attempt_id"] for x in result["quota_continuation"]["exhausted"]] == ["legacy-2344", first_id]
    assert result["quota_continuation"]["restored_at"] is None
    assert client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"] == second_id
    assert service.read("image", admin, "legacy-2344")["selected_id"] == second_id
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    archived = []
    def archive(owner, request_id, value):
        archived.append(request_id)
        return {"request_id": request_id, "conversation_id": read(request_id)["conversation_id"], "archived": value}
    service.images.archive_product_work = archive
    closed = product.close(admin, "P-2344")
    assert closed["archive"]["total"] == 3
    for _ in range(10):
        service.lifecycle.process_one()
        if product.get(admin, "P-2344")["state"] == "completed":
            break
    assert sorted(archived) == sorted(["legacy-2344", first_id, second_id])
    assert product.get(admin, "P-2344")["state"] == "completed"
    assert len(calls) == 2



def test_quota_wait_releases_product_and_only_reuses_an_account_with_new_capacity(tmp_path, monkeypatch):
    from services.product_work import admission_slot_held
    import time
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, count=2)
    admission.clock.now = time.time() - 3
    initial = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    assert first.request_id == initial["attempt_id"]
    admission.execute(first)
    service.process_one()
    pending = client.get(QUOTA_READ).json()
    second_id = pending["attempt_id"]
    assert second_id != first.request_id
    assert read(second_id)["_submission_started"] is False
    assert admission.claim_next() is None
    blocked_at = admission.clock()
    assert admission._quota_checks == {"account-0": blocked_at + 1800, "account-1": blocked_at + 1800}
    with service.store.connect() as db:
        waiting = service.store.read_receipt(db, "image", "admin", second_id)
        parent = service.store.runtime(db, waiting["_product_work_key"])
        assert waiting["waiting"]["action"] == "check_account_quota"
        assert not admission_slot_held(parent)
        assert parent["admission_control"]["state"] == "active"
    checks = []
    monkeypatch.setattr(admission.accounts, "refresh_image_capability", checks.append)
    admission._refresh_waiting_image_capabilities()
    for _ in range(3):
        assert admission.claim_next() is None
        assert client.get(QUOTA_READ).json()["attempt_id"] == second_id
    assert checks == [] and len(calls) == 1
    now = time.time()
    admission.clock.now = now
    admission.accounts.update_account("fixture-0", {
        "capacity_observed_at": datetime.fromtimestamp(now - .5, timezone.utc).isoformat(),
        "capacity_used_since_observation": False,
        "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    chosen = admission.claim_next()
    assert chosen is not None and chosen.request_id == second_id
    admission.execute(chosen)
    final = client.get(QUOTA_READ).json()
    assert final["quota_continuation"]["restored_at"] > blocked_at
    assert final["result_ready"] and final["attempt_id"] == second_id
    assert calls == [(first.request_id, "account-1"), (second_id, "account-0")]


@pytest.mark.parametrize("changed", [
    {"_authoritative_failure_reason": None},
    {"upstream_outcome": "unknown"},
    {"_recovery_paused": True},
    {"result_file_ids": ["late-result"]},
    {"_pending_image_output": {"ref": "pending"}},
    {"recovery_phase": "download_image_result"},
    {"_completion_of": "foreign"},
    {"request_hash": "wrong"},
    {"_submission_started": False},
])
def test_unproved_quota_failures_cannot_rotate_or_send(tmp_path, monkeypatch, changed):
    service, admission, client, read, calls, _ = _rotation(tmp_path, monkeypatch)
    result = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    admission.execute(first)
    with service.store.transaction() as db:
        row = service.store.read_receipt(db, "image", "admin", first.request_id)
        row.update(changed)
        service.store.write_receipt(db, "image", "admin", first.request_id, row)
    service.process_one()
    assert read("legacy-2344")["_completion"]["replacement_id"] == result["attempt_id"]
    assert admission.claim_next() is None
    assert calls == [(first.request_id, calls[0][1])]


def _depleted_pair(tmp_path, monkeypatch, *, legacy_turns=0):
    import time
    service, admission, client, read, calls, admin = _rotation(
        tmp_path, monkeypatch, count=2, legacy_turns=legacy_turns)
    admission.clock.now = int(time.time()) - 2
    initial = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    assert first.request_id == initial["attempt_id"]
    admission.execute(first)
    service.process_one()
    follow = client.get(QUOTA_READ).json()["attempt_id"]
    assert follow != first.request_id and admission.claim_next() is None
    assert len(calls) == 1
    return service, admission, client, read, calls, follow


def test_refused_image_waits_real_half_hours_across_restart_without_probe_sends(tmp_path, monkeypatch):
    from test.test_pool_admission import build
    service, admission, client, read, calls, pending = _depleted_pair(tmp_path, monkeypatch)
    clock = admission.clock
    start = clock()

    class WallClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(clock(), tz)
    monkeypatch.setattr("services.owned_accounts.datetime", WallClock)
    for i in range(2):
        admission.accounts.update_account(f"fixture-{i}", {"capacity_used_since_observation": True}, quiet=True)
    # Recreate both the schedulers and the SQLite reader. Metadata from before
    # the refusal is unusable even if it used to show a positive balance.
    clock.now += 35
    accounts, _, restarted = build(tmp_path, clock)
    assert restarted.claim_next() is None
    assert restarted._quota_checks == {"account-0": start + 1800, "account-1": start + 1800}
    checks = []
    by_ref = {accounts.pool_account_ref(row): row["access_token"]
              for row in json.loads((tmp_path / "accounts.json").read_text())}

    def refresh(ref):
        checks.append((clock() - start, by_ref[ref]))
        remaining = int(clock() - start >= 3600 and by_ref[ref] == "fixture-0")
        accounts.update_account(by_ref[ref], {
            "capacity_used_since_observation": False,
            "limits_progress": [{"feature_name": "image_gen", "remaining": remaining}],
            "capacity_observed_at": datetime.fromtimestamp(clock(), timezone.utc).isoformat()}, quiet=True)

    accounts.refresh_image_capability = refresh
    for delta in (35, 70, 1799, 1800, 1810, 1900, 3599):
        clock.now = start + delta
        restarted._refresh_waiting_image_capabilities()
        assert restarted.claim_next() is None
        assert len(checks) == (0 if delta < 1800 else 2)
        assert len(calls) == 1 and read(pending)["_submission_started"] is False
        assert client.get(QUOTA_READ).json()["attempt_id"] == pending
    clock.now = start + 3600
    assert restarted._refresh_waiting_image_capabilities()
    assert sorted(checks) == [(at, f"fixture-{i}") for at in (1800, 3600) for i in range(2)]
    choice = restarted.claim_next()
    assert choice is not None and choice.request_id == pending
    assert read(pending)["_quota_restored_at"] == start + 3600
    assert len(calls) == 1


def test_positive_refresh_does_not_displace_unknown_turn_on_same_account(tmp_path, monkeypatch):
    import time
    service, admission, client, read, calls, pending = _depleted_pair(tmp_path, monkeypatch, legacy_turns=1)
    admission.clock.now = time.time()
    admission.accounts.update_account("fixture-0", {
        "capacity_observed_at": datetime.fromtimestamp(admission.clock() - .1, timezone.utc).isoformat(),
        "capacity_used_since_observation": False,
        "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    assert admission.claim_next() is None
    assert read(pending)["waiting"]["reasons"] == ["resource_full"]
    assert len(calls) == 1
    with service.store.connect() as db:
        old = service.store.read_receipt(db, "text", "owner", "old-0")
        assert old["upstream_outcome"] == "unknown" and old["request_message_id"] == "user-0"


def _through_refusal(tmp_path, monkeypatch, *, legacy=False):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    data = {"action": "quota_failover"} if legacy else QUOTA_START
    started = client.post(QUOTA_PATH, json=data).json()
    claim = admission.claim_next()
    assert started["attempt_id"] == claim.request_id
    admission.execute(claim)
    return service, admission, client, read, calls, admin, claim.request_id


def test_quota_restart_checks_frozen_caller_and_refuses_replaced_authority(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    with service.store.transaction() as db:
        original = service.store.read_receipt(db, "image", "admin", "legacy-2344")
        saved = service.store.load_input(original["_input_ref"])
        assert saved["identity"]["role"] == "admin" and saved["identity"]["_trusted_source"] == "internal:listing"
        saved["identity"]["role"] = "user"
        original["_input_ref"] = service.store.save_input(saved)
        service.store.write_receipt(db, "image", "admin", "legacy-2344", original)
    for _ in range(3):
        service.process_one()
    state = read("legacy-2344")["_completion"]
    assert state.get("replacement_id") == first
    assert state.get("state") == "needs_attention"
    assert state.get("reason") == "COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED"
    assert admission.claim_next() is None and len(calls) == 1
    assert client.post(QUOTA_PATH, json=QUOTA_START).status_code >= 400


def test_confirmed_quota_decline_still_retiring_is_only_read_and_can_finish(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    def set_busy(busy):
        with service.store.transaction() as db:
            row = service.store.read_receipt(db, "image", "admin", first)
            row["_executing"] = busy
            service.store.write_receipt(db, "image", "admin", first, row)
    set_busy(True)
    for _ in range(2):
        service.process_one()
        projection = client.get(QUOTA_READ).json()
        assert projection["status"] == "unknown" and "failure_reason" not in projection
        assert projection["attempt_id"] == first
    assert len(calls) == 1
    set_busy(False)
    service.process_one()
    follow = client.get(QUOTA_READ).json()
    assert follow["attempt_id"] != first
    assert follow["quota_continuation"]["exhausted"][-1]["attempt_id"] == first


def test_legacy_second_refusal_requires_explicit_upgrade_then_moves_only_once(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch, legacy=True)
    service.process_one()
    old = client.get(QUOTA_PATH + "?action=quota_failover").json()
    assert len(old) == 10 and old["attempt_id"] == first
    for _ in range(2):
        peek = client.get(QUOTA_READ).json()
        assert peek["attempt_id"] == first and peek["failure_reason"] == FAILURE_REASON
        assert "quota_continuation" not in peek
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.json()
    upgraded = response.json()
    assert [a["attempt_id"] for a in upgraded["quota_continuation"]["exhausted"]] == ["legacy-2344", first]
    for _ in range(2):
        service.process_one()
        assert client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"] == upgraded["attempt_id"]
    claim = admission.claim_next()
    assert claim.request_id == upgraded["attempt_id"]
    admission.execute(claim)
    assert len(calls) == 2 and client.get(QUOTA_READ).json()["result_ready"] is True


def test_submission_interrupt_recovers_exact_reserved_quota_attempt_without_replaying(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    register = service.images._submit
    attempts = []
    def transient(identity, **kwargs):
        attempts.append(kwargs["client_task_id"])
        if len(attempts) == 1:
            raise OSError("interrupted before image registration")
        return register(identity, **kwargs)
    monkeypatch.setattr(service.images, "_submit", transient)
    start = admission.clock()
    service.process_one()
    saved = read("legacy-2344")["_completion"]
    second = saved["replacement_id"]
    assert second != first and attempts == [second]
    assert saved["next_at"] == start + service.RECHECK_SECONDS
    assert saved["reason"] == "COMPLETION_REGISTRATION_UNAVAILABLE"
    # A reservation already owns the next turn. A viewer holding the previous
    # receipt must wait for registration, never POST a replacement or pause.
    waiting = client.get(QUOTA_READ)
    assert waiting.status_code == 409
    assert waiting.json()["detail"]["code"] == "COMPLETION_QUOTA_FAILOVER_PENDING"
    assert read("legacy-2344")["_completion"] == saved
    service.process_one()
    assert attempts == [second] and admission.claim_next() is None
    admission.clock.now = saved["next_at"]
    resumed = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    resumed.process_one()
    assert attempts == [second, second]
    assert client.get(QUOTA_READ).json()["attempt_id"] == second
    claim = admission.claim_next()
    assert claim.request_id == second
    admission.execute(claim)
    assert len(calls) == 2 and client.get(QUOTA_READ).json()["result_ready"] is True


def test_quota_registration_preserves_root_and_never_resaves_unrelated_images(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    service.images.submit_generation(admin, client_task_id="independent-image", prompt="other product",
                                     model="gpt-image-2", size=None)
    unrelated = read("independent-image")
    writes = []
    save = service.store.write_receipt

    def record(db, kind, owner, rid, receipt):
        if kind == "image":
            writes.append(rid)
        return save(db, kind, owner, rid, receipt)

    monkeypatch.setattr(service.store, "write_receipt", record)
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.json()
    current = response.json()["attempt_id"]
    assert "independent-image" not in writes and read("independent-image") == unrelated
    root = read("legacy-2344")
    assert root["_completion"]["registered_id"] == current and root["_completion"]["next_at"] is None
    assert root["_attempt_reason"] == "ATTEMPT_REPLACED_NEW_ACCOUNT"
    assert not calls


def test_stale_resume_never_poisoned_another_callers_reserved_attempt(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    original_register = service.images._submit
    original_failover = service.quota_failover
    resumed, reserved, release = Event(), Event(), Event()
    def pause_before_register(identity, **params):
        reserved.set()
        assert release.wait(5)
        return original_register(identity, **params)
    def pause_old_reader(*args, **params):
        if params.get("expected_attempt") == first:
            resumed.set()
            assert reserved.wait(5)
        return original_failover(*args, **params)
    monkeypatch.setattr(service.images, "_submit", pause_before_register)
    monkeypatch.setattr(service, "quota_failover", pause_old_reader)
    with ThreadPoolExecutor(max_workers=2) as workers:
        old = workers.submit(service.process_one)
        assert resumed.wait(5)
        second = workers.submit(original_failover, admin, "legacy-2344", continue_on_quota=True)
        try:
            assert reserved.wait(5)
            old.result(timeout=5)
            state = read("legacy-2344")["_completion"]
            assert state["replacement_id"] != first and state["state"] == "replacement_pending"
        finally:
            release.set()
    result = second.result()
    state = read("legacy-2344")["_completion"]
    assert result["attempt_id"] == state["registered_id"] == state["replacement_id"]
    assert "reason" not in state and state["next_at"] is None
    assert admission.claim_next().request_id == state["registered_id"] and len(calls) == 1


def test_waiting_quota_replacement_does_not_retire_a_live_sibling(tmp_path, monkeypatch):
    from services.product_work import before_send, ensure_product_work, record_slot
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    root = read("legacy-2344")
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200
    pending = response.json()["attempt_id"]
    key = root["_product_work_key"]
    sibling = {k: root[k] for k in ("_source", "provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id")}
    sibling.update(request_id="sibling", status="running", _turn_reserved=True, _executing=True,
                   _claim_id="live", _claim_until=admission.clock()+400,
                   _sequence=root["_sequence"]+2, model="fixture-text", _route="chat")
    with service.store.transaction() as db:
        ensure_product_work(service.store, db, "text", "admin", "sibling", sibling,
                            {"product_ref": "P-2344", "step_ref": "independent"}, source=root["_source"])
        db.execute("INSERT INTO requests (owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                   ("admin", "sibling", "fixture", json.dumps(sibling)))
        record_slot(service.store, db, sibling)
        before_send(service.store, db, sibling)
        parent = service.store.runtime(db, key)
        assert parent["active_session"]["request_id"] == "legacy-2344"
        assert parent["_quota_pending"] == pending
    assert admission.claim_next() is None and calls == []
    with service.store.transaction() as db:
        sibling.update(status="succeeded", _turn_reserved=False, _executing=False,
                       upstream_outcome="generated", upstream_unfinished=False, content="saved")
        service.store.write_receipt(db, "text", "admin", "sibling", sibling)
    claim = admission.claim_next()
    assert claim and claim.request_id == pending
    admission.execute(claim)
    with service.store.connect() as db:
        assert service.store.runtime(db, key)["active_session"]["request_id"] == pending
        assert service.store.read_receipt(db, "text", "admin", "sibling")["content"] == "saved"
    assert len(calls) == 1


def _save_late_image(service, request_id):
    with service.store.transaction() as db:
        row = service.store.read_receipt(db, "image", "admin", request_id)
        row.update(status="success", upstream_outcome="generated", upstream_unfinished=False,
                   _turn_reserved=False, _executing=False, error_code=None, binding_status="bound",
                   parent_message_id=row.get("parent_message_id") or "late-parent",
                   data=[{"b64_json": "bGF0ZQ=="}], result_file_ids=["late-file"])
        service.store.write_receipt(db, "image", "admin", request_id, row)


@pytest.mark.parametrize("which", ["original", "middle"])
@pytest.mark.parametrize("claimed", [False, True])
def test_late_quota_image_keeps_one_result_cancels_only_unsent_and_archives(tmp_path, monkeypatch, which, claimed):
    from services.product_work import ProductWorkService, current_product_session
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    first = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    selected = "legacy-2344"
    if which == "middle":
        admission.execute(admission.claim_next())
        service.process_one()
        selected = first
    pending = client.get(QUOTA_READ).json()["attempt_id"]
    claim = admission.claim_next() if claimed else None
    if claimed:
        assert claim.request_id == pending
    _save_late_image(service, selected)
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    restarted.process_one()
    assert read("legacy-2344")["_completion"].get("selected_id") == selected
    for _ in range(2):
        restarted.process_one()
        projection = client.get(QUOTA_READ)
        assert projection.status_code == 200, projection.json()
        result = projection.json()
        assert result["result_ready"] and result["attempt_id"] == selected
        retired = result["quota_continuation"]["retired"]
        assert retired["attempt_id"] == pending and retired["outcome"] == "not_sent"
        assert restarted.read("image", admin, "legacy-2344")["result"]["id"] == selected
    with service.store.connect() as db:
        parent = service.store.runtime(db, read(selected)["_product_work_key"])
        assert "_quota_pending" not in parent and current_product_session(parent, read(selected))
    assert read(pending)["upstream_outcome"] == "not_sent"
    assert read(pending)["_submission_started"] is False and admission.claim_next() is None
    assert len(calls) == int(which == "middle")
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    archived = []
    def archive(owner, rid, value):
        archived.append(rid)
        return {"request_id": rid, "conversation_id": read(rid)["conversation_id"], "archived": value}
    service.images.archive_product_work = archive
    assert product.close(admin, "P-2344")["state"] == "closing"
    for _ in range(4):
        service.lifecycle.process_one()
    assert product.get(admin, "P-2344")["state"] == "completed"
    assert set(archived) == {"legacy-2344", selected}
    assert read(selected)["result_file_ids"] == ["late-file"]


def test_late_middle_cannot_replace_started_or_completed_current_image(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    claim = admission.claim_next()
    def finish(context, body):
        context.before_send()
        calls.append((context.request_id, read(context.request_id)["provider_account_identity"]))
        _save_late_image(service, first)
        service.process_one()
        pending = client.get(QUOTA_READ)
        assert pending.status_code == 200 and pending.json()["attempt_id"] == context.request_id
        assert pending.json()["status"] == "running" and not pending.json()["result_ready"]
        original = read("legacy-2344")["_completion"]
        assert original["replacement_id"] == context.request_id and not original.get("selected_id")
        context.release_turn()
        admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
            conversation_id="current-saved", parent_message_id="latest-answer", request_message_id="latest-user",
            result_file_ids=["file-current"], upstream_outcome="generated", upstream_unfinished=False)
    admission.register("image", finish)
    admission.execute(claim)
    service.process_one()
    assert read("legacy-2344")["_completion"].get("selected_id") == claim.request_id
    view = client.get(QUOTA_READ)
    assert view.status_code == 200 and view.json()["result_ready"]
    assert view.json()["attempt_id"] == claim.request_id and read(first)["result_file_ids"] == ["late-file"]
    assert "retired" not in view.json()["quota_continuation"] and len(calls) == 2
    assert admission.claim_next() is None


def _two_refusals(tmp_path, monkeypatch, count=3):
    service, admission, client, read, calls, admin = _rotation(
        tmp_path, monkeypatch, active_session=True, count=count, declines=2)
    import time
    admission.clock.now = time.time() - 3
    first = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    admission.execute(admission.claim_next())
    service.process_one()
    second = client.get(QUOTA_READ).json()["attempt_id"]
    if count == 2:
        assert admission.claim_next() is None
        now = time.time()
        admission.clock.now = now
        admission.accounts.update_account("fixture-0", {
            "capacity_observed_at": datetime.fromtimestamp(now - .5, timezone.utc).isoformat(),
            "capacity_used_since_observation": False,
            "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    admission.execute(admission.claim_next())
    assert eligible_original(read(second)) and len(calls) == 2
    return service, admission, client, read, calls, admin, first, second


def test_repeated_quota_refusal_proves_the_specific_refresh_even_after_rotating_away(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch, count=2)
    assert calls == [(first, "account-1"), (second, "account-0")]
    service.process_one()
    result = client.get(QUOTA_READ).json()
    original, old, recovered = result["quota_continuation"]["exhausted"]
    assert old["restored_at"] is None and original["restored_at"] is None
    assert recovered["restored_at"] == read(second)["_quota_restored_at"]
    assert original["exhausted_at"] < recovered["restored_at"] <= recovered["exhausted_at"]
    assert admission.claim_next() is None and len(calls) == 2


def test_chosen_middle_result_survives_a_second_late_result_through_close(tmp_path, monkeypatch):
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch)
    _save_late_image(service, first)
    service.process_one()
    chosen = client.get(QUOTA_READ).json()
    assert chosen["attempt_id"] == first and chosen["result_ready"]
    assert chosen["quota_continuation"]["retired"]["attempt_id"] == second
    _save_late_image(service, second)
    resumed = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    resumed.process_one()
    view = client.get(QUOTA_READ)
    assert view.status_code == 200, view.json()
    assert view.json() == chosen
    assert read(second)["status"] == "success" and resumed.read("image", admin, "legacy-2344")["result"]["id"] == first
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    assert product.close(admin, "P-2344")["archive"]["total"] == 3
    assert admission.claim_next() is None and len(calls) == 2


@pytest.mark.parametrize("already_sent", [False, True])
def test_late_selection_waits_for_sibling_in_current_session(tmp_path, monkeypatch, already_sent):
    from services.product_work import before_send, ensure_product_work, record_slot
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch)
    current = read(second)
    sibling = {k: current[k] for k in ("_source", "provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id")}
    sibling.update(request_id="active-sibling", status="running", _turn_reserved=True, _executing=True,
                   _claim_id="live", _claim_until=admission.clock()+400, _submission_started=already_sent,
                   _sequence=current["_sequence"]+1, model="fixture-text", _route="chat")
    with service.store.transaction() as db:
        ensure_product_work(service.store, db, "text", "admin", "active-sibling", sibling,
                            {"product_ref": "P-2344", "step_ref": "independent"}, source=current["_source"])
        db.execute("INSERT INTO requests (owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                   ("admin", "active-sibling", "fixture", json.dumps(sibling)))
        record_slot(service.store, db, sibling)
        assert service.store.runtime(db, current["_product_work_key"])["active_session"]["request_id"] == second
    _save_late_image(service, first)
    service.process_one()
    state = read("legacy-2344")["_completion"]
    assert state["state"] == "replacement_pending" and state["replacement_id"] == second and not state.get("selected_id")
    while_waiting = client.get(QUOTA_READ)
    assert while_waiting.status_code == 200
    assert while_waiting.json()["status"] == "unknown" and not while_waiting.json()["result_ready"]
    with service.store.transaction() as db:
        if not already_sent:
            before_send(service.store, db, sibling)
        sibling.update(status="succeeded", _turn_reserved=False, _executing=False,
                       upstream_outcome="generated", upstream_unfinished=False, content="saved")
        service.store.write_receipt(db, "text", "admin", "active-sibling", sibling)
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    restarted.process_one()
    assert client.get(QUOTA_READ).json()["attempt_id"] == first and len(calls) == 2
    assert admission.claim_next() is None


def test_late_middle_before_current_registration_needs_no_new_request_to_close(tmp_path, monkeypatch):
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    def unavailable(*a, **kw):
        raise OSError("local registration interrupted")
    monkeypatch.setattr(service.images, "_submit", unavailable)
    service.process_one()
    state = read("legacy-2344")["_completion"]
    assert not state.get("registered_id") and not read(state["replacement_id"])
    _save_late_image(service, first)
    service.process_one()
    settled = client.get(QUOTA_READ)
    assert settled.status_code == 200 and settled.json()["attempt_id"] == first
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    assert product.close(admin, "P-2344")["archive"]["total"] == 2
    assert len(calls) == 1 and admission.claim_next() is None


def test_malformed_quota_history_cannot_interrupt_other_products(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    with service.store.transaction() as db:
        row = read("legacy-2344")
        row["_completion"]["quota_history"][1] = {}
        service.store.write_receipt(db, "image", "admin", "legacy-2344", row)
    service.process_one()
    assert client.get(QUOTA_READ).status_code == 409
    assert len(calls) == 1


@pytest.mark.parametrize("shape", [17, "bad", {}, {"account-0": True}, {"account-0": "0"}])
def test_invalid_refusal_fact_blocks_only_its_own_attempt(tmp_path, monkeypatch, shape):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    rid = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    with service.store.transaction() as db:
        child = service.store.read_receipt(db,"image","admin",rid)
        child["_quota_exhausted"] = shape
        service.store.write_receipt(db,"image","admin",rid,child)
    admission.resource_snapshot()
    assert admission.claim_next() is None
    assert client.get(QUOTA_READ).status_code == 409
    assert calls == [] and read(rid)["_submission_started"] is False


def test_unretired_image_is_not_announced_as_ready(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    claim = admission.claim_next()
    inside = []
    def finish(context, body):
        context.before_send()
        admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
            conversation_id="current-saved", parent_message_id="latest-answer", request_message_id="latest-user",
            result_file_ids=["file-current"], upstream_outcome="generated", upstream_unfinished=False)
        inside.append(client.get(QUOTA_READ).json())
        context.release_turn()
    admission.register("image", finish)
    admission.execute(claim)
    assert len(inside) == 1
    assert inside[0]["status"] in ("unknown", "running") and not inside[0]["result_ready"]
    assert client.get(QUOTA_READ).json()["result_ready"] is True


def test_workbench_accepts_actual_quota_receipts_including_a_late_selection(tmp_path, monkeypatch):
    """Run the real Workbench adapter on the HTTP projections saved here."""
    import os
    import subprocess
    checkout = os.getenv("WORKBENCH_CHECKOUT")
    if not checkout:
        pytest.skip("requires the paired locally built Workbench checkout")
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    queued = client.post(QUOTA_PATH, json=QUOTA_START)
    assert queued.status_code == 200
    admission.execute(admission.claim_next())
    declined = client.get(QUOTA_READ)
    assert declined.status_code == 200 and declined.json().get("failure_reason") == FAILURE_REASON
    service.process_one()
    next_turn = client.get(QUOTA_READ)
    assert next_turn.status_code == 200 and next_turn.json()["attempt_id"] != queued.json()["attempt_id"]
    _save_late_image(service, queued.json()["attempt_id"])
    service.process_one()
    chosen = client.get(QUOTA_READ)
    assert chosen.status_code == 200 and chosen.json()["result_ready"] is True
    response = subprocess.run(
        ["node", "--input-type=module", "-e", """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createChatgpt2apiContentGenerationProvider,validImageQuotaProgress}
  from './packages/content-generation-provider/dist/index.js';
const receipts = JSON.parse(readFileSync(0,'utf8'));
const query = {originalId:'legacy-2344',continueOnQuota:true,
  authority:{providerBindingId:'binding-0',providerAccountIdentity:'account-0',clientConversationId:'old-client'},
  productWork:{productRef:'P-2344',stepRef:'main-image'}};
const provider = createChatgpt2apiContentGenerationProvider({http:{async request(input){
  assert.equal(input.json?.continue_on_quota ?? input.query.continue_on_quota,
               input.method === 'POST' ? true : 'true');
  return {status:200,body:receipts.shift()};
}}});
let prior;
for (const status of ['queued','failed','queued','succeeded']) {
  const result = prior ? await provider.readImageQuotaFailover(query) : await provider.startImageQuotaFailover(query);
  assert.equal(result.outcome,'available');
  assert.equal(result.attempt.status,status);
  assert.ok(validImageQuotaProgress(result.attempt,query,prior));
  prior=result.attempt;
}
assert.equal(prior.quotaContinuation.retired.outcome,'not_sent');
assert.equal(prior.attemptId,prior.quotaContinuation.exhausted[1].attemptId);
assert.equal(receipts.length,0);
"""], input=json.dumps([r.json() for r in (queued, declined, next_turn, chosen)]),
        text=True, capture_output=True, timeout=15, cwd=checkout, env={"PATH": os.environ["PATH"], "NODE_ENV": "test"})
    assert response.returncode == 0, response.stderr[:1300]
    assert len(calls) == 1 and admission.claim_next() is None
