"""The internal retry command must not expand caller authority.

These route-level negative cases deliberately stop before the execution
services. Stateful attempt, cursor and send-boundary coverage lives with those
services' tests; no upstream account or request is used here.
"""
from contextlib import nullcontext
import json
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.generation_completion as api
import api.external_images as external_images
from test.test_generation_completion import failed_unsent_image, setup
from test.test_no_final_successor import no_final, product_no_final
from test.test_explicit_unknown_successor import task


@pytest.fixture
def boundary(monkeypatch):
    service = Mock()
    service.store.connect.side_effect = lambda: nullcontext(None)
    service._root.return_value = {"model": "fixture-model"}
    identity = {"role": "admin", "id": "admin"}
    company = {"enabled": False}

    def authenticate(_authorization, *, request):
        if company["enabled"]:
            request.state.company_identity = {"id": "fixture-company"}
        return dict(identity)

    monkeypatch.setattr(api, "require_identity", authenticate)
    monkeypatch.setattr(external_images, "require_identity", authenticate)
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *a, **kw: None)
    monkeypatch.setattr(api, "require_image_policy", lambda *a, **kw: None)
    app = FastAPI()
    app.middleware("http")(external_images.external_image_boundary)
    app.include_router(api.create_router("text"))
    app.include_router(api.create_router("image"))
    return TestClient(app), identity, company, service


def assert_no_attempt(service):
    service.start.assert_not_called()
    service.text.retry_bound_attempt.assert_not_called()
    service.text.recover.assert_not_called()
    service.complete.assert_not_called()
    service.rework.assert_not_called()


@pytest.mark.parametrize("path", ["/api/chat-requests/original/completion",
                                  "/api/image-tasks/original/completion"])
def test_confirmed_terminal_requires_trusted_admin_and_exact_hash(boundary, path):
    client, identity, company, service = boundary
    payload = {"action": "confirmed_terminal", "original_request_id": "original",
               "expected_original_request_hash": "a" * 64,
               "max_extra_requests": 2, "ordinal": 1}
    identity.update(role="user", id="ordinary")
    assert client.post(path, json=payload).status_code == 403
    identity.update(role="admin", id="admin")
    company["enabled"] = True
    assert client.post(path, json=payload).status_code == 403
    company["enabled"] = False
    assert client.post(path, json={**payload, "messages": [{"role": "user", "content": "new"}]}).status_code == 422
    assert client.post(path, json={**payload, "expected_original_request_hash": "wrong"}).status_code == 422
    service.start_confirmed_terminal.return_value = {"protocol": "confirmed-terminal-attempt-v1", "created": True}
    response = client.post(path, json=payload)
    assert response.status_code == 200 and response.json()["created"] is True
    service.start_confirmed_terminal.assert_called_once()
    service.read_confirmed_terminal.return_value = {"protocol": "confirmed-terminal-attempt-v1", "state": "waiting"}
    read = client.get(path + "?action=confirmed_terminal")
    assert read.status_code == 200 and read.json()["state"] == "waiting"
    assert read.headers["cache-control"] == "private, no-store"
    company["enabled"] = True
    assert client.get(path + "?action=confirmed_terminal").status_code == 403
    service.read_confirmed_terminal.assert_called_once()


def test_bounded_image_retire_is_exact_admin_post_without_send_policy(boundary, monkeypatch):
    client, identity, company, service = boundary
    path = "/api/image-tasks/original/completion"
    payload = {"action": "bounded_no_image_retire", "original_request_id": "original",
               "expected_original_request_hash": "a" * 64,
               "max_extra_requests": 2, "ordinal": 1}
    identity.update(role="user", id="ordinary")
    assert client.post(path, json=payload).status_code == 403
    identity.update(role="admin", id="admin")
    company["enabled"] = True
    assert client.post(path, json=payload).status_code == 403
    company["enabled"] = False
    assert client.post(path, json={**payload, "original_request_id": "other"}).status_code == 400
    assert client.post(path, json={**payload, "messages": []}).status_code == 422
    def no_send_policy(*_args, **_kwargs):
        raise AssertionError("retiring a local unsent child must not require model send policy")
    monkeypatch.setattr(api, "require_image_policy", no_send_policy)
    service.retire_bounded_no_image.return_value = {
        "protocol": "bounded-no-image-attempt-v1", "original_result_ready": True,
        "retired_unsent_attempt_ids": ["child"]}
    response = client.post(path, json=payload)
    assert response.status_code == 200
    assert response.json()["retired_unsent_attempt_ids"] == ["child"]
    service.retire_bounded_no_image.assert_called_once()
    service.start_bounded_no_image.assert_not_called()


def admin_bound_completion(h):
    """Move this isolated stored fixture to the trusted internal owner."""
    from services.generation_completion import GenerationCompletionService

    with h.service.store.transaction() as db:
        original = h.service.store.read_receipt(db, "text", "owner", "old")
        db.execute("UPDATE requests SET owner='admin' WHERE owner='owner' AND id='old'")
        h.service.store.write_receipt(db, "text", "admin", "old", original)
    return GenerationCompletionService(h.service, Mock(), Mock())


def admin_attempt_client(service, monkeypatch, *, company=False):
    identity = {"id": "admin", "role": "admin"}
    def authenticate(_authorization, *, request):
        if company:
            request.state.company_identity = {"id": "company"}
        return dict(identity)
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", authenticate)
    monkeypatch.setattr(external_images, "require_identity", authenticate)
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *_a, **_kw: None)
    app = FastAPI()
    app.middleware("http")(external_images.external_image_boundary)
    app.include_router(api.create_router("text"))
    return TestClient(app), identity


@pytest.mark.parametrize("path", ["chat-requests", "image-tasks"])
@pytest.mark.parametrize("company_client", [False, True])
def test_retry_is_not_an_ordinary_or_company_client_permission(boundary, path, company_client):
    client, identity, company, service = boundary
    identity.update(role="user", id="fixture-client")
    company["enabled"] = company_client
    response = client.post(f"/api/{path}/original/completion", json={"action": "retry"})
    assert response.status_code == 403
    assert_no_attempt(service)


@pytest.mark.parametrize("path", ["chat-requests", "image-tasks"])
@pytest.mark.parametrize("extra", [
    {"messages": [{"role": "user", "content": "replacement prompt"}]},
    {"model": "replacement-model"},
    {"provider_binding_id": "replacement-binding"},
    {"provider_account_identity": "replacement-account"},
    {"client_conversation_id": "replacement-client-conversation"},
    {"conversation_id": "replacement-conversation"},
    {"parent_message_id": "replacement-parent"},
    {"client_request_id": "caller-selected-child"},
    {"allow_unconfirmed_retry": True},
    {"allow_unconfirmed_retry": False},
    {"retry_not_sent_failure_at": 123.0},
    {"selected_id": "caller-selected-result"},
    {"results_saved": False},
    {"reviewed": False},
])
def test_internal_retry_accepts_no_caller_input_cursor_or_retry_proof(boundary, path, extra):
    client, _identity, _company, service = boundary
    response = client.post(f"/api/{path}/original/completion", json={"action": "retry", **extra})
    assert response.status_code in {403, 422}
    assert_no_attempt(service)


@pytest.mark.parametrize("path", ["chat-requests", "image-tasks"])
def test_admin_recover_cannot_opt_into_unknown_resend(boundary, path):
    client, _identity, _company, service = boundary
    response = client.post(f"/api/{path}/original/completion", json={
        "action": "recover", "allow_unconfirmed_retry": True,
    })
    assert response.status_code == 403
    assert_no_attempt(service)


@pytest.mark.parametrize("ended", ["completion", "unknown", "failed"])
def test_admin_explicit_recover_can_read_late_original_after_automatic_reads_end(setup, monkeypatch, ended):
    from api import task_results
    from services.conversation_binding_service import ConversationBindingService
    from test.test_stalled_text_diagnostics import completed_tool_chain
    from test.test_unknown_turn_recovery import document

    service, _admission, sends = setup
    admin = {"id": "admin", "role": "admin"}
    reason = "COMPLETION_ORIGINAL_READ_UNAVAILABLE"
    with service.store.transaction() as db:
        original = service.store.read_receipt(db, "text", "owner", "old-0")
        original.pop("route", None)
        original.pop("_public_session_ref", None)
        original.pop("_work_key", None)
        if ended == "completion":
            original.update(_attempt_finished_at=1, _attempt_reason=reason, _completion={
                "state": "needs_attention", "reason": reason, "next_at": None,
                "allow_unconfirmed_retry": False, "max_extra_requests": 0,
            })
        else:
            original.update(
                status=ended, upstream_outcome="unknown", _turn_reserved=False,
                error_code="RESULT_UNRECOVERABLE" if ended == "failed" else "CONVERSATION_OUTCOME_UNKNOWN",
                _attempt_finished_at=1, _attempt_reason="ORIGINAL_RESULT_NO_FINAL",
                _product_work={"product_ref": "prod-0", "step_ref": "source-facts"},
            )
        db.execute("UPDATE requests SET owner='admin' WHERE owner='owner' AND id='old-0'")
        service.store.write_receipt(db, "text", "admin", "old-0", original)
    reads = []

    def original_reader(receipt):
        assert receipt["request_id"] == "old-0"
        reads.append(receipt["request_id"])
        saved_document = document(receipt)
        completed_tool_chain(saved_document)
        return ConversationBindingService._read_text_request_result(None, receipt, document=saved_document)

    service.text.recovery_reader = original_reader
    assert service.text.recover("admin", "old-0")["status"] == ("failed" if ended == "failed" else "unknown")
    assert reads == []
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda *_a, **_kw: admin)
    monkeypatch.setattr(external_images, "require_identity", lambda *_a, **_kw: admin)
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *_a, **_kw: None)
    app = FastAPI()
    app.middleware("http")(external_images.external_image_boundary)
    app.include_router(api.create_router("text"))
    monkeypatch.setattr(task_results, "text_task_service", service.text)
    monkeypatch.setattr(task_results, "require_identity", lambda *_a, **_kw: admin)
    monkeypatch.setattr(task_results, "require_chat_text_policy", lambda *_a, **_kw: None)
    app.include_router(task_results.create_router())
    client = TestClient(app)
    before = client.get("/api/task-results/text/old-0").json()
    assert before["status"] == "unknown" and before["result_ready"] is False and not reads and not sends
    if ended == "completion":
        assert "original_read_stop_reason" not in before
    else:
        assert before["original_read_stop_reason"] == "ORIGINAL_RESULT_NO_FINAL"
    response = client.post("/api/chat-requests/old-0/completion", json={"action": "recover"})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "succeeded", (response.text, reads)
    assert response.json()["content"] == "original calculated stock review"
    after = client.get("/api/task-results/text/old-0").json()
    assert after["result_ready"] and after["result"]["content"] == "original calculated stock review"
    assert "original_read_stop_reason" not in after
    assert reads == ["old-0"] and sends == []
    with service.store.connect() as db:
        assert service.store.read_receipt(db, "text", "admin", "old-0")["content"] == "original calculated stock review"
        assert db.execute("SELECT count(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_admin_retry_get_recovers_persisted_text_attempt_without_writes_or_upstream(task, monkeypatch):
    h = no_final(task)
    completion = admin_bound_completion(h)
    client, _identity = admin_attempt_client(completion, monkeypatch)
    posted = client.post("/api/chat-requests/old/completion", json={"action": "retry"})
    assert posted.status_code == 200, posted.text
    attempt_id = posted.json()["attempt_id"]
    with h.service.store.connect() as db:
        before = list(db.execute("SELECT owner,id,request_hash,receipt FROM requests ORDER BY id"))
    h.service.retry_bound_attempt = Mock(side_effect=AssertionError("GET must not retry"))
    h.service.read = Mock(side_effect=AssertionError("GET must not recover/read upstream"))
    first = client.get("/api/chat-requests/old/completion?action=retry")
    assert first.status_code == 200, first.text
    assert first.headers["cache-control"] == "private, no-store"
    assert first.json() == {"protocol": "task-attempt-v1", "kind": "text", "original_id": "old",
                            "attempt_id": attempt_id, "status": "queued", "result_ready": False,
                            "existing": True, "created": False}
    with h.service.store.connect() as db:
        assert list(db.execute("SELECT owner,id,request_hash,receipt FROM requests ORDER BY id")) == before

    from services.text_task_service import TextTaskService
    from services.generation_completion import GenerationCompletionService
    restarted_text = TextTaskService(h.service.store.path, runner=h.service.runner, clock=h.clock,
                                     admission=h.admission)
    restarted = GenerationCompletionService(restarted_text, Mock(), Mock())
    restarted_client, _ = admin_attempt_client(restarted, monkeypatch)
    second = restarted_client.get("/api/chat-requests/old/completion?action=retry")
    assert second.status_code == 200 and second.json() == first.json()
    assert h.sent == []


def test_admin_retry_get_has_no_attempt_for_new_unsuccessful_original(task, monkeypatch):
    h = no_final(task)
    completion = admin_bound_completion(h)
    client, _ = admin_attempt_client(completion, monkeypatch)
    response = client.get("/api/chat-requests/old/completion?action=retry")
    assert response.status_code == 404 and response.json()["detail"]["code"] == "TASK_ATTEMPT_NOT_FOUND"
    assert h.sent == [] and h.admission.claim_next() is None


def test_retry_get_after_late_original_uses_retained_submission_cursor(task, monkeypatch):
    h = no_final(task)
    completion = admin_bound_completion(h)
    client, _ = admin_attempt_client(completion, monkeypatch)
    posted = client.post("/api/chat-requests/old/completion", json={"action": "retry"})
    assert posted.status_code == 200
    child_id = posted.json()["attempt_id"]
    with h.service.store.transaction() as db:
        original = h.service.store.read_receipt(db, "text", "admin", "old")
        original.pop("_submission_parent_message_id", None)
        original.update(status="succeeded", content="late answer", upstream_outcome="completed",
                        parent_message_id="late-final-node")
        h.service.store.write_receipt(db, "text", "admin", "old", original)
    selected = client.post("/api/chat-requests/old/completion", json={"action": "retry"})
    assert selected.status_code == 200 and selected.json()["attempt_id"] == "old"
    with h.service.store.connect() as db:
        child = h.service.store.read_receipt(db, "text", "admin", child_id)
        assert child["error_code"] == "COMPLETION_ORIGINAL_RECOVERED"
        before = list(db.execute("SELECT owner,id,request_hash,receipt FROM requests ORDER BY id"))
    found = client.get("/api/chat-requests/old/completion?action=retry")
    assert found.status_code == 200, found.text
    assert found.json()["attempt_id"] == "old" and found.json()["result_ready"] is True
    with h.service.store.connect() as db:
        assert list(db.execute("SELECT owner,id,request_hash,receipt FROM requests ORDER BY id")) == before
    assert h.sent == []


def test_retry_attempt_get_remains_admin_only_for_company_and_user(boundary, monkeypatch):
    client, identity, company, service = boundary
    identity.update(role="user", id="client")
    response = client.get("/api/chat-requests/original/completion?action=retry")
    assert response.status_code == 403
    identity.update(role="admin", id="admin")
    company["enabled"] = True
    response = client.get("/api/chat-requests/original/completion?action=retry")
    assert response.status_code == 403
    service.read_bound_attempt.assert_not_called()
    company["enabled"] = False
    monkeypatch.setattr(api, "is_external", lambda *_: True)
    assert client.get("/api/chat-requests/original/completion?action=retry").status_code == 403
    service.read_bound_attempt.assert_not_called()


def test_retry_attempt_get_rejects_foreign_owner_and_private_route(task, monkeypatch):
    h = no_final(task)
    completion = admin_bound_completion(h)
    client, identity = admin_attempt_client(completion, monkeypatch)
    identity["id"] = "other-admin"
    foreign = client.get("/api/chat-requests/old/completion?action=retry")
    assert foreign.status_code == 404
    identity["id"] = "admin"
    with h.service.store.transaction() as db:
        original = h.service.store.read_receipt(db, "text", "admin", "old")
        original["_forward_protocol"] = "codex"
        h.service.store.write_receipt(db, "text", "admin", "old", original)
    private = client.get("/api/chat-requests/old/completion?action=retry")
    assert private.status_code == 409 and private.json()["detail"]["code"] == "COMPLETION_PURE_GENERATION_REQUIRED"


def test_bound_attempt_reader_rejects_multiple_children_and_keeps_sent_child(task):
    from services.generation_completion import CompletionError

    h = no_final(task)
    completion = admin_bound_completion(h)
    child_id = h.service.retry_bound_attempt("admin", "old")["attempt"]["request_id"]
    with h.service.store.transaction() as db:
        child = h.service.store.read_receipt(db, "text", "admin", child_id)
        child.update(request_id="second-bound-child")
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", (
            "admin", "second-bound-child", "second-bound-hash", json.dumps(child),
        ))
    with pytest.raises(CompletionError) as exc:
        completion.read_bound_attempt("text", {"id": "admin"}, "old")
    assert exc.value.code == "TASK_ATTEMPT_CONFLICT" and exc.value.status == 409

    with h.service.store.transaction() as db:
        db.execute("DELETE FROM requests WHERE owner='admin' AND id='second-bound-child'")
        original = h.service.store.read_receipt(db, "text", "admin", "old")
        original.update(status="succeeded", content="late original", upstream_outcome="completed")
        child = h.service.store.read_receipt(db, "text", "admin", child_id)
        child.update(status="unknown", upstream_outcome="unknown", _submission_started=True)
        h.service.store.write_receipt(db, "text", "admin", "old", original)
        h.service.store.write_receipt(db, "text", "admin", child_id, child)
    assert completion.read_bound_attempt("text", {"id": "admin"}, "old")["request_id"] == child_id
    with h.service.store.transaction() as db:
        child = h.service.store.read_receipt(db, "text", "admin", child_id)
        child.update(status="failed", error_code="COMPLETION_ORIGINAL_RECOVERED",
                     upstream_outcome="not_sent", _submission_started=False)
        h.service.store.write_receipt(db, "text", "admin", child_id, child)
    assert completion.read_bound_attempt("text", {"id": "admin"}, "old")["request_id"] == "old"


def test_image_retry_get_returns_only_same_id_bound_retry_and_never_replacement(failed_unsent_image, monkeypatch):
    service = failed_unsent_image
    admin = {"id": "admin", "role": "admin"}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "owner", "repair-image")
        source = service.store.load_input(receipt["_input_ref"])
        source["identity"] = admin
        receipt.update(owner_id="admin", _input_ref=service.store.save_input(source))
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
        db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner:repair-image",))
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda *_a, **_kw: admin)
    monkeypatch.setattr(external_images, "require_identity", lambda *_a, **_kw: admin)
    monkeypatch.setattr(api, "require_image_policy", lambda *_a, **_kw: None)
    app = FastAPI(); app.include_router(api.create_router("image")); client = TestClient(app)
    assert client.post("/api/image-tasks/repair-image/completion", json={"action": "retry"}).status_code == 200
    with service.store.connect() as db:
        persisted = service.store.read_receipt(db, "image", "admin", "repair-image")
    assert persisted.get("_completion", {}).get("bound_retry") is True, persisted
    before_wake = Mock()
    service.text.admission.wake = before_wake
    found = client.get("/api/image-tasks/repair-image/completion?action=retry")
    assert found.status_code == 200, found.text
    assert found.json()["attempt_id"] == "repair-image"
    assert found.json()["existing"] is True and found.json()["created"] is False
    before_wake.assert_not_called()
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "admin", "repair-image")
        receipt["_completion"]["replacement_id"] = "existing-other-image"
        receipt.update(status="success", data=[{"url": "https://example.test/original-image"}])
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
    conflict = client.get("/api/image-tasks/repair-image/completion?action=retry")
    assert conflict.status_code == 409 and conflict.json()["detail"]["code"] == "TASK_ATTEMPT_CONFLICT"


@pytest.mark.parametrize("claimed", [False, True])
def test_late_original_cancels_only_a_proven_unsent_child(product_no_final, claimed):
    from services.request_context import AdmissionLost

    h = product_no_final
    child_id = h.service.retry_bound_attempt("owner", "old")["attempt"]["request_id"]
    context = h.admission.claim_next() if claimed else None
    if claimed:
        assert context and context.request_id == child_id
    with h.service.store.transaction() as db:
        original = h.service.store.read_receipt(db, "text", "owner", "old")
        original.update(status="succeeded", content="late original answer", upstream_outcome="completed",
                        upstream_unfinished=False, _upstream_terminal=True)
        h.service.store.write_receipt(db, "text", "owner", "old", original)
    selected = h.service.retry_bound_attempt("owner", "old")
    assert selected["result_ready"] and selected["existing"]
    assert selected["attempt"]["request_id"] == "old"
    with h.service.store.connect() as db:
        child = h.service.store.read_receipt(db, "text", "owner", child_id)
        assert child["error_code"] == "COMPLETION_ORIGINAL_RECOVERED"
        assert child["upstream_outcome"] == "not_sent"
        assert child["_claim_id"] is None and child["_executing"] is False
    if context:
        with pytest.raises(AdmissionLost):
            context.before_send()
    repeat = h.service.retry_bound_attempt("owner", "old")
    assert repeat["attempt"]["request_id"] == "old" and repeat["result_ready"]
    assert h.admission.claim_next() is None and h.sent == []


@pytest.mark.parametrize("action", ["recover", "retry"])
def test_public_ingress_rejects_admin_text_completion_before_service(boundary, action):
    client, _identity, _company, service = boundary
    response = client.post("/api/chat-requests/original/completion",
                           headers={"X-Workbench-Image-Client": "1"}, json={"action": action})
    assert response.status_code == 403
    service._root.assert_not_called()
    assert_no_attempt(service)


def test_internal_text_completion_keeps_body_limit(boundary):
    client, _identity, _company, service = boundary
    response = client.post("/api/chat-requests/original/completion",
                           json={"action": "recover", "padding": "x" * 1024})
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "COMPLETION_BODY_TOO_LARGE"
    service._root.assert_not_called()
    assert_no_attempt(service)


@pytest.mark.parametrize("code,status", [
    ("CHAT_BOUND_RETRY_READ_UNAVAILABLE", 503),
    ("CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE", 409),
    ("CONVERSATION_BINDING_MISMATCH", 409),
    ("CHAT_SUPERSEDE_CURSOR_CHANGED", 409),
])
def test_bound_text_retry_distinguishes_temporary_read_failure(boundary, code, status):
    from services.conversation_binding_service import ConversationBindingError

    client, _, _, service = boundary
    service.text.retry_bound_attempt.side_effect = ConversationBindingError("fixture refusal", code=code)
    response = client.post("/api/chat-requests/original/completion", json={"action": "retry"})
    assert response.status_code == status
    assert response.json() == {"detail": {"code": code}}
    service.text.retry_bound_attempt.assert_called_once_with("admin", "original")
    service.start.assert_not_called()


@pytest.fixture
def failed_bound_edit(setup, monkeypatch):
    from datetime import datetime, timezone
    import api.task_results as results

    service, admission, _ = setup
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    admission.accounts.update_account("fixture-1", {
        "limits_progress": [{"feature_name": "image_gen", "remaining": 99}],
        "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
    }, quiet=True)
    service.images.submit_edit(identity, client_task_id="bound-edit", prompt="original", model="gpt-image-2",
        size=None, images=[(b"reference", "source.png", "image/png")], provider_binding_id="binding-1",
        provider_account_identity="account-1", client_conversation_id="client-1",
        conversation_id="chat-1", parent_message_id="parent-1", retain_conversation=True,
        product_work={"product_ref": "p", "step_ref": "image-1"})
    context = admission.claim_next()
    assert context and context.request_id == "bound-edit"

    def saved(**updates):
        with service.store.transaction() as db:
            row = service.store.read_receipt(db, "image", "admin", "bound-edit")
            if updates:
                row.update(updates)
                service.store.write_receipt(db, "image", "admin", "bound-edit", row)
            return row

    saved(status="error", error_code="RESULT_UNRECOVERABLE", upstream_outcome="not_submitted",
          upstream_submission_started=False, upstream_unfinished=False, data=[], _executing=False,
          _claim_until=2990, _attempt_finished_at=2985, request_message_id="message", recovery_retryable=True,
          recovery_requires_new_conversation=False, last_recovery_failure={
              "phase": "prepare_conversation", "type": "ImageGenerationError", "at": 2985, "status_code": 502},
          _execution_timeline=saved()["_execution_timeline"] + [
              {"stage": "task_finished", "at": 2985, "task_status": "failed", "image_count": None}])
    for module in (api, results):
        monkeypatch.setattr(module, "require_identity", lambda *a, **kw: identity)
        monkeypatch.setattr(module, "require_image_policy", lambda *a, **kw: None)
    monkeypatch.setattr(results, "image_task_service", service.images)
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    app = FastAPI()
    app.include_router(results.create_router())
    app.include_router(api.create_router("image"))
    return TestClient(app), service, saved


@pytest.mark.parametrize("phase", ["prepare_conversation", "upload_image_reference"])
def test_bound_edit_observation_and_one_same_id_retry(failed_bound_edit, phase):
    client, service, saved = failed_bound_edit
    limit = {"origin": "http_429", "scope": "account", "cooldown_until": 2986, "observed_at": 2980}
    before = saved(last_recovery_failure={**saved()["last_recovery_failure"], "phase": phase},
                   rate_limit=limit if phase == "upload_image_reference" else None)
    result = client.get("/api/task-results/image/bound-edit").json()
    receipt = result["receipt"]
    assert result["status"] == "failed" and not result["result_ready"]
    assert receipt["last_recovery_failure"] == before["last_recovery_failure"]
    assert receipt.get("rate_limit") == before["rate_limit"]
    assert receipt["upstream_submission_started"] is False and receipt["upstream_outcome"] == "not_submitted"
    assert receipt["image_session_parent_id"] == "parent-1" and "_claim_until" not in receipt
    path = "/api/image-tasks/bound-edit/completion"
    assert client.get(path + "?action=retry").status_code == 404
    assert saved() == before and before["_turn_reserved"] is False
    assert before["_claim_id"] and before["_submission_started"] is False
    attempt = client.post(path, json={"action": "retry"}).json()
    assert attempt["attempt_id"] == "bound-edit" and attempt["status"] == "queued"
    assert client.post(path, json={"action": "retry"}).json()["existing"]
    assert saved()["_turn_reserved"] is False and saved()["_input_ref"] == before["_input_ref"]
    context = service.text.admission.claim_next()
    assert context and context.request_id == "bound-edit"
    assert saved()["_turn_reserved"] is False
    context.before_send()
    assert saved()["_turn_reserved"] is True and saved()["_submission_started"] is True
    assert service.text.admission.claim_next() is None


def test_legacy_bound_edit_can_retry_with_expired_claim_and_reservation(failed_bound_edit):
    client, _, saved = failed_bound_edit
    saved(_turn_reserved=True)
    response = client.post("/api/image-tasks/bound-edit/completion", json={"action": "retry"})
    assert response.status_code == 200
    assert response.json()["attempt_id"] == "bound-edit"
    assert saved()["status"] == "queued" and saved()["_turn_reserved"] is False


@pytest.mark.parametrize("change", [
    {"_claim_until": 3001}, {"_recovery_claim_id": "reader", "_recovery_claim_until": 3010},
    {"_claim_id": None, "_claim_until": None}, {"_execution_timeline": []},
    {"_last_sent_sequence": 7}, {"_execution_timeline": [{"stage": "execution_claimed"},
                                                          {"stage": "response_headers_received"}]},
    {"_pending_image_result_ids": {"file_ids": ["observed"]}}, {"_pending_image_output": {"output_ref": "saved"}},
    {"upstream_outcome": "unknown", "upstream_submission_started": True}, {"_recovery_paused": True},
    {"result_file_ids": ["observed"]}, {"_first_qualified_image_assets_observed_at": 2984},
    {"_claim_id": "  "}, {"_executing": None},
    {"_turn_reserved": True, "_claim_id": None, "_claim_until": None},
    {"_turn_reserved": True, "_execution_timeline": []},
    {"_account_resource": None, "_claim_id": None, "_claim_until": None, "_execution_timeline": []},
])
def test_bound_edit_never_discards_live_or_ambiguous_receipt(failed_bound_edit, change):
    client, _, saved = failed_bound_edit
    before = saved(**change)
    response = client.post("/api/image-tasks/bound-edit/completion", json={"action": "retry"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "COMPLETION_BOUND_RETRY_NOT_ELIGIBLE"
    assert saved() == before


def test_bound_edit_rechecks_pending_output_between_registration_and_queue(failed_bound_edit, monkeypatch):
    client, service, saved = failed_bound_edit
    advance = service.advance

    def late_result(*args, **kwargs):
        saved(_pending_image_result_ids={"file_ids": ["late"]})
        return advance(*args, **kwargs)

    monkeypatch.setattr(service, "advance", late_result)
    client.post("/api/image-tasks/bound-edit/completion", json={"action": "retry"})
    row = saved()
    assert row["status"] == "error" and row["_pending_image_result_ids"]["file_ids"] == ["late"]
    assert row["_completion"]["reason"] == "COMPLETION_BOUND_RETRY_NOT_ELIGIBLE"
    assert service.text.admission.claim_next() is None


@pytest.mark.parametrize("blocker", ["cooldown", "physical_turn"])
def test_bound_edit_retry_still_obeys_live_account_and_chat(failed_bound_edit, blocker):
    client, service, saved = failed_bound_edit
    admission = service.text.admission
    if blocker == "cooldown":
        admission.pacing = lambda account, now: {"next_at": now, "cooldown_until": 3010}
    else:
        with service.store.transaction() as db:
            other = service.store.read_receipt(db, "text", "owner", "old-0")
            other.update(provider_binding_id="binding-1", provider_account_identity="account-1",
                         conversation_id="chat-1", client_conversation_id="client-1",
                         _executing=True, status="running", _claim_id="busy", _claim_until=3010)
            service.store.write_receipt(db, "text", "owner", "old-0", other)
        admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 4}
    assert client.post("/api/image-tasks/bound-edit/completion", json={"action": "retry"}).status_code == 200
    assert admission.claim_next() is None
    assert saved()["_submission_started"] is False
