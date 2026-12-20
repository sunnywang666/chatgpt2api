from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import company_requests, external_images, image_tasks, task_results
from api.company_requests import PREFIX, company_identity
from services.public_chat_service import project_public_chat_receipt
from services.auth_service import AuthService
from services.image_task_service import ImageTaskService
from services.storage.json_storage import JSONStorageBackend
from services.text_task_service import TextTaskService

CONNECTOR = "1f084f01-d4b2-4080-8bce-b926f31cc454"


@pytest.fixture
def result_api(tmp_path, monkeypatch):
    auth = AuthService(JSONStorageBackend(tmp_path / "keys.json"))
    admin_item, admin = auth.create_key(role="admin")
    owner_a, key_a = auth.create_key(role="user", routes=["chat"])
    owner_b, key_b = auth.create_key(role="user", routes=["chat"])
    text = TextTaskService(tmp_path / "tasks.sqlite3", runner=Mock(side_effect=AssertionError("must not submit")))
    images = ImageTaskService(
        tmp_path / "images.json", store=text.store,
        generation_handler=Mock(side_effect=AssertionError("must not generate")),
        edit_handler=Mock(side_effect=AssertionError("must not edit")),
    )
    monkeypatch.setattr("api.support.auth_service", auth)
    monkeypatch.setattr(task_results, "text_task_service", text)
    monkeypatch.setattr(task_results, "image_task_service", images)
    monkeypatch.setattr(image_tasks, "image_task_service", images)
    app = FastAPI()
    app.middleware("http")(external_images.external_image_boundary)
    app.middleware("http")(company_requests.company_request_boundary)
    app.include_router(task_results.create_router())
    app.include_router(image_tasks.create_router())

    def headers(key=key_a):
        return {"Authorization": "Bearer " + key}

    def company_headers(user="employee"):
        return {
            "Authorization": "Bearer " + admin,
            "X-Workbench-Company-Org": "company",
            "X-Workbench-Company-User": user,
            "X-Workbench-Company-Connector": CONNECTOR,
            "X-Workbench-Expected-User": user,
        }

    return SimpleNamespace(
        client=TestClient(app), auth=auth, admin_item=admin_item, admin=admin, owner_a=owner_a,
        owner_b=owner_b, key_a=key_a, key_b=key_b, text=text, images=images,
        headers=headers, company_headers=company_headers,
    )


def _put_text(service, owner, request_id, **values):
    receipt = {
        "request_id": request_id,
        "model": "gpt-text",
        "status": "queued",
        "client_conversation_id": "private-conversation",
        **values,
    }
    with service.store.transaction() as db:
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, request_id, "fixture", json.dumps(receipt)))
    return receipt


def _put_image(service, owner, request_id, **values):
    receipt = {
        "id": request_id,
        "owner_id": owner,
        "model": "gpt-image-2",
        "status": "queued",
        "provider_binding_id": "private-binding",
        "provider_account_identity": "private-account",
        "client_conversation_id": "private-conversation",
        **values,
    }
    with service.store.transaction() as db:
        service.store.write_receipt(db, "image", owner, request_id, receipt)
    return receipt


@pytest.mark.parametrize(("kind", "status", "value", "expected_status", "ready"), [
    ("text", "queued", None, "queued", False),
    ("text", "not_started", None, "not_started", False),
    ("text", "running", None, "running", False),
    ("text", "failed", None, "failed", False),
    ("text", "succeeded", "answer", "succeeded", True),
    ("text", "succeeded", "", "succeeded", False),
    ("text", "succeeded", " \t", "succeeded", False),
    ("text", "succeeded", {"not": "text"}, "succeeded", False),
    ("text", "unknown", None, "unknown", False),
    ("text", "unexpected", None, "unknown", False),
    ("image", "queued", None, "queued", False),
    ("image", "not_started", None, "not_started", False),
    ("image", "running", None, "running", False),
    ("image", "failed", None, "failed", False),
    ("image", "success", [{"b64_json": "aGVsbG8="}], "succeeded", True),
    ("image", "success", [], "succeeded", False),
    ("image", "success", {"not": "a list"}, "succeeded", False),
    ("image", "success", [{"not": "an image"}], "succeeded", False),
    ("image", "success", [{"b64_json": "  "}], "succeeded", False),
    ("image", "success", [{"url": "\t"}], "succeeded", False),
    ("image", "unknown", None, "unknown", False),
    ("image", "error", None, "failed", False),
    ("image", "unexpected", None, "unknown", False),
])
def test_task_result_projects_only_complete_persisted_outputs(
    result_api, kind, status, value, expected_status, ready,
):
    request_id = f"{kind}-{status}-{len(str(value))}"
    if kind == "text":
        _put_text(result_api.text, result_api.owner_a["id"], request_id, status=status, content=value)
    else:
        _put_image(result_api.images, result_api.owner_a["id"], request_id, status=status, data=value)

    response = result_api.client.get(f"/api/task-results/{kind}/{request_id}", headers=result_api.headers())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["protocol"] == "task-result-v1"
    assert {key: body[key] for key in ("kind", "request_id", "status", "result_ready")} == {
        "kind": kind, "request_id": request_id, "status": expected_status, "result_ready": ready,
    }
    expected_result = {"content": value} if kind == "text" else {"data": value}
    if ready:
        assert body["result"] == expected_result
    else:
        assert body["result"] is None
    assert response.headers["Cache-Control"] == "private, no-store"
    assert "private-binding" not in response.text and "private-account" not in response.text


def test_task_result_owner_and_chat_codex_policy_boundaries(result_api):
    _put_text(result_api.text, result_api.owner_a["id"], "owner-only", status="succeeded", content="answer")
    assert result_api.client.get("/api/task-results/text/owner-only", headers=result_api.headers(result_api.key_b)).status_code == 404

    _put_text(result_api.text, result_api.owner_a["id"], "codex-only", status="succeeded", content="codex", _route="codex")
    assert result_api.client.get("/api/task-results/text/codex-only", headers=result_api.headers()).status_code == 403

    policy = result_api.owner_a["policy"]
    result_api.auth.update_owned_policy(result_api.owner_a.get("owner_subject", ""), result_api.owner_a["id"], ["codex"], policy["revision"])
    denied = result_api.client.get("/api/task-results/text/owner-only", headers=result_api.headers())
    assert denied.status_code == 403 and denied.json()["detail"]["code"] == "KEY_ROUTE_DENIED"
    codex = result_api.client.get("/api/task-results/text/codex-only", headers=result_api.headers())
    assert codex.status_code == 200 and codex.json()["result"] == {"content": "codex"}
    assert codex.json()["receipt"]["route"] == "codex"


def test_task_result_preserves_unknown_image_outcome_and_validates_local_data(result_api, monkeypatch):
    owner = result_api.owner_a["id"]
    _put_image(
        result_api.images, owner, "unknown-original", status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
        upstream_unfinished=True, _recovery_paused=True, data=[],
    )
    unknown = result_api.client.get("/api/task-results/image/unknown-original", headers=result_api.headers())
    assert unknown.status_code == 200
    assert unknown.json()["status"] == "unknown"
    assert unknown.json()["result_ready"] is False

    _put_image(result_api.images, owner, "confirmed-failure", status="error", error_code="CONTENT_POLICY_VIOLATION",
               upstream_unfinished=False, data=[])
    failed = result_api.client.get("/api/task-results/image/confirmed-failure", headers=result_api.headers())
    assert failed.status_code == 200 and failed.json()["status"] == "failed"

    _put_text(result_api.text, owner, "unrecoverable-text", status="failed", error_code="RESULT_UNRECOVERABLE",
              upstream_outcome="unknown")
    text_unknown = result_api.client.get("/api/task-results/text/unrecoverable-text", headers=result_api.headers())
    assert text_unknown.status_code == 200 and text_unknown.json()["status"] == "unknown"
    _put_image(result_api.images, owner, "unrecoverable-image", status="error", error_code="RESULT_UNRECOVERABLE",
               upstream_outcome="unknown", data=[])
    image_unknown = result_api.client.get("/api/task-results/image/unrecoverable-image", headers=result_api.headers())
    assert image_unknown.status_code == 200 and image_unknown.json()["status"] == "unknown"

    for request_id, data in (("bad-b64", [{"b64_json": "%%%"}]), ("bad-url", [{"url": "https://example.test/no-marker.png"}]),
                             ("malformed-url", [{"url": "https://["}])):
        _put_image(result_api.images, owner, request_id, status="success", data=data)
        response = result_api.client.get(f"/api/task-results/image/{request_id}", headers=result_api.headers())
        assert response.status_code == 200 and response.json()["result_ready"] is False

    exists = Mock(return_value=True)
    monkeypatch.setattr(external_images.image_storage_service, "exists", exists)
    _put_image(result_api.images, owner, "local-url", status="success", data=[{"url": "/images/2026/10/ready.png"}])
    ready = result_api.client.get("/api/task-results/image/local-url", headers=result_api.headers())
    assert ready.status_code == 200 and ready.json()["result"] == {"data": [{"url": "/images/2026/10/ready.png"}]}
    exists.assert_called_once_with("2026/10/ready.png")


def test_company_result_route_accepts_leading_dot_submission_id_and_public_route_is_not_forged(result_api):
    owner = company_identity("company", "employee", CONNECTOR)["id"]
    _put_text(result_api.text, owner, ".original-1", status="succeeded", content="company answer")
    response = result_api.client.get(
        PREFIX + "/api/task-results/text/.original-1", headers=result_api.company_headers(),
    )
    assert response.status_code == 200 and response.json()["result"] == {"content": "company answer"}
    assert project_public_chat_receipt({"request_id": "codex-receipt", "_route": "codex"})["route"] == "codex"
    assert project_public_chat_receipt({"request_id": "legacy", "_route": "not-a-route"})["route"] == "chat"


def test_company_leading_dot_result_download_is_allowed_and_consumable(result_api):
    owner = company_identity("company", "employee", CONNECTOR)["id"]
    _put_image(result_api.images, owner, ".original-1", status="success", data=[{"b64_json": "aGVsbG8="}])
    result = result_api.client.get(
        PREFIX + "/api/task-results/image/.original-1", headers=result_api.company_headers(),
    )
    assert result.status_code == 200
    url = result.json()["result"]["data"][0]["url"]
    assert url == "/api/v1/content/company-ai/api/image-tasks/.original-1/images/0"
    # The BFF maps the public prefix back onto this private company ingress.
    download = result_api.client.get(
        PREFIX + "/api/image-tasks/.original-1/images/0", headers=result_api.company_headers(),
    )
    assert download.status_code == 200 and download.content == b"hello"


def _ended_original(**changes):
    return {
        "status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "upstream_outcome": "unknown",
        "_attempt_finished_at": 1000.0, "_attempt_reason": "ORIGINAL_RESULT_NO_FINAL",
        "_submission_started": True, "_turn_reserved": False,
        "provider_binding_id": "binding", "provider_account_identity": "account",
        "conversation_id": "original-chat", "request_message_id": "original-message",
        "request_parent_message_id": "original-parent",
        "_product_work": {"product_ref": "original-product", "step_ref": "procurement"},
        **changes,
    }


@pytest.mark.parametrize("status,code", [
    ("unknown", "CONVERSATION_OUTCOME_UNKNOWN"), ("failed", "RESULT_UNRECOVERABLE"),
])
def test_private_original_read_stop_reports_the_exact_ended_request_without_advancing_it(result_api, status, code):
    owner = result_api.admin_item["id"]
    receipt = _put_text(result_api.text, owner, "original", **_ended_original(status=status, error_code=code))
    result_api.text.recovery_reader = Mock(side_effect=AssertionError("result GET must not perform recovery"))
    for _ in range(2):
        reply = result_api.client.get("/api/task-results/text/original", headers=result_api.headers(result_api.admin))
        assert reply.status_code == 200
        result = reply.json()
        assert result["status"] == "unknown" and not result["result_ready"] and result["result"] is None
        assert result["receipt"]["status"] == status
        assert result["original_read_stop_reason"] == "ORIGINAL_RESULT_NO_FINAL"
        assert result["receipt"] == TextTaskService._public(receipt)
    assert result_api.client.get("/api/task-results/text/original", headers=result_api.headers()).status_code == 404
    _put_text(result_api.text, result_api.owner_a["id"], "ordinary", **_ended_original())
    public = result_api.client.get("/api/task-results/text/ordinary", headers=result_api.headers())
    assert public.status_code == 200 and "original_read_stop_reason" not in public.json()
    with result_api.text.store.connect() as db:
        assert result_api.text.store.read_receipt(db, "text", owner, "original") == receipt
    result_api.text.recovery_reader.assert_not_called()
    result_api.text.runner.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"_attempt_reason": "ORIGINAL_RESULT_INCOMPLETE"}, {"_attempt_reason": "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"},
    {"_attempt_finished_at": None}, {"_attempt_finished_at": True}, {"_attempt_finished_at": -1},
    {"status": "running"}, {"upstream_outcome": "not_sent"}, {"_submission_started": False},
    {"request_message_id": ""}, {"request_parent_message_id": None}, {"conversation_id": " "},
    {"provider_account_identity": ""}, {"_product_work": None}, {"_route": "other"},
    {"_completion": {"state": "needs_attention"}}, {"_completion_of": "other"},
    {"_send_hold": True}, {"_recovery_paused": True}, {"_recovery_suppressed": True},
    {"_executing": True}, {"_turn_reserved": True}, {"recovery_claim_id": "busy"},
    {"recovery_next_at": 9999999999}, {"recovery_next_at": "tomorrow"},
    {"supersedes_request_id": "earlier"}, {"retry_unsent_request_id": "other"},
    {"_forward_protocol": "other"}, {"_upstream_terminal": True}, {"content": "already answered"},
    {"result": {"content": "answer"}}, {"data": ["already answered"]},
    {"_attempt_reason": None, "original_read_stop_reason": "ORIGINAL_RESULT_NO_FINAL"},
    {"_supersedes_request_id": "parent"}, {"_retry_unsent_of": "parent"},
    {"_superseded_by_request_id": "successor"}, {"_completed_successor_evidence": {"request_id": "successor"}},
    {"_text_account_handoff": {"request_id": "old"}}, {"_text_account_successor": {"request_id": "other"}},
    {"_supersedes_no_final": True}, {"_supersedes_incomplete": True},
    {"_terminal_empty_correction_of": "parent"}, {"_same_session_retry_of": "parent"},
    {"_derived_input": {"source": "different"}}, {"manual_result": {"source": "manual_followup"}},
    {"_codex_origin_request_id": "other"}, {"_missing_successor_resume": {"request_id": "other"}},
])
def test_private_original_read_stop_excludes_active_held_different_and_unproven_receipts(result_api, changes):
    _put_text(result_api.text, result_api.admin_item["id"], "unproved", **_ended_original(**changes))
    response = result_api.client.get("/api/task-results/text/unproved", headers=result_api.headers(result_api.admin))
    assert response.status_code == 200 and "original_read_stop_reason" not in response.json()


def test_task_result_private_admin_bound_receipts_match_snapshot(result_api):
    owner = result_api.admin_item["id"]
    _put_text(
        result_api.text, owner, "admin-bound", status="succeeded", content="answer",
        provider_binding_id="binding", provider_account_identity="account",
        client_conversation_id="client", conversation_id="conversation", parent_message_id="parent",
    )
    snapshot = result_api.text.read_snapshot(owner, "admin-bound")
    response = result_api.client.get(
        "/api/task-results/text/admin-bound", headers={"Authorization": "Bearer " + result_api.admin},
    )
    assert response.status_code == 200
    assert response.json()["receipt"] == snapshot
    for field in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id"):
        assert response.json()["receipt"][field]

    _put_image(
        result_api.images, owner, "admin-image-bound", status="success", data=[{"url": "https://example.test/image"}],
        conversation_id="image-conversation", parent_message_id="image-parent",
    )
    image = result_api.client.get(
        "/api/task-results/image/admin-image-bound", headers={"Authorization": "Bearer " + result_api.admin},
    )
    assert image.status_code == 200
    assert image.json()["receipt"]["image_session_id"] == "image-conversation"
    assert image.json()["receipt"]["image_session_parent_id"] == "image-parent"
    external_admin = result_api.client.get(
        "/api/task-results/text/admin-bound",
        headers={"Authorization": "Bearer " + result_api.admin, "X-Workbench-Image-Client": "1"},
    )
    assert external_admin.status_code == 403


def test_retired_image_projection_is_private_and_keeps_original_status(result_api, monkeypatch):
    import services.retired_image_handoff as retired
    admin_owner = result_api.admin_item["id"]
    marker = {"protocol": "image-retired-account-v1", "attempt_id": "child"}
    _put_image(result_api.images, admin_owner, "original", _retired_image_reservation=marker)
    _put_image(result_api.images, result_api.owner_a["id"], "user-original", _retired_image_reservation=marker)
    projection = {"protocol": "image-retired-account-v1", "original_id": "original", "attempt_id": "child",
                  "status": "succeeded", "result_ready": True}
    reader = Mock(return_value=projection)
    monkeypatch.setattr(retired, "read_projection", reader)
    response = result_api.client.get("/api/task-results/image/original", headers=result_api.headers(result_api.admin))
    assert response.status_code == 200
    assert response.json()["status"] == "queued" and response.json()["result_ready"] is False
    assert response.json()["retired_image_successor"] == projection
    assert reader.call_count == 1
    user = result_api.client.get("/api/task-results/image/user-original", headers=result_api.headers())
    assert user.status_code == 200 and "retired_image_successor" not in user.json()
    assert reader.call_count == 1


def test_task_result_is_read_only_and_survives_restart(result_api, monkeypatch):
    original = _put_text(
        result_api.text, result_api.owner_a["id"], "restartable", status="succeeded", content="saved answer",
        provider_binding_id="private-binding", provider_account_identity="private-account",
    )
    with result_api.text.store.connect() as db:
        before = copy.deepcopy(result_api.text.store.read_receipt(db, "text", result_api.owner_a["id"], "restartable"))
    image_original = _put_image(
        result_api.images, result_api.owner_a["id"], "image-readonly", status="success", data=[{"b64_json": "aGVsbG8="}],
    )
    with result_api.text.store.connect() as db:
        image_before = copy.deepcopy(result_api.text.store.read_receipt(db, "image", result_api.owner_a["id"], "image-readonly"))
    result_api.text.read = Mock(side_effect=AssertionError("legacy read must not run"))
    result_api.text.recovery_reader = Mock(side_effect=AssertionError("recovery must not run"))
    result_api.images.list_tasks = Mock(side_effect=AssertionError("image list must not run"))
    response = result_api.client.get("/api/task-results/text/restartable", headers=result_api.headers())
    assert response.status_code == 200 and response.json()["result"] == {"content": "saved answer"}
    image = result_api.client.get("/api/task-results/image/image-readonly", headers=result_api.headers())
    assert image.status_code == 200 and image.json()["result_ready"] is True
    with result_api.text.store.connect() as db:
        assert result_api.text.store.read_receipt(db, "text", result_api.owner_a["id"], "restartable") == before == original
        assert result_api.text.store.read_receipt(db, "image", result_api.owner_a["id"], "image-readonly") == image_before == image_original
    result_api.text.read.assert_not_called()
    result_api.text.recovery_reader.assert_not_called()
    result_api.images.list_tasks.assert_not_called()
    result_api.text.runner.assert_not_called()
    result_api.images.generation_handler.assert_not_called()
    result_api.images.edit_handler.assert_not_called()

    restarted = TextTaskService(result_api.text.path, runner=result_api.text.runner)
    monkeypatch.setattr(task_results, "text_task_service", restarted)
    after_restart = result_api.client.get("/api/task-results/text/restartable", headers=result_api.headers())
    assert after_restart.status_code == 200 and after_restart.json()["result"] == {"content": "saved answer"}
    restarted.runner.assert_not_called()


def test_task_result_supports_company_owner_and_external_image_projection(result_api):
    owner = company_identity("company", "employee", CONNECTOR)["id"]
    _put_text(result_api.text, owner, "company-text", status="succeeded", content="company answer")
    _put_image(result_api.images, owner, "company-image", status="success", data=[{"b64_json": "aGVsbG8="}])

    text = result_api.client.get(PREFIX + "/api/task-results/text/company-text", headers=result_api.company_headers())
    assert text.status_code == 200 and text.json()["result"] == {"content": "company answer"}
    image = result_api.client.get(PREFIX + "/api/task-results/image/company-image", headers=result_api.company_headers())
    assert image.status_code == 200 and image.json()["result"] == {"data": [
        {"url": "/api/v1/content/company-ai/api/image-tasks/company-image/images/0"},
    ]}
    assert image.headers["Cache-Control"] == "private, no-store"
    assert result_api.client.get(
        PREFIX + "/api/task-results/text/company-text", headers=result_api.company_headers(user="other"),
    ).status_code == 404


@pytest.mark.parametrize("data,available", [
    ([], False), ([{}], False), ([{"url": "https://["}], False),
    ([{"b64_json": "YR=="}], False), ([{"b64_json": "YQ==="}], False),
    ([{"b64_json": "%%%", "url": "/images/stored.png"}], False),
    ([{"b64_json": "YQ==", "url": "/images/missing.png"}], True),
    ([{"b64_json": "%%%"}], False), ([{"url": "/images/missing.png"}], False),
    ([{"b64_json": "YQ=="}, {"url": "/images/missing.png"}], False),
    ([{"b64_json": "YQ=="}], True), ([{"url": "/images/stored.png"}], True),
])
def test_notification_and_result_share_complete_image_evidence(result_api, monkeypatch, data, available):
    api = result_api
    monkeypatch.setattr(external_images.image_storage_service, "exists", lambda path: path == "stored.png")
    original = _put_image(api.images, api.owner_a["id"], "same-id", status="success", data=data)
    notification = api.client.get("/api/image-tasks/same-id/events", headers=api.headers())
    result = api.client.get("/api/task-results/image/same-id", headers=api.headers())
    assert (notification.status_code, result.status_code) == (200, 200)
    state = json.loads(next(line[6:] for line in notification.text.splitlines() if line.startswith("data: ")))
    body = result.json()
    assert state["result_ready"] == body["result_ready"] == available
    assert state["result_count"] == (len(data) if available else 0)
    assert state["result_stage"] == body["receipt"]["result_stage"] == (
        "result_ready" if available else "needs_attention")
    assert ("event: result_ready" in notification.text) == available
    assert ("event: needs_attention" in notification.text) != available
    assert (body["result"] is not None) == available
    assert "private-" not in notification.text and "stored.png" not in notification.text
    with api.images.store.connect() as db:
        assert api.images.store.read_receipt(db, "image", api.owner_a["id"], "same-id") == original


def test_late_local_asset_becomes_ready_on_original_without_generation(result_api, tmp_path, monkeypatch):
    from services import image_storage_service as storage
    api = result_api
    path = tmp_path / "late.png"
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    _put_image(api.images, api.owner_a["id"], "late", status="success", data=[{"url": "/images/late.png"}])
    for content in (None, b"", b"late-bytes"):
        expected = bool(content)
        if content is not None:
            path.write_bytes(content)
        stream = api.client.get("/api/image-tasks/late/events", headers=api.headers())
        body = api.client.get("/api/task-results/image/late", headers=api.headers()).json()
        assert ("event: result_ready" in stream.text) == body["result_ready"] == expected
        assert body["status"] == "succeeded"
    assert external_images.task_image_bytes(body["receipt"], 0) == b"late-bytes"


@pytest.mark.parametrize("mode", ["late", "large_and_webdav"])
def test_workbench_consumes_late_original_without_replaying(result_api, tmp_path, monkeypatch, mode):
    """Optional two-checkout integration. Only SQLite fixtures and loopback HTTP."""
    import base64
    import hashlib
    import io
    import os
    import socket
    import subprocess
    import threading
    import time

    import uvicorn
    from PIL import Image

    checkout = os.environ.get("WORKBENCH_CHECKOUT")
    if not checkout:
        pytest.skip("requires a locally built Workbench checkout")
    api, task_id = result_api, "direct-listing:fixture:late"
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (31, 102, 237)).save(buffer, format="PNG")
    image = buffer.getvalue()
    extra = []
    if mode == "large_and_webdav":
        from services import image_storage_service as storage
        # A single original is bigger than a metadata GET once encoded.
        small = image
        buffer = io.BytesIO()
        Image.new("RGB", (2048, 2180), (10, 25, 45)).save(buffer, format="PNG", compress_level=0)
        image = buffer.getvalue()
        assert len(base64.b64encode(image)) > 16 * 1024 * 1024
        service = storage.image_storage_service
        monkeypatch.setattr(service, "index_file", tmp_path / "index.json")
        monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
        (tmp_path / "remote.png").write_bytes(b"")
        service._save_index({"remote.png": {"webdav": True, "size": len(small)}})
        remote = Mock()
        remote.get.return_value = small
        monkeypatch.setattr(storage, "WebDAVClient", Mock(return_value=remote))
        extra = [hashlib.sha256(small).hexdigest()]
    server = uvicorn.Server(uvicorn.Config(api.client.app, lifespan="off", access_log=False, log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            until = time.monotonic() + 5
            while not server.started and thread.is_alive() and time.monotonic() < until:
                time.sleep(0.01)
            assert server.started
            for arrived in ((False, True) if mode == "late" else (True,)):
                data = [{"url": "/images/no-longer-present.png"}]
                if arrived:
                    data[0]["b64_json"] = base64.b64encode(image).decode("ascii")
                    if extra:
                        data.append({"url": "/images/remote.png"})
                original = _put_image(api.images, api.admin_item["id"], task_id, status="success",
                                      binding_status="bound", conversation_id="session", parent_message_id="parent",
                                      data=data)
                payload = {"baseUrl": base_url, "authorization": "Bearer " + api.admin, "taskId": task_id,
                           "sha256": hashlib.sha256(image).hexdigest() if arrived else None, "extraHashes": extra}
                completed = subprocess.run(
                    ["node", "test/support/direct-listing-pool-readback.mjs"], cwd=checkout,
                    input=json.dumps(payload), text=True, capture_output=True, timeout=15, check=False,
                    env={"PATH": os.environ["PATH"], "NODE_ENV": "test"},
                )
                assert completed.returncode == 0, completed.stderr.replace(api.admin, "[redacted]")[:1800]
                if extra:
                    remote.get.assert_called_once_with("remote.png")
                with api.images.store.connect() as db:
                    assert api.images.store.read_receipt(db, "image", api.admin_item["id"], task_id) == original
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_list_uses_one_storage_snapshot_and_rechecks_next_time(tmp_path, monkeypatch):
    from services import image_storage_service as storage

    service = storage.image_storage_service
    monkeypatch.setattr(service, "index_file", tmp_path / "image_index.json")
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    monkeypatch.setattr(storage, "WebDAVClient", Mock(side_effect=AssertionError("no remote probe")))
    items = {f"result-{n}.png": {"webdav": True, "size": 27} for n in range(500)}
    service._save_index(items)
    read = Mock(wraps=service._load_index)
    monkeypatch.setattr(service, "_load_index", read)
    tasks = [{"id": str(n), "status": "success", "data": [{"url": f"/images/result-{n}.png"}]} for n in range(100)]
    result = ImageTaskService._public_list_snapshot([], tasks)
    assert all(row["result_stage"] == "result_ready" for row in result["items"])
    assert read.call_count == 1
    items.pop("result-0.png")
    service._save_index(items)
    result = ImageTaskService._public_list_snapshot(["0", "1"], tasks[:2])
    assert [row["result_stage"] for row in result["items"]] == ["needs_attention", "result_ready"]
    assert read.call_count == 2


def test_local_result_reads_share_only_the_current_replica_index(tmp_path, monkeypatch):
    from services import image_storage_service as storage

    path = tmp_path / "index.json"
    service = storage.ImageStorageService(path)
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    service._save_index({"one.png": {"size": 4, "local": True}})
    local = tmp_path / "one.png"
    local.write_bytes(b"full")
    read = Mock(wraps=service._load_index)
    monkeypatch.setattr(service, "_load_index", read)
    for _ in range(100):
        assert service.exists("one.png") and service.has_local("one.png")
    assert read.call_count == 1
    # Check file changes on every lookup, including unchanged index revisions.
    local.write_bytes(b"partia")
    assert not service.exists("one.png")
    storage.ImageStorageService(path)._save_index({"one.png": {"size": 6, "local": True}})
    assert service.exists("one.png") and service.get_bytes("one.png") == b"partia"
    assert read.call_count == 2
    local.unlink()
    assert not service.exists("one.png")
    # No index entry exists for some legacy files.
    path.unlink()
    local.write_bytes(b"legacy")
    assert service.has_local("one.png") and service.get_bytes("one.png") == b"legacy"


def test_empty_and_incomplete_remote_storage_never_yield_success_bytes(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from services import image_storage_service as storage
    from services.image_result import saved_images_available

    service = storage.image_storage_service
    monkeypatch.setattr(service, "index_file", tmp_path / "image_index.json")
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    remote = Mock()
    monkeypatch.setattr(storage, "WebDAVClient", Mock(return_value=remote))
    task = {"status": "success", "data": [{"url": "/images/remote.png"}]}
    service._save_index({"remote.png": {"webdav": True, "size": 0}})
    assert not saved_images_available(task)
    remote.get.assert_not_called()
    service._save_index({"remote.png": {"webdav": True, "size": 8}})
    assert saved_images_available(task)
    remote.get.assert_not_called()
    for content in (b"", b"part"):
        remote.get.return_value = content
        with pytest.raises(HTTPException) as caught:
            external_images.task_image_bytes(task, 0)
        assert caught.value.status_code == 502
    remote.get.return_value = b"complete"
    assert external_images.task_image_bytes(task, 0) == b"complete"
    (tmp_path / "remote.png").write_bytes(b"")
    from services import image_service
    monkeypatch.setattr(image_service, "_safe_image_path", lambda _: tmp_path / "remote.png")
    assert not service.has_local("remote.png")
    assert image_service.get_image_response("remote.png").body == b"complete"
    assert image_service.get_image_download_response("remote.png").body == b"complete"
    assert saved_images_available(task)
    assert external_images.task_image_bytes(task, 0) == b"complete"


def test_truncated_local_copy_cannot_override_indexed_length_or_a_complete_replica(result_api, tmp_path, monkeypatch):
    from fastapi import HTTPException
    from services import image_storage_service as storage
    from services import image_service

    service = storage.image_storage_service
    monkeypatch.setattr(service, "index_file", tmp_path / "image_index.json")
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    monkeypatch.setattr(image_service, "_safe_image_path", lambda rel: tmp_path / rel)
    path = tmp_path / "copy.png"
    path.write_bytes(b"part")
    remote = Mock()
    remote.get.return_value = b"complete"
    monkeypatch.setattr(storage, "WebDAVClient", Mock(return_value=remote))
    _put_image(result_api.images, result_api.owner_a["id"], "partial", status="success", data=[{"url": "/images/copy.png"}])

    def read(expected):
        stream = result_api.client.get("/api/image-tasks/partial/events", headers=result_api.headers())
        body = result_api.client.get("/api/task-results/image/partial", headers=result_api.headers()).json()
        assert ("event: result_ready" in stream.text) == body["result_ready"] == expected
        return body["receipt"]

    service._save_index({"copy.png": {"local": True, "size": "8"}})
    task = read(False)
    assert not service.has_local("copy.png")
    with pytest.raises(HTTPException):
        external_images.task_image_bytes(task, 0)
    service._save_index({"copy.png": {"local": True, "webdav": True, "size": 8}})
    task = read(True)
    remote.get.assert_not_called()
    assert external_images.task_image_bytes(task, 0) == b"complete"
    assert image_service.get_image_response("copy.png").body == b"complete"
    path.write_bytes(b"complete")
    remote.get.reset_mock()
    assert external_images.task_image_bytes(read(True), 0) == b"complete"
    remote.get.assert_not_called()


def test_notifying_large_original_does_not_decode_the_whole_file(monkeypatch):
    import base64
    from services.image_result import saved_images_available

    data = base64.b64encode(b"abc" * 100_000 + b"a").decode("ascii")
    decode = Mock(wraps=base64.b64decode)
    monkeypatch.setattr(base64, "b64decode", decode)
    task = {"status": "success", "data": [{"b64_json": data}]}
    assert saved_images_available(task)
    assert all(len(call.args[0]) <= 4 for call in decode.call_args_list)
    for corrupted in [data[:-4] + "YR==", data[:-9] + "!" + data[-8:], data[1:], "==", "abcd===="]:
        assert not saved_images_available({"status": "success", "data": [{"b64_json": corrupted}]})

def test_compact_image_result_keeps_default_body_and_requires_the_original_owner(result_api):
    api = result_api
    task_id = "fixture:saved:1"
    data = [{"b64_json": "YQ=="}, {"b64_json": "Yg=="}]
    _put_image(api.images, api.owner_a["id"], task_id, status="success", data=data)
    path = "/api/task-results/image/" + task_id
    original = api.client.get(path, headers=api.headers()).json()
    assert original["result"]["data"] == data
    preference = {"x-workbench-image-result": "task-links"}
    compact = api.client.get(path, headers={**api.headers(), **preference})
    assert compact.status_code == 200
    body = compact.json()
    assert body["result_ready"] is True
    links = [{"url": f"/api/image-tasks/fixture%3Asaved%3A1/images/{i}"} for i in range(2)]
    assert body["result"]["data"] == body["receipt"]["data"] == links
    assert "b64_json" not in compact.text
    for item, content in zip(links, (b"a", b"b")):
        assert api.client.get(item["url"], headers=api.headers()).content == content
        assert api.client.get(item["url"], headers=api.headers(api.key_b)).status_code == 404
    assert api.client.get(path, headers={**api.headers(api.key_b), **preference}).status_code == 404
    assert api.client.get(path, headers=api.headers()).json() == original

@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("error", [OSError, FileNotFoundError])
def test_one_index_read_failure_never_caches_missing_or_approves_partial_bytes(tmp_path, monkeypatch, local, error):
    from pathlib import Path
    from services import image_storage_service as storage
    from services.image_result import saved_images_available

    path = tmp_path / "image_index.json"
    service = storage.ImageStorageService(path)
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    remote = Mock()
    remote.get.return_value = b"complete"
    monkeypatch.setattr(storage, "WebDAVClient", Mock(return_value=remote))
    service._save_index({"one.png": {"size": 8, "webdav": True}})
    if local:
        (tmp_path / "one.png").write_bytes(b"part")
    task = {"status": "success", "data": [{"url": "/images/one.png"}]}
    read = Path.read_text
    calls = 0

    def read_once_unavailable(file, *args, **kwargs):
        nonlocal calls
        if file == path:
            calls += 1
            if calls == 1:
                raise error("temporarily unavailable")
        return read(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_once_unavailable)
    read_page = service.snapshot_reader()
    assert not saved_images_available(task, exists=read_page)
    assert not saved_images_available(task, exists=read_page)
    assert calls == 1
    assert saved_images_available(task, exists=service.snapshot_reader())
    assert not service.has_local("one.png")
    assert service.get_bytes("one.png") == b"complete"
    assert calls == 2
    remote.get.assert_called_once()


@pytest.mark.parametrize("invalid", ["{", "[]", '{"items": []}', '{"items":{"one.png":"unreadable"}}'])
def test_invalid_image_index_never_downgrades_to_unindexed_local_files(tmp_path, monkeypatch, invalid):
    from fastapi import HTTPException
    from services import image_storage_service as storage
    from services.image_result import saved_images_available

    path = tmp_path / "image_index.json"
    service = storage.ImageStorageService(path)
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    (tmp_path / "one.png").write_bytes(b"part")
    path.write_text(invalid)
    task = {"status": "success", "data": [{"url": "/images/one.png"}]}
    assert not saved_images_available(task, exists=service.snapshot_reader())
    with pytest.raises(HTTPException) as caught:
        service.get_bytes("one.png")
    assert caught.value.status_code == 503
    with pytest.raises(HTTPException):
        service._load_clean_index()
    assert path.read_text() == invalid
    service._save_index({"one.png": {"size": 4, "local": True}})
    assert service.get_bytes("one.png") == b"part"


def test_invalid_replica_does_not_block_a_different_image_or_destroy_the_old_record(tmp_path, monkeypatch):
    from services import image_storage_service as storage
    from services.image_result import saved_images_available

    path = tmp_path / "image_index.json"
    service = storage.ImageStorageService(path)
    monkeypatch.setattr(storage, "_local_image_path", lambda rel: tmp_path / rel)
    monkeypatch.setattr(service, "mode", lambda: "local")
    monkeypatch.setattr(service, "make_relative_path", lambda _: "new.png")
    monkeypatch.setattr(service, "_public_url", lambda rel, base: "/images/" + rel)
    monkeypatch.setattr(storage.config, "cleanup_old_images", lambda: None)
    (tmp_path / "old.png").write_bytes(b"ok")
    path.write_text('{"items":{"one.png":"unreadable","old.png":{"size":2}}}')
    read = service.snapshot_reader()
    assert not saved_images_available({"data": [{"url": "/images/one.png"}]}, exists=read)
    assert service.get_bytes("old.png") == b"ok"
    assert read("old.png")
    service.save(b"new")
    assert service.get_bytes("new.png") == b"new"
    assert service._load_index()["one.png"] == "unreadable"
