"""One saved text result may start a new-account image step, once."""
import base64
from datetime import datetime, timezone
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import image_tasks as image_routes
from services.image_thread import ImageThreadError
from services.image_task_service import ImageTaskService
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService
from services.request_context import AdmissionLost, current_request
from test.test_image_tasks_api import PNG_BYTES
from test.test_text_account_handoff import h


@pytest.fixture
def image_handoff(h, monkeypatch, tmp_path):
    text, store, target, digest, context = h
    accounts = text.admission.accounts
    accounts.update_account("new-token", {
        "limits_progress": [{"feature_name": "image_gen", "remaining": 2}],
        "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
        "capacity_read_failed_at": None, "capacity_used_since_observation": False,
    }, quiet=True)
    monkeypatch.setattr("services.account_service.account_service", accounts)
    monkeypatch.setattr(accounts, "image_account_capacity", lambda account, model: 2)
    monkeypatch.setattr(model_catalog_service, "prepared_bound_model_route_at_send",
                        lambda identity, model: {"model": model} if identity == "new-account" else None)
    sent = []

    def handler(body):
        current_request.get().before_send()
        sent.append(body["provider_account_identity"])
        current_request.get().terminal(True)
        return {"created": 1, "data": [{"b64_json": "aW1hZ2U="}],
                "_provider_binding_id": body["provider_binding_id"],
                "_provider_account_identity": body["provider_account_identity"],
                "_conversation_id": "new-image-chat", "_parent_message_id": "new-image-answer"}

    images = ImageTaskService(tmp_path / "images.json", store=store,
                              admission=text.admission, edit_handler=handler)
    text.admission.register("image", lambda ctx, body: images._run_task(
        ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"],
        body["identity"], body["payload"]["model"]))
    return images, text, store, target, digest, context, sent


def submit(fixture, *, task_id="image-child", overrides=None):
    images, _text, _store, target, digest, context, _sent = fixture
    marker = {"original_text_request_id": "first", "original_input_hash": digest,
              "original_result_sha256": context["result_sha256"],
              "target_account_ref": target, "context_refs": [context], "image_task_ids": []}
    fields = {"client_task_id": task_id, "prompt": "frozen next image", "model": "gpt-image-2",
              "size": "1024x1536", "account_ref": target,
              "images": [(b"source-image", "image/png", "source.png")],
              "upstream_model": "fixture-model",
              "product_work": {"product_ref": "one-product",
                               "step_ref": "direct-listing.content.image:" + task_id},
              "image_account_handoff_v1": marker}
    fields.update(overrides or {})
    return images.submit_edit({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                              **fields)


def image_row(fixture, task_id="image-child"):
    with fixture[2].connect() as db:
        return fixture[2].read_receipt(db, "image", "owner", task_id)


def test_registration_get_receipt_lost_ack_and_single_child(image_handoff):
    image, text, store, target, _digest, _context, sent = image_handoff
    # A queued receipt reports live elapsed time, rounded to tenths. Compare
    # complete replies at a fixed time, then check a later read independently.
    with patch("services.image_task_service.time", wraps=time) as clock:
        now = time.time()
        clock.time.return_value = now
        first = submit(image_handoff)
        again = submit(image_handoff)
        assert first == again
        assert first["elapsed_secs"] == 0.0
        assert image.list_tasks({"id": "owner"}, ["image-child"])["items"][0] == first
        clock.time.return_value = now + 0.2
        assert image.list_tasks({"id": "owner"}, ["image-child"])["items"][0] == {**first, "elapsed_secs": 0.2}
    assert first["status"] == "queued"
    assert first["account_ref"] == target
    assert first["provider_binding_id"] == "new-binding"
    assert first["provider_account_identity"] == "new-account"
    assert first["binding_status"] == "bound"
    assert first["client_conversation_id"].startswith("image-account-handoff:")
    assert first["image_account_handoff_v1"]["original_text_request_id"] == "first"
    assert image.list_tasks({"id": "foreign"}, ["image-child"]) == {
        "items": [], "missing_ids": ["image-child"]}
    with pytest.raises(ImageThreadError):
        submit(image_handoff, task_id="different")
    assert image_row(image_handoff)["_product_work_key"]
    assert sent == []
    claim = text.admission.claim_next()
    assert claim is not None and claim.request_id == "image-child"
    text.admission.execute(claim)
    assert sent == ["new-account"], {k: v for k, v in image_row(image_handoff).items()
                                     if "error" in k or "failure" in k or k in {"status", "_failure_details"}}
    assert image_row(image_handoff)["status"] == "success"
    product = ProductWorkService(text, image, clock=text.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    view = product.get(identity, "one-product")
    assert view["blocked_reasons"] == [], (view["blocked_reasons"], {
        k: v for k, v in image_row(image_handoff).items() if k in {
            "status", "upstream_outcome", "upstream_unfinished", "_executing", "_turn_reserved",
            "_claim_id", "_upstream_terminal", "conversation_id", "parent_message_id"}})
    assert product.close(identity, "one-product", expected_version=view["version"])["archive"]["total"] == 2


@pytest.mark.parametrize("reason", ["listed", "catalog_unavailable", "paid_account_required"])
def test_original_eligible_unknown_or_unapproved_blocks_before_child(image_handoff, monkeypatch, reason):
    images, _text, store, _target, _digest, _context, sent = image_handoff
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: (reason, 1000.0, None)
                        if identity == "old-account" else ("listed", 1000.0, None))
    if reason == "paid_account_required":
        monkeypatch.setattr(image_handoff[1].admission.accounts, "inspect_bound_text_model_account",
                            lambda *_a: "paid_account_required")
        monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                            lambda identity, model: ("listed", 1000.0, None))
    with pytest.raises(ImageThreadError):
        submit(image_handoff)
    assert image_row(image_handoff) is None and sent == []


@pytest.mark.parametrize("current_reason", ["listed", "catalog_unavailable"])
def test_send_guard_rechecks_original_and_target_without_send(image_handoff, monkeypatch, current_reason):
    image, text, store, target, digest, context, sent = image_handoff
    submit(image_handoff)
    claim = text.admission.claim_next()
    assert claim is not None and claim.request_id == "image-child"
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: (current_reason if identity == "old-account" else "listed",
                                                 1000.0, None))
    with pytest.raises(AdmissionLost):
        claim.before_send()
    assert sent == [] and not image_row(image_handoff)["_submission_started"]


def test_send_guard_rechecks_target_capability_without_send(image_handoff, monkeypatch):
    image, text, store, target, digest, context, sent = image_handoff
    submit(image_handoff)
    claim = text.admission.claim_next()
    assert claim is not None and claim.request_id == "image-child"
    monkeypatch.setattr(model_catalog_service, "prepared_bound_model_route_at_send",
                        lambda identity, model: None)
    with pytest.raises(AdmissionLost):
        claim.before_send()
    assert sent == [] and not image_row(image_handoff)["_submission_started"]


def test_send_guard_rechecks_target_image_capacity_without_send(image_handoff, monkeypatch):
    image, text, store, target, digest, context, sent = image_handoff
    submit(image_handoff)
    claim = text.admission.claim_next()
    assert claim is not None and claim.request_id == "image-child"
    monkeypatch.setattr(text.admission.accounts, "image_account_capacity", lambda *_a: 0)
    with pytest.raises(AdmissionLost):
        claim.before_send()
    assert sent == [] and not image_row(image_handoff)["_submission_started"]


def test_caller_cannot_supply_old_physical_binding(image_handoff):
    image, text, store, target, digest, context, sent = image_handoff
    with pytest.raises(ImageThreadError):
        submit(image_handoff, overrides={"provider_binding_id": "old-binding"})
    with pytest.raises(ImageThreadError):
        submit(image_handoff, overrides={"client_conversation_id": "old-client"})
    assert image_row(image_handoff) is None and sent == []


def test_registration_requires_current_target_image_capacity(image_handoff, monkeypatch):
    image, text, store, target, digest, context, sent = image_handoff
    monkeypatch.setattr(text.admission.accounts, "image_account_capacity", lambda *_a: 0)
    with pytest.raises(ImageThreadError):
        submit(image_handoff)
    assert image_row(image_handoff) is None and sent == []


def test_registration_uses_only_local_account_and_model_evidence(image_handoff, monkeypatch):
    image, text, store, target, digest, context, sent = image_handoff
    def unexpected(*_a, **_k):
        raise AssertionError("registration must not refresh or send")
    monkeypatch.setattr(text.admission.accounts, "refresh_pool_account", unexpected)
    monkeypatch.setattr(text.admission.accounts, "refresh_image_capability", unexpected)
    monkeypatch.setattr(text.admission.accounts, "fetch_remote_info", unexpected)
    assert submit(image_handoff)["status"] == "queued"
    assert sent == []


def test_hash_context_unknown_and_foreign_owner_rejected(image_handoff):
    image, text, store, target, digest, context, sent = image_handoff
    with pytest.raises(ImageThreadError):
        submit(image_handoff, overrides={"image_account_handoff_v1": {
            "original_text_request_id": "first", "original_input_hash": digest,
            "original_result_sha256": "0" * 64, "target_account_ref": target,
            "context_refs": [context], "image_task_ids": []}})
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.update(status="unknown", upstream_outcome="unknown")
        store.write_receipt(db, "text", "owner", "first", old)
    with pytest.raises(ImageThreadError):
        submit(image_handoff)
    assert image_row(image_handoff) is None and sent == []


@pytest.mark.parametrize("transport", ["json", "multipart"])
def test_trusted_http_contract_and_external_marker_privacy(image_handoff, monkeypatch, transport):
    image, _text, _store, target, digest, context, sent = image_handoff
    caller = {"id": "owner", "role": "admin"}
    monkeypatch.setattr(image_routes, "image_task_service", image)
    monkeypatch.setattr(image_routes, "require_identity", lambda *_a, **_k: caller)
    monkeypatch.setattr(image_routes, "trusted_source", lambda *_a: "internal:listing")
    monkeypatch.setattr(image_routes, "product_identity", lambda *_a: caller)
    monkeypatch.setattr(image_routes, "require_image_policy", lambda *_a: None)
    monkeypatch.setattr(image_routes, "filter_or_log", AsyncMock())
    app = FastAPI()
    app.include_router(image_routes.create_router())
    marker = {"original_text_request_id": "first", "original_input_hash": digest,
              "original_result_sha256": context["result_sha256"],
              "target_account_ref": target, "context_refs": [context], "image_task_ids": []}
    body = {"client_task_id": "image-child", "prompt": "frozen next image",
            "model": "gpt-image-2", "n": 1, "size": "1024x1536",
            "account_ref": target, "upstream_model": "fixture-model",
            "product_work": {"product_ref": "one-product",
                             "step_ref": "direct-listing.content.image:image-child"},
            "image_account_handoff_v1": marker,
            "images": [{"image_url": "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()}]}
    with TestClient(app) as client:
        if transport == "json":
            posted = client.post("/api/image-tasks/edits", json=body,
                                 headers={"x-workbench-consumer": "listing"})
        else:
            fields = {key: json.dumps(value) if key in {"product_work", "image_account_handoff_v1"}
                      else str(value) for key, value in body.items() if key != "images"}
            posted = client.post("/api/image-tasks/edits", data=fields,
                                 files={"image": ("source.png", PNG_BYTES, "image/png")},
                                 headers={"x-workbench-consumer": "listing"})
        assert posted.status_code == 200, posted.text
        listed = client.get("/api/image-tasks?ids=image-child",
                            headers={"x-workbench-consumer": "listing"}).json()["items"][0]
        assert listed["provider_binding_id"] == "new-binding"
        assert listed["provider_account_identity"] == "new-account"
        assert listed["binding_status"] == "bound"
        assert listed["client_conversation_id"].startswith("image-account-handoff:")
        assert listed["image_account_handoff_v1"]["context_refs"] == [context]
        external = client.get("/api/image-tasks?ids=image-child",
                              headers={"x-workbench-image-client": "1"}).json()["items"][0]
        assert "image_account_handoff_v1" not in external
        assert "provider_binding_id" not in external
        ordinary = client.get("/api/image-tasks?ids=image-child").json()["items"][0]
        assert "image_account_handoff_v1" not in ordinary
        assert client.post("/api/image-tasks/edits", json={**body, "client_task_id": "foreign",
            "product_work": {**body["product_work"], "step_ref": "direct-listing.content.image:foreign"}},
            headers={"x-workbench-image-client": "1"}).status_code == 404
        caller["id"] = "foreign"
        assert client.get("/api/image-tasks?ids=image-child",
                          headers={"x-workbench-consumer": "listing"}).json()["missing_ids"] == ["image-child"]
    assert sent == []
