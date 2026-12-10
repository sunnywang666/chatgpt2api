"""A terminal, registered listing successor cannot revive its missing-node root."""
import json
from datetime import datetime, timezone

import pytest

from services.image_task_service import ImageTaskService
from services.conversation_binding_service import ConversationBindingError
from services.pool_admission import rejected_listing_successor_releases_order
from services.request_context import AdmissionLost
from services.text_task_service import TextTaskService
from test.test_pool_admission import Clock, build


@pytest.fixture
def chain(tmp_path):
    (tmp_path / "accounts.json").write_text(json.dumps([{
        "access_token": "synthetic-token", "account_id": "synthetic-account",
        "provider_account_identity": "synthetic-identity", "type": "Plus",
        "status": "正常", "quota": 99, "source_type": "web",
        "conversation_binding_ids": ["synthetic-binding"],
        "limits_progress": [{"feature_name": "image_gen", "remaining": 99}],
        "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
    }]))
    clock = Clock()
    _, store, admission = build(tmp_path, clock)
    text = TextTaskService(store.path, admission=admission, clock=clock)
    images = ImageTaskService(tmp_path / "images.json", store=store, admission=admission)
    root_id, child_id = "listing-root", "listing-child"
    physical = {"provider_binding_id": "synthetic-binding",
                "provider_account_identity": "synthetic-identity",
                "conversation_id": "synthetic-chat", "parent_message_id": "synthetic-parent"}
    text.submit("owner", {"client_request_id": root_id,
        "client_conversation_id": "synthetic-client", "model": "gpt-5-6-instant",
        "messages": [{"role": "user", "content": "synthetic revision"}], **physical,
        "product_work": {"product_ref": "synthetic-product", "step_ref": "synthetic-revision"}},
        source="internal:listing")
    with store.transaction() as db:
        root = store.read_receipt(db, "text", "owner", root_id)
        root.update(status="failed", error_code="RESULT_UNRECOVERABLE",
                    upstream_outcome="unknown", recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
                    _attempt_reason="ORIGINAL_REQUEST_MESSAGE_NOT_FOUND",
                    _attempt_finished_at=clock(), _execution_wait_ended_at=clock(),
                    _submission_started=True, _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", root_id, root)
    text.submit("owner", {"client_request_id": child_id,
        "supersedes_request_id": root_id,
        "client_conversation_id": "synthetic-client", **physical}, source="internal:listing")
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", child_id)
        child.update(status="failed", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                     _submission_started=True, _executing=False, _turn_reserved=False,
                     recovery_retryable=False, recovery_requires_new_conversation=False,
                     original_failure_phase="stream_open", original_exception_category="http",
                     original_upstream_request_stage="conversation", original_http_status=404,
                     original_upstream_error_form="detail_text",
                     original_upstream_error={"message": "Model not found"})
        store.write_receipt(db, "text", "owner", child_id, child)
    return store, admission, images, clock, root_id, child_id, physical


def test_exact_terminal_child_releases_root_at_claim_and_send_edge(chain):
    store, admission, images, _, root_id, child_id, physical = chain
    with store.connect() as db:
        root = store.read_receipt(db, "text", "owner", root_id)
        child = store.read_receipt(db, "text", "owner", child_id)
        assert rejected_listing_successor_releases_order(store, db, "owner", root, child, 1000)
    images.submit_generation(
        {"id": "owner", "role": "admin", "_trusted_source": "internal:listing",
         "external_image_client": True},
        client_task_id="following-image", prompt="synthetic image", model="gpt-image-2", size=None,
        client_conversation_id="synthetic-client", **physical,
        product_work={"product_ref": "synthetic-product", "step_ref": "synthetic-image"})
    claim = admission.claim_next()
    assert claim and claim.kind == "image" and claim.request_id == "following-image"
    claim.before_send()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "owner", "following-image")["_submission_started"] is True
        assert store.read_receipt(db, "text", "owner", root_id)["status"] == "failed"


def test_registered_pair_uses_persisted_hash_without_rereading_input(chain, monkeypatch):
    store, _, _, clock, root_id, child_id, _ = chain
    with store.connect() as db:
        root = store.read_receipt(db, "text", "owner", root_id)
        child = store.read_receipt(db, "text", "owner", child_id)
        monkeypatch.setattr(store, "load_input", lambda *_: pytest.fail("duplicate input read"))
        assert rejected_listing_successor_releases_order(store, db, "owner", root, child, clock())


def test_same_child_id_cannot_replace_frozen_registered_input(chain):
    store, admission, _, clock, root_id, child_id, physical = chain
    text = TextTaskService(store.path, admission=admission, clock=clock)
    with pytest.raises(ConversationBindingError) as exc:
        text.submit("owner", {"client_request_id": child_id,
            "supersedes_request_id": root_id,
            "client_conversation_id": "synthetic-client", **physical,
            "messages": [{"role": "user", "content": "changed child body"}]},
            source="internal:listing")
    assert exc.value.code == "CONVERSATION_REQUEST_CONFLICT"
    with store.connect() as db:
        root = store.read_receipt(db, "text", "owner", root_id)
        child = store.read_receipt(db, "text", "owner", child_id)
        assert rejected_listing_successor_releases_order(store, db, "owner", root, child, clock())


@pytest.mark.parametrize("change", [
    ("root", "status", "succeeded"),
    ("root", "_claim_id", "live-claim"),
    ("root", "_submission_started", False),
    ("root", "upstream_unfinished", True),
    ("root", "_recovery_paused", True),
    ("root", "_source", "internal:content"),
    ("child", "status", "unknown"),
    ("child", "_submission_started", False),
    ("child", "original_http_status", 500),
    ("child", "provider_account_identity", "wrong-account"),
    ("child", "conversation_id", "wrong-chat"),
    ("child", "_product_work_key", "wrong-product"),
    ("child", "_supersedes_input_hash", "wrong-hash"),
    ("child", "_reconciled_queued_successor", True),
    ("child", "_derived_input", {"kind": "combined_copy_compact_v1"}),
])
def test_unproved_or_changed_chain_never_releases_root(chain, change):
    store, _, _, clock, root_id, child_id, _ = chain
    with store.transaction() as db:
        kind, key, value = change
        request_id = root_id if kind == "root" else child_id
        row = store.read_receipt(db, "text", "owner", request_id)
        row[key] = value
        if key == "_claim_id":
            row["_claim_until"] = clock() + 100
        store.write_receipt(db, "text", "owner", request_id, row)
    with store.connect() as db:
        root = store.read_receipt(db, "text", "owner", root_id)
        child = store.read_receipt(db, "text", "owner", child_id)
        assert not rejected_listing_successor_releases_order(store, db, "owner", root, child, clock())


@pytest.mark.parametrize("change", [
    ("root", "status", "succeeded"),
    ("root", "_claim_id", "late-claim"),
    ("root", "upstream_unfinished", True),
    ("child", "original_http_status", 500),
    ("child", "provider_account_identity", "changed-account"),
])
def test_send_edge_rechecks_late_original_or_child_change(chain, change):
    store, admission, images, clock, root_id, child_id, physical = chain
    images.submit_generation(
        {"id": "owner", "role": "admin", "_trusted_source": "internal:listing",
         "external_image_client": True},
        client_task_id="following-image", prompt="synthetic image", model="gpt-image-2", size=None,
        client_conversation_id="synthetic-client", **physical,
        product_work={"product_ref": "synthetic-product", "step_ref": "synthetic-image"})
    claim = admission.claim_next()
    assert claim and claim.request_id == "following-image"
    with store.transaction() as db:
        kind, key, value = change
        request_id = root_id if kind == "root" else child_id
        row = store.read_receipt(db, "text", "owner", request_id)
        row[key] = value
        if key == "_claim_id":
            row["_claim_until"] = clock() + 100
        store.write_receipt(db, "text", "owner", request_id, row)
    with pytest.raises(AdmissionLost):
        claim.before_send()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "owner", "following-image").get("_submission_started") is not True
