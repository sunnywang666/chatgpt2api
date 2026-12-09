"""A saved recognition adoption resolves only its exact earlier rejection."""
import hashlib
import json

import pytest

from services.work_lifecycle import WorkLifecycleError
from test.test_product_work import IDENTITY, runtime


def _rejection():
    return {
        "error_code": "MODEL_NOT_FOUND", "upstream_outcome": "rejected",
        "original_failure_phase": "stream_open", "original_exception_category": "http",
        "original_upstream_request_stage": "conversation", "original_http_status": 404,
        "original_upstream_error_form": "detail_text",
        "original_upstream_error": {"message": "Model not found"},
        "client_conversation_id": "same-logical-conversation",
        "_executing": False, "_turn_reserved": False,
    }


def _setup(runtime):
    service, _, store, _, _, _, add = runtime
    first_step = "direct-listing.accessory.recognition:first-w-write"
    second_step = "direct-listing.accessory.recognition:second-w-write"
    def input_for(rid, step, prompt):
        body = {
            "client_request_id": rid,
            "client_conversation_id": "same-logical-conversation", "model": "frozen-model",
            # First-turn frozen input is unbound; the accepted receipt has
            # the actual account and binding assigned after registration.
            "provider_binding_id": None, "provider_account_identity": None,
            "messages": [{"role": "user", "content": prompt}],
            "product_work": {"product_ref": "P", "step_ref": step},
        }
        return store.save_input(body), hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    first_input, first_hash = input_for("first", first_step, "first frozen prompt")
    rejected_input, rejected_hash = input_for("rejected", second_step, "changed frozen prompt")
    first = add("first", step=first_step, status="failed", physical=False,
                _input_ref=first_input, provider_binding_id="first-binding",
                provider_account_identity="first-account", **_rejection())
    rejected = add("rejected", step=second_step, status="failed", physical=False,
                   _input_ref=rejected_input, provider_binding_id="second-binding",
                   provider_account_identity="second-account", **_rejection())
    with store.transaction() as db:
        db.execute("UPDATE requests SET request_hash=? WHERE owner='owner' AND id='first'", (first_hash,))
        db.execute("UPDATE requests SET request_hash=? WHERE owner='owner' AND id='rejected'", (rejected_hash,))
    content = '{"determined":true,"composition":[{"type":"clip"}]}'
    add("accepted", step=second_step, status="succeeded", physical=False,
        content=content, _route="codex", _operation="text", _forward_protocol="codex",
        provider_account_identity="second-account",
        _codex_fallback_protocol="codex-responses-v1", _codex_origin_request_id="rejected",
        _codex_fallback_input_hash=rejected_hash, _codex_fallback_of="rejected")
    proof = {"first_request_id": "first", "rejected_request_id": "rejected",
             "accepted_request_id": "accepted",
             "accepted_content_sha256": hashlib.sha256(content.encode()).hexdigest()}
    return service, store, first, rejected, proof


def test_only_saved_cross_step_recognition_proof_closes(runtime):
    service, store, first, rejected, proof = _setup(runtime)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
        service.close(IDENTITY, "P")
    completed = service.close(IDENTITY, "P", adopted_recognition_rejections=[proof])
    assert completed["state"] == "completed"
    assert completed["archive"] == {"total": 0, "confirmed": 0, "pending": 0}
    assert service.get(IDENTITY, "P")["blocked_reasons"] == []
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first") == first
        assert store.read_receipt(db, "text", "owner", "rejected") == rejected


def test_adoption_keeps_ordinary_physical_archive_pending_until_confirmed(runtime):
    service, lifecycle, _, _, calls, _, add = runtime
    _, _, _, _, proof = _setup(runtime)
    add("later-chat-step", step="direct-listing.content.copy:later", conversation="later-session")
    closing = service.close(IDENTITY, "P", adopted_recognition_rejections=[proof])
    assert closing["state"] == "closing"
    assert closing["archive"] == {"total": 1, "confirmed": 0, "pending": 1}
    assert closing["blocked_reasons"] == ["PRODUCT_WORK_ARCHIVE_PENDING"]
    assert lifecycle.process_one()
    assert calls == [("owner", "later-chat-step", True)]
    assert service.get(IDENTITY, "P")["state"] == "completed"


def test_closed_product_rejects_late_new_adoption_proof(runtime):
    service, _, _, _, _, _, add = runtime
    add("ordinary", step="ordinary", conversation="physical")
    service.close(IDENTITY, "P")
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_RECOGNITION_PROOF_CONFLICT"):
        service.close(IDENTITY, "P", adopted_recognition_rejections=[{
            "first_request_id": "first", "rejected_request_id": "rejected",
            "accepted_request_id": "accepted", "accepted_content_sha256": "a" * 64,
        }])


def test_adoption_proof_cannot_close_failed_outcome(runtime):
    service, _, _, _, proof = _setup(runtime)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_RECOGNITION_PROOF_INVALID"):
        service.close(IDENTITY, "P", outcome="failed", adopted_recognition_rejections=[proof])
    assert service.get(IDENTITY, "P")["state"] == "active"


@pytest.mark.parametrize("change", [
    lambda p: p.update(accepted_content_sha256="0" * 64),
    lambda p: p.update(first_request_id="rejected"),
    lambda p: p.update(accepted_request_id="missing"),
])
def test_invalid_adoption_does_not_close_or_rewrite_history(runtime, change):
    service, store, first, rejected, proof = _setup(runtime)
    change(proof)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_RECOGNITION_PROOF_INVALID"):
        service.close(IDENTITY, "P", adopted_recognition_rejections=[proof])
    assert service.get(IDENTITY, "P")["state"] == "active"
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first") == first
        assert store.read_receipt(db, "text", "owner", "rejected") == rejected


@pytest.mark.parametrize("field,value", [
    ("_executing", True), ("upstream_outcome", "unknown"),
    ("conversation_id", "unexpected-physical-chat"),
])
def test_first_rejection_changed_or_active_cannot_be_waived(runtime, field, value):
    service, store, _, _, proof = _setup(runtime)
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "first")
        row[field] = value
        store.write_receipt(db, "text", "owner", "first", row)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_RECOGNITION_PROOF_INVALID"):
        service.close(IDENTITY, "P", adopted_recognition_rejections=[proof])
    assert service.get(IDENTITY, "P")["state"] == "active"


@pytest.mark.parametrize("field,value", [
    ("_upstream_terminal", False), ("_submission_started", False),
])
def test_accepted_child_without_saved_terminal_send_cannot_waive_first(runtime, field, value):
    service, store, first, rejected, proof = _setup(runtime)
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", "accepted")
        receipt[field] = value
        store.write_receipt(db, "text", "owner", "accepted", receipt)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_RECOGNITION_PROOF_INVALID"):
        service.close(IDENTITY, "P", adopted_recognition_rejections=[proof])
    assert service.get(IDENTITY, "P")["state"] == "active"
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first") == first
        assert store.read_receipt(db, "text", "owner", "rejected") == rejected
