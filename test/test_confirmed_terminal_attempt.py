from services.confirmed_terminal_attempt import attempt_id, saved_text_terminal_kind
from services.generation_completion import GenerationCompletionService
from services.text_task_service import TextTaskService
from services.request_context import current_request
from test.test_pool_admission import Clock, build
from unittest.mock import Mock
import json
import time
import pytest


def receipt():
    return {
        "status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN",
        "recovery_reason": "REQUEST_RESULT_TERMINAL_EMPTY",
        "_route": "chat", "_operation": "text", "_submission_started": True,
        "_upstream_terminal": True, "upstream_unfinished": False,
        "_executing": False, "_turn_reserved": False,
        "conversation_id": "conversation", "request_message_id": "request",
        "_turn_end_evidence": {"conversation_id": "conversation",
                               "request_message_id": "request",
                               "final_message_id": "final", "observed_at": 100.0},
    }


def test_positive_exact_turn_proof_and_stable_two_ids():
    saved = receipt()
    assert saved_text_terminal_kind(saved, 101.0) == "terminal_empty"
    first = attempt_id("owner", "text", "request", 1)
    assert first == attempt_id("owner", "text", "request", 1)
    assert first != attempt_id("owner", "text", "request", 2)
    assert first != attempt_id("other", "text", "request", 1)


def test_unknown_and_stale_proof_do_not_authorize_successor():
    saved = receipt()
    for change in (
        {"_upstream_terminal": None}, {"_turn_end_evidence": None},
        {"_turn_end_evidence": {**saved["_turn_end_evidence"], "request_message_id": "other"}},
        {"_turn_reserved": True}, {"_claim_id": "live", "_claim_until": 200.0},
        {"content": "late answer"}, {"recovery_reason": "REQUEST_RESULT_NOT_FOUND"},
        {"status": "running"}, {"upstream_unfinished": True},
    ):
        assert saved_text_terminal_kind({**saved, **change}, 101.0) is None


def test_model_rejection_and_saved_non_text_result_do_not_spend_empty_reply_budget():
    saved = receipt()
    model_rejected = {**saved, "status": "failed", "error_code": "MODEL_NOT_FOUND",
                      "upstream_outcome": "rejected", "recovery_reason": None,
                      "_turn_end_evidence": None}
    non_text = {**saved, "status": "failed", "error_code": "CHAT_RESPONSE_NOT_TEXT",
                "upstream_outcome": "completed", "recovery_reason": "REQUEST_RESULT_NON_TEXT",
                "result": {"type": "non_text", "artifact_type": "image", "artifact_count": 1}}
    assert saved_text_terminal_kind(model_rejected, 101.0) is None
    assert saved_text_terminal_kind(non_text, 101.0) is None


@pytest.fixture
def listing(tmp_path):
    (tmp_path / "accounts.json").write_text(json.dumps([{
        "access_token": "fixture", "account_id": "physical", "provider_account_identity": "account",
        "conversation_binding_ids": ["binding"], "type": "Plus", "status": "正常",
        "quota": 99, "source_type": "web",
    }]))
    clock = Clock()
    _, store, admission = build(tmp_path, clock)
    def runner(_body, on_cursor):
        current_request.get().before_send()
        return {"content": "local answer", "parent_message_id": "answer", "_upstream_terminal": True}
    text = TextTaskService(store.path, runner=runner, clock=clock, admission=admission)
    admission.register("text", lambda context, body: text._run(context.owner, context.request_id, body))
    body = {"client_request_id": "original", "client_conversation_id": "session",
            "provider_binding_id": "binding", "provider_account_identity": "account",
            "conversation_id": "conversation", "parent_message_id": "prior",
            "model": "fixture-text", "messages": [{"role": "user", "content": "frozen prompt"}],
            "product_work": {"product_ref": "product", "step_ref": "copy"}}
    text.submit("admin", body, source="internal:listing")
    with store.transaction() as db:
        root = store.read_receipt(db, "text", "admin", "original")
        root.update(receipt(), _source="internal:listing", _claim_id=None, _claim_until=0)
        store.write_receipt(db, "text", "admin", "original", root)
        parent = store.runtime(db, root["_product_work_key"])
        parent["state"] = "active"
        parent["slot_held"] = True
        parent["admission_control"]["slot_held"] = True
        store.set_runtime(db, parent["key"], parent)
        root_hash = db.execute("SELECT request_hash FROM requests WHERE owner='admin' AND id='original'").fetchone()[0]
    completion = GenerationCompletionService(text, Mock(), Mock(), clock=clock)
    return text, completion, clock, root_hash


def test_register_exact_first_and_second_without_replaying_original(listing):
    text, completion, clock, digest = listing
    identity = {"role": "admin", "id": "admin"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert first["request_id"] == attempt_id("admin", "text", "original", 1)
    assert first["created"] is True and first["status"] == "queued"
    again = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert again["request_id"] == first["request_id"] and again["existing"] is True
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        child.update(receipt(), request_id=first["request_id"], request_message_id=child["request_message_id"],
                     _turn_end_evidence={"conversation_id": "conversation",
                         "request_message_id": child["request_message_id"],
                         "final_message_id": "second-final", "observed_at": 100.0})
        text.store.write_receipt(db, "text", "admin", first["request_id"], child)
    second = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    assert second["request_id"] == attempt_id("admin", "text", "original", 2)
    assert second["created"] is True and second["status"] == "queued"
    context = text.admission.claim_next()
    assert context and context.request_id == second["request_id"]
    context.before_send()
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 3


def test_unknown_original_cannot_register_successor(listing):
    text, completion, _clock, digest = listing
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.pop("_turn_end_evidence")
        text.store.write_receipt(db, "text", "admin", "original", root)
    with pytest.raises(Exception):
        completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_original_hash_change_rejects_without_registering_child(listing):
    text, completion, _clock, digest = listing
    with pytest.raises(Exception) as error:
        completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
            expected_original_request_hash="0" * 64 if digest != "0" * 64 else "1" * 64,
            max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "COMPLETION_CONFIRMED_IDENTITY_CHANGED"
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_bound_original_retained_input_independently_matches_completion_hash(listing):
    text, completion, _clock, digest = listing
    saved = text.read_retained_input("admin", "original", source="internal:listing")
    view = completion.read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    assert saved["request_id"] == view["original_request_id"] == "original"
    assert saved["input_hash"] == view["original_request_hash"] == digest
    assert saved["input"]["messages"] == [{"role": "user", "content": "frozen prompt"}]
    assert saved["input"]["product_work"] == {"product_ref": "product", "step_ref": "copy"}


def first_turn_without_cursor(text):
    """Keep the submitted bytes unbound while the original receipt binds later."""
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        frozen = text.store.load_input(root["_input_ref"])
        for field in ("provider_binding_id", "provider_account_identity",
                      "conversation_id", "parent_message_id"):
            frozen.pop(field)
        root["_input_ref"] = text.store.save_input(frozen)
        root.pop("_submission_parent_message_id", None)
        root["binding_status"] = "bound"
        text.store.write_receipt(db, "text", "admin", "original", root)
        digest = text._submission_identity("admin", frozen)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "admin", "original"))
    return frozen, digest


def test_real_initial_unbound_submission_keeps_original_input_for_terminal_empty(listing):
    text, _completion, _clock, _digest = listing
    body = {"client_request_id": "new-first-turn", "client_conversation_id": "new-session",
            "model": "fixture-text", "messages": [{"role": "user", "content": "new frozen prompt"}],
            "product_work": {"product_ref": "new-product", "step_ref": "gallery"}}
    text.submit("admin", body, source="internal:listing")
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "new-first-turn")
        assert text.store.load_input(root["_input_ref"]) == body
        root.update(receipt(), request_id="new-first-turn", client_conversation_id="new-session",
                    provider_binding_id="binding", provider_account_identity="account",
                    binding_status="bound")
        text.store.write_receipt(db, "text", "admin", "new-first-turn", root)
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                            ("admin", "new-first-turn")).fetchone()[0]
    saved = text.read_retained_input("admin", "new-first-turn", source="internal:listing")
    assert saved["input"] == body and saved["input_hash"] == digest


def test_terminal_empty_first_turn_exports_original_unbound_input_without_changing_receipt(listing):
    text, completion, _clock, _digest = listing
    frozen, digest = first_turn_without_cursor(text)
    with text.store.connect() as db:
        before = text.store.read_receipt(db, "text", "admin", "original")
    saved = text.read_retained_input("admin", "original", source="internal:listing")
    view = completion.read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    assert saved == {"protocol": "task-input-v1", "kind": "text", "request_id": "original",
                     "input_hash": digest, "input": frozen}
    assert all(key not in saved["input"] for key in (
        "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id"))
    assert view["proof_kind"] == "terminal_empty" and view["original_request_hash"] == digest
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "admin", "original") == before


def test_cursorless_first_turn_uses_saved_binding_for_two_children_and_failed_close(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, _digest = listing
    frozen, digest = first_turn_without_cursor(text)
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    assert all(key not in frozen for key in (
        "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id"))
    for ordinal in (1, 2):
        child = completion.start_confirmed_terminal("text", identity, "original",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=ordinal)
        context = text.admission.claim_next()
        assert context and context.request_id == child["request_id"]
        context.before_send()
        with text.store.transaction() as db:
            saved = text.store.read_receipt(db, "text", "admin", child["request_id"])
            root = text.store.read_receipt(db, "text", "admin", "original")
            assert all(saved[key] == root[key] for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id"))
            child_body = text.store.load_input(saved["_input_ref"])
            assert all(child_body[key] == root[key] for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id"))
            request_message = saved["request_message_id"]
            saved.update(receipt(), request_id=child["request_id"],
                request_message_id=request_message,
                _claim_id=None, _claim_until=0,
                _turn_end_evidence={"conversation_id": "conversation",
                    "request_message_id": request_message,
                    "final_message_id": "child-final-" + str(ordinal),
                    "observed_at": clock()})
            text.store.write_receipt(db, "text", "admin", child["request_id"], saved)
    assert completion.read_confirmed_terminal("text", identity, "original")["state"] == "exhausted"
    assert text.read_retained_input("admin", "original", source="internal:listing")["input"] == frozen
    work = ProductWorkService(text, Mock(), clock=clock)
    assert work.close(identity, "product", outcome="failed")["state"] == "closing"


@pytest.mark.parametrize("change", [
    {"provider_binding_id": None},
    {"binding_status": "unbound"},
    {"_requested_account_identity": "different-account"},
    {"client_conversation_id": "different-client"},
    {"model": "different-model"},
    {"_product_work": {"product_ref": "different-product", "step_ref": "copy"}},
    {"status": "succeeded", "content": "late successful answer",
     "upstream_outcome": "completed"},
])
def test_cursorless_first_turn_rejects_changed_receipt_without_child(listing, change):
    text, completion, _clock, _digest = listing
    _frozen, digest = first_turn_without_cursor(text)
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "admin", "original")
        original.update(change)
        text.store.write_receipt(db, "text", "admin", "original", original)
    with pytest.raises(Exception):
        completion.start_confirmed_terminal("text", {"id": "admin", "role": "admin"},
            "original", expected_original_request_hash=digest,
            max_extra_requests=2, ordinal=1)
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_cursorless_first_turn_binding_change_after_registration_blocks_send(listing):
    text, completion, _clock, _digest = listing
    _frozen, digest = first_turn_without_cursor(text)
    child = completion.start_confirmed_terminal("text", {"id": "admin", "role": "admin"},
        "original", expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == child["request_id"]
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "admin", "original")
        original["provider_binding_id"] = "different-binding"
        text.store.write_receipt(db, "text", "admin", "original", original)
    with pytest.raises(Exception):
        context.before_send()
    with text.store.connect() as db:
        saved = text.store.read_receipt(db, "text", "admin", child["request_id"])
        assert saved.get("_submission_started") is not True


def test_cursorless_first_turn_changed_frozen_input_rejects_without_child(listing):
    text, completion, _clock, _digest = listing
    frozen, digest = first_turn_without_cursor(text)
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "admin", "original")
        original["_input_ref"] = text.store.save_input({
            **frozen, "messages": [{"role": "user", "content": "changed frozen input"}]})
        text.store.write_receipt(db, "text", "admin", "original", original)
    with pytest.raises(Exception) as error:
        completion.start_confirmed_terminal("text", {"id": "admin", "role": "admin"},
            "original", expected_original_request_hash=digest,
            max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "CHAT_CONFIRMED_TERMINAL_INVALID"
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_cursorless_first_turn_late_success_before_send_blocks_child(listing):
    text, completion, _clock, _digest = listing
    _frozen, digest = first_turn_without_cursor(text)
    child = completion.start_confirmed_terminal("text", {"id": "admin", "role": "admin"},
        "original", expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == child["request_id"]
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "admin", "original")
        original.update(status="succeeded", content="late saved answer",
                        upstream_outcome="completed")
        text.store.write_receipt(db, "text", "admin", "original", original)
    with pytest.raises(Exception):
        context.before_send()
    with text.store.connect() as db:
        saved = text.store.read_receipt(db, "text", "admin", child["request_id"])
        assert saved.get("_submission_started") is not True


@pytest.mark.parametrize("change", [
    {"_turn_end_evidence": None},
    {"_source": "other"},
    {"provider_binding_id": ""},
    {"_requested_account_identity": "other-account"},
    {"client_conversation_id": "other"},
    {"_product_work": {"product_ref": "other", "step_ref": "copy"}},
    {"_executing": True},
])
def test_first_turn_retained_input_rejects_changed_proof_or_identity(listing, change):
    text, _completion, _clock, _digest = listing
    first_turn_without_cursor(text)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(change)
        text.store.write_receipt(db, "text", "admin", "original", root)
    with pytest.raises(Exception) as error:
        text.read_retained_input("admin", "original", source="internal:listing")
    assert getattr(error.value, "code", None) == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"


def test_first_turn_retained_input_rejects_live_claim(listing):
    text, _completion, clock, _digest = listing
    first_turn_without_cursor(text)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(_claim_id="live", _claim_until=clock() + 100.0)
        text.store.write_receipt(db, "text", "admin", "original", root)
    with pytest.raises(Exception) as error:
        text.read_retained_input("admin", "original", source="internal:listing")
    assert getattr(error.value, "code", None) == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"


def test_first_turn_retained_input_preserves_existing_successful_read(listing):
    text, _completion, _clock, _digest = listing
    frozen, digest = first_turn_without_cursor(text)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(status="succeeded", content="later answer", upstream_outcome="completed")
        text.store.write_receipt(db, "text", "admin", "original", root)
    saved = text.read_retained_input("admin", "original", source="internal:listing")
    assert saved["input"] == frozen and saved["input_hash"] == digest


def test_first_turn_retained_input_rejects_wrong_hash_and_foreign_owner(listing):
    text, _completion, _clock, _digest = listing
    first_turn_without_cursor(text)
    with text.store.transaction() as db:
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   ("0" * 64, "admin", "original"))
    with pytest.raises(Exception) as error:
        text.read_retained_input("admin", "original", source="internal:listing")
    assert getattr(error.value, "code", None) == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"
    with pytest.raises(Exception) as error:
        text.read_retained_input("foreign", "original", source="internal:listing")
    assert getattr(error.value, "code", None) == "CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND"


def test_registered_child_uses_existing_send_guard(listing):
    text, completion, _clock, digest = listing
    result = completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
        expected_original_request_hash=digest, max_extra_requests=1, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == result["request_id"]
    context.before_send()
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", result["request_id"])
    assert child["status"] == "running"


def test_late_original_answer_closes_child_send_edge(listing):
    text, completion, _clock, digest = listing
    result = completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == result["request_id"]
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(status="succeeded", content="late original answer", upstream_outcome="completed")
        text.store.write_receipt(db, "text", "admin", "original", root)
    from services.conversation_binding_service import ConversationBindingError
    with pytest.raises(ConversationBindingError) as error:
        context.before_send()
    assert error.value.code == "CHAT_CONFIRMED_TERMINAL_INVALID"
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", result["request_id"])
    assert child.get("_submission_started") is not True


def test_pure_get_does_not_recover_or_advance(listing):
    text, completion, _clock, digest = listing
    text.read = Mock(side_effect=AssertionError("pure GET must not read upstream"))
    before = completion.read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    after = completion.read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    assert before == after
    assert before["state"] == "eligible" and before["original_request_hash"] == digest
    assert before["original_result_ready"] is False and before["original_submission_state"] == "started"
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 1


def test_first_cap_one_cannot_be_upgraded_to_second(listing):
    text, completion, _clock, digest = listing
    identity = {"role": "admin", "id": "admin"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=1, ordinal=1)
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        child.update(receipt(), request_id=first["request_id"], request_message_id=child["request_message_id"],
                     _turn_end_evidence={"conversation_id": "conversation",
                         "request_message_id": child["request_message_id"],
                         "final_message_id": "second-final", "observed_at": 100.0})
        text.store.write_receipt(db, "text", "admin", first["request_id"], child)
    with pytest.raises(Exception):
        completion.start_confirmed_terminal("text", identity, "original",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 2


@pytest.fixture
def image_listing(tmp_path, request):
    from services.image_task_service import ImageTaskService
    from datetime import datetime, timezone
    (tmp_path / "accounts.json").write_text(json.dumps([{
        "access_token": "fixture", "account_id": "physical", "provider_account_identity": "account",
        "conversation_binding_ids": ["binding"], "type": "Plus", "status": "正常",
        "quota": 99, "source_type": "web",
        "limits_progress": [{"feature_name": "image_gen", "remaining": 99}],
        "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
    }]))
    clock = Clock()
    _, store, admission = build(tmp_path, clock)
    images = ImageTaskService(tmp_path / "images.json", admission=admission, store=store)
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    payload = {"prompt": "frozen image prompt", "model": "gpt-image-2", "size": "1024x1024",
               "quality": "auto", "provider_binding_id": "binding",
               "provider_account_identity": "account", "client_conversation_id": "client",
               "conversation_id": "conversation", "parent_message_id": "prior",
               "retain_conversation": True,
               "_product_work": {"product_ref": "product", "step_ref": "image"}}
    if getattr(request, "param", None):
        payload["upstream_model"] = request.param
    images._submit(identity, client_task_id="original-image", mode="generate", payload=payload)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="error", error_code="NO_IMAGE_GENERATED", upstream_outcome="unknown",
                    upstream_unfinished=False, _submission_started=True, _executing=False,
                    _turn_reserved=False, _claim_id=None, _claim_until=0,
                    binding_status="bound", request_message_id="old-user")
        store.write_receipt(db, "image", "admin", "original-image", root)
        parent = store.runtime(db, root["_product_work_key"])
        parent["state"] = "active"
        parent["slot_held"] = True
        parent["admission_control"]["slot_held"] = True
        store.set_runtime(db, parent["key"], parent)
        digest = root["request_hash"]
    proof = lambda task_id: {
        "source_task_id": task_id, "source_request_message_id": "old-user" if task_id == "original-image" else "child-user",
        "provider_binding_id": "binding", "provider_account_identity": "account",
        "client_conversation_id": "client", "conversation_id": "conversation",
        "parent_message_id": "old-final" if task_id == "original-image" else "child-final",
    }
    images.failure_continuation = Mock(side_effect=lambda _identity, task_id: proof(task_id))
    completion = GenerationCompletionService(Mock(store=store), images, Mock(), clock=clock)
    return images, completion, store, admission, identity, digest, proof


def test_image_registers_two_exact_children_and_checks_final_guard(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert first["created"] and first["request_id"] == attempt_id("admin", "image", "original-image", 1)
    assert completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)["existing"]
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", first["request_id"]).get("waiting")
    assert context and context.request_id == first["request_id"], diagnostic
    context.before_send()
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child.update(status="error", error_code="NO_IMAGE_GENERATED", upstream_outcome="unknown",
                     upstream_unfinished=False, _submission_started=True, _executing=False,
                     _turn_reserved=False, _claim_id=None, _claim_until=0, request_message_id="child-user")
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    second = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    assert second["created"] and second["request_id"] == attempt_id("admin", "image", "original-image", 2)
    with store.connect() as db:
        parent = store.runtime(db, child["_product_work_key"])
        assert len([m for m in parent["members"] if m["step_ref"] == "image"]) == 3


def _bounded_image_root(store, *, requires_new=False, cursor=True):
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                    upstream_outcome="unknown", upstream_unfinished=True,
                    recovery_phase="read_image_request",
                    recovery_requires_new_conversation=requires_new,
                    _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                    last_recovery_failure={"phase": "read_image_request",
                                           "type": "UnrecoverableRead", "at": 100.0,
                                           "status_code": None},
                    _retry_cursor=({"conversation_id": "conversation",
                                    "request_message_id": "old-user",
                                    "retry_parent_message_id": "old-tail",
                                    "observed_at": 100.0} if cursor else None))
        store.write_receipt(db, "image", "admin", "original-image", root)


def _legacy_image_sibling(images, identity, *, task_id="other-image", client="other-client",
                          conversation="other-conversation"):
    images._submit(identity, client_task_id=task_id, mode="generate", payload={
        "prompt": "other frozen image prompt", "model": "gpt-image-2",
        "size": "1024x1024", "quality": "auto",
        "provider_binding_id": "binding", "provider_account_identity": "account",
        "client_conversation_id": client, "conversation_id": conversation,
        "parent_message_id": "other-parent", "retain_conversation": True,
        "_product_work": {"product_ref": "product", "step_ref": "other-image"},
    })


def test_legacy_image_switch_rejects_another_unretired_physical_chat(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _legacy_image_sibling(images, identity)
    _bounded_image_root(store, requires_new=True, cursor=False)
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        assert "active_session" not in parent
        assert len(parent["members"]) == 2
    with pytest.raises(Exception) as error:
        completion.start_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "PRODUCT_WORK_SESSION_CONFLICT"
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        assert "active_session" not in parent
        assert store.read_receipt(db, "image", "admin", attempt_id("admin", "image", "original-image", 1)) is None


def test_legacy_image_switch_accepts_same_chat_member(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _legacy_image_sibling(images, identity, client="client", conversation="conversation")
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]


def test_legacy_image_switch_accepts_confirmed_archived_chat(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _legacy_image_sibling(images, identity, task_id="archived-image")
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        parent["retired_sessions"] = [{"request_id": "archived-image",
            "client_conversation_id": "other-client", "archive_status": "confirmed"}]
        store.set_runtime(db, parent["key"], parent)
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert [entry["request_id"] for entry in parent["retired_sessions"]] == [
            "archived-image", "original-image"]


def test_legacy_image_switch_rejects_unbound_live_and_expired_unknown(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    images._submit(identity, client_task_id="unbound-image", mode="generate", payload={
        "prompt": "other first image", "model": "gpt-image-2", "size": "1024x1024",
        "quality": "auto", "client_conversation_id": "unbound-client",
        "_product_work": {"product_ref": "product", "step_ref": "unbound-image"},
    })
    _bounded_image_root(store, requires_new=True, cursor=False)
    admission.clock.now = time.time()
    context = admission.claim_next()
    assert context and context.request_id == "unbound-image"
    context.before_send()
    with store.connect() as db:
        other = store.read_receipt(db, "image", "admin", "unbound-image")
        assert other["_submission_started"] is True and not other.get("conversation_id")
    for expired_unknown in (False, True):
        if expired_unknown:
            with store.transaction() as db:
                other = store.read_receipt(db, "image", "admin", "unbound-image")
                other.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                             upstream_outcome="unknown", upstream_unfinished=True,
                             _claim_id=None, _claim_until=0, _executing=False, _turn_reserved=False)
                store.write_receipt(db, "image", "admin", "unbound-image", other)
        with pytest.raises(Exception) as error:
            completion.start_bounded_no_image(identity, "original-image",
                expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
        assert getattr(error.value, "code", None) == "PRODUCT_WORK_SESSION_CONFLICT"
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin",
            attempt_id("admin", "image", "original-image", 1)) is None


def test_legacy_image_switch_accepts_unbound_terminal_rejection(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    images._submit(identity, client_task_id="rejected-image", mode="generate", payload={
        "prompt": "rejected image", "model": "gpt-image-2", "size": "1024x1024",
        "quality": "auto", "client_conversation_id": "rejected-client",
        "_product_work": {"product_ref": "product", "step_ref": "rejected-image"},
    })
    with store.transaction() as db:
        rejected = store.read_receipt(db, "image", "admin", "rejected-image")
        rejected.update(status="error", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                        upstream_unfinished=False, _submission_started=True, _executing=False,
                        _turn_reserved=False, _claim_id=None, _claim_until=0)
        store.write_receipt(db, "image", "admin", "rejected-image", rejected)
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert child["created"] is True


def test_bounded_image_same_session_registers_once_and_stops_after_limit(image_listing):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    before = completion.read_bounded_no_image(identity, "original-image")
    assert (before["state"], before["conversation_mode"]) == ("eligible", "same_session")
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert first["created"] and first["request_id"] == attempt_id("admin", "image", "original-image", 1)
    assert completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)["existing"]
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", first["request_id"]).get("waiting")
    assert context and context.request_id == first["request_id"], diagnostic
    context.before_send()
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        assert root["upstream_outcome"] == "unknown" and root["upstream_unfinished"] is True
        assert child["_confirmed_terminal_successor"]["proof_kind"] == "bounded_no_image"
        child.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                     upstream_outcome="unknown", upstream_unfinished=True,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                     request_message_id="child-user", recovery_phase="read_image_request",
                     _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                     recovery_requires_new_conversation=False,
                     last_recovery_failure={"phase": "read_image_request",
                                            "type": "UnrecoverableRead", "at": 100.0,
                                            "status_code": None},
                     _retry_cursor={"conversation_id": "conversation",
                                    "request_message_id": "child-user",
                                    "retry_parent_message_id": "child-tail", "observed_at": 100.0})
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    second = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    assert second["created"]
    context = admission.claim_next()
    assert context and context.request_id == second["request_id"]
    context.before_send()
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", second["request_id"])
        child.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                     upstream_outcome="unknown", upstream_unfinished=True,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                     request_message_id="last-user", recovery_phase="read_image_request",
                     _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                     recovery_requires_new_conversation=False,
                     last_recovery_failure={"phase": "read_image_request",
                                            "type": "UnrecoverableRead", "at": 100.0,
                                            "status_code": None},
                     _retry_cursor={"conversation_id": "conversation",
                                    "request_message_id": "last-user",
                                    "retry_parent_message_id": "last-tail", "observed_at": 100.0})
        store.write_receipt(db, "image", "admin", second["request_id"], child)
    assert completion.read_bounded_no_image(identity, "original-image")["state"] == "exhausted"


def test_bounded_image_qualified_limit_can_fail_close_without_changing_unknown(image_listing):
    from services.product_work import ProductWorkService
    images, completion, store, admission, identity, _digest, _proof = image_listing
    test_bounded_image_same_session_registers_once_and_stops_after_limit(image_listing)
    last_id = attempt_id("admin", "image", "original-image", 2)
    work = ProductWorkService(Mock(store=store), images)
    with store.transaction() as db:
        last = store.read_receipt(db, "image", "admin", last_id)
        last.pop("_attempt_reason")
        store.write_receipt(db, "image", "admin", last_id, last)
    from services.work_lifecycle import WorkLifecycleError
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
        work.close(identity, "product", outcome="failed")
    with store.transaction() as db:
        last = store.read_receipt(db, "image", "admin", last_id)
        last["_attempt_reason"] = "ORIGINAL_IMAGE_NO_FINAL"
        store.write_receipt(db, "image", "admin", last_id, last)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
        work.close(identity, "product", outcome="completed")
    closed = work.close(identity, "product", outcome="failed")
    assert closed["state"] == "closing" and closed["outcome"] == "failed"
    assert closed["admission_control"]["slot_held"] is False
    with store.connect() as db:
        parent = store.runtime(db, last["_product_work_key"])
        archive = store.runtime(db, parent["archive_keys"][0])
        receipts = [row for _, _, _, row in store.receipts(db)
                    if row.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)
        assert all(store.read_receipt(db, "image", "admin", rid)["upstream_outcome"] == "unknown"
                   for rid in ("original-image", attempt_id("admin", "image", "original-image", 1), last_id))


def test_saved_business_review_exhaustion_can_fail_close_with_successful_members(listing):
    from services.product_work import ProductWorkService
    text, _completion, clock, _digest = listing
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(status="succeeded", content="", error_code=None,
                    recovery_reason=None, upstream_outcome="completed",
                    upstream_unfinished=False, _upstream_terminal=True)
        text.store.write_receipt(db, "text", "admin", "original", root)
    work = ProductWorkService(text, Mock(), clock=clock)
    from services.work_lifecycle import WorkLifecycleError
    with pytest.raises(WorkLifecycleError):
        work.close(identity, "product", outcome="failed", results_saved=True)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root["content"] = "saved technical answer"
        text.store.write_receipt(db, "text", "admin", "original", root)
    closed = work.close(identity, "product", outcome="failed", results_saved=True)
    assert closed["state"] == "closing" and closed["outcome"] == "failed"
    assert closed["admission_control"]["slot_held"] is False
    with text.store.connect() as db:
        parent = text.store.runtime(db, root["_product_work_key"])
        archive = text.store.runtime(db, parent["archive_keys"][0])
        receipts = [row for _, _, _, row in text.store.receipts(db)
                    if row.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)


def test_bounded_image_missing_cursor_stops_and_late_original_blocks_send(image_listing):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, cursor=False)
    view = completion.read_bounded_no_image(identity, "original-image")
    assert (view["state"], view["conversation_mode"]) == ("eligible", "new_session")
    _bounded_image_root(store)
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", first["request_id"]).get("waiting")
    assert context and context.request_id == first["request_id"], diagnostic
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], upstream_outcome="generated",
                    upstream_unfinished=False, result_file_ids=["result"])
        store.write_receipt(db, "image", "admin", "original-image", root)
    with pytest.raises(Exception):
        context.before_send()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", first["request_id"]).get("_submission_started") is not True


def test_bounded_image_stale_read_does_not_register_child(image_listing):
    _images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root["last_recovery_failure"]["at"] = 101.0
        store.write_receipt(db, "image", "admin", "original-image", root)
    assert completion.read_bounded_no_image(identity, "original-image")["state"] == "waiting"
    with pytest.raises(Exception):
        completion.start_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        assert len(store.runtime(db, root["_product_work_key"])["members"]) == 1


def test_bounded_image_changed_retry_parent_blocks_claimed_child_send(image_listing):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root["_retry_cursor"]["retry_parent_message_id"] = "later-tail"
        root["_retry_cursor"]["observed_at"] = 101.0
        root["last_recovery_failure"]["at"] = 101.0
        root["_attempt_finished_at"] = 101.0
        store.write_receipt(db, "image", "admin", "original-image", root)
    with pytest.raises(Exception):
        context.before_send()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", first["request_id"]).get("_submission_started") is not True


def test_bounded_image_new_session_switches_product_and_preserves_old_unknown(image_listing, monkeypatch):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        # Keep an earlier, already archived conversation in ProductWork history.
        parent["retired_sessions"] = [{"request_id": "earlier-text",
            "client_conversation_id": "earlier-client", "archive_status": "confirmed"}]
        store.set_runtime(db, parent["key"], parent)
    view = completion.read_bounded_no_image(identity, "original-image")
    assert (view["state"], view["conversation_mode"]) == ("eligible", "new_session")
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        parent = store.runtime(db, root["_product_work_key"])
        frozen = store.load_input(child["_input_ref"])["payload"]
        assert parent["active_session"]["request_id"] == first["request_id"]
        assert parent["retired_sessions"][1]["request_id"] == "original-image"
        assert child["client_conversation_id"] != root["client_conversation_id"]
        assert not frozen.get("conversation_id") and not frozen.get("parent_message_id")
        assert root["upstream_outcome"] == "unknown" and root["upstream_unfinished"] is True
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", first["request_id"]).get("waiting")
    assert context and context.request_id == first["request_id"], diagnostic
    context.before_send()
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                     upstream_outcome="unknown", upstream_unfinished=True,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                     _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                     conversation_id="new-conversation-1", parent_message_id="new-parent-1",
                     request_message_id="new-user-1", binding_status="bound",
                     recovery_phase="read_image_request", recovery_requires_new_conversation=True,
                     last_recovery_failure={"phase": "read_image_request",
                                            "type": "UnrecoverableRead", "at": 100.0,
                                            "status_code": None})
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    second = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    with store.connect() as db:
        parent = store.runtime(db, child["_product_work_key"])
        assert [item["request_id"] for item in parent["retired_sessions"]] == [
            "earlier-text", "original-image", first["request_id"]]
        assert parent["active_session"]["request_id"] == second["request_id"]
        second_child = store.read_receipt(db, "image", "admin", second["request_id"])
        assert second_child["client_conversation_id"] not in {
            "client", child["client_conversation_id"]}
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", second["request_id"]).get("waiting")
    assert context and context.request_id == second["request_id"], diagnostic
    context.before_send()
    with store.transaction() as db:
        saved = store.read_receipt(db, "image", "admin", second["request_id"])
        saved.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                     upstream_outcome="generated", upstream_unfinished=False,
                     _submission_started=True, _executing=False, _turn_reserved=False,
                     _claim_id=None, _claim_until=0, binding_status="bound",
                     conversation_id="new-conversation-2", parent_message_id="new-parent-2")
        store.write_receipt(db, "image", "admin", second["request_id"], saved)
    from services.product_work import ProductWorkService
    work = ProductWorkService(Mock(store=store), _images)
    with store.connect() as db:
        parent = store.runtime(db, saved["_product_work_key"])
        reasons = work._reasons(db, parent, work._members(db, parent), outcome="completed")
    assert "PRODUCT_WORK_TURN_UNFINISHED" not in reasons
    assert "PRODUCT_WORK_RESULT_REQUIRED" not in reasons
    from services.conversation_binding_service import conversation_binding_service
    archived_ids = []
    monkeypatch.setattr(conversation_binding_service, "set_archived",
        lambda receipt, archived: archived_ids.append(receipt["id"]) or {"archived": archived})
    for old_id in ("original-image", first["request_id"]):
        view = work.get(identity, "product")
        result = work.archive_retired_session(identity, "product", old_id, view["version"])
        assert any(row["request_id"] == old_id and row["archive_status"] == "confirmed"
                   for row in result["retired_sessions"])
    assert archived_ids == ["original-image", first["request_id"]]
    closed = work.close(identity, "product", outcome="completed")
    assert closed["state"] == "closing" and closed["admission_control"]["slot_held"] is False


def test_bounded_image_new_session_then_same_session_uses_direct_predecessor(image_listing, monkeypatch):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    context.before_send()
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                     upstream_outcome="unknown", upstream_unfinished=True,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                     _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                     conversation_id="synthetic-new-chat", parent_message_id="synthetic-parent",
                     request_message_id="synthetic-user", binding_status="bound",
                     recovery_phase="read_image_request", recovery_requires_new_conversation=False,
                     last_recovery_failure={"phase": "read_image_request", "type": "UnrecoverableRead", "at": 100.0},
                     _retry_cursor={"conversation_id": "synthetic-new-chat",
                                    "request_message_id": "synthetic-user",
                                    "retry_parent_message_id": "synthetic-tail", "observed_at": 100.0})
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    second = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    with store.connect() as db:
        body = store.load_input(store.read_receipt(db, "image", "admin", second["request_id"])["_input_ref"])
        assert body["payload"]["client_conversation_id"] == child["client_conversation_id"]
        assert body["payload"]["conversation_id"] == "synthetic-new-chat"
        assert body["payload"]["parent_message_id"] == "synthetic-tail"
    context = admission.claim_next()
    assert context and context.request_id == second["request_id"]
    context.before_send()
    with store.transaction() as db:
        saved = store.read_receipt(db, "image", "admin", second["request_id"])
        saved.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                     upstream_outcome="generated", upstream_unfinished=False,
                     _submission_started=True, _executing=False, _turn_reserved=False,
                     _claim_id=None, _claim_until=0, binding_status="bound")
        store.write_receipt(db, "image", "admin", second["request_id"], saved)
    from services.conversation_binding_service import conversation_binding_service
    from services.product_work import ProductWorkService
    archived = []
    monkeypatch.setattr(conversation_binding_service, "set_archived",
        lambda receipt, value: archived.append(receipt["id"]) or {"archived": value})
    work = ProductWorkService(Mock(store=store), _images)
    view = work.get(identity, "product")
    result = work.archive_retired_session(identity, "product", "original-image", view["version"])
    assert result["retired_sessions"][0]["archive_status"] == "confirmed"
    assert archived == ["original-image"]


@pytest.mark.parametrize("requires_new", [False, True])
def test_bounded_image_runs_without_terminal_only_chat_preflight(image_listing, requires_new):
    images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=requires_new, cursor=not requires_new)
    images.failure_continuation = Mock(side_effect=AssertionError("old chat cannot be continued"))
    def generate(payload):
        current_request.get().before_send()
        payload["progress_callback"].record_submission_started()
        payload["progress_callback"].record_result_ids(["file"], [])
        return {"data": [{"b64_json": "YQ=="}], "_provider_binding_id": "binding",
                "_provider_account_identity": "account",
                "_conversation_id": payload.get("conversation_id") or "new-chat",
                "_parent_message_id": "new-answer"}
    images.generation_handler = generate
    admission.register("image", lambda context, body: images._run_task(
        context.owner + ":" + context.request_id, body["mode"], body["payload"],
        body["identity"], body["payload"].get("model") or "gpt-image-2"))
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    admission.execute(context)
    images.failure_continuation.assert_not_called()
    with store.connect() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        assert child["status"] == "success"
        assert child["conversation_id"] == ("new-chat" if requires_new else "conversation")


@pytest.mark.parametrize("image_listing", ["gpt-5-6-instant"], indirect=True)
def test_image_retains_original_upstream_model_at_registration_and_send(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        frozen = store.load_input(root["_input_ref"])
        parent = store.runtime(db, root["_product_work_key"])
        assert "active_session" not in parent
        assert parent.get("version", 1) == 1
        assert [(m["kind"], m["request_id"]) for m in parent["members"]] == [
            ("image", "original-image")]
        assert root["upstream_model"] == frozen["payload"]["upstream_model"] == "gpt-5-6-instant"
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child_input = store.load_input(child["_input_ref"])
    assert child["upstream_model"] == child_input["payload"]["upstream_model"] == "gpt-5-6-instant"
    assert child_input["payload"]["_confirmed_terminal_successor"]["root_input_hash"] == digest
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    context.before_send()


@pytest.mark.parametrize("image_listing", ["gpt-5-6-instant"], indirect=True)
def test_image_upstream_model_drift_rejects_before_registration_or_send(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root["upstream_model"] = "different-model"
        store.write_receipt(db, "image", "admin", "original-image", root)
    with pytest.raises(Exception) as rejected:
        completion.start_confirmed_terminal("image", identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(rejected.value, "code", None) == "COMPLETION_CONFIRMED_IMAGE_INVALID"
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", attempt_id(
            "admin", "image", "original-image", 1)) is None

    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root["upstream_model"] = "gpt-5-6-instant"
        store.write_receipt(db, "image", "admin", "original-image", root)
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child["upstream_model"] = "different-model"
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    with pytest.raises(Exception):
        context.before_send()
    with store.connect() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        assert child.get("_submission_started") is not True


def test_image_late_original_result_blocks_send(image_listing):
    _images, completion, store, admission, identity, digest, _proof = image_listing
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    with store.connect() as db:
        diagnostic = store.read_receipt(db, "image", "admin", first["request_id"]).get("waiting")
    assert context and context.request_id == first["request_id"], diagnostic
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], upstream_outcome="generated")
        store.write_receipt(db, "image", "admin", "original-image", root)
    with pytest.raises(Exception):
        context.before_send()
    with store.connect() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        assert child.get("_submission_started") is not True


def test_image_pure_get_and_lost_ack_do_not_repeat_upstream_read(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    before = completion.read_confirmed_terminal("image", identity, "original-image")
    assert before["state"] == "verification_required"
    images.failure_continuation.assert_not_called()
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert images.failure_continuation.call_count == 1
    again = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert again["existing"] and again["request_id"] == first["request_id"]
    assert images.failure_continuation.call_count == 1
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", first["request_id"])["_submission_started"] is False


def test_image_fresh_proof_disappearing_before_execution_never_sends(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    images.failure_continuation = Mock(return_value=None)
    generation = Mock(side_effect=AssertionError("generation must not start"))
    images.generation_handler = generation
    admission.register("image", lambda context, body: images._run_task(
        context.owner + ":" + context.request_id, body["mode"], body["payload"],
        body["identity"], "gpt-image-2"))
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    admission.execute(context)
    generation.assert_not_called()
    with store.connect() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        assert child["_submission_started"] is False


def test_image_caller_cannot_supply_its_own_terminal_marker(image_listing):
    images, _completion, store, _admission, identity, digest, _proof = image_listing
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        body = store.load_input(root["_input_ref"])
    payload = {**body["payload"], "parent_message_id": "claimed-final",
               "_confirmed_terminal_successor": {
                   "root_request_id": "original-image", "root_input_hash": digest,
                   "previous_request_id": "original-image", "previous_input_hash": digest,
                   "previous_request_message_id": "old-user",
                   "ordinal": 1, "max_extra_requests": 2,
               }}
    with pytest.raises(Exception):
        images._submit(identity, client_task_id="caller-forged", mode="generate", payload=payload)
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", "caller-forged") is None


def test_saved_text_child_resolves_only_its_original_product_step(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    first = completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        child.update(status="succeeded", content="accepted copy", upstream_outcome="completed",
                     _submission_started=True, upstream_unfinished=False,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0)
        text.store.write_receipt(db, "text", "admin", first["request_id"], child)
    work = ProductWorkService(text, Mock(), clock=clock)
    with text.store.connect() as db:
        parent = text.store.runtime(db, child["_product_work_key"])
        reasons = work._reasons(db, parent, work._members(db, parent), outcome="completed")
    assert "PRODUCT_WORK_TURN_UNFINISHED" not in reasons
    assert "PRODUCT_WORK_RESULT_REQUIRED" not in reasons
    closed = work.close({"id": "admin", "role": "admin", "_trusted_source": "internal:listing"},
                        "product", outcome="completed")
    assert closed["state"] == "closing"
    with text.store.connect() as db:
        parent = text.store.runtime(db, child["_product_work_key"])
        archive = text.store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in text.store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)


def test_saved_image_child_resolves_only_its_original_product_step(image_listing):
    from services.product_work import ProductWorkService
    images, completion, store, _admission, identity, digest, _proof = image_listing
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                     upstream_outcome="generated", upstream_unfinished=False,
                     _submission_started=True,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0)
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    work = ProductWorkService(Mock(store=store), images)
    with store.connect() as db:
        parent = store.runtime(db, child["_product_work_key"])
        reasons = work._reasons(db, parent, work._members(db, parent), outcome="completed")
    assert "PRODUCT_WORK_TURN_UNFINISHED" not in reasons
    assert "PRODUCT_WORK_RESULT_REQUIRED" not in reasons
    closed = work.close(identity, "product", outcome="completed")
    assert closed["state"] == "closing"
    with store.connect() as db:
        parent = store.runtime(db, child["_product_work_key"])
        archive = store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)


def test_two_exact_terminal_empty_text_attempts_can_fail_and_archive(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    for ordinal, request_message, final_message in ((1, "first-user", "first-final"),
                                                    (2, "second-user", "second-final")):
        child = completion.start_confirmed_terminal("text", identity, "original",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=ordinal)
        with text.store.transaction() as db:
            row = text.store.read_receipt(db, "text", "admin", child["request_id"])
            row.update(receipt(), request_id=child["request_id"],
                request_message_id=request_message,
                _turn_end_evidence={"conversation_id": "conversation",
                    "request_message_id": request_message, "final_message_id": final_message,
                    "observed_at": 100.0})
            text.store.write_receipt(db, "text", "admin", child["request_id"], row)
    assert completion.read_confirmed_terminal("text", identity, "original")["state"] == "exhausted"
    work = ProductWorkService(text, Mock(), clock=clock)
    from services.confirmed_terminal_attempt import confirmed_chain_resolution
    with text.store.connect() as db:
        parent = text.store.runtime(db, row["_product_work_key"])
        resolution = confirmed_chain_resolution(text.store, db, parent, work._members(db, parent), clock())
    assert resolution[1], resolution
    closed = work.close(identity, "product", outcome="failed")
    assert closed["state"] == "closing" and closed["outcome"] == "failed"
    with text.store.connect() as db:
        parent = text.store.runtime(db, row["_product_work_key"])
        archive = text.store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in text.store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)


def test_two_exact_no_image_attempts_can_fail_and_archive(image_listing):
    from services.product_work import ProductWorkService
    images, completion, store, _admission, identity, digest, _proof = image_listing
    for ordinal, request_message in ((1, "child-user"), (2, "second-user")):
        child = completion.start_confirmed_terminal("image", identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=ordinal)
        with store.transaction() as db:
            row = store.read_receipt(db, "image", "admin", child["request_id"])
            row.update(status="error", error_code="NO_IMAGE_GENERATED",
                upstream_outcome="unknown", upstream_unfinished=False,
                _submission_started=True, _executing=False, _turn_reserved=False,
                _claim_id=None, _claim_until=0, request_message_id=request_message)
            store.write_receipt(db, "image", "admin", child["request_id"], row)
    assert completion.read_confirmed_terminal("image", identity, "original-image")["state"] == "exhausted"
    work = ProductWorkService(Mock(store=store), images)
    closed = work.close(identity, "product", outcome="failed")
    assert closed["state"] == "closing" and closed["outcome"] == "failed"
    with store.connect() as db:
        parent = store.runtime(db, row["_product_work_key"])
        archive = store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert work.archive_turns_ready(db, archive, receipts)


def test_late_text_original_retires_only_proven_unsent_child(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    work = ProductWorkService(text, Mock(), clock=clock)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(status="succeeded", content="late original answer", upstream_outcome="completed",
                    error_code=None, recovery_reason=None)
        text.store.write_receipt(db, "text", "admin", "original", root)
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        child.update(status="failed", upstream_outcome="not_sent", _submission_started=False,
                     upstream_submission_started=False, _executing=False, _turn_reserved=False,
                     _claim_id=None, _claim_until=0)
        text.store.write_receipt(db, "text", "admin", first["request_id"], child)
    from services.confirmed_terminal_attempt import late_original_waivers
    with text.store.connect() as db:
        parent = text.store.runtime(db, child["_product_work_key"])
        assert first["request_id"] in late_original_waivers(
            text.store, db, parent, work._members(db, parent), clock())[0]
    closed = work.close(identity, "product", outcome="completed")
    with text.store.connect() as db:
        parent = text.store.runtime(db, child["_product_work_key"])
        archive = text.store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in text.store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert closed["state"] == "closing"
        assert archive["last_request_id"] == "original"
        assert work.archive_turns_ready(db, archive, receipts)


def test_live_child_after_late_text_original_still_blocks_close(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    identity = {"id": "admin", "role": "admin", "_trusted_source": "internal:listing"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(status="succeeded", content="late original answer", upstream_outcome="completed")
        text.store.write_receipt(db, "text", "admin", "original", root)
    work = ProductWorkService(text, Mock(), clock=clock)
    with pytest.raises(Exception):
        work.close(identity, "product", outcome="completed")
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "admin", first["request_id"])["status"] == "queued"


def test_late_image_original_retires_only_proven_unsent_child(image_listing):
    from services.product_work import ProductWorkService
    images, completion, store, _admission, identity, digest, _proof = image_listing
    first = completion.start_confirmed_terminal("image", identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        child = store.read_receipt(db, "image", "admin", first["request_id"])
        child.update(status="error", upstream_outcome="not_sent", _submission_started=False,
                     upstream_submission_started=False, _executing=False, _turn_reserved=False,
                     _claim_id=None, _claim_until=0)
        store.write_receipt(db, "image", "admin", first["request_id"], child)
    work = ProductWorkService(Mock(store=store), images)
    closed = work.close(identity, "product", outcome="completed")
    with store.connect() as db:
        parent = store.runtime(db, child["_product_work_key"])
        archive = store.runtime(db, parent["archive_keys"][0])
        receipts = [r for _, _, _, r in store.receipts(db)
                    if r.get("_product_work_key") == parent["key"]]
        assert closed["state"] == "closing"
        assert archive["last_request_id"] == "original-image"
        assert work.archive_turns_ready(db, archive, receipts)


@pytest.mark.parametrize("requires_new", [False, True])
def test_late_bounded_image_original_proves_unsent_child(image_listing, requires_new):
    from services.confirmed_terminal_attempt import late_original_waivers
    from services.product_work import ProductWorkService
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=requires_new, cursor=not requires_new)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        attempt = store.read_receipt(db, "image", "admin", child["request_id"])
        attempt.update(status="error", upstream_outcome="not_sent", upstream_unfinished=False,
                       error_code="IMAGE_PREPARATION_FAILED", _submission_started=False,
                       upstream_submission_started=False, _executing=False, _turn_reserved=False,
                       _claim_id=None, _claim_until=0)
        store.write_receipt(db, "image", "admin", child["request_id"], attempt)
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        members = [(m, store.read_receipt(db, m["kind"], m["owner"], m["request_id"]))
                   for m in parent["members"]]
        waived, unsent = late_original_waivers(store, db, parent, members, 1000.0)
        assert child["request_id"] in waived & unsent
    view = completion.read_bounded_no_image(identity, "original-image")
    assert view["original_result_ready"] is True
    assert view["retired_unsent_attempt_ids"] == [child["request_id"]]
    closed = ProductWorkService(Mock(store=store), images).close(
        identity, "product", outcome="completed")
    assert closed["state"] == "closing"


def test_late_bounded_image_retire_deferred_child_after_cursor_cleared(image_listing):
    from services.product_work import ProductWorkService
    images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    admission.pacing = lambda _account, now: {"next_at": now + 1000}
    assert admission.claim_next() is None
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
    before = completion.read_bounded_no_image(identity, "original-image")
    assert before["original_result_ready"] is True
    assert before["retired_unsent_attempt_ids"] == []
    assert admission.claim_next() is None
    for _ in range(2):
        settled = completion.retire_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
        assert settled["retired_unsent_attempt_ids"] == [child["request_id"]]
    with store.connect() as db:
        saved = store.read_receipt(db, "image", "admin", child["request_id"])
        assert saved["status"] == "error"
        assert saved["error_code"] == "COMPLETION_ORIGINAL_RECOVERED"
        assert saved["upstream_outcome"] == "not_sent"
    closed = ProductWorkService(Mock(store=store), images).close(
        identity, "product", outcome="completed")
    assert closed["state"] == "closing"


def test_late_new_session_image_retire_restores_original_active_session(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert parent["retired_sessions"][-1]["request_id"] == "original-image"
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None,
                    parent_message_id="root-final")
        store.write_receipt(db, "image", "admin", "original-image", root)
    settled = completion.retire_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert settled["retired_unsent_attempt_ids"] == [child["request_id"]]
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == "original-image"
        assert parent["active_session"]["client_conversation_id"] == root["client_conversation_id"]
        assert not any(row["request_id"] == "original-image" for row in parent["retired_sessions"])
        assert parent["active_session"]["session_epoch"] > 1
    text = TextTaskService(store.path, runner=Mock(), clock=admission.clock, admission=admission)
    text.submit("admin", {"client_request_id": "followup-image-review",
                "client_conversation_id": root["client_conversation_id"],
                "provider_binding_id": root["provider_binding_id"],
                "provider_account_identity": root["provider_account_identity"],
                "conversation_id": root["conversation_id"],
                "parent_message_id": root["parent_message_id"],
                "model": "fixture-text",
                "messages": [{"role": "user", "content": "review the saved image"}],
                "product_work": {"product_ref": "product", "step_ref": "image-review"}},
                source="internal:listing")
    claim = admission.claim_next()
    assert claim and claim.request_id == "followup-image-review"
    claim.before_send()
    assert completion.retire_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)[
            "retired_unsent_attempt_ids"] == [child["request_id"]]


@pytest.mark.parametrize("archive_status,archive_event", [
    ("pending", {"archive_requested_at": 101.0}),
    ("in_flight", {"archive_claim": {"nonce": "pending", "until": 200.0}}),
    ("confirmed", {"archive_confirmed_at": 101.0}),
])
def test_late_new_session_image_retire_preserves_requested_archive(
        image_listing, archive_status, archive_event):
    _images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        parent = store.runtime(db, root["_product_work_key"])
        parent["retired_sessions"][-1].update(archive_status=archive_status, **archive_event)
        store.set_runtime(db, parent["key"], parent)
    with pytest.raises(Exception) as error:
        completion.retire_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "COMPLETION_CONFIRMED_CHAIN_CONFLICT"
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        attempt = store.read_receipt(db, "image", "admin", child["request_id"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert attempt["status"] == "queued"


def test_late_new_session_image_retire_rejects_later_member(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        attempt = store.read_receipt(db, "image", "admin", child["request_id"])
    images._submit(identity, client_task_id="later-image", mode="generate", payload={
        "prompt": "later image", "model": "gpt-image-2", "size": "1024x1024",
        "quality": "auto", "provider_binding_id": attempt["provider_binding_id"],
        "provider_account_identity": attempt["provider_account_identity"],
        "client_conversation_id": attempt["client_conversation_id"],
        "_product_work": {"product_ref": "product", "step_ref": "later-image"},
    })
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
    with pytest.raises(Exception) as error:
        completion.retire_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "COMPLETION_CONFIRMED_CHAIN_CONFLICT"
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert store.read_receipt(db, "image", "admin", child["request_id"])["status"] == "queued"


def test_late_new_session_image_retire_rejects_other_live_claim(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _legacy_image_sibling(images, identity, client="client", conversation="conversation")
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        other = store.read_receipt(db, "image", "admin", "other-image")
        other.update(status="running", _claim_id="live-other", _claim_until=2000,
                     _executing=True, _turn_reserved=True)
        store.write_receipt(db, "image", "admin", "other-image", other)
    with pytest.raises(Exception) as error:
        completion.retire_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(error.value, "code", None) == "COMPLETION_CONFIRMED_CHAIN_CONFLICT"
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert store.read_receipt(db, "image", "admin", child["request_id"])["status"] == "queued"


def test_late_new_session_image_retire_preserves_confirmed_history(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _legacy_image_sibling(images, identity, task_id="archived-image")
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        parent["retired_sessions"] = [{"request_id": "archived-image",
            "client_conversation_id": "other-client", "archive_status": "confirmed"}]
        store.set_runtime(db, parent["key"], parent)
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None, _retry_cursor=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
    completion.retire_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == "original-image"
        assert parent["retired_sessions"] == [{"request_id": "archived-image",
            "client_conversation_id": "other-client", "archive_status": "confirmed"}]
        assert store.read_receipt(db, "image", "admin", child["request_id"])["status"] == "error"


def test_new_session_epoch_follows_existing_active_epoch(image_listing):
    _images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        parent = store.runtime(db, root["_product_work_key"])
        parent["active_session"] = {"request_id": "original-image",
            "client_conversation_id": root["client_conversation_id"],
            "provider_binding_id": root["provider_binding_id"],
            "provider_account_identity": root["provider_account_identity"],
            "product_version": parent.get("version", 1), "session_epoch": 8}
        store.set_runtime(db, parent["key"], parent)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        assert parent["active_session"]["request_id"] == child["request_id"]
        assert parent["active_session"]["session_epoch"] == 9


def test_late_bounded_image_child_does_not_starve_other_product(image_listing):
    images, completion, store, admission, identity, digest, _proof = image_listing
    accounts = store.path.parent / "accounts.json"
    rows = json.loads(accounts.read_text())
    rows.append({**rows[0], "access_token": "fixture2", "account_id": "physical2",
                 "provider_account_identity": "account2", "conversation_binding_ids": ["binding2"]})
    accounts.write_text(json.dumps(rows))
    assert admission.product_capacity_limit() == 2
    _bounded_image_root(store)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        frozen = store.load_input(root["_input_ref"])
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
    other = {**frozen["payload"], "provider_binding_id": "binding2",
             "provider_account_identity": "account2", "client_conversation_id": "other-client",
             "conversation_id": "other-conversation", "parent_message_id": "other-parent",
             "_product_work": {"product_ref": "other-product", "step_ref": "image"}}
    images._submit(identity, client_task_id="other-image", mode=frozen["mode"], payload=other)
    claim = admission.claim_next()
    assert claim is not None and claim.request_id == "other-image"
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", child["request_id"])["status"] == "queued"
    settled = completion.retire_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert settled["retired_unsent_attempt_ids"] == [child["request_id"]]


def test_bounded_child_result_is_not_reported_as_original_result(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        row = store.read_receipt(db, "image", "admin", child["request_id"])
        row.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                   upstream_outcome="generated", upstream_unfinished=False)
        store.write_receipt(db, "image", "admin", child["request_id"], row)
    view = completion.read_bounded_no_image(identity, "original-image")
    assert view["original_result_ready"] is False
    assert view["retired_unsent_attempt_ids"] == []


@pytest.mark.parametrize("active_field,active_value", [
    ("_claim_id", "live-claim"), ("_submission_started", True),
    ("upstream_submission_started", True), ("_executing", True),
])
def test_late_bounded_image_retire_rejects_active_child(image_listing, active_field, active_value):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        attempt = store.read_receipt(db, "image", "admin", child["request_id"])
        attempt[active_field] = active_value
        store.write_receipt(db, "image", "admin", child["request_id"], attempt)
    with pytest.raises(Exception) as rejected:
        completion.retire_bounded_no_image(identity, "original-image",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert getattr(rejected.value, "code", None) == "COMPLETION_CONFIRMED_ATTEMPT_ACTIVE"
    with store.connect() as db:
        saved = store.read_receipt(db, "image", "admin", child["request_id"])
    assert saved["status"] == "queued"


def test_late_bounded_image_original_does_not_retire_sent_unknown_child(image_listing):
    images, completion, store, _admission, identity, digest, _proof = image_listing
    _bounded_image_root(store, requires_new=True, cursor=False)
    child = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
        attempt = store.read_receipt(db, "image", "admin", child["request_id"])
        attempt.update(status="error", upstream_outcome="unknown", upstream_unfinished=True,
                       error_code="CONVERSATION_OUTCOME_UNKNOWN", _submission_started=True,
                       _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0)
        store.write_receipt(db, "image", "admin", child["request_id"], attempt)
    view = completion.read_bounded_no_image(identity, "original-image")
    assert view["original_result_ready"] is True
    assert view["retired_unsent_attempt_ids"] == []


def test_late_bounded_image_original_retires_only_second_unsent_child(image_listing):
    from services.confirmed_terminal_attempt import late_original_waivers
    images, completion, store, admission, identity, digest, _proof = image_listing
    _bounded_image_root(store)
    first = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = admission.claim_next()
    assert context and context.request_id == first["request_id"]
    context.before_send()
    with store.transaction() as db:
        row = store.read_receipt(db, "image", "admin", first["request_id"])
        row.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                   upstream_outcome="unknown", upstream_unfinished=True,
                   _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=0,
                   request_message_id="child-user", recovery_phase="read_image_request",
                   _attempt_finished_at=100.0, _attempt_reason="ORIGINAL_IMAGE_NO_FINAL",
                   recovery_requires_new_conversation=False,
                   last_recovery_failure={"phase": "read_image_request", "type": "UnrecoverableRead",
                                          "at": 100.0, "status_code": None},
                   _retry_cursor={"conversation_id": "conversation", "request_message_id": "child-user",
                                  "retry_parent_message_id": "child-final", "observed_at": 100.0})
        store.write_receipt(db, "image", "admin", first["request_id"], row)
    second = completion.start_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    with store.transaction() as db:
        root = store.read_receipt(db, "image", "admin", "original-image")
        root.update(status="success", data=[{"b64_json": "YQ=="}], result_file_ids=["file"],
                    upstream_outcome="generated", upstream_unfinished=False,
                    error_code=None, recovery_reason=None)
        store.write_receipt(db, "image", "admin", "original-image", root)
    settled = completion.retire_bounded_no_image(identity, "original-image",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)
    assert settled["retired_unsent_attempt_ids"] == [second["request_id"]]
    with store.connect() as db:
        parent = store.runtime(db, root["_product_work_key"])
        members = [(m, store.read_receipt(db, m["kind"], m["owner"], m["request_id"]))
                   for m in parent["members"]]
        waived, unsent = late_original_waivers(store, db, parent, members, 1000.0)
    assert {first["request_id"], second["request_id"]} <= waived
    assert unsent == {second["request_id"]}
    view = completion.read_bounded_no_image(identity, "original-image")
    assert view["retired_unsent_attempt_ids"] == [second["request_id"]]

def test_original_bound_turn_with_saved_end_and_legacy_omission_is_resumable(listing):
    text, completion, clock, digest = listing
    identity = {"role": "admin", "id": "admin"}
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.pop("upstream_unfinished")
        root.update(upstream_outcome="unknown", recovery_requires_new_conversation=False)
        text.store.write_receipt(db, "text", "admin", "original", root)
    for change in (
        {"upstream_unfinished": None}, {"upstream_unfinished": 0}, {"upstream_unfinished": True},
        {"_source": "internal:other"}, {"_product_work_key": None}, {"_product_work": None},
        {"_recovery_paused": True}, {"_executing": True}, {"_turn_reserved": True},
        {"_claim_id": "active", "_claim_until": clock() + 1}, {"_upstream_terminal": False},
        {"_turn_end_evidence": None}, {"recovery_requires_new_conversation": True},
        {"_turn_end_evidence": {**root["_turn_end_evidence"], "request_message_id": "other"}},
        {"error_code": "CLAIM_CANCELLED"}, {"upstream_outcome": "not_sent"},
        {"recovery_reason": "REQUEST_MESSAGE_NOT_FOUND"}, {"content": "real answer"},
    ):
        assert saved_text_terminal_kind({**root, **change}, clock()) is None, change
    view = completion.read_confirmed_terminal("text", identity, "original")
    assert (view["state"], view["proof_kind"]) == ("eligible", "terminal_empty")
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    duplicate = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    assert duplicate["request_id"] == first["request_id"] and duplicate["existing"] is True
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        assert child["conversation_id"] == root["conversation_id"]
        assert child["provider_binding_id"] == root["provider_binding_id"]
        assert child["_product_work"] == root["_product_work"]
        assert text.store.read_receipt(db, "text", "admin", "original") == root
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 2

def test_bound_text_successor_saved_by_real_runner_can_close_product(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    identity = {"role": "admin", "id": "admin", "_trusted_source": "internal:listing"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == first["request_id"]
    text.admission.execute(context)
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        assert child["status"] == "succeeded" and child["content"] == "local answer", (
            child.get("error_code"), child.get("waiting"), child.get("upstream_outcome"))
        assert child["_submission_started"] is True and child["_executing"] is False
        assert child["upstream_unfinished"] is False
        original = text.store.read_receipt(db, "text", "admin", "original")
        assert original["status"] == "unknown" and not original.get("content")
    work = ProductWorkService(text, Mock(), clock=clock)
    assert work.close(identity, "product", outcome="completed")["state"] == "closing"

def test_original_read_persists_verified_empty_for_known_listing(listing):
    text, completion, clock, digest = listing
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        evidence = root.pop("_turn_end_evidence")
        for field in ("_upstream_terminal", "upstream_unfinished", "recovery_reason"):
            root.pop(field)
        root.update(upstream_outcome="unknown", recovery_next_at=clock() - 1,
                    recovery_requires_new_conversation=False, recovery_retryable=True)
        text.store.write_receipt(db, "text", "admin", "original", root)
    def read_exact(request):
        return {"status": "unknown", "recovery_reason": "REQUEST_RESULT_TERMINAL_EMPTY",
                **{key: request[key] for key in ("provider_binding_id", "provider_account_identity",
                   "client_conversation_id", "conversation_id")}, "_turn_end_evidence": evidence}
    text.recovery_reader = read_exact
    visible = text.recover("admin", "original")
    assert visible["status"] == "unknown" and visible["recovery_reason"] == "REQUEST_RESULT_TERMINAL_EMPTY"
    with text.store.connect() as db:
        saved = text.store.read_receipt(db, "text", "admin", "original")
        assert saved["_turn_end_evidence"] == evidence
        assert saved["upstream_unfinished"] is False and saved["_upstream_terminal"] is True
    view = completion.read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    assert (view["state"], view["proof_kind"], view["original_request_hash"]) == ("eligible", "terminal_empty", digest)

def test_bound_successor_recovers_original_result_without_new_registration(listing):
    from services.product_work import ProductWorkService
    text, completion, clock, digest = listing
    identity = {"role": "admin", "id": "admin", "_trusted_source": "internal:listing"}
    first = completion.start_confirmed_terminal("text", identity, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)
    context = text.admission.claim_next()
    assert context and context.request_id == first["request_id"]
    context.before_send()
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        child.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                     _executing=False, _turn_reserved=False, _claim_until=0, recovery_next_at=clock() - 1,
                     recovery_requires_new_conversation=False, recovery_retryable=True)
        text.store.write_receipt(db, "text", "admin", first["request_id"], child)
    def read_saved(request):
        assert request["request_id"] == first["request_id"]
        return {"status": "succeeded", "binding_status": "bound", "content": "saved child",
                **{key: request[key] for key in ("provider_binding_id", "provider_account_identity",
                   "client_conversation_id", "conversation_id")}, "parent_message_id": "answer",
                "_turn_end_evidence": {"conversation_id": request["conversation_id"],
                    "request_message_id": request["request_message_id"], "final_message_id": "answer",
                    "observed_at": clock()}}
    text.recovery_reader = read_saved
    assert text.recover("admin", first["request_id"])["status"] == "succeeded"
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", first["request_id"])
        assert child["upstream_unfinished"] is False
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone()[0] == 2
    work = ProductWorkService(text, Mock(), clock=clock)
    assert work.close(identity, "product", outcome="completed")["state"] == "closing"

def _internal_empty_doc(original):
    from test.test_unknown_turn_recovery import document
    doc = document(original)
    user = original["request_message_id"]
    end = original["_turn_end_evidence"]["final_message_id"]
    final = doc["mapping"].pop(doc["current_node"])
    final["message"]["id"] = end
    doc["mapping"][end] = final
    doc["mapping"][user]["parent"] = original.get("request_parent_message_id") or original.get("_submission_parent_message_id")
    doc.update(current_node=end, is_archived=False)
    return doc


def _run_bound_empty(listing, monkeypatch, child_id, *, change=None, late=False):
    from contextlib import nullcontext
    from copy import deepcopy
    from services import conversation_binding_service as binding
    from test.test_unknown_turn_recovery import document

    text = listing[0]
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "text", "admin", child_id)
        prior = text.store.read_receipt(db, "text", "admin", child["_supersedes_request_id"])
    doc = _internal_empty_doc(prior)
    checked = deepcopy(doc)
    if change:
        change(checked if late else doc, child)
    answer = document(child)
    answer["mapping"][child["request_message_id"]]["parent"] = checked["current_node"]
    answer["mapping"][answer["current_node"]]["message"]["content"]["parts"] = ["bound answer"]
    answer.update(is_archived=False)
    answer["mapping"].update(checked["mapping"])
    backend = Mock(text_result_check_due=False)
    backend._get_conversation.side_effect = [doc, checked, answer]
    monkeypatch.setattr(binding, "OpenAIBackendAPI", lambda **kw: backend)
    monkeypatch.setattr(binding.account_service, "get_bound_account_identity", lambda *a: prior["provider_account_identity"])
    monkeypatch.setattr(binding.account_service, "get_bound_text_access_token", lambda *a, **kw: "fixture")
    monkeypatch.setattr(binding.account_service, "conversation_binding_lock", lambda *a: nullcontext())
    monkeypatch.setattr(binding.account_service, "mark_text_used", lambda *a: None)
    calls = []

    def events(actual, **kw):
        actual.text_request_parent_message_id = kw["parent_message_id"]
        actual.text_pre_send_check(object())
        current_request.get().before_send()
        calls.append((kw["conversation_id"], kw["parent_message_id"], actual.text_request_message_id))
        yield {"type": "conversation.delta", "conversation_id": prior["conversation_id"], "delta": "bound answer"}

    monkeypatch.setattr(binding, "conversation_events", events)
    monkeypatch.setattr(text, "runner", binding.ConversationBindingService().complete_text)
    context = text.admission.claim_next()
    assert context and context.request_id == child_id
    text.admission.execute(context)
    with text.store.connect() as db:
        current = text.store.read_receipt(db, "text", "admin", child_id)
    return current, calls, backend._get_conversation.call_count


def _register_first_bound(listing):
    _, completion, _, digest = listing
    return completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=1)["request_id"]


def test_internal_bound_empty_turn_can_continue_after_its_actual_user_node(listing, monkeypatch):
    child_id = _register_first_bound(listing)
    child, calls, reads = _run_bound_empty(listing, monkeypatch, child_id)
    assert calls == [("conversation", "final", child["request_message_id"])], (child.get("error_code"), reads)
    assert reads == 3 and child["status"] == "succeeded" and child["content"] == "bound answer"
    assert child["_submission_started"] is True
    assert _register_first_bound(listing) == child_id
    assert listing[0].admission.claim_next() is None

@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("drift", ["answer", "advanced", "successor", "archived", "foreign",
                                   "unfinished", "fork", "duplicate", "reparented"])
def test_internal_bound_empty_rechecks_before_sending(listing, monkeypatch, drift, late):
    child_id = _register_first_bound(listing)

    def change(doc, child):
        mapping = doc["mapping"]
        if drift == "answer":
            mapping["final"]["message"]["content"]["parts"] = ["late original"]
        elif drift == "advanced":
            doc["current_node"] = "elsewhere"
        elif drift == "successor":
            outgoing = child["request_message_id"]
            mapping[outgoing] = {"parent": "other", "message": {"id": outgoing, "author": {"role": "user"}}}
        elif drift == "archived":
            doc["is_archived"] = True
        elif drift == "foreign":
            doc["conversation_id"] = "other"
        elif drift == "unfinished":
            mapping["final"]["message"]["end_turn"] = False
        elif drift == "fork":
            mapping["other"] = {"parent": "final", "message": {"id": "other"}}
        elif drift == "duplicate":
            mapping["other"] = {**mapping["final"], "parent": "other-parent"}
        else:
            mapping["request"]["parent"] = "other-parent"

    current, calls, reads = _run_bound_empty(listing, monkeypatch, child_id, change=change, late=late)
    assert not calls and current["_submission_started"] is False
    assert reads == 1 + int(late)
    assert current["status"] == "failed" and current["upstream_outcome"] == "not_sent"
    with listing[0].store.connect() as db:
        previous = listing[0].store.read_receipt(db, "text", "admin", "original")
        assert previous["request_message_id"] == "request" and previous["_submission_started"] is True


def test_internal_bound_empty_second_attempt_uses_first_attempt_as_its_parent(listing, monkeypatch):
    text, completion, _, digest = listing
    first = _register_first_bound(listing)
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", first)
        child.update(receipt(), request_message_id=child["request_message_id"],
                     _turn_end_evidence={"conversation_id": "conversation",
                         "request_message_id": child["request_message_id"],
                         "final_message_id": "second-final", "observed_at": 100.0})
        text.store.write_receipt(db, "text", "admin", first, child)
    second = completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
        expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)["request_id"]
    done, calls, reads = _run_bound_empty(listing, monkeypatch, second)
    assert calls == [("conversation", "second-final", done["request_message_id"])]
    assert done["status"] == "succeeded" and reads == 3 and text.admission.claim_next() is None

def _old_guard_failure(listing, monkeypatch):
    from services.conversation_binding_service import ConversationBindingError
    text, _, clock, _ = listing
    cid = _register_first_bound(listing)

    def reject_before_send(*args, **kw):
        raise ConversationBindingError("existing original", code="CHAT_SUPERSEDE_ORIGINAL_FOUND")

    monkeypatch.setattr(text, "runner", reject_before_send)
    claim = text.admission.claim_next()
    assert claim and claim.request_id == cid
    text.admission.execute(claim)
    with text.store.transaction() as db:
        child = text.store.read_receipt(db, "text", "admin", cid)
        assert child["status"] == "failed" and child["upstream_outcome"] == "not_sent"
        assert child["error_code"] == "CHAT_SUPERSEDE_ORIGINAL_FOUND"
        root = text.store.read_receipt(db, "text", "admin", "original")
        root.update(recovery_next_at=clock.now - 1, upstream_outcome="unknown",
                    recovery_requires_new_conversation=False, recovery_attempt=57)
        text.store.write_receipt(db, "text", "admin", "original", root)
    return child


def _reread_original(listing, monkeypatch, *, scheduled=True, answer=None):
    from services.conversation_binding_service import ConversationBindingService
    text, _, clock, _ = listing
    seen = []

    def read(r):
        assert r["request_id"] == "original"
        seen.append(r["request_id"])
        doc = _internal_empty_doc(r)
        if answer is not None:
            doc["mapping"]["final"]["message"]["content"]["parts"] = [answer]
        result = ConversationBindingService()._read_text_request_result(None, r, document=doc)
        for key in ("_retry_cursor", "_turn_end_evidence", "_empty_reply_evidence"):
            if key in result:
                result[key]["observed_at"] = clock.now
        return result

    monkeypatch.setattr(text, "recovery_reader", read)
    if scheduled == "worker":
        import threading
        done, outputs = threading.Event(), []

        def recover(owner, request_id):
            try:
                outputs.append(text.read(owner, request_id, _scheduled_recovery=True))
            finally:
                done.set()

        text.admission.recoveries["text"] = recover
        text.admission.recover_one(background=True)
        assert done.wait(3)
        result, = outputs
    else:
        result = text.read("admin", "original", _scheduled_recovery=scheduled)
    assert seen == ["original"]
    return result


def test_internal_bound_empty_resumes_only_existing_never_sent_child(listing, monkeypatch):
    text, _, clock, _ = listing
    before = _old_guard_failure(listing, monkeypatch)
    cid = before["request_id"]
    recovered = _reread_original(listing, monkeypatch, scheduled="worker")
    assert recovered["status"] == "unknown"
    with text.store.connect() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        assert root["_turn_end_evidence"]["observed_at"] == clock.now
        current = text.store.read_receipt(db, "text", "admin", cid)
        assert current["status"] == "queued"
        assert current["_execution_timeline"][:-1] == before["_execution_timeline"]
        assert current["_execution_timeline"][-1]["prior_error"] == "CHAT_SUPERSEDE_ORIGINAL_FOUND"
        for field in ("request_message_id", "_input_ref", "_confirmed_terminal_successor",
                      "_product_work_key", "provider_account_identity", "conversation_id"):
            assert current[field] == before[field]
    assert _register_first_bound(listing) == cid
    done, calls, reads = _run_bound_empty(listing, monkeypatch, cid)
    assert calls == [("conversation", "final", before["request_message_id"])]
    assert done["status"] == "succeeded" and reads == 3
    view = listing[1].read_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original")
    assert view["state"] == "result_ready" and not view["original_result_ready"]
    assert view["attempts"][0] == {"status": "succeeded", "submission_state": "started",
                                   "ordinal": 1, "request_id": cid, "result_ready": True}
    assert view["attempts"][1]["status"] == "not_found"
    clock.now += 301
    _reread_original(listing, monkeypatch)
    assert text.admission.claim_next() is None
    with text.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests WHERE owner='admin'").fetchone() == (2,)
        assert text.store.read_receipt(db, "text", "admin", cid)["status"] == "succeeded"

@pytest.mark.parametrize("case", [
    "ordinary_read", "late_result", "parent_paused", "released", "closed", "foreign_session", "newer_member",
    "not_confirmed", "different_parent", "different_error", "no_input", "different_hash", "made_send",
    "uncertain_send", "sent_timeline", "held", "cancelled", "recovery_paused", "claimed",
    "already_requeued", "other_account", "wrong_work", "other_request", "public", "no_fresh_empty",
])
def test_internal_bound_empty_refuses_ineligible_historical_child(listing, monkeypatch, case):
    text, _, clock, _ = listing
    before = _old_guard_failure(listing, monkeypatch)
    cid = before["request_id"]
    with text.store.transaction() as db:
        parent = text.store.runtime(db, before["_product_work_key"])
        child = text.store.read_receipt(db, "text", "admin", cid)
        if case == "parent_paused":
            parent["admission_control"]["state"] = "paused"
        elif case == "released":
            parent["admission_control"]["slot_held"] = False
        elif case == "closed":
            parent.update(state="closed", slot_held=False)
        elif case == "foreign_session":
            parent["active_session"] = {"client_conversation_id": "another"}
        elif case == "newer_member":
            parent["members"].append({**parent["members"][-1], "request_id": "another"})
        elif case == "not_confirmed":
            child.pop("_confirmed_terminal_successor")
        elif case == "different_parent":
            child["_submission_parent_message_id"] = "other"
        elif case == "different_error":
            child["error_code"] = "CHAT_TERMINAL_EMPTY_UNVERIFIED"
        elif case == "no_input":
            child.pop("_input_ref")
        elif case == "different_hash":
            db.execute("UPDATE requests SET request_hash='other' WHERE owner='admin' AND id=?", (cid,))
        elif case == "made_send":
            child["_submission_started"] = True
        elif case == "uncertain_send":
            child["_last_sent_sequence"] = 0
        elif case == "sent_timeline":
            child["_execution_timeline"].append({"stage": "send_call_started", "at": clock.now})
        elif case == "held":
            child["_send_hold"] = True
        elif case == "cancelled":
            child["_product_unsent_cancelled"] = True
        elif case == "recovery_paused":
            child["_recovery_paused"] = True
        elif case == "claimed":
            child.update(_claim_id="live", _claim_until=clock.now + 300)
        elif case == "already_requeued":
            child["_execution_timeline"].append({"stage": "known_unsent_resumed", "at": clock.now})
        elif case == "other_account":
            child["provider_account_identity"] = "other"
        elif case == "wrong_work":
            child["_product_work_key"] = "other"
        elif case == "other_request":
            child["_supersedes_request_id"] = "other"
        elif case == "public":
            child["_public_session_ref"] = "external"
        elif case == "no_fresh_empty":
            from services import conversation_binding_service as binding
            monkeypatch.setattr(binding, "_empty_reply_evidence", lambda *a: None)
        text.store.write_receipt(db, "text", "admin", cid, child)
        text.store.set_runtime(db, parent["key"], parent)
    result = _reread_original(listing, monkeypatch, scheduled=case != "ordinary_read",
                              answer="recovered" if case == "late_result" else None)
    if case == "late_result":
        assert result["status"] == "succeeded" and result["content"] == "recovered"
    with text.store.connect() as db:
        saved = text.store.read_receipt(db, "text", "admin", cid)
        assert saved == child
    assert text.admission.claim_next() is None


def _image_after_empty_reply(listing, monkeypatch, tmp_path, later=3, ordinal=1):
    from datetime import datetime, timezone
    from services.image_task_service import ImageTaskService

    text, completion, clock, digest = listing
    child_id = _register_first_bound(listing)
    if ordinal == 2:
        with text.store.transaction() as db:
            first = text.store.read_receipt(db, "text", "admin", child_id)
            first.update(receipt(), request_message_id=first["request_message_id"],
                         _turn_end_evidence={"conversation_id": "conversation",
                             "request_message_id": first["request_message_id"],
                             "final_message_id": "second-empty", "observed_at": 100.0})
            text.store.write_receipt(db, "text", "admin", child_id, first)
        child_id = completion.start_confirmed_terminal("text", {"role": "admin", "id": "admin"}, "original",
            expected_original_request_hash=digest, max_extra_requests=2, ordinal=2)["request_id"]
    child, calls, _ = _run_bound_empty(listing, monkeypatch, child_id)
    assert len(calls) == 1 and child["status"] == "succeeded"
    assert child["content"] == "bound answer"
    # The binding service timestamps actual turn evidence using wall time.
    clock.now = time.time()
    with text.store.connect() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
    previous = child
    keys = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
            "conversation_id", "parent_message_id")
    for name in ("second-review", "attributes", "description")[:later]:
        def runner(body, on_cursor):
            current_request.get().before_send()
            return {"content": "accepted", "parent_message_id": body["client_request_id"] + "-answer",
                    "upstream_outcome": "completed", "upstream_unfinished": False, "_upstream_terminal": True}

        body = text.store.load_input(root["_input_ref"])
        body.update({k: previous[k] for k in keys})
        body.update(client_request_id=name, product_work={**child["_product_work"], "step_ref": name})
        monkeypatch.setattr(text, "runner", runner)
        text.submit("admin", body, source="internal:listing")
        claim = text.admission.claim_next()
        assert claim and claim.request_id == name
        text.admission.execute(claim)
        with text.store.connect() as db:
            previous = text.store.read_receipt(db, "text", "admin", name)
        assert previous["status"] == "succeeded"
    text.admission.accounts.update_account("fixture", {
        "limits_progress": [{"feature_name": "image_gen", "remaining": 99}],
        "capacity_observed_at": datetime.now(timezone.utc).isoformat()})
    images = ImageTaskService(tmp_path / "images.json", admission=text.admission, store=text.store)
    images.submit_generation({"id": "admin", "role": "admin", "_trusted_source": "internal:listing"},
        client_task_id="next-image", prompt="frozen image", model="gpt-image-2", size="1024x1024",
        **{k: previous[k] for k in keys}, product_work={**child["_product_work"], "step_ref": "main-image"})
    claim = text.admission.claim_next()
    assert claim and claim.request_id == "next-image"
    return claim, child_id


@pytest.mark.parametrize("later,ordinal", [(3, 1), (0, 1), (3, 2)])
def test_next_image_after_saved_empty_reply_continuation(listing, monkeypatch, tmp_path, later, ordinal):
    from services.request_context import AdmissionLost

    claim, child_id = _image_after_empty_reply(listing, monkeypatch, tmp_path, later, ordinal)
    store = listing[0].store
    with store.connect() as db:
        before = [store.read_receipt(db, "text", "admin", rid) for rid in ("original", child_id)]
    claim.before_send_with_marker()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", "next-image")["_submission_started"] is True
        assert before == [store.read_receipt(db, "text", "admin", rid) for rid in ("original", child_id)]
    with pytest.raises(AdmissionLost):
        claim.before_send_with_marker()


@pytest.mark.parametrize("change", [
    "original_live", "original_late", "child_held", "reply_missing", "wrong_cursor", "unverified_end",
    "bad_marker", "wrong_binding", "wrong_step", "bad_sequence", "missing_input", "changed_tail",
    "unknown_elsewhere", "parent_paused", "wrong_image", "duplicate", "changed_origin",
    "second_child", "missing_marker", "hash_drift", "changed_frozen_input", "new_lease", "paused_tail",
])
def test_image_guard_rechecks_empty_reply_chain_at_send(listing, monkeypatch, tmp_path, change):
    from services.request_context import AdmissionLost

    claim, child_id = _image_after_empty_reply(listing, monkeypatch, tmp_path)
    store = listing[0].store
    with store.transaction() as db:
        root = store.read_receipt(db, "text", "admin", "original")
        child = store.read_receipt(db, "text", "admin", child_id)
        parent = store.runtime(db, root["_product_work_key"])
        if change == "original_live":
            root.update(_executing=True, _turn_reserved=True)
        elif change == "original_late":
            root["content"] = "late answer"
        elif change == "child_held":
            child["_send_hold"] = True
        elif change == "reply_missing":
            child["content"] = ""
        elif change == "wrong_cursor":
            child["_submission_parent_message_id"] = "another-turn"
        elif change == "unverified_end":
            child["_turn_end_evidence"]["observed_at"] = listing[2]() + 60
        elif change == "bad_marker":
            child["_confirmed_terminal_successor"]["root_input_hash"] = "mismatched"
        elif change == "wrong_binding":
            child["provider_binding_id"] = "other-binding"
        elif change == "wrong_step":
            child["_product_work"]["step_ref"] = "other-step"
        elif change == "bad_sequence":
            child["_sequence"] = root["_sequence"]
        elif change == "missing_input":
            child.pop("_input_ref")
        elif change == "changed_tail":
            tail = store.read_receipt(db, "text", "admin", "attributes")
            tail["_submission_parent_message_id"] = "different"
            store.write_receipt(db, "text", "admin", "attributes", tail)
        elif change == "unknown_elsewhere":
            other = {**root, "request_id": "other", "_product_work_key": "another-product"}
            store.insert_text_request(db, "admin", "other", "foreign", other)
            assert store.read_receipt(db, "text", "admin", "other") == other
        elif change == "parent_paused":
            parent["admission_control"]["state"] = "paused"
        elif change == "wrong_image":
            image = store.read_receipt(db, "image", "admin", "next-image")
            image["parent_message_id"] = "unrelated"
            store.write_receipt(db, "image", "admin", "next-image", image)
        elif change == "duplicate":
            parent["members"].append(dict(parent["members"][1]))
        elif change == "changed_origin":
            root["_turn_end_evidence"]["request_message_id"] = "other"
        elif change == "second_child":
            other = {**child, "request_id": "conflicting-child"}
            store.insert_text_request(db, "admin", "conflicting-child", "foreign", other)
        elif change == "missing_marker":
            child.pop("_confirmed_terminal_successor")
        elif change == "hash_drift":
            child["_supersedes_input_hash"] = "wrong"
        elif change == "changed_frozen_input":
            body = store.load_input(child["_input_ref"])
            body["messages"][0]["content"] = "another request"
            child["_input_ref"] = store.save_input(body)
        elif change == "new_lease":
            root.update(_claim_id="busy", _claim_until=listing[2]() + 10)
        elif change == "paused_tail":
            tail = store.read_receipt(db, "text", "admin", "description")
            tail["_recovery_paused"] = True
            store.write_receipt(db, "text", "admin", "description", tail)
        store.write_receipt(db, "text", "admin", "original", root)
        store.write_receipt(db, "text", "admin", child_id, child)
        store.set_runtime(db, parent["key"], parent)
    with pytest.raises(AdmissionLost):
        claim.before_send_with_marker()
    with store.connect() as db:
        assert store.read_receipt(db, "image", "admin", "next-image")["_submission_started"] is False


def _failed_read_after_terminal(root):
    end = root["_turn_end_evidence"]
    root.update(recovery_reason=None, recovery_error_code="RECOVERY_READ_FAILED",
                recovery_phase="conversation_detail", recovery_requires_new_conversation=False,
                upstream_outcome="unknown", upstream_unfinished=False,
                _empty_reply_evidence={**end, "observed_at": end["observed_at"] + 0.00004,
                                       "retry_parent_message_id": "retry-parent"})


def test_saved_empty_after_read_failure_claims_original_image_once(listing, monkeypatch, tmp_path):
    from services import product_work
    from services.request_context import AdmissionLost

    text, _, clock, _ = listing
    blocked, child = _image_after_empty_reply(listing, monkeypatch, tmp_path)
    with monkeypatch.context() as prior:
        prior.setattr(product_work, "image_follows_saved_empty_retry", lambda *args: False)
        with pytest.raises(AdmissionLost, match="conversation is occupied"):
            blocked.before_send_with_marker()
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "text", "admin", "original")
        _failed_read_after_terminal(root)
        text.store.write_receipt(db, "text", "admin", "original", root)
        before = text.store.read_receipt(db, "text", "admin", child)
        assert before["status"] == "succeeded"
    clock.now += 2
    claim = text.admission.claim_next()
    assert claim and claim.request_id == "next-image"
    claim.before_send_with_marker()
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "admin", child) == before
        assert text.store.read_receipt(db, "text", "admin", "original") == root
        image = text.store.read_receipt(db, "image", "admin", "next-image")
        assert sum(t["stage"] == "send_call_started" for t in image["_execution_timeline"]) == 1
    with pytest.raises(AdmissionLost):
        claim.before_send_with_marker()


@pytest.mark.parametrize("change", [
    "source", "work", "public", "other_error", "read_phase", "nonempty", "reason", "changed_chat",
    "empty_absent", "empty_other", "end_other", "bad_request", "future", "paused", "unfinished",
    "new_chat", "live_reader", "live_send", "nontext", "expired_parent", "old_output",
])
def test_saved_empty_after_read_failure_requires_both_exact_proofs(change):
    root = dict(receipt(), _source="internal:listing", _product_work_key="key",
                _product_work={"product_ref": "product", "step_ref": "review"})
    _failed_read_after_terminal(root)
    assert not saved_text_terminal_kind(root, 101)
    assert saved_text_terminal_kind(root, 101, saved_successor=True) == "terminal_empty"
    if change == "source":
        root["_source"] = "other"
    elif change == "work":
        root.pop("_product_work_key")
    elif change == "public":
        root["_public_session_ref"] = "other"
    elif change == "other_error":
        root["recovery_error_code"] = "RECOVERY_INVALID_RESULT"
    elif change == "read_phase":
        root["recovery_phase"] = "submission"
    elif change == "nonempty":
        root["content"] = "saved"
    elif change == "reason":
        root["recovery_reason"] = "REQUEST_RESULT_NOT_FOUND"
    elif change == "changed_chat":
        root["_empty_reply_evidence"]["conversation_id"] = "other"
    elif change == "empty_absent":
        root.pop("_empty_reply_evidence")
    elif change == "empty_other":
        root["_empty_reply_evidence"]["final_message_id"] = "other"
    elif change == "end_other":
        root["_turn_end_evidence"]["final_message_id"] = "other"
    elif change == "bad_request":
        root["_empty_reply_evidence"]["request_message_id"] = "other"
    elif change == "future":
        root["_empty_reply_evidence"]["observed_at"] = 103
    elif change == "paused":
        root["_recovery_paused"] = True
    elif change == "unfinished":
        root["upstream_unfinished"] = True
    elif change == "new_chat":
        root["recovery_requires_new_conversation"] = True
    elif change == "live_reader":
        root["recovery_claim_id"] = "reader"
    elif change == "live_send":
        root["_turn_reserved"] = True
    elif change == "nontext":
        root["result"] = {"type": "non_text"}
    elif change == "expired_parent":
        root["_empty_reply_evidence"]["retry_parent_message_id"] = "request"
    elif change == "old_output":
        root["upstream_outcome"] = "completed"
    assert not saved_text_terminal_kind(root, 101, saved_successor=True)
