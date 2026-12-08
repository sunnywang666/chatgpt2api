from services.confirmed_terminal_attempt import attempt_id, saved_text_terminal_kind
from services.generation_completion import GenerationCompletionService
from services.text_task_service import TextTaskService
from services.request_context import current_request
from test.test_pool_admission import Clock, build
from unittest.mock import Mock
import json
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


@pytest.fixture
def listing(tmp_path):
    (tmp_path / "accounts.json").write_text(json.dumps([{
        "access_token": "fixture", "account_id": "physical", "provider_account_identity": "account",
        "conversation_binding_ids": ["binding"], "type": "Plus", "status": "正常",
        "quota": 99, "source_type": "web",
    }]))
    clock = Clock()
    _, store, admission = build(tmp_path, clock)
    def runner(_body, _on_cursor):
        current_request.get().before_send()
        return {"content": "local answer", "parent_message_id": "answer"}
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
