"""A saved product turn can continue on a different physical account once."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import ai
from services.account_service import account_service, AccountService
from services.conversation_binding_service import ConversationBindingError, ConversationBindingService
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService
from services.request_context import current_request
from services.text_task_service import TextTaskService
from services.work_lifecycle import WorkLifecycleError
from test.test_pool_admission import Clock, build


@pytest.fixture
def h(tmp_path, monkeypatch, request):
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        {"access_token": "old-token", "account_id": "old-physical", "provider_account_identity": "old-account",
         "conversation_binding_ids": ["old-binding"], "type": "Plus", "status": "正常",
         "source_type": "web", "capacity_observed_at": now},
        {"access_token": "new-token", "account_id": "new-physical", "provider_account_identity": "new-account",
         "conversation_binding_ids": ["new-binding"], "type": "Plus", "status": "正常",
         "source_type": "web", "capacity_observed_at": now},
    ]
    (tmp_path / "accounts.json").write_text(json.dumps(rows))
    clock = Clock()
    accounts, store, admission = build(tmp_path, clock)
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1000.0, None)
                        if identity == "new-account" else ("model_not_listed", 1000.0, None))
    monkeypatch.setattr(account_service, "text_successor_targets", accounts.text_successor_targets)
    monkeypatch.setattr(account_service, "admission_accounts", accounts.admission_accounts)
    monkeypatch.setattr(account_service, "admission_transaction", accounts.admission_transaction)
    monkeypatch.setattr(account_service, "resolve_public_chat_account", accounts.resolve_public_chat_account)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", accounts.inspect_bound_text_model_account)
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("new-binding", "new-account") if kw == {
                            "text_model": "fixture-model", "requested_account_identity": "new-account"} else None)
    def runner(body, on_cursor):
        current_request.get().before_send()
        on_cursor({"conversation_id": "new-chat", "parent_message_id": "new-answer"})
        return {"content": "new answer", "conversation_id": "new-chat", "parent_message_id": "new-answer"}
    service = TextTaskService(store.path, runner=runner, clock=clock, admission=admission)
    admission.register("text", lambda ctx, body: service._run(ctx.owner, ctx.request_id, body))
    first = {"client_request_id": "first", "client_conversation_id": "old-client", "model": "fixture-model",
             "provider_binding_id": "old-binding", "provider_account_identity": "old-account",
             "messages": [{"role": "user", "content": "source facts"}],
             "product_work": {"product_ref": "one-product", "step_ref": getattr(request, "param", "recognition")}}
    service.submit("owner", first, source="internal:listing")
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", "first")
        receipt.update(status="succeeded", upstream_outcome="completed", content="saved recognition",
                       conversation_id="old-chat", parent_message_id="old-answer",
                       _submission_started=True, _upstream_terminal=True,
                       _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "first", receipt)
        digest = db.execute("SELECT request_hash FROM requests WHERE id='first'").fetchone()[0]
    context = {"request_id": "first", "input_hash": digest,
               "result_sha256": hashlib.sha256(b"saved recognition").hexdigest()}
    target = AccountService.pool_account_ref(rows[1])
    return service, store, target, digest, context


def payload(target, digest, context, *, step="copy"):
    return {"client_request_id": "child", "original_input_hash": digest,
            "target_account_ref": target, "context_refs": [context],
            "product_work": {"product_ref": "one-product", "step_ref": step},
            "messages": [{"role": "user", "content": "saved recognition\nproduce remaining copy"}]}


def test_unavailable_original_switches_one_product_session_without_rewriting_it(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account") if kw == {
                            "text_model": "fixture-model", "requested_account_identity": "old-account"} else None)
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", _upstream_terminal=False,
            _attempt_reason="ORIGINAL_RESULT_INCOMPLETE", _attempt_finished_at=service._now(),
            recovery_next_at=None)
        store.write_receipt(db, "text", "owner", "first", original)
    before = service.read_account_handoff("owner", "first", source="internal:listing")
    assert before["mode"] == "unavailable_new_session"
    assert before["targets"][0]["target_account_ref"] == original_ref
    retained = service.read_retained_input("owner", "first", source="internal:listing")
    assert retained["request_id"] == "first"
    assert retained["input_hash"] == before["original_input_hash"] == digest
    assert retained["input"]["product_work"] == {"product_ref": "one-product", "step_ref": "recognition"}
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "frozen source and current recognition step"}],
        "mode": "unavailable_new_session",
        "expected_product_work_version": before["expected_product_work_version"]}
    accepted = service.submit_account_handoff("owner", "first", body, source="internal:listing")
    assert accepted["request_id"] == "child"
    product = ProductWorkService(service, None, clock=service.clock)
    view = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}, "one-product")
    assert view["active_session"]["request_id"] == "child"
    assert view["retired_sessions"] == [{"request_id": "first", "archive_status": "pending"}]
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first")["status"] == "unknown"
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
        from services import product_work
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_SESSION_RETIRED"):
            product_work.before_send(store, db, store.read_receipt(db, "text", "owner", "first"))
    existing = service.read_account_handoff("owner", "first", source="internal:listing")
    assert existing["existing"]["request_id"] == "child"
    with pytest.raises(ConversationBindingError, match="product version changed"):
        service.submit_account_handoff("owner", "first",
            {**body, "expected_product_work_version": view["version"] + 1}, source="internal:listing")
    with pytest.raises(ConversationBindingError, match="account handoff already exists"):
        service.submit_account_handoff("owner", "first",
            {**body, "client_request_id": "another"}, source="internal:listing")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
        assert store.read_receipt(db, "text", "owner", "first")["status"] == "unknown"
    readback = service.read_account_handoff("owner", "first", source="internal:listing")
    assert readback["existing"]["request_id"] == "child"
    assert product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                       "one-product")["active_session"]["request_id"] == "child"
    from services.conversation_binding_service import conversation_binding_service
    archives = []
    def archive(receipt, archived):
        archives.append((receipt["request_id"], archived))
        if len(archives) == 1:
            raise RuntimeError("archive response lost")
        return {"archived": archived}
    monkeypatch.setattr(conversation_binding_service, "set_archived", archive)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
        product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                      "one-product", expected_version=view["version"])
    pending = product.archive_retired_session(
        {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
        "one-product", "first", view["version"])
    assert pending["retired_sessions"][0]["archive_status"] == "pending"
    archived = product.archive_retired_session(
        {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
        "one-product", "first", view["version"])
    assert archives == [("first", True), ("first", True)]
    assert archived["retired_sessions"] == [{"request_id": "first", "archive_status": "confirmed"}]
    closed = product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                           "one-product", expected_version=view["version"])
    assert closed["state"] == "closing"


def test_one_completed_original_no_result_read_can_switch_without_terminalizing(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account") if kw == {
                            "text_model": "fixture-model", "requested_account_identity": "old-account"} else None)
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content")
        original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", upstream_unfinished=True, _upstream_terminal=False,
            _turn_reserved=True, recovery_attempt=0)
        store.write_receipt(db, "text", "owner", "first", original)
    service.recovery_reader = lambda receipt: {
        "status": "unknown", "binding_status": "unknown",
        "provider_binding_id": "old-binding", "provider_account_identity": "old-account",
        "client_conversation_id": "old-client", "conversation_id": "old-chat",
        "recovery_reason": "REQUEST_RESULT_NOT_FOUND"}
    finished = service.read("owner", "first")
    assert finished["status"] == "unknown" and finished["upstream_outcome"] == "unknown"
    with store.connect() as db:
        original = store.read_receipt(db, "text", "owner", "first")
    assert original["recovery_attempt"] == 1
    assert original["_turn_reserved"] is False
    assert original["_attempt_reason"] == "ORIGINAL_RESULT_NO_FINAL"
    assert original["upstream_unfinished"] is True
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
        assert store.read_receipt(db, "text", "owner", "first") == original
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "saved source and current step"}],
        "mode": "unavailable_new_session",
        "expected_product_work_version": prepared["expected_product_work_version"]}
    accepted = service.submit_account_handoff("owner", "first", body, source="internal:listing")
    assert accepted["request_id"] == "child"
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        child = store.read_receipt(db, "text", "owner", "child")
        assert old["status"] == "unknown" and old["upstream_outcome"] == "unknown"
        assert child["_supersedes_request_id"] == "first"
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
        assert store.read_receipt(db, "text", "owner", "first")["status"] == "unknown"

    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    view = product.get(identity, "one-product")
    archived = product.archive_retired_session(identity, "one-product", "first", view["version"])
    assert archived["retired_sessions"][0]["archive_status"] == "confirmed"
    closed = product.close(identity, "one-product", expected_version=view["version"])
    assert closed["state"] == "closing"


@pytest.mark.parametrize("registered_before_running", [False, True])
def test_later_running_original_read_revokes_no_final_handoff(
        h, monkeypatch, registered_before_running):
    service, store, _target, digest, _context = h
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content")
        original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        upstream_outcome="unknown", upstream_unfinished=True,
                        _upstream_terminal=False, _turn_reserved=True, recovery_attempt=0)
        store.write_receipt(db, "text", "owner", "first", original)

    def read_no_result(receipt):
        request_id = receipt["request_message_id"]
        document = {"conversation_id": "old-chat", "current_node": request_id,
                    "mapping": {request_id: {"parent": receipt.get("request_parent_message_id"),
                        "message": {"id": request_id, "author": {"role": "user"},
                                    "content": {"content_type": "text", "parts": ["source facts"]}}}}}
        result = ConversationBindingService._read_text_request_result(None, receipt, document=document)
        assert result["recovery_reason"] == "REQUEST_RESULT_NOT_FOUND"
        return result

    service.recovery_reader = read_no_result
    service.read("owner", "first")
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "saved source and current step"}],
        "mode": "unavailable_new_session",
        "expected_product_work_version": prepared["expected_product_work_version"]}
    claim = None
    if registered_before_running:
        service.submit_account_handoff("owner", "first", body, source="internal:listing")
        claim = service.admission.claim_next()
        assert claim is not None and claim.request_id == "child"

    service.clock.now += 60

    def read_running(receipt):
        document = {"conversation_id": "old-chat", "current_node": "active",
                    "mapping": {"active": {"message": {"id": "active",
                        "author": {"role": "assistant"}, "status": "in_progress",
                        "content": {"content_type": "text", "parts": ["thinking"]}}}}}
        result = ConversationBindingService._read_text_request_result(None, receipt, document=document)
        assert result["status"] == "running"
        assert result["recovery_reason"] == "REQUEST_RESULT_INCOMPLETE"
        return result

    service.recovery_reader = read_running
    service.read("owner", "first", _explicit_ended_recheck=True)
    with store.connect() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        assert original["status"] == "unknown" and original["upstream_outcome"] == "unknown"
        assert original["recovery_reason"] == "REQUEST_RESULT_INCOMPLETE"
        assert original.get("_attempt_reason") is None
        assert original.get("_attempt_finished_at") is None
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == (
            2 if registered_before_running else 1)
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")
    if registered_before_running:
        service.admission.execute(claim)
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "child")["_submission_started"] is False
    else:
        with pytest.raises(ConversationBindingError):
            service.submit_account_handoff("owner", "first", body, source="internal:listing")


@pytest.mark.parametrize("result,read_attempted,active_sender,error,reason", [
    ({"status": "unknown"}, False, False, "UPSTREAM_OUTCOME_UNKNOWN", "REQUEST_RESULT_NOT_FOUND"),
    ({"status": "running"}, True, False, "UPSTREAM_OUTCOME_UNKNOWN", "REQUEST_RESULT_NOT_FOUND"),
    ({"status": "unknown"}, True, True, "UPSTREAM_OUTCOME_UNKNOWN", "REQUEST_RESULT_NOT_FOUND"),
    ({"status": "unknown"}, True, False, "RECOVERY_READ_FAILED", "REQUEST_RESULT_NOT_FOUND"),
    ({"status": "unknown"}, True, False, "UPSTREAM_OUTCOME_UNKNOWN", "REQUEST_MESSAGE_NOT_FOUND"),
    ({"status": "running"}, True, False, "UPSTREAM_OUTCOME_UNKNOWN", "REQUEST_RESULT_INCOMPLETE"),
])
def test_one_read_handoff_rejects_cached_active_or_unfinished_transport(
        h, result, read_attempted, active_sender, error, reason):
    service, store, _target, _digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content")
        original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", _upstream_terminal=False,
            _turn_reserved=True, recovery_claim_id="reader", recovery_attempt=1,
            recovery_claimed_at=service._now(), recovery_lease_until=service._now() + 30,
            _executing=active_sender, _claim_id="sender" if active_sender else None,
            _claim_until=service._now() + 30 if active_sender else None)
        store.write_receipt(db, "text", "owner", "first", original)
    service._finish_recovery("owner", "first", "reader",
        recovered={**result, "binding_status": "unknown",
                   "provider_binding_id": "old-binding", "provider_account_identity": "old-account",
                   "client_conversation_id": "old-client", "conversation_id": "old-chat"},
        error_code=error, phase="read_text_result",
        recovery_reason=reason, original_result_get_attempted=read_attempted,
        observed_read_status=result["status"])
    with store.connect() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        assert original.get("_attempt_finished_at") is None
        assert original["_turn_reserved"] is True
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")


def test_unavailable_session_does_not_move_to_another_account(h, monkeypatch):
    service, store, target, digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", original)
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["targets"] == []
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_: pytest.fail("a different account must not be bound"))
    with pytest.raises(ConversationBindingError, match="target account unavailable"):
        service.submit_account_handoff("owner", "first", {
            "client_request_id": "child", "original_input_hash": digest,
            "target_account_ref": target, "context_refs": [],
            "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
            "messages": [{"role": "user", "content": "frozen current step"}],
            "mode": "unavailable_new_session", "expected_product_work_version": 1},
            source="internal:listing")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_unavailable_first_turn_exports_its_frozen_unbound_input(h):
    service, store, _target, _digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        frozen = store.load_input(original["_input_ref"])
        for field in ("provider_binding_id", "provider_account_identity",
                      "conversation_id", "parent_message_id"):
            frozen.pop(field, None)
        original["_input_ref"] = store.save_input(frozen)
        original.pop("content", None)
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", original)
        digest = service._submission_identity("owner", frozen)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "owner", "first"))
    exported = service.read_retained_input("owner", "first", source="internal:listing")
    assert exported == {"protocol": "task-input-v1", "kind": "text", "request_id": "first",
                        "input_hash": digest, "input": frozen}
    assert service.read_account_handoff("owner", "first", source="internal:listing")[
        "original_input_hash"] == digest
    with pytest.raises(ConversationBindingError) as foreign:
        service.read_retained_input("foreign", "first", source="internal:listing")
    assert foreign.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("_attempt_finished_at", None)
        store.write_receipt(db, "text", "owner", "first", original)
    with pytest.raises(ConversationBindingError) as unavailable:
        service.read_retained_input("owner", "first", source="internal:listing")
    assert unavailable.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original["_attempt_finished_at"] = service._now()
        original["_product_work"] = {"product_ref": "different", "step_ref": "recognition"}
        store.write_receipt(db, "text", "owner", "first", original)
    with pytest.raises(ConversationBindingError) as wrong_work:
        service.read_retained_input("owner", "first", source="internal:listing")
    assert wrong_work.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original["_product_work"] = frozen["product_work"]
        wrong_binding = {**frozen, "provider_account_identity": "different-account"}
        original["_input_ref"] = store.save_input(wrong_binding)
        store.write_receipt(db, "text", "owner", "first", original)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (service._submission_identity("owner", wrong_binding)[1], "owner", "first"))
    with pytest.raises(ConversationBindingError) as wrong_binding_result:
        service.read_retained_input("owner", "first", source="internal:listing")
    assert wrong_binding_result.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original["_input_ref"] = store.save_input(frozen)
        store.write_receipt(db, "text", "owner", "first", original)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   ("0" * 64, "owner", "first"))
    with pytest.raises(ConversationBindingError) as wrong_hash:
        service.read_retained_input("owner", "first", source="internal:listing")
    assert wrong_hash.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_unavailable_first_turn_accepts_frozen_null_cursor_without_rebinding(h):
    service, store, _target, _digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        frozen = store.load_input(original["_input_ref"])
        for field in ("provider_binding_id", "provider_account_identity",
                      "conversation_id", "parent_message_id"):
            frozen[field] = None
        original["_input_ref"] = store.save_input(frozen)
        for field in ("content", "result", "data", "conversation_id", "parent_message_id"):
            original.pop(field, None)
        original.update(status="failed", error_code="RESULT_UNRECOVERABLE",
                        upstream_outcome="unknown", _upstream_terminal=False,
                        _submission_started=True, _executing=False, _turn_reserved=False,
                        recovery_reason="REQUEST_CONVERSATION_SCAN_INCOMPLETE",
                        recovery_attempt=1, recovery_no_result_reads=3)
        store.write_receipt(db, "text", "owner", "first", original)
        digest = service._submission_identity("owner", frozen)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "owner", "first"))
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["original_input_hash"] == digest
    exported = service.read_retained_input("owner", "first", source="internal:listing")
    assert exported["input"] == frozen
    assert exported["input_hash"] == digest
    assert all(exported["input"][field] is None for field in (
        "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id"))

    for field, value in (("conversation_id", "not-a-null-cursor"),
                         ("provider_binding_id", "different-binding")):
        changed = {**frozen, field: value}
        with store.transaction() as db:
            original = store.read_receipt(db, "text", "owner", "first")
            original["_input_ref"] = store.save_input(changed)
            store.write_receipt(db, "text", "owner", "first", original)
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                       (service._submission_identity("owner", changed)[1], "owner", "first"))
        with pytest.raises(ConversationBindingError) as denied:
            service.read_retained_input("owner", "first", source="internal:listing")
        assert denied.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"


def test_incomplete_scan_remains_handoff_eligible_after_later_read_failure(h):
    service, store, _target, digest, _context = h
    from services.conversation_binding_service import ConversationBindingService

    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        candidate = "synthetic-conversation"
        original.update(
            status="failed", error_code="RESULT_UNRECOVERABLE",
            upstream_outcome="unknown", _upstream_terminal=False,
            _submission_started=True, _executing=False, _turn_reserved=False,
            recovery_reason=None, recovery_error_code="RECOVERY_READ_FAILED",
            recovery_phase="conversation_anchor", recovery_attempt=4,
            recovery_no_result_reads=3, _execution_wait_ended_at=service._now(),
            recovery_last_read_error={"phase": "conversation_anchor", "category": "timeout",
                "http_status": None, "retry_after_seconds": None, "candidate_ref": None},
        )
        original["_recovery_conversation_scan"] = {
            "identity": ConversationBindingService._recovery_scan_identity(original),
            "conversation_ids": [candidate], "next_offset": 1, "coverage_complete": False,
            "time_order_valid": False, "last_update_time": None, "next_index": 0,
            "matches": [], "page_anchor": {"offset": 0, "ids": [candidate]},
            "failed_reads": {candidate: {"code": "RECOVERY_READ_FAILED", "attempts": 1,
                "next_at": 0, "error": {"phase": "conversation_detail", "category": "timeout",
                    "http_status": None, "retry_after_seconds": None,
                    "candidate_ref": hashlib.sha256(candidate.encode()).hexdigest()[:16]}}},
        }
        store.write_receipt(db, "text", "owner", "first", original)

    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["original_input_hash"] == digest
    retained = service.read_retained_input("owner", "first", source="internal:listing")
    assert retained["input_hash"] == digest
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1

    for error_code, phase, category in (
        ("RECOVERY_READ_FAILED", "conversation_detail", "http"),
        ("RECOVERY_TRANSPORT_FAILED", "conversation_detail", "transport"),
    ):
        with store.transaction() as db:
            changed = store.read_receipt(db, "text", "owner", "first")
            changed["recovery_error_code"] = error_code
            changed["recovery_phase"] = phase
            changed["recovery_last_read_error"] = {
                "phase": phase, "category": category,
                "http_status": 502 if category == "http" else None,
                "retry_after_seconds": None, "candidate_ref": None,
            }
            store.write_receipt(db, "text", "owner", "first", changed)
        assert service.read_account_handoff("owner", "first", source="internal:listing")[
            "mode"] == "unavailable_new_session"
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", "first", original)

    # The original persisted scan format predates coverage/page fields. Its
    # typed reason remains valid when the frozen request identity still agrees.
    with store.transaction() as db:
        changed = store.read_receipt(db, "text", "owner", "first")
        changed["recovery_reason"] = "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
        changed["_recovery_conversation_scan"] = {
            "identity": changed["_recovery_conversation_scan"]["identity"],
            "conversation_ids": [candidate], "next_index": 0, "matches": [],
        }
        store.write_receipt(db, "text", "owner", "first", changed)
    assert service.read_account_handoff("owner", "first", source="internal:listing")[
        "mode"] == "unavailable_new_session"
    with store.transaction() as db:
        store.write_receipt(db, "text", "owner", "first", original)

    for change in ("different_identity", "typed_reason_wrong_identity",
                   "no_anchor", "no_failed_reads", "complete", "typed_reason_complete",
                   "different_reason", "active_claim", "late_content"):
        with store.transaction() as db:
            changed = store.read_receipt(db, "text", "owner", "first")
            if change in {"different_identity", "typed_reason_wrong_identity"}:
                changed["_recovery_conversation_scan"]["identity"]["request_message_id"] = "other"
                if change == "typed_reason_wrong_identity":
                    changed["recovery_reason"] = "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
            elif change == "no_anchor":
                changed["_recovery_conversation_scan"].pop("page_anchor")
            elif change == "no_failed_reads":
                changed["_recovery_conversation_scan"].pop("failed_reads")
            elif change == "complete":
                changed["_recovery_conversation_scan"]["coverage_complete"] = True
            elif change == "typed_reason_complete":
                changed["_recovery_conversation_scan"]["coverage_complete"] = True
                changed["recovery_reason"] = "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
            elif change == "different_reason":
                changed["recovery_reason"] = "REQUEST_MESSAGE_NOT_FOUND"
            elif change == "active_claim":
                changed["recovery_claim_id"] = "live-claim"
                changed["recovery_lease_until"] = service._now() + 30
            else:
                changed["content"] = "late original answer"
            store.write_receipt(db, "text", "owner", "first", changed)
        with pytest.raises(ConversationBindingError) as denied:
            service.read_account_handoff("owner", "first", source="internal:listing")
        assert denied.value.code == "CHAT_ACCOUNT_HANDOFF_INVALID"
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", "first", original)
    from services.text_account_handoff import _unavailable_session
    assert not _unavailable_session({**original, "status": "succeeded",
        "content": "late original answer", "upstream_outcome": "completed",
        "_upstream_terminal": True}, service._now())


def test_incomplete_scan_head_restart_keeps_bounded_handoff_qualification(h):
    service, store, _target, digest, _context = h
    from services.conversation_binding_service import ConversationBindingService

    candidates = [f"synthetic-conversation-{index}" for index in range(22)]
    failed_reads = {candidate: {
        "code": "RECOVERY_READ_FAILED", "attempts": 1, "next_at": 0,
        "error": {"phase": "conversation_detail", "category": "timeout",
                  "http_status": None, "retry_after_seconds": None,
                  "candidate_ref": hashlib.sha256(candidate.encode()).hexdigest()[:16]},
    } for candidate in candidates}
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="failed", error_code="RESULT_UNRECOVERABLE",
                        upstream_outcome="unknown", _upstream_terminal=False,
                        _submission_started=True, _executing=False, _turn_reserved=False,
                        recovery_reason=None, recovery_error_code="RECOVERY_READ_FAILED",
                        recovery_phase="conversation_list", recovery_attempt=3440,
                        recovery_no_result_reads=12, _execution_wait_ended_at=service._now())
        original["_recovery_conversation_scan"] = {
            "identity": ConversationBindingService._recovery_scan_identity(original),
            "conversation_ids": candidates, "next_offset": 0,
            "coverage_complete": False, "time_order_valid": False,
            "last_update_time": None, "next_index": 0, "matches": [],
            "restart_from_head": True, "failed_reads": failed_reads,
        }
        store.write_receipt(db, "text", "owner", "first", original)
    assert ConversationBindingService._validated_recovery_scan(
        original, original["_recovery_conversation_scan"]["identity"])["failed_reads"] == failed_reads
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["original_input_hash"] == digest
    assert service.read_retained_input("owner", "first", source="internal:listing")[
        "input_hash"] == digest
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1

    for change in ("wrong_identity", "complete_scan", "no_failed_reads",
                   "no_restart_or_anchor", "active_claim", "late_answer"):
        with store.transaction() as db:
            changed = store.read_receipt(db, "text", "owner", "first")
            if change == "wrong_identity":
                changed["_recovery_conversation_scan"]["identity"]["request_message_id"] = "other"
            elif change == "complete_scan":
                changed["_recovery_conversation_scan"]["coverage_complete"] = True
            elif change == "no_failed_reads":
                changed["_recovery_conversation_scan"].pop("failed_reads")
            elif change == "no_restart_or_anchor":
                changed["_recovery_conversation_scan"].pop("restart_from_head")
            elif change == "active_claim":
                changed["recovery_claim_id"] = "reader"
                changed["recovery_lease_until"] = service._now() + 30
            else:
                changed["content"] = "late original answer"
            store.write_receipt(db, "text", "owner", "first", changed)
        with pytest.raises(ConversationBindingError) as denied:
            service.read_account_handoff("owner", "first", source="internal:listing")
        assert denied.value.code == "CHAT_ACCOUNT_HANDOFF_INVALID"
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", "first", original)


def test_later_failed_read_keeps_scan_reason_without_terminalizing_original(h):
    service, store, _target, _digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(
            status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", _upstream_terminal=False,
            _submission_started=True, _executing=False, _turn_reserved=False,
            recovery_reason="REQUEST_CONVERSATION_SCAN_INCOMPLETE",
            recovery_no_result_reads=3, recovery_attempt=4,
            recovery_claim_id="reader", recovery_lease_until=service._now() + 30,
            conversation_id="old-chat", request_message_id="old-request",
        )
        store.write_receipt(db, "text", "owner", "first", original)
    service._finish_recovery(
        "owner", "first", "reader", error_code="RECOVERY_READ_FAILED",
        phase="conversation_detail", original_result_get_attempted=True,
        read_error={"phase": "conversation_detail", "category": "http",
                    "http_status": 502, "retry_after_seconds": None, "candidate_ref": None},
    )
    with store.connect() as db:
        saved = store.read_receipt(db, "text", "owner", "first")
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
    assert saved["recovery_reason"] == "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
    assert saved["recovery_error_code"] == "RECOVERY_READ_FAILED"
    assert saved["recovery_last_read_error"]["http_status"] == 502
    assert saved["status"] == "unknown" and saved["upstream_outcome"] == "unknown"
    assert saved.get("_upstream_terminal") is False and not saved.get("content")


@pytest.mark.parametrize("step", [
    "direct-listing.content.main-image-review:first",
    "direct-listing.content.copy:first",
    "direct-listing.gallery.review:first",
])
def test_unreadable_parent_allows_same_request_handoff_for_listing_text(h, step):
    service, store, _target, _digest, _context = h
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        parent = store.runtime(db, original["_product_work_key"])
        parent["members"][0]["step_ref"] = step
        store.set_runtime(db, parent["key"], parent)
        original.pop("content", None)
        original["_product_work"]["step_ref"] = step
        original.update(
            status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome=None, _upstream_terminal=None,
            _submission_started=True, _executing=False, _turn_reserved=False,
            conversation_id="old-chat", parent_message_id="old-parent",
            request_parent_message_id="old-parent", _submission_parent_message_id="old-parent",
            request_message_id="old-request", recovery_reason="REQUEST_PARENT_MISMATCH",
            recovery_error_code="CONVERSATION_BINDING_MISMATCH",
            recovery_phase="conversation_detail", recovery_attempt=4,
            recovery_last_read_error={"phase": "conversation_detail", "category": "other",
                "http_status": None, "retry_after_seconds": None, "candidate_ref": None,
                "observed_parent_ref": hashlib.sha256(b"different-parent").hexdigest()[:16],
                "expected_parent_present": False, "submission_parent_present": False},
        )
        body = store.load_input(original["_input_ref"])
        body["product_work"]["step_ref"] = step
        body["conversation_id"] = "old-chat"
        body["parent_message_id"] = "old-parent"
        original["_input_ref"] = store.save_input(body)
        store.write_receipt(db, "text", "owner", "first", original)
        digest = service._submission_identity("owner", body)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "owner", "first"))

    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["original_input_hash"] == digest
    assert service.read_retained_input("owner", "first", source="internal:listing")["input"] == body
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1

    with store.transaction() as db:
        changed = store.read_receipt(db, "text", "owner", "first")
        changed["recovery_last_read_error"]["observed_parent_ref"] = hashlib.sha256(
            b"old-parent").hexdigest()[:16]
        store.write_receipt(db, "text", "owner", "first", changed)
    assert service.read_account_handoff("owner", "first", source="internal:listing")[
        "mode"] == "unavailable_new_session"
    with store.transaction() as db:
        store.write_receipt(db, "text", "owner", "first", original)

    for change in ("wrong_step", "expected_parent_exists", "submission_parent_exists",
                   "bad_diagnostic", "wrong_phase", "wrong_category", "wrong_reason",
                   "active_claim", "late_content"):
        with store.transaction() as db:
            changed = store.read_receipt(db, "text", "owner", "first")
            if change == "wrong_step":
                changed["_product_work"]["step_ref"] = "unrelated-step"
            elif change == "expected_parent_exists":
                changed["recovery_last_read_error"]["expected_parent_present"] = True
            elif change == "submission_parent_exists":
                changed["recovery_last_read_error"]["submission_parent_present"] = True
            elif change == "bad_diagnostic":
                changed["recovery_last_read_error"]["observed_parent_ref"] = "wrong-shape"
            elif change == "wrong_phase":
                changed["recovery_last_read_error"]["phase"] = "conversation_anchor"
            elif change == "wrong_category":
                changed["recovery_last_read_error"]["category"] = "timeout"
            elif change == "wrong_reason":
                changed["recovery_reason"] = "CONVERSATION_REQUEST_NOT_FOUND"
            elif change == "active_claim":
                changed["recovery_claim_id"] = "live-claim"
                changed["recovery_lease_until"] = service._now() + 30
            else:
                changed["content"] = "late original answer"
            store.write_receipt(db, "text", "owner", "first", changed)
        with pytest.raises(ConversationBindingError) as denied:
            service.read_account_handoff("owner", "first", source="internal:listing")
        assert denied.value.code in {"CHAT_ACCOUNT_HANDOFF_INVALID",
                                     "CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT"}
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", "first", original)
    from services.text_account_handoff import _unavailable_session
    assert not _unavailable_session({**original, "status": "succeeded",
        "content": "late original answer", "upstream_outcome": "completed",
        "_upstream_terminal": True}, service._now())


def _parent_read(h, *, parent_present=False, active=False):
    service, store, *_ = h
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "first")
        row.pop("content")
        row.pop("upstream_outcome")
        step = "direct-listing.content.main-image-review:first"
        parent = store.runtime(db, row["_product_work_key"])
        parent["members"][0]["step_ref"] = step
        store.set_runtime(db, parent["key"], parent)
        row["_product_work"]["step_ref"] = step
        body = store.load_input(row["_input_ref"])
        body["product_work"]["step_ref"] = step
        body.update(conversation_id="old-chat", parent_message_id="expected")
        row["_input_ref"] = store.save_input(body)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (service._submission_identity("owner", body)[1], "owner", "first"))
        row.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                   _upstream_terminal=False, parent_message_id="expected",
                   request_parent_message_id="expected", _submission_parent_message_id="expected",
                   recovery_attempt=320, recovery_no_result_reads=0)
        store.write_receipt(db, "text", "owner", "first", row)
    user = row["request_message_id"]
    mapping = {
        user: {"parent": "other", "message": {"id": user, "author": {"role": "user"}}},
        "reply": {"parent": user, "message": {"id": "reply", "author": {"role": "assistant"},
            "status": "in_progress" if active else "finished_successfully",
            "end_turn": not active, "channel": "final",
            "content": {"content_type": "text", "parts": ["answer"]}}},
    }
    if parent_present:
        mapping["expected"] = {"message": None}
    calls = []
    def read(receipt):
        calls.append(receipt["request_id"])
        return ConversationBindingService._read_text_request_result(None, receipt, document={
            "conversation_id": "old-chat", "current_node": "reply", "mapping": mapping})
    service.recovery_reader = read
    return calls, mapping, user


@pytest.mark.parametrize("parent_present", [False, True])
def test_parent_mismatch_stops_only_automatic_reads_and_can_adopt_late_answer(h, parent_present):
    service, store, *_ = h
    calls, mapping, user = _parent_read(h, parent_present=parent_present)
    result = service.read("owner", "first")
    assert result["recovery_reason"] == "REQUEST_PARENT_MISMATCH"
    assert result["recovery_no_result_reads"] == 0 and result["status"] == "unknown"
    assert not result.get("content") and result.get("upstream_outcome") is None
    assert result["execution"]["attempt_state"] == result["execution"]["wait_state"] == "ended"
    assert result["execution"]["last_checked_at"] == service._now()
    assert result["execution"]["resources"]["conversation"] == "protected"
    assert result["recovery_next_at"] is None
    assert result["recovery_automatic_stopped"] and result["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    with store.connect() as db:
        from services.text_account_handoff import _unavailable_session
        row = store.read_receipt(db, "text", "owner", "first")
        assert _unavailable_session(row, service._now()) is (not parent_present)
        assert row["parent_message_id"] == "expected" and row["_upstream_terminal"] is False
    service.clock.now += 3600
    restarted = TextTaskService(store.path, runner=service.runner, clock=service.clock,
                                recovery_reader=service.recovery_reader, admission=service.admission)
    service.admission.recoveries["text"] = lambda *_: pytest.fail("automatic retry after stop")
    service.admission.recover_one()
    assert restarted.read("owner", "first")["status"] == "unknown" and calls == ["first"]
    assert restarted.recover("owner", "first")["status"] == "unknown" and calls == ["first"]
    mapping[user]["parent"] = "expected"
    late = restarted.recover("owner", "first", explicit_ended_recheck=True)
    assert late["status"] == "succeeded" and late["content"] == "answer"
    assert "recovery_automatic_stopped" not in late
    assert restarted.read("owner", "first")["content"] == "answer" and calls == ["first", "first"]
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
        assert not _unavailable_session(store.read_receipt(db, "text", "owner", "first"), service._now())


@pytest.mark.parametrize("change", ["active", "sender", "wrong_conversation", "read_error",
                                    "reserved", "paused", "unfinished", "reader"])
def test_parent_read_does_not_stop_live_or_unverified_turn(h, change):
    service, store, *_ = h
    calls, mapping, user = _parent_read(h, active=change == "active")
    if change == "sender":
        service._update("owner", "first", _claim_id="live", _claim_until=service._now() + 60, _executing=True)
    elif change == "reserved":
        service._update("owner", "first", _turn_reserved=True)
    elif change == "paused":
        service._update("owner", "first", _recovery_paused=True)
    elif change == "reader":
        service._update("owner", "first", recovery_claim_id="active", recovery_lease_until=service._now() + 60)
    elif change == "unfinished":
        service._update("owner", "first", upstream_unfinished=True)
    elif change == "wrong_conversation":
        service.recovery_reader = lambda row: ConversationBindingService._read_text_request_result(
            None, row, document={"conversation_id": "other-chat", "mapping": mapping})
    elif change == "read_error":
        def unavailable(row):
            raise TimeoutError()
        service.recovery_reader = unavailable
    result = service.read("owner", "first")
    assert result["status"] == "unknown" and not result.get("recovery_automatic_stopped")
    assert result["execution"]["attempt_state"] == "active" and result["recovery_no_result_reads"] == 0
    if change in {"reader", "paused"}:
        assert calls == []
    if change == "unfinished":
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "first", source="internal:listing")
        return
    with store.connect() as db:
        from services.text_account_handoff import _unavailable_session
        assert not _unavailable_session(store.read_receipt(db, "text", "owner", "first"), service._now())


def _review_thought(mapping, user):
    mapping["thought"] = {"parent": user, "message": {
        "id": "thought", "author": {"role": "assistant"}, "status": "in_progress",
        "end_turn": False, "content": {"content_type": "thoughts", "thoughts": []}}}
    mapping["reply"]["parent"] = "thought"


@pytest.mark.parametrize("change", ["completed", "live_final", "tool", "fork", "later_user",
                                    "not_current", "no_proof", "partial", "other_step", "duplicate_user", "duplicate_final"])
def test_mismatched_review_stale_ancestor_needs_unique_finished_current_turn(h, change):
    from services.text_account_handoff import _unavailable_session
    service, store, *_ = h
    calls, mapping, user = _parent_read(h)
    service.runner = lambda *_a, **_k: pytest.fail("must never generate")
    assert service.read("owner", "first")["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    _review_thought(mapping, user)
    if change == "live_final":
        mapping["reply"]["message"].update(status="in_progress", end_turn=False)
    elif change == "tool":
        mapping["thought"]["message"]["author"]["role"] = "tool"
    elif change == "fork":
        mapping["fork"] = {"parent": user, "message": {**mapping["thought"]["message"], "id": "fork"}}
    elif change == "later_user":
        mapping["next"] = {"parent": "reply", "message": {"id": "next", "author": {"role": "user"}}}
    elif change == "not_current":
        def read(row):
            calls.append(row["request_id"])
            return ConversationBindingService._read_text_request_result(None, row, document={
                "conversation_id": "old-chat", "current_node": "thought", "mapping": mapping})
        service.recovery_reader = read
    elif change == "no_proof":
        mapping["reply"]["message"].pop("end_turn")
    elif change == "partial":
        mapping["reply"]["message"].update(status="finished_partial_completion", end_turn=False, recipient="all")
    elif change in {"duplicate_user", "duplicate_final"}:
        mapping["alias"] = {"message": mapping[user if change == "duplicate_user" else "reply"]["message"]}
    elif change == "other_step":
        service._update("owner", "first", _product_work={"step_ref": "direct-listing.content.copy:first"})
    result = service.recover("owner", "first", explicit_ended_recheck=True)
    assert calls == ["first", "first"]
    assert result["status"] == "unknown" and result["recovery_no_result_reads"] == 0
    assert not result.get("content") and result["recovery_reason"] == "REQUEST_PARENT_MISMATCH"
    with store.connect() as db:
        saved = store.read_receipt(db, "text", "owner", "first")
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
    assert not saved.get("_upstream_terminal") and not saved.get("_turn_end_evidence")
    assert _unavailable_session(saved, service._now()) is (change == "completed")
    if change == "completed":
        assert result["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
        assert result["recovery_last_read_error"]["expected_parent_present"] is False
    else:
        assert not result.get("recovery_automatic_stopped") and not saved.get("recovery_last_read_error")
        assert saved["recovery_phase"] == "read_text_request"


def test_missing_review_original_explicit_read_only_recovers_late_exact_reply(h):
    service, store, *_ = h
    calls, mapping, user = _parent_read(h)
    service.runner = lambda *_a, **_kw: pytest.fail("must never generate")
    service._update("owner", "first", status="failed", error_code="RESULT_UNRECOVERABLE",
                    upstream_outcome="unknown", _submission_started=False,
                    _attempt_reason="ORIGINAL_REQUEST_MESSAGE_NOT_FOUND", _attempt_finished_at=service._now(),
                    recovery_reason=None, recovery_error_code="RECOVERY_READ_FAILED", recovery_attempt=4)
    original = mapping.pop(user)
    assert service.read("owner", "first")["recovery_stop_reason"] == "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
    assert calls == []
    missing = service.recover("owner", "first", explicit_ended_recheck=True)
    assert missing["recovery_reason"] == "REQUEST_MESSAGE_NOT_FOUND" and calls == ["first"]
    assert missing["upstream_outcome"] == "unknown" and not missing.get("content")
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")
    mapping[user] = {**original, "parent": "expected"}
    service.clock.now += 3600
    late = service.recover("owner", "first", explicit_ended_recheck=True)
    assert late["status"] == "succeeded" and late["content"] == "answer"
    assert calls == ["first", "first"]
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_mismatch_recheck_cannot_use_old_empty_budget_or_authorize_a_live_branch(h):
    service, store, *_ = h
    calls, mapping, user = _parent_read(h)
    service.clock.now += 3600
    service._update("owner", "first", upstream_outcome=None, recovery_no_result_reads=3)
    observed = service.recover("owner", "first", allow_unrecoverable_retry=True)
    assert observed["status"] == "unknown" and observed["recovery_no_result_reads"] == 3
    assert observed["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    mapping["reply"]["message"].update(status="in_progress", end_turn=False)
    live = service.recover("owner", "first", explicit_ended_recheck=True)
    assert "recovery_automatic_stopped" not in live and live["execution"]["attempt_state"] == "active"
    assert calls == ["first", "first"]
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")


@pytest.mark.parametrize("previous", ["ORIGINAL_RESULT_NO_FINAL", "ORIGINAL_RESULT_INCOMPLETE"])
def test_live_parent_mismatch_supersedes_earlier_idle_evidence(h, previous):
    service, store, *_ = h
    _parent_read(h, active=True)
    service._update("owner", "first", upstream_outcome="unknown", _attempt_reason=previous,
                    _attempt_finished_at=service._now(), _result_last_checked_at=service._now())
    result = service.recover("owner", "first", explicit_ended_recheck=True)
    assert result["execution"]["attempt_state"] == "active"
    assert result["recovery_reason"] == "REQUEST_PARENT_MISMATCH"
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")


def test_advanced_recheck_replaces_mismatch_without_adopting_later_answer(h):
    from test.test_stalled_text_diagnostics import external_continuation
    service, store, *_ = h
    _, mapping, user = _parent_read(h)
    assert service.read("owner", "first")["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    mapping[user]["parent"] = "expected"
    document = external_continuation({"conversation_id": "old-chat", "current_node": "reply", "mapping": mapping})
    service.recovery_reader = lambda row: ConversationBindingService._read_text_request_result(
        None, row, document=document)
    result = service.recover("owner", "first", explicit_ended_recheck=True)
    assert result["status"] == "unknown" and not result.get("content")
    assert result["recovery_reason"] == "REQUEST_CONVERSATION_ADVANCED"
    assert "recovery_automatic_stopped" not in result and result["execution"]["wait_state"] == "ended"
    with store.connect() as db:
        row = store.read_receipt(db, "text", "owner", "first")
        assert row["_completed_successor_evidence"]["successor_final_message_id"] == "external-final"
        assert not row.get("_attempt_finished_at")


def _parent_handoff(h, monkeypatch):
    service, store, *_ = h
    calls, mapping, user = _parent_read(h)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding", lambda **_: ("old-binding", "old-account"))
    service.read("owner", "first")
    first = service.read_account_handoff("owner", "first", source="internal:listing")
    assert first["mode"] == "unavailable_new_session" and len(first["targets"]) == 1
    retained = service.read_retained_input("owner", "first", source="internal:listing")
    assert first["original_input_hash"] == retained["input_hash"]
    body = {"client_request_id": "child", "original_input_hash": retained["input_hash"],
            "target_account_ref": first["targets"][0]["target_account_ref"], "context_refs": [],
            "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.content.main-image-review:child"},
            "messages": [{"role": "user", "content": "review"}], "mode": first["mode"],
            "expected_product_work_version": first["expected_product_work_version"]}
    def submit():
        return service.submit_account_handoff("owner", "first", body, source="internal:listing")
    return service, store, calls, mapping, user, body, submit


def _twice_refused_review(h, monkeypatch):
    from unittest.mock import patch
    service, store, _, _, _, _, submit = _parent_handoff(h, monkeypatch)
    key = "handoff_unsent_failed_resume_at"
    eligible = "handoff_unsent_resume_eligible"

    def snapshot():
        return service.read_snapshot("owner", "child", include_manual_result=True)

    def reject_before_send():
        claim = service.admission.claim_next()
        assert claim and claim.request_id == "child" and key not in snapshot()
        refusal = ConversationBindingError("preflight rejected", code="CHAT_ACCOUNT_HANDOFF_INVALID")
        with patch.object(TextTaskService, "_validate_supersede", side_effect=refusal):
            service.admission.execute(claim)
        with store.connect() as db:
            child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "failed" and child["upstream_outcome"] == "not_sent"
        assert child["_submission_started"] is False and not child.get("send_count")
        assert key not in snapshot() and eligible not in snapshot()  # outstanding execution lease
        assert submit()["status"] == "failed"  # existing acknowledgement, no requeue
        service.clock.now = child["_claim_until"] + 1
        return child

    assert submit()["existing"] is False
    reject_before_send()
    before = snapshot()
    assert before.get(eligible) is True
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "blocked")
    assert eligible not in snapshot()
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    resumed_at = service._now()
    assert submit()["status"] == "queued"  # discard the acknowledgement
    assert key not in snapshot()
    child = reject_before_send()
    after = snapshot()
    assert eligible not in after and submit()["status"] == "failed"
    assert service.admission.claim_next() is None
    return service, store, child, before, after, resumed_at


def test_registered_review_rechecks_original_without_creating_another_child(h, monkeypatch):
    service, store, calls, mapping, user, body, submit = _parent_handoff(h, monkeypatch)
    assert submit()["existing"] is False
    claim = service.admission.claim_next()
    assert claim.request_id == "child"
    service.runner = lambda *_a, **_kw: pytest.fail("must never generate")
    mapping["reply"]["message"].update(status="in_progress", end_turn=False)
    live = service.recover("owner", "first", explicit_ended_recheck=True)
    assert not live.get("recovery_automatic_stopped")
    service.admission.execute(claim)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
    assert child["error_code"] == "CHAT_ACCOUNT_HANDOFF_INVALID"
    assert child["upstream_outcome"] == "not_sent" and child["_submission_started"] is False
    service.clock.now += 3600
    assert not service.read_snapshot("owner", "child").get("handoff_unsent_resume_eligible")
    _review_thought(mapping, user)
    mapping["reply"]["message"].update(status="finished_successfully", end_turn=True)
    assert service.read("owner", "first")["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    existing = service.read_account_handoff("owner", "first", source="internal:listing")
    assert existing["targets"] == [] and existing["existing"]["request_id"] == "child"
    assert service.read_snapshot("owner", "child")["handoff_unsent_resume_eligible"] is True
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
        assert store.read_receipt(db, "text", "owner", "child") == child
    assert calls == ["first"] * 3


def test_unsent_handoff_snapshot_distinguishes_rejection_after_actual_requeue(h, monkeypatch):
    service, store, child, before, after, resumed_at = _twice_refused_review(h, monkeypatch)
    key = "handoff_unsent_failed_resume_at"
    assert before["execution"] == after["execution"]
    assert key not in before and after.get(key) == resumed_at
    assert service.read_snapshot("owner", "child")[key] == resumed_at
    assert key not in service.read_snapshot("other-owner", "child")
    assert key not in service._public({**child, key: 9})
    with store.transaction() as db:
        timeline = child["_execution_timeline"]
        tail = {**child, "_execution_timeline": timeline[-2:]}
        assert service._local_read_projection(db, "owner", "", tail, service._now())[key] == resumed_at
        for change in ({"_execution_timeline": timeline[-1:]},
                       {"_execution_timeline": timeline[:-1]},
                       {"_execution_timeline": [*timeline, timeline[-2]]},
                       {"_execution_timeline": [*timeline, {"stage": "send_call_started"}]},
                       {"_recovery_paused": True}, {"_send_hold": True},
                       {"upstream_outcome": "unknown"}, {"_submission_started": True},
                       {"content": "late answer", "status": "succeeded"}):
            altered = {**child, key: 9, **change}
            projected = service._local_read_projection(db, "owner", "", altered, service._now())
            assert key not in projected and "handoff_unsent_resume_eligible" not in projected
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


def test_failed_review_close_requires_current_consumed_event_and_preserves_receipts(h, monkeypatch):
    from api import product_works
    service, store, child, _, after, _ = _twice_refused_review(h, monkeypatch)
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **k: identity)
    monkeypatch.setattr(product_works, "trusted_source", lambda *_: "internal:listing")
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: product)
    app = FastAPI()
    app.include_router(product_works.create_router())
    proof = {"request_id": "child", "resumed_at": after["handoff_unsent_failed_resume_at"]}
    args = {"product_ref": "one-product", "results_saved": True,
            "outcome": "failed", "expected_version": 1, "failed_review_resume": proof}
    with TestClient(app) as client:
        def close(**kw):
            return client.post("/api/product-works/close", json={**args, **kw})
        for change in ({"failed_review_resume": None}, {"outcome": "completed"},
                       {"expected_version": 2}, {"expected_version": None},
                       {"failed_review_resume": {**proof, "resumed_at": 1}},
                       {"failed_review_resume": {**proof, "request_id": "stale"}}):
            assert close(**change).status_code == 409
        with store.connect() as db:
            old = store.read_receipt(db, "text", "owner", "first")
            parent = store.runtime(db, child["_product_work_key"])
        for receipt, change in (
                (old, {"content": "late", "status": "succeeded", "upstream_outcome": "completed"}),
                (old, {"upstream_unfinished": True}), (old, {"_recovery_paused": True}),
                (old, {"recovery_claim_id": "active", "recovery_lease_until": service._now()+5}),
                (child, {"provider_account_identity": "different"}), (child, {"_submission_started": True}),
                (child, {"_send_hold": True}), (child, {"send_count": 1}),
                (child, {"status": "succeeded", "content": "late"})):
            with store.transaction() as db:
                store.write_receipt(db, "text", "owner", receipt["request_id"], {**receipt, **change})
            assert close().status_code == 409
            with store.transaction() as db:
                store.write_receipt(db, "text", "owner", receipt["request_id"], receipt)
        for change in ({"members": [*parent["members"], parent["members"][0]]},
                       {"admission_control": {"state": "paused", "version": 1, "slot_held": False}}):
            with store.transaction() as db:
                store.set_runtime(db, parent["key"], {**parent, **change})
            assert close().status_code == 409
        with store.transaction() as db:
            store.set_runtime(db, parent["key"], parent)
        result = close()
        assert result.status_code == 200, result.json()
        view = result.json()
        assert view["state"] == "closing" and not view["admission_control"]["slot_held"]
        assert view["archive"] == {"total": 1, "confirmed": 0, "pending": 1}
        assert close().json() == view
        assert close(failed_review_resume={**proof, "resumed_at": 1}).status_code == 409
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "first") == old
            assert store.read_receipt(db, "text", "owner", "child") == child
            saved = store.runtime(db, parent["key"])
            intent = store.runtime(db, saved["archive_keys"][0])
            assert product.load_archive_target(db, intent)[0]["request_id"] == "first"


@pytest.mark.parametrize("race", ["none", "late_before_register", "running_before_send"])
def test_parent_mismatch_reuses_same_bound_handoff_without_an_extra_send(h, monkeypatch, race):
    service, store, calls, mapping, user, body, submit = _parent_handoff(h, monkeypatch)
    if race == "late_before_register":
        mapping[user]["parent"] = "expected"
        assert service.recover("owner", "first", explicit_ended_recheck=True)["status"] == "succeeded"
        with pytest.raises(ConversationBindingError):
            submit()
        assert service.admission.claim_next() is None
        return
    assert submit()["existing"] is False
    existing = service.read_account_handoff("owner", "first", source="internal:listing")
    assert existing["targets"] == [] and existing["existing"]["target_account_ref"] == body["target_account_ref"]
    assert submit()["existing"] is True
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    if race == "running_before_send":
        mapping["reply"]["message"].update(status="in_progress", end_turn=False)
        live = service.recover("owner", "first", explicit_ended_recheck=True)
        assert "recovery_automatic_stopped" not in live
        service.admission.execute(claim)
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "child")["_submission_started"] is False
        return
    service.admission.execute(claim)
    assert submit()["existing"] is True and service.admission.claim_next() is None
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded" and child["_submission_started"] is True
        assert child["_last_sent_sequence"] == 0
        assert sum(item["stage"] == "execution_claimed" for item in child["_execution_timeline"]) == 1
        assert store.read_receipt(db, "text", "owner", "first")["status"] == "unknown"
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
    assert calls == ["first"]


def test_unavailable_handoff_accepts_derived_step_and_retains_exhausted_child_input(h, monkeypatch):
    service, store, _target, _digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_: ("old-binding", "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        parent = store.runtime(db, original["_product_work_key"])
        parent["members"][0]["step_ref"] = "direct-listing.gallery.review:first"
        store.set_runtime(db, parent["key"], parent)
        original["_product_work"]["step_ref"] = "direct-listing.gallery.review:first"
        original.pop("content", None)
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now())
        frozen = store.load_input(original["_input_ref"])
        frozen["product_work"]["step_ref"] = "direct-listing.gallery.review:first"
        original["_input_ref"] = store.save_input(frozen)
        store.write_receipt(db, "text", "owner", "first", original)
        digest = service._submission_identity("owner", frozen)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "owner", "first"))
    prepared = service.read_account_handoff("owner", "first", source="internal:listing")
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.gallery.review:child"},
        "messages": [{"role": "user", "content": "frozen candidate and current gallery"}],
        "mode": "unavailable_new_session", "expected_product_work_version": prepared["expected_product_work_version"]}
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first",
            {**body, "product_work": {"product_ref": "one-product", "step_ref": "arbitrary:child"}},
            source="internal:listing")
    assert service.submit_account_handoff("owner", "first", body, source="internal:listing")["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child.pop("content", None)
        child.pop("_claim_id", None)
        child.pop("_claim_until", None)
        child.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                     _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                     _attempt_finished_at=service._now(), recovery_next_at=None,
                     _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "child", child)
        child_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                ("owner", "child")).fetchone()[0]
    retained = service.read_retained_input("owner", "child", source="internal:listing")
    assert retained["request_id"] == "child" and retained["input_hash"] == child_hash
    assert retained["input"]["supersedes_request_id"] == "first"
    assert retained["input"]["product_work"]["step_ref"] == "direct-listing.gallery.review:child"
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child.pop("_attempt_finished_at", None)
        store.write_receipt(db, "text", "owner", "child", child)
    with pytest.raises(ConversationBindingError) as blocked:
        service.read_retained_input("owner", "child", source="internal:listing")
    assert blocked.value.code == "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"


def _compact_copy_chain(h, monkeypatch, drift, incomplete):
    from services.category_directory_derivation import derive_retained_input
    from test.test_combined_copy_derivation import branch, legacy_prompt

    service, store, _target, _digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    bound_accounts = []
    def create_binding(**kwargs):
        bound_accounts.append(kwargs)
        return "old-binding", "old-account"
    monkeypatch.setattr(account_service, "create_text_conversation_binding", create_binding)
    old_write_id = "11111111-1111-4111-8111-111111111111"
    old_step = "direct-listing.content.copy:" + old_write_id
    assert old_write_id != "first"  # W write ID and Provider request ID differ.
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old_body = store.load_input(old["_input_ref"])
        old_body.update(model="gpt-5-6-thinking", thinking_effort="high",
            product_work={"product_ref": "one-product", "step_ref": old_step},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": legacy_prompt([branch(0), branch(1)])},
                {"type": "text", "text": '{"image_ref":"source-a"}'},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDRA=="}}]}])
        old_hash = service._submission_identity("owner", old_body)[1]
        old.update(_input_ref=store.save_input(old_body), model=old_body["model"],
            _product_work=old_body["product_work"], _sequence=1)
        store.write_receipt(db, "text", "owner", "first", old)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (old_hash, "owner", "first"))
        bound_body, audit = derive_retained_input(old_body, "bound", "first",
            {"kind": "combined_copy_compact_v1"},
            no_final=not incomplete, incomplete=incomplete)
        bound_hash = service._submission_identity("owner", bound_body)[1]
        bound = dict(old)
        bound.pop("content", None)
        bound.update(request_id="bound", _input_ref=store.save_input(bound_body),
            _sequence=2, _supersedes_request_id="first", _supersedes_input_hash=old_hash,
            _supersedes_no_final=not incomplete, _supersedes_incomplete=incomplete,
            _derived_input={**audit, "original_input_hash": old_hash},
            status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
            _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
            _attempt_finished_at=service._now(), _executing=False, _turn_reserved=False)
        bound.pop("_claim_id", None)
        bound.pop("_claim_until", None)
        if drift == "wrong_origin_hash":
            bound["_supersedes_input_hash"] = "0" * 64
        elif drift == "wrong_frozen_work":
            old_body["product_work"] = {"product_ref": "one-product", "step_ref": "other:first"}
            old["_input_ref"] = store.save_input(old_body)
            old_hash = service._submission_identity("owner", old_body)[1]
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                       (old_hash, "owner", "first"))
            bound["_supersedes_input_hash"] = old_hash
            bound["_derived_input"]["original_input_hash"] = old_hash
        elif drift == "wrong_derived_body":
            tampered = {**bound_body, "messages": [{"role": "user", "content": "not the original copy"}]}
            bound["_input_ref"] = store.save_input(tampered)
            bound_hash = service._submission_identity("owner", tampered)[1]
        elif drift == "wrong_derived_audit":
            bound["_derived_input"] = {**bound["_derived_input"], "original_input_hash": "0" * 64}
        elif drift == "wrong_step":
            bound["_product_work"] = {"product_ref": "one-product", "step_ref": "other:first"}
            bound_body["product_work"] = bound["_product_work"]
            bound["_input_ref"] = store.save_input(bound_body)
            bound_hash = service._submission_identity("owner", bound_body)[1]
        elif drift == "wrong_sequence":
            bound["_sequence"] = 1
        elif drift == "missing_proof":
            bound.pop("_supersedes_no_final", None)
            bound.pop("_supersedes_incomplete", None)
        db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                   ("owner", "bound", bound_hash, json.dumps(bound)))
        store.set_runtime(db, "acceptance_sequence", 2)
        parent = store.runtime(db, old["_product_work_key"])
        parent["members"][0]["step_ref"] = old_step
        parent["members"].append({"kind": "text", "owner": "owner", "request_id": "bound",
                                  "step_ref": bound["_product_work"]["step_ref"]})
        store.set_runtime(db, parent["key"], parent)
        if drift == "wrong_origin_work":
            old["_product_work"] = {"product_ref": "one-product", "step_ref": "other:first"}
            store.write_receipt(db, "text", "owner", "first", old)
    body = {"client_request_id": "child", "original_input_hash": bound_hash,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.content.copy:child"},
        "messages": [{"role": "user", "content": "adopted data and remaining copy"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1}
    return body, bound_accounts


@pytest.mark.parametrize("drift", [None, "wrong_origin_hash", "wrong_origin_work",
    "wrong_frozen_work", "wrong_derived_body", "wrong_derived_audit",
    "wrong_step", "wrong_sequence", "missing_proof"])
@pytest.mark.parametrize("incomplete", [False, True])
def test_bound_compact_copy_handoff_uses_proven_old_step_only(h, monkeypatch, drift, incomplete):
    service, store, *_ = h
    body, bound_accounts = _compact_copy_chain(h, monkeypatch, drift, incomplete)
    if drift is None:
        assert service.submit_account_handoff("owner", "bound", body,
            source="internal:listing")["request_id"] == "child"
        claim = service.admission.claim_next()
        assert claim is not None and claim.request_id == "child"
        service.admission.execute(claim)
        with store.connect() as db:
            child = store.read_receipt(db, "text", "owner", "child")
            assert child["_product_work"]["step_ref"] == "direct-listing.content.copy:child"
            assert child["_text_account_handoff"]["original_request_id"] == "bound"
            assert child["status"] == "succeeded", (child.get("error_code"), child.get("waiting"))
            assert store.read_receipt(db, "text", "owner", "bound")["status"] == "unknown"
    else:
        with pytest.raises(ConversationBindingError) as blocked:
            service.submit_account_handoff("owner", "bound", body, source="internal:listing")
        assert blocked.value.code == "CHAT_ACCOUNT_HANDOFF_INVALID"
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "child") is None
    assert len(bound_accounts) == (1 if drift is None else 0)


@pytest.mark.parametrize("block", [None, "owner", "sender", "reserved", "reader", "paused", "unfinished",
                                    "wrong_child", "wrong_hash", "wrong_version", "different_account", "changed_parent",
                                    "manual", "turn_changed", "parent_paused"])
def test_retired_unavailable_sender_is_not_an_active_claim_after_saved_handoff(h, monkeypatch, block):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding", lambda **_: ("old-binding", "old-account"))
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.pop("content")
        old.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome=None,
            _upstream_terminal=None, _attempt_finished_at=service._now(), _attempt_reason="REQUEST_PARENT_MISMATCH",
            _claim_id="exited", _claim_until=service._now()-20, request_parent_message_id="old-answer",
            _submission_parent_message_id="old-answer", request_message_id="old-request",
            recovery_reason="REQUEST_PARENT_MISMATCH", recovery_error_code="CONVERSATION_BINDING_MISMATCH",
            recovery_phase="conversation_detail", recovery_attempt=2, recovery_next_at=None,
            recovery_last_read_error={"phase": "conversation_detail", "category": "other",
                "http_status": None, "retry_after_seconds": None, "candidate_ref": None,
                "observed_parent_ref": hashlib.sha256(b"different-parent").hexdigest()[:16],
                "expected_parent_present": False, "submission_parent_present": False})
        store.write_receipt(db, "text", "owner", "first", old)
    service.submit_account_handoff("owner", "first", {
        "client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "current frozen step"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1}, source="internal:listing")
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded" and old["_claim_id"] == "exited"
        fields = {"owner": {"_claim_until": service._now()+90}, "sender": {"_executing": True},
                  "reserved": {"_turn_reserved": True}, "reader": {"recovery_claim_id": "reader"},
                  "paused": {"_recovery_paused": True}, "unfinished": {"_attempt_finished_at": None}}
        if block in fields:
            old.update(fields[block])
        if block == "changed_parent":
            old["recovery_last_read_error"]["submission_parent_present"] = True
        if block == "parent_paused":
            parent = store.runtime(db, old["_product_work_key"])
            parent["admission_control"] = {"state": "paused", "version": 2, "slot_held": False}
            store.set_runtime(db, parent["key"], parent)
        if block == "manual":
            old["manual_result"] = True
        if block == "turn_changed":
            child["_product_work"]["step_ref"] = "other-step"
        if block == "wrong_child":
            child["_supersedes_request_id"] = "elsewhere"
        if block == "wrong_hash":
            child["_text_account_handoff"]["original_input_hash"] = "0"*64
        if block == "wrong_version":
            child["_text_account_handoff"]["expected_product_work_version"] = 2
        if block == "different_account":
            old["provider_account_identity"] = "other-account"
        store.write_receipt(db, "text", "owner", "first", old)
        store.write_receipt(db, "text", "owner", "child", child)
    observed = []
    def confirm(row, value):
        observed.append((row["request_id"], value))
        return {"archived": True}
    monkeypatch.setattr("services.conversation_binding_service.conversation_binding_service.set_archived", confirm)
    if block:
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_SESSION_NOT_READY"):
            product.archive_retired_session(identity, "one-product", "first", 1)
        assert not observed
    else:
        assert product.archive_retired_session(identity, "one-product", "first", 1)["retired_sessions"][0]["archive_status"] == "confirmed"
        assert product.close(identity, "one-product", expected_version=1)["state"] == "closing"
        assert observed == [("first", True)]
        assert service.admission.claim_next() is None
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first") == old
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


@pytest.mark.parametrize("invalid", ["empty_content", "unfinished_outcome", "nonterminal_marker"])
def test_retired_session_archive_requires_saved_completed_child(h, monkeypatch, invalid):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_: ("old-binding", "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", original)
    service.submit_account_handoff("owner", "first", {
        "client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "frozen current step"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1},
        source="internal:listing")
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded"
        if invalid == "empty_content":
            child["content"] = "  "
        elif invalid == "unfinished_outcome":
            child["upstream_outcome"] = "unknown"
        else:
            child["_upstream_terminal"] = False
        store.write_receipt(db, "text", "owner", "child", child)
    product = ProductWorkService(service, None, clock=service.clock)
    monkeypatch.setattr("services.conversation_binding_service.conversation_binding_service.set_archived",
                        lambda *_: pytest.fail("incomplete child must not archive the old chat"))
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_SESSION_NOT_READY"):
        product.archive_retired_session(
            {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
            "one-product", "first", 1)
    assert product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                       "one-product")["retired_sessions"][0]["archive_status"] == "pending"


@pytest.mark.parametrize("pre_send_failures", [0, 2])
def test_switched_new_session_keeps_late_original_answer_historical(h, monkeypatch, pre_send_failures):
    service, store, _target, digest, _context = h
    old_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now(), recovery_next_at=None)
        store.write_receipt(db, "text", "owner", "first", original)
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": old_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "frozen original current step"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1}
    service.submit_account_handoff("owner", "first", body, source="internal:listing")
    for _ in range(pre_send_failures):
        claim = service.admission.claim_next()
        assert claim is not None and claim.request_id == "child"
        with store.transaction() as db:
            child = store.read_receipt(db, "text", "owner", "child")
            assert child["_submission_started"] is False
            child.update(status="failed", error_code="CHAT_ACCOUNT_HANDOFF_INVALID", upstream_outcome="not_sent",
                         _claim_id=None, _claim_until=None, _turn_reserved=False, _executing=False)
            child["_execution_timeline"].append({"stage": "task_finished", "task_status": "failed", "at": service._now()})
            store.write_receipt(db, "text", "owner", "child", child)
        retry = service.submit_account_handoff("owner", "first", body, source="internal:listing")
        assert retry["existing"] and retry["status"] == "queued"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.update(status="succeeded", upstream_outcome="completed", content="late original answer",
                        _upstream_terminal=True)
        store.write_receipt(db, "text", "owner", "first", original)
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["_submission_started"] is True
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "late original answer"


def test_derived_step_handoff_keeps_late_original_answer_historical(h, monkeypatch):
    service, store, _target, _digest, _context = h
    old_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_: ("old-binding", "old-account"))
    old_step = "direct-listing.content.main-image-review:first"
    child_step = "direct-listing.content.main-image-review:child"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        parent = store.runtime(db, original["_product_work_key"])
        parent["members"][0]["step_ref"] = old_step
        store.set_runtime(db, parent["key"], parent)
        original.pop("content", None)
        original["_product_work"]["step_ref"] = old_step
        original.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                        _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now(), recovery_next_at=None)
        frozen = store.load_input(original["_input_ref"])
        frozen["product_work"]["step_ref"] = old_step
        original["_input_ref"] = store.save_input(frozen)
        store.write_receipt(db, "text", "owner", "first", original)
        digest = service._submission_identity("owner", frozen)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (digest, "owner", "first"))
    handoff = {
        "client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": old_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": child_step},
        "messages": [{"role": "user", "content": "adopted image and review"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1}
    service.submit_account_handoff("owner", "first", handoff, source="internal:listing")
    from services.text_account_handoff import registered_new_session
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert registered_new_session(store, db, "owner", "first", child, service._now())
        wrong_product = {**child, "_product_work": {**child["_product_work"], "product_ref": "another-product"}}
        wrong_step = {**child, "_product_work": {**child["_product_work"], "step_ref": "unrelated:child"}}
        assert not registered_new_session(store, db, "owner", "first", wrong_product, service._now())
        assert not registered_new_session(store, db, "owner", "first", wrong_step, service._now())
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original["recovery_claim_id"] = "original-read-active"
        original["recovery_lease_until"] = service._now() + 30
        original["upstream_outcome"] = None
        original.pop("_attempt_reason", None)
        store.write_receipt(db, "text", "owner", "first", original)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert not registered_new_session(store, db, "owner", "first", child, service._now())
    busy_claim = service.admission.claim_next()
    assert busy_claim is not None and busy_claim.request_id == "child"
    service.admission.execute(busy_claim)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "queued" and child["error_code"] == "CHAT_SUPERSEDE_PREDECESSOR_BUSY"
        assert child["upstream_outcome"] == "not_sent" and child["_submission_started"] is False
    from services.text_account_handoff import resumable_failed_handoff
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child.update(status="failed", error_code="CHAT_ACCOUNT_HANDOFF_INVALID",
                     _claim_id=None, _claim_until=None, _executing=False, _turn_reserved=False)
        child["_execution_timeline"].append({"stage": "task_finished", "at": service._now()})
        store.write_receipt(db, "text", "owner", "child", child)
    assert resumable_failed_handoff(child, service._now())
    assert resumable_failed_handoff({**child, "_execution_timeline": [
        *child["_execution_timeline"], {"stage": "recovery_read_finished", "at": service._now()}]},
        service._now())
    assert not resumable_failed_handoff({**child, "_execution_timeline": [
        *child["_execution_timeline"], {"stage": "send_call_started", "at": service._now()}]},
        service._now())
    assert not resumable_failed_handoff({**child, "_last_sent_sequence": 1}, service._now())
    assert not resumable_failed_handoff({**child, "send_count": 1}, service._now())
    assert not resumable_failed_handoff({**child, "_submission_started": True}, service._now())
    assert not resumable_failed_handoff({**child, "upstream_outcome": "unknown"}, service._now())
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("recovery_claim_id")
        original.pop("recovery_lease_until")
        original.update(upstream_outcome="unknown", _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                        _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", original)
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child["send_count"] = 1
        store.write_receipt(db, "text", "owner", "child", child)
    blocked = service.submit_account_handoff("owner", "first", handoff, source="internal:listing")
    assert blocked["existing"] is True and blocked["status"] == "failed"
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child["send_count"] = 0
        store.write_receipt(db, "text", "owner", "child", child)
    with ThreadPoolExecutor(max_workers=2) as workers:
        resumed = list(workers.map(
            lambda _: service.submit_account_handoff("owner", "first", handoff,
                                                     source="internal:listing"), range(2)))
    assert all(item["existing"] is True and item["status"] == "queued" for item in resumed)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert sum(item["stage"] == "known_unsent_successor_resumed"
                   for item in child["_execution_timeline"]) == 1
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.update(status="succeeded", upstream_outcome="completed", content="late answer",
                        _upstream_terminal=True)
        store.write_receipt(db, "text", "owner", "first", original)
    service.clock.now += service.RECOVERY_BASE_BACKOFF_SECONDS + 1
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["_submission_started"] is True, (child.get("status"), child.get("error_code"), child.get("_execution_timeline"))
        assert child["status"] == "succeeded"
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "late answer"


def test_sent_new_session_remains_readable_after_late_original_answer(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account"))
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.pop("content", None)
        old.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                   _attempt_reason="ORIGINAL_RESULT_INCOMPLETE", _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", old)
    service.submit_account_handoff("owner", "first", {
        "client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "frozen source and current recognition"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1},
        source="internal:listing")
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.update(status="succeeded", upstream_outcome="completed", content="late historical answer",
                   _upstream_terminal=True)
        store.write_receipt(db, "text", "owner", "first", old)
    readback = service.read_account_handoff("owner", "first", source="internal:listing")
    assert readback["existing"]["request_id"] == "child"
    active = ProductWorkService(service, None, clock=service.clock).get(
        {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}, "one-product")
    assert active["active_session"]["request_id"] == "child"


def saved_terminal_non_text(store):
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="failed", error_code="CHAT_RESPONSE_NOT_TEXT",
            recovery_reason="REQUEST_RESULT_NON_TEXT", upstream_outcome="completed",
            result={"type": "non_text", "artifact_type": "image", "artifact_count": 1},
            request_message_id="original-user", parent_message_id="empty-final",
            _non_text_result={"conversation_id": "old-chat", "request_message_id": "original-user",
                "final_message_id": "empty-final", "artifacts": [{"tool_message_id": "image-tool",
                    "asset_pointer": "file-service://test-image"}]})
        store.write_receipt(db, "text", "owner", "first", original)


def test_terminal_non_text_recognition_restarts_in_new_chat_on_same_eligible_account(h, monkeypatch):
    service, store, _target, digest, _context = h
    rows = account_service.admission_accounts()
    original_ref = AccountService.pool_account_ref(next(row for row in rows
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1002.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account") if kw == {
                            "text_model": "fixture-model", "requested_account_identity": "old-account"} else None)
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="failed", error_code="CHAT_RESPONSE_NOT_TEXT",
            recovery_reason="REQUEST_RESULT_NON_TEXT", upstream_outcome="completed",
            result={"type": "non_text", "artifact_type": "image", "artifact_count": 1},
            request_message_id="original-user", parent_message_id="image-tool",
            _execution_timeline=[{"stage": "send_call_started"},
                {"stage": "response_headers_received"}, {"stage": "first_output"},
                {"stage": "stream_finished", "stream_end": "done", "sse_error_event": False,
                 "sse_parse_errors": 0},
                {"stage": "task_finished", "task_status": "unknown"}],
            _non_text_result={
                "conversation_id": "old-chat", "request_message_id": "original-user",
                "final_message_id": "image-tool", "artifacts": [{"tool_message_id": "image-tool",
                "asset_pointer": "file-service://test-image"}],
                "terminal_mode": "finished_image_tool_leaf"})
        store.write_receipt(db, "text", "owner", "first", original)
    before = service.read_account_handoff("owner", "first", source="internal:listing")
    assert before["restart_mode"] == "terminal_non_text_recognition"
    assert before["targets"] == [{"target_account_ref": original_ref,
                                  "eligibility": "eligible", "observed_at": 1002.0}]
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "identify accessory from frozen images"}]}
    first = service.submit_account_handoff("owner", "first", body, source="internal:listing")
    again = service.submit_account_handoff("owner", "first", body, source="internal:listing")
    assert not first["existing"] and again["existing"]
    assert first["request_id"] == again["request_id"] == "child"
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
    assert child["provider_account_identity"] == "old-account"
    assert child["provider_binding_id"] == "old-binding"
    assert child["client_conversation_id"] != original["client_conversation_id"]
    assert not child.get("conversation_id") and not child.get("parent_message_id")
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
    product = ProductWorkService(service, None, clock=service.clock)
    view = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}, "one-product")
    closed = product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                           "one-product", expected_version=view["version"])
    assert closed["archive"]["total"] == 2


def test_non_text_restart_stops_if_original_account_becomes_unknown_after_get(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="failed", error_code="CHAT_RESPONSE_NOT_TEXT",
            recovery_reason="REQUEST_RESULT_NON_TEXT", upstream_outcome="completed",
            result={"type": "non_text", "artifact_type": "image", "artifact_count": 1},
            request_message_id="original-user", parent_message_id="empty-final",
            _non_text_result={"conversation_id": "old-chat", "request_message_id": "original-user",
                "final_message_id": "empty-final", "artifacts": [{"tool_message_id": "image-tool",
                    "asset_pointer": "file-service://test-image"}]})
        store.write_receipt(db, "text", "owner", "first", original)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1002.0, None))
    assert service.read_account_handoff("owner", "first", source="internal:listing")["targets"][0][
        "target_account_ref"] == original_ref
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("catalog_unavailable", 1003.0, None)
                        if identity == "old-account" else ("listed", 1003.0, None))
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "identify accessory"}]}
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first", body, source="internal:listing")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_non_text_restart_send_edge_stops_after_original_account_changes(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1002.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account"))
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        original.pop("content", None)
        original.update(status="failed", error_code="CHAT_RESPONSE_NOT_TEXT",
            recovery_reason="REQUEST_RESULT_NON_TEXT", upstream_outcome="completed",
            result={"type": "non_text", "artifact_type": "image", "artifact_count": 1},
            request_message_id="original-user", parent_message_id="empty-final",
            _non_text_result={"conversation_id": "old-chat", "request_message_id": "original-user",
                "final_message_id": "empty-final", "artifacts": [{"tool_message_id": "image-tool",
                    "asset_pointer": "file-service://test-image"}]})
        store.write_receipt(db, "text", "owner", "first", original)
    service.submit_account_handoff("owner", "first", {
        "client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": original_ref, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "identify accessory"}]}, source="internal:listing")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("catalog_unavailable", 1003.0, None)
                        if identity == "old-account" else ("listed", 1003.0, None))
    claim = service.admission.claim_next()
    if claim is not None:
        service.admission.execute(claim)
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
    assert child["status"] != "succeeded"
    assert child.get("_submission_started") is not True


def test_non_text_restart_moves_from_free_only_when_original_lacks_model(h, monkeypatch):
    service, store, target, digest, _context = h
    path = store.path.parent / "accounts.json"
    rows = json.loads(path.read_text())
    next(row for row in rows if row["provider_account_identity"] == "old-account")["type"] = "Free"
    path.write_text(json.dumps(rows))
    service.admission.accounts._accounts = service.admission.accounts._load_accounts()
    saved_terminal_non_text(store)
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1002.0, None))
    before = service.read_account_handoff("owner", "first", source="internal:listing")
    assert before["original_bound_model_eligibility"]["state"] == "eligible"
    assert len(before["targets"]) == 1
    assert account_service.resolve_public_chat_account(before["targets"][0]["target_account_ref"]) == "old-account"
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("model_not_listed" if identity == "old-account" else "listed", 1002.0, None))
    before = service.read_account_handoff("owner", "first", source="internal:listing")
    assert before["original_bound_model_eligibility"] == {
        "state": "blocked", "reason": "model_not_listed", "observed_at": 1002.0}
    assert before["targets"][0]["target_account_ref"] == target
    body = {"client_request_id": "child", "original_input_hash": digest,
        "target_account_ref": target, "context_refs": [],
        "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
        "messages": [{"role": "user", "content": "identify accessory"}]}
    receipt = service.submit_account_handoff("owner", "first", body, source="internal:listing")
    assert receipt["request_id"] == "child" and receipt["existing"] is False
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
    assert child["provider_account_identity"] == "new-account"
    assert child["model"] == "fixture-model"


@pytest.mark.parametrize("after_reason,after_model", [
    ("account_unavailable", "listed"), ("ready", "listed"),
    ("paid_account_required", "catalog_unavailable"),
])
def test_non_text_restart_rejects_changed_or_other_blocked_before_binding(
        h, monkeypatch, after_reason, after_model):
    service, store, target, digest, _context = h
    saved_terminal_non_text(store)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "paid_account_required"
                        if identity == "old-account" else "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1002.0, None))
    assert service.read_account_handoff("owner", "first", source="internal:listing")["targets"][0][
        "target_account_ref"] == target
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: after_reason if identity == "old-account" else "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: (after_model, 1003.0, None)
                        if identity == "old-account" else ("listed", 1003.0, None))
    created = []
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: created.append(kw))
    after = service.read_account_handoff("owner", "first", source="internal:listing")
    assert target not in {row["target_account_ref"] for row in after["targets"]}
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first", {
            "client_request_id": "child", "original_input_hash": digest,
            "target_account_ref": target, "context_refs": [],
            "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
            "messages": [{"role": "user", "content": "identify accessory"}]}, source="internal:listing")
    assert created == []
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


@pytest.mark.parametrize("changes,reason", [
    ({"managed_disabled": True}, "operator_disabled"),
    ({"status": "禁用"}, "account_disabled"),
    ({"refresh_token_invalidated": True}, "reauthorization_required"),
    ({"status": "限流"}, "rate_limited"),
    ({"status": "异常"}, "account_refresh_required"),
])
def test_non_text_handoff_reports_original_account_blocker_without_moving(
        h, changes, reason):
    service, store, _target, _digest, _context = h
    saved_terminal_non_text(store)
    path = store.path.parent / "accounts.json"
    rows = json.loads(path.read_text())
    next(row for row in rows if row["provider_account_identity"] == "old-account").update(changes)
    path.write_text(json.dumps(rows))
    service.admission.accounts._accounts = service.admission.accounts._load_accounts()
    result = service.read_account_handoff("owner", "first", source="internal:listing")
    assert result["original_bound_model_eligibility"]["reason"] == reason
    assert result["targets"] == []


def test_successful_prior_step_new_account_and_lost_response(h):
    service, store, target, digest, context = h
    before = service.read_account_handoff("owner", "first", source="internal:listing")
    assert before["original_input_hash"] == digest and before["targets"][0]["target_account_ref"] == target
    assert before["original_bound_model_eligibility"] == {
        "state": "blocked", "reason": "model_not_listed", "observed_at": 1000.0}
    first = service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
    again = service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
    assert not first["existing"] and again["existing"]
    assert first["request_id"] == again["request_id"] == "child"
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        child = store.read_receipt(db, "text", "owner", "child")
        saved = store.load_input(child["_input_ref"])
        count = db.execute("SELECT count(*) FROM requests").fetchone()[0]
    assert count == 2 and old["content"] == "saved recognition"
    assert saved["model"] == old["model"] == "fixture-model"
    assert child["provider_account_identity"] == "new-account"
    assert not saved.get("conversation_id") and not saved.get("parent_message_id")
    assert child["_product_work_key"] == old["_product_work_key"]
    assert child["_product_work"]["step_ref"] == "copy"
    assert service.read_account_handoff("owner", "first", source="internal:listing")["existing"]["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
    product = ProductWorkService(service, None, clock=service.clock)
    view = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}, "one-product")
    closed = product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                           "one-product", expected_version=view["version"])
    assert closed["archive"]["total"] == 2


def test_unknown_foreign_fork_and_changed_context_stop_without_child(h):
    service, store, target, digest, context = h
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("foreign", "first", payload(target, digest, context), source="internal:listing")
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first", payload(target, digest, {**context,
            "result_sha256": "0" * 64}), source="internal:listing")
    with store.transaction() as db:
        receipt = store.read_receipt(db, "text", "owner", "first")
        receipt.update(status="unknown", upstream_outcome="unknown")
        store.write_receipt(db, "text", "owner", "first", receipt)
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


@pytest.mark.parametrize("account_reason,model_reason,expected_state,expected_reason", [
    ("ready", "listed", "eligible", "listed"),
    ("ready", "catalog_unavailable", "unknown", "catalog_unavailable"),
    ("paid_account_required", "listed", "blocked", "paid_account_required"),
    ("account_unavailable", "model_not_listed", "blocked", "account_unavailable"),
])
def test_handoff_registration_rechecks_original_after_get(h, monkeypatch,
        account_reason, model_reason, expected_state, expected_reason):
    service, store, target, digest, context = h
    assert service.read_account_handoff("owner", "first", source="internal:listing")[
        "original_bound_model_eligibility"]["reason"] == "model_not_listed"
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: account_reason if identity == "old-account" else "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: (model_reason, 1001.0, None)
                        if identity == "old-account" else ("listed", 1001.0, None))
    current = service.read_account_handoff("owner", "first", source="internal:listing")
    assert current["original_bound_model_eligibility"] == {
        "state": expected_state, "reason": expected_reason, "observed_at": 1001.0}
    with pytest.raises(ConversationBindingError) as caught:
        service.submit_account_handoff("owner", "first", payload(target, digest, context),
                                       source="internal:listing")
    assert caught.value.code == "CHAT_ACCOUNT_HANDOFF_ORIGINAL_NOT_BLOCKED"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1


def test_handoff_registration_accepts_current_original_model_quota_exhaustion(h, monkeypatch):
    service, store, target, digest, context = h
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account",
                        lambda binding, identity, model: "model_quota_exhausted"
                        if identity == "old-account" else "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda identity, model: ("listed", 1001.0, None))
    assert service.submit_account_handoff("owner", "first", payload(target, digest, context),
                                          source="internal:listing")["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    assert claim.receipt()["provider_account_identity"] == "new-account"
    service.admission.execute(claim)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2
        old = store.read_receipt(db, "text", "owner", "first")
        child = store.read_receipt(db, "text", "owner", "child")
        assert old["provider_account_identity"] == "old-account" and old["status"] == "succeeded"
        assert child["provider_account_identity"] == "new-account" and child["status"] == "succeeded"
        assert store.load_input(child["_input_ref"])["model"] == "fixture-model"


def test_known_failed_current_step_is_replaced_without_repeating_prior_success(h):
    service, store, target, _first_digest, context = h
    service.submit("owner", {"client_request_id": "old", "client_conversation_id": "old-client",
        "model": "fixture-model", "provider_binding_id": "old-binding",
        "provider_account_identity": "old-account", "conversation_id": "old-chat",
        "parent_message_id": "old-answer",
        "messages": [{"role": "user", "content": "saved recognition\ncreate copy"}],
        "product_work": {"product_ref": "one-product", "step_ref": "copy"}}, source="internal:listing")
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        old.update(status="failed", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                   original_failure_phase="stream_open", original_http_status=404,
                   _submission_started=True, _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "old", old)
        digest = db.execute("SELECT request_hash FROM requests WHERE id='old'").fetchone()[0]
    result = service.submit_account_handoff("owner", "old",
        payload(target, digest, context), source="internal:listing")
    assert result["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim is not None and claim.request_id == "child"
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "saved recognition"
        assert store.read_receipt(db, "text", "owner", "old")["status"] == "failed"
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
    product = ProductWorkService(service, None, clock=service.clock)
    view = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}, "one-product")
    assert "PRODUCT_WORK_RESULT_REQUIRED" not in view["blocked_reasons"]
    closed = product.close({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                           "one-product", expected_version=view["version"])
    assert closed["archive"]["total"] == 2


def test_send_guard_rejects_stale_target_or_original(h, monkeypatch):
    service, store, target, digest, context = h
    service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        TextTaskService._validate_supersede(store, db, "owner", child, service._now())
        monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                            lambda *_a: ("model_not_listed", 1000.0, None))
        with pytest.raises(ConversationBindingError) as caught:
            TextTaskService._validate_supersede(store, db, "owner", child, service._now())
        assert caught.value.code == "CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE"
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.update(status="unknown", upstream_outcome="unknown")
        store.write_receipt(db, "text", "owner", "first", old)
        child = store.read_receipt(db, "text", "owner", "child")
        with pytest.raises(ConversationBindingError):
            TextTaskService._validate_supersede(store, db, "owner", child, service._now())


def test_saved_image_after_old_text_can_be_referenced_without_repeating_it(h):
    service, store, target, digest, context = h
    with store.transaction() as db:
        first = store.read_receipt(db, "text", "owner", "first")
        key = first["_product_work_key"]
        store.write_receipt(db, "image", "owner", "saved-image", {
            "id": "saved-image", "owner_id": "owner", "status": "success", "data": ["saved-asset"],
            "_source": "internal:listing", "_product_work_key": key,
            "provider_account_identity": "old-account", "provider_binding_id": "old-binding",
            "conversation_id": "old-chat", "_executing": False, "_turn_reserved": False})
        parent = store.runtime(db, key)
        parent["members"].append({"kind": "image", "owner": "owner", "request_id": "saved-image",
                                  "step_ref": "main-image"})
        store.set_runtime(db, key, parent)
    body = {**payload(target, digest, context), "image_task_ids": ["saved-image"]}
    assert service.submit_account_handoff("owner", "first", body, source="internal:listing")["request_id"] == "child"
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["_text_account_handoff"]["image_task_ids"] == ["saved-image"]
        assert store.read_receipt(db, "image", "owner", "saved-image")["status"] == "success"


def test_malformed_proof_and_ambiguous_failure_fail_closed(h):
    service, store, target, digest, context = h
    service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child["_text_account_handoff"]["image_task_ids"] = [{}]
        store.write_receipt(db, "text", "owner", "child", child)
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "first", source="internal:listing")
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        child["_text_account_handoff"]["image_task_ids"] = []
        store.write_receipt(db, "text", "owner", "child", child)
        old = store.read_receipt(db, "text", "owner", "first")
        old.update(status="failed", error_code="RATE_LIMITED", upstream_outcome="rejected")
        old.pop("content")
        store.write_receipt(db, "text", "owner", "first", old)
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")


def test_live_saved_sender_is_retryable_only_for_preview_and_never_authorizes_a_send(h, monkeypatch):
    service, store, target, digest, context = h
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI()
    app.include_router(ai.create_router())
    with store.transaction() as db:
        saved = store.read_receipt(db, "text", "owner", "first")
        saved.update(_claim_id="sender", _claim_until=service._now() + 15)
        store.write_receipt(db, "text", "owner", "first", saved)
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/first/account-handoff"
        response = client.get(url)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "CHAT_SUPERSEDE_READ_UNAVAILABLE"
        rejected = client.post(url, json=payload(target, digest, context))
        assert rejected.status_code == 409
        assert rejected.json()["detail"]["code"] == "CHAT_ACCOUNT_HANDOFF_INVALID"
        with pytest.raises(ConversationBindingError):
            service.submit_account_handoff("owner", "first", payload(target, digest, context), source="internal:listing")
        for flag in ("_recovery_paused", "_send_hold", "recovery_claim_id", "_turn_reserved"):
            with store.transaction() as db:
                store.write_receipt(db, "text", "owner", "first", {**saved, flag: True})
            assert client.get(url).status_code == 409, flag
        with store.transaction() as db:
            assert store.read_receipt(db, "text", "owner", "child") is None
            store.write_receipt(db, "text", "owner", "first", saved)
        service.clock.now += 16
        ready = client.get(url)
        assert ready.status_code == 200
        assert ready.json()["original_input_hash"] == digest and ready.json()["existing"] is None


def test_trusted_http_get_and_post(h, monkeypatch):
    service, _store, target, digest, context = h
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI(); app.include_router(ai.create_router())
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/first/account-handoff"
        before = client.get(url).json()
        assert before["original_input_hash"] == digest
        assert before["original_bound_model_eligibility"]["reason"] == "model_not_listed"
        post = client.post(url, json=payload(target, digest, context))
        assert post.status_code == 200, post.text
        assert client.get(url).json()["existing"]["request_id"] == "child"
        assert client.post(url, json={**payload(target, digest, context), "client_request_id": "fork"}).status_code == 409
        assert client.post(url, json={**payload(target, digest, context), "unused": True}).status_code == 422


def test_trusted_http_unavailable_session_accepts_empty_saved_text_refs(h, monkeypatch):
    service, store, _target, digest, _context = h
    original_ref = AccountService.pool_account_ref(next(row for row in account_service.admission_accounts()
        if row["provider_account_identity"] == "old-account"))
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **kw: ("old-binding", "old-account"))
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "first")
        old.pop("content", None)
        old.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                   _attempt_reason="ORIGINAL_RESULT_INCOMPLETE", _attempt_finished_at=service._now())
        store.write_receipt(db, "text", "owner", "first", old)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI(); app.include_router(ai.create_router())
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/first/account-handoff"
        observed = client.get(url)
        assert observed.status_code == 200, observed.text
        body = {"client_request_id": "child", "original_input_hash": digest,
            "target_account_ref": original_ref, "context_refs": [],
            "product_work": {"product_ref": "one-product", "step_ref": "recognition"},
            "messages": [{"role": "user", "content": "frozen source and recognition"}],
            "mode": "unavailable_new_session", "expected_product_work_version": 1}
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        assert response.json()["request_id"] == "child"


def test_two_concurrent_child_ids_admit_only_one(h):
    service, store, target, digest, context = h
    def attempt(child_id):
        try:
            return service.submit_account_handoff("owner", "first",
                {**payload(target, digest, context), "client_request_id": child_id},
                source="internal:listing")["request_id"]
        except ConversationBindingError as exc:
            return exc.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["child-a", "child-b"]))
    assert len([value for value in outcomes if value.startswith("child-")]) == 1
    assert "CHAT_ACCOUNT_HANDOFF_CONFLICT" in outcomes
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


def _stale_copy(h, monkeypatch, role="copy", owner="owner", logical=None, parent="old-answer"):
    service, store, _, _, context = h
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_: ("old-binding", "old-account"))
    chat, client = ("old-chat", "old-client") if owner == "owner" else ("admin-chat", "admin-client")
    body = {"client_request_id": "edit", "client_conversation_id": logical or client,
            "model": "fixture-model", "provider_binding_id": "old-binding",
            "provider_account_identity": "old-account", "conversation_id": chat,
            "parent_message_id": parent,
            "messages": [{"role": "user", "content": "correct the copy"}],
            "product_work": {"product_ref": "one-product", "step_ref": f"direct-listing.content.{role}:edit"}}
    sends, reads = [], []
    def run(body, on_cursor):
        current_request.get().before_send()
        sends.append(body["client_request_id"])
        original = body["client_request_id"] == "edit"
        cursor = {"conversation_id": chat if original else "new-chat",
                  "parent_message_id": parent if original else "new-answer"}
        on_cursor(cursor)
        return {**cursor, "content": "previous copy" if original else "fresh copy",
                "binding_status": "bound", "upstream_outcome": "completed"}
    service.runner = run
    service.submit(owner, body, source="internal:listing")
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "edit"
    service.admission.execute(claim)
    with store.connect() as db:
        row = store.read_receipt(db, "text", owner, "edit")
    assert row["status"] == "succeeded" and sends == ["edit"]
    user = row["request_message_id"]
    mapping = {parent: {"message": None},
               user: {"parent": parent, "message": {"id": user, "author": {"role": "user"}}}}
    def read(receipt):
        reads.append(receipt["request_id"])
        return ConversationBindingService._read_text_request_result(
            None, receipt, document={"conversation_id": chat, "current_node": list(mapping)[-1],
                                     "mapping": mapping})
    service.recovery_reader = read
    return reads, sends, mapping, user


@pytest.mark.parametrize("role,late", [("copy", False), ("attributes", False), ("copy", True)])
def test_stale_copy_exact_read_reuses_unavailable_session(h, monkeypatch, role, late):
    service, store, _, _, context = h
    reads, sends, mapping, user = _stale_copy(h, monkeypatch, role)
    assert service.read("owner", "edit")["content"] == "previous copy" and not reads
    checked = service.recover("owner", "edit", explicit_ended_recheck=True)
    assert reads == ["edit"]
    assert checked["status"] == "unknown" and not checked.get("content")
    prepared = service.read_account_handoff("owner", "edit", source="internal:listing")
    assert prepared["mode"] == "unavailable_new_session"
    assert prepared["reason"] == "stale_result_after_recovery"
    assert prepared["original_status"] == "unknown"
    retained = service.read_retained_input("owner", "edit", source="internal:listing")
    assert prepared["original_input_hash"] == retained["input_hash"]
    payload = {"client_request_id": "child", "original_input_hash": retained["input_hash"],
               "target_account_ref": prepared["targets"][0]["target_account_ref"], "context_refs": [context],
               "product_work": {"product_ref": "one-product", "step_ref": f"direct-listing.content.{role}:child"},
               "messages": [{"role": "user", "content": "saved recognition\ncorrect the copy"}],
               "mode": prepared["mode"], "expected_product_work_version": prepared["expected_product_work_version"]}
    def submit(**changes):
        return service.submit_account_handoff("owner", "edit", {**payload, **changes}, source="internal:listing")
    with pytest.raises(ConversationBindingError):
        submit(expected_product_work_version=prepared["expected_product_work_version"] + 1)
    with pytest.raises(ConversationBindingError):
        submit(target_account_ref=h[2])
    with pytest.raises(ConversationBindingError):
        submit(original_input_hash="0" * 64)
    assert submit()["request_id"] == submit()["request_id"] == "child"
    if late:
        mapping["answer"] = _answer(user)
        checked = service.recover("owner", "edit", explicit_ended_recheck=True)
        assert checked["content"] == "corrected"
        assert service.read_account_handoff("owner", "edit", source="internal:listing")["existing"]["request_id"] == "child"
    with pytest.raises(ConversationBindingError):
        submit(client_request_id="fork")
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.read_snapshot("owner", "child")["content"] == "fresh copy"
    assert sends == ["edit", "child"] and reads == ["edit"] * (2 if late else 1)


def _answer(user, *, running=False):
    return {"parent": user, "message": {"id": "answer", "author": {"role": "assistant"},
            "status": "in_progress" if running else "finished_successfully", "end_turn": not running,
            "channel": "final", "content": {"content_type": "text", "parts": ["corrected"]}}}


def test_stale_copy_actual_new_final_wins(h, monkeypatch):
    service, store, *_ = h
    reads, sends, mapping, user = _stale_copy(h, monkeypatch)
    mapping["answer"] = _answer(user)
    checked = service.recover("owner", "edit", explicit_ended_recheck=True)
    assert checked["content"] == "corrected" and checked["parent_message_id"] == "answer"
    assert service.recover("owner", "edit", explicit_ended_recheck=True)["content"] == "corrected"
    assert reads == sends == ["edit"]
    with store.connect() as db:
        row = store.read_receipt(db, "text", "owner", "edit")
        assert row["_upstream_terminal"] is True and row["upstream_unfinished"] is False
        assert row["_stale_parent_result"]["content"] == "previous copy"
    assert service.read_account_handoff("owner", "edit", source="internal:listing").get("mode") is None


@pytest.mark.parametrize("case", ["missing", "running", "wrong-parent", "transport", "wrong-account", "deferred",
                                  "paused", "active", "never-sent", "adopted", "wrong-model", "missing-cursor"])
def test_stale_copy_requires_exact_completed_read(h, monkeypatch, case):
    service, store, *_ = h
    reads, sends, mapping, user = _stale_copy(h, monkeypatch)
    if case == "missing":
        mapping.pop(user)
    elif case == "running":
        mapping["answer"] = _answer(user, running=True)
    elif case == "wrong-parent":
        mapping[user]["parent"] = "elsewhere"
    elif case == "transport":
        def failed(_receipt):
            raise ConversationBindingError("offline", code="RECOVERY_READ_FAILED")
        service.recovery_reader = failed
    elif case == "wrong-account":
        read = service.recovery_reader
        service.recovery_reader = lambda r: {**read(r), "provider_account_identity": "another"}
    elif case == "deferred":
        monkeypatch.setattr(service.admission, "read_original_if_ready", lambda *a, **kw: False)
    else:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "edit")
            row.update({"paused": {"_recovery_paused": True}, "active": {"_executing": True},
                        "never-sent": {"_submission_started": False}, "adopted": {"manual_result": {"status": "succeeded"}},
                        "wrong-model": {"model": "other"}, "missing-cursor": {"parent_message_id": None}}[case])
            store.write_receipt(db, "text", "owner", "edit", row)
    checked = service.recover("owner", "edit", explicit_ended_recheck=True)
    assert checked["status"] == "succeeded" and checked["content"] == "previous copy"
    try:
        prepared = service.read_account_handoff("owner", "edit", source="internal:listing")
    except ConversationBindingError:
        pass
    else:
        assert prepared.get("mode") is None
    if case not in {"running", "missing", "wrong-parent", "wrong-account"}:
        assert not reads
    assert sends == ["edit"]


@pytest.mark.parametrize("case", ["late-answer", "pause", "version", "member", "binding", "new-reader"])
def test_stale_copy_rechecks_under_writer_lock(h, monkeypatch, case):
    service, store, *_ = h
    reads, sends, mapping, user = _stale_copy(h, monkeypatch)
    read = service.recovery_reader
    def racing(receipt):
        observed = read(receipt)
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "edit")
            parent = store.runtime(db, row["_product_work_key"])
            if case == "version":
                parent["version"] = 2
            elif case == "member":
                parent["members"].append({**parent["members"][-1], "request_id": "adopted"})
            elif case == "pause":
                parent["admission_control"].update(state="paused", version=1)
            elif case == "binding":
                row["provider_binding_id"] = "different"
            elif case == "new-reader":
                row["recovery_claim_id"] = "next"
            else:
                row.update(parent_message_id="late", content="real answer")
            store.write_receipt(db, "text", "owner", "edit", row)
            store.set_runtime(db, parent["key"], parent)
        return observed
    service.recovery_reader = racing
    checked = service.recover("owner", "edit", explicit_ended_recheck=True)
    assert checked["status"] == "succeeded"
    assert checked["content"] == ("real answer" if case == "late-answer" else "previous copy")
    assert reads == sends == ["edit"]
    with store.connect() as db:
        row = store.read_receipt(db, "text", "owner", "edit")
        assert "_stale_parent_result" not in row
        assert row.get("recovery_claim_id") == ("next" if case == "new-reader" else None)


@pytest.mark.parametrize("history,allowed", [
    (("correction",), True), (("correction", "account"), False),
    (("correction", "unsent"), True), (("correction", "intent"), False),
    (("other-step", "correction"), True), (("correction", "correction"), False),
    (("independent", "correction"), True),
])
def test_stale_copy_counts_same_step_across_account_changes(h, monkeypatch, history, allowed):
    service, store, *_ = h
    from services.text_account_handoff import FIELD, PROTOCOL, client_conversation_id
    logical = client_conversation_id("previous-0", "previous-1") if "account" in history else None
    reads, sends, _, _ = _stale_copy(h, monkeypatch, logical=logical)
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "edit")
        parent = store.runtime(db, row["_product_work_key"])
        for n, kind in enumerate(history):
            previous_id = f"previous-{n}"
            role = "attributes" if kind == "other-step" else "copy"
            step = f"direct-listing.content.{role}:{previous_id}"
            previous = {**row, "request_id": previous_id,
                        "_product_work": {**row["_product_work"], "step_ref": step},
                        "parent_message_id": f"answer-{n}", "_claim_id": None, "_claim_until": None}
            previous.update(request_parent_message_id="answer-0" if n else "start",
                            parent_message_id="old-answer" if n == len(history) - 1 else f"answer-{n}")
            if kind == "independent":
                previous["parent_message_id"] = "unrelated-answer"
            if not n and "account" in history:
                previous.update(provider_account_identity="different-account", client_conversation_id="previous-client",
                                provider_binding_id="different-binding", conversation_id="different-chat")
            if kind == "account":
                previous.update(_supersedes_request_id="previous-0", _supersedes_input_hash="unused",
                                _requested_account_identity="old-account", _requested_account_ref="old-ref")
                previous[FIELD] = {"protocol": PROTOCOL, "original_request_id": "previous-0",
                    "child_request_id": previous_id, "child_client_conversation_id": logical,
                    "original_input_hash": "unused", "target_account_ref": "old-ref",
                    "target_account_identity": "old-account", "product_work": previous["_product_work"]}
            if kind in {"unsent", "intent"}:
                previous.pop("content")
                previous.update(status="failed", upstream_outcome="not_sent" if kind == "unsent" else "unknown",
                                _submission_started=kind == "intent", _execution_timeline=[])
                if kind == "unsent":
                    previous.pop("_last_sent_sequence")
                    previous.pop("parent_message_id")
            parent["members"].insert(-1, {"kind": "text", "owner": "owner", "request_id": previous_id,
                                          "step_ref": step})
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("owner", previous_id, "unused", json.dumps(previous)))
        store.set_runtime(db, parent["key"], parent)
    assert service.recover("owner", "edit", explicit_ended_recheck=True)["status"] == "unknown"
    if allowed:
        assert service.read_account_handoff("owner", "edit", source="internal:listing")["mode"] == "unavailable_new_session"
    else:
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "edit", source="internal:listing")
    assert sends == reads == ["edit"]


@pytest.mark.parametrize("change", ["late", "paused", "new-version", "model", "binding", "adopted", "active"])
def test_stale_copy_rechecks_before_registration(h, monkeypatch, change):
    service, store, *_ = h
    reads, sends, mapping, user = _stale_copy(h, monkeypatch)
    service.recover("owner", "edit", explicit_ended_recheck=True)
    prep = service.read_account_handoff("owner", "edit", source="internal:listing")
    if change == "late":
        mapping["answer"] = _answer(user)
        assert service.recover("owner", "edit", explicit_ended_recheck=True)["content"] == "corrected"
    else:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "edit")
            parent = store.runtime(db, row["_product_work_key"])
            if change == "new-version":
                parent["version"] = 2
            elif change == "adopted":
                parent["results_saved"] = True
            elif change == "paused":
                parent["admission_control"].update(state="paused", version=1)
            elif change == "binding":
                row["provider_binding_id"] = "moved"
            elif change == "model":
                row["model"] = "moved"
            else:
                row.update(_executing=True, _claim_id="another", _claim_until=1100)
            store.set_runtime(db, parent["key"], parent)
            store.write_receipt(db, "text", "owner", "edit", row)
    body = {"client_request_id": "child", "original_input_hash": prep["original_input_hash"],
            "target_account_ref": prep["targets"][0]["target_account_ref"], "context_refs": [],
            "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.content.copy:child"},
            "messages": [{"role": "user", "content": "correct the copy"}], "mode": prep["mode"],
            "expected_product_work_version": prep["expected_product_work_version"]}
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "edit", body, source="internal:listing")
    assert sends == ["edit"]
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "child") is None


def test_stale_copy_admin_recover_http_then_prepare(h, monkeypatch):
    from api import generation_completion
    from services.generation_completion import GenerationCompletionService

    service, store, *_ = h
    reads, sends, *_ = _stale_copy(h, monkeypatch, owner="admin")
    completion = GenerationCompletionService(service, None, None, clock=service.clock)
    monkeypatch.setattr(generation_completion, "get_generation_completion_service", lambda: completion)
    monkeypatch.setattr(generation_completion, "require_chat_text_policy", lambda *a, **kw: None)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "trusted_source", lambda *_: "internal:listing")
    for route in (ai, generation_completion):
        monkeypatch.setattr(route, "require_identity", lambda *a, **kw: {"role": "admin", "id": "admin"})
    app = FastAPI()
    app.include_router(ai.create_router())
    app.include_router(generation_completion.create_router("text"))
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/edit/account-handoff"
        assert client.get(url).status_code == 409
        checked = client.post("/api/chat-requests/edit/completion", json={"action": "recover"})
        assert checked.status_code == 200, checked.text
        assert checked.json()["status"] == "unknown"
        prepared = client.get(url).json()
        assert prepared["mode"] == "unavailable_new_session"
        assert prepared["reason"] == "stale_result_after_recovery"
        assert reads == sends == ["edit"]


def _registered_compact_copy_handoff(h, monkeypatch, *, old_incomplete=False):
    service, store, *_ = h
    body, _ = _compact_copy_chain(h, monkeypatch, None, False)
    with store.transaction() as db:
        for rid in ("first", "bound"):
            row = store.read_receipt(db, "text", "owner", rid)
            row.pop("content", None)
            row.update(request_message_id="user-" + rid, status="unknown", upstream_outcome="unknown",
                       _upstream_terminal=False, error_code="CONVERSATION_OUTCOME_UNKNOWN",
                       _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=service._now(),
                       _result_last_checked_at=service._now(), recovery_attempt=1,
                       _execution_timeline=[{"stage": "response_headers_received", "at": service._now()}])
            if old_incomplete and rid == "bound":
                _stopped_copy_without_transport_events(row, service._now())
            store.write_receipt(db, "text", "owner", rid, row)
    service.submit_account_handoff("owner", "bound", body, source="internal:listing")
    return body


def _compact_child_without_result(service, store):
    sends = []
    def no_result(body, on_cursor):
        current_request.get().before_send()
        sends.append(body["client_request_id"])
        on_cursor({"conversation_id": "new-chat", "parent_message_id": "new-user"})
        raise RuntimeError("synthetic lost response")
    service.runner = no_result
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert sends == ["child"]
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "child")
        assert row["_submission_started"] is True and row["status"] == "unknown"
        row.update(_executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
                   _upstream_terminal=False, upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                   _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=service._now(),
                   _result_last_checked_at=service._now(), recovery_attempt=1)
        store.write_receipt(db, "text", "owner", "child", row)
    return sends


@pytest.mark.parametrize("phase", ["prepare", "close", "claim", "paused", "drift", "late", "pending", "intent"])
def test_compact_bound_then_handoff_spends_both_redoes(h, monkeypatch, phase):
    from services.conversation_binding_service import conversation_binding_service
    service, store, *_ = h
    body = _registered_compact_copy_handoff(h, monkeypatch)
    sends = _compact_child_without_result(service, store)
    if phase == "prepare":
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "child", source="internal:listing")
        with store.connect() as db:
            digest = db.execute("SELECT request_hash FROM requests WHERE id='child'").fetchone()[0]
        with pytest.raises(ConversationBindingError):
            service.submit_account_handoff("owner", "child", {**body, "client_request_id": "fourth",
                "original_input_hash": digest, "product_work": {"product_ref": "one-product",
                    "step_ref": "direct-listing.content.copy:fourth"}}, source="internal:listing")
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "fourth") is None
        return
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    if phase in {"claim", "paused", "drift", "intent"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "bound")
            row.update({"claim": {"recovery_claim_id": "live", "recovery_lease_until": 2000},
                        "paused": {"_recovery_paused": True}, "drift": {"_supersedes_input_hash": "f" * 64},
                        "intent": {"_execution_timeline": [], "_attempt_reason": "ORIGINAL_RESULT_INCOMPLETE",
                                   "_result_last_checked_at": None}}[phase])
            store.write_receipt(db, "text", "owner", "bound", row)
        with pytest.raises(WorkLifecycleError):
            product.archive_retired_session(identity, "one-product", "bound", 1)
        return
    archived = product.archive_retired_session(identity, "one-product", "bound", 1)
    assert archived["retired_sessions"][0]["archive_status"] == "confirmed"
    with pytest.raises(WorkLifecycleError):
        product.close(identity, "one-product", outcome="completed", results_saved=True, expected_version=1)
    if phase == "late":
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "child")
            row.update(status="succeeded", upstream_outcome="completed", _upstream_terminal=True,
                       upstream_unfinished=False, content="usable final", error_code=None)
            store.write_receipt(db, "text", "owner", "child", row)
        with pytest.raises(WorkLifecycleError):
            product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)
        return
    result = product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)
    assert result["state"] == "closing" and not result["admission_control"]["slot_held"]
    from services.work_lifecycle import WorkLifecycleService
    if phase == "pending":
        def unavailable(*args, **kwargs):
            raise RuntimeError("synthetic lost archive ACK")
        monkeypatch.setattr(service, "archive_product_work", unavailable)
    assert WorkLifecycleService(service, None, clock=service.clock).process_one()
    finished = product.get(identity, "one-product")
    assert finished["state"] == ("closing" if phase == "pending" else "failed")
    assert not finished["admission_control"]["slot_held"]
    with store.connect() as db:
        assert all(store.read_receipt(db, "text", "owner", rid)["status"] == "unknown"
                   for rid in ("first", "bound", "child"))


@pytest.mark.parametrize("h", ["direct-listing.content.attributes:first"], indirect=True)
@pytest.mark.parametrize("case", ["exact", "absent", "wrong_digest", "other_owner", "paused", "claim"])
def test_saved_copy_handoff_context_and_send_budget(h, monkeypatch, case):
    service, store, _, _, ref = h
    source = "internal:listing"
    reads, sends, *_ = _stale_copy(h, monkeypatch)
    service.recover("owner", "edit", explicit_ended_recheck=True)
    prep = service.read_account_handoff("owner", "edit", source=source)
    refs = [] if case == "absent" else [ref]
    body = {**payload(prep["targets"][0]["target_account_ref"], prep["original_input_hash"], ref,
                      step="direct-listing.content.copy:child"),
            "context_refs": refs, "mode": prep["mode"], "expected_product_work_version": 1}
    service.submit_account_handoff("owner", "edit", body, source=source)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.read_snapshot("owner", "child")["content"] == "fresh copy"
    if case == "other_owner":
        with pytest.raises(ConversationBindingError):
            service.read_retained_input("other", "child", source=source)
        return
    retained = service.read_retained_input("owner", "child", source=source)
    frozen = retained["input"]
    assert service._submission_identity("owner", frozen) == ("child", retained["input_hash"])
    assert frozen["_text_account_handoff"]["context_refs"] == refs
    if case in {"wrong_digest", "paused", "claim"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "child")
            if case == "wrong_digest":
                first = store.read_receipt(db, "text", "owner", "first")
                first["content"] = "changed after registration"
                store.write_receipt(db, "text", "owner", "first", first)
            elif case == "paused":
                parent = store.runtime(db, row["_product_work_key"])
                parent["admission_control"] = {"state": "paused", "version": 1, "slot_held": False}
                store.set_runtime(db, parent["key"], parent)
            else:
                row.update(recovery_claim_id="reader", recovery_lease_until=2000)
                store.write_receipt(db, "text", "owner", "child", row)
        if case != "claim":
            with pytest.raises(ConversationBindingError):
                service.read_account_handoff("owner", "edit", source=source)
            return
    observed = service.read_account_handoff("owner", "edit", source=source)
    assert observed["existing"]["request_id"] == "child" and observed["targets"] == []
    assert observed["existing"].get("redo_sends") == (None if case == "claim" else 1)
    if case == "absent":
        from services.conversation_binding_service import conversation_binding_service
        product = ProductWorkService(service, None, clock=service.clock)
        identity = {"id": "owner", "role": "admin", "_trusted_source": source}
        monkeypatch.setattr(conversation_binding_service, "set_archived", lambda receipt, archived: {"archived": archived})
        product.archive_retired_session(identity, "one-product", "edit", 1)
        with pytest.raises(WorkLifecycleError):
            product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1,
                failed_copy_result={"request_id": "child", "result_sha256": hashlib.sha256(b"fresh copy").hexdigest(),
                                    "attributes_request_id": "first", "attributes_result_sha256": ref["result_sha256"]})
    assert reads == ["edit"] and sends == ["edit", "child"]


@pytest.mark.parametrize("case", ["spent", "intent", "paused", "bad_count"])
def test_saved_compact_copy_budget_before_correction(h, monkeypatch, case):
    from services.conversation_binding_service import conversation_binding_service

    service, store, *_ = h
    _registered_compact_copy_handoff(h, monkeypatch)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.read_snapshot("owner", "child")["status"] == "succeeded"
    if case != "spent":
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "bound")
            row.update({"intent": {"_execution_timeline": [], "_attempt_reason": "ORIGINAL_RESULT_INCOMPLETE",
                                   "_result_last_checked_at": None},
                        "paused": {"_recovery_paused": True}, "bad_count": {"send_count": False}}[case])
            store.write_receipt(db, "text", "owner", "bound", row)
    try:
        observed = service.read_account_handoff("owner", "bound", source="internal:listing")
    except ConversationBindingError:
        assert case != "spent"
        return
    if case != "spent":
        assert "redo_sends" not in observed["existing"]
        return
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    product.archive_retired_session(identity, "one-product", "bound", 1)
    assert observed["existing"]["redo_sends"] == 2
    # Without proof that W considered this very answer, an old no-result
    # skip cannot dispose of a successful late arrival.
    with pytest.raises(WorkLifecycleError):
        product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)


@pytest.mark.parametrize("h", ["direct-listing.content.attributes:first"], indirect=True)
@pytest.mark.parametrize("case", ["missing", "unrelated_ref", "carried", "wrong_child", "changed_answer", "wrong_attributes",
                                  "unconfirmed", "paused", "late", "version", "completed", "held", "wrong_chat", "wrong_role"])
def test_exhausted_saved_split_copy_with_unmatched_attributes(h, monkeypatch, case):
    from services.conversation_binding_service import conversation_binding_service
    from services.work_lifecycle import WorkLifecycleService

    service, store, _, _, ref = h
    source = "internal:listing"
    identity = {"id": "owner", "role": "admin", "_trusted_source": source}
    product = ProductWorkService(service, None, clock=service.clock)
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", 1000.0, None))
    def first_copy(body, on_cursor):
        current_request.get().before_send()
        cursor = {"conversation_id": "old-chat", "parent_message_id": "copy-answer"}
        on_cursor(cursor)
        return {**cursor, "content": "needs correction", "binding_status": "bound", "upstream_outcome": "completed"}
    service.runner = first_copy
    service.submit("owner", {"client_request_id": "copy", "client_conversation_id": "old-client",
        "model": "fixture-model", "provider_binding_id": "old-binding", "provider_account_identity": "old-account",
        "conversation_id": "old-chat", "parent_message_id": "old-answer",
        "messages": [{"role": "user", "content": "write copy"}],
        "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.content.copy:copy"}}, source=source)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "copy"
    service.admission.execute(claim)
    reads, sends, *_ = _stale_copy(h, monkeypatch, parent="copy-answer")
    service.recover("owner", "edit", explicit_ended_recheck=True)
    prep = service.read_account_handoff("owner", "edit", source=source)
    body = {**payload(prep["targets"][0]["target_account_ref"], prep["original_input_hash"], ref,
                      step="direct-listing.content.copy:child"),
            "context_refs": [ref] if case == "carried" else [], "mode": prep["mode"], "expected_product_work_version": 1}
    if case == "unrelated_ref":
        prior = service.read_retained_input("owner", "copy", source=source)
        body["context_refs"] = [{"request_id": "copy", "input_hash": prior["input_hash"],
                                 "result_sha256": hashlib.sha256(b"needs correction").hexdigest()}]
    service.submit_account_handoff("owner", "edit", body, source=source)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    result = service.read_snapshot("owner", "child")
    assert result["status"] == "succeeded" and result["content"] == "fresh copy"
    assert service.read_account_handoff("owner", "edit", source=source)["existing"]["redo_sends"] == 2
    monkeypatch.setattr(conversation_binding_service, "set_archived", lambda receipt, archived: {"archived": archived})
    if case != "unconfirmed":
        product.archive_retired_session(identity, "one-product", "edit", 1)
    proof = {"request_id": "child", "result_sha256": hashlib.sha256(result["content"].encode()).hexdigest(),
             "attributes_request_id": "first", "attributes_result_sha256": ref["result_sha256"]}
    if case == "wrong_child":
        proof["request_id"] = "copy"
    if case == "wrong_attributes":
        proof["attributes_result_sha256"] = "0" * 64
    if case == "changed_answer":
        proof["result_sha256"] = "0" * 64
    if case in {"paused", "late"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "child")
            row.update({"_recovery_paused": True} if case == "paused" else {"content": "changed"})
            store.write_receipt(db, "text", "owner", "child", row)
    if case in {"held", "wrong_chat", "wrong_role"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "first")
            if case == "held":
                row.update(recovery_claim_id="reader", recovery_lease_until=2000)
            elif case == "wrong_chat":
                row["conversation_id"] = "unrelated-chat"
            else:
                row["_product_work"]["step_ref"] = "direct-listing.content.copy:first"
            store.write_receipt(db, "text", "owner", "first", row)
    def close():
        return product.close(identity, "one-product", outcome="completed" if case == "completed" else "failed",
                             expected_version=2 if case == "version" else 1, results_saved=True, failed_copy_result=proof)
    if case not in {"missing", "unrelated_ref"}:
        with pytest.raises(WorkLifecycleError):
            close()
        return
    with pytest.raises(WorkLifecycleError):
        product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)
    from api import product_works
    monkeypatch.setattr(product_works, "require_identity", lambda *a, **kw: identity)
    monkeypatch.setattr(product_works, "trusted_source", lambda *_: source)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: product)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *a, **kw: identity)
    monkeypatch.setattr(ai, "trusted_source", lambda *_: source)
    app = FastAPI()
    app.include_router(product_works.create_router())
    app.include_router(ai.create_router())
    with TestClient(app) as client:
        prefix = "/api/conversation-bindings/text-requests/"
        mapping = client.get(prefix + "edit/account-handoff").json()
        assert mapping["existing"]["redo_sends"] == 2 and mapping["targets"] == []
        retained = client.get(prefix + "child/retained-input").json()
        assert retained["input"]["_text_account_handoff"]["context_refs"] == body["context_refs"]
        path = "/api/product-works/close"
        data = {"product_ref": "one-product", "results_saved": True, "outcome": "failed",
                "expected_version": 1, "failed_copy_result": proof}
        assert client.post(path, json={**data, "failed_copy_result": {**proof, "content": "not allowed"}}).status_code == 422
        response = client.post(path, json=data)
        assert response.status_code == 200, response.text
        assert response.json()["state"] == "closing"
    assert close()["state"] == "closing"
    assert WorkLifecycleService(service, None, clock=service.clock).process_one()
    assert product.get(identity, "one-product")["state"] == "failed"
    assert reads == ["edit"] and sends == ["edit", "child"]
    assert service.read_snapshot("owner", "child")["content"] == "fresh copy"
    assert service.read_snapshot("owner", "edit")["status"] == "unknown"


def _stopped_copy_without_transport_events(row, now):
    from test.test_incomplete_compact_successor import incomplete_document
    from services.public_chat_service import project_text_execution

    row.pop("_attempt_reason", None)
    row.pop("_attempt_finished_at", None)
    row.update(_execution_timeline=[], recovery_reason="REQUEST_RESULT_INCOMPLETE",
               recovery_error_code="UPSTREAM_OUTCOME_UNKNOWN", recovery_attempt=4,
               _result_wait_ended_at=now - 1, _result_observation_started_at=1.0,
               _result_last_checked_at=now, _result_no_progress_reads=3, upstream_unfinished=False)
    read = ConversationBindingService._read_text_request_result(None, row, document=incomplete_document(row))
    assert read["recovery_reason"] == "REQUEST_RESULT_INCOMPLETE"
    row["_original_result_observation"] = read["_original_result_observation"]
    assert TextTaskService._end_stalled_incomplete_recovery(row, now)
    assert row["_attempt_reason"] == "ORIGINAL_RESULT_INCOMPLETE"
    execution = project_text_execution(row)
    assert execution["send_state"] == "attempted" and not execution.get("sent_at")


def test_qualified_legacy_copy_charges_one_possible_send_and_can_close(h, monkeypatch):
    from services.conversation_binding_service import conversation_binding_service
    from services.work_lifecycle import WorkLifecycleService

    service, store, *_ = h
    _registered_compact_copy_handoff(h, monkeypatch, old_incomplete=True)
    _compact_child_without_result(service, store)
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "bound")
    prep = service.read_account_handoff("owner", "bound", source="internal:listing")
    assert prep["existing"]["request_id"] == "child" and prep["targets"] == []
    assert prep["existing"]["redo_sends_upper_bound"] == 2 and "redo_sends" not in prep["existing"]
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "child", source="internal:listing")
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    monkeypatch.setattr(conversation_binding_service, "set_archived", lambda receipt, archived: {"archived": archived})
    product.archive_retired_session(identity, "one-product", "bound", 1)
    closed = product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)
    assert closed["state"] == "closing" and not closed["admission_control"]["slot_held"]
    assert WorkLifecycleService(service, None, clock=service.clock).process_one()
    assert product.get(identity, "one-product")["state"] == "failed"
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 3
        assert store.read_receipt(db, "text", "owner", "bound") == old


@pytest.mark.parametrize("change", ["success", "late", "progress", "intent", "lease", "wrong_hash",
                                    "paused", "newer_read", "still_running"])
def test_possible_copy_send_never_overrides_current_evidence(h, monkeypatch, change):
    service, store, *_ = h
    _registered_compact_copy_handoff(h, monkeypatch, old_incomplete=True)
    if change == "success":
        claim = service.admission.claim_next()
        assert claim and claim.request_id == "child"
        service.admission.execute(claim)
    else:
        _compact_child_without_result(service, store)
        with store.transaction() as db:
            rid = "child" if change == "late" else "bound"
            row = store.read_receipt(db, "text", "owner", rid)
            row.update({
                "late": {"status": "succeeded", "upstream_outcome": "completed", "_upstream_terminal": True,
                         "upstream_unfinished": False, "content": "late answer", "error_code": None},
                "progress": {"_result_last_progress_at": service._now(), "_result_no_progress_reads": 0},
                "intent": {"_result_last_checked_at": None, "_original_result_observation": None},
                "lease": {"recovery_claim_id": "reading", "recovery_lease_until": service._now() + 100},
                "wrong_hash": {"_supersedes_input_hash": "0" * 64},
                "paused": {"_recovery_paused": True},
                "newer_read": {"_result_last_checked_at": service._now(), "_attempt_finished_at": service._now()-1},
                "still_running": {"upstream_unfinished": True},
            }[change])
            store.write_receipt(db, "text", "owner", rid, row)
    try:
        existing = service.read_account_handoff("owner", "bound", source="internal:listing")["existing"]
    except ConversationBindingError:
        assert change in {"lease", "wrong_hash", "paused"}
    else:
        assert "redo_sends" not in existing
        if change in {"late", "success"}:
            assert existing["status"] == "succeeded" and existing["redo_sends_upper_bound"] == 2
        else:
            assert "redo_sends_upper_bound" not in existing
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    if change in {"success", "late"}:
        from services.conversation_binding_service import conversation_binding_service
        monkeypatch.setattr(conversation_binding_service, "set_archived", lambda receipt, archived: {"archived": archived})
        product.archive_retired_session(identity, "one-product", "bound", 1)
    else:
        with pytest.raises(WorkLifecycleError):
            product.archive_retired_session(identity, "one-product", "bound", 1)
    with pytest.raises(WorkLifecycleError):
        product.close(identity, "one-product", outcome="failed", results_saved=True, expected_version=1)


def test_copy_budget_ignores_confirmed_unsent_and_requires_qualified_legacy_read(h, monkeypatch):
    from services.text_account_handoff import _copy_redo_sends
    service, store, *_ = h
    _registered_compact_copy_handoff(h, monkeypatch, old_incomplete=True)
    with store.connect() as db:
        first, possible = [store.read_receipt(db, "text", "owner", rid) for rid in ("first", "bound")]
    unsent = {"status": "failed", "upstream_outcome": "not_sent", "_submission_started": False}
    assert _copy_redo_sends([first, unsent], service._now()) == 0
    assert _copy_redo_sends([first, unsent, possible]) is None
    assert _copy_redo_sends([first, unsent, possible], service._now()) == 1
    assert _copy_redo_sends([first, possible, {**first, "request_id": "child"}], service._now()) == 2
    assert _copy_redo_sends([first, {**possible, "send_count": 2}], service._now()) is None
    assert _copy_redo_sends([first, {**possible, "_original_result_observation": None}], service._now()) is None


@pytest.mark.parametrize("shape,expected", [
    ("scan", 1), ("uncounted_scan", None), ("parents_absent", 1), ("parent_present", None),
    ("missing_outcome", None), ("intent_only", None), ("true_send", 1),
])
def test_copy_upper_bound_reuses_real_read_predicates(h, monkeypatch, shape, expected):
    from services.text_account_handoff import _copy_redo_sends
    service, store, *_ = h
    _registered_compact_copy_handoff(h, monkeypatch, old_incomplete=True)
    with store.connect() as db:
        first, old = [store.read_receipt(db, "text", "owner", rid) for rid in ("first", "bound")]
    if shape in {"scan", "uncounted_scan"}:
        old.update(status="failed", error_code="RESULT_UNRECOVERABLE", _attempt_reason=None,
                   recovery_reason="REQUEST_CONVERSATION_SCAN_INCOMPLETE",
                   recovery_no_result_reads=3 if shape == "scan" else 0)
    elif shape in {"parents_absent", "parent_present"}:
        old.pop("upstream_outcome")
        old.update(_attempt_reason="REQUEST_PARENT_MISMATCH", recovery_reason="REQUEST_PARENT_MISMATCH",
                   recovery_error_code="CONVERSATION_BINDING_MISMATCH", recovery_phase="conversation_detail",
                   request_parent_message_id="old-answer", _submission_parent_message_id="old-answer",
                   recovery_last_read_error={"phase": "conversation_detail", "category": "other",
                       "http_status": None, "retry_after_seconds": None, "candidate_ref": None,
                       "observed_parent_ref": hashlib.sha256(b"another").hexdigest()[:16],
                       "expected_parent_present": shape == "parent_present", "submission_parent_present": False})
    elif shape == "missing_outcome":
        old.pop("upstream_outcome")
    elif shape == "intent_only":
        old.update(_attempt_reason=None, _attempt_finished_at=None, recovery_attempt=0)
    elif shape == "true_send":
        old["_execution_timeline"] = [{"stage": "send_call_started", "at": 12}]
    assert _copy_redo_sends([first, old]) == (1 if shape == "true_send" else None)
    assert _copy_redo_sends([first, old], service._now()) == expected


def test_failed_review_close_archives_exact_late_original_without_adopting_it(h, monkeypatch):
    from services.work_lifecycle import WorkLifecycleService

    service, store, child, _, observed, _ = _twice_refused_review(h, monkeypatch)
    proof = {"request_id": "child", "resumed_at": observed["handoff_unsent_failed_resume_at"]}
    product = ProductWorkService(service, None, clock=service.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}

    def close():
        return product.close(identity, "one-product", expected_version=1, results_saved=True,
                             outcome="failed", failed_review_resume=proof)

    def read(receipt):
        user = receipt["request_message_id"]
        document = {"conversation_id": receipt["conversation_id"], "current_node": "late-id",
                    "mapping": {"expected": {"message": None},
                                user: {"parent": "expected", "message": {"id": user, "author": {"role": "user"}}},
                                "late-id": {"parent": user, "message": {
                                    "id": "late-id", "author": {"role": "assistant"},
                                    "status": "finished_successfully", "end_turn": True, "channel": "final",
                                    "content": {"content_type": "text", "parts": ["late original"]}}}}}
        return ConversationBindingService._read_text_request_result(None, receipt, document=document)

    service.recovery_reader = read
    assert service.recover("owner", "first", explicit_ended_recheck=True)["status"] == "succeeded"
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "first")
    assert old["_upstream_terminal"] is False
    assert old["_turn_end_evidence"]["final_message_id"] == old["parent_message_id"] == "late-id"
    for receipt, change in (
            (child, {"status": "succeeded", "content": "current", "upstream_outcome": "completed",
                     "_submission_started": True}),
            (old, {"_turn_end_evidence": None}),
            (old, {"_turn_end_evidence": {**old["_turn_end_evidence"], "final_message_id": "other"}}),
            (old, {"_recovery_suppressed": True}), (old, {"_recovery_paused": True}),
            (old, {"upstream_unfinished": True}), (old, {"provider_account_identity": "different"}),
            (old, {"recovery_claim_id": "live", "recovery_lease_until": service._now() + 5})):
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", receipt["request_id"], {**receipt, **change})
        with pytest.raises(WorkLifecycleError):
            close()
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", receipt["request_id"], receipt)

    with store.transaction() as db:
        parent = store.runtime(db, old["_product_work_key"])
        meta = {**old["_product_work"], "step_ref": "direct-listing.content.copy:unrelated"}
        unrelated = {**old, "request_id": "unrelated", "_product_work": meta, "status": "unknown",
                     "upstream_outcome": "unknown", "client_conversation_id": "different-logic",
                     "conversation_id": "other-chat", "content": None, "_turn_end_evidence": None}
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("owner", "unrelated", "f"*64, json.dumps(unrelated)))
        member = {"kind": "text", "owner": "owner", "request_id": "unrelated", "step_ref": meta["step_ref"]}
        store.set_runtime(db, parent["key"], {**parent, "members": [member, *parent["members"]]})
    with pytest.raises(WorkLifecycleError) as blocked:
        close()
    assert blocked.value.code == "PRODUCT_WORK_TURN_UNFINISHED"
    with store.transaction() as db:
        store.set_runtime(db, parent["key"], parent)
        db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("owner", "unrelated"))
    view = close()
    assert view["state"] == "closing" and not view["admission_control"]["slot_held"]
    with store.connect() as db:
        assert store.runtime(db, parent["key"])["active_session"]["request_id"] == "child"
        assert store.read_receipt(db, "text", "owner", "first") == old
        assert store.read_receipt(db, "text", "owner", "child") == child
    archives = []

    def archive(receipt, archived):
        assert archived is True and receipt["parent_message_id"] == "late-id"
        archives.append(receipt["request_id"])
        return {"archived": True}

    monkeypatch.setattr("services.conversation_binding_service.conversation_binding_service.set_archived", archive)
    assert WorkLifecycleService(service, None, clock=service.clock).process_one()
    final = product.get(identity, "one-product")
    assert final["state"] == "failed" and not final["slot_held"] and archives == ["first"]
    assert final["retired_sessions"][0]["archive_status"] == "confirmed"


@pytest.mark.parametrize("change", [
    "exact", "other_text", "other_asset", "file_unreadable", "wrong_order", "other_hash", "other_binding",
    "unsigned_url", "unsubmitted", "duplicate_user", "other_final", "in_progress", "missing_final_proof",
    "missing_parent", "paused", "stale_thought",
])
def test_explicit_mismatched_review_requires_the_original_user_and_every_sent_image(h, monkeypatch, change):
    import base64
    from io import BytesIO
    from types import SimpleNamespace
    from PIL import Image
    from services.openai_backend_api import OpenAIBackendAPI
    from services.protocol.conversation import normalize_messages

    service, store, *_ = h
    _, mapping, user = _parent_read(h, parent_present=True)
    mapping["other"] = {"message": None}
    if change == "stale_thought":
        _review_thought(mapping, user)
    images = []
    for color in ("red", "blue"):
        buf = BytesIO()
        Image.new("RGB", (2, 2), color).save(buf, format="PNG")
        images.append(buf.getvalue())
    digest = hashlib.sha256(images[0]).hexdigest()
    url = "https://local.invalid/ozon/fast-listing/generated-main-images/org/product/" + digest + ".png"
    data = ["data:image/png;base64," + base64.b64encode(x).decode() for x in images]
    content = [{"type": "text", "text": "Review this exact item."},
               {"type": "image_url", "image_url": {"url": data[0]}},
               {"type": "text", "text": " Compare with source."},
               {"type": "image_url", "image_url": {"url": data[1]}}]
    files, downloads, reads = {}, [], []

    def upload(value, name):
        file_id = "file-" + str(len(files))
        raw = base64.b64decode(value.split(",", 1)[1])
        files[file_id] = raw
        return {"file_id": file_id, "width": 2, "height": 2, "file_size": len(raw),
                "file_name": name, "mime_type": "image/png"}

    def download(urls):
        downloads.extend(urls)
        if change == "file_unreadable":
            raise OSError("unavailable")
        return [files[urls[0]]]

    backend = SimpleNamespace(access_token="fixture", text_request_message_id=user, _upload_image=upload,
                              _get_file_download_url=lambda file_id: file_id, download_image_bytes=download)
    sent = OpenAIBackendAPI._api_messages_to_conversation_messages(
        backend, normalize_messages([{"role": "user", "content": content}]))[-1]
    mapping[user]["message"] = sent
    content[1]["image_url"]["url"] = "https://local.invalid/mutable.png" if change == "unsigned_url" else url
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner", "first")
        body = store.load_input(original["_input_ref"])
        body["messages"][0]["content"] = content
        if change == "other_binding":
            body["provider_binding_id"] = "other"
        original["_input_ref"] = store.save_input(body)
        store.write_receipt(db, "text", "owner", "first", original)
        request_hash = service._submission_identity("owner", body)[1]
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   ("0"*64 if change == "other_hash" else request_hash, "owner", "first"))

    def get_conversation(chat, **options):
        assert chat == "old-chat" and options["deadline_monotonic"] is not None
        reads.append(chat)
        return {"conversation_id": chat, "current_node": "reply", "mapping": mapping}

    backend._get_conversation = get_conversation
    backend.close = lambda: None
    monkeypatch.setattr(account_service, "get_bound_account_identity", lambda binding: "old-account")
    monkeypatch.setattr(account_service, "get_bound_text_access_token", lambda binding, model: "fixture")
    monkeypatch.setattr("services.conversation_binding_service.OpenAIBackendAPI", lambda access_token: backend)
    service.recovery_reader = ConversationBindingService().read_text_request
    service.runner = lambda *_a, **_k: pytest.fail("must never generate")
    assert service.read("owner", "first")["recovery_stop_reason"] == "REQUEST_PARENT_MISMATCH"
    assert not downloads
    if change == "other_text":
        sent["content"]["parts"][-1] += "x"
    elif change == "other_asset":
        files["file-1"] = files["file-0"]
    elif change == "wrong_order":
        sent["content"]["parts"][:2] = reversed(sent["content"]["parts"][:2])
    elif change == "duplicate_user":
        mapping["alias"] = mapping[user]
    elif change == "other_final":
        mapping["second"] = {"parent": user, "message": {**mapping["reply"]["message"], "id": "second"}}
    elif change == "in_progress":
        mapping["reply"]["message"].update(status="in_progress", end_turn=False)
    elif change == "missing_final_proof":
        mapping["reply"]["message"].pop("end_turn")
    elif change == "missing_parent":
        del mapping["expected"]
    elif change in {"paused", "unsubmitted"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "first")
            row.update({"_recovery_paused": True} if change == "paused" else {"_submission_started": False})
            store.write_receipt(db, "text", "owner", "first", row)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda _: {"id": "owner", "role": "user"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_: "internal:listing")
    app = FastAPI()
    app.include_router(ai.create_router())
    with TestClient(app) as client:
        response = client.post("/api/conversation-bindings/text-requests/first/recover", json={})
    assert response.status_code == 200
    result = response.json()
    with store.connect() as db:
        saved = store.read_receipt(db, "text", "owner", "first")
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
    assert mapping[user]["parent"] == "other" and saved["request_parent_message_id"] == "expected"
    assert saved["_input_ref"] == original["_input_ref"] and "_review_recheck" not in saved
    assert reads == ["old-chat"] * (1 if change == "paused" else 2)
    if change in {"exact", "stale_thought"}:
        assert downloads == ["file-0", "file-1"]
        assert result["status"] == "succeeded" and result["content"] == "answer"
        assert saved["_turn_end_evidence"]["final_message_id"] == "reply"
        assert service.read("owner", "first")["content"] == "answer" and len(reads) == 2
    else:
        assert result["status"] == "unknown" and not result.get("content")
        if change not in {"other_asset", "file_unreadable", "wrong_order"}:
            assert not downloads


@pytest.mark.parametrize("h", ["direct-listing.content.attributes:first"], indirect=True)
@pytest.mark.parametrize("case", ["missing", "stopped", "carried", "paused", "mutated", "exhausted",
                                  "post_pause", "stopped_exhausted", "bad_hash", "input_drift", "over_budget", "lost_claim",
                                  "unconfirmed", "drift_after_get", "stopped_blocked", "stopped_intent"])
def test_last_copy_redo_from_saved_or_stopped_session(h, monkeypatch, case):
    from services.conversation_binding_service import conversation_binding_service
    from services.work_lifecycle import WorkLifecycleService
    service, store, _, _, ref = h
    src = "internal:listing"
    identity = {"id": "owner", "role": "admin", "_trusted_source": src}
    product = ProductWorkService(service, None, clock=service.clock)
    reads, sends, *_ = _stale_copy(h, monkeypatch)
    assert service.recover("owner", "edit", explicit_ended_recheck=True)["status"] == "unknown"
    def prepare(rid):
        return service.read_account_handoff("owner", rid, source=src)
    def request(prep, rid):
        return {**payload(prep["targets"][0]["target_account_ref"], prep["original_input_hash"], ref,
                         step="direct-listing.content.copy:" + rid),
                "client_request_id": rid, "mode": prep["mode"], "expected_product_work_version": 1}
    first = request(prepare("edit"), "child")
    if case != "carried":
        first["context_refs"] = []
    service.submit_account_handoff("owner", "edit", first, source=src)
    monkeypatch.setattr(conversation_binding_service, "set_archived", lambda receipt, archived: {"archived": archived})
    if case.startswith("stopped"):
        sends.extend(_compact_child_without_result(service, store))
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "child")
            _stopped_copy_without_transport_events(row, service._now())
            store.write_receipt(db, "text", "owner", "child", row)
        if case == "stopped_intent":
            with store.transaction() as db:
                row["_result_last_checked_at"] = None
                store.write_receipt(db, "text", "owner", "child", row)
            assert "redo_sends_upper_bound" not in prepare("edit")["existing"]
            with pytest.raises(ConversationBindingError):
                prepare("child")
            return
        assert prepare("edit")["existing"]["redo_sends_upper_bound"] == 1
        if case == "stopped_blocked":
            monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "blocked")
            assert prepare("child")["targets"] == []
            return
    else:
        service.admission.execute(service.admission.claim_next())
        assert prepare("edit")["existing"]["redo_sends"] == 1
    with store.connect() as db:
        child = store.read_receipt(db, "text", "owner", "child")
    service.clock.now = max(service.clock.now, (child.get("_claim_until") or 0) + 1)
    if case == "unconfirmed":
        assert prepare("child").get("mode") is None
        return
    if not case.startswith("stopped"):
        product.archive_retired_session(identity, "one-product", "edit", 1)
    if case in {"paused", "over_budget", "lost_claim"}:
        with store.transaction() as db:
            rid = "edit" if case == "over_budget" else "first"
            row = store.read_receipt(db, "text", "owner", rid)
            row.update({"paused": {"_recovery_paused": True}, "over_budget": {"send_count": 2},
                        "lost_claim": {"recovery_claim_id": "reader", "recovery_lease_until": 2000}}[case])
            store.write_receipt(db, "text", "owner", rid, row)
    prep = prepare("child")
    if case in {"carried", "paused", "over_budget", "lost_claim"}:
        assert prep.get("mode") is None
        return
    assert prep["mode"] == "unavailable_new_session" and prep["original_status"] == (
        "unknown" if case.startswith("stopped") else "succeeded")
    body = request(prep, "last")
    def submit(**changes):
        return service.submit_account_handoff("owner", "child", {**body, **changes}, source=src)
    if not case.startswith("stopped"):
        assert prep["reason"] == "missing_attributes_context"
        proof = {"request_id": "child", "result_sha256": hashlib.sha256(b"fresh copy").hexdigest(),
                 "attributes_request_id": "first", "attributes_result_sha256": ref["result_sha256"]}
        with pytest.raises(ConversationBindingError):
            submit()
        body["failed_copy_result"] = proof
        for key in proof:
            with pytest.raises(ConversationBindingError):
                submit(failed_copy_result={**proof, key: "a" * 64})
        with pytest.raises(ConversationBindingError):
            submit(context_refs=[])
    if case == "drift_after_get":
        with store.transaction() as db:
            old = store.read_receipt(db, "text", "owner", "first")
            old["content"] = "new attributes"
            store.write_receipt(db, "text", "owner", "first", old)
        with pytest.raises(ConversationBindingError):
            submit()
        with store.connect() as db:
            assert store.read_receipt(db, "text", "owner", "last") is None
        return
    if case in {"bad_hash", "input_drift"}:
        change = ({"context_refs": [{**ref, "input_hash": "0" * 64}]} if case == "bad_hash" else
                  {"original_input_hash": "a" * 64})
        with pytest.raises(ConversationBindingError):
            submit(**change)
        assert service.read_snapshot("owner", "child")["content"] == "fresh copy"
        return
    if case == "missing":
        monkeypatch.setattr(ai, "text_task_service", service)
        monkeypatch.setattr(ai, "trusted_source", lambda *_: src)
        monkeypatch.setattr(ai, "require_identity", lambda *a, **kw: identity)
        app = FastAPI()
        app.include_router(ai.create_router())
        with TestClient(app) as client:
            path = "/api/conversation-bindings/text-requests/child/account-handoff"
            assert client.get(path).json()["reason"] == "missing_attributes_context"
            response = client.post(path, json=body)
            assert response.status_code == 200, response.text
            assert response.json()["request_id"] == "last"
            assert client.get(path).json()["existing"]["request_id"] == "last"
    else:
        assert submit()["request_id"] == "last"
    assert submit()["request_id"] == "last"
    assert prepare("child")["existing"]["request_id"] == "last"
    with pytest.raises(ConversationBindingError):
        submit(client_request_id="fork")
    def last(body, on_cursor):
        current_request.get().before_send()
        sends.append(body["client_request_id"])
        cursor = {"conversation_id": "final-chat", "parent_message_id": "final-answer"}
        on_cursor(cursor)
        if case.endswith("exhausted"):
            raise RuntimeError("synthetic interrupted stream")
        return {**cursor, "content": "corrected copy", "binding_status": "bound", "upstream_outcome": "completed"}
    service.runner = last
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "last"
    if case in {"mutated", "post_pause"}:
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "child")
            row.update(content="replacement" if case == "mutated" else "fresh copy", _recovery_paused=case == "post_pause")
            store.write_receipt(db, "text", "owner", "child", row)
        with pytest.raises(ConversationBindingError):
            claim.before_send()
        assert sends == ["edit", "child"]
        return
    service.admission.execute(claim)
    assert sends == ["edit", "child", "last"]
    if case.endswith("exhausted"):
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "last")
            assert row["status"] == "unknown"
            row.update(_executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
                       _upstream_terminal=False, upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                       _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=service._now(),
                       _result_last_checked_at=service._now(), recovery_attempt=1)
            store.write_receipt(db, "text", "owner", "last", row)
        assert prepare("child")["existing"]["redo_sends_upper_bound"] == 2
        with pytest.raises(ConversationBindingError):
            prepare("last")
    else:
        assert service.read_snapshot("owner", "last")["content"] == "corrected copy"
        assert prepare("child")["existing"].get("redo_sends_upper_bound" if case.startswith("stopped") else "redo_sends") == 2
    if case.startswith("stopped"):
        product.archive_retired_session(identity, "one-product", "edit", 1)
    product.archive_retired_session(identity, "one-product", "child", 1)
    outcome = "failed" if case.endswith("exhausted") else "completed"
    assert product.close(identity, "one-product", outcome=outcome, results_saved=True, expected_version=1)["state"] == "closing"
    assert WorkLifecycleService(service, None, clock=service.clock).process_one()
    assert product.get(identity, "one-product")["state"] == outcome


@pytest.mark.parametrize("operation", ["reenable", "reappear", "alias", "change_during_scan"])
def test_archived_exit_never_uses_a_stale_account_file(h, monkeypatch, operation):
    from services.account_exit import archived_exit, record_archived_work
    from services.account_state_lock import AccountStateBusy
    store = h[1]
    _queued_bound(h)
    accounts, disabled = _retire_archived(h, remove=False)
    other = AccountService(accounts.storage)
    token = disabled["access_token"]
    def publish():
        return record_archived_work(store, disabled, archived={"old-chat"}, visible=set())
    if operation == "reenable":
        other.update_account(token, {"status": "正常"})
        with pytest.raises(ValueError, match="IDENTITY_CHANGED"):
            publish()
        return
    if operation == "change_during_scan":
        import services.account_exit as exit_module
        original_key = exit_module._key
        changed = False
        def replace(row):
            nonlocal changed
            if not changed:
                changed = True
                other.update_account(token, {"status": "正常"})
            return original_key(row)
        monkeypatch.setattr(exit_module, "_key", replace)
        with pytest.raises((ValueError, AccountStateBusy)):
            publish()
        assert changed
        with store.connect() as db:
            receipt = store.read_receipt(db, "text", "owner", "first")
            assert store.runtime(db, original_key(receipt)) is None
        return
    assert publish() == 1
    assert accounts.delete_accounts([token])["removed"] == 1
    with other.admission_transaction():
        if operation == "reappear":
            other._accounts[token] = {**disabled, "status": "正常"}
        else:
            other._accounts["new-token"]["conversation_binding_ids"] = ["old-binding", "new-binding"]
        other._save_accounts()
    with store.connect() as db:
        receipt = store.read_receipt(db, "text", "owner", "first")
        # No stale observation is permission to omit a live archive.
        try:
            assert not archived_exit(store, db, receipt)
        except AccountStateBusy:
            pass
        with accounts.admission_transaction():
            assert not archived_exit(store, db, receipt)


def test_handoff_read_refreshes_retired_authority_after_another_instance_removed_login(h):
    from services.account_exit import record_archived_work
    service, store = h[:2]
    _queued_bound(h)
    accounts, disabled = _retire_archived(h, remove=False)
    assert record_archived_work(store, disabled, archived={"old-chat"}, visible=set()) == 1
    other = AccountService(accounts.storage)
    assert other.delete_accounts([disabled["access_token"]])["removed"] == 1
    offer = service.read_account_handoff("owner", "old", source="internal:listing")
    assert offer["original_bound_model_eligibility"]["reason"] == "account_retired"
    assert len(offer["targets"]) == 1


def test_archived_exit_releases_authority_only_after_registration_commit(h, monkeypatch):
    from contextlib import contextmanager
    service, _, _, _, _ = h
    request = _queued_bound(h)
    accounts, _ = _retire_archived(h)
    peer = AccountService(accounts.storage)
    source = "internal:listing"
    _, history = service.queued_handoff_messages("owner", "old", request, source=source)
    transaction = service.store.transaction
    checks = []
    @contextmanager
    def inspect_commit(*args, **kwargs):
        with transaction(*args, **kwargs) as db:
            yield db
            if service.store.read_receipt(db, "text", "owner", "child"):
                guard = peer.admission_transaction()
                acquired = guard.acquire(blocking=False)
                if acquired:
                    guard.release()
                checks.append(acquired)
    monkeypatch.setattr(service.store, "transaction", inspect_commit)
    service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=history)
    assert checks and checks[0] is False
    guard = peer.admission_transaction()
    assert guard.acquire(blocking=False)
    guard.release()


@pytest.mark.parametrize("change", ["identity", "alias"])
@pytest.mark.parametrize("timing", ["before", "after"])
def test_archived_exit_is_current_through_child_registration(h, monkeypatch, change, timing):
    """A different admin process restores the original login before commit."""
    service, store, _, _, _ = h
    request, accounts, disabled = _queued_at_exit(h, "procurement.source-facts", timing)
    peer = AccountService(accounts.storage)
    source = "internal:listing"
    _, history = service.queued_handoff_messages("owner", "old", request, source=source)
    with store.connect() as db:
        before = store.read_receipt(db, "text", "owner", "old")
    prepare = service._prepare_supersede
    changed = False
    def restore_after_validation(*args, **kwargs):
        nonlocal changed
        result = prepare(*args, **kwargs)
        if args[3].get("request_id") == "child" and not args[0].execute("PRAGMA query_only").fetchone()[0]:
            with peer.admission_transaction():
                if change == "identity":
                    peer._accounts[disabled["access_token"]] = {**disabled, "status": "正常"}
                else:
                    peer._accounts["new-token"]["conversation_binding_ids"] = ["old-binding", "new-binding"]
                peer._save_accounts()
            changed = True
        return result
    monkeypatch.setattr(service, "_prepare_supersede", restore_after_validation)
    with pytest.raises(ConversationBindingError) as exc:
        service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=history)
    assert changed and exc.value.code == "CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT"
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "old") == before
        assert store.read_receipt(db, "text", "owner", "child") is None


def test_queued_handoff_after_explicit_archived_exit_never_uses_the_old_login(h, monkeypatch):
    service, store, target, _, _ = h
    request = _queued_bound(h)
    source = "internal:listing"
    accounts = account_service.admission_accounts.__self__
    original = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == "old-account")
    # The default deletion path and an operator hold still provide no transfer authority.
    accounts.update_account(original["access_token"], {"status": "禁用"})
    assert not service.read_account_handoff("owner", "old", source=source)["targets"]
    from services.account_exit import record_archived_work
    disabled = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == "old-account")
    with pytest.raises(ValueError):
        record_archived_work(store, disabled, archived=set(), visible={"old-chat"})
    with pytest.raises(ValueError):
        record_archived_work(store, disabled, archived={"old-chat"}, visible={"old-chat"})
    assert record_archived_work(store, disabled, archived={"old-chat"}, visible={"personal"}) == 1
    assert not service.read_account_handoff("owner", "old", source=source)["targets"]
    assert accounts.delete_accounts([original["access_token"]])["removed"] == 1
    offer = service.read_account_handoff("owner", "old", source=source)
    assert offer["original_bound_model_eligibility"]["reason"] == "account_retired"
    assert [t["target_account_ref"] for t in offer["targets"]] == [target]
    _, history = service.queued_handoff_messages("owner", "old", request, source=source)
    assert [m["content"] for m in history] == ["source facts", "saved recognition", "write the listing"]
    child = service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=history)
    assert child["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.admission.claim_next() is None
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        assert old["status"] == "cancelled" and old["upstream_outcome"] == "not_sent"
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "saved recognition"
        current = store.read_receipt(db, "text", "owner", "child")
        assert current["status"] == "succeeded" and current["provider_account_identity"] == "new-account"
        records = db.execute("SELECT value FROM task_runtime WHERE name LIKE 'archived-exit:%'").fetchall()
        assert len(records) == 1
        assert all(s not in json.dumps(records) for s in ("old-token", "new-token", "personal", "source facts"))
    product = ProductWorkService(service, None, clock=service.clock)
    user = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    view = product.get(user, "one-product")
    assert product.close(user, "one-product", expected_version=view["version"])["archive"]["total"] == 1


@pytest.mark.parametrize("h", ["direct-listing.gallery.review:first"], indirect=True)
@pytest.mark.parametrize("damage", ["none", "other_step", "not_archived", "changed_input", "broken_chain",
                                     "duplicate_cursor", "unfinished", "sibling", "third_party",
                                     "legacy_empty", "wrong_request_parent", "wrong_submission_parent",
                                     "legacy_broken_chain"])
@pytest.mark.parametrize("timing", ["before", "after"])
def test_explicit_archived_exit_rebuilds_only_the_submitted_gallery_branch(h, damage, timing):
    service, store, target, _, context = h
    source = "internal:listing"
    turn = {"client_conversation_id": "old-client", "model": "fixture-model", "provider_binding_id": "old-binding",
            "provider_account_identity": "old-account", "conversation_id": "old-chat"}
    step = "direct-listing.generic.recovery"
    cursor = "old-answer"
    for i in range(1, 8):
        rid = f"other-{i}"
        kind = "direct-listing.content.copy" if damage == "other_step" and i == 3 else step
        service.submit("owner", {**turn, "client_request_id": rid,
            "parent_message_id": "different" if damage in {"broken_chain", "legacy_broken_chain"} and i == 2 else cursor,
            "messages": [{"role": "user", "content": "previous repair"}],
            "product_work": {"product_ref": "one-product", "step_ref": f"{kind}:{rid}"}}, source=source)
        cursor = f"reply-{i}"
        with store.transaction() as db:
            prior = store.read_receipt(db, "text", "owner", rid)
            prior.update(status="succeeded", upstream_outcome="completed", content="previous reply",
                         parent_message_id=cursor, _submission_started=True, _upstream_terminal=True,
                         _executing=False, _turn_reserved=False)
            if i in (1, 2, 3, 5, 6) and damage in {
                    "legacy_empty", "legacy_broken_chain", "wrong_request_parent", "wrong_submission_parent"}:
                prior.pop("_submission_parent_message_id", None)
                prior["request_parent_message_id"] = ""
                if i == 2 and damage == "wrong_request_parent":
                    prior["request_parent_message_id"] = "other-reply"
                if i == 2 and damage == "wrong_submission_parent":
                    prior["_submission_parent_message_id"] = "other-reply"
            store.write_receipt(db, "text", "owner", rid, prior)
    if damage == "not_archived":
        request = _queued_bound(h, step=step + ":old")
    else:
        request, _, _ = _queued_at_exit(h, "generic.recovery", timing)
    if damage in ("unfinished", "duplicate_cursor", "sibling", "third_party", "changed_input"):
        with store.transaction() as db:
            prior = store.read_receipt(db, "text", "owner", "other-4")
            prior.update({"unfinished": {"status": "unknown"},
                          "duplicate_cursor": {"parent_message_id": "old-answer"},
                          "sibling": {"conversation_id":"other-physical-chat"},
                          "third_party": {"_source": "internal:someone-else"},
                          "changed_input": {"_input_ref": "missing"}}[damage])
            store.write_receipt(db, "text", "owner", "other-4", prior)
    if damage not in {"none", "legacy_empty"}:
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "old", source=source)
        return
    if damage == "legacy_empty":
        from services import listing_program as program

        key, = program.waiting_text_keys(store)
        assert program.recover_waiting_text(service, key)
        assert not program.recover_waiting_text(service, key)
        child_id = program.retired_turn_id("old")
        with store.connect() as db:
            old = store.read_receipt(db, "text", "owner", "old")
            assert old["status"] == "cancelled" and not old["_submission_started"]
            child = store.read_receipt(db, "text", "owner", child_id)
            assert child["_supersedes_request_id"] == "old"
            messages = store.load_input(child["_input_ref"])["messages"]
    else:
        _, messages = service.queued_handoff_messages("owner", "old", request, source=source)
        child = service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=messages)
        child_id = child["request_id"]
        assert child_id == "child"
    assert [m["content"] for m in messages] == ["source facts", "saved recognition", "write the listing"]
    claim = service.admission.claim_next()
    assert claim and claim.request_id == child_id
    service.admission.execute(claim)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", child_id)["status"] == "succeeded"
        for i in range(1, 8):
            assert store.read_receipt(db, "text", "owner", f"other-{i}")["content"] == "previous reply"


@pytest.mark.parametrize("damage", ["same", "bound_elsewhere", "same_account", "stale_selector",
                                    "recovery_active", "gone", "changed", "reappeared"])
def test_explicit_archived_exit_is_local_and_exact(h, monkeypatch, damage):
    from services.account_exit import archived_exit, record_archived_work
    service, store, _, _, _ = h
    _queued_bound(h)
    accounts, disabled = _retire_archived(h, remove=False)
    if damage in {"bound_elsewhere", "same_account", "stale_selector"}:
        rows = accounts.admission_accounts()
        destination = next(a for a in rows if a["provider_account_identity"] == "new-account")
        if damage == "bound_elsewhere":
            destination["conversation_binding_ids"] = ["old-binding", "new-binding"]
        if damage == "same_account":
            destination["account_id"] = disabled["account_id"]
        if damage == "stale_selector":
            disabled = dict(disabled, access_token="retired-token")
        monkeypatch.setattr(account_service, "admission_accounts", lambda: rows)
    if damage == "recovery_active":
        with store.transaction() as db:
            prior = store.read_receipt(db, "text", "owner", "first")
            prior["recovery_lease_until"] = time.time() + 60
            store.write_receipt(db, "text", "owner", "first", prior)
    if damage == "gone":
        accounts.delete_accounts([disabled["access_token"]])
    def confirm():
        return record_archived_work(store, disabled, archived={"old-chat"}, visible=set())
    if damage in ("bound_elsewhere", "same_account", "stale_selector", "recovery_active", "gone"):
        with pytest.raises(ValueError):
            confirm()
        return
    assert confirm() == 1
    assert confirm() == 1
    if damage == "changed":
        with store.transaction() as db:
            prior = store.read_receipt(db, "text", "owner", "old")
            prior["_sequence"] += 1
            store.write_receipt(db, "text", "owner", "old", prior)
        with pytest.raises(ValueError):
            confirm()
        return
    accounts.delete_accounts([disabled["access_token"]])
    if damage == "reappeared":
        monkeypatch.setattr(account_service, "admission_accounts", lambda: [disabled])
    with store.connect() as db:
        prior = store.read_receipt(db, "text", "owner", "old")
        assert archived_exit(store, db, prior) is (damage == "same")
        for key in ("_source", "_product_work_key", "conversation_id", "provider_account_identity", "provider_binding_id"):
            assert not archived_exit(store, db, {**prior, key: "wrong"})


def _retire_archived(h, *, remove=True):
    from services.account_exit import record_archived_work
    accounts = account_service.admission_accounts.__self__
    original = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == "old-account")
    accounts.update_account(original["access_token"], {"status": "禁用"})
    disabled = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == "old-account")
    if remove:
        assert record_archived_work(h[1], disabled, archived={"old-chat"}, visible={"personal"}) == 1
        assert accounts.delete_accounts([original["access_token"]])["removed"] == 1
    return accounts, disabled


def _queued_at_exit(h, name, timing, *, refused=False):
    """A delayed worker may register the next local step after the physical inventory."""
    from services.account_exit import record_archived_work
    if timing == "after":
        accounts, disabled = _retire_archived(h)
    elif timing == "during":
        accounts, disabled = _retire_archived(h, remove=False)
        assert record_archived_work(h[1], disabled, archived={"old-chat"}, visible=set()) == 1
    request = _queued_bound(h, step=f"direct-listing.{name}:old")
    if refused:
        _refusal(h[1])
    if timing == "during":
        assert accounts.delete_accounts([disabled["access_token"]])["removed"] == 1
    elif timing == "before":
        accounts, disabled = _retire_archived(h)
    return request, accounts, disabled



def test_account_exit_replay_no_longer_parks_the_original_job(h, monkeypatch):
    import asyncio
    from contextlib import aclosing
    from types import SimpleNamespace
    from api import product_works as api

    service, store = h[:2]
    _queued_bound(h)
    monkeypatch.setattr(api, "require_identity", lambda *a, **kw: {"id": "owner", "role": "admin"})

    async def connected():
        return False

    async def events():
        request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace(),
                                  query_params={"include_waiting": "true"}, is_disconnected=connected)
        def stream():
            return aclosing(api.product_events(request, "auth", service, "owner", "internal:listing", "org"))

        async with stream() as current:
            assert "subscribed" in await anext(current)
            assert '"waiting":true' in await anext(current)
            assert "caught_up" in await anext(current)
            _retire_archived(h)
            with store.transaction() as db:
                old = store.read_receipt(db, "text", "owner", "old")
                store.write_receipt(db, "text", "owner", "old", old)
            release = await asyncio.wait_for(anext(current), 2)
            assert "product_wait" in release and '"request_id":"old"' in release
            assert '"waiting":false' in release and "result_ready" not in release
        async with stream() as resumed:
            assert "subscribed" in await anext(resumed)
            assert "caught_up" in await anext(resumed)

    asyncio.run(events())


def _wait_hint(store, rid="old"):
    from api.product_works import _ready_turns
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    return _ready_turns(store, identity, "owner", "internal:listing", "org",
                        [("text", rid)], include_waiting=True)


@pytest.mark.parametrize("change", ["none", "no_archive", "program", "sending", "held", "paused"])
def test_product_wait_reopens_only_legacy_queued_work_on_an_archived_binding(h, change):
    service, store = h[:2]
    _queued_bound(h, step="direct-listing.gallery.review:old")
    waiting = {"kind": "text", "request_id": "old", "waiting": True}
    assert _wait_hint(store) == [waiting]
    if change == "no_archive":
        accounts, disabled = _retire_archived(h, remove=False)
        assert accounts.delete_accounts([disabled["access_token"]])["removed"] == 1
    else:
        _retire_archived(h)
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "old")
        if change == "program":
            row["_listing_program"] = "pool-owned"
        elif change == "sending":
            row.update(status="running", _submission_started=True)
        elif change == "held":
            row["_send_hold"] = True
        elif change == "paused":
            parent = store.runtime(db, row["_product_work_key"])
            parent["admission_control"] = {"state": "paused", "version": 1, "slot_held": False}
            store.set_runtime(db, parent["key"], parent)
        store.write_receipt(db, "text", "owner", "old", row)
    if change in {"paused", "held"}:
        assert not _wait_hint(store)
    else:
        assert _wait_hint(store) == [{**waiting, "waiting": change != "none"}]
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "old") == row
        assert len(db.execute("SELECT id FROM requests WHERE owner='owner'").fetchall()) == 2
    if change == "none":
        offer = service.read_account_handoff("owner", "old", source="internal:listing")
        assert offer["original_bound_model_eligibility"]["reason"] == "account_retired"


@pytest.mark.parametrize("timing", ["before", "during", "after"])
@pytest.mark.parametrize("name,refused", [
    ("procurement.source-facts", False), ("procurement.source-facts", True),
    ("content.attributes", False), ("gallery.review", False),
    ("content.copy", False), ("generic.recovery", False),
])
def test_explicit_archived_exit_continues_proven_steps_once(h, name, refused, timing):
    service, store, target, _, _ = h
    request, _, _ = _queued_at_exit(h, name, timing, refused=refused)
    assert _wait_hint(store) == [{"kind": "text", "request_id": "old", "waiting": False}]
    source = "internal:listing"
    offer = service.read_account_handoff("owner", "old", source=source)
    assert offer["mode"] == "queued_unsent" and offer["original_bound_model_eligibility"]["reason"] == "account_retired"
    assert [t["target_account_ref"] for t in offer["targets"]] == [target]
    _, history = service.queued_handoff_messages("owner", "old", request, source=source)
    for _ in range(2):
        child = service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=history)
        assert child["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.admission.claim_next() is None
    with store.connect() as db:
        original = store.read_receipt(db, "text", "owner", "old")
        assert original["status"] == "cancelled" and original["upstream_outcome"] == "not_sent"
        assert not original["_submission_started"]
        assert store.read_receipt(db, "text", "owner", "child")["status"] == "succeeded"
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3
    product = ProductWorkService(service, None, clock=service.clock)
    user = {"id": "owner", "role": "admin", "_trusted_source": source}
    view = product.get(user, "one-product")
    assert product.close(user, "one-product", expected_version=view["version"])["archive"]["total"] == 1


@pytest.mark.parametrize("name", ["content.attributes", "procurement.source-facts"])
@pytest.mark.parametrize("change", ["identity", "alias"])
@pytest.mark.parametrize("damage", ["pause", "missing archive", "wrong source"])
@pytest.mark.parametrize("timing", ["before", "after"])
def test_archived_exit_completed_mapping_survives_rejoin_only_for_readback(h, name, change, damage, timing):
    service, store, target, _, _ = h
    request, accounts, disabled = _queued_at_exit(h, name, timing)
    source = "internal:listing"
    _, history = service.queued_handoff_messages("owner", "old", request, source=source)
    service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=history)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    first = service.read_account_handoff("owner", "old", source=source)
    assert first["existing"]["status"] == "succeeded"
    peer = AccountService(accounts.storage)
    with peer.admission_transaction():
        if change == "identity":
            peer._accounts[disabled["access_token"]] = {**disabled, "status": "正常"}
        else:
            peer._accounts["new-token"]["conversation_binding_ids"] = ["old-binding", "new-binding"]
        peer._save_accounts()
    read = service.read_account_handoff("owner", "old", source=source)
    assert read["original_status"] == "cancelled" and read["mode"] == "queued_unsent"
    assert read["existing"] == first["existing"] and not read["targets"]
    assert read["existing"]["request_id"] == "child" and read["existing"]["target_account_ref"] == target
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "old", source=source, for_submission=True)
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        if damage == "pause":
            child["_recovery_paused"] = True
        elif damage == "missing archive":
            from services.account_exit import _key
            old = store.read_receipt(db, "text", "owner", "old")
            store.set_runtime(db, _key(old), {"last_sequence": 0})
        else:
            child["_supersedes_request_id"] = "other"
        store.write_receipt(db, "text", "owner", "child", child)
    with pytest.raises(ConversationBindingError):
        service.read_account_handoff("owner", "old", source=source)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3


def _refusal(store, **changes):
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        ref = hashlib.sha256(b"owner:old").hexdigest()[:24]
        old.update(_executing=False, _claim_until=0, upstream_outcome="not_sent",
                   upstream_unfinished=False, _submission_parent_message_id="old-answer")
        old["_execution_timeline"].extend([{"stage": "execution_claimed"},
            {**{"stage": "pre_submit_failure", "phase": "before_submit", "request_ref": ref,
                "error_type": "AdmissionLost", "reason": "account_unavailable"}, **changes}])
        store.write_receipt(db, "text", "owner", "old", old)


@pytest.mark.parametrize("case", ["just_deleted", "disabled", "in_flight", "wrong_identity", "after_inventory",
                                   "unknown", "user_pause", "sent", "sibling", "invalid_proof",
                                   "failed_during_send", "another_request", "unrelated_step"])
def test_explicit_archived_exit_cannot_invent_a_transfer(h, case):
    from services.account_exit import record_archived_work
    service, store, _, _, _ = h
    req = _queued_bound(h, step="direct-listing.unrelated:old" if case == "unrelated_step" else "direct-listing.content.copy:old")
    accounts, disabled = _retire_archived(h, remove=False)
    if case == "failed_during_send":
        _refusal(store, phase="after_submit")
    if case == "another_request":
        _refusal(store, request_ref="not-this-request")
    if case in ("in_flight", "wrong_identity"):
        with store.transaction() as db:
            r = store.read_receipt(db, "text", "owner", "old")
            if case == "in_flight":
                r.update(status="running")
            else:
                r["provider_binding_id"] = "unrelated-binding"
            store.write_receipt(db, "text", "owner", "old", r)
        with pytest.raises(ValueError):
            record_archived_work(store, disabled, archived={"old-chat"}, visible=set())
        with store.connect() as db:
            assert not db.execute("SELECT 1 FROM task_runtime WHERE name LIKE 'archived-exit:%'").fetchone()
        return
    if case != "just_deleted":
        record_archived_work(store, disabled, archived={"old-chat"}, visible=set())
    if case != "disabled":
        accounts.delete_accounts([disabled["access_token"]])
    with store.transaction() as db:
        r = store.read_receipt(db, "text", "owner", "old")
        if case == "after_inventory":
            r["_sequence"] += 1
        if case == "unknown":
            r.update(status="unknown", upstream_outcome="unknown")
        if case == "user_pause":
            r.update(_send_hold=True)
        if case == "sent":
            r["_execution_timeline"].append({"stage":"send_call_started"})
        if case == "sibling":
            r["conversation_id"] = "other-chat"
        if case == "invalid_proof":
            db.execute("UPDATE task_runtime SET value='{}' WHERE name LIKE 'archived-exit:%'")
        # Neither a stale receipt field nor a client-supplied proof grants permission.
        r.update(_archived_account_exit=True, _queued_transfer={"archived_exit": True})
        store.write_receipt(db, "text", "owner", "old", r)
    try:
        assert not service.read_account_handoff("owner", "old", source="internal:listing")["targets"]
    except ConversationBindingError:
        pass
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "old", req, source="internal:listing", filtered_messages=[])
    with store.connect() as db:
        assert not store.read_receipt(db, "text", "owner", "child")
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


@pytest.mark.parametrize("change", [
    "claimed", "sent", "unknown", "hold", "wrong_parent", "other_client", "newer_answer",
    "bad_sequence", "not_saved", "changed_request", "wrong_owner",
])
def test_new_unsent_turn_requires_the_last_archived_answer(h, change):
    from services.account_exit import _key, covered_by_archive
    service, store, _, _, _ = h
    request, _, _ = _queued_at_exit(h, "content.attributes", "after")
    source = "internal:listing"
    with store.transaction() as db:
        draft = store.read_receipt(db, "text", "owner", "old")
        first = store.read_receipt(db, "text", "owner", "first")
        inventory = store.runtime(db, _key(first))
        assert inventory["last_sequence"] == first["_sequence"] < draft["_sequence"]
        assert not covered_by_archive(store, db, draft)
        assert covered_by_archive(store, db, draft, queued_owner="owner")
        if change == "newer_answer":
            first["_sequence"] = store.next_sequence(db)
        elif change == "not_saved":
            first["status"] = "unknown"
        elif change == "wrong_owner":
            assert not covered_by_archive(store, db, draft, queued_owner="someone-else")
            return
        else:
            draft.update({
                "claimed": {"_claim_id": "active"},
                "sent": {"_submission_started": True},
                "unknown": {"status": "unknown", "upstream_outcome": "unknown"},
                "hold": {"_send_hold": True},
                "wrong_parent": {"parent_message_id": "another-answer"},
                "other_client": {"client_conversation_id": "another-client"},
                "bad_sequence": {"_sequence": draft["_sequence"] + 1},
                "changed_request": {"request_id": "another-task"},
            }[change])
        store.write_receipt(db, "text", "owner", "first", first)
        store.write_receipt(db, "text", "owner", "old", draft)
        assert not covered_by_archive(store, db, draft, queued_owner="owner")
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "old", request, source=source, filtered_messages=[])
    with store.connect() as db:
        assert store.runtime(db, _key(first)) == inventory
        assert store.read_receipt(db, "text", "owner", "old") == draft
        assert not store.read_receipt(db, "text", "owner", "child")


def _queued_bound(h, *, step="direct-listing.content.copy:old"):
    service, store, target, _, context = h
    messages = [{"role": "user", "content": "write the listing"}]
    service.submit("owner", {"client_request_id": "old", "client_conversation_id": "old-client",
        "model": "fixture-model", "provider_binding_id": "old-binding",
        "provider_account_identity": "old-account", "conversation_id": "old-chat",
        "parent_message_id": "old-answer", "messages": messages,
        "product_work": {"product_ref": "one-product", "step_ref": step}}, source="internal:listing")
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "old")
        row["waiting"] = {"reasons": ["bound_account_unavailable"]}
        store.write_receipt(db, "text", "owner", "old", row)
        digest = db.execute("SELECT request_hash FROM requests WHERE id='old'").fetchone()[0]
    request = payload(target, digest, context, step=step)
    request.update(mode="queued_unsent", expected_product_work_version=1, messages=[], context_refs=[])
    return request


@pytest.mark.parametrize("h", ["recognition", "direct-listing.gallery.review:first"], indirect=True)
def test_queued_bound_http_handoff_and_lost_ack(h, monkeypatch):
    service, store, target, _, _ = h
    request = _queued_bound(h)
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *_a, **_k: {"role": "admin", "id": "owner"})
    monkeypatch.setattr(ai, "trusted_source", lambda *_a: "internal:listing")
    app = FastAPI()
    app.include_router(ai.create_router())
    with TestClient(app) as client:
        url = "/api/conversation-bindings/text-requests/old/account-handoff"
        pre = client.get(url)
        assert pre.status_code == 200, pre.text
        assert pre.json()["targets"][0]["target_account_ref"] == target
        assert pre.json()["original_status"] == "queued"
        post = client.post(url, json=request)
        assert post.status_code == 200, post.text
        assert client.get(url).json()["existing"]["request_id"] == "child"
        assert client.post(url, json=request).json()["existing"] is True
        assert client.post(url, json={**request, "client_request_id": "fork"}).status_code == 409
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert service.admission.claim_next() is None
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        assert old["status"] == "cancelled" and old["upstream_outcome"] == "not_sent"
        assert store.read_receipt(db, "text", "owner", "first")["content"] == "saved recognition"
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded", child
        saved = store.load_input(child["_input_ref"])
        assert saved["messages"] == [{"role": "user", "content": "source facts"},
                                     {"role": "assistant", "content": "saved recognition"},
                                     {"role": "user", "content": "write the listing"}]
        assert saved["_text_account_handoff"]["context_refs"] == [h[4]]
    product = ProductWorkService(service, None, clock=service.clock)
    user = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    view = product.get(user, "one-product")
    assert product.close(user, "one-product", expected_version=view["version"])["archive"]["total"] == 2


@pytest.mark.parametrize("change", [
    "missing_catalog", "listed", "no_target", "wrong_account", "paused", "send_hold",
    "late", "claimed", "sent", "changed_model", "changed_input", "wrong_context",
    "wrong_message", "wrong_step", "forked", "no_parent", "supersedes", "write_failed",
])
def test_queued_bound_rechecks_at_registration(h, monkeypatch, change):
    service, store, _, _, _ = h
    req = _queued_bound(h)
    def submit():
        service.submit_account_handoff("owner", "old", req, source="internal:listing")
    assert service.read_account_handoff("owner", "old", source="internal:listing")["targets"]
    if change in {"missing_catalog", "listed", "no_target"}:
        state = {"missing_catalog": "catalog_unavailable", "listed": "listed", "no_target": "model_not_listed"}[change]
        monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                            lambda identity, model: (state if identity == "old-account" or change == "no_target"
                                                      else "listed", 1000, None))
        assert not service.read_account_handoff("owner", "old", source="internal:listing")["targets"]
    elif change == "wrong_context":
        req["context_refs"] = [h[4]]
    elif change == "wrong_message":
        req["messages"] = [{"role": "user", "content": "different request"}]
    elif change == "wrong_step":
        req["product_work"]["step_ref"] = "different"
    elif change == "write_failed":
        write = store.write_receipt
        def interrupt(db, kind, owner, rid, receipt):
            write(db, kind, owner, rid, receipt)
            if rid == "old" and receipt["status"] == "cancelled":
                raise OSError("simulated storage failure after withdrawal")
        monkeypatch.setattr(service.store, "write_receipt", interrupt)
    else:
        with store.transaction() as db:
            old = store.read_receipt(db, "text", "owner", "old")
            if change in {"paused", "forked"}:
                parent = store.runtime(db, old["_product_work_key"])
                if change == "paused":
                    parent["admission_control"]["state"] = "paused"
                else:
                    parent["members"].append({**parent["members"][-1], "request_id": "other"})
                store.set_runtime(db, parent["key"], parent)
            else:
                old.update({
                    "wrong_account": {"provider_account_identity": "other"},
                    "send_hold": {"_send_hold": True},
                    "late": {"status": "succeeded", "content": "late result", "_submission_started": True},
                    "claimed": {"_claim_id": "active", "_claim_until": 1200},
                    "sent": {"_last_sent_sequence": 1},
                    "changed_model": {"model": "other"},
                    "changed_input": {"_input_ref": "missing"},
                    "no_parent": {"parent_message_id": None},
                    "supersedes": {"_supersedes_request_id": "first"},
                }[change])
                store.write_receipt(db, "text", "owner", "old", old)
    with store.connect() as db:
        before = store.read_receipt(db, "text", "owner", "old")
        parent = store.runtime(db, before["_product_work_key"])
    with pytest.raises(OSError if change == "write_failed" else ConversationBindingError):
        submit()
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "old") == before
        assert store.runtime(db, before["_product_work_key"]) == parent
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


@pytest.mark.parametrize("race", ["claim", "recovered", "two_submits"])
def test_queued_bound_atomic_transfer(h, monkeypatch, race):
    from threading import Barrier, Event
    service, store, _, _, _ = h
    req = _queued_bound(h)
    ready, proceed = Event(), Event()
    barrier = Barrier(2)
    original = service._submit_prepared
    def intercept(*args, **kwargs):
        if race == "two_submits":
            barrier.wait(timeout=10)
        else:
            ready.set()
            assert proceed.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(service, "_submit_prepared", intercept)
    def submit(child):
        try:
            return service.submit_account_handoff("owner", "old", {**req, "client_request_id": child},
                                                  source="internal:listing")["request_id"]
        except ConversationBindingError as exc:
            return exc.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit, "child")
        if race == "two_submits":
            second = pool.submit(submit, "fork")
            results = [first.result(), second.result()]
            assert len(set(results) & {"child", "fork"}) == 1, results
            claim = service.admission.claim_next()
            assert claim and claim.request_id in results
            service.admission.execute(claim)
            assert service.admission.claim_next() is None
        else:
            assert ready.wait(10)
            try:
                if race == "claim":
                    claim = service.admission.claim_next()
                    assert claim and claim.request_id == "old"
                else:
                    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                                        lambda identity, model: ("listed", 1001, None))
            finally:
                proceed.set()
            assert first.result().startswith("CHAT_ACCOUNT_HANDOFF")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == (3 if race == "two_submits" else 2)
        old = store.read_receipt(db, "text", "owner", "old")
        assert old["status"] == {"claim": "running", "recovered": "queued", "two_submits": "cancelled"}[race]


@pytest.mark.parametrize("change", ["ok", "stale_version", "wrong_cursor", "new_context", "late_source",
                                    "claimed_predecessor", "missing_context", "malformed_evidence"])
def test_queued_bound_full_history_rebuilt_locally(h, monkeypatch, change):
    service, store, target, _, context = h
    second = {"client_request_id": "second", "client_conversation_id": "old-client",
              "model": "fixture-model", "provider_binding_id": "old-binding",
              "provider_account_identity": "old-account", "conversation_id": "old-chat",
              "parent_message_id": "old-answer",
              "messages": [{"role": "user", "content": "more facts"}],
              "product_work": {"product_ref": "one-product", "step_ref": "attributes"}}
    service.submit("owner", second, source="internal:listing")
    with store.transaction() as db:
        prior = store.read_receipt(db, "text", "owner", "second")
        prior.update(status="succeeded", upstream_outcome="completed", content="saved attributes",
                     parent_message_id="answer-two", _submission_started=True, _upstream_terminal=True,
                     _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "second", prior)
    step = "direct-listing.generic.recovery:old"
    service.submit("owner", {**second, "client_request_id": "old",
        "parent_message_id": "old-answer" if change == "wrong_cursor" else "answer-two",
        "messages": [{"role": "user", "content": "continue"}],
        "product_work": {"product_ref": "one-product", "step_ref": step}}, source="internal:listing")
    with store.connect() as db:
        digest = db.execute("SELECT request_hash FROM requests WHERE id='old'").fetchone()[0]
    req = payload(target, digest, context, step=step)
    req.update(mode="queued_unsent", expected_product_work_version=1, messages=[], context_refs=[])
    source = "internal:listing"
    if change == "wrong_cursor":
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "old", source=source)
        return
    pre = service.read_account_handoff("owner", "old", source=source)
    assert pre["mode"] == "queued_unsent" and pre["expected_product_work_version"] == 1
    assert "saved recognition" not in json.dumps(pre)
    _, messages = service.queued_handoff_messages("owner", "old", req, source=source)
    assert [m["content"] for m in messages] == [
        "source facts", "saved recognition", "more facts", "saved attributes", "continue"]
    if change == "ok":
        result = service.submit_account_handoff("owner", "old", req, source=source, filtered_messages=messages)
        assert result["request_id"] == "child"
        restarted = TextTaskService(store.path, admission=service.admission, clock=service.clock)
        assert restarted.read_account_handoff("owner", "old", source=source)["existing"]["request_id"] == "child"
        with store.connect() as db:
            saved = store.read_receipt(db, "text", "owner", "child")
            assert saved["model"] == "fixture-model"
            assert [r["request_id"] for r in saved["_text_account_handoff"]["context_refs"]] == ["first", "second"]
        return
    if change == "stale_version":
        req["expected_product_work_version"] += 1
    else:
        rid = "old" if change in {"late_source", "malformed_evidence"} else "second"
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", rid)
            row.update({"new_context": {"content": "changed"}, "claimed_predecessor": {"recovery_claim_id": "lease"},
                        "late_source": {"content": "new answer"}, "missing_context": {"_input_ref": "gone"},
                        "malformed_evidence": {"upstream_submission_started": 1}}[change])
            store.write_receipt(db, "text", "owner", rid, row)
    with pytest.raises(ConversationBindingError):
        service.submit_account_handoff("owner", "old", req, source=source, filtered_messages=messages)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "old")["status"] == "queued"
        assert not store.read_receipt(db, "text", "owner", "child")


@pytest.mark.parametrize("h", ["direct-listing.generic.recovery:first"], indirect=True)
def test_queued_directory_correction_keeps_invalid_second_answer_as_history(h, monkeypatch):
    service, store, target, _, context = h
    source = "internal:listing"
    def submit_stage(rid, cursor, prompt):
        step = "direct-listing.generic.recovery:" + rid
        service.submit("owner", {"client_request_id": rid, "client_conversation_id": "old-client",
            "model": "fixture-model", "provider_binding_id": "old-binding",
            "provider_account_identity": "old-account", "conversation_id": "old-chat",
            "parent_message_id": cursor, "messages": [{"role": "user", "content": prompt}],
            "product_work": {"product_ref": "one-product", "step_ref": step}}, source=source)
        return step

    submit_stage("second", "old-answer", "select from the frozen subtree")
    with store.transaction() as db:
        prior = store.read_receipt(db, "text", "owner", "second")
        prior.update(status="succeeded", upstream_outcome="completed", content="outside the allowed subtree",
                     parent_message_id="answer-two", _submission_started=True, _upstream_terminal=True,
                     _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "second", prior)
    step = submit_stage("old", "answer-two", "correct the previous selection")
    with store.connect() as db:
        digest = db.execute("SELECT request_hash FROM requests WHERE id='old'").fetchone()[0]
    req = payload(target, digest, context, step=step)
    req.update(mode="queued_unsent", expected_product_work_version=1, messages=[], context_refs=[])
    assert service.read_account_handoff("owner", "old", source=source)["mode"] == "queued_unsent"
    _, messages = service.queued_handoff_messages("owner", "old", req, source=source)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in messages] == ["source facts", "saved recognition",
        "select from the frozen subtree", "outside the allowed subtree", "correct the previous selection"]
    calls = []
    runner = service.runner
    def observe(body, on_cursor):
        calls.append(body["messages"])
        return runner(body, on_cursor)
    monkeypatch.setattr(service, "runner", observe)
    assert service.submit_account_handoff("owner", "old", req, source=source,
                                          filtered_messages=messages)["request_id"] == "child"
    assert service.read_account_handoff("owner", "old", source=source)["existing"]["request_id"] == "child"
    claim = service.admission.claim_next()
    assert claim and claim.request_id == "child"
    service.admission.execute(claim)
    assert calls == [messages] and service.admission.claim_next() is None
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "second") == prior
        assert store.read_receipt(db, "text", "owner", "old")["status"] == "cancelled"
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded" and child["_product_work"]["step_ref"] == step
        refs = child["_text_account_handoff"]["context_refs"]
        assert [ref["request_id"] for ref in refs] == ["first", "second"]
        assert refs[1]["result_sha256"] == hashlib.sha256(prior["content"].encode()).hexdigest()


@pytest.mark.parametrize("drift", ["none", "missing_root", "different_retired", "changed_input",
                                    "other_active", "extra_send", "extra_successor"])
def test_registered_last_image_review_keeps_both_retired_receipts(h, monkeypatch, drift):
    """The second review is rechecked after registration has retired the first."""
    service, store, _, _, _, body, submit = _parent_handoff(h, monkeypatch)
    assert submit()["existing"] is False
    first_claim = service.admission.claim_next()
    assert first_claim.request_id == "child"
    service.admission.execute(first_claim)
    with store.transaction() as db:
        child = store.read_receipt(db, "text", "owner", "child")
        assert child["status"] == "succeeded"
        child.pop("content")
        child.pop("_claim_id", None)
        child.pop("_claim_until", None)
        child.update(status="unknown", upstream_outcome="unknown", _upstream_terminal=False,
                     _attempt_reason="ORIGINAL_RESULT_INCOMPLETE", _attempt_finished_at=service._now(),
                     recovery_next_at=None, _executing=False, _turn_reserved=False)
        store.write_receipt(db, "text", "owner", "child", child)
    prepared = service.read_account_handoff("owner", "child", source="internal:listing")
    second = {**body, "client_request_id": "last", "original_input_hash": prepared["original_input_hash"],
              "product_work": {"product_ref": "one-product", "step_ref": "direct-listing.content.main-image-review:last"}}
    accepted = service.submit_account_handoff("owner", "child", second, source="internal:listing")
    assert accepted["existing"] is False
    with store.transaction() as db:
        parent = store.runtime(db, child["_product_work_key"])
        assert [row["request_id"] for row in parent["retired_sessions"]] == ["first", "child"]
        assert parent["active_session"]["request_id"] == "last"
        if drift == "missing_root":
            parent["retired_sessions"].pop(0)
        elif drift == "different_retired":
            parent["retired_sessions"][1]["client_conversation_id"] = "another-product"
        elif drift == "other_active":
            parent["active_session"]["request_id"] = "other"
        elif drift == "changed_input":
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?", ("d"*64, "owner", "first"))
        elif drift == "extra_send":
            child["send_count"] = 2
            store.write_receipt(db, "text", "owner", "child", child)
        elif drift == "extra_successor":
            # A branch in the earlier history is never authority for a new send.
            extra = store.read_receipt(db, "text", "owner", "first")
            extra["_supersedes_request_id"] = "first"
            store.write_receipt(db, "text", "owner", "first", extra)
        store.set_runtime(db, parent["key"], parent)
    if drift != "none":
        with pytest.raises(ConversationBindingError):
            service.read_account_handoff("owner", "child", source="internal:listing")
        return
    existing = service.read_account_handoff("owner", "child", source="internal:listing")
    assert existing["existing"]["request_id"] == "last"
    claim = service.admission.claim_next()
    assert claim.request_id == "last"
    service.admission.execute(claim)
    assert service.admission.claim_next() is None
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "last")["status"] == "succeeded"
        assert all(store.read_receipt(db, "text", "owner", rid)["status"] == "unknown"
                   for rid in ("first", "child"))
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3


@pytest.mark.parametrize("name", ["gallery.review", "content.attributes", "procurement.source-facts",
                                  "content.copy", "generic.recovery"])
def test_pool_moves_unsent_legacy_text_without_a_workbench_post(h, name):
    from services import listing_program as program

    service, store, target, _, _ = h
    _queued_at_exit(h, name, "before")
    with store.connect() as db:
        original = store.read_receipt(db, "text", "owner", "old")
    key = original["_product_work_key"]
    assert program.waiting_text_keys(store) == [key]
    # No workbench subscription, selection, registration or execution.
    runner = program.ListingExecutor(service, None, lambda *_: pytest.fail("no new recipe"))
    service.admission.listing_executor = runner
    before = service.read_account_handoff("owner", "old", source="internal:listing")
    assert before["original_status"] == "queued" and not before["targets"] and not before["existing"]
    runner.process(key)
    assert not runner._errors
    offer = service.read_account_handoff("owner", "old", source="internal:listing")
    assert offer["original_status"] == "cancelled" and offer["targets"] == []
    child = offer["existing"]
    assert child["target_account_ref"] == target and child["status"] == "queued"
    assert child["request_id"] == program.retired_turn_id("old")
    assert _wait_hint(store, child["request_id"]) == [
        {"kind": "text", "request_id": child["request_id"], "waiting": True}]
    assert not program.waiting_text_keys(store)
    runner.process(key)
    claim = service.admission.claim_next()
    assert claim and claim.request_id == child["request_id"]
    service.admission.execute(claim)
    runner.process(key)
    assert not service.admission.claim_next()
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        new = store.read_receipt(db, "text", "owner", child["request_id"])
        assert not old["_submission_started"] and old["upstream_outcome"] == "not_sent"
        assert new["status"] == "succeeded" and new["_product_work"] == original["_product_work"]
        assert new["_supersedes_request_id"] == "old" and new["_product_work_key"] == key
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3
    assert service.read_account_handoff("owner", "old", source="internal:listing")["existing"]["status"] == "succeeded"
    # The worker owns only the original write. It must be able to find it
    # both from a live event and after reconnecting to the saved tail.
    from services.product_work import pending_turn_page
    replay = pending_turn_page(store, "owner", "internal:listing", "org", "")
    assert [(k, rid) for _, k, rid in replay] == [("text", child["request_id"])]
    assert _wait_hint(store, "old") == []
    assert _wait_hint(store, child["request_id"]) == [
        {"kind": "text", "request_id": child["request_id"], "write_attempt_id": "old", "result_ready": True}]
    if name == "content.copy":
        from api.product_works import _retired_text_write
        from services.text_account_handoff import FIELD
        with store.connect() as db:
            assert _retired_text_write(store, db, "other", new) is None
            for diff in ({"_listing_program": "other"}, {"_supersedes_request_id": "elsewhere"},
                         {"request_id": program.retired_turn_id("another")},
                         {FIELD: {**new[FIELD], "mode": "unavailable_session"}},
                         {FIELD: {**new[FIELD], "target_account_identity": "other"}}):
                assert _retired_text_write(store, db, "owner", {**new, **diff}) is None
            for diff in ({"_submission_started": True}, {"upstream_outcome": "unknown"},
                         {"_turn_reserved": True}, {"status": "queued"},
                         {"_product_work": {**old["_product_work"], "step_ref": "other"}}):
                store.write_receipt(db, "text", "owner", "old", {**old, **diff})
                assert _retired_text_write(store, db, "owner", new) is None
            db.rollback()


@pytest.mark.parametrize("change", ["no_archive", "disabled_only", "rejoin", "sending", "held",
                                    "paused", "prior_reply_changed", "no_target", "stop"])
def test_pool_does_not_override_an_unavailable_or_unproved_turn(h, change, monkeypatch):
    from services import listing_program as program

    service, store = h[:2]
    _queued_bound(h, step="direct-listing.gallery.review:old")
    accounts, disabled = _retire_archived(h, remove=change not in {"no_archive", "disabled_only"})
    if change == "no_archive":
        accounts.delete_accounts([disabled["access_token"]])
    elif change == "rejoin":
        peer = AccountService(accounts.storage)
        with peer.admission_transaction():
            peer._accounts[disabled["access_token"]] = {**disabled, "status": "正常"}
            peer._save_accounts()
    elif change == "no_target":
        monkeypatch.setattr(account_service, "text_successor_targets", lambda *_: [])
    elif change == "stop":
        service.admission._stop.set()
    with store.transaction() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        key = old["_product_work_key"]
        if change == "held":
            old["_send_hold"] = True
        elif change == "sending":
            old["_submission_started"] = True
        elif change == "paused":
            parent = store.runtime(db, key)
            parent["admission_control"] = {"state":"paused", "version":1, "slot_held":False}
            store.set_runtime(db, key, parent)
        elif change == "prior_reply_changed":
            old["parent_message_id"] = "elsewhere"
        store.write_receipt(db, "text", "owner", "old", old)
    runner = program.ListingExecutor(service, None, lambda *_: pytest.fail("no new recipe"))
    runner.process(key)
    with store.connect() as db:
        assert store.read_receipt(db, "text", "owner", "old") == old
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 2


def test_two_pool_workers_observing_the_same_retired_turn_cannot_create_an_extra_message(h, monkeypatch):
    from services import listing_program as program
    from threading import Barrier
    service, store = h[:2]
    _queued_at_exit(h, "content.copy", "before")
    key, = program.waiting_text_keys(store)
    one, two = [program.ListingExecutor(service, None, lambda *_: pytest.fail("no new recipe")) for _ in range(2)]
    service.admission.listing_executor = one
    gate = Barrier(2)
    original = service.submit_account_handoff
    def both_saw_the_old_turn(*args, **kwargs):
        gate.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(service, "submit_account_handoff", both_saw_the_old_turn)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(runner.process, key) for runner in (one, two)]
        for result in results:
            result.result(timeout=15)
    assert not gate.broken and not (one._errors and two._errors)
    child = service.read_account_handoff("owner", "old", source="internal:listing")["existing"]
    assert child["request_id"] == program.retired_turn_id("old")
    claim = service.admission.claim_next()
    assert claim and claim.request_id == child["request_id"]
    service.admission.execute(claim)
    assert not service.admission.claim_next()
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3
        assert store.read_receipt(db, "text", "owner", "old")["status"] == "cancelled"
        assert store.read_receipt(db, "text", "owner", child["request_id"])["status"] == "succeeded"


@pytest.mark.parametrize("name", ["content.copy", "gallery.review", "content.attributes",
                                  "procurement.source-facts", "generic.recovery"])
@pytest.mark.parametrize("returned_before_send", [False, True])
def test_retired_child_starts_its_fresh_conversation_at_the_pre_send_boundary(
        h, monkeypatch, name, returned_before_send):
    """Exercise the binding service and its real transport callback, not a mock runner."""
    from services import conversation_binding_service as binding, listing_program as program

    service, store, target, _, _ = h
    _queued_at_exit(h, name, "before")
    with store.connect() as db:
        key = store.read_receipt(db, "text", "owner", "old")["_product_work_key"]
    worker = program.ListingExecutor(service, None, lambda *_: pytest.fail("unexpected recipe"))
    service.admission.listing_executor = worker
    worker.process(key)
    assert not worker._errors
    child = service.read_account_handoff("owner", "old", source="internal:listing")["existing"]
    assert child["status"] == "queued" and child["target_account_ref"] == target
    calls = []

    class Backend:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

        def _get_conversation(self, conversation_id, **kwargs):
            calls.append(("read", conversation_id))
            raise OSError("new conversation has no upstream document")

    def transport(backend, **kwargs):
        assert not kwargs["conversation_id"] and not kwargs["parent_message_id"]
        preflight = getattr(backend, "text_pre_send_check", None)
        if preflight is not None:
            preflight(None)
        current_request.get().before_send()
        calls.append(("send", backend.text_request_message_id))
        yield {"type": "conversation.delta", "conversation_id": "new-chat", "text": "new answer"}

    def confirmed(backend, body, **kw):
        return {**kw, "parent_message_id": "new-answer"}

    monkeypatch.setattr(account_service, "get_bound_account_identity", lambda _: "new-account")
    monkeypatch.setattr(account_service, "get_bound_text_access_token", lambda *a, **kw: "new-token")
    monkeypatch.setattr(account_service, "mark_text_used", lambda *_: None)
    monkeypatch.setattr(binding, "OpenAIBackendAPI", Backend)
    monkeypatch.setattr(binding, "conversation_events", transport)
    monkeypatch.setattr(binding.conversation_binding_service, "_product_work_stream_terminal_result", confirmed)
    if returned_before_send:
        # An older worker already attempted the same registration. Simulate
        # its actual failure before calling the transport, not a second child.
        def old_preparation(body, on_cursor):
            raise ConversationBindingError("no upstream document", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")

        service.runner = old_preparation
        prior = service.admission.claim_next()
        assert prior and prior.request_id == child["request_id"]
        service.admission.execute(prior)
        with store.connect() as db:
            returned = store.read_receipt(db, "text", "owner", child["request_id"])
        assert returned["status"] == "queued" and returned["_submission_started"] is False
        assert returned["error_code"] == "CHAT_SUPERSEDE_READ_UNAVAILABLE"
        service.clock.now += service.RECOVERY_BASE_BACKOFF_SECONDS + 1
    service.runner = binding.conversation_binding_service.complete_text
    claim = service.admission.claim_next()
    assert claim and claim.request_id == child["request_id"]
    validations = []
    validate = TextTaskService._validate_supersede

    def observe_validation(store, db, *args, **kwargs):
        validations.append((db.in_transaction, db.execute("PRAGMA query_only").fetchone()[0]))
        return validate(store, db, *args, **kwargs)

    monkeypatch.setattr(TextTaskService, "_validate_supersede", staticmethod(observe_validation))
    service.admission.execute(claim)
    assert (True, 1) in validations
    assert validations[-1] == (True, 0)
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        new = store.read_receipt(db, "text", "owner", child["request_id"])
    assert old["status"] == "cancelled" and not old["_submission_started"]
    assert calls == [("send", new["request_message_id"])], (calls, new.get("error_code"))
    assert new["status"] == "succeeded" and new["conversation_id"] == "new-chat"
    assert new["_supersedes_request_id"] == "old" and new["_product_work_key"] == key
    assert not service.admission.claim_next()


def test_queued_transfer_distributes_stably_without_changing_the_eligible_accounts(h, monkeypatch):
    service, store, target, _, _ = h
    _queued_at_exit(h, "content.copy", "before")
    candidates = [{"target_account_ref": ref, "eligibility": "eligible", "observed_at": 10}
                  for ref in ["a", target, "c", "d"]]
    monkeypatch.setattr(account_service, "text_successor_targets", lambda *_: list(candidates))
    offers = [service.read_account_handoff("owner", "old", source="internal:listing", for_submission=True)
              for _ in range(2)]
    assert offers[0]["mode"] == "queued_unsent" and not offers[0]["existing"]
    index = int(offers[0]["original_input_hash"][:8], 16) % len(candidates)
    assert offers[0]["targets"] == offers[1]["targets"] == candidates[index:] + candidates[:index]
    assert candidates[0]["target_account_ref"] == "a"
    assert offers[0]["targets"][0]["target_account_ref"] != target
    # A previously selected eligible account remains valid even if it is not
    # the advertised first choice. A saved registration still takes precedence.
    supplied = {"client_request_id": "chosen", "original_input_hash": offers[0]["original_input_hash"],
                "target_account_ref": target, "messages": [], "context_refs": [],
                "product_work": offers[0]["product_work"], "mode": "queued_unsent",
                "expected_product_work_version": offers[0]["expected_product_work_version"]}
    _, messages = service.queued_handoff_messages("owner", "old", supplied, source="internal:listing")
    service.submit_account_handoff("owner", "old", supplied, source="internal:listing", filtered_messages=messages)
    candidates.reverse()
    seen = service.read_account_handoff("owner", "old", source="internal:listing")
    assert not seen["targets"] and seen["existing"]["request_id"] == "chosen"
    assert seen["existing"]["target_account_ref"] == target
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3


@pytest.mark.parametrize("name", ["gallery.review", "content.copy", "content.attributes",
                                 "procurement.source-facts", "generic.recovery"])
def test_retired_transfer_removes_only_the_receiving_copy_after_a_reply(h, monkeypatch, name):
    import base64
    from services import listing_program as program
    from services.listing_media import share_saved
    from services.task_store import TaskStore
    service, store, _, _, _ = h
    url = "data:image/png;base64," + base64.b64encode(b"image sample " * 1200).decode()
    original = service.submit

    def attach(owner, body, **kwargs):
        if body.get("client_request_id") == "old":
            body["messages"] = [{"role": "user", "content": [
                {"type": "text", "text": "write the listing"},
                {"type": "image_url", "image_url": {"url": url}}]}]
        return original(owner, body, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(service, "submit", attach)
        _queued_at_exit(h, name, "before")
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
    worker = program.ListingExecutor(service, None, lambda *_: pytest.fail("unexpected recipe"))
    service.admission.listing_executor = worker
    worker.process(old["_product_work_key"])
    child = service.read_account_handoff("owner", "old", source="internal:listing")["existing"]
    assert child and child["status"] == "queued"
    turn = "text", "owner", child["request_id"]
    with store.connect() as db:
        new = store.read_receipt(db, *turn)
    first = store.input_dir / old["_input_ref"]
    target = store.input_dir / new["_input_ref"]
    original_bytes, duplicated = first.read_bytes(), target.read_bytes()
    body = store.load_input(target.name)
    assert url.encode() in duplicated
    assert share_saved(store, turn) == ("not_applicable", 0)
    assert target.read_bytes() == duplicated
    claim = service.admission.claim_next()
    assert claim and claim.request_id == child["request_id"]
    service.admission.execute(claim)
    with store.connect() as db:
        old = store.read_receipt(db, "text", "owner", "old")
        new = store.read_receipt(db, *turn)
    assert not old["_submission_started"] and old["status"] == "cancelled"
    assert new["status"] == "succeeded" and new["content"] == "new answer"
    assert share_saved(store, turn)[0] == "shared"
    assert first.read_bytes() == original_bytes
    assert url.encode() not in target.read_bytes()
    assert TaskStore(store.path).load_input(target.name) == body
    observed = service.read_account_handoff("owner", "old", source="internal:listing")["existing"]
    assert observed["request_id"] == child["request_id"] and observed["status"] == "succeeded"
    assert not service.admission.claim_next()
