"""An exhausted unsent no-final child can consume the second, fresh session."""
from copy import deepcopy

import pytest

from services.account_service import account_service, AccountService
from services.conversation_binding_service import ConversationBindingError
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService, _key
from test.test_explicit_unknown_successor import row, update
from test.test_no_final_successor import no_final, product_no_final


def exhausted_listing(task, monkeypatch):
    h = no_final(task)
    with h.service.store.transaction() as db:
        old = h.service.store.read_receipt(db, "text", "owner", "old")
        parent = h.service.store.runtime(db, old["_product_work_key"])
        key = _key("internal:listing", "owner", "fixture-product")
        parent.update(key=key, source="internal:listing")
        h.service.store.set_runtime(db, key, parent)
        db.execute("DELETE FROM task_runtime WHERE name=?", (old["_product_work_key"],))
        old.update(_source="internal:listing", _scheduling_owner="internal:listing", _product_work_key=key)
        h.service.store.write_receipt(db, "text", "owner", "old", old)

    assert h.service.submit("owner", h.envelope, source="internal:listing")["status"] == "queued"
    with h.service.store.transaction() as db:
        child = h.service.store.read_receipt(db, "text", "owner", "successor")
        child.update(status="failed", error_code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                     upstream_outcome="not_sent", _submission_started=False,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
                     send_count=0, _last_sent_sequence=None,
                     _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"}])
        h.service.store.write_receipt(db, "text", "owner", "successor", child)
    h.service.resume_unsent_successor("owner", "successor", h.envelope)
    with h.service.store.transaction() as db:
        child = h.service.store.read_receipt(db, "text", "owner", "successor")
        child.update(status="failed", error_code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                     upstream_outcome="not_sent", _submission_started=False,
                     _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None)
        child["_execution_timeline"].append({"stage": "execution_claimed"})
        h.service.store.write_receipt(db, "text", "owner", "successor", child)
    old = row(h.service)
    update(h.service, "old", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _upstream_terminal=False, recovery_attempt=1,
           _result_last_checked_at=old["_attempt_finished_at"])
    snapshot = h.service.read_snapshot("owner", "successor")
    assert snapshot["bound_successor_resume_exhausted"] is True

    accounts = h.admission.accounts
    monkeypatch.setattr(account_service, "admission_accounts", accounts.admission_accounts)
    monkeypatch.setattr(account_service, "resolve_public_chat_account", accounts.resolve_public_chat_account)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_a: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model",
                        lambda *_a: ("listed", 1000.0, None))
    monkeypatch.setattr(account_service, "create_text_conversation_binding",
                        lambda **_kw: ("second-binding", "original-account"))
    bound_identity = accounts.get_bound_account_identity
    monkeypatch.setattr(accounts, "get_bound_account_identity",
                        lambda binding: "original-account" if binding == "second-binding"
                        else bound_identity(binding))
    account_ref = AccountService.pool_account_ref(next(
        item for item in accounts.admission_accounts()
        if item["provider_account_identity"] == "original-account"))
    return h, account_ref


def fresh_payload(h, account_ref, child_id="fresh"):
    original_hash = h.service.read_retained_input("owner", "old", source="internal:listing")["input_hash"]
    return {"client_request_id": child_id, "original_input_hash": original_hash,
            "target_account_ref": account_ref, "context_refs": [],
            "product_work": {"product_ref": "fixture-product", "step_ref": "title"},
            "messages": [{"role": "user", "content": "retained source and fresh recognition"}],
            "mode": "unavailable_new_session", "expected_product_work_version": 1}


@pytest.mark.parametrize("late_root", [False, True])
def test_exhausted_unsent_child_admits_one_fresh_session(product_no_final, monkeypatch, late_root):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    before = {rid: deepcopy(row(h.service, rid)) for rid in ("old", "successor")}
    observed = h.service.read_account_handoff("owner", "old", source="internal:listing")
    assert observed["mode"] == "unavailable_new_session"
    assert observed["existing"] is None
    payload = fresh_payload(h, account_ref)
    payload["expected_product_work_version"] = observed["expected_product_work_version"]
    accepted = h.service.submit_account_handoff("owner", "old", payload, source="internal:listing")
    assert accepted["request_id"] == "fresh"
    assert h.service.read_account_handoff("owner", "old", source="internal:listing")["existing"]["request_id"] == "fresh"
    assert h.service.submit_account_handoff("owner", "old", payload,
                                            source="internal:listing")["request_id"] == "fresh"
    with pytest.raises(ConversationBindingError):
        h.service.submit_account_handoff("owner", "old", {**payload, "client_request_id": "another"},
                                         source="internal:listing")
    assert {rid: row(h.service, rid) for rid in before} == before
    product = ProductWorkService(h.service, None, clock=h.clock)
    view = product.get({"id": "owner", "role": "admin", "_trusted_source": "internal:listing"},
                       "fixture-product")
    assert view["active_session"]["request_id"] == "fresh"
    assert view["retired_sessions"] == [{"request_id": "old", "archive_status": "pending"}]
    assert view["version"] == observed["expected_product_work_version"]
    assert view["active_session"]["session_epoch"] == 2
    from services.request_context import current_request
    def fresh_runner(body, on_cursor):
        current_request.get().before_send()
        return {"content": "fresh accepted recognition", "conversation_id": "second-chat",
                "parent_message_id": "fresh-answer"}
    h.service.runner = fresh_runner
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    h.admission.execute(claim)
    assert row(h.service, "fresh")["status"] == "succeeded"
    assert row(h.service, "old")["status"] == "unknown"
    if late_root:
        update(h.service, "old", status="succeeded", upstream_outcome="completed",
               content="late original answer", _upstream_terminal=True)
    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    archived = product.archive_retired_session(identity, "fixture-product", "old", view["version"])
    assert archived["retired_sessions"][0]["archive_status"] == "confirmed"
    closed = product.close(identity, "fixture-product", expected_version=view["version"])
    assert closed["state"] == "closing"
    assert closed["archive"]["total"] == 1
    from services.work_lifecycle import WorkLifecycleService
    lifecycle = WorkLifecycleService(h.service, None, clock=h.clock)
    assert lifecycle.process_one()
    finished = product.get(identity, "fixture-product")
    assert finished["state"] == "completed"
    assert finished["archive"] == {"total": 1, "confirmed": 1, "pending": 0}


@pytest.mark.parametrize("change", ["sent", "unknown", "live_claim", "wrong_hash",
                                    "wrong_pw", "wrong_source", "late_root"])
def test_exhausted_child_does_not_authorize_fresh_session(product_no_final, monkeypatch, change):
    h, _account_ref = exhausted_listing(product_no_final, monkeypatch)
    if change == "sent":
        update(h.service, "successor", _submission_started=True)
    elif change == "unknown":
        update(h.service, "successor", status="unknown", upstream_outcome="unknown")
    elif change == "live_claim":
        update(h.service, "successor", _claim_id="live", _claim_until=h.clock() + 60)
    elif change == "late_root":
        update(h.service, "old", status="succeeded", upstream_outcome="completed", content="late answer")
    elif change == "wrong_pw":
        update(h.service, "successor", _product_work_key="other-product")
    elif change == "wrong_source":
        update(h.service, "successor", _scheduling_owner="internal:content")
    else:
        with h.service.store.transaction() as db:
            db.execute("UPDATE requests SET request_hash='changed' WHERE owner='owner' AND id='old'")
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "old", source="internal:listing")


def test_late_root_success_after_child_claim_blocks_send(product_no_final, monkeypatch):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    body = {**fresh_payload(h, account_ref),
            "expected_product_work_version": prepared["expected_product_work_version"]}
    h.service.submit_account_handoff("owner", "old", body, source="internal:listing")
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    update(h.service, "old", status="succeeded", upstream_outcome="completed",
           content="late original answer", _upstream_terminal=True)
    h.admission.execute(claim)
    assert h.sent == []
    assert row(h.service, "fresh").get("_submission_started") is False


def test_prior_unsent_child_becomes_unknown_before_send(product_no_final, monkeypatch):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    h.service.submit_account_handoff("owner", "old", {
        **fresh_payload(h, account_ref),
        "expected_product_work_version": prepared["expected_product_work_version"],
    }, source="internal:listing")
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    update(h.service, "successor", status="unknown", upstream_outcome="unknown")
    h.admission.execute(claim)
    assert h.sent == []
    assert row(h.service, "fresh").get("_submission_started") is False
