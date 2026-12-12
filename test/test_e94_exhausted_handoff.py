"""A qualified old-session attempt can hand off to one fresh session."""
from copy import deepcopy

import pytest

from services.account_service import account_service, AccountService
from services.conversation_binding_service import ConversationBindingError
from services.model_service import model_catalog_service
from services.product_work import ProductWorkService, _key
from services.work_lifecycle import WorkLifecycleError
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


def copy_step_root(h):
    """Retain the original registered body while using the real write step shape."""
    step = "direct-listing.content.copy:old"
    with h.service.store.transaction() as db:
        original = h.service.store.read_receipt(db, "text", "owner", "old")
        body = h.service.store.load_input(original["_input_ref"])
        body["product_work"]["step_ref"] = step
        original["_input_ref"] = h.service.store.save_input(body)
        original["_product_work"]["step_ref"] = step
        parent = h.service.store.runtime(db, original["_product_work_key"])
        parent["members"][0]["step_ref"] = step
        h.service.store.set_runtime(db, parent["key"], parent)
        h.service.store.write_receipt(db, "text", "owner", "old", original)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id='old'",
                   (h.service._submission_identity("owner", body)[1], "owner"))


@pytest.mark.parametrize("invalid_first_step,invalid_final_step", [
    (None, None), ("unrelated", None), ("other-product", None), (None, "unrelated")])
def test_second_copy_session_uses_each_registered_step(
        product_no_final, monkeypatch, invalid_first_step, invalid_final_step):
    copy_step_root(product_no_final)
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    observed = h.service.read_account_handoff("owner", "old", source="internal:listing")
    first_body = {**fresh_payload(h, account_ref),
        "product_work": {"product_ref": "fixture-product",
                         "step_ref": "direct-listing.content.copy:fresh"},
        "expected_product_work_version": observed["expected_product_work_version"]}
    assert h.service.submit_account_handoff("owner", "old", first_body,
                                            source="internal:listing")["request_id"] == "fresh"
    from services.request_context import current_request
    def no_result_runner(_body, on_cursor):
        current_request.get().before_send()
        raise RuntimeError("synthetic upstream result unavailable")
    h.service.runner = no_result_runner
    claim = h.admission.claim_next()
    assert claim and claim.request_id == "fresh"
    h.admission.execute(claim)
    fresh = row(h.service, "fresh")
    update(h.service, "fresh", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=fresh["_sequence"],
           conversation_id="second-chat", parent_message_id="second-user")
    if invalid_first_step:
        work = deepcopy(row(h.service, "fresh")["_product_work"])
        if invalid_first_step == "unrelated":
            work["step_ref"] = "unrelated:fresh"
        else:
            work["product_ref"] = "other-product"
        update(h.service, "fresh", _product_work=work)
        with pytest.raises(ConversationBindingError):
            h.service.read_account_handoff("owner", "fresh", source="internal:listing")
        with h.service.store.connect() as db:
            assert h.service.store.read_receipt(db, "text", "owner", "final") is None
        return
    second = h.service.read_account_handoff("owner", "fresh", source="internal:listing")
    assert second["mode"] == "unavailable_new_session"
    final_body = {**fresh_payload(h, account_ref, child_id="final"),
        "original_input_hash": second["original_input_hash"],
        "product_work": {"product_ref": "fixture-product",
                         "step_ref": "direct-listing.content.copy:final"},
        "expected_product_work_version": second["expected_product_work_version"]}
    assert h.service.submit_account_handoff("owner", "fresh", final_body,
                                            source="internal:listing")["request_id"] == "final"
    claim = h.admission.claim_next()
    assert claim and claim.request_id == "final"
    h.admission.execute(claim)
    final = row(h.service, "final")
    update(h.service, "final", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=final["_sequence"],
           conversation_id="third-chat", parent_message_id="third-user")
    if invalid_final_step:
        work = deepcopy(row(h.service, "final")["_product_work"])
        work["step_ref"] = "unrelated:final"
        update(h.service, "final", _product_work=work)
        from services.text_account_handoff import exhausted_listing_handoff_failure
        with h.service.store.connect() as db:
            parent = h.service.store.runtime(db, row(h.service, "old")["_product_work_key"])
            assert exhausted_listing_handoff_failure(h.service.store, db, parent, h.clock()) is None
        return
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "final", source="internal:listing")
    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    product = ProductWorkService(h.service, None, clock=h.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    for old_id in ("old", "fresh"):
        assert product.archive_retired_session(identity, "fixture-product", old_id, 1)[
            "retired_sessions"][0]["archive_status"] == "confirmed"
    closed = product.close(identity, "fixture-product", outcome="failed", expected_version=1)
    assert closed["state"] == "closing"
    from services.work_lifecycle import WorkLifecycleService
    assert WorkLifecycleService(h.service, None, clock=h.clock).process_one()
    assert product.get(identity, "fixture-product")["state"] == "failed"


@pytest.mark.parametrize("first_result", ["unknown_no_final", "failed_scan", "late_success"])
def test_qualified_submitted_first_attempt_can_use_final_fresh_session(
        product_no_final, monkeypatch, first_result):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    with h.service.store.transaction() as db:
        first = h.service.store.read_receipt(db, "text", "owner", "successor")
        first.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                     upstream_outcome="unknown", _submission_started=True,
                     _upstream_terminal=False, _executing=False, _turn_reserved=False,
                     _claim_id=None, _claim_until=None, send_count=1,
                     _last_sent_sequence=first["_sequence"],
                     _bound_successor_resume_count=0,
                     _attempt_reason="ORIGINAL_RESULT_NO_FINAL",
                     _attempt_finished_at=h.clock(), _result_last_checked_at=h.clock(),
                     recovery_attempt=1, recovery_no_result_reads=1,
                     _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"},
                                          {"stage": "response_headers_received"}])
        if first_result == "failed_scan":
            from services.text_task_service import TextTaskService
            first.update(status="failed", error_code="RESULT_UNRECOVERABLE",
                         recovery_reason="REQUEST_CONVERSATION_SCAN_INCOMPLETE",
                         recovery_no_result_reads=TextTaskService.UNRECOVERABLE_QUALIFIED_READS)
        first.pop("_bound_successor_resume_failure", None)
        h.service.store.write_receipt(db, "text", "owner", "successor", first)
    observed = h.service.read_account_handoff("owner", "old", source="internal:listing")
    assert observed["mode"] == "unavailable_new_session" and observed["existing"] is None
    h.service.submit_account_handoff("owner", "old", {
        **fresh_payload(h, account_ref),
        "expected_product_work_version": observed["expected_product_work_version"],
    }, source="internal:listing")
    if first_result == "late_success":
        update(h.service, "successor", status="succeeded", error_code=None,
               upstream_outcome="completed", _upstream_terminal=True,
               upstream_unfinished=False, content="late old-session success")
        assert h.service.read_account_handoff("owner", "old", source="internal:listing")[
            "existing"]["request_id"] == "fresh"
    from services.request_context import current_request
    def runner(_body, on_cursor):
        current_request.get().before_send()
        return {"content": "final fresh-session result", "conversation_id": "second-chat",
                "parent_message_id": "fresh-answer"}
    h.service.runner = runner
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    h.admission.execute(claim)
    assert row(h.service, "fresh")["status"] == "succeeded"
    assert row(h.service, "successor")["status"] == (
        "unknown" if first_result == "unknown_no_final" else
        "succeeded" if first_result == "late_success" else "failed")
    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    product = ProductWorkService(h.service, None, clock=h.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    assert product.archive_retired_session(identity, "fixture-product", "old", 1)[
        "retired_sessions"][0]["archive_status"] == "confirmed"
    assert product.close(identity, "fixture-product", expected_version=1)["state"] == "closing"


@pytest.mark.parametrize("failure", ["unread_unknown", "model_rejected", "live_claim"])
def test_submitted_first_attempt_without_bounded_read_cannot_switch(
        product_no_final, monkeypatch, failure):
    h, _account_ref = exhausted_listing(product_no_final, monkeypatch)
    changes = {"status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN",
               "upstream_outcome": "unknown", "_submission_started": True,
               "_attempt_reason": None, "_attempt_finished_at": None}
    if failure == "model_rejected":
        changes.update(status="failed", error_code="MODEL_NOT_FOUND",
                       upstream_outcome="rejected", _upstream_terminal=True)
    elif failure == "live_claim":
        changes.update(_claim_id="live", _claim_until=h.clock() + 60)
    update(h.service, "successor", **changes)
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "old", source="internal:listing")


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
                                    "wrong_pw", "wrong_source", "late_root", "late_first"])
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
    elif change == "late_first":
        update(h.service, "successor", status="succeeded", upstream_outcome="completed",
               content="late answer", _upstream_terminal=True)
    elif change == "wrong_pw":
        update(h.service, "successor", _product_work_key="other-product")
    elif change == "wrong_source":
        update(h.service, "successor", _scheduling_owner="internal:content")
    else:
        with h.service.store.transaction() as db:
            db.execute("UPDATE requests SET request_hash='changed' WHERE owner='owner' AND id='old'")
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "old", source="internal:listing")


def test_late_root_success_after_switch_remains_historical(product_no_final, monkeypatch):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    body = {**fresh_payload(h, account_ref),
            "expected_product_work_version": prepared["expected_product_work_version"]}
    h.service.submit_account_handoff("owner", "old", body, source="internal:listing")
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    update(h.service, "old", status="succeeded", upstream_outcome="completed",
           content="late original answer", _upstream_terminal=True)
    observed = h.service.read_account_handoff("owner", "old", source="internal:listing")
    assert observed["existing"]["request_id"] == "fresh"
    assert h.service.submit_account_handoff("owner", "old", body,
                                            source="internal:listing")["existing"] is True
    from services.request_context import current_request
    def fresh_runner(_body, on_cursor):
        current_request.get().before_send()
        return {"content": "fresh accepted recognition", "conversation_id": "second-chat",
                "parent_message_id": "fresh-answer"}
    h.service.runner = fresh_runner
    h.admission.execute(claim)
    assert row(h.service, "fresh")["status"] == "succeeded"
    assert row(h.service, "fresh")["_submission_started"] is True
    product = ProductWorkService(h.service, None, clock=h.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    parent = product.get(identity, "fixture-product")
    assert parent["active_session"]["request_id"] == "fresh"
    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    product.archive_retired_session(identity, "fixture-product", "old", parent["version"])
    parent = product.get(identity, "fixture-product")
    assert parent["blocked_reasons"] == []
    assert product.close(identity, "fixture-product", expected_version=parent["version"])[
        "state"] == "closing"
    assert row(h.service, "old")["status"] == "succeeded"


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
    product = ProductWorkService(h.service, None, clock=h.clock)
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    parent = product.get(identity, "fixture-product")
    assert parent["blocked_reasons"] == ["PRODUCT_WORK_TURN_UNFINISHED"]
    paused = product.admission_control(identity, "fixture-product", True,
                                        parent["admission_control"]["version"])
    assert paused["admission_control"]["state"] == "paused"
    assert paused["admission_control"]["slot_held"] is False
    assert paused["state"] == "active"
    assert row(h.service, "successor")["status"] == "unknown"


def test_second_fresh_session_uses_qualified_first_fresh_result(product_no_final, monkeypatch):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    h.service.submit_account_handoff("owner", "old", {
        **fresh_payload(h, account_ref),
        "expected_product_work_version": prepared["expected_product_work_version"],
    }, source="internal:listing")
    from services.request_context import current_request
    def no_result_runner(_body, on_cursor):
        current_request.get().before_send()
        raise RuntimeError("synthetic upstream result unavailable")
    h.service.runner = no_result_runner
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    h.admission.execute(claim)
    assert row(h.service, "fresh")["_submission_started"] is True
    assert row(h.service, "fresh").get("_last_sent_sequence") is not None
    fresh = row(h.service, "fresh")
    update(h.service, "fresh", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=fresh["_sequence"],
           conversation_id="second-chat", parent_message_id="second-user")
    observed = h.service.read_account_handoff("owner", "fresh", source="internal:listing")
    assert observed["mode"] == "unavailable_new_session"
    assert observed["expected_product_work_version"] == 1
    accepted = h.service.submit_account_handoff("owner", "fresh", {
        "client_request_id": "final", "original_input_hash": observed["original_input_hash"],
        "target_account_ref": account_ref, "context_refs": [],
        "product_work": {"product_ref": "fixture-product", "step_ref": "title"},
        "messages": [{"role": "user", "content": "saved facts and final attempt"}],
        "mode": "unavailable_new_session", "expected_product_work_version": 1,
    }, source="internal:listing")
    assert accepted["request_id"] == "final"
    final = row(h.service, "final")
    update(h.service, "final", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=final["_sequence"],
           conversation_id="third-chat", parent_message_id="third-user")
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "final", source="internal:listing")
    from services.conversation_binding_service import conversation_binding_service
    monkeypatch.setattr(conversation_binding_service, "set_archived",
                        lambda receipt, archived: {"archived": archived})
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    product = ProductWorkService(h.service, None, clock=h.clock)
    for old_id in ("old", "fresh"):
        archived = product.archive_retired_session(identity, "fixture-product", old_id, 1)
        assert next(item for item in archived["retired_sessions"]
                    if item["request_id"] == old_id)["archive_status"] == "confirmed"
    from services.text_account_handoff import exhausted_listing_handoff_failure
    with h.service.store.connect() as db:
        parent = h.service.store.runtime(db, row(h.service, "old")["_product_work_key"])
        assert exhausted_listing_handoff_failure(h.service.store, db, parent, h.clock()) == (
            "old", "successor", "fresh", "final")
        from services.product_work import _retired_session_waivers
        members = product._members(db, parent)
        assert _retired_session_waivers(h.service.store, db, parent, members, h.clock(),
                                        "failed") == {"old", "successor", "fresh", "final"}
    closed = product.close(identity, "fixture-product", outcome="failed", expected_version=1)
    assert closed["state"] == "closing" and closed["admission_control"]["slot_held"] is False
    from services.work_lifecycle import WorkLifecycleService
    assert WorkLifecycleService(h.service, None, clock=h.clock).process_one()
    assert product.get(identity, "fixture-product")["state"] == "failed"


@pytest.mark.parametrize("late_root", [False, True])
@pytest.mark.parametrize("archive_ack_loss", [False, True])
@pytest.mark.parametrize("active_archive_failure", [False, True])
@pytest.mark.parametrize("late_final_after_close", [False, True])
@pytest.mark.parametrize("late_final_before_close", [False, True])
def test_two_sent_redoes_cannot_register_third(product_no_final, monkeypatch,
                                                late_root, archive_ack_loss,
                                                active_archive_failure,
                                                late_final_after_close,
                                                late_final_before_close):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    first = row(h.service, "successor")
    update(h.service, "successor", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=first["_sequence"])
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    h.service.submit_account_handoff("owner", "old", {
        **fresh_payload(h, account_ref),
        "expected_product_work_version": prepared["expected_product_work_version"],
    }, source="internal:listing")
    fresh = row(h.service, "fresh")
    assert fresh["status"] == "queued"
    from services.request_context import current_request
    def no_result_runner(_body, on_cursor):
        current_request.get().before_send()
        raise RuntimeError("synthetic upstream result unavailable")
    h.service.runner = no_result_runner
    claim = h.admission.claim_next()
    assert claim is not None and claim.request_id == "fresh"
    h.admission.execute(claim)
    fresh = row(h.service, "fresh")
    assert fresh["_submission_started"] is True and fresh["status"] == "unknown"
    assert fresh.get("_last_sent_sequence") is not None
    update(h.service, "fresh", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=fresh["_sequence"],
           conversation_id="second-chat", parent_message_id="second-user")
    if late_root:
        update(h.service, "old", status="succeeded", upstream_outcome="completed",
               content="late historical answer", _upstream_terminal=True)
    with pytest.raises(ConversationBindingError):
        h.service.read_account_handoff("owner", "fresh", source="internal:listing")
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    product = ProductWorkService(h.service, None, clock=h.clock)
    parent = product.get(identity, "fixture-product")
    assert parent["blocked_reasons"] == ["PRODUCT_WORK_TURN_UNFINISHED"]
    from services.conversation_binding_service import conversation_binding_service
    archive_calls = []
    def archive_stub(receipt, archived):
        archive_calls.append(receipt["request_id"])
        if archive_ack_loss and len(archive_calls) == 1:
            raise RuntimeError("synthetic archive ACK lost")
        return {"archived": archived}
    monkeypatch.setattr(conversation_binding_service, "set_archived", archive_stub)
    archived = product.archive_retired_session(identity, "fixture-product", "old", parent["version"])
    if archive_ack_loss:
        assert archived["retired_sessions"][0]["archive_status"] == "pending"
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
            product.close(identity, "fixture-product", outcome="failed", expected_version=parent["version"])
        paused = product.admission_control(identity, "fixture-product", True,
                                            archived["admission_control"]["version"])
        assert paused["admission_control"]["slot_held"] is False
        archived = product.archive_retired_session(identity, "fixture-product", "old", parent["version"])
    assert archived["retired_sessions"][0]["archive_status"] == "confirmed"
    if late_final_before_close:
        update(h.service, "fresh", status="succeeded", error_code=None,
               upstream_outcome="completed", _upstream_terminal=True,
               upstream_unfinished=False, content="adoptable final result")
        with pytest.raises(WorkLifecycleError):
            product.close(identity, "fixture-product", outcome="failed", expected_version=parent["version"])
        assert product.get(identity, "fixture-product")["outcome"] is None
        return
    closed = product.close(identity, "fixture-product", outcome="failed", expected_version=parent["version"])
    assert closed["state"] == "closing"
    assert closed["outcome"] == "failed"
    assert closed["admission_control"]["slot_held"] is False
    assert closed["archive"]["pending"] == 1
    if late_final_after_close:
        update(h.service, "successor", status="succeeded", error_code=None,
               upstream_outcome="completed", _upstream_terminal=True,
               upstream_unfinished=False, content="late first redo result")
        update(h.service, "fresh", status="succeeded", error_code=None,
               upstream_outcome="completed", _upstream_terminal=True,
               upstream_unfinished=False, content="late final result")
    from services.work_lifecycle import WorkLifecycleService
    lifecycle = WorkLifecycleService(h.service, None, clock=h.clock)
    if active_archive_failure:
        def unavailable_archive(*_args, **_kwargs):
            raise RuntimeError("synthetic archive readback unavailable")
        monkeypatch.setattr(h.service, "archive_product_work", unavailable_archive)
    assert lifecycle.process_one()
    finished = product.get(identity, "fixture-product")
    if active_archive_failure:
        assert finished["state"] == "closing"
        assert finished["archive"]["pending"] == 1
        assert finished["admission_control"]["slot_held"] is False
    else:
        assert finished["state"] == "failed"
        assert finished["archive"]["pending"] == 0
    assert row(h.service, "old")["status"] == ("succeeded" if late_root else "unknown")
    assert row(h.service, "successor")["status"] == (
        "succeeded" if late_final_after_close else "unknown")
    assert row(h.service, "fresh")["status"] == (
        "succeeded" if late_final_after_close else "unknown")


@pytest.mark.parametrize("damage", ["live_claim", "no_completed_read", "changed_hash", "first_unsent"])
def test_exhausted_failed_close_rejects_broken_proof(product_no_final, monkeypatch, damage):
    h, account_ref = exhausted_listing(product_no_final, monkeypatch)
    first = row(h.service, "successor")
    update(h.service, "successor", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=first["_sequence"])
    prepared = h.service.read_account_handoff("owner", "old", source="internal:listing")
    h.service.submit_account_handoff("owner", "old", {
        **fresh_payload(h, account_ref),
        "expected_product_work_version": prepared["expected_product_work_version"],
    }, source="internal:listing")
    fresh = row(h.service, "fresh")
    update(h.service, "fresh", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
           upstream_outcome="unknown", _submission_started=True, _upstream_terminal=False,
           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None,
           _attempt_reason="ORIGINAL_RESULT_NO_FINAL", _attempt_finished_at=h.clock(),
           _result_last_checked_at=h.clock(), recovery_attempt=1, recovery_no_result_reads=1,
           send_count=1, _last_sent_sequence=fresh["_sequence"],
           conversation_id="second-chat", parent_message_id="second-user")
    if damage == "live_claim":
        update(h.service, "fresh", _executing=True, _claim_id="live", _claim_until=h.clock() + 60)
    elif damage == "no_completed_read":
        update(h.service, "fresh", _attempt_reason=None, _attempt_finished_at=None)
    elif damage == "first_unsent":
        update(h.service, "successor", _submission_started=False, send_count=0,
               _last_sent_sequence=None)
    else:
        with h.service.store.transaction() as db:
            db.execute("UPDATE requests SET request_hash='changed' WHERE owner='owner' AND id='fresh'")
    identity = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    product = ProductWorkService(h.service, None, clock=h.clock)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_SESSION_NOT_READY"):
        product.archive_retired_session(identity, "fixture-product", "old", 1)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
        product.close(identity, "fixture-product", outcome="failed", expected_version=1)
