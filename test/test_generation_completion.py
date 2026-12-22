"""Controlled pure-generation recovery; these are not real upstream samples."""
import copy
import json
import time
import threading
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.external_images import external_image_boundary
from services.generation_completion import GenerationCompletionService, CompletionError
from services.image_task_service import ImageTaskService, _request_hash as held_image_hash
from services.request_context import current_request, AdmissionLost, executing
from services.work_lifecycle import WorkLifecycleService, WorkLifecycleError, ensure_work
from test.test_product_work_admission import runtime, receipt as held_image_receipt
from test.test_unknown_turn_recovery import migration
from test.test_stalled_text_diagnostics import incomplete_reader


IDENTITY = {"id": "owner", "role": "user", "external_image_client": True}


def row(service, kind="text", request_id="old-0"):
    with service.store.connect() as db:
        return service.store.read_receipt(db, kind, "owner", request_id)


def patch_row(service, kind="text", request_id="old-0", **changes):
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, kind, "owner", request_id)
        receipt.update(changes)
        service.store.write_receipt(db, kind, "owner", request_id, receipt)


@pytest.fixture
def setup(tmp_path):
    text, admission, backend, _ = migration(tmp_path)
    admission.clock.now = 3000
    body = {"client_request_id": "old-0", "client_conversation_id": "client-0", "_public_route": "chat",
            "_public_session_ref": "original-session", "model": "fixture-text",
            "messages": [{"role": "user", "content": "Retained original input"}]}
    with text.store.transaction() as db:
        original = text.store.read_receipt(db, "text", "owner", "old-0")
        original.update(_input_ref=text.store.save_input(body), route="chat", _public_session_ref="original-session",
                        _submission_started=True, _turn_reserved=True, _executing=False,
                        _execution_timeline=[{"stage": "send_call_started", "at": 10}])
        ensure_work(text.store, db, "text", "owner", "old-0", original)
        text.store.write_receipt(db, "text", "owner", "old-0", original)
        db.execute("UPDATE requests SET request_hash=? WHERE owner='owner' AND id='old-0'", (text._submission_identity("owner", body)[1],))
    text.recovery_reader = incomplete_reader(backend, lambda doc, msg: doc.update(is_archived=False))
    calls = []
    def runner(body, on_cursor):
        context = current_request.get()
        context.before_send()
        calls.append(copy.deepcopy(body))
        return {"content": "Completed original objective", "conversation_id": body.get("conversation_id", "conv-0"),
                "parent_message_id": "new-final", "_upstream_terminal": True, "upstream_outcome": "completed"}
    text.runner = runner
    admission.register("text", lambda ctx, body: text._run(ctx.owner, ctx.request_id, body))
    images = ImageTaskService(tmp_path / "images.json", admission=admission, store=text.store)
    lifecycle = WorkLifecycleService(text, images, clock=admission.clock)
    service = GenerationCompletionService(text, images, lifecycle, clock=admission.clock)
    admission.generation_completion = service
    return service, admission, calls


@pytest.mark.parametrize("stamp", ["invalid", -1, False, {}, "-inf"])
def test_invalid_completion_time_does_not_block_another_original(setup, stamp):
    service, _, calls = setup
    state = {"state": "checking_original", "next_at": stamp, "started_at": 1.0}
    patch_row(service, _completion=state)
    original = row(service)
    second = dict(original, request_id="other", conversation_id="other-original",
                  request_message_id="other-message", _completion=dict(state, next_at="2"))
    with service.store.transaction() as db:
        db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                   ("owner", "other", "other-hash", json.dumps(second)))
    reads = []
    service.process_one(dispatch=lambda kind, owner, rid, *args: reads.append((kind, owner, rid)))
    assert reads == [("text", "owner", "other")]
    service.advance("text", "owner", "old-0")
    assert row(service) == original and not calls
    assert service.text._public(original)["recovery_control"]["field"] == "completion.next_at"


@pytest.mark.parametrize("broken", [
    {"quota_history": [{}]}, {"quota_history": [{}], "replacement_id": ["invalid"]},
    {"quota_history": [None], "replacement_id": "saved-id"},
    {"quota_history": "invalid", "replacement_id": "saved-id"},
    {"quota_history": [], "replacement_id": "saved-id"},
])
def test_invalid_quota_reservation_never_blocks_an_independent_original(setup, broken):
    service, _, calls = setup
    service.images.submit_generation(IDENTITY, client_task_id="broken-image", prompt="retained image",
                                     model="gpt-image-2", size=None)
    patch_row(service, "image", "broken-image", status="error", _source="internal:listing",
              _completion={"state": "replacement_pending", "quota_failover": True, "next_at": 1, **broken})
    before = row(service, "image", "broken-image")
    patch_row(service, _completion={"state": "checking_original", "next_at": 1, "started_at": 1})
    reads = []
    service.process_one(dispatch=lambda kind, owner, rid, *args: reads.append((kind, owner, rid)))
    assert reads == [("text", "owner", "old-0")]
    assert row(service, "image", "broken-image") == before and not calls


def start(service, kind="text", rid="old-0"):
    return service.start(kind, IDENTITY, rid, allow_unconfirmed_retry=True)


def ended_original(service):
    from services.conversation_binding_service import ConversationBindingService
    from test.test_unknown_turn_recovery import document
    service.text.recovery_reader = lambda receipt: ConversationBindingService._read_text_request_result(
        None, receipt, document=document(receipt))
    patch_row(service, _sequence=0)
    service.text.read("owner", "old-0")
    return row(service)


@pytest.mark.parametrize("status", ["unknown", "failed"])
def test_confirmed_original_turn_retries_same_account_session_work_and_closes(setup, status):
    service, admission, calls = setup
    original = ended_original(service)
    if status == "failed":
        patch_row(service, status="failed", error_code="RESULT_UNRECOVERABLE")
    # No permission to create a new conversation and no second workflow slot.
    result = service.start("text", IDENTITY, "old-0")
    child_id = result["replacement_id"]
    assert result["conversation_mode"] == "original" and result["original_turn_ended"]
    child = row(service, request_id=child_id)
    for key in ("provider_account_identity", "provider_binding_id", "conversation_id",
                "client_conversation_id", "_public_session_ref", "_work_key"):
        assert child[key] == original[key]
    assert child["parent_message_id"] == original["_turn_end_evidence"]["final_message_id"]
    assert child["request_message_id"] != original["request_message_id"]
    assert child["_previous_request_id"] == "old-0"
    with service.store.connect() as db:
        assert db.execute("SELECT count(*) FROM task_runtime WHERE name LIKE 'work:%'").fetchone()[0] == 1
    def run(body, on_cursor):
        current_request.get().before_send()
        calls.append(copy.deepcopy(body))
        return {"content": "Completed original objective", "conversation_id": original["conversation_id"],
                "parent_message_id": "corrected-final", "_upstream_terminal": True, "upstream_outcome": "completed"}
    service.text.runner = run
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    assert restarted.start("text", IDENTITY, "old-0")["replacement_id"] == child_id
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == child_id
    admission.execute(ctx)
    assert len(calls) == 1
    assert calls[0]["messages"] == service.store.load_input(original["_input_ref"])["messages"]
    assert restarted.read("text", IDENTITY, "old-0")["selected_id"] == child_id
    done = restarted.complete("text", IDENTITY, "old-0", child_id)
    assert done["state"] == "completed" and done["original_cleanup"] == "not_required"
    assert done["work"]["archive"]["status"] == "pending" and not done["work"]["slot_held"]
    archive_calls = []
    def archive(owner, request_id, archived):
        archive_calls.append((request_id, row(service, request_id=request_id)["conversation_id"], archived))
        return {"request_id": request_id, "archived": archived,
                "conversation": {"client_conversation_id": original["_public_session_ref"]}}
    service.text.set_public_session_archived = archive
    service.lifecycle.process_one()
    assert restarted.read("text", IDENTITY, "old-0")["work"]["archive"]["status"] == "confirmed"
    restarted.rework("text", IDENTITY, "old-0", child_id)
    service.lifecycle.process_one()
    assert archive_calls == [(child_id, original["conversation_id"], True), (child_id, original["conversation_id"], False)]
    assert restarted.read("text", IDENTITY, "old-0")["work"]["state"] == "active"
    assert row(service)["status"] == status and row(service)["_input_ref"] == original["_input_ref"]
    assert len(calls) == 1


def test_ended_empty_alone_cannot_close_work_and_drift_before_retry_never_sends(setup):
    service, admission, calls = setup
    ended_original(service)
    with pytest.raises(WorkLifecycleError, match="WORK_TURN_UNFINISHED"):
        service.lifecycle.update("text", IDENTITY, "old-0", "completed", results_saved=True)
    child_id = service.start("text", IDENTITY, "old-0")["replacement_id"]
    service.text.recovery_reader = Mock(return_value={"status": "running", "recovery_reason": "REQUEST_RESULT_INCOMPLETE"})
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == child_id
    admission.execute(ctx)
    assert calls == [] and row(service, request_id=child_id)["upstream_outcome"] == "not_sent"
    assert row(service)["status"] == "unknown"


@pytest.mark.parametrize("after_claim", [False, True])
def test_original_recovered_before_same_session_send_closes_and_allows_later_continuation(setup, after_claim):
    service, admission, calls = setup
    original = ended_original(service)
    child_id = service.start("text", IDENTITY, "old-0")["replacement_id"]
    ctx = admission.claim_next() if after_claim else None
    patch_row(service, status="succeeded", content="late original result", upstream_outcome="completed",
              parent_message_id="late-final", recovery_next_at=None)
    if ctx:
        with executing(ctx), pytest.raises(AdmissionLost):
            ctx.before_send()
    result = service.read("text", IDENTITY, "old-0")
    assert result["selected_id"] == "old-0" and row(service, request_id=child_id)["upstream_outcome"] == "not_sent"
    assert result["work"]["request_id"] == "old-0"
    assert admission.claim_next() is None and calls == []
    assert service.complete("text", IDENTITY, "old-0", "old-0")["state"] == "completed"
    # Stand in only for confirmed archive/restore; the full chain is tested above.
    with service.store.transaction() as db:
        work = service.store.runtime(db, original["_work_key"])
        work.update(state="active", archive={"status": "confirmed", "desired": False, "archived": False})
        service.store.set_runtime(db, work["key"], work)
    body = service.store.load_input(original["_input_ref"])
    response = service.text.submit("owner", {**body, "client_request_id": "later-user-turn",
                                            "_previous_request_id": "old-0"})
    assert response["status"] == "queued"
    assert row(service, request_id="later-user-turn")["conversation_id"] == original["conversation_id"]


def test_same_session_fresh_original_success_clears_active_error_and_preserves_history(setup):
    service, admission, calls = setup
    original = row(service)
    child_id = start(service)["replacement_id"]
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == child_id
    patch_row(service, error_code="CONVERSATION_OUTCOME_UNKNOWN",
              waiting={"reason": "previous_result_unverified"}, original_failure_phase="cursor_read")
    service.text.recovery_reader = Mock(return_value={
        "status": "succeeded", "content": "late original answer", "binding_status": "bound",
        "conversation_id": original["conversation_id"], "parent_message_id": "late-final",
    })
    admission.execute(ctx)
    recovered = row(service)
    assert recovered["status"] == "succeeded" and recovered["content"] == "late original answer"
    assert recovered.get("error_code") is None and recovered.get("waiting") is None
    assert recovered["upstream_outcome"] == "completed"
    assert recovered["original_failure_phase"] == "cursor_read"
    assert calls == []


@pytest.mark.parametrize(("read_available", "lose_preparation"),
                         [(True, False), (False, False), (True, True)])
def test_successful_missing_result_read_allows_bounded_automatic_same_session_retry(setup, read_available, lose_preparation):
    from services.conversation_binding_service import ConversationBindingService
    from test.test_unknown_turn_recovery import document
    service, admission, calls = setup
    admission.clock.now = 1000
    patch_row(service, _sequence=0, _automatic_generation_recovery=True)

    def read(original):
        doc = document(original)
        del doc["mapping"][doc["current_node"]]
        doc.update(current_node=original["request_message_id"], is_archived=False)
        return ConversationBindingService._read_text_request_result(None, original, document=doc)

    service.text.recovery_reader = read
    service.process_one()
    original = row(service)
    assert original["recovery_reason"] == "REQUEST_RESULT_NOT_FOUND"
    assert original["_completion"]["reason"] == "COMPLETION_INVESTIGATING_ORIGINAL"
    admission.clock.now += service.STALL_SECONDS + service.INVESTIGATION_SECONDS
    if not read_available:
        service.text.recovery_reader = Mock(side_effect=ConnectionError("unavailable"))
    service.process_one()
    state = service.read("text", IDENTITY, "old-0")
    if not read_available:
        assert state["reason"] == "COMPLETION_ORIGINAL_READ_UNAVAILABLE"
        assert not state.get("replacement_id") and not calls
        assert row(service)["_result_last_checked_at"] == 1000
        return
    assert state.get("replacement_id"), state
    child_id = state["replacement_id"]
    child = row(service, request_id=child_id)
    assert row(service)["_result_last_checked_at"] == admission.clock.now
    assert row(service)["status"] == "unknown"
    assert row(service).get("upstream_outcome") != "not_sent"
    for key in ("conversation_id", "provider_account_identity", "provider_binding_id", "_work_key"):
        assert child[key] == original[key]
    assert child["parent_message_id"] == original["request_message_id"]
    if lose_preparation:
        def interrupted(original):
            context = current_request.get()
            assert context._renewal_ended.wait(2)
            context.check_preparation_owner()

        claim = admission.claim_next()
        assert claim and claim.request_id == child_id
        prior = row(service)
        with (patch.object(service.text, "recovery_reader", side_effect=interrupted) as reader,
              patch.object(admission, "renew_claim", side_effect=AdmissionLost("revoked")),
              patch.object(admission, "CLAIM_SECONDS", .15)):
            admission.execute(claim)
        reader.assert_called_once()
        assert not calls and row(service) == prior
        saved = row(service, request_id=child_id)
        assert saved["status"] == "queued" and not saved.get("_submission_started")
        assert saved.get("error_code") != "COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED"
        admission.clock.now += 2
    admission.execute(admission.claim_next())
    assert len(calls) == 1
    assert service.read("text", IDENTITY, "old-0")["selected_id"] == child_id
    assert sum(e["stage"] == "send_call_started" for e in row(service)["_execution_timeline"]) == 1


def test_selected_completion_drops_active_wait_reason_and_ended_recovery_count(setup):
    service, admission, calls = setup
    assert admission.resource_snapshot()["queue"]["recovering_original"] == 1
    child_id = start(service)["replacement_id"]
    with service.store.transaction() as db:
        root = service.store.read_receipt(db, "text", "owner", "old-0")
        root["_completion"]["reason"] = "COMPLETION_ATTEMPT_PENDING"
        service.store.write_receipt(db, "text", "owner", "old-0", root)
    admission.execute(admission.claim_next())
    ready = service.read("text", IDENTITY, "old-0")
    assert ready["state"] == "result_ready" and "reason" not in ready
    assert admission.resource_snapshot()["queue"]["recovering_original"] == 0
    done = service.complete("text", IDENTITY, "old-0", child_id)
    assert done["state"] == "completed" and "reason" not in done
    assert row(service)["status"] == "unknown"
    # Already stored historical completion states must also project correctly.
    with service.store.transaction() as db:
        root = service.store.read_receipt(db, "text", "owner", "old-0")
        root["_completion"]["reason"] = "COMPLETION_ATTEMPT_PENDING"
        service.store.write_receipt(db, "text", "owner", "old-0", root)
    assert "reason" not in service.read("text", IDENTITY, "old-0")


def test_failed_label_with_inconsistent_end_metadata_cannot_start_same_session_retry(setup):
    service, admission, calls = setup
    ended_original(service)
    patch_row(service, status="failed", error_code="UNRELATED_FAILURE", upstream_outcome="failed")
    result = service.start("text", IDENTITY, "old-0")
    assert result["reason"] == "COMPLETION_ORIGINAL_END_UNCONFIRMED"
    assert "replacement_id" not in result and not calls


def test_same_session_retry_pause_restart_keeps_one_child_and_unknown_occupancy_needs_proof(setup):
    service, admission, calls = setup
    original = ended_original(service)
    child_id = service.start("text", IDENTITY, "old-0")["replacement_id"]
    with service.store.transaction() as db:
        work = service.store.runtime(db, original["_work_key"])
        work["state"] = "paused"
        service.store.set_runtime(db, work["key"], work)
    for _ in range(3):
        assert admission.claim_next() is None
        admission.clock.now += 31
        assert service.start("text", IDENTITY, "old-0")["replacement_id"] == child_id
    with service.store.transaction() as db:
        work = service.store.runtime(db, original["_work_key"])
        work["state"] = "active"
        service.store.set_runtime(db, work["key"], work)
    assert admission.claim_next().request_id == child_id
    assert calls == []


def test_concurrent_authorization_restart_single_replacement_and_actual_completion(setup):
    service, admission, calls = setup
    original = row(service)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: start(service), range(4)))
    result = service.read("text", IDENTITY, "old-0")
    child_id = result["replacement_id"]
    assert result["state"] == "replacement_pending"
    assert len({r.get("replacement_id") for r in results if r.get("replacement_id")}) == 1
    saved = row(service)
    assert {k: v for k, v in saved.items() if k not in {"_completion", "updated_at"} and not k.startswith("recovery") and not k.startswith("_result") and k != "_original_result_observation"}.items() >= {
        k: original[k] for k in ("status", "_input_ref", "request_message_id", "provider_account_identity", "conversation_id")}.items()
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    assert start(restarted)["replacement_id"] == child_id
    assert row(service)["_turn_reserved"] is False
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == child_id
    assert row(service, request_id=child_id)["provider_account_identity"] == original["provider_account_identity"]
    admission.execute(ctx)
    assert len(calls) == 1
    assert calls[0]["messages"] == service.store.load_input(original["_input_ref"])["messages"]
    selected = restarted.read("text", IDENTITY, "old-0")
    assert selected["selected_id"] == child_id and selected["state"] == "result_ready"
    assert selected["result"]["content"] == "Completed original objective"
    assert selected["stop"] == {"capability": "unsupported", "confirmed": False}
    with pytest.raises(CompletionError, match="MISMATCH"):
        service.complete("text", IDENTITY, "old-0", "unrelated")
    done = service.complete("text", IDENTITY, "old-0", child_id)
    assert done["state"] == "completed" and done["original_cleanup"] == "completed"
    assert done["work"]["archive"]["status"] == "pending"
    original_work = done["original_work"]
    assert original_work["state"] == "completed" and not original_work["slot_held"]
    assert original_work["request_id"] == child_id
    assert row(service)["status"] == "unknown" and row(service)["_turn_reserved"] is False
    assert start(restarted)["selected_id"] == child_id and len(calls) == 1
    with pytest.raises(CompletionError, match="ATTEMPT_LIMIT"):
        start(restarted, rid=child_id)


def test_late_original_before_send_cancels_unsent_child_and_selects_original(setup):
    service, admission, calls = setup
    child_id = start(service)["replacement_id"]
    ctx = admission.claim_next()
    patch_row(service, status="succeeded", content="late original", _upstream_terminal=True, upstream_outcome="completed")
    admission.execute(ctx)
    assert calls == []
    assert row(service, request_id=child_id)["status"] == "failed"
    assert row(service, request_id=child_id)["upstream_outcome"] == "not_sent"
    assert service.read("text", IDENTITY, "old-0")["selected_id"] == "old-0"


def test_late_original_after_selection_does_not_replace_saved_result(setup):
    service, admission, calls = setup
    child_id = start(service)["replacement_id"]
    admission.execute(admission.claim_next())
    assert service.read("text", IDENTITY, "old-0")["selected_id"] == child_id
    patch_row(service, status="succeeded", content="late original", upstream_outcome="completed")
    result = service.read("text", IDENTITY, "old-0")
    assert result["selected_id"] == child_id and result["result"]["content"] != "late original"
    assert row(service)["content"] == "late original" and len(calls) == 1


def test_paused_original_work_holds_existing_replacement_without_repeated_claims(setup):
    service, admission, calls = setup
    child_id = start(service)["replacement_id"]
    def state(value):
        with service.store.transaction() as db:
            original = service.store.read_receipt(db, "text", "owner", "old-0")
            work = service.store.runtime(db, original["_work_key"])
            work["state"] = value
            service.store.set_runtime(db, work["key"], work)
    state("paused")
    for _ in range(3):
        admission.clock.now += 31
        service.advance("text", "owner", "old-0")
        assert admission.claim_next() is None
        assert row(service, request_id=child_id).get("_claim_id") is None
    result = service.read("text", IDENTITY, "old-0")
    assert result["reason"] == "COMPLETION_WORK_NOT_ACTIVE"
    assert "work_not_active" in result["waiting"]["reasons"]
    state("active")
    admission.execute(admission.claim_next())
    assert len(calls) == 1 and service.read("text", IDENTITY, "old-0")["selected_id"] == child_id


@pytest.mark.parametrize("problem", ["too_young", "input_missing", "wrong_route", "paused", "read_failure", "no_permission"])
def test_eligibility_never_invents_unsent_or_sends_on_missing_evidence(setup, problem):
    service, admission, calls = setup
    if problem == "too_young":
        patch_row(service, _execution_timeline=[{"stage": "send_call_started", "at": 2950}])
    elif problem == "input_missing":
        patch_row(service, _input_ref="missing")
    elif problem == "wrong_route":
        patch_row(service, _forward_protocol="business_mutation")
    elif problem == "paused":
        with service.store.transaction() as db:
            work = service.store.runtime(db, row(service)["_work_key"])
            work["state"] = "paused"
            service.store.set_runtime(db, work["key"], work)
    elif problem == "read_failure":
        service.text.recovery_reader = Mock(side_effect=ConnectionError("controlled"))
    if problem == "wrong_route":
        with pytest.raises(CompletionError, match="PURE_GENERATION"):
            start(service)
    else:
        result = service.start("text", IDENTITY, "old-0", allow_unconfirmed_retry=problem != "no_permission")
        assert "replacement_id" not in result and result.get("reason")
    assert calls == [] and row(service)["status"] == "unknown"


def test_crash_after_reservation_reuses_prepared_input_and_rejects_drift(setup, monkeypatch):
    service, admission, calls = setup
    real_submit = service.text.submit
    monkeypatch.setattr(service.text, "submit", Mock(side_effect=RuntimeError("process exit before insert")))
    with pytest.raises(RuntimeError):
        start(service)
    state = row(service)["_completion"]
    prepared = service.store.load_input(state["prepared_input"])
    changed = {**prepared, "messages": [{"role": "user", "content": "drift"}]}
    with pytest.raises(CompletionError, match="INPUT_CHANGED"):
        real_submit("owner", changed)
    monkeypatch.setattr(service.text, "submit", real_submit)
    admission.clock.now += 31
    assert start(service)["replacement_id"] == state["replacement_id"]
    admission.execute(admission.claim_next())
    assert len(calls) == 1 and calls[0]["messages"] == prepared["messages"]


def test_explicit_later_authorization_can_enable_the_one_unused_attempt(setup):
    service, admission, calls = setup
    initial = service.start("text", IDENTITY, "old-0")
    assert initial["reason"] == "COMPLETION_ORIGINAL_END_UNCONFIRMED"
    assert "replacement_id" not in initial
    authorized = start(service)
    assert authorized["replacement_id"] and authorized["max_extra_requests"] == 1
    assert start(service)["replacement_id"] == authorized["replacement_id"]


def _automatic_image(service, clock, rid, *, registered=True, **change):
    service.images.submit_generation(IDENTITY, client_task_id=rid, client_conversation_id="client-" + rid,
                                     prompt = "original image", model="gpt-image-2", size=None)
    data = dict(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                upstream_unfinished = True, _automatic_generation_recovery=True, _submission_started=True,
                _turn_reserved = True, _executing=False, _route="chat",
                provider_binding_id = "binding-0", provider_account_identity="account-0",
                request_message_id = "exact-" + rid, conversation_id="original-" + rid,
                _execution_timeline = [{"stage": "send_call_started", "at": clock.now - 1800}])
    if registered:
        data["_completion"] = {"state": "checking_original", "started_at": clock.now - 1200, "next_at": clock.now - 35,
                               "automatic_failure_retry": True, "allow_unconfirmed_retry": False, "max_extra_requests": 1}
    patch_row(service, "image", rid, **{**data, **change})
    return row(service, "image", rid)


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("case", ["future", "provider", "unreadable", "missing-chat", "missing-message", "missing-legacy", "paused"])
def test_automatic_check_never_overtakes_original_image_window_or_receipt(setup, registered, case):
    service, admission, calls = setup
    clock = admission.clock
    clock.now = time.time()
    changes = {
        "future": {"next_poll_at": clock.now + 450},
        "provider": {"next_poll_at": clock.now + 90, "active_attempt_deadline_at": clock.now - 1,
                     "recovery_error_code": "RECOVERY_RATE_LIMITED", "recovery_retry_after_seconds": 90},
        "unreadable": {"next_poll_at": "not a time"},
        "missing-chat": {"conversation_id": None, "_executing": True, "_claim_id": "expired", "_claim_until": clock.now - 30},
        "missing-message": {"request_message_id": ""},
        "missing-legacy": {"conversation_id": None, "error_code": "RESULT_UNRECOVERABLE"},
        "paused": {"_recovery_paused": True},
    }[case]
    before = _automatic_image(service, clock, "original", registered=registered, **changes)
    _automatic_image(service, clock, "peer", next_poll_at=clock.now - 10)
    dispatched = []

    def record(kind, owner, rid, callback, source):
        dispatched.append((kind, rid))

    service.process_one(dispatch=record)
    assert dispatched == [("image", "peer")]
    assert row(service, "image", "original") == before
    if registered:
        service.advance("image", "owner", "original")
        assert row(service, "image", "original") == before
    if case.startswith("missing"):
        from services.image_task_service import _public_task
        diagnostic = _public_task(before)["recovery_control"]
        assert diagnostic["blocked_by"] == "original_receipt_incomplete"
        assert diagnostic["field"] == ("request_message_id" if case == "missing-message" else "conversation_id")
        assert diagnostic["action"] == "check_original_receipt"
        if registered:
            report = service.read("image", IDENTITY, "original")
            assert (report["state"], report["reason"], report["next_at"]) == (
                "needs_attention", "COMPLETION_ORIGINAL_IDENTITY_MISSING", None)
    if case in {"future", "provider"}:
        if registered:
            assert service.read("image", IDENTITY, "original")["next_at"] == before["next_poll_at"]
        clock.now = before["next_poll_at"]
        dispatched.clear()
        service.process_one(dispatch=record)
        assert dispatched.count(("image", "original")) == 1
    assert not calls


@pytest.mark.parametrize("kind", ["image", "text"])
def test_automatic_check_rechecks_bound_identity_in_ordinary_recovery(setup, kind):
    service, admission, calls = setup
    patch_row(service, _recovery_paused=kind == "image", provider_account_identity=None, recovery_next_at=0)
    if kind == "image":
        _automatic_image(service, admission.clock, "incomplete", provider_binding_id=None, next_poll_at=0)
    attempted = []
    admission.recoveries[kind] = lambda owner, rid: attempted.append(rid)
    admission.recover_one()
    assert attempted == [] and not calls


def test_automatic_check_keeps_a_late_provider_cooldown_even_after_its_own_lease(setup):
    service, admission, calls = setup
    admission.clock.now = time.time()
    now = admission.clock.now
    _automatic_image(service, admission.clock, "pending", next_poll_at=now - 1)
    poll = service.images.resume_poll

    # A competing reader persisted a 429 after dispatch, before acquiring
    # the original-read transaction. No GET is allowed in this turn.
    def competing_reader(*args, **kw):
        patch_row(service, "image", "pending", next_poll_at=now + 300,
                  recovery_error_code = "RECOVERY_RATE_LIMITED", recovery_retry_after_seconds=300)
        return poll(*args, **kw)

    with patch.object(service.images, "resume_poll", side_effect=competing_reader) as reader:
        service.advance("image", "owner", "pending")
        reader.assert_called_once()
    pending = row(service, "image", "pending")
    assert not pending.get("_attempt_finished_at") and pending["_turn_reserved"]
    assert pending["next_poll_at"] == now + 300 and pending["status"] == "error"
    assert not pending["_completion"].get("replacement_id") and not calls
    admission.clock.now = now + 299
    service.process_one(dispatch=lambda *args: pytest.fail("still in the provider window"))
    admission.clock.now = now + 300
    dispatched = []
    service.process_one(dispatch=lambda kind, owner, rid, *other: dispatched.append(rid))
    assert dispatched == ["pending"]


def test_automatic_check_revalidates_original_cooldown_and_prefers_saved_result(setup):
    service, admission, calls = setup
    clock = admission.clock
    clock.now = time.time()
    _automatic_image(service, clock, "delayed", next_poll_at=clock.now - 1)
    callbacks = []
    service.process_one(dispatch=lambda kind, owner, rid, callback, source: callbacks.append(callback))
    assert len(callbacks) == 1
    patch_row(service, "image", "delayed", next_poll_at=clock.now + 900, recovery_error_code="RECOVERY_RATE_LIMITED",
              recovery_retry_after_seconds = 900)
    delayed = row(service, "image", "delayed")
    callbacks[0]("owner", "delayed")
    assert row(service, "image", "delayed") == delayed
    patch_row(service, "image", "delayed", status="success", data=[{"b64_json": "aGVsbG8="}], upstream_unfinished=False)
    service.process_one(dispatch=lambda *args: pytest.fail("select the saved answer without another request"))
    final = row(service, "image", "delayed")["_completion"]
    assert final["state"] == "result_ready" and final["selected_id"] == "delayed" and not calls


def test_automatic_check_keeps_first_expired_image_deadline_exception_only_once(setup):
    service, admission, calls = setup
    clock = admission.clock
    clock.now = time.time()
    due = clock.now + 300
    _automatic_image(service, clock, "local", active_attempt_deadline_at=clock.now - 1, next_poll_at=due)
    checked = _automatic_image(service, clock, "checked", active_attempt_deadline_at=clock.now - 1,
                               deadline_recovery_started = True, next_poll_at=due)
    dispatched = []
    service.process_one(dispatch=lambda kind, owner, rid, *rest: dispatched.append(rid))
    assert dispatched == ["local"] and not calls and row(service, "image", "checked") == checked


@pytest.mark.parametrize("case", ["provider", "missing-account", "invalid", "missing-physical"])
def test_automatic_check_distinguishes_original_text_scan_from_missing_authority(setup, case):
    service, admission, calls = setup
    clock = admission.clock
    state = {"state": "checking_original", "started_at": 1000, "next_at": 2000,
           "allow_unconfirmed_retry": False, "automatic_failure_retry": True, "max_extra_requests": 1}
    patch_row(service, _automatic_generation_recovery=True, _completion=state, **{
        "provider": dict(recovery_next_at=clock.now + 600, recovery_retry_after_seconds=600,
                        recovery_error_code = "RECOVERY_RATE_LIMITED"),
        "missing-account": dict(provider_account_identity=None),
        "invalid": dict(recovery_next_at="not ready"),
        "missing-physical": dict(conversation_id=None, recovery_next_at=clock.now - 1)
    }[case])
    before = row(service)
    dispatched = []
    service.process_one(dispatch=lambda kind, owner, rid, *other: dispatched.append(rid))
    assert dispatched == (["old-0"] if case == "missing-physical" else [])
    if case != "missing-physical":
        service.advance("text", "owner", "old-0")
    assert row(service) == before and not calls
    diag = service.text._public(before)["recovery_control"]
    if case == "missing-account":
        assert diag["blocked_by"] == "original_receipt_incomplete" and diag["field"] == "provider_account_identity"
    if case == "missing-physical":
        assert "blocked_by" not in diag


@pytest.mark.parametrize("mode", ["generate", "edit"])
def test_image_replacement_retains_exact_input_and_download_evidence_prevents_redraw(setup, mode):
    service, admission, calls = setup
    kwargs = dict(client_task_id="image-original", prompt="retained image instruction", model="gpt-image-2", size=None)
    if mode == "edit":
        service.images.submit_edit(IDENTITY, **kwargs, images=[(b"exact-original-image", "image/png", "original.png")])
    else:
        service.images.submit_generation(IDENTITY, **kwargs)
    patch_row(service, "image", "image-original", status="error", upstream_outcome="not_sent",
              error_code="IMAGE_GENERATION_NOT_SUBMITTED", _submission_started=False,
              active_attempt_started_at=1000, active_attempt_deadline_at=1300)
    old = row(service, "image", "image-original")
    result = start(service, "image", "image-original")
    retried = row(service, "image", "image-original")
    assert "replacement_id" not in result and retried["status"] == "queued"
    assert retried["_completion"]["same_request_retry"]
    assert retried["_input_ref"] == old["_input_ref"]
    assert retried["request_hash"] == old["request_hash"]
    assert retried["active_attempt_started_at"] is None and retried["active_attempt_deadline_at"] is None
    assert retried["_execution_timeline"][-1]["previous_active_deadline_at"] == 1300
    patch_row(service, "image", "image-original", status="error", upstream_outcome="not_sent",
              error_code="IMAGE_GENERATION_NOT_SUBMITTED")
    admission.clock.now += 31
    assert start(service, "image", "image-original")["reason"] == "COMPLETION_ORIGINAL_NOT_RETRYABLE"
    # A different original with a known generated artifact must only download.
    service.images.submit_generation(IDENTITY, **{**kwargs, "client_task_id": "download-original"})
    patch_row(service, "image", "download-original", status="error", upstream_outcome="generated", result_file_ids=["saved-file"])
    result = start(service, "image", "download-original")
    assert result["reason"] == "COMPLETION_DOWNLOAD_ORIGINAL_RESULT" and "replacement_id" not in result


@pytest.fixture
def failed_unsent_image(setup):
    service, admission, calls = setup
    service.images.submit_generation(IDENTITY, client_task_id="repair-image", prompt="retained input",
                                     model="gpt-image-2", size=None)
    patch_row(service, "image", "repair-image", status="error", upstream_outcome="not_submitted",
              _submission_started=False, upstream_submission_started=False, upstream_unfinished=False,
              error_code="RESULT_UNRECOVERABLE", recovery_retryable=True,
              last_recovery_failure={"at": 2900.0, "type": "ImageGenerationError"},
              active_attempt_started_at=2000, active_attempt_deadline_at=2300,
              _completion={"state": "needs_attention", "allow_unconfirmed_retry": False,
                           "same_request_retry": True, "max_extra_requests": 1, "next_at": None})
    return service


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("pending_delay", [None, 30])
def test_background_settles_saved_original_without_waiting_for_investigation(setup, kind, pending_delay):
    service, admission, calls = setup
    rid = "old-0"
    if kind == "image":
        service.images.submit_generation(IDENTITY, client_task_id=rid, prompt="retained image",
                                         model="gpt-image-2", size=None)
    result = {"content": "Recovered original answer"} if kind == "text" else {
        "data": [{"b64_json": "c2F2ZWQtb3JpZ2luYWw="}]}
    patch_row(service, kind, rid, status="succeeded" if kind == "text" else "success",
              **result, _completion={"state": "needs_attention", "next_at": service.clock()+pending_delay if pending_delay else None,
                                    "reason": "COMPLETION_ORIGINAL_READ_UNAVAILABLE"})
    before = row(service, kind, rid)
    service.text.read = Mock(side_effect=AssertionError("no original HTTP read"))
    service.images.resume_poll = Mock(side_effect=AssertionError("no original image read"))
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted.process_one()
    after = row(service, kind, rid)
    assert after["_completion"]["state"] == "result_ready"
    assert after["_completion"]["selected_id"] == rid
    assert "reason" not in after["_completion"] and "replacement_id" not in after["_completion"]
    assert {k: v for k, v in after.items() if k != "_completion"} == {
        k: v for k, v in before.items() if k != "_completion"}
    restarted.process_one()
    assert row(service, kind, rid) == after
    assert calls == []


@pytest.mark.parametrize("guard", ["no_result", "paused", "suppressed"])
def test_background_settlement_never_reopens_unavailable_or_paused_original(setup, guard):
    service, admission, calls = setup
    changes = {"status": "succeeded", "content": "Recovered original answer"}
    if guard == "no_result":
        changes["content"] = ""
    elif guard == "paused":
        changes["_recovery_paused"] = True
    else:
        changes["_recovery_suppressed"] = True
    patch_row(service, **changes, _completion={"state": "needs_attention", "next_at": None,
                                              "reason": "COMPLETION_ORIGINAL_READ_UNAVAILABLE"})
    before = row(service)
    service.text.read = Mock(side_effect=AssertionError("must not resume original read"))
    service.process_one()
    assert row(service) == before and calls == []


def test_background_settlement_preserves_sent_replacement_and_other_ready_work(setup):
    service, admission, calls = setup
    child_id = start(service)["replacement_id"]
    state = {**row(service)["_completion"], "state": "needs_attention", "next_at": None}
    patch_row(service, status="succeeded", content="late original", _completion=state)
    patch_row(service, request_id=child_id, status="running", _submission_started=True)
    service.images.submit_generation(IDENTITY, client_task_id="other-image", prompt="other image",
                                     model="gpt-image-2", size=None)
    patch_row(service, "image", "other-image", status="success", data=[{"b64_json": "c2F2ZWQ="}],
              _completion={"state": "needs_attention", "next_at": None})
    service.text.read = Mock(side_effect=AssertionError("no original read"))
    service.process_one()
    assert "selected_id" not in row(service)["_completion"]
    assert row(service, request_id=child_id)["status"] == "running"
    assert row(service, "image", "other-image")["_completion"]["selected_id"] == "other-image"
    patch_row(service, request_id=child_id, status="succeeded", content="saved replacement")
    service.process_one()
    assert row(service)["_completion"]["selected_id"] == child_id
    assert row(service)["content"] == "late original" and calls == []


def test_explicit_unsent_image_repair_is_same_id_and_idempotent_across_restart(failed_unsent_image):
    service = failed_unsent_image
    old = row(service, "image", "repair-image")
    service.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2900.0)
    retried = row(service, "image", "repair-image")
    assert retried["status"] == "queued" and retried["_completion"]["same_request_retry"]
    assert retried["_input_ref"] == old["_input_ref"] and retried["request_hash"] == old["request_hash"]
    assert retried["active_attempt_deadline_at"] is None
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2900.0)
    assert row(service, "image", "repair-image")["_execution_timeline"] == retried["_execution_timeline"]
    patch_row(service, "image", "repair-image", status="error", last_recovery_failure={"at": 2950.0},
              _completion={**retried["_completion"], "state": "needs_attention", "next_at": None})
    # A delayed repeat of the old authorization cannot retry the new failure.
    restarted.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2900.0)
    assert row(service, "image", "repair-image")["status"] == "error"
    restarted.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2950.0)
    assert row(service, "image", "repair-image")["status"] == "queued"


@pytest.mark.parametrize("changes", [
    {"upstream_outcome": "unknown"}, {"upstream_submission_started": True}, {"_submission_started": True},
    {"_executing": True}, {"result_file_ids": ["known-result"]}, {"data": [{"b64_json": "saved"}]},
    {"_execution_timeline": [{"stage": "send_call_started", "at": 2000}]},
    {"last_recovery_failure": {"at": 2901.0}}, {"_recovery_paused": True}, {"_recovery_suppressed": True},
])
def test_explicit_unsent_repair_rejects_sent_unknown_results_and_pause(failed_unsent_image, changes):
    service = failed_unsent_image
    patch_row(service, "image", "repair-image", **changes)
    before = row(service, "image", "repair-image")
    with pytest.raises(CompletionError):
        service.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2900.0)
    assert row(service, "image", "repair-image") == before


def test_explicit_unsent_repair_rejects_missing_original_input(failed_unsent_image):
    service = failed_unsent_image
    patch_row(service, "image", "repair-image", _input_ref="missing-original.json")
    with pytest.raises(CompletionError, match="COMPLETION_ORIGINAL_INPUT_UNAVAILABLE"):
        service.start("image", IDENTITY, "repair-image", retry_not_sent_failure_at=2900.0)
    assert row(service, "image", "repair-image")["status"] == "error"


def test_image_repair_api_owner_and_exact_failure_contract(failed_unsent_image, monkeypatch):
    import api.generation_completion as api
    import api.external_images as external_images
    service = failed_unsent_image
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda authorization, request: {**IDENTITY, "id": authorization or "other"})
    monkeypatch.setattr(external_images, "require_identity", lambda authorization, request: {**IDENTITY, "id": authorization or "other"})
    monkeypatch.setattr(api, "require_image_policy", lambda *a, **kw: None)
    app = FastAPI()
    app.middleware("http")(external_image_boundary)
    app.include_router(api.create_router("image"))
    client = TestClient(app)
    endpoint = "/api/image-tasks/repair-image/completion"
    payload = {"action": "recover", "retry_not_sent_failure_at": 2900.0}
    assert client.post(endpoint, headers={"Authorization": "other"}, json=payload).status_code == 404
    assert client.post(endpoint, headers={"Authorization": "owner"}, json={**payload, "allow_unconfirmed_retry": True}).status_code == 422
    assert client.post(endpoint, headers={"Authorization": "owner"}, json={**payload, "retry_not_sent_failure_at": 2899.0}).status_code == 409
    response = client.post(endpoint, headers={"Authorization": "owner"}, json=payload)
    assert response.status_code == 200 and response.json()["original_id"] == "repair-image"
    assert row(service, "image", "repair-image")["status"] == "queued"


def test_admin_image_completion_only_reads_its_legacy_original(failed_unsent_image, monkeypatch):
    import api.generation_completion as api
    import api.external_images as external_images

    service = failed_unsent_image
    admin_identity = {"id": "admin", "role": "admin", "external_image_client": True}
    with service.store.transaction() as db:
        legacy = service.store.read_receipt(db, "image", "owner", "repair-image")
        source = service.store.load_input(legacy["_input_ref"])
        source["identity"] = admin_identity
        legacy.update(
            owner_id="admin",
            _input_ref=service.store.save_input(source),
            status="error",
            error_code="RESULT_UNRECOVERABLE",
            upstream_outcome="unknown",
            upstream_unfinished=False,
            recovery_no_result_reads=3,
        )
        for key in ("_completion", "_attempt_finished_at", "_attempt_reason", "_image_thread",
                    "_recovery_paused", "_recovery_suppressed", "recovery_claim_id"):
            legacy.pop(key, None)
        service.store.write_receipt(db, "image", "admin", "repair-image", legacy)
        db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner:repair-image",))

    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(
        api, "require_identity",
        lambda authorization, request: admin_identity if authorization == "admin" else {**IDENTITY, "id": authorization or "other"},
    )
    monkeypatch.setattr(
        external_images, "require_identity",
        lambda authorization, request: admin_identity if authorization == "admin" else {**IDENTITY, "id": authorization or "other"},
    )
    monkeypatch.setattr(api, "require_image_policy", lambda *a, **kw: None)
    original_read = Mock()
    service.images.resume_poll = original_read
    app = FastAPI()
    app.middleware("http")(external_image_boundary)
    app.include_router(api.create_router("image"))
    app.include_router(api.create_router("text"))
    client = TestClient(app)
    image_endpoint = "/api/image-tasks/repair-image/completion"

    public_rejected = client.post(
        image_endpoint,
        headers={"Authorization": "admin", "X-Workbench-Image-Client": "1"},
        json={"action": "recover", "allow_unconfirmed_retry": False},
    )
    assert public_rejected.status_code == 403, public_rejected.text
    original_read.assert_not_called()

    oversized = client.post(
        image_endpoint, headers={"Authorization": "admin"},
        json={"action": "recover", "padding": "x" * 1024},
    )
    assert oversized.status_code == 413, oversized.text
    assert oversized.json()["detail"]["code"] == "COMPLETION_BODY_TOO_LARGE"
    original_read.assert_not_called()

    response = client.post(
        image_endpoint, headers={"Authorization": "admin"},
        json={"action": "recover", "allow_unconfirmed_retry": False},
    )
    assert response.status_code == 200, response.text
    original_read.assert_called_once_with(
        {"id": "admin"}, "repair-image", extra_timeout_secs=5,
        allow_unrecoverable_retry=True, completion_recheck=True,
    )
    with service.store.connect() as db:
        current = service.store.read_receipt(db, "image", "admin", "repair-image")
        assert current["recovery_no_result_reads"] == 3
        assert current["_completion"]["max_extra_requests"] == 0
        assert "replacement_id" not in current["_completion"]
        assert db.execute("SELECT count(*) FROM image_requests WHERE task_key LIKE 'admin:%'").fetchone()[0] == 1
    assert "replacement_id" not in response.json()
    assert service.text.admission.claim_next() is None

    before = copy.deepcopy(current)
    assert client.get(image_endpoint, headers={"Authorization": "admin"}).status_code == 403
    for body in (
        {"action": "complete", "selected_id": "repair-image", "results_saved": True, "reviewed": True},
        {"action": "rework", "selected_id": "repair-image"},
        {"action": "recover", "allow_unconfirmed_retry": True},
        {"action": "recover", "retry_not_sent_failure_at": 2900.0},
        {"action": "recover", "reviewed": False},
    ):
        rejected = client.post(image_endpoint, headers={"Authorization": "admin"}, json=body)
        assert rejected.status_code == 403, rejected.text
        with service.store.connect() as db:
            assert service.store.read_receipt(db, "image", "admin", "repair-image") == before

    text_rejected = client.post("/api/chat-requests/old-0/completion", headers={"Authorization": "admin"},
                                json={"action": "recover"})
    assert text_rejected.status_code == 404
    assert text_rejected.json()["detail"]["code"] == "COMPLETION_REQUEST_NOT_FOUND"


def test_full_app_legacy_admin_original_receipt_stays_read_only_and_can_offer_terminal_cursor(
        failed_unsent_image, monkeypatch, tmp_path):
    import api.app as app_module
    import api.generation_completion as api
    import api.support as support
    from api.company_requests import PREFIX, company_identity
    from services.auth_service import AuthService
    from services.storage.json_storage import JSONStorageBackend

    service = failed_unsent_image
    admin_identity = {"id": "admin", "role": "admin"}
    auth = AuthService(JSONStorageBackend(tmp_path / "keys.json"))
    user_key, user_secret = auth.create_key(role="user", name="ordinary")
    monkeypatch.setattr(support, "auth_service", auth)
    monkeypatch.setattr(
        support, "_legacy_admin_identity",
        lambda token: admin_identity if token == "legacy-admin" else None,
    )
    completion_service = Mock(return_value=service)
    monkeypatch.setattr(api, "get_generation_completion_service", completion_service)
    monkeypatch.setattr(api, "require_image_policy", lambda *args, **kwargs: None)
    wake = Mock()
    monkeypatch.setattr(service.text.admission, "wake", wake)
    generation = Mock()
    service.images.generation_handler = generation

    def legacy_receipt(owner, request_id, *, retain=False, **changes):
        with service.store.transaction() as db:
            original = service.store.read_receipt(db, "image", "owner", "repair-image")
            receipt = copy.deepcopy(original)
            receipt.pop("_completion", None)
            receipt.pop("_completion_of", None)
            receipt.pop("_route", None)
            values = {
                "id": request_id,
                "owner_id": owner,
                "retain_receipt": retain,
                "mode": "edit",
                "model": "gpt-image-2",
                "status": "error",
                "error_code": "RESULT_UNRECOVERABLE",
                "upstream_outcome": "unknown",
                "upstream_unfinished": False,
                "recovery_no_result_reads": 3,
                "provider_binding_id": "binding-legacy",
                "provider_account_identity": "account-legacy",
                "client_conversation_id": "client-legacy",
                "conversation_id": "conversation-legacy",
                "request_message_id": "request-legacy",
                "binding_status": "bound",
            }
            values.update(changes)
            receipt.update(values)
            if retain is None:
                receipt.pop("retain_receipt", None)
            service.store.write_receipt(db, "image", owner, request_id, receipt)
        service.images._tasks[f"{owner}:{request_id}"] = receipt
        return receipt

    legacy_receipt("admin", "legacy-false", _completion_read_at=1,
                   _completion={"state": "needs_attention", "next_at": None,
                                "reason": "COMPLETION_ORIGINAL_END_UNCONFIRMED",
                                "allow_unconfirmed_retry": False, "max_extra_requests": 0,
                                "bound_retry": True, "same_request_retry": True})
    legacy_receipt("admin", "legacy-missing", retain=None)
    legacy_receipt(user_key["id"], "ordinary-false")
    connector = "1f084f01-d4b2-4080-8bce-b926f31cc454"
    company_owner = company_identity("company", "worker", connector)["id"]
    legacy_receipt(company_owner, "company-false")
    legacy_receipt("admin", "wrong-owner", owner_id="other")
    legacy_receipt("admin", "wrong-model", model="gpt-image-1")
    legacy_receipt("admin", "codex-route", _route="codex")
    legacy_receipt("admin", "missing-binding", provider_binding_id="")

    reads = []
    def settle_original(identity, request_id, **_kwargs):
        reads.append((identity, request_id))
        service.images._update_task(
            f"admin:{request_id}", status="running", error_code="RESULT_UNRECOVERABLE",
            upstream_outcome="unknown", upstream_unfinished=True,
        )
    service.images.resume_poll = settle_original

    app = app_module.create_app()
    client = TestClient(app)
    endpoint = "/api/image-tasks/legacy-false/completion"
    admin_headers = {"Authorization": "Bearer legacy-admin"}
    with service.store.connect() as db:
        service._root(db, "image", "admin", "legacy-false", read_only_original=True)
    response = client.post(endpoint, headers=admin_headers, json={"action": "recover", "allow_unconfirmed_retry": False})
    assert completion_service.called
    assert response.status_code == 200, response.text
    assert reads == [({"id": "admin"}, "legacy-false")]
    assert response.json()["state"] == "checking_original"
    assert generation.call_count == 0 and wake.call_count == 0
    service.images._update_task(
        "admin:legacy-false", status="error", error_code="NO_IMAGE_GENERATED", upstream_outcome="failed",
        upstream_unfinished=False, _completion_read_at=service.clock(),
    )
    with service.store.transaction() as db:
        current = service.store.read_receipt(db, "image", "admin", "legacy-false")
        current["_completion"]["next_at"] = 0
        service.store.write_receipt(db, "image", "admin", "legacy-false", current)
    service.images._tasks["admin:legacy-false"] = current
    service.images.resume_poll = Mock(side_effect=AssertionError("terminal original must not be reread"))
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted.advance("image", "admin", "legacy-false")
    with service.store.connect() as db:
        current = service.store.read_receipt(db, "image", "admin", "legacy-false")
    assert current["retain_receipt"] is False
    assert current["error_code"] == "NO_IMAGE_GENERATED"
    assert current["_completion"].get("state") == "needs_attention"
    assert current["_completion"].get("reason") == "COMPLETION_ORIGINAL_ONLY"
    assert current["_completion"].get("next_at") is None
    assert current["_completion"].get("read_only_original") is True
    assert current["_completion"].get("max_extra_requests") == 0
    assert current["_completion"].get("allow_unconfirmed_retry") is False
    assert not current["_completion"].get("replacement_id")
    assert not current["_completion"].get("prepared_input")
    assert generation.call_count == 0 and wake.call_count == 0
    assert service.text.admission.claim_next() is None

    assert restarted.read("image", admin_identity, "legacy-false")["reason"] == "COMPLETION_ORIGINAL_ONLY"
    before_upgrade = copy.deepcopy(current["_completion"])
    with pytest.raises(CompletionError, match="COMPLETION_POLICY_CONFLICT"):
        restarted.start("image", admin_identity, "legacy-false", allow_unconfirmed_retry=True)
    with service.store.connect() as db:
        assert service.store.read_receipt(db, "image", "admin", "legacy-false")["_completion"] == before_upgrade
    assert generation.call_count == 0 and wake.call_count == 0
    assert service.text.admission.claim_next() is None

    service.images._update_task("admin:legacy-false", _claim_id="read-lease", _claim_until=time.time() + 30)

    class TerminalCursorBackend:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def _has_image_asset_pointer(_payload):
            return False

        def _get_conversation(self, _conversation_id):
            return {
                "conversation_id": "conversation-legacy", "is_archived": False, "current_node": "terminal",
                "mapping": {
                    "request-legacy": {"parent": "anchor", "message": {
                        "id": "request-legacy", "author": {"role": "user"},
                    }},
                    "terminal": {"parent": "request-legacy", "message": {
                        "id": "terminal", "author": {"role": "assistant"},
                        "status": "finished_successfully", "end_turn": True,
                    }},
                },
            }

        def close(self):
            pass

    with (
        patch("services.account_service.account_service.get_bound_account_identity", return_value="account-legacy"),
        patch("services.account_service.account_service.get_bound_text_access_token", return_value="read-token"),
        patch("services.account_service.account_service.conversation_binding_lock", return_value=nullcontext()),
        patch("services.openai_backend_api.OpenAIBackendAPI", TerminalCursorBackend),
    ):
        assert service.images.failure_continuation(admin_identity, "legacy-false") is None
        service.images._update_task("admin:legacy-false", _claim_until=time.time() - 1)
        assert service.images.failure_continuation(admin_identity, "legacy-false") == {
            "source_task_id": "legacy-false", "source_request_message_id": "request-legacy",
            "provider_binding_id": "binding-legacy", "provider_account_identity": "account-legacy",
            "client_conversation_id": "client-legacy", "conversation_id": "conversation-legacy",
            "parent_message_id": "terminal",
        }
    assert generation.call_count == 0 and wake.call_count == 0

    legacy_receipt(
        "admin", "legacy-success", status="success", error_code="", upstream_outcome="completed",
        data=[{"b64_json": "c2F2ZWQ="}],
    )
    with service.store.transaction() as db:
        succeeded = service.store.read_receipt(db, "image", "admin", "legacy-success")
        succeeded["_completion"] = {
            "state": "checking_original", "next_at": 0,
            "read_only_original": True, "max_extra_requests": 0, "allow_unconfirmed_retry": False,
        }
        service.store.write_receipt(db, "image", "admin", "legacy-success", succeeded)
    restarted.advance("image", "admin", "legacy-success")
    selected = restarted.read("image", admin_identity, "legacy-success")
    assert selected["state"] == "result_ready"
    assert selected["selected_id"] == "legacy-success"
    assert selected["result"] == {"id": "legacy-success", "status": "success", "image_count": 1}
    after_success_restart = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    assert after_success_restart.read("image", admin_identity, "legacy-success")["selected_id"] == "legacy-success"
    assert generation.call_count == 0 and wake.call_count == 0
    assert service.text.admission.claim_next() is None

    service.images.resume_poll = settle_original
    missing = client.post(
        "/api/image-tasks/legacy-missing/completion", headers=admin_headers,
        json={"action": "recover", "allow_unconfirmed_retry": False},
    )
    assert missing.status_code == 200, missing.text
    public = client.post(endpoint, headers={**admin_headers, "X-Workbench-Image-Client": "1"}, json={"action": "recover"})
    assert public.status_code == 403
    oversized = client.post(endpoint, headers=admin_headers, json={"action": "recover", "padding": "x" * 1024})
    assert oversized.status_code == 413
    for body in (
        {"action": "recover", "allow_unconfirmed_retry": True},
        {"action": "complete", "selected_id": "legacy-false", "results_saved": True, "reviewed": True},
        {"action": "rework", "selected_id": "legacy-false"},
    ):
        assert client.post(endpoint, headers=admin_headers, json=body).status_code == 403
    assert client.post(
        "/api/image-tasks/ordinary-false/completion", headers={"Authorization": "Bearer " + user_secret}, json={"action": "recover"},
    ).status_code == 409
    company_headers = {
        "Authorization": "Bearer legacy-admin", "X-Workbench-Company-Org": "company",
        "X-Workbench-Company-User": "worker", "X-Workbench-Company-Connector": connector,
        "X-Workbench-Expected-User": "worker",
    }
    assert client.post(PREFIX + "/api/image-tasks/company-false/completion", headers=company_headers,
                       json={"action": "recover"}).status_code == 409
    for request_id in ("wrong-owner", "wrong-model", "codex-route", "missing-binding"):
        assert client.post(f"/api/image-tasks/{request_id}/completion", headers=admin_headers,
                           json={"action": "recover"}).status_code == 409


def test_admin_image_completion_does_not_queue_a_proven_not_sent_original(failed_unsent_image, monkeypatch):
    import api.generation_completion as api

    service = failed_unsent_image
    admin_identity = {"id": "admin", "role": "admin", "external_image_client": True}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "owner", "repair-image")
        source = service.store.load_input(receipt["_input_ref"])
        source["identity"] = admin_identity
        receipt.update(owner_id="admin", _input_ref=service.store.save_input(source))
        receipt.pop("_completion", None)
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
        db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner:repair-image",))

    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda _authorization, request: admin_identity)
    monkeypatch.setattr(api, "require_image_policy", lambda *a, **kw: None)
    wake = Mock()
    monkeypatch.setattr(service.text.admission, "wake", wake)
    original_read = Mock()
    service.images.resume_poll = original_read
    app = FastAPI()
    app.include_router(api.create_router("image"))
    client = TestClient(app)

    response = client.post("/api/image-tasks/repair-image/completion", headers={"Authorization": "admin"},
                           json={"action": "recover", "allow_unconfirmed_retry": False})
    assert response.status_code == 200, response.text
    original_read.assert_not_called()
    wake.assert_not_called()
    with service.store.connect() as db:
        current = service.store.read_receipt(db, "image", "admin", "repair-image")
        assert current["status"] == "error"
        assert current["upstream_outcome"] == "not_submitted"
        assert current["_completion"]["reason"] == "COMPLETION_ORIGINAL_ONLY"
        assert current["_completion"]["max_extra_requests"] == 0
        assert "replacement_id" not in current["_completion"]
        assert db.execute("SELECT count(*) FROM image_requests WHERE task_key LIKE 'admin:%'").fetchone()[0] == 1
    assert service.text.admission.claim_next() is None


def test_bound_image_retry_takes_over_automatic_budget_without_unknown_replacement(failed_unsent_image):
    service = failed_unsent_image
    admin = {"id": "admin", "role": "admin"}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "owner", "repair-image")
        source = service.store.load_input(receipt["_input_ref"])
        source["identity"] = admin
        receipt.update(owner_id="admin", _input_ref=service.store.save_input(source),
                       _completion={"state": "checking_original", "allow_unconfirmed_retry": False,
                                    "automatic_failure_retry": True, "max_extra_requests": 1, "next_at": 0})
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
        db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner:repair-image",))

    first = service.start("image", admin, "repair-image", trusted_bound_retry=True)
    assert first["original_status"] == "queued"
    with service.store.connect() as db:
        current = service.store.read_receipt(db, "image", "admin", "repair-image")
    assert current["_completion"]["bound_retry"] is True
    assert current["_completion"]["max_extra_requests"] == 0
    assert "automatic_failure_retry" not in current["_completion"]
    assert current["_completion"]["allow_unconfirmed_retry"] is False

    with service.store.transaction() as db:
        current = service.store.read_receipt(db, "image", "admin", "repair-image")
        current.update(status="unknown", upstream_outcome="unknown", _submission_started=True,
                       upstream_submission_started=True,
                       _execution_timeline=[{"stage": "send_call_started", "at": service.clock()}],
                       _completion_read_at=service.clock())
        service.store.write_receipt(db, "image", "admin", "repair-image", current)
    service.clock.now += service.STALL_SECONDS + service.INVESTIGATION_SECONDS + 1
    service.advance("image", "admin", "repair-image")
    with service.store.connect() as db:
        current = service.store.read_receipt(db, "image", "admin", "repair-image")
        assert "replacement_id" not in current["_completion"]
        assert db.execute("SELECT count(*) FROM image_requests WHERE task_key LIKE 'admin:%'").fetchone()[0] == 1


def test_admin_bound_text_default_recover_reads_original_without_child_or_send(setup, monkeypatch):
    import api.generation_completion as api

    service, _, calls = setup
    admin = {"id": "admin", "role": "admin"}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "text", "owner", "old-0")
        body = service.store.load_input(receipt["_input_ref"])
        body.pop("_public_route", None); body.pop("_public_session_ref", None)
        receipt.update(_input_ref=service.store.save_input(body), status="unknown",
                       error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                       _recovery_paused=True, _executing=False, _turn_reserved=False)
        receipt.pop("route", None); receipt.pop("_public_session_ref", None)
        db.execute("UPDATE requests SET owner='admin' WHERE owner='owner' AND id='old-0'")
        service.store.write_receipt(db, "text", "admin", "old-0", receipt)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (service.text._submission_identity("admin", body)[1], "admin", "old-0"))

    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: admin)
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *_args, **_kwargs: None)
    app = FastAPI(); app.include_router(api.create_router("text"))
    response = TestClient(app).post("/api/chat-requests/old-0/completion", json={})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "unknown" and calls == []
    with service.store.connect() as db:
        assert service.store.read_receipt(db, "text", "admin", "old-0")["status"] == "unknown"
        assert db.execute("SELECT count(*) FROM requests WHERE owner='admin' AND id != 'old-0'").fetchone()[0] == 0


def test_admin_bound_text_no_final_retry_is_idempotent_and_result_get_reads_child(setup, monkeypatch):
    import api.generation_completion as api
    import api.task_results as task_results

    service, _, calls = setup
    admin = {"id": "admin", "role": "admin"}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "text", "owner", "old-0")
        body = service.store.load_input(receipt["_input_ref"])
        body.pop("_public_route", None); body.pop("_public_session_ref", None)
        body.update(provider_binding_id=receipt["provider_binding_id"],
                    provider_account_identity=receipt["provider_account_identity"],
                    conversation_id=receipt["conversation_id"],
                    parent_message_id=receipt["request_parent_message_id"])
        receipt.update(_input_ref=service.store.save_input(body), status="failed", error_code="RESULT_UNRECOVERABLE",
                       upstream_outcome="unknown", recovery_reason="REQUEST_RESULT_NOT_FOUND",
                       recovery_no_result_reads=3, _attempt_reason="ORIGINAL_RESULT_NO_FINAL",
                       _attempt_finished_at=service.clock(), _execution_wait_ended_at=service.clock(),
                       _submission_started=True, _last_sent_sequence=0, send_count=1,
                       _expected_sends=1, _executing=False, _claim_id=None, _claim_until=None,
                       recovery_claim_id=None, recovery_lease_until=None,
                       _recovery_claim_id=None, _recovery_claim_until=None, _turn_reserved=False,
                       parent_message_id=body["parent_message_id"])
        for key in ("route", "_public_session_ref", "_work_key", "_completion", "_completion_of",
                    "_recovery_paused", "_recovery_suppressed"):
            receipt.pop(key, None)
        db.execute("UPDATE requests SET owner='admin' WHERE owner='owner' AND id='old-0'")
        service.store.write_receipt(db, "text", "admin", "old-0", receipt)
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                   (service.text._submission_identity("admin", body)[1], "admin", "old-0"))

    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: admin)
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(task_results, "text_task_service", service.text)
    monkeypatch.setattr(task_results, "require_identity", lambda *_args, **_kwargs: admin)
    monkeypatch.setattr(task_results, "require_chat_text_policy", lambda *_args, **_kwargs: None)
    app = FastAPI(); app.include_router(api.create_router("text")); app.include_router(task_results.create_router())
    client = TestClient(app)
    first = client.post("/api/chat-requests/old-0/completion", json={"action": "retry"})
    assert first.status_code == 200, first.text
    child_id = first.json()["attempt_id"]
    assert first.json() == {"protocol": "task-attempt-v1", "kind": "text", "original_id": "old-0",
                            "attempt_id": child_id, "status": "queued", "result_ready": False,
                            "existing": False, "created": True}
    repeat = client.post("/api/chat-requests/old-0/completion", json={"action": "retry"})
    assert repeat.status_code == 200 and repeat.json()["attempt_id"] == child_id
    assert repeat.json()["existing"] is True and calls == []
    with service.store.transaction() as db:
        child = service.store.read_receipt(db, "text", "admin", child_id)
        child.update(status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown")
        service.store.write_receipt(db, "text", "admin", child_id, child)
    unknown = client.post("/api/chat-requests/old-0/completion", json={"action": "retry"})
    saved_unknown = client.get(f"/api/task-results/text/{child_id}")
    assert unknown.json()["status"] == saved_unknown.json()["status"] == "unknown"
    assert unknown.json()["attempt_id"] == child_id and unknown.json()["result_ready"] is False
    with service.store.transaction() as db:
        child = service.store.read_receipt(db, "text", "admin", child_id)
        child.update(status="succeeded", content="saved child", upstream_outcome="completed")
        service.store.write_receipt(db, "text", "admin", child_id, child)
    result = client.get(f"/api/task-results/text/{child_id}")
    assert result.status_code == 200 and result.json()["result"] == {"content": "saved child"}
    assert result.json()["result_ready"] is True


def test_admin_image_retry_api_reuses_same_id_and_preserves_unknown(failed_unsent_image, monkeypatch):
    import api.generation_completion as api

    service = failed_unsent_image
    admin = {"id": "admin", "role": "admin"}
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "owner", "repair-image")
        source = service.store.load_input(receipt["_input_ref"])
        source["identity"] = admin
        receipt.update(owner_id="admin", _input_ref=service.store.save_input(source))
        receipt.pop("_completion", None)
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
        db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner:repair-image",))
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: admin)
    monkeypatch.setattr(api, "require_image_policy", lambda *_args, **_kwargs: None)
    app = FastAPI(); app.include_router(api.create_router("image")); client = TestClient(app)
    first = client.post("/api/image-tasks/repair-image/completion", json={"action": "retry"})
    assert first.status_code == 200 and first.json()["attempt_id"] == "repair-image"
    assert first.json()["created"] is True and first.json()["status"] == "queued"
    repeat = client.post("/api/image-tasks/repair-image/completion", json={"action": "retry"})
    assert repeat.status_code == 200 and repeat.json()["existing"] is True and repeat.json()["created"] is False
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "admin", "repair-image")
        receipt.update(status="unknown", upstream_outcome="unknown", _submission_started=True,
                       upstream_submission_started=True)
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
    unknown = client.post("/api/image-tasks/repair-image/completion", json={"action": "retry"})
    assert unknown.status_code == 200 and unknown.json()["status"] == "unknown"
    assert unknown.json()["existing"] is True and unknown.json()["created"] is False
    with service.store.transaction() as db:
        receipt = service.store.read_receipt(db, "image", "admin", "repair-image")
        receipt.update(status="success", upstream_outcome="completed", data=[{"b64_json": "aW1hZ2U="}])
        service.store.write_receipt(db, "image", "admin", "repair-image", receipt)
    service.advance("image", "admin", "repair-image")
    completed = client.post("/api/image-tasks/repair-image/completion", json={"action": "retry"})
    assert completed.status_code == 200, completed.text
    assert completed.json()["attempt_id"] == "repair-image"
    assert completed.json()["result_ready"] is True and completed.json()["existing"] is True
    assert completed.json()["created"] is False
    with service.store.connect() as db:
        receipt = service.store.read_receipt(db, "image", "admin", "repair-image")
        assert "replacement_id" not in receipt["_completion"]
        assert db.execute("SELECT count(*) FROM image_requests WHERE task_key LIKE 'admin:%'").fetchone()[0] == 1


def test_api_owner_isolation_and_explicit_saved_reviewed_ack(setup, monkeypatch):
    import api.generation_completion as api
    service, admission, calls = setup
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    monkeypatch.setattr(api, "require_identity", lambda authorization, request: {**IDENTITY, "id": authorization or "other"})
    monkeypatch.setattr(api, "require_chat_text_policy", lambda *a, **kw: None)
    app = FastAPI()
    app.include_router(api.create_router("text"))
    client = TestClient(app)
    endpoint = "/api/chat-requests/old-0/completion"
    assert client.get(endpoint, headers={"Authorization": "other"}).status_code == 404
    assert client.post(endpoint, headers={"Authorization": "owner"}, json={"prompt": "injection"}).status_code == 422
    result = client.post(endpoint, headers={"Authorization": "owner"}, json={"allow_unconfirmed_retry": True})
    assert result.status_code == 200 and result.json()["replacement_id"]
    assert client.post(endpoint, headers={"Authorization": "owner"}, json={"action": "complete", "selected_id": "wrong", "results_saved": True}).status_code == 422
    assert not calls


def test_recovery_pause_fences_prepared_completion_and_preserves_original(setup):
    from services.generation_completion import replacement_send_allowed
    service, admission, calls = setup
    ended_original(service)
    state = service.start("text", IDENTITY, "old-0")
    child_id = state["replacement_id"]
    original = row(service)
    service.store.set_recovery_paused("text", "owner", "old-0", True)
    service.process_one()
    assert admission.claim_next() is None
    with service.store.connect() as db:
        child = service.store.read_receipt(db, "text", "owner", child_id)
        assert not replacement_send_allowed(service.store, db, "text", "owner", child_id, child)
    assert calls == [] and row(service)["_completion"]["replacement_id"] == child_id
    service.store.set_recovery_paused("text", "owner", "old-0", False)
    assert admission.claim_next().request_id == child_id
    assert row(service)["conversation_id"] == original["conversation_id"]


def test_original_only_image_policy_survives_restart_and_prevents_successor(setup):
    service, admission, calls = setup
    service.images.submit_generation(IDENTITY, client_task_id="original-only", prompt="retained input",
                                     model="gpt-image-2", size=None)
    patch_row(service, "image", "original-only", status="error", upstream_outcome="failed",
              _submission_started=True, upstream_submission_started=True,
              _completion={"state": "checking_original", "allow_unconfirmed_retry": False,
                           "automatic_failure_retry": True, "max_extra_requests": 1, "next_at": None})
    service._prepare = Mock(side_effect=AssertionError("must not prepare a successor"))
    result = service.start("image", IDENTITY, "original-only", original_only=True)
    assert result["reason"] == "COMPLETION_ORIGINAL_ONLY" and result["max_extra_requests"] == 0
    assert "replacement_id" not in result
    patch_row(service, "image", "original-only", _completion={
        **row(service, "image", "original-only")["_completion"], "state": "checking_original", "next_at": 0})
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted._prepare = service._prepare
    restarted.advance("image", "owner", "original-only")
    assert "replacement_id" not in row(service, "image", "original-only")["_completion"]
    service._prepare.assert_not_called()
    with service.store.connect() as db:
        assert db.execute("SELECT count(*) FROM image_requests").fetchone()[0] == 1
    assert calls == []


def test_original_only_policy_does_not_cancel_existing_successor(failed_unsent_image):
    service = failed_unsent_image
    prior = row(service, "image", "repair-image")
    patch_row(service, "image", "repair-image", _completion={
        **prior["_completion"], "replacement_id": "existing-authorized-attempt"})
    before = row(service, "image", "repair-image")
    with pytest.raises(CompletionError, match="COMPLETION_POLICY_CONFLICT"):
        service.start("image", IDENTITY, "repair-image", original_only=True)
    assert row(service, "image", "repair-image") == before


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("completion_state", ["result_ready", "completed", "checking_original"])
def test_unchanged_completion_reads_do_not_wait_for_sqlite_writer(setup, kind, completion_state):
    service, admission, calls = setup
    rid = "old-0"
    if kind == "image":
        service.images.submit_generation(IDENTITY, client_task_id=rid, prompt="retained image",
                                         model="gpt-image-2", size=None)
    ready = completion_state != "checking_original"
    completion = {"state": completion_state, "started_at": 1000, "next_at": None}
    if ready:
        completion.update(selected_id=rid, selected_at=2000, results_saved=completion_state == "completed")
    content = {"content": "saved original"} if kind == "text" else {"data": [{"b64_json": "c2F2ZWQ="}]}
    patch_row(service, kind, rid, status=("succeeded" if kind == "text" else "success") if ready else "unknown",
              _completion=completion, **(content if ready else {}))
    before = row(service, kind, rid)
    service.text.recovery_reader = Mock(side_effect=AssertionError("query must not recover upstream"))
    service.images.resume_poll = Mock(side_effect=AssertionError("query must not resume image polling"))
    locked, release = threading.Event(), threading.Event()
    def hold_writer():
        with service.store.transaction():
            locked.set()
            release.wait(5)
    writer = threading.Thread(target=hold_writer)
    writer.start()
    readers = ThreadPoolExecutor(max_workers=1)
    try:
        assert locked.wait(1)
        result = readers.submit(service.read, kind, IDENTITY, rid).result(timeout=0.5)
        assert not release.is_set()
    finally:
        release.set()
        writer.join(timeout=2)
        readers.shutdown(wait=True)
    assert result["state"] == completion_state
    assert result.get("selected_id") == (rid if ready else None)
    assert row(service, kind, rid) == before
    with pytest.raises(CompletionError, match="COMPLETION_REQUEST_NOT_FOUND"):
        service.read(kind, {**IDENTITY, "id": "other-owner"}, rid)
    service.text.recovery_reader.assert_not_called()
    service.images.resume_poll.assert_not_called()
    assert calls == []


def test_already_cancelled_replacement_read_is_pure_and_preserves_work(setup):
    service, admission, calls = setup
    ended_original(service)
    child_id = service.start("text", IDENTITY, "old-0")["replacement_id"]
    patch_row(service, status="succeeded", content="saved original", upstream_outcome="completed")
    # The first read must still cancel the unsent replacement and fix the work
    # pointer transactionally. Only the subsequent unchanged read is pure.
    result = service.read("text", IDENTITY, "old-0")
    assert result["selected_id"] == "old-0"
    original, child = row(service), row(service, request_id=child_id)
    assert child["error_code"] == "COMPLETION_ORIGINAL_RECOVERED"
    with service.store.connect() as db:
        work = service.store.runtime(db, original["_work_key"])
    with patch.object(service.store, "transaction", side_effect=AssertionError("unchanged read took writer")):
        assert service.read("text", IDENTITY, "old-0") == result
    assert row(service) == original and row(service, request_id=child_id) == child
    with service.store.connect() as db:
        assert service.store.runtime(db, original["_work_key"]) == work
    assert calls == []


def test_completion_reconciliation_rereads_state_after_read_snapshot(setup):
    service, admission, calls = setup
    patch_row(service, status="succeeded", content="saved original",
              _completion={"state": "checking_original", "next_at": 3000})
    transaction = service.store.transaction
    @contextmanager
    def completed_before_writer():
        # Another worker commits after the read snapshot closes and before
        # this request obtains the writer. The fallback must see that commit.
        with transaction() as db:
            current = service.store.read_receipt(db, "text", "owner", "old-0")
            current["_completion"] = {"state": "completed", "next_at": None,
                                      "selected_id": "old-0", "selected_at": 2900,
                                      "results_saved": True}
            service.store.write_receipt(db, "text", "owner", "old-0", current)
        with transaction() as db:
            yield db
    with patch.object(service.store, "transaction", side_effect=completed_before_writer):
        result = service.read("text", IDENTITY, "old-0")
    assert result["state"] == "completed" and result["results_saved"] is True
    assert row(service)["_completion"]["selected_at"] == 2900
    assert calls == []


@pytest.mark.parametrize("submitted_member", [False, True])
def test_cancelled_replacement_pending_slot_cleanup_respects_submitted_member(setup, submitted_member):
    service, admission, calls = setup
    ended_original(service)
    child_id = service.start("text", IDENTITY, "old-0")["replacement_id"]
    patch_row(service, status="succeeded", content="saved original", upstream_outcome="completed")
    service.read("text", IDENTITY, "old-0")
    patch_row(service, _submission_started=submitted_member)
    original, child = row(service), row(service, request_id=child_id)
    with service.store.transaction() as db:
        work = service.store.runtime(db, original["_work_key"])
        work.update(slot_held=True, last_request_id="old-0")
        service.store.set_runtime(db, work["key"], work)
    guard = patch.object(service.store, "transaction", side_effect=AssertionError("protected slot was rewritten")) \
        if submitted_member else nullcontext()
    with guard:
        result = service.read("text", IDENTITY, "old-0")
    assert result["selected_id"] == "old-0"
    with service.store.connect() as db:
        assert service.store.runtime(db, original["_work_key"])["slot_held"] is submitted_member
    assert row(service) == original and row(service, request_id=child_id) == child
    assert calls == []


@pytest.fixture
def stopped_original_image(failed_unsent_image):
    """Same stopped, sent, no-child shape as the historical bound edit."""
    service = failed_unsent_image
    with service.store.transaction() as db:
        original = copy.deepcopy(service.store.read_receipt(db, 'image', 'owner', 'repair-image'))
        original.update(id='stopped-original', owner_id='admin', retain_receipt=False,
                        mode='edit', status='error', error_code='RESULT_UNRECOVERABLE',
                        upstream_outcome='unknown', _submission_started=True, upstream_submission_started=True,
                        _attempt_finished_at=None, _executing=False, _turn_reserved=False, _image_thread=None,
                        _claim_id=None, _claim_until=0, active_attempt_deadline_at=None,
                        provider_binding_id='binding-legacy', provider_account_identity='account-legacy',
                        client_conversation_id='client-legacy', conversation_id='conversation-legacy',
                        request_message_id='request-1', _completion_read_at=1,
                        recovery_no_result_reads=3,
                        _completion={'state':'needs_attention', 'started_at':1,
                                     'allow_unconfirmed_retry':False, 'max_extra_requests':0,
                                     'next_at':None, 'bound_retry':True, 'same_request_retry':True,
                                     'reason':'COMPLETION_ORIGINAL_END_UNCONFIRMED'})
        service.store.write_receipt(db, 'image', 'admin', original['id'], original)
    service.text.admission.wake = Mock()
    service.images.generation_handler = Mock(side_effect=AssertionError('no generation'))
    service.images.edit_handler = Mock(side_effect=AssertionError('no edit'))
    return service, original


def recover_stopped_original(service):
    return service.start('image', {'id':'admin','role':'admin'}, 'stopped-original',
                         original_only=True, read_only_original=True)


def stopped_image_row(service):
    with service.store.connect() as db:
        return service.store.read_receipt(db, 'image', 'admin', 'stopped-original')


@pytest.mark.parametrize('outcome', ['success', 'quota', 'unknown', 'transport_failure'])
def test_explicit_stopped_original_rechecks_once_without_send(stopped_original_image, outcome):
    service, original = stopped_original_image
    def settle(identity, request_id, **kwargs):
        assert identity == {'id':'admin'} and request_id == original['id']
        assert kwargs == {'extra_timeout_secs':5, 'allow_unrecoverable_retry':True, 'completion_recheck':True}
        changes = {}
        if outcome != 'transport_failure':
            changes['_completion_read_at'] = service.clock()
        if outcome == 'success':
            changes.update(status='success', data=[{'b64_json':'c2F2ZWQ='}], upstream_outcome='generated')
        elif outcome == 'quota':
            changes.update(error_code='NO_IMAGE_GENERATED', upstream_outcome='failed',
                           _authoritative_failure_reason='image_generation_quota_exhausted')
        service.images._update_task('admin:stopped-original', **changes)
    service.images.resume_poll = Mock(side_effect=settle)
    result = recover_stopped_original(service)
    assert service.images.resume_poll.call_count == 1
    saved = stopped_image_row(service)
    for field in ('provider_binding_id', 'provider_account_identity', 'client_conversation_id',
                  'conversation_id', 'request_message_id', '_input_ref', 'request_hash'):
        assert saved.get(field) == original.get(field)
    assert saved['_completion']['max_extra_requests'] == 0
    assert saved['_completion']['allow_unconfirmed_retry'] is False
    assert not saved['_completion'].get('replacement_id') and not saved['_completion'].get('prepared_input')
    if outcome == 'success':
        assert result['selected_id'] == original['id'] and result['state'] == 'result_ready'
    elif outcome == 'quota':
        from services.image_task_service import _public_task
        assert _public_task(saved)['failure_reason'] == 'image_generation_quota_exhausted'
    else:
        from api.task_results import _status
        assert _status('image', saved) == 'unknown'
    recover_stopped_original(service)
    assert service.images.resume_poll.call_count == 1
    service.clock.now += service.RECHECK_SECONDS + 1
    # Restart/background scanning never authorizes another stopped read.
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted.process_one()
    assert service.images.resume_poll.call_count == 1
    recover_stopped_original(restarted)
    assert service.images.resume_poll.call_count == (2 if outcome == 'transport_failure' else 1)
    service.text.admission.wake.assert_not_called()
    service.images.generation_handler.assert_not_called()
    service.images.edit_handler.assert_not_called()


@pytest.mark.parametrize('changes', [
    {'_recovery_paused':True}, {'_recovery_suppressed':True}, {'_send_hold':True},
    {'_executing':True}, {'_claim_id':'active', '_claim_until':3100},
    {'recovery_claim_id':'active', 'recovery_lease_until':3100},
    {'_recovery_claim_id':'active', '_recovery_claim_until':3100},
    {'recovery_claim_id':'missing-expiry'}, {'_claim_until':float('nan')},
    {'_attempt_finished_at':2500},
])
def test_stopped_original_respects_protection_and_live_leases(stopped_original_image, changes):
    service, original = stopped_original_image
    service.images._update_task('admin:stopped-original', **changes)
    service.images.resume_poll = Mock()
    recover_stopped_original(service)
    service.images.resume_poll.assert_not_called()
    service.text.admission.wake.assert_not_called()
    saved = stopped_image_row(service)
    for field, value in changes.items():
        if isinstance(value, float) and value != value:
            assert saved[field] != saved[field]
        else:
            assert saved[field] == value


def test_expired_original_read_lease_does_not_block_explicit_recheck(stopped_original_image):
    service, _ = stopped_original_image
    service.images._update_task('admin:stopped-original', _claim_id='expired', _claim_until=2999)
    service.images.resume_poll = Mock()
    recover_stopped_original(service)
    service.images.resume_poll.assert_called_once()


@pytest.mark.parametrize('reason', ['COMPLETION_ORIGINAL_ONLY', 'COMPLETION_WORK_NOT_ACTIVE', 'COMPLETION_ATTEMPT_EXHAUSTED'])
def test_other_stopped_reasons_are_not_reopened(stopped_original_image, reason):
    service, original = stopped_original_image
    service.images._update_task('admin:stopped-original', _completion={**original['_completion'], 'reason':reason})
    service.images.resume_poll = Mock()
    recover_stopped_original(service)
    service.images.resume_poll.assert_not_called()


def test_stopped_original_uses_real_reader_and_persists_typed_quota(stopped_original_image, monkeypatch):
    from test.test_image_task_service import image_quota_failure_document, wait_for_task
    from api import task_results
    service, original = stopped_original_image
    service.clock.now = time.time()
    # The actual image recovery thread/SQLite path runs; only upstream/account I/O is fake.
    service.images.admission = None
    reads = []
    class Backend:
        def __init__(self, **kwargs): pass
        def _get_conversation(self, conversation_id):
            reads.append(conversation_id)
            return image_quota_failure_document()
        def close(self): pass
    monkeypatch.setattr('services.account_service.account_service.get_bound_account_identity', lambda *_: 'account-legacy')
    monkeypatch.setattr('services.account_service.account_service.get_bound_text_access_token', lambda *a, **kw: 'fixture')
    monkeypatch.setattr('services.account_service.account_service.conversation_binding_lock', lambda *a: nullcontext())
    monkeypatch.setattr('services.openai_backend_api.OpenAIBackendAPI', Backend)
    monkeypatch.setattr(task_results, 'image_task_service', service.images)
    monkeypatch.setattr(task_results, 'require_identity', lambda *a, **kw: {'id':'admin','role':'admin'})
    monkeypatch.setattr(task_results, 'require_image_policy', lambda *a, **kw: None)
    result_app = FastAPI()
    result_app.include_router(task_results.create_router())
    client = TestClient(result_app)
    before = client.get('/api/task-results/image/stopped-original')
    assert before.status_code == 200 and before.json()['status'] == 'unknown'
    assert reads == []
    recover_stopped_original(service)
    task = wait_for_task(service.images, {'id':'admin'}, original['id'], 'error')
    assert reads == ['conversation-legacy']
    assert task['error_code'] == 'NO_IMAGE_GENERATED'
    after = client.get('/api/task-results/image/stopped-original')
    assert after.status_code == 200
    assert after.json()['status'] == 'failed'
    assert after.json()['receipt']['failure_reason'] == 'image_generation_quota_exhausted'
    recover_stopped_original(service)
    assert reads == ['conversation-legacy']
    service.text.admission.wake.assert_not_called()
    service.images.generation_handler.assert_not_called()
    service.images.edit_handler.assert_not_called()


@pytest.mark.parametrize('barrier', ['pause_race', 'live_claim_race', 'retry_after'])
def test_original_reader_checks_barriers_at_its_atomic_claim(stopped_original_image, monkeypatch, barrier):
    service, _ = stopped_original_image
    service.clock.now = time.time()
    service.images.admission = None
    real_resume = service.images.resume_poll
    starts = Mock(side_effect=AssertionError('must not start recovery thread'))
    monkeypatch.setattr('services.image_task_service.threading.Thread', starts)
    def guarded_resume(*args, **kwargs):
        if barrier == 'pause_race': changes = {'_recovery_paused':True}
        elif barrier == 'live_claim_race': changes = {'_claim_id':'other-read', '_claim_until':time.time()+60}
        else: changes = {'recovery_error_code':'RECOVERY_RATE_LIMITED',
                         'recovery_retry_after_seconds':60, 'next_poll_at':time.time()+60}
        service.images._update_task('admin:stopped-original', **changes)
        return real_resume(*args, **kwargs)
    service.images.resume_poll = guarded_resume
    recover_stopped_original(service)
    starts.assert_not_called()
    service.text.admission.wake.assert_not_called()
    assert not stopped_image_row(service)['_completion'].get('replacement_id')


def test_concurrent_explicit_original_commands_share_existing_read_budget(stopped_original_image):
    service, _ = stopped_original_image
    read_started, release_read = threading.Event(), threading.Event()
    def held_original_read(*args, **kwargs):
        read_started.set()
        assert release_read.wait(10)
    service.images.resume_poll = Mock(side_effect=held_original_read)
    with ThreadPoolExecutor(max_workers=6) as workers:
        first = workers.submit(recover_stopped_original, service)
        try:
            assert read_started.wait(10)
            # Other callers can observe the leased read before its final transaction.
            results = list(workers.map(lambda _: recover_stopped_original(service), range(11)))
            assert all(result['state'] == 'checking_original' for result in results)
            assert all(result['max_extra_requests'] == 0 and not result.get('replacement_id')
                       for result in results)
        finally:
            release_read.set()
        assert first.result()['state'] == 'needs_attention'
    assert service.images.resume_poll.call_count == 1
    saved = stopped_image_row(service)
    assert saved['_completion']['state'] == 'needs_attention'
    assert saved['_completion']['next_at'] == service.clock() + service.RECHECK_SECONDS
    assert saved['_completion']['max_extra_requests'] == 0
    assert not saved['_completion'].get('replacement_id')
    service.text.admission.wake.assert_not_called()


@pytest.mark.parametrize('field,value', [('_image_thread', {}), ('bound_retry', False), ('same_request_retry', None)])
def test_other_original_shapes_are_not_reopened(stopped_original_image, field, value):
    service, original = stopped_original_image
    if field == '_image_thread':
        changes = {field:value}
    else:
        state = {**original['_completion'], field:value}
        if value is None:
            state.pop(field)
        changes = {'_completion':state}
    service.images._update_task('admin:stopped-original', **changes)
    service.images.resume_poll = Mock()
    recover_stopped_original(service)
    service.images.resume_poll.assert_not_called()


def test_async_original_transport_failure_does_not_restart_from_background(stopped_original_image, monkeypatch):
    from test.test_image_task_service import wait_for_task
    service, original = stopped_original_image
    service.clock.now = time.time()
    service.images.admission = None
    entered, release = threading.Event(), threading.Event()
    reads = []
    class Backend:
        def __init__(self, **kwargs): pass
        def _get_conversation(self, conversation_id):
            reads.append(conversation_id)
            entered.set()
            assert release.wait(2), 'test must release the original reader'
            raise RuntimeError('fixture transport failure')
        def close(self): pass
    monkeypatch.setattr('services.account_service.account_service.get_bound_account_identity', lambda *_: 'account-legacy')
    monkeypatch.setattr('services.account_service.account_service.get_bound_text_access_token', lambda *a, **kw: 'fixture')
    monkeypatch.setattr('services.account_service.account_service.conversation_binding_lock', lambda *a: nullcontext())
    monkeypatch.setattr('services.openai_backend_api.OpenAIBackendAPI', Backend)
    try:
        result = recover_stopped_original(service)
        assert entered.wait(2)
        assert result['state'] == 'checking_original'
        assert stopped_image_row(service)['status'] == 'running'
    finally:
        release.set()
    wait_for_task(service.images, {'id':'admin'}, original['id'], 'error')
    assert stopped_image_row(service)['_completion']['state'] == 'checking_original'
    service.clock.now += service.RECHECK_SECONDS + 1
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=service.clock)
    restarted.process_one()
    assert reads == ['conversation-legacy']
    saved = stopped_image_row(service)
    assert saved['upstream_outcome'] == 'unknown'
    assert saved['_completion']['state'] == 'needs_attention'
    service.clock.now += service.INVESTIGATION_SECONDS + 1
    restarted.process_one()
    assert reads == ['conversation-legacy']
    assert not saved['_completion'].get('replacement_id')
    service.text.admission.wake.assert_not_called()
    service.images.generation_handler.assert_not_called()
    service.images.edit_handler.assert_not_called()


# A previously accepted listing stays on the same physical image request.
def setup_held_image_failure(runtime):
    clock, _, store, admission, text, images = runtime
    images.submit_generation({'id':'admin','role':'admin','_trusted_source':'internal:listing'},
        client_task_id='original',prompt='synthetic',model='gpt-image-2',size=None,
        client_conversation_id='image-original',product_work={'product_ref':'product-work-v1:'+('a'*64),'step_ref':'direct-listing.content.image:00000000-0000-4000-8000-000000000004'})
    with store.transaction() as db:
        row=store.read_receipt(db,'image','admin','original')
        body=store.load_input(row['_input_ref'])
        payload=body['payload']
        fields={'provider_binding_id':'binding-0','provider_account_identity':'account-0',
                'client_conversation_id':'image-original','conversation_id':'conversation-original',
                'parent_message_id':'saved-prior-parent'}
        payload.update(fields,retain_conversation=True)
        row.update(fields,request_message_id='request-message',_input_ref=store.save_input(body),
            request_hash=held_image_hash(body['mode'],payload),status='error',error_code='RESULT_UNRECOVERABLE',
            upstream_outcome='not_submitted',_submission_started=False,upstream_submission_started=False,
            upstream_unfinished=False,recovery_retryable=True,recovery_requires_new_conversation=False,
            _claim_id='expired-claim',_claim_until=clock.now-1,_executing=False,_turn_reserved=False,
            last_recovery_failure={'type':'ImageGenerationError','phase':'upload_image_reference','status_code':502,'at':clock.now-2},
            _execution_timeline=[{'stage':'accepted','at':clock.now-10},
                {'stage':'execution_claimed','at':clock.now-5},
                {'stage':'task_finished','task_status':'failed','image_count':0,'at':clock.now-2}])
        row.pop('_automatic_generation_recovery',None)
        p=store.runtime(db,row['_product_work_key'])
        prior={'request_id':'previous','_product_work_key':p['key'], '_source':'internal:listing',
               '_product_work':{'product_ref':'product-work-v1:'+('a'*64),'step_ref':'copy'},'status':'succeeded',
               'upstream_outcome':'completed','upstream_unfinished':False,'_submission_started':True,
               'content':'synthetic saved answer', **fields}
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('admin','previous','synthetic',json.dumps(prior)))
        p['members'].insert(0,{'kind':'text','owner':'admin','request_id':'previous','step_ref':'copy'})
        p.update(state='active',slot_held=True,admission_control={'state':'active','version':0,'slot_held':True},
            active_session={'request_id':'previous','product_version':1,'session_epoch':0,
                **{k:fields[k] for k in ('provider_binding_id','provider_account_identity','client_conversation_id')}})
        store.set_runtime(db,p['key'],p)
        store.write_receipt(db,'image','admin','original',row)
    svc=GenerationCompletionService(text,images,WorkLifecycleService(text,images,clock=clock),clock=clock)
    admission.generation_completion=svc
    return svc


def test_retained_legacy_same_id_one_attempt_and_restart(runtime):
    svc=setup_held_image_failure(runtime); before=held_image_receipt(runtime,'image','admin','original')
    svc.process_one()
    after=held_image_receipt(runtime,'image','admin','original')
    assert after['status']=='queued' and after['_input_ref']==before['_input_ref']
    assert after['request_hash']==before['request_hash'] and after['conversation_id']==before['conversation_id']
    assert after['_completion']['bound_retry'] is True and after['_completion']['same_request_retry'] is True
    assert after['_completion']['max_extra_requests']==0 and 'replacement_id' not in after['_completion']
    assert sum(e['stage']=='not_submitted_retry_queued' for e in after['_execution_timeline'])==1
    svc.process_one(); later=held_image_receipt(runtime,'image','admin','original')
    assert later['status']=='queued' and later['_input_ref']==after['_input_ref']
    assert sum(e['stage']=='not_submitted_retry_queued' for e in later['_execution_timeline'])==1


def test_second_unsent_failure_does_not_auto_retry_again(runtime):
    svc=setup_held_image_failure(runtime); svc.process_one()
    _,_,store,_,_,_=runtime
    with store.transaction() as db:
        r=store.read_receipt(db,'image','admin','original')
        r.update(status='error',error_code='RESULT_UNRECOVERABLE',_claim_id='second-expired',
                 _claim_until=runtime[0].now-1,_executing=False,_turn_reserved=False,
                 upstream_outcome='not_submitted',_submission_started=False,
                 upstream_submission_started=False,upstream_unfinished=False)
        store.write_receipt(db,'image','admin','original',r)
    runtime[0].now+=31
    svc.process_one(); after=held_image_receipt(runtime,'image','admin','original')
    assert after['status']=='error' and after['_completion']['state']=='needs_attention'
    assert sum(e['stage']=='not_submitted_retry_queued' for e in after['_execution_timeline'])==1
    svc.process_one(); assert held_image_receipt(runtime,'image','admin','original')==after

@pytest.mark.parametrize('mutate',[
    'retain_true','retain_missing','manual_disabled','paused','suppressed','manual_version','hold','hold_version',
    'live_claim','executing','sent','send_sequence','output','child','wrong_account','wrong_conversation',
    'wrong_parent_message','other_tail','parent_paused','slot_lost','malformed_active_session','bad_hash','missing_input',
    'old_completion','finished','attempt_reason','thread_handoff','program','unknown','no_retry',
    'prior_same_id_retry','wrong_prior_conversation','prior_unsaved',
    'wrong_parent_version','wrong_active_member','wrong_requested_account','malformed_control_version',
    'prior_live','prior_unknown','prior_missing','upstream_call','forward','image_thread',
    'other_program','quota_pending','retired_pending','not_502','wrong_phase',
])
def test_no_automatic_retry_for_uncertain_or_manually_controlled_rows(runtime, mutate):
    svc=setup_held_image_failure(runtime); _,_,store,_,_,_=runtime
    with store.transaction() as db:
        r=store.read_receipt(db,'image','admin','original'); p=store.runtime(db,r['_product_work_key'])
        if mutate=='retain_true': r['retain_receipt']=True
        elif mutate=='retain_missing': r.pop('retain_receipt',None)
        elif mutate=='manual_disabled': r['_automatic_generation_recovery']=False
        elif mutate=='paused': r['_recovery_paused']=True
        elif mutate=='suppressed': r['_recovery_suppressed']=True
        elif mutate=='manual_version': r['_recovery_control_version']=1
        elif mutate=='hold': r['_send_hold']=True
        elif mutate=='hold_version': r['_send_hold_version']=1
        elif mutate=='live_claim': r['_claim_until']=runtime[0].now+30
        elif mutate=='executing': r['_executing']=True
        elif mutate=='sent': r['_execution_timeline'].insert(1,{'stage':'send_call_started','at':runtime[0].now-3})
        elif mutate=='send_sequence': r['_send_sequence']=1
        elif mutate=='output': r['_pending_image_output']={'x':True}
        elif mutate=='child': r['_completion_of']='other'
        elif mutate=='wrong_account': p['active_session']['provider_account_identity']='other'
        elif mutate=='wrong_conversation': r['conversation_id']='other'
        elif mutate=='wrong_parent_message': r['parent_message_id']='other'
        elif mutate=='other_tail': p['members'].append({**p['members'][-1],'request_id':'other'})
        elif mutate=='parent_paused': p['admission_control']['state']='paused'
        elif mutate=='slot_lost': p['admission_control']['slot_held']=False
        elif mutate=='malformed_active_session': p['active_session']='bad'
        elif mutate=='bad_hash': r['request_hash']='wrong'
        elif mutate=='missing_input': r['_input_ref']='missing.json'
        elif mutate=='old_completion': r['_completion']={'state':'needs_attention','allow_unconfirmed_retry':False,'next_at':None}
        elif mutate=='finished': r['_attempt_finished_at']=runtime[0].now-1
        elif mutate=='attempt_reason': r['_attempt_reason']='COMPLETION_ORIGINAL_ONLY'
        elif mutate=='thread_handoff': r['_retired_image_handoff']={'original_id':'other'}
        elif mutate=='program': r['_listing_program']='other'
        elif mutate=='unknown': r['upstream_outcome']='unknown'
        elif mutate=='no_retry': r['recovery_retryable']=False
        elif mutate=='wrong_parent_version': p['active_session']['product_version']=2
        elif mutate=='wrong_active_member': p['active_session']['request_id']='other'
        elif mutate=='wrong_requested_account': r['_requested_account_identity']='other'
        elif mutate=='malformed_control_version': r['_recovery_control_version']=False
        elif mutate=='upstream_call': r['_upstream_call_count']=1
        elif mutate=='forward': r['_forward_protocol']='other'
        elif mutate=='image_thread': r['_image_thread']={'id':'other'}
        elif mutate=='other_program': p['_listing_program']='other'
        elif mutate=='quota_pending': p['_quota_pending']='other'
        elif mutate=='retired_pending': p['_retired_image_pending']='other'
        elif mutate=='not_502': r['last_recovery_failure']['status_code']=503
        elif mutate=='wrong_phase': r['last_recovery_failure']['phase']='stream_image_generation'
        elif mutate=='prior_same_id_retry': r['_execution_timeline'].insert(1,{'stage':'not_submitted_retry_queued'})
        elif mutate in ('wrong_prior_conversation','prior_unsaved','prior_live','prior_unknown','prior_missing'):
            prior=store.read_receipt(db,'text','admin','previous')
            if mutate=='wrong_prior_conversation': prior['conversation_id']='other'
            elif mutate=='prior_unsaved': prior['status']='unknown'
            elif mutate=='prior_live': prior['_executing']=True
            elif mutate=='prior_unknown': prior['upstream_outcome']='unknown'
            if mutate=='prior_missing': db.execute("DELETE FROM requests WHERE owner='admin' AND id='previous'")
            else: store.write_receipt(db,'text','admin','previous',prior)
        store.set_runtime(db,p['key'],p); store.write_receipt(db,'image','admin','original',r)
    before=held_image_receipt(runtime,'image','admin','original')
    svc.process_one()
    assert held_image_receipt(runtime,'image','admin','original')==before


@pytest.mark.parametrize('phase',['chat_requirements','prepare_conversation','upload_image_reference'])
def test_each_of_three_proved_502_pre_send_phases_is_supported(runtime,phase):
    svc=setup_held_image_failure(runtime); _,_,store,_,_,_=runtime
    with store.transaction() as db:
        row=store.read_receipt(db,'image','admin','original')
        row['last_recovery_failure']['phase']=phase
        store.write_receipt(db,'image','admin','original',row)
    svc.process_one()
    assert held_image_receipt(runtime,'image','admin','original')['status']=='queued'


def test_stopped_admission_never_starts_legacy_retry(runtime):
    svc=setup_held_image_failure(runtime); before=held_image_receipt(runtime,'image','admin','original')
    runtime[3]._stop.set(); svc.process_one()
    assert held_image_receipt(runtime,'image','admin','original')==before


def setup_prior_image_chain(runtime):
    service=setup_held_image_failure(runtime); _,_,store,_,_,_=runtime
    base='direct-listing:00000000-0000-4000-8000-000000000001:123:'+('a'*32)
    rid=base+':retry:2'; oldstep='direct-listing.content.image:00000000-0000-4000-8000-000000000002'
    newstep='direct-listing.content.image:00000000-0000-4000-8000-000000000003'
    with store.transaction() as db:
        row=store.read_receipt(db,'image','admin','original'); parent=store.runtime(db,row['_product_work_key'])
        prior=store.read_receipt(db,'text','admin','previous');prior['_sequence']=10
        store.write_receipt(db,'text','admin','previous',prior)
        body=store.load_input(row['_input_ref']);body['payload']['_product_work']['step_ref']=newstep
        row.update(id=rid,_sequence=12,binding_status='bound',_product_work=body['payload']['_product_work'],
                   _input_ref=store.save_input(body),request_hash=held_image_hash(body['mode'],body['payload']))
        old=copy.deepcopy(row); old['id']=base; old['_sequence']=11
        oldbody=copy.deepcopy(body);oldbody['payload']['_product_work']['step_ref']=oldstep
        old['_product_work']=oldbody['payload']['_product_work'];old['_input_ref']=store.save_input(oldbody)
        old['request_hash']=held_image_hash(oldbody['mode'],oldbody['payload'])
        parent['members'][-1]={'kind':'image','owner':'admin','request_id':rid,'step_ref':newstep}
        parent['members'].insert(-1,{'kind':'image','owner':'admin','request_id':base,'step_ref':oldstep})
        store.set_runtime(db,parent['key'],parent)
        store.write_receipt(db,'image','admin',base,old)
        store.write_receipt(db,'image','admin',rid,row)
        db.execute('DELETE FROM image_requests WHERE task_key=?',('admin:original',))
    return service,base,rid


@pytest.mark.parametrize('change', [
    'none', 'two_reviews', 'earlier_review_mismatch', 'review_unknown', 'review_of_other_image',
    'wrong_review_step', 'prior_result_missing',
    'prior_image_active', 'prior_number_gap', 'different_edit', 'edit_sent', 'edit_live', 'changed_account', 'paused',
])
def test_legacy_image_ordinals_continue_across_a_saved_review(runtime, change):
    service, base, second = setup_prior_image_chain(runtime)
    clock, _, store, admission, _, _ = runtime
    third, fourth = base + ':retry:3', base + ':retry:4'
    with store.transaction() as db:
        first = store.read_receipt(db, 'image', 'admin', base)
        generated = store.read_receipt(db, 'image', 'admin', second)
        parent = store.runtime(db, first['_product_work_key'])
        review = store.read_receipt(db, 'text', 'admin', 'previous')
        review_step = 'direct-listing.content.main-image-review:previous'
        review['_product_work']['step_ref'] = review_step
        review.update(_sequence=13, request_parent_message_id='generated', _submission_parent_message_id='generated')
        first.update(parent_message_id='before-image')
        generated.update(status='success', upstream_outcome='generated', _submission_started=True,
                         upstream_submission_started=True, error_code=None, parent_message_id='generated',
                         data=['saved'], result_file_ids=['file'], _claim_until=clock.now-1)
        first['last_recovery_failure'] = dict(type='ImageGenerationError', phase='prepare_conversation', status_code=502)
        edits = []
        for index, image_id in enumerate((third, fourth), 3):
            item = copy.deepcopy(first)
            body = store.load_input(item['_input_ref'])
            step = 'direct-listing.content.image:00000000-0000-4000-8000-00000000001' + str(index)
            body['payload']['_product_work']['step_ref'] = step
            if change == 'different_edit' and index == 3:
                body['payload']['prompt'] = 'unrelated input'
            item.update(id=image_id, _sequence=11+index, parent_message_id=review['parent_message_id'],
                        request_message_id='edit-'+str(index), _product_work=body['payload']['_product_work'],
                        _input_ref=store.save_input(body), request_hash=held_image_hash(body['mode'], body['payload']))
            edits.append(item)
        parent['members'] = parent['members'][1:] + [
            dict(kind='text', owner='admin', request_id='previous', step_ref=review_step),
            *(dict(kind='image', owner='admin', request_id=i['id'], step_ref=i['_product_work']['step_ref'])
              for i in edits)]
        parent.pop('active_session', None)
        if change in ('two_reviews', 'earlier_review_mismatch'):
            first.update(status='success', upstream_outcome='generated', _sequence=10,
                         _submission_started=True, upstream_submission_started=True, error_code=None,
                         parent_message_id='first-result', data=['first'], result_file_ids=['first-file'])
            early = copy.deepcopy(review)
            early.update(request_id='review-one', _sequence=11, parent_message_id='first-decision',
                         request_parent_message_id='first-result', _submission_parent_message_id='first-result')
            if change == 'earlier_review_mismatch':
                early['request_parent_message_id'] = 'another-image'
            step = 'direct-listing.content.main-image-review:review-one'
            early['_product_work']['step_ref'] = step
            parent['members'].insert(1, dict(kind='text', owner='admin', request_id='review-one', step_ref=step))
            db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('admin', 'review-one', 'synthetic', json.dumps(early)))
        if change == 'review_unknown':
            review['status'] = 'unknown'
        elif change == 'review_of_other_image':
            review['_submission_parent_message_id'] = 'unrelated'
        elif change == 'wrong_review_step':
            parent['members'][2]['step_ref'] = review['_product_work']['step_ref'] = 'copy'
        elif change == 'prior_result_missing':
            generated.pop('data')
        elif change == 'prior_image_active':
            generated['_executing'] = True
        elif change == 'prior_number_gap':
            parent['members'].pop(0)
        elif change == 'edit_sent':
            edits[0]['_submission_started'] = True
        elif change == 'edit_live':
            edits[0]['_claim_until'] = clock.now + 60
        elif change == 'changed_account':
            generated['provider_account_identity'] = 'other'
        elif change == 'paused':
            parent['admission_control']['state'] = 'paused'
        store.set_runtime(db, parent['key'], parent)
        store.write_receipt(db, 'text', 'admin', 'previous', review)
        for item in (first, generated, *edits):
            store.write_receipt(db, 'image', 'admin', item['id'], item)
    old = [held_image_receipt(runtime, 'image', 'admin', image_id) for image_id in (base, second, third)]
    current = held_image_receipt(runtime, 'image', 'admin', fourth)
    service.process_one()
    result = held_image_receipt(runtime, 'image', 'admin', fourth)
    assert [held_image_receipt(runtime, 'image', 'admin', image_id) for image_id in (base, second, third)] == old
    if change not in ('none', 'two_reviews'):
        assert result == current
        return
    assert result['status'] == 'queued' and result['_completion']['same_request_retry'] is True
    assert result['_input_ref'] == current['_input_ref'] and result['request_hash'] == current['request_hash']
    claim = admission.claim_next()
    assert claim and claim.request_id == fourth
    claim.before_send_with_marker()
    after = held_image_receipt(runtime, 'image', 'admin', fourth)
    assert sum(e['stage'] == 'send_call_started' for e in after['_execution_timeline']) == 1
    with store.connect() as db:
        assert not store.read_receipt(db, 'image', 'admin', base+':retry:5')


def test_prior_unsent_image_exact_frozen_chain_retries_original_id(runtime):
    svc,base,rid=setup_prior_image_chain(runtime)
    old=held_image_receipt(runtime,'image','admin',base)
    svc.process_one()
    after=held_image_receipt(runtime,'image','admin',rid)
    assert after['status']=='queued' and after['_completion']['bound_retry'] is True
    assert after['_completion']['same_request_retry'] is True and after['id']==rid
    assert held_image_receipt(runtime,'image','admin',base)==old


@pytest.mark.parametrize('change',['prior_sent','prior_live','prior_output','prior_hash','prior_cursor',
    'prior_different_input','prior_wrong_sequence','prior_missing','current_wrong_suffix','prior_retry_marker'])
def test_prior_image_conflict_does_not_auto_retry(runtime,change):
    svc,base,rid=setup_prior_image_chain(runtime); clock,_,store,_,_,_=runtime
    with store.transaction() as db:
        old=store.read_receipt(db,'image','admin',base)
        if change=='prior_sent': old['_submission_started']=True
        elif change=='prior_live': old['_claim_until']=clock.now+60
        elif change=='prior_output': old['result_file_ids']=['output']
        elif change=='prior_hash': old['request_hash']='wrong'
        elif change=='prior_cursor': old['conversation_id']='other'
        elif change=='prior_wrong_sequence': old['_sequence']=20
        elif change=='prior_retry_marker': old['_completion']={'state':'checking_original'}
        elif change=='prior_different_input':
            body=store.load_input(old['_input_ref']);body['payload']['prompt']='different'
            old['_input_ref']=store.save_input(body);old['request_hash']=held_image_hash(body['mode'],body['payload'])
        elif change=='current_wrong_suffix':
            parent=store.runtime(db,old['_product_work_key']);parent['members'][-2]['request_id']='unrelated'
            store.set_runtime(db,parent['key'],parent)
        if change=='prior_missing': db.execute('DELETE FROM image_requests WHERE task_key=?',('admin:'+base,))
        else: store.write_receipt(db,'image','admin',base,old)
    before=held_image_receipt(runtime,'image','admin',rid);svc.process_one()
    assert held_image_receipt(runtime,'image','admin',rid)==before


def test_auto_original_claim_passes_existing_before_send(runtime):
    svc=setup_held_image_failure(runtime);svc.process_one()
    assert held_image_receipt(runtime,'image','admin','original')['status']=='queued'
    claim=runtime[3].claim_next()
    assert claim and claim.request_id=='original', {k:v for k,v in held_image_receipt(runtime,'image','admin','original').items() if k in ('status','error_code','waiting','_attempt_reason','_completion','_claim_until','_turn_reserved')}
    claim.before_send()
    assert held_image_receipt(runtime,'image','admin','original')['_submission_started'] is True


def test_auto_prior_image_original_claim_passes_existing_before_send(runtime):
    svc,base,rid=setup_prior_image_chain(runtime);svc.process_one()
    claim=runtime[3].claim_next()
    assert claim and claim.request_id==rid
    claim.before_send()
    assert held_image_receipt(runtime,'image','admin',rid)['_submission_started'] is True


def test_truncated_history_with_legacy_no_send_proof_resumes_once(runtime):
    svc=setup_held_image_failure(runtime); clock,_,store,_,_,_=runtime
    with store.transaction() as db:
        row=store.read_receipt(db,'image','admin','original')
        row['_execution_timeline']=[{'stage':'execution_claimed','at':clock.now-100+i} for i in range(31)] + [
            {'stage':'task_finished','task_status':'failed','image_count':0,'at':clock.now-2}]
        store.write_receipt(db,'image','admin','original',row)
    svc.process_one(); after=held_image_receipt(runtime,'image','admin','original')
    assert after['status']=='queued' and after['_completion']['same_request_retry'] is True
    assert sum(e['stage']=='not_submitted_retry_queued' for e in after['_execution_timeline'])==1


@pytest.mark.parametrize('first',['automatic','named','simultaneous'])
def test_auto_and_existing_bound_retry_never_allocate_or_send_twice(runtime,first):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    svc=setup_held_image_failure(runtime); _,_,store,admission,_,_=runtime
    def auto(): svc.process_one()
    def named(): return svc.start('image',{'id':'admin','role':'admin'},'original',trusted_bound_retry=True)
    if first=='automatic': auto(); named()
    elif first=='named': named(); auto()
    else:
        barrier=Barrier(2)
        def run(fn): barrier.wait(); return fn()
        with ThreadPoolExecutor(max_workers=2) as pool:
            left=pool.submit(run,auto); right=pool.submit(run,named)
            left.result();right.result()
    after=held_image_receipt(runtime,'image','admin','original')
    assert after['status']=='queued' and after['_completion']['same_request_retry'] is True
    assert sum(e['stage']=='not_submitted_retry_queued' for e in after['_execution_timeline'])==1
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM image_requests').fetchone()[0]==1
    claim=admission.claim_next(); assert claim and claim.request_id=='original'
    assert admission.claim_next() is None
    claim.before_send()
    observed=held_image_receipt(runtime,'image','admin','original')
    assert observed['_submission_started'] is True
    assert sum(e['stage']=='not_submitted_retry_queued' for e in observed['_execution_timeline'])==1


@pytest.mark.parametrize('previous_image',[False,True])
def test_auto_resume_and_concurrent_original_observation_send_once(runtime, monkeypatch, previous_image):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api import task_results
    if previous_image:
        svc,base,rid=setup_prior_image_chain(runtime)
        original_prior=held_image_receipt(runtime,'image','admin',base)
    else:
        svc=setup_held_image_failure(runtime); rid='original'
    _,_,store,admission,_,images=runtime
    monkeypatch.setattr(task_results,'image_task_service',images)
    monkeypatch.setattr(task_results,'require_identity',lambda *a,**k:{'id':'admin','role':'admin'})
    monkeypatch.setattr(task_results,'require_image_policy',lambda *a,**k:None)
    monkeypatch.setattr(task_results,'is_external',lambda *a,**k:False)
    app=FastAPI();app.include_router(task_results.create_router());client=TestClient(app)
    barrier=Barrier(2)
    def background(): barrier.wait(); svc.process_one()
    def observer():
        barrier.wait()
        return [client.get('/api/task-results/image/'+rid) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=2) as threads:
        a=threads.submit(background); b=threads.submit(observer)
        a.result(); assert all(result.status_code==200 for result in b.result())
    sends=[]
    def handler(ctx,body):
        ctx.before_send_with_marker()
        sends.append(ctx.request_id)
        admission.update_claim(ctx,status='success',upstream_submission_started=True,
            upstream_outcome='generated',upstream_unfinished=False,data=[{'b64_json':'eA=='}],
            result_file_ids=['synthetic'],parent_message_id='image-answer',_executing=False,_turn_reserved=False)
    admission.register('image',handler)
    claim=admission.claim_next(); assert claim and claim.request_id==rid
    admission.execute(claim)
    svc.process_one()
    assert sends==[rid] and admission.claim_next() is None
    saved=held_image_receipt(runtime,'image','admin',rid)
    assert saved['status']=='success' and saved['_completion']['selected_id']==rid
    if previous_image: assert held_image_receipt(runtime,'image','admin',base)==original_prior
    assert sum(e['stage']=='send_call_started' for e in saved['_execution_timeline'])==1
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM image_requests').fetchone()[0]==(2 if previous_image else 1)


def test_auto_retry_does_not_switch_when_original_account_unavailable(runtime):
    svc=setup_held_image_failure(runtime); _,accounts,_,admission,_,_=runtime
    assert accounts.delete_accounts(['fixture-token-0'])['removed']==1
    svc.process_one()
    after=held_image_receipt(runtime,'image','admin','original')
    assert after['status']=='queued' and after['provider_account_identity']=='account-0'
    assert admission.claim_next() is None
    still=held_image_receipt(runtime,'image','admin','original')
    assert still['_submission_started'] is False and still['provider_account_identity']=='account-0'


@pytest.mark.parametrize(('shape','phase'),[
    ('d8c7-text','upload_image_reference'),
    ('2671-text','chat_requirements'),
    ('2bf9-image-retry','prepare_conversation'),
])
def test_legacy_missing_active_session_still_proves_original_through_send_guard(runtime,shape,phase):
    if shape=='2bf9-image-retry':
        svc,base,rid=setup_prior_image_chain(runtime)
        previous=held_image_receipt(runtime,'image','admin',base)
    else:
        svc=setup_held_image_failure(runtime);rid='original'
    _,_,store,admission,_,_=runtime
    with store.transaction() as db:
        row=store.read_receipt(db,'image','admin',rid)
        row['last_recovery_failure']['phase']=phase
        # Original legacy receipt history was truncated, retaining a valid
        # original claimed/failed tail but no initial acceptance record.
        row['_execution_timeline']=[{'stage':'execution_claimed','at':runtime[0].now-100+i} for i in range(31)] + [
            {'stage':'task_finished','task_status':'failed','image_count':0,'at':runtime[0].now-2}]
        parent=store.runtime(db,row['_product_work_key']);parent.pop('active_session',None)
        store.set_runtime(db,parent['key'],parent);store.write_receipt(db,'image','admin',rid,row)
    svc.process_one()
    after=held_image_receipt(runtime,'image','admin',rid)
    assert after['status']=='queued' and after['_completion']['same_request_retry'] is True
    claim=admission.claim_next(); assert claim and claim.request_id==rid
    claim.before_send_with_marker()
    after=held_image_receipt(runtime,'image','admin',rid)
    assert after['_submission_started'] is True
    assert sum(e['stage']=='send_call_started' for e in after['_execution_timeline'])==1
    if shape=='2bf9-image-retry': assert held_image_receipt(runtime,'image','admin',base)==previous
