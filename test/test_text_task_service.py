import tempfile
import threading
import time
import unittest
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from services.conversation_binding_service import (
    ConversationBindingError,
    ConversationBindingService,
    RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD,
    RECOVERY_CONVERSATION_SCAN_FIELD,
    TextRecoveryReason,
    TURN_END_EVIDENCE_FIELD,
    _VERIFIED_SENDER_READ,
)
from services.text_task_service import TextTaskService, ContinuationExecutor
from services.request_context import AdmissionLost


class QueuedExecutor:
    def __init__(self):
        self.calls = []

    def submit(self, function, *args):
        self.calls.append((function, args))

    def run(self):
        function, args = self.calls.pop(0)
        function(*args)


class ManualClock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class TextTaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "tasks.sqlite3"
        self.queue = QueuedExecutor()
        self.body = {"client_request_id": "attempt-1", "client_conversation_id": "product-gallery",
                     "messages": [{"role": "user", "content": "private prompt and image bytes"}]}

    def test_recovered_success_fences_only_verifiably_expired_sent_claim(self):
        clock = ManualClock()
        service = TextTaskService(self.path, executor=self.queue, clock=clock)
        cases = [(999.0, "expired", True), (1000.0, "at-deadline", True),
                 (1001.0, "live", False), (None, "missing", False),
                 (float("inf"), "infinite", False), ("999", "text", False),
                 (999.0, {"malformed": True}, False)]
        for index, (until, old_claim, clear) in enumerate(cases):
            with self.subTest(claim=old_claim, until=until):
                rid = "recovery-" + str(index)
                service.submit("owner", {**self.body, "client_request_id": rid,
                                        "client_conversation_id": rid + "-session"})
                timeline = [{"stage": "send_call_started", "at": 990.0}]
                service._update("owner", rid, status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                    upstream_outcome="unknown", provider_binding_id="binding", provider_account_identity="account",
                    conversation_id="chat", _submission_started=True, _executing=True,
                    _claim_id=old_claim, _claim_until=until, _execution_timeline=timeline,
                    original_failure_phase="stream_read", recovery_claim_id=rid,
                    recovery_claimed_at=clock(), recovery_lease_until=clock() + 30)
                result = service._finish_recovery("owner", rid, rid,
                    {"content": "original answer", "conversation_id": "chat", "parent_message_id": "answer-id"})
                self.assertEqual(result["status"], "succeeded")
                with service.store.connect() as db:
                    stored = service.store.read_receipt(db, "text", "owner", rid)
                self.assertEqual(stored["_executing"], not clear)
                self.assertEqual(stored["_claim_id"], None if clear else old_claim)
                self.assertEqual(stored["_claim_until"], None if clear else until)
                self.assertIs(stored["_submission_started"], True)
                self.assertEqual(stored["_execution_timeline"], timeline)
                self.assertEqual(stored["provider_account_identity"], "account")
                self.assertEqual(stored["original_failure_phase"], "stream_read")
                self.assertTrue(stored["_input_ref"])
                self.assertIsNone(stored["recovery_claim_id"])
                self.assertIsNone(stored["recovery_claimed_at"])
                self.assertIsNone(stored["recovery_lease_until"])

    def test_late_terminal_recovery_preserves_saved_success_and_retires_matching_lease(self):
        clock = ManualClock()
        service = TextTaskService(self.path, executor=self.queue, clock=clock)
        late_results = (
            ("late-success", {"content": "late answer"}, {}),
            ("late-failure", {"status": "failed", "error_code": "UPSTREAM_OUTCOME_UNKNOWN"},
             {"error_code": "UPSTREAM_OUTCOME_UNKNOWN", "recovery_reason": "request_result_incomplete"}),
        )
        for request_id, recovered, kwargs in late_results:
            with self.subTest(result=request_id):
                service.submit("owner", {**self.body, "client_request_id": request_id,
                                         "client_conversation_id": request_id + "-session"})
                service._update(
                    "owner", request_id, status="succeeded", content="saved answer",
                    upstream_outcome="completed", original_failure_phase="stream_read",
                    recovery_claim_id="matching-claim", recovery_claimed_at=900.0,
                    recovery_lease_until=1030.0,
                )

                result = service._finish_recovery(
                    "owner", request_id, "matching-claim", recovered, **kwargs
                )

                self.assertEqual(result["status"], "succeeded")
                self.assertEqual(result["content"], "saved answer")
                with service.store.connect() as db:
                    stored = service.store.read_receipt(db, "text", "owner", request_id)
                self.assertEqual(stored["status"], "succeeded")
                self.assertEqual(stored["content"], "saved answer")
                self.assertEqual(stored["original_failure_phase"], "stream_read")
                self.assertIsNone(stored["recovery_claim_id"])
                self.assertIsNone(stored["recovery_claimed_at"])
                self.assertIsNone(stored["recovery_lease_until"])

    def test_late_terminal_recovery_does_not_clear_a_newer_lease(self):
        clock = ManualClock()
        service = TextTaskService(self.path, executor=self.queue, clock=clock)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="succeeded", content="saved answer",
            upstream_outcome="completed", recovery_claim_id="newer-claim",
            recovery_claimed_at=950.0, recovery_lease_until=1050.0,
        )

        result = service._finish_recovery(
            "owner", "attempt-1", "late-claim", {"content": "late answer"}
        )

        self.assertEqual(result["content"], "saved answer")
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertEqual(stored["status"], "succeeded")
        self.assertEqual(stored["content"], "saved answer")
        self.assertEqual(stored["recovery_claim_id"], "newer-claim")
        self.assertEqual(stored["recovery_claimed_at"], 950.0)
        self.assertEqual(stored["recovery_lease_until"], 1050.0)

    def test_read_retires_only_fully_proved_completed_recovery_lease(self):
        clock = ManualClock()
        recovery_reader = mock.Mock(side_effect=AssertionError("completed receipt must not reread upstream"))
        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=recovery_reader)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="succeeded", content="saved answer",
            upstream_outcome="completed", error_code=None, finished_at=900.0,
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="conversation", parent_message_id="parent",
            original_failure_phase="stream_read", _execution_timeline=[{"stage": "finished", "at": 900.0}],
            _executing=False, _turn_reserved=False, _claim_id="retired-send", _claim_until=999.0,
            recovery_claim_id="expired-original-read", recovery_claimed_at=900.0,
            recovery_lease_until=999.0, recovery_phase="read_text_request",
        )
        with service.store.connect() as db:
            before = service.store.read_receipt(db, "text", "owner", "attempt-1")

        result = service.read("owner", "attempt-1")

        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["content"], "saved answer")
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertIsNone(stored["recovery_claim_id"])
        self.assertIsNone(stored["recovery_claimed_at"])
        self.assertIsNone(stored["recovery_lease_until"])
        for key, value in before.items():
            if key not in {"recovery_claim_id", "recovery_claimed_at", "recovery_lease_until", "updated_at"}:
                self.assertEqual(stored.get(key), value, key)
        recovery_reader.assert_not_called()

    def test_read_does_not_retire_unproved_completed_recovery_lease(self):
        clock = ManualClock()
        recovery_reader = mock.Mock(side_effect=AssertionError("guarded receipt must not reread upstream"))
        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=recovery_reader)
        cases = (
            ("live", {"recovery_lease_until": 1001.0}),
            ("missing-claimed", {"recovery_claimed_at": None}),
            ("missing-lease", {"recovery_lease_until": None}),
            ("nan-claimed", {"recovery_claimed_at": float("nan")}),
            ("nan-lease", {"recovery_lease_until": float("nan")}),
            ("inverted", {"recovery_claimed_at": 999.0, "recovery_lease_until": 998.0}),
            ("empty-content", {"content": ""}),
            ("missing-finished", {"finished_at": None}),
            ("nan-finished", {"finished_at": float("nan")}),
            ("zero-finished", {"finished_at": 0.0}),
            ("future-finished", {"finished_at": 1001.0}),
            ("wrong-outcome", {"upstream_outcome": "unknown"}),
            ("error", {"error_code": "CONVERSATION_OUTCOME_UNKNOWN"}),
            ("unfinished", {"upstream_unfinished": True}),
            ("ambiguous-unfinished", {"upstream_unfinished": "unknown"}),
            ("recovery-error", {"recovery_error_code": "UPSTREAM_OUTCOME_UNKNOWN"}),
            ("recovery-reason", {"recovery_reason": "request_result_incomplete"}),
            ("unknown", {"status": "unknown", "upstream_outcome": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN"}),
            ("executing", {"_executing": True}),
            ("reserved", {"_turn_reserved": True}),
            ("live-send-claim", {"_claim_id": "active-send", "_claim_until": 1001.0}),
            ("paused", {"_recovery_paused": True}),
            ("suppressed", {"_recovery_suppressed": True}),
            ("completion", {"_completion": {"state": "checking_original"}}),
            ("completion-child", {"_completion_of": "parent"}),
            ("legacy-recovery", {"_recovery_claim_id": "legacy"}),
            ("legacy-recovery-deadline", {"_recovery_claim_until": 1001.0}),
            ("codex-route", {"_route": "codex"}),
            ("missing-route", {"_route": None}),
            ("other-phase", {"recovery_phase": "read_image_request"}),
            ("image-operation", {"_operation": "image"}),
            ("other-operation", {"_operation": "other"}),
            ("missing-operation", {"_operation": None}),
            ("forward-protocol", {"_forward_protocol": "responses"}),
            ("nested-forward", {"_forward": {"protocol": "responses"}}),
            ("image-recovery", {"_image_recovery": {"state": "pending"}}),
        )
        base = {
            "status": "succeeded", "content": "saved answer", "upstream_outcome": "completed",
            "error_code": None, "finished_at": 900.0, "_executing": False, "_turn_reserved": False,
            "recovery_claim_id": "expired-original-read", "recovery_claimed_at": 900.0,
            "recovery_lease_until": 999.0, "recovery_phase": "read_text_request",
        }
        for name, change in cases:
            with self.subTest(guard=name):
                request_id = "guard-" + name
                service.submit("owner", {**self.body, "client_request_id": request_id,
                                         "client_conversation_id": request_id + "-session"})
                with service.store.transaction() as db:
                    before = service.store.read_receipt(db, "text", "owner", request_id)
                    before.update({**base, **change})
                    db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?",
                               (json.dumps(before), "owner", request_id))

                service.read("owner", request_id)

                with service.store.connect() as db:
                    stored = service.store.read_receipt(db, "text", "owner", request_id)
                self.assertEqual(stored["recovery_claim_id"], before["recovery_claim_id"])
                for key in ("recovery_claimed_at", "recovery_lease_until"):
                    if isinstance(before[key], float) and math.isnan(before[key]):
                        self.assertTrue(math.isnan(stored[key]))
                    else:
                        self.assertEqual(stored[key], before[key])
        recovery_reader.assert_not_called()

    def test_recovery_heartbeat_renewed_before_read_keeps_lease(self):
        clock = ManualClock()
        service = TextTaskService(self.path, executor=self.queue, clock=clock)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="succeeded", content="saved answer",
            upstream_outcome="completed", finished_at=900.0, _executing=False, _turn_reserved=False,
            recovery_claim_id="active-original-read", recovery_claimed_at=900.0,
            recovery_lease_until=999.0, recovery_phase="read_text_request",
        )
        with service.store.connect() as db:
            receipt = service.store.read_receipt(db, "text", "owner", "attempt-1")
        service._update_recovery_claim(
            "owner", receipt, recovery_lease_until=1001.0,
        )

        service.read("owner", "attempt-1")

        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertEqual(stored["recovery_claim_id"], "active-original-read")
        self.assertEqual(stored["recovery_lease_until"], 1001.0)

    def test_retired_completed_recovery_claim_cannot_be_heartbeated_or_revived(self):
        clock = ManualClock()
        service = TextTaskService(self.path, executor=self.queue, clock=clock)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="succeeded", content="saved answer",
            upstream_outcome="completed", finished_at=900.0, _executing=False, _turn_reserved=False,
            recovery_claim_id="expired-original-read", recovery_claimed_at=900.0,
            recovery_lease_until=999.0, recovery_phase="read_text_request",
        )
        service.read("owner", "attempt-1")
        with service.store.connect() as db:
            retired = service.store.read_receipt(db, "text", "owner", "attempt-1")
        with self.assertRaises(AdmissionLost):
            service._update_recovery_claim("owner", {**retired, "recovery_claim_id": "expired-original-read"},
                                           recovery_lease_until=1100.0)
        late = service._finish_recovery("owner", "attempt-1", "expired-original-read", {"content": "late answer"})
        self.assertEqual(late["status"], "succeeded")
        self.assertEqual(late["content"], "saved answer")
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertIsNone(stored["recovery_claim_id"])
        self.assertIsNone(stored["recovery_lease_until"])
        self.assertEqual(stored["content"], "saved answer")

    def test_successful_queued_retry_clears_active_error_but_keeps_failure_history(self):
        runner = mock.Mock(return_value={"content": "recovered answer"})
        service = TextTaskService(self.path, runner, self.queue)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", waiting={"reason": "account_or_shared_pacing"},
            original_failure_phase="stream_open", original_exception_category="transport",
        )
        self.queue.run()
        receipt = service.read("owner", "attempt-1")
        self.assertEqual(receipt["status"], "succeeded")
        self.assertIsNone(receipt.get("error_code"))
        self.assertIsNone(receipt.get("waiting"))
        self.assertEqual(receipt["upstream_outcome"], "completed")
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertIsNone(stored.get("error_code"))
        self.assertEqual(stored["original_failure_phase"], "stream_open")
        self.assertEqual(stored["original_exception_category"], "transport")
        restarted = TextTaskService(self.path, runner, self.queue)
        self.assertEqual(restarted.submit("owner", self.body)["content"], "recovered answer")
        runner.assert_called_once()

    def test_legacy_success_read_does_not_publish_stale_error_or_rewrite_history(self):
        from services.public_chat_service import project_public_chat_receipt
        receipt = {"request_id": "legacy", "status": "succeeded", "content": "answer",
                   "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "upstream_outcome": "unknown",
                   "waiting": {"reason": "account_or_shared_pacing"},
                   "original_failure_phase": "stream_open"}
        projected = project_public_chat_receipt(TextTaskService._public(receipt))
        self.assertNotIn("error_code", projected)
        self.assertNotIn("waiting", projected)
        self.assertEqual(projected["recovery"]["upstream_outcome"], "completed")
        self.assertEqual(receipt["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
        self.assertEqual(receipt["original_failure_phase"], "stream_open")
        unknown = TextTaskService._public({**receipt, "status": "unknown"})
        self.assertEqual(unknown["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")

    def test_receipt_precedes_generation_and_completed_result_survives_restart(self):
        def runner(body, on_cursor):
            on_cursor({"provider_binding_id": "binding", "provider_account_identity": "account", "conversation_id": "chat"})
            observed = service.read("owner", "attempt-1")
            self.assertEqual(observed["status"], "running")
            self.assertEqual(observed["conversation_id"], "chat")
            return {"content": "answer", "conversation_id": "chat", "parent_message_id": "answer-id"}
        service = TextTaskService(self.path, runner, self.queue)
        self.assertEqual(service.submit("owner", self.body)["status"], "queued")
        self.assertEqual(service.submit("owner", self.body)["status"], "queued")
        self.assertEqual(len(self.queue.calls), 1)
        self.assertNotIn(b"private prompt", self.path.read_bytes())
        self.queue.run()
        restarted = TextTaskService(self.path, runner, self.queue)
        self.assertEqual(restarted.read("owner", "attempt-1")["content"], "answer")
        self.assertEqual(restarted.submit("owner", self.body)["status"], "succeeded")
        self.assertEqual(len(self.queue.calls), 0)
        self.assertEqual(restarted.read("other-owner", "attempt-1")["status"], "not_found")

    def test_first_sender_exact_terminal_empty_is_persisted_and_publicly_projected(self):
        def runner(body, on_cursor):
            on_cursor({
                "provider_binding_id": "binding", "provider_account_identity": "account",
                "conversation_id": "chat", "parent_message_id": "sent-parent",
                "request_parent_message_id": "request-parent", "_submission_started": True,
            })
            request_message_id = body["_request_message_id"]
            recovered = {
                "status": "unknown", "binding_status": "unknown",
                "provider_binding_id": "binding", "provider_account_identity": "account",
                "client_conversation_id": body["client_conversation_id"],
                "conversation_id": "chat", "parent_message_id": "empty-final",
                "request_parent_message_id": "request-parent",
                "recovery_reason": TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value,
                TURN_END_EVIDENCE_FIELD: {
                    "conversation_id": "chat", "request_message_id": request_message_id,
                    "final_message_id": "empty-final", "observed_at": 1000.0,
                },
            }
            error = ConversationBindingError(
                "original final is empty", code="CONVERSATION_OUTCOME_UNKNOWN",
                provider_binding_id="binding", provider_account_identity="account",
                conversation_id="chat", original_failure_phase="cursor_read",
            )
            error._verified_sender_read = (
                _VERIFIED_SENDER_READ, request_message_id, "request-parent", recovered, None,
            )
            raise error

        service = TextTaskService(self.path, runner, self.queue)
        service.submit("owner", {
            **self.body, "_public_route": "chat", "_public_session_ref": "public-session",
        })
        self.queue.run()

        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        result = TextTaskService._public(stored)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_reason"], TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value)
        self.assertEqual(result["recovery_error_code"], "UPSTREAM_OUTCOME_UNKNOWN")
        self.assertEqual(result["terminal_empty"], {
            "verified": True, "original_request_id": "attempt-1", "observed_at": 1000.0,
            "same_conversation_continuation": True,
        })
        self.assertTrue(stored["_upstream_terminal"])
        self.assertEqual(stored[TURN_END_EVIDENCE_FIELD]["final_message_id"], "empty-final")
        from api.task_results import _text_projection
        public, content, ready = _text_projection(stored)
        self.assertEqual(public["execution"]["result_state"], "empty")
        self.assertIsNone(content)
        self.assertFalse(ready)

    def test_first_sender_exact_read_timeout_is_not_terminal_empty(self):
        def runner(body, on_cursor):
            on_cursor({
                "provider_binding_id": "binding", "provider_account_identity": "account",
                "conversation_id": "chat", "parent_message_id": "sent-parent",
                "request_parent_message_id": "request-parent", "_submission_started": True,
            })
            error = ConversationBindingError(
                "original read timed out", code="CONVERSATION_OUTCOME_UNKNOWN",
                provider_binding_id="binding", provider_account_identity="account",
                conversation_id="chat", original_failure_phase="cursor_read",
            )
            error._verified_sender_read = (
                _VERIFIED_SENDER_READ, body["_request_message_id"], "request-parent",
                None, TimeoutError("private timeout detail"),
            )
            raise error

        service = TextTaskService(self.path, runner, self.queue)
        service.submit("owner", {
            **self.body, "_public_route": "chat", "_public_session_ref": "public-session",
        })
        self.queue.run()

        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        result = TextTaskService._public(stored)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_error_code"], "RECOVERY_READ_FAILED")
        self.assertNotEqual(result.get("recovery_reason"), TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value)
        self.assertNotIn("terminal_empty", result)
        self.assertEqual(result["recovery_last_read_error"], {
            "phase": "conversation_detail", "category": "timeout",
            "http_status": None, "retry_after_seconds": None, "candidate_ref": None,
        })
        self.assertNotIn(b"private timeout detail", self.path.read_bytes())
        from api.task_results import _text_projection
        public, content, ready = _text_projection(stored)
        self.assertEqual(public["execution"]["result_state"], "read_failed")
        self.assertIsNone(content)
        self.assertFalse(ready)

    def test_product_sender_keeps_the_same_read_timing_without_another_observation(self):
        for phase in ("account_wait", "transport_started"):
            with self.subTest(phase=phase):
                service = TextTaskService(self.path, executor=self.queue)
                service.submit("owner", {**self.body, "client_request_id": phase})
                with service.store.transaction() as db:
                    row = service.store.read_receipt(db, "text", "owner", phase)
                    row.update(status="running", _source="internal:listing", _product_work_key="test-product",
                               _submission_started=True, provider_binding_id="binding",
                               provider_account_identity="account", conversation_id="chat",
                               request_parent_message_id="prior-parent")
                    db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?",
                               (json.dumps(row), "owner", phase))
                err = TimeoutError("private timeout detail")
                err._account_read_diagnostic = {
                    "read_stage": phase, "local_wait_secs": 74., "elapsed_secs": 75.,
                    "transport_elapsed_secs": 1. if phase == "transport_started" else None,
                    "private_field": "not retained",
                }
                error = ConversationBindingError(
                    "could not verify response", code="CONVERSATION_OUTCOME_UNKNOWN",
                    provider_binding_id="binding", provider_account_identity="account",
                    conversation_id="chat", original_failure_phase="cursor_read")
                error._verified_sender_read = (
                    _VERIFIED_SENDER_READ, row["request_message_id"], "prior-parent", None, err)
                service._update("owner", phase, sender_verified_incomplete=error,
                                status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN")
                with service.store.connect() as db:
                    result = service.store.read_receipt(db, "text", "owner", phase)
                self.assertEqual(result["status"], "unknown")
                self.assertTrue(result["_submission_started"])
                self.assertEqual(result["recovery_attempt"], 1)
                self.assertEqual(result["recovery_last_read_error"], {
                    "phase": "conversation_detail", "category": "timeout", "http_status": None,
                    "retry_after_seconds": None, "candidate_ref": None, "read_stage": phase,
                    "local_wait_secs": 74., "elapsed_secs": 75.,
                    "transport_elapsed_secs": 1. if phase == "transport_started" else None,
                })
                self.assertNotIn("private timeout detail", json.dumps(result))
                self.assertNotIn("not retained", json.dumps(result))

    def test_forged_or_mismatched_sender_read_marker_is_not_persisted(self):
        for kind in ("forged", "wrong-request", "wrong-parent"):
            with self.subTest(kind=kind):
                path = self.path.with_name(f"sender-marker-{kind}.sqlite3")

                def runner(body, on_cursor, kind=kind):
                    on_cursor({
                        "provider_binding_id": "binding", "provider_account_identity": "account",
                        "conversation_id": "chat", "parent_message_id": "sent-parent",
                        "request_parent_message_id": "request-parent", "_submission_started": True,
                    })
                    marker = (_VERIFIED_SENDER_READ if kind != "forged" else object())
                    request_id = "other-request" if kind == "wrong-request" else body["_request_message_id"]
                    parent_id = "other-parent" if kind == "wrong-parent" else "request-parent"
                    error = ConversationBindingError(
                        "unverified sender observation", code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat", original_failure_phase="cursor_read",
                    )
                    error._verified_sender_read = (marker, request_id, parent_id, {
                        "status": "unknown", "recovery_reason": TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value,
                    }, None)
                    raise error

                service = TextTaskService(path, runner, QueuedExecutor())
                service.submit("owner", self.body)
                service.executor.run()
                with service.store.connect() as db:
                    stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
                result = TextTaskService._public(stored)

                self.assertEqual(result["status"], "unknown")
                self.assertEqual(result["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
                # Inspect the first saved result, without a legacy read()
                # starting recovery and potentially masking an invalid write.
                self.assertIsNone(result.get("recovery_error_code"))
                self.assertIsNone(result.get("recovery_reason"))
                self.assertNotIn(TURN_END_EVIDENCE_FIELD, stored)
                self.assertNotIn("_upstream_terminal", stored)

    def test_late_sender_read_error_cannot_overwrite_saved_success(self):
        service = TextTaskService(
            self.path,
            runner=lambda _body, on_cursor: {
                "content": "saved answer", "conversation_id": "chat", "parent_message_id": "final",
            },
            executor=self.queue,
        )
        service.submit("owner", self.body)
        self.queue.run()
        with service.store.connect() as db:
            saved = service.store.read_receipt(db, "text", "owner", "attempt-1")
        error = ConversationBindingError(
            "late read failed", code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat", original_failure_phase="cursor_read",
        )
        error._verified_sender_read = (
            _VERIFIED_SENDER_READ, saved["request_message_id"], saved.get("request_parent_message_id", ""),
            None, TimeoutError(),
        )

        service._update(
            "owner", "attempt-1", sender_verified_incomplete=error,
            status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
        )

        result = service.read("owner", "attempt-1")
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["content"], "saved answer")
        self.assertIsNone(result["error_code"])

    def test_queued_unsent_read_bypasses_a_concurrent_sqlite_writer(self):
        recovery_reader = mock.Mock(side_effect=AssertionError("queued receipt must not recover"))
        service = TextTaskService(self.path, executor=self.queue, recovery_reader=recovery_reader)
        service.submit("owner", self.body)
        with service.store.connect() as db:
            before = service.store.read_receipt(db, "text", "owner", "attempt-1")

        locked, release = threading.Event(), threading.Event()

        def hold_writer():
            with service.store.transaction():
                locked.set()
                release.wait(2)

        writer = threading.Thread(target=hold_writer)
        writer.start()
        self.assertTrue(locked.wait(1))
        try:
            with ThreadPoolExecutor(max_workers=1) as readers:
                result = readers.submit(service.read, "owner", "attempt-1").result(timeout=0.5)
        finally:
            release.set()
            writer.join(timeout=2)

        self.assertEqual(result["request_id"], "attempt-1")
        self.assertEqual(result["status"], "queued")
        recovery_reader.assert_not_called()
        self.assertEqual(len(self.queue.calls), 1)
        with service.store.connect() as db:
            after = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertEqual(after, before)
        self.assertEqual(service.read("other-owner", "attempt-1")["status"], "not_found")

    def test_completed_read_bypasses_writer_and_preserves_original_receipt(self):
        clock = ManualClock()
        runner = mock.Mock(side_effect=AssertionError("saved result must not regenerate"))
        recovery_reader = mock.Mock(side_effect=AssertionError("saved result must not recover"))
        service = TextTaskService(self.path, runner, self.queue, clock=clock, recovery_reader=recovery_reader)
        for request_id, recovery_fields in (
            ("completed", {}),
            ("completed-with-live-reader", {
                "recovery_claim_id": "active-reader", "recovery_claimed_at": 950.0,
                "recovery_lease_until": 1050.0, "recovery_phase": "read_text_request",
            }),
        ):
            with self.subTest(request_id=request_id):
                service.submit("owner", {**self.body, "client_request_id": request_id})
                service._update(
                    "owner", request_id, status="succeeded", content="saved answer",
                    finished_at=990.0, _executing=False, _turn_reserved=False,
                    provider_binding_id="original-binding", provider_account_identity="original-account",
                    conversation_id="original-conversation", parent_message_id="original-answer",
                    request_message_id="original-message", original_failure_phase="stream_read",
                    **recovery_fields,
                )
                with service.store.connect() as db:
                    before = service.store.read_receipt(db, "text", "owner", request_id)

                locked, release = threading.Event(), threading.Event()

                def hold_writer():
                    with service.store.transaction():
                        locked.set()
                        release.wait(5)

                writer = threading.Thread(target=hold_writer)
                writer.start()
                readers = ThreadPoolExecutor(max_workers=1)
                try:
                    self.assertTrue(locked.wait(1))
                    result = readers.submit(service.read, "owner", request_id).result(timeout=0.5)
                    self.assertFalse(release.is_set())
                finally:
                    release.set()
                    writer.join(timeout=2)
                    readers.shutdown(wait=True)

                self.assertEqual(result["status"], "succeeded")
                self.assertEqual(result["content"], "saved answer")
                for key in ("request_id", "provider_binding_id", "provider_account_identity",
                            "conversation_id", "parent_message_id", "request_message_id"):
                    self.assertEqual(result[key], before[key])
                with service.store.connect() as db:
                    self.assertEqual(service.store.read_receipt(db, "text", "owner", request_id), before)
                self.assertEqual(service.read("other-owner", request_id)["status"], "not_found")
        runner.assert_not_called()
        recovery_reader.assert_not_called()
        self.assertEqual(len(self.queue.calls), 2)

    def test_owner_get_projects_only_terminal_pre_send_binding_mismatch_as_not_submitted(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router

        service = TextTaskService(self.path, executor=self.queue)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1",
            status="failed",
            error_code="CONVERSATION_BINDING_MISMATCH",
            provider_binding_id="binding-a",
            provider_account_identity="account-a",
            conversation_id="chat-a",
            parent_message_id="parent-a",
            _submission_started=False,
            _executing=False,
        )
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            owner = client.get("/api/conversation-bindings/text-requests/attempt-1", headers={"Authorization": "owner"})
            other = client.get("/api/conversation-bindings/text-requests/attempt-1", headers={"Authorization": "other"})

        self.assertEqual(owner.status_code, 200, owner.text)
        self.assertEqual(owner.json()["upstream_submission_started"], False)
        self.assertEqual(owner.json()["provider_binding_id"], "binding-a")
        self.assertEqual(owner.json()["provider_account_identity"], "account-a")
        self.assertEqual(owner.json()["conversation_id"], "chat-a")
        self.assertEqual(owner.json()["parent_message_id"], "parent-a")
        self.assertEqual(other.status_code, 200, other.text)
        self.assertEqual(other.json(), {"request_id": "attempt-1", "status": "not_found"})

    def test_bound_snapshot_is_observational_and_explicit_recovery_remains_available(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router

        runner = mock.Mock(side_effect=AssertionError("snapshot must not submit"))
        reader = mock.Mock(return_value={
            "status": "succeeded", "content": "original answer", "conversation_id": "chat",
            "parent_message_id": "answer-id", "binding_status": "bound",
        })
        service = TextTaskService(self.path, runner, self.queue, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account", conversation_id="chat",
            _completion={"state": "checking_original", "reason": "ORIGINAL_READ", "private": "never-public"},
        )
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token, request=None: {
                "id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            snapshot = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot",
                                  headers={"Authorization": "owner"})
            other = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot",
                               headers={"Authorization": "other"})
            missing = client.get("/api/conversation-bindings/text-requests/missing/snapshot",
                                 headers={"Authorization": "owner"})
            recovered = client.post("/api/conversation-bindings/text-requests/attempt-1/recover",
                                    json={}, headers={"Authorization": "owner"})
            legacy = client.get("/api/conversation-bindings/text-requests/attempt-1",
                                headers={"Authorization": "owner"})

        self.assertEqual(snapshot.status_code, 200, snapshot.text)
        self.assertEqual(snapshot.headers["cache-control"], "private, no-store")
        self.assertEqual(snapshot.json()["status"], "unknown")
        self.assertEqual(snapshot.json()["completion"], {"state": "checking_original", "reason": "ORIGINAL_READ"})
        self.assertNotIn("never-public", snapshot.text)
        self.assertEqual(other.status_code, 200, other.text)
        self.assertEqual(other.json(), {"request_id": "attempt-1", "status": "not_found"})
        self.assertEqual(missing.status_code, 200, missing.text)
        self.assertEqual(missing.json(), {"request_id": "missing", "status": "not_found"})
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertEqual(legacy.status_code, 200, legacy.text)
        self.assertEqual(recovered.json()["content"], "original answer")
        self.assertEqual(legacy.json()["content"], "original answer")
        reader.assert_called_once()
        runner.assert_not_called()

    def test_bound_model_eligibility_only_on_trusted_original_failed_snapshot(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router

        runner = mock.Mock(side_effect=AssertionError("snapshot must not submit"))
        reader = mock.Mock(side_effect=AssertionError("snapshot must not recover"))
        service = TextTaskService(self.path, runner, self.queue, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="failed", error_code="MODEL_NOT_FOUND",
                        upstream_outcome="rejected", model="gpt-5-6-instant",
                        provider_binding_id="binding", provider_account_identity="identity",
                        bound_model_eligibility={"state": "eligible", "reason": "forged"})
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token, request=None: {
                "id": token, "role": "admin"}),
            mock.patch("services.account_service.account_service.inspect_bound_text_model_account", return_value="ready") as account,
            mock.patch("services.model_service.model_catalog_service.inspect_prepared_bound_model",
                       return_value=("listed", 1234.0, object())) as catalog,
            TestClient(app) as client,
        ):
            headers = {"Authorization": "owner", "x-workbench-consumer": "listing"}
            trusted = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot", headers=headers)
            ordinary = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot",
                                  headers={"Authorization": "owner"})
            foreign = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot",
                                 headers={**headers, "Authorization": "other"})
            external = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot",
                                  headers={**headers, "x-workbench-image-client": "1"})
            self.assertEqual(trusted.json()["bound_model_eligibility"], {
                "state": "eligible", "reason": "listed", "observed_at": 1234.0})
            self.assertNotIn("bound_model_eligibility", ordinary.json())
            self.assertEqual(foreign.json(), {"request_id": "attempt-1", "status": "not_found"})
            self.assertNotIn("bound_model_eligibility", external.json())
            account.assert_called_once_with("binding", "identity", "gpt-5-6-instant")
            catalog.assert_called_once_with("identity", "gpt-5-6-instant")
            account.return_value = "paid_account_required"
            blocked = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot", headers=headers)
            self.assertEqual(blocked.json()["bound_model_eligibility"], {
                "state": "blocked", "reason": "paid_account_required", "observed_at": None})
            self.assertEqual(catalog.call_count, 1, "blocked account must not inspect a model directory")
            account.return_value = "ready"
            catalog.return_value = ("catalog_unavailable", None, None)
            unknown = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot", headers=headers)
            self.assertEqual(unknown.json()["bound_model_eligibility"], {
                "state": "unknown", "reason": "catalog_unavailable", "observed_at": None})
            catalog.return_value = ("model_not_listed", 1234.0, None)
            absent = client.get("/api/conversation-bindings/text-requests/attempt-1/snapshot", headers=headers)
            self.assertEqual(absent.json()["bound_model_eligibility"], {
                "state": "blocked", "reason": "model_not_listed", "observed_at": 1234.0})
        reader.assert_not_called()
        runner.assert_not_called()

    def test_snapshot_reads_all_terminal_and_control_states_while_sqlite_writer_is_held(self):
        runner = mock.Mock(side_effect=AssertionError("snapshot must not submit"))
        reader = mock.Mock(side_effect=AssertionError("snapshot must not recover"))
        service = TextTaskService(self.path, runner, self.queue, recovery_reader=reader)
        cases = {
            "unknown": {"status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN"},
            "failed": {"status": "failed", "error_code": "RESULT_UNRECOVERABLE"},
            "running": {"status": "running"},
            "succeeded": {"status": "succeeded", "content": "saved answer"},
            "paused": {"status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "_recovery_paused": True},
            "stopped": {"status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "_recovery_suppressed": True,
                        "_completion": {"state": "needs_attention", "reason": "STOPPED", "private": "hidden"}},
            "budget-ended": {"status": "failed", "error_code": "RESULT_UNRECOVERABLE",
                             "upstream_outcome": "unknown", "_attempt_finished_at": 1000.0,
                             "_attempt_reason": "ORIGINAL_RESULT_NO_FINAL"},
        }
        for request_id, changes in cases.items():
            service.submit("owner", {**self.body, "client_request_id": request_id,
                                     "client_conversation_id": request_id + "-session"})
            service._update("owner", request_id, **changes)
        with service.store.connect() as db:
            before = {
                request_id: db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", ("owner", request_id)).fetchone()[0]
                for request_id in cases
            }

        writer = service.store._connect()
        try:
            writer.execute("BEGIN IMMEDIATE")
            with ThreadPoolExecutor(max_workers=len(cases)) as pool:
                snapshots = {
                    request_id: pool.submit(service.read_snapshot, "owner", request_id)
                    for request_id in cases
                }
                results = {request_id: future.result(timeout=1) for request_id, future in snapshots.items()}
        finally:
            writer.rollback()
            writer.close()

        self.assertEqual({request_id: result["status"] for request_id, result in results.items()}, {
            request_id: changes["status"] for request_id, changes in cases.items()
        })
        self.assertEqual(results["succeeded"]["content"], "saved answer")
        self.assertEqual(results["paused"]["recovery_control"]["state"], "paused")
        self.assertEqual(results["stopped"]["recovery_control"]["state"], "stopped")
        self.assertIs(results["budget-ended"]["recovery_automatic_stopped"], True)
        self.assertEqual(results["stopped"]["completion"], {"state": "needs_attention", "reason": "STOPPED"})
        self.assertNotIn("hidden", json.dumps(results))
        self.assertEqual(service.read_snapshot("other", "unknown"), {"request_id": "unknown", "status": "not_found"})
        with service.store.connect() as db:
            after = {
                request_id: db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", ("owner", request_id)).fetchone()[0]
                for request_id in cases
            }
        self.assertEqual(after, before)
        runner.assert_not_called()
        reader.assert_not_called()

    def test_snapshot_does_not_block_pool_background_original_read(self):
        from services.pool_admission import PoolAdmission

        runner = mock.Mock(side_effect=AssertionError("original generation must not run"))
        started, release = threading.Event(), threading.Event()
        calls = []
        def original_read(receipt):
            calls.append(receipt["request_id"])
            started.set()
            self.assertTrue(release.wait(2))
            return {"status": "succeeded", "content": "recovered original", "conversation_id": "chat",
                    "parent_message_id": "answer", "binding_status": "bound"}

        service = TextTaskService(self.path, runner, self.queue, recovery_reader=original_read)
        accounts = mock.Mock(spec=["list_accounts"])
        accounts.list_accounts.return_value = []
        admission = PoolAdmission(service.store, accounts)
        service.admission = admission
        admission.recoveries["text"] = service.read
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        upstream_outcome="unknown", provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat", recovery_next_at=0)
        try:
            admission.recover_one(background=True)
            self.assertTrue(started.wait(1))
            with service.store.connect() as db:
                blocked = service.store.read_receipt(db, "text", "owner", "attempt-1")
            lease = {key: blocked.get(key) for key in (
                "recovery_claim_id", "recovery_claimed_at", "recovery_lease_until", "_claim_id", "_claim_until",
            )}
            admission.recover_one(background=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                snapshots = [pool.submit(service.read_snapshot, "owner", "attempt-1") for _ in range(4)]
                self.assertEqual([future.result(timeout=1)["status"] for future in snapshots], ["unknown"] * 4)
            with service.store.connect() as db:
                still_blocked = service.store.read_receipt(db, "text", "owner", "attempt-1")
            self.assertEqual({key: still_blocked.get(key) for key in lease}, lease)
            self.assertEqual(calls, ["attempt-1"])
        finally:
            release.set()
        deadline = time.time() + 2
        while time.time() < deadline and service.read_snapshot("owner", "attempt-1")["status"] != "succeeded":
            time.sleep(0.01)
        self.assertEqual(service.read_snapshot("owner", "attempt-1")["status"], "succeeded")
        self.assertEqual(service.read_snapshot("owner", "attempt-1")["content"], "recovered original")
        self.assertEqual(calls, ["attempt-1"])
        runner.assert_not_called()

    def test_public_not_submitted_projection_rejects_inflight_sent_unknown_and_unproven_receipts(self):
        base = {
            "request_id": "attempt-1",
            "client_conversation_id": "product-gallery",
            "provider_binding_id": "binding-a",
            "provider_account_identity": "account-a",
            "conversation_id": "chat-a",
            "parent_message_id": "parent-a",
            "status": "failed",
            "error_code": "CONVERSATION_BINDING_MISMATCH",
            "_submission_started": False,
            "_executing": False,
        }
        self.assertIs(TextTaskService._public(base)["upstream_submission_started"], False)
        for change in (
            {"_submission_started": True},
            {"_executing": True},
            {"_last_sent_sequence": 0},
            {"status": "queued"},
            {"status": "running"},
            {"status": "unknown"},
            {"error_code": "CONVERSATION_OUTCOME_UNKNOWN"},
            {"_submission_started": None},
            {"provider_account_identity": ""},
            {"status": "running", "upstream_submission_started": False},
            {"_submission_started": True, "upstream_submission_started": False},
        ):
            with self.subTest(change=change):
                receipt = TextTaskService._public({**base, **change})
                self.assertNotIn("upstream_submission_started", receipt)

    def test_original_http_failure_diagnostic_is_bounded_and_survives_id_read(self):
        from contextlib import nullcontext
        from services.conversation_binding_service import ConversationBindingService
        from utils.helper import UpstreamHTTPError

        service = TextTaskService(
            self.path, ConversationBindingService().complete_text, self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        body = {**self.body, "provider_binding_id": "binding-a", "provider_account_identity": "account-a"}
        upstream_error = UpstreamHTTPError(
            "/backend-api/conversation?SECRET_QUERY", 429, {"secret": "SECRET_BODY"},
        )
        backend = mock.Mock()
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=upstream_error),
        ):
            self.assertEqual(service.submit("owner", body)["status"], "queued")
            self.queue.run()

        receipt = service.read("owner", body["client_request_id"])
        self.assertEqual(receipt["status"], "unknown")
        self.assertEqual(receipt["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
        self.assertEqual(receipt["provider_binding_id"], "binding-a")
        self.assertEqual(receipt["provider_account_identity"], "account-a")
        self.assertEqual(receipt["original_failure_phase"], "stream_open")
        self.assertEqual(receipt["original_http_status"], 429)
        self.assertEqual(receipt["original_upstream_request_stage"], "unknown")
        self.assertEqual(receipt["original_exception_category"], "http")
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            response = client.get("/api/conversation-bindings/text-requests/attempt-1",
                                  headers={"Authorization": "owner"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["original_http_status"], 429)
        for secret in (b"SECRET_QUERY", b"SECRET_BODY", b"SECRET_TOKEN"):
            self.assertNotIn(secret, self.path.read_bytes())
            self.assertNotIn(secret.decode(), json.dumps(receipt))
            self.assertNotIn(secret.decode(), response.text)
        invalid = ConversationBindingError(
            "SECRET_MESSAGE", original_failure_phase="SECRET_PHASE",
            original_http_status=9000, original_exception_category="SECRET_CATEGORY",
            original_upstream_error_form="SECRET_FORM", original_upstream_rejected_field="SECRET_FIELD",
        )
        self.assertEqual(invalid.original_failure_phase, "")
        self.assertIsNone(invalid.original_http_status)
        self.assertEqual(invalid.original_exception_category, "")
        self.assertEqual(invalid.original_upstream_error_form, "")
        self.assertEqual(invalid.original_upstream_rejected_field, "")

    def test_original_422_keeps_only_allowlisted_field_from_structured_upstream_error(self):
        from contextlib import nullcontext
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router
        from services.conversation_binding_service import (
            ConversationBindingService, _text_http_diagnostic,
        )
        from requests import Response
        from utils.helper import UpstreamHTTPError, ensure_ok

        service = TextTaskService(
            self.path, ConversationBindingService().complete_text, self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        body = {**self.body, "provider_binding_id": "binding-a", "provider_account_identity": "account-a"}
        upstream_response = Response()
        upstream_response.status_code = 422
        upstream_response._content = json.dumps({
            "error": {"type": "invalid_request_error", "param": "messages[0].content.prompt",
                      "code": "invalid_request_code", "message": "prompt: USER_PRIVATE_PROMPT"},
        }).encode()
        with self.assertRaises(UpstreamHTTPError) as captured:
            ensure_ok(upstream_response, "/backend-api/conversation?access_token=URL_PRIVATE")
        upstream_error = captured.exception
        backend = mock.Mock()
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=upstream_error),
        ):
            self.assertEqual(service.submit("owner", body)["status"], "queued")
            self.queue.run()

        receipt = service.read("owner", body["client_request_id"])
        self.assertEqual(receipt["status"], "unknown")
        self.assertEqual(receipt["original_failure_phase"], "stream_open")
        self.assertEqual(receipt["original_http_status"], 422)
        self.assertEqual(receipt["original_upstream_error_form"], "error")
        self.assertEqual(receipt["original_upstream_rejected_field"], "messages")
        self.assertEqual(receipt["original_upstream_error"], {
            "code": "invalid_request_code", "type": "invalid_request_error", "message": "[redacted]",
        })
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            response = client.get("/api/conversation-bindings/text-requests/attempt-1",
                                  headers={"Authorization": "owner"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["original_upstream_rejected_field"], "messages")
        self.assertEqual(response.json()["original_upstream_error"]["code"], "invalid_request_code")
        for secret in ("URL_PRIVATE", "USER_PRIVATE_PROMPT", "SECRET_TOKEN"):
            self.assertNotIn(secret.encode(), self.path.read_bytes())
            self.assertNotIn(secret, response.text)

        validation = _text_http_diagnostic(UpstreamHTTPError(
            "/backend-api/conversation", 422,
            {"detail": [{"loc": ["body", "thinking_effort"], "msg": "prompt: USER_PRIVATE_PROMPT"}]},
        ))
        self.assertEqual(validation, {
            "original_upstream_error_form": "validation",
            "original_upstream_rejected_field": "thinking_effort",
        })
        free_text = _text_http_diagnostic(UpstreamHTTPError(
            "/backend-api/conversation", 422, {"detail": "thinking_effort prompt: USER_PRIVATE_PROMPT"},
        ))
        self.assertEqual(free_text, {
            "original_upstream_error_form": "detail_text",
            "original_upstream_error": {"message": "thinking_effort [redacted]"},
        })
        unlisted = _text_http_diagnostic(UpstreamHTTPError(
            "/backend-api/conversation", 422, {"error": {"param": "unknown_parameter"}},
        ))
        self.assertEqual(unlisted, {"original_upstream_error_form": "error"})

    def test_original_404_keeps_response_shape_but_remains_unknown_and_occupied(self):
        from contextlib import nullcontext
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from requests import Response
        from api.ai import create_router
        from services.conversation_binding_service import ConversationBindingService
        from services.pool_admission import original_turn_ended
        from utils.helper import UpstreamHTTPError, ensure_ok

        service = TextTaskService(
            self.path, ConversationBindingService().complete_text, self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        body = {**self.body, "provider_binding_id": "binding-a", "provider_account_identity": "account-a"}
        upstream_response = Response()
        upstream_response.status_code = 404
        upstream_response._content = json.dumps({
            "error": {"param": "conversation_id", "message": "request body: USER_PRIVATE_RESPONSE"},
        }).encode()
        with self.assertRaises(UpstreamHTTPError) as captured:
            ensure_ok(upstream_response, "/backend-api/conversation")
        backend = mock.Mock()
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=captured.exception),
        ):
            self.assertEqual(service.submit("owner", body)["status"], "queued")
            self.queue.run()

        restarted = TextTaskService(self.path, recovery_reader=lambda _receipt: {"status": "running"})
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", restarted),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            response = client.get("/api/conversation-bindings/text-requests/attempt-1",
                                  headers={"Authorization": "owner"})
        self.assertEqual(response.status_code, 200)
        receipt = response.json()
        self.assertEqual(receipt["status"], "unknown")
        self.assertEqual(receipt["original_failure_phase"], "stream_open")
        self.assertEqual(receipt["original_http_status"], 404)
        self.assertEqual(receipt["original_upstream_request_stage"], "conversation")
        self.assertEqual(receipt["original_upstream_error_form"], "error")
        self.assertNotIn("original_upstream_rejected_field", receipt)
        self.assertFalse(original_turn_ended("text", receipt))
        self.assertEqual(receipt["original_upstream_error"], {"message": "[redacted]"})
        for secret in ("USER_PRIVATE_RESPONSE", "SECRET_TOKEN"):
            self.assertNotIn(secret.encode(), self.path.read_bytes())
            self.assertNotIn(secret, response.text)

    def test_exact_detail_text_model_not_found_is_terminal_without_recovery_or_cursor_read(self):
        from contextlib import nullcontext
        from requests import Response
        from services.pool_admission import original_turn_ended
        from utils.helper import UpstreamHTTPError, ensure_ok

        recovery_reader = mock.Mock(side_effect=AssertionError("model rejection must not be recovered"))
        service = TextTaskService(
            self.path, ConversationBindingService().complete_text, self.queue,
            recovery_reader=recovery_reader,
        )
        body = {**self.body, "model": "fixture-text", "provider_binding_id": "binding-a",
                "provider_account_identity": "account-a"}
        upstream_response = Response()
        upstream_response.status_code = 404
        upstream_response._content = json.dumps({"detail": "Model not found"}).encode()
        upstream_response.headers.update({
            "X-Request-Id": "req_0123456789abcdef",
            "CF-Ray": "0123456789abcdef-SJC",
            "Authorization": "Bearer SECRET_TOKEN",
        })
        with self.assertRaises(UpstreamHTTPError) as captured:
            ensure_ok(upstream_response, "/backend-api/conversation")
        upstream = captured.exception
        backend = mock.Mock()
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=upstream),
        ):
            self.assertEqual(service.submit("owner", body)["status"], "queued")
            self.queue.run()

        receipt = service.read("owner", body["client_request_id"])
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["error_code"], "MODEL_NOT_FOUND")
        self.assertEqual(receipt["upstream_outcome"], "rejected")
        self.assertNotEqual(receipt["upstream_outcome"], "not_sent")
        self.assertIs(receipt["recovery_retryable"], False)
        self.assertIs(receipt["recovery_requires_new_conversation"], False)
        self.assertEqual(receipt["original_upstream_error"], {"message": "Model not found"})
        self.assertEqual(receipt["original_upstream_response_ids"], {
            "request_id": "req_0123456789abcdef", "cf_ray": "0123456789abcdef-SJC",
        })
        self.assertEqual(receipt["provider_binding_id"], "binding-a")
        self.assertEqual(receipt["provider_account_identity"], "account-a")
        self.assertEqual(receipt["execution"]["send_state"], "attempted")
        self.assertTrue(original_turn_ended("text", receipt))
        recovery_reader.assert_not_called()
        backend.get_conversation_parent_message_id.assert_not_called()
        restarted = TextTaskService(self.path, recovery_reader=recovery_reader)
        self.assertEqual(restarted.read("owner", body["client_request_id"])["original_upstream_response_ids"], {
            "request_id": "req_0123456789abcdef", "cf_ray": "0123456789abcdef-SJC",
        })

    def test_response_ids_are_revalidated_and_preserved_when_later_recovery_errors_are_recorded(self):
        service = TextTaskService(self.path, executor=self.queue)
        service.submit("owner", self.body)
        response_ids = {"request_id": "req_0123456789abcdef", "cf_ray": "0123456789abcdef-SJC"}
        service._update(
            "owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            original_failure_phase="stream_open", original_http_status=429,
            original_exception_category="http", original_upstream_response_ids=response_ids,
        )
        # A later recovery failure changes its own typed evidence only. It must
        # not replace the original failed-response correlation IDs.
        service._update(
            "owner", "attempt-1", recovery_error_code="RECOVERY_READ_FAILED",
            recovery_last_read_error={"phase": "conversation_detail", "category": "http",
                                      "http_status": 429, "retry_after_seconds": None,
                                      "candidate_ref": None},
        )
        receipt = service.read("owner", "attempt-1")
        self.assertEqual(receipt["original_upstream_response_ids"], response_ids)
        service._update("owner", "attempt-1", original_upstream_response_ids={
            "request_id": "PRIVATE_TOKEN", "authorization": "SECRET",
        })
        self.assertEqual(service.read("owner", "attempt-1")["original_upstream_response_ids"], response_ids)

    def test_legacy_recovery_and_success_get_hide_response_ids_but_preserve_history(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router

        runner = mock.Mock(side_effect=AssertionError("recovery must not resend"))
        reader = mock.Mock(return_value={
            "status": "succeeded", "content": "original answer", "conversation_id": "chat",
            "parent_message_id": "answer-id", "binding_status": "bound",
        })
        service = TextTaskService(self.path, runner, self.queue, recovery_reader=reader)
        service.submit("owner", self.body)
        response_ids = {"request_id": "req_0123456789abcdef", "cf_ray": "0123456789abcdef-SJC"}
        service._update(
            "owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account", conversation_id="chat",
            original_failure_phase="stream_open", original_http_status=429,
            original_exception_category="http", original_upstream_response_ids=response_ids,
        )
        app = FastAPI()
        app.include_router(create_router())
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            TestClient(app) as client,
        ):
            recovered = client.post("/api/conversation-bindings/text-requests/attempt-1/recover",
                                    json={}, headers={"Authorization": "owner"})
            fetched = client.get("/api/conversation-bindings/text-requests/attempt-1",
                                 headers={"Authorization": "owner"})
        for response in (recovered, fetched):
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "succeeded")
            self.assertEqual(response.json()["content"], "original answer")
            self.assertNotIn("original_upstream_response_ids", response.json())
            self.assertNotIn("upstream_response_ids", response.json()["execution"])
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertEqual(stored["original_upstream_response_ids"], response_ids)
        reader.assert_called_once()
        runner.assert_not_called()
        self.assertEqual(len(self.queue.calls), 1)

    def test_model_not_found_http_classification_excludes_all_forward_forms(self):
        from services.conversation_binding_service import _is_model_not_found_http_rejection
        from utils.helper import UpstreamHTTPError
        error = UpstreamHTTPError("/backend-api/conversation", 404, {"detail": "Model not found"})
        for body in ({"_forward_protocol": "responses"}, {"_forward": {"protocol": "responses"}},
                     {"_editable": True}):
            with self.subTest(body=body):
                matches, diagnostic = _is_model_not_found_http_rejection(body, "stream_open", error)
                self.assertFalse(matches)
                self.assertEqual(diagnostic["original_upstream_error"], {"message": "Model not found"})

    def test_historical_exact_model_not_found_is_corrected_locally_without_recovery(self):
        recovery_reader = mock.Mock(side_effect=AssertionError("historical model rejection must not be read"))
        service = TextTaskService(self.path, executor=self.queue, recovery_reader=recovery_reader)
        service.submit("owner", self.body)
        timeline = [
            {"stage": "accepted", "at": 10.0},
            {"stage": "send_call_started", "at": 11.0},
            {"stage": "response_headers_received", "at": 12.0},
        ]
        service._update(
            "owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
            upstream_outcome="unknown", provider_binding_id="binding-a", provider_account_identity="account-a",
            conversation_id="conversation-a", parent_message_id="parent-a", _submission_started=True,
            _executing=False, _turn_reserved=True, _claim_id="expired-claim", _claim_until=0.0,
            recovery_attempt=2, recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
            recovery_error_code="CONVERSATION_BINDING_MISMATCH", recovery_no_result_reads=1,
            recovery_next_at=9999999999.0, original_failure_phase="stream_open", original_http_status=404,
            original_exception_category="http", original_upstream_request_stage="conversation",
            original_upstream_error_form="detail_text", original_upstream_error={"message": "Model not found"},
            _execution_timeline=timeline,
        )

        repaired = service.read("owner", "attempt-1")
        self.assertEqual(repaired["status"], "failed")
        self.assertEqual(repaired["error_code"], "MODEL_NOT_FOUND")
        self.assertEqual(repaired["upstream_outcome"], "rejected")
        self.assertIs(repaired["recovery_retryable"], False)
        self.assertIs(repaired["recovery_requires_new_conversation"], False)
        self.assertIsNone(repaired["recovery_next_at"])
        self.assertEqual(repaired["recovery_attempt"], 2)
        self.assertEqual(repaired["recovery_reason"], "REQUEST_MESSAGE_NOT_FOUND")
        self.assertEqual(repaired["provider_binding_id"], "binding-a")
        self.assertEqual(repaired["provider_account_identity"], "account-a")
        self.assertEqual(repaired["execution"]["send_state"], "response_received")
        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertIsNone(stored["_claim_id"])
        self.assertIsNone(stored["_claim_until"])
        self.assertEqual(stored["_execution_timeline"], timeline)
        self.assertEqual(stored["request_id"], "attempt-1")
        self.assertEqual(stored["parent_message_id"], "parent-a")
        self.assertTrue(stored["_input_ref"])
        recovery_reader.assert_not_called()
        restarted = TextTaskService(self.path, executor=self.queue, recovery_reader=recovery_reader)
        self.assertEqual(restarted.read("owner", "attempt-1")["error_code"], "MODEL_NOT_FOUND")
        recovery_reader.assert_not_called()

    def test_model_not_found_correction_rejects_generic_or_active_receipts(self):
        service = TextTaskService(self.path, executor=self.queue)
        base = {
            "_route": "chat", "_operation": "text", "status": "unknown",
            "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "_submission_started": True,
            "_executing": False, "original_failure_phase": "stream_open", "original_http_status": 404,
            "original_exception_category": "http", "original_upstream_request_stage": "conversation",
            "original_upstream_error_form": "detail_text", "original_upstream_error": {"message": "Model not found"},
            "_execution_timeline": [{"stage": "send_call_started", "at": 1.0}],
        }
        for change in (
            {"_forward_protocol": "responses"},
            {"original_upstream_error_form": "error"},
            {"original_http_status": 422},
            {"original_http_status": True},
            {"original_exception_category": "timeout"},
            {"_claim_id": "live-claim"},
            {"_claim_id": "unfenced", "_claim_until": None},
            {"_claim_id": "future", "_claim_until": 101.0},
            {"_claim_id": "infinite", "_claim_until": float("inf")},
            {"_claim_id": "nan", "_claim_until": float("nan")},
            {"_claim_id": "text", "_claim_until": "0"},
            {"_recovery_paused": True},
            {"_recovery_suppressed": True},
            {"_executing": True},
            {"original_http_status": 404.0},
            {"original_upstream_error": {"message": "Model not found in this conversation"}},
            {"content": "already saved"},
            {"recovery_claim_id": "live-recovery"},
            {"status": "succeeded"},
        ):
            with self.subTest(change=change):
                receipt = {**base, **change}
                self.assertFalse(service._correct_historical_model_not_found(receipt, 100.0))
                self.assertNotEqual(receipt.get("error_code"), "MODEL_NOT_FOUND")

    def test_actual_http_steps_and_response_shapes_survive_original_owner_get(self):
        from contextlib import nullcontext
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from requests import Response
        from api.ai import create_router
        from services.openai_backend_api import OpenAIBackendAPI

        # Exercise the real stream/bootstrap/requirements code with only HTTP
        # mocked, so the persisted stage comes from the actual ensure_ok site.
        cases = [
            ("bootstrap", {"error": "prompt: USER_PRIVATE_PROMPT"}, "error_text", None),
            ("chat_requirements_prepare", {"message": "prompt: USER_PRIVATE_PROMPT"}, "message_text", None),
            ("chat_requirements_finalize", {"error": {"param": "messages[0].prompt",
                                                      "message": "prompt: USER_PRIVATE_PROMPT"}}, "error", "messages"),
            ("conversation", {"detail": [{"loc": ["body", "thinking_effort"],
                                            "msg": "prompt: USER_PRIVATE_PROMPT"}]}, "validation", "thinking_effort"),
            ("conversation", {"opaque_key": "opaque_value"}, "object", None),
            ("conversation", [{"error": "opaque"}], "list", None),
            ("conversation", "messages prompt: USER_PRIVATE_PROMPT", "text", None),
            ("conversation", "", "empty", None),
            ("conversation", None, "empty", None),
            ("conversation", {}, "object", None),
            ("conversation", [], "list", None),
            ("conversation", {"detail": {"error": "prompt: USER_PRIVATE_PROMPT"}}, "detail_error_text", None),
            ("conversation", {"error": "prompt: USER_PRIVATE_PROMPT", "param": "model"}, "error_text", "model"),
        ]
        stages = ["bootstrap", "chat_requirements_prepare", "chat_requirements_finalize", "conversation"]
        service = TextTaskService(self.path, ConversationBindingService().complete_text, self.queue,
                                  recovery_reader=lambda _receipt: {"status": "running"})
        app = FastAPI()
        app.include_router(create_router())

        def response(status, body):
            result = Response()
            result.status_code = status
            result._content = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            return result

        for index, (stage, error_body, form, field) in enumerate(cases):
            with self.subTest(stage=stage, form=form, index=index):
                backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
                backend.base_url = "https://SECRET_HOST.invalid"
                backend.access_token = "SECRET_TOKEN"
                backend.user_agent = "test"
                backend.image_submission_started = None
                backend.session = mock.Mock()
                backend._headers = mock.Mock(return_value={})
                backend._bootstrap_headers = mock.Mock(return_value={})
                replies = [response(200, ""), response(200, {"prepare_token": "SECRET_PREPARE"}),
                           response(200, {"token": "SECRET_FINALIZE"})]
                failed_at = stages.index(stage)
                replies[failed_at:failed_at + 1] = [response(422, error_body)]
                backend.session.get.return_value = replies[0]
                backend.session.post.side_effect = replies[1:]
                request_id = f"diagnostic-{index}"
                body = {**self.body, "client_request_id": request_id,
                        "provider_binding_id": "binding-a", "provider_account_identity": "account-a",
                        "model": "gpt-5-6-thinking", "thinking_effort": "high"}
                with (
                    mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
                    mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
                    mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
                    mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
                    mock.patch("services.openai_backend_api.build_legacy_requirements_token", return_value="SECRET_POW"),
                ):
                    self.assertEqual(service.submit("owner", body)["status"], "queued")
                    self.queue.run()
                self.assertEqual(backend.session.get.call_count, 1)
                self.assertEqual(backend.session.post.call_count, failed_at)
                if stage == "conversation":
                    payload = json.loads(backend.session.post.call_args.kwargs["data"])
                    self.assertEqual(payload["thinking_effort"], "extended")

                restarted = TextTaskService(self.path, executor=self.queue,
                                            recovery_reader=lambda _receipt: {"status": "running"})
                with (
                    mock.patch("api.ai.text_task_service", restarted),
                    mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
                    TestClient(app) as client,
                ):
                    readback = client.get(f"/api/conversation-bindings/text-requests/{request_id}",
                                          headers={"Authorization": "owner"})
                    other_owner = client.get(f"/api/conversation-bindings/text-requests/{request_id}",
                                             headers={"Authorization": "other-owner"})
                self.assertEqual(readback.status_code, 200)
                receipt = readback.json()
                self.assertEqual(receipt["request_id"], request_id)
                self.assertEqual(receipt["status"], "unknown")
                self.assertEqual(receipt["provider_binding_id"], "binding-a")
                self.assertEqual(receipt["provider_account_identity"], "account-a")
                self.assertEqual(receipt["original_failure_phase"], "stream_open")
                self.assertEqual(receipt["original_http_status"], 422)
                self.assertEqual(receipt["original_upstream_request_stage"], stage)
                self.assertEqual(receipt["original_upstream_error_form"], form)
                self.assertEqual(receipt.get("original_upstream_rejected_field"), field)
                self.assertEqual(other_owner.json()["status"], "not_found")
                self.assertNotIn("original_upstream_request_stage", other_owner.json())
                self.assertEqual(len(self.queue.calls), 0)
                self.assertNotIn("USER_PRIVATE_PROMPT", readback.text)
        self.assertNotIn(b"USER_PRIVATE_PROMPT", self.path.read_bytes())
        self.assertNotIn(b"private prompt", self.path.read_bytes())

    def test_http_stage_and_error_shape_reject_arbitrary_metadata(self):
        error = ConversationBindingError(
            "SECRET_MESSAGE", original_failure_phase="stream_open", original_http_status=422,
            original_upstream_request_stage="https://SECRET_URL",
            original_upstream_error_form="SECRET_SHAPE", original_upstream_rejected_field="SECRET_FIELD",
        )
        self.assertEqual(error.original_upstream_request_stage, "")
        self.assertEqual(error.original_upstream_error_form, "")
        self.assertEqual(error.original_upstream_rejected_field, "")
        no_http = ConversationBindingError("failure", original_upstream_request_stage="conversation")
        self.assertEqual(no_http.original_upstream_request_stage, "")

    def test_original_sse_timeout_keeps_cursor_and_no_exception_text(self):
        from contextlib import nullcontext
        from services.conversation_binding_service import ConversationBindingService

        def interrupted_events(*_args, **_kwargs):
            yield {"type": "conversation.delta", "conversation_id": "conversation-a", "delta": "partial"}
            raise TimeoutError("SECRET_TIMEOUT_DETAILS")

        service = TextTaskService(
            self.path, ConversationBindingService().complete_text, self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        body = {**self.body, "provider_binding_id": "binding-a", "provider_account_identity": "account-a"}
        backend = mock.Mock()
        backend.get_conversation_parent_message_id.return_value = ""
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="SECRET_TOKEN"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=interrupted_events),
        ):
            self.assertEqual(service.submit("owner", body)["status"], "queued")
            self.queue.run()

        receipt = service.read("owner", body["client_request_id"])
        self.assertEqual(receipt["status"], "unknown")
        self.assertEqual(receipt["conversation_id"], "conversation-a")
        self.assertEqual(receipt["original_failure_phase"], "stream_event")
        self.assertEqual(receipt["original_exception_category"], "timeout")
        self.assertNotIn("original_http_status", receipt)
        self.assertNotIn(b"SECRET_TIMEOUT_DETAILS", self.path.read_bytes())
        self.assertNotIn("SECRET_TIMEOUT_DETAILS", json.dumps(receipt))

    def test_timeout_cursor_does_not_replace_original_request_parent(self):
        captured = []
        def runner(body, on_cursor):
            on_cursor({"provider_binding_id": "binding", "provider_account_identity": "account", "conversation_id": "chat"})
            raise ConversationBindingError("timeout", code="CONVERSATION_OUTCOME_UNKNOWN",
                                           parent_message_id="later-cursor")
        def reader(receipt):
            captured.append(receipt)
            return {"status": "running"}
        service = TextTaskService(self.path, runner, self.queue, recovery_reader=reader)
        service.submit("owner", {**self.body, "parent_message_id": "original-parent"})
        self.queue.run()
        result = service.read("owner", "attempt-1")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(captured[0]["parent_message_id"], "later-cursor")
        self.assertEqual(captured[0]["request_parent_message_id"], "original-parent")
        self.assertEqual(len(self.queue.calls), 0)

    def test_concurrent_same_request_is_scheduled_once_and_changed_input_conflicts(self):
        service = TextTaskService(self.path, executor=self.queue)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: service.submit("owner", self.body), range(20)))
        self.assertEqual(len(self.queue.calls), 1)
        with self.assertRaises(ConversationBindingError) as error:
            service.submit("owner", {**self.body, "model": "different"})
        self.assertEqual(error.exception.code, "CONVERSATION_REQUEST_CONFLICT")

    def test_restart_and_upstream_uncertainty_preserve_cursor_without_resubmitting(self):
        def runner(body, on_cursor):
            on_cursor({"provider_binding_id": "same-binding", "conversation_id": "same-chat"})
            raise ConversationBindingError("disconnected", code="CONVERSATION_OUTCOME_UNKNOWN")
        service = TextTaskService(self.path, runner, self.queue)
        service.submit("owner", self.body)
        self.queue.run()
        restarted = TextTaskService(self.path, runner, self.queue)
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "unknown")
        result = restarted.read("owner", "attempt-1")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["conversation_id"], "same-chat")
        restarted.submit("owner", self.body)
        self.assertEqual(len(self.queue.calls), 0)

    def test_unknown_recovery_is_singleflight_across_service_instances(self):
        clock = ManualClock()
        calls = []
        started, release = threading.Event(), threading.Event()

        def reader(receipt):
            calls.append(receipt["recovery_attempt"])
            started.set()
            release.wait(2)
            return {"status": "running"}

        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat")
        restarted = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(service.read, "owner", "attempt-1")
                self.assertTrue(started.wait(1))
                second = pool.submit(restarted.read, "owner", "attempt-1")
                second_result = second.result(timeout=1)
                release.set()
                first_result = first.result(timeout=2)
        finally:
            release.set()
        self.assertEqual(calls, [1])
        self.assertEqual(second_result["status"], "unknown")
        self.assertEqual(first_result["status"], "unknown")
        self.assertEqual(first_result["recovery_attempt"], 1)
        self.assertGreater(first_result["recovery_next_at"], clock())
        self.assertEqual(restarted.read("other-owner", "attempt-1")["status"], "not_found")
        self.assertEqual(len(self.queue.calls), 1, "recovery must not resubmit the original text")

    def test_recovery_failure_is_safe_and_retries_after_persisted_cooldown(self):
        clock = ManualClock()
        calls = []

        def reader(receipt):
            calls.append(receipt["recovery_attempt"])
            if len(calls) == 1:
                raise RuntimeError("upstream token=secret should never be persisted")
            return {"status": "succeeded", "content": "answer", "conversation_id": "chat",
                    "parent_message_id": "answer-id", "binding_status": "bound"}

        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat")
        failed = service.read("owner", "attempt-1")
        self.assertEqual(failed["status"], "unknown")
        self.assertEqual(failed["recovery_error_code"], "RECOVERY_READ_FAILED")
        self.assertEqual(failed["recovery_phase"], "conversation_detail")
        self.assertEqual(failed["recovery_attempt"], 1)
        self.assertNotIn(b"upstream token=secret", self.path.read_bytes())

        restarted = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "unknown")
        self.assertEqual(calls, [1], "restart must honor the persisted recovery cooldown")
        clock.advance(TextTaskService.RECOVERY_BASE_BACKOFF_SECONDS + 1)
        recovered = restarted.read("owner", "attempt-1")
        self.assertEqual(recovered["status"], "succeeded")
        self.assertEqual(recovered["content"], "answer")
        self.assertIsNone(recovered["recovery_next_at"])
        self.assertEqual(calls, [1, 2])
        self.assertEqual(len(self.queue.calls), 1, "recovery must never schedule a second runner call")

    def test_recovery_success_requires_nonempty_content_and_parent_cursor(self):
        service = TextTaskService(self.path, executor=self.queue)
        invalid_results = [
            {"status": "succeeded", "content": "", "parent_message_id": "answer", "binding_status": "bound"},
            {"status": "succeeded", "content": "answer", "parent_message_id": "", "binding_status": "bound"},
            {"status": "succeeded", "content": "answer", "parent_message_id": "answer", "binding_status": "unknown"},
        ]
        for invalid in invalid_results:
            safe_result, error_code, phase, recovery_reason = service._safe_recovery_result(invalid)
            self.assertIsNone(safe_result)
            self.assertEqual(error_code, "RECOVERY_INVALID_RESULT")
            self.assertEqual(phase, "read_text_result")
            self.assertIsNone(recovery_reason)
        safe_result, error_code, phase, recovery_reason = service._safe_recovery_result(
            {"status": "succeeded", "content": "answer", "parent_message_id": "answer", "binding_status": "bound"}
        )
        self.assertEqual(safe_result, {"content": "answer", "parent_message_id": "answer", "binding_status": "bound"})
        self.assertIsNone(error_code)
        self.assertIsNone(phase)
        self.assertIsNone(recovery_reason)

    def test_safe_request_recovery_reason_is_persisted_without_exception_text(self):
        clock = ManualClock()

        def reader(receipt):
            return {"status": "running", "recovery_reason": "REQUEST_RESULT_INCOMPLETE"}

        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat")
        result = service.read("owner", "attempt-1")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_reason"], "REQUEST_RESULT_INCOMPLETE")
        self.assertEqual(result["recovery_error_code"], "UPSTREAM_OUTCOME_UNKNOWN")

    def test_explicit_bounded_recovery_authorizes_one_replacement_after_three_qualified_reads(self):
        clock = ManualClock()

        def reader(_receipt):
            raise ConversationBindingError(
                "original request is absent",
                code="CONVERSATION_BINDING_MISMATCH",
                recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        first = service.recover("owner", "attempt-1", True)
        self.assertEqual(first["status"], "unknown")
        self.assertEqual(first["recovery_no_result_reads"], 1)
        clock.advance(TextTaskService.RECOVERY_BASE_BACKOFF_SECONDS + 1)
        second = service.recover("owner", "attempt-1", True)
        self.assertEqual(second["status"], "unknown")
        self.assertEqual(second["recovery_no_result_reads"], 2)
        clock.advance(TextTaskService.RECOVERY_BASE_BACKOFF_SECONDS * 2 + 1)
        final = service.recover("owner", "attempt-1", True)

        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(final["upstream_outcome"], "unknown")
        self.assertTrue(final["recovery_retryable"])
        self.assertFalse(final["recovery_requires_new_conversation"])
        self.assertEqual(service.recover("owner", "attempt-1", True), final)
        self.assertEqual(len(self.queue.calls), 1, "replacement is authorized, never sent here")

    def test_missing_conversation_receipt_uses_bounded_recovery_and_keeps_paid_binding(self):
        clock = ManualClock()
        calls = []

        def reader(receipt):
            calls.append(receipt)
            self.assertNotIn("conversation_id", receipt)
            raise ConversationBindingError(
                "original request conversation cannot be attributed uniquely",
                code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason="REQUEST_CONVERSATION_UNATTRIBUTABLE",
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="paid-binding",
            provider_account_identity="paid-account",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        for delay in (31, 61, 121):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(delay)

        self.assertEqual(len(calls), 3)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(result["upstream_outcome"], "unknown")
        self.assertTrue(result["recovery_retryable"])
        self.assertTrue(result["recovery_requires_new_conversation"])
        self.assertEqual(result["provider_binding_id"], "paid-binding")
        self.assertEqual(result["provider_account_identity"], "paid-account")
        self.assertNotIn("conversation_id", result)
        self.assertNotIn("parent_message_id", result)
        self.assertEqual(len(self.queue.calls), 1, "recovery never resubmits upstream")

    def test_coverage_aware_empty_read_does_not_inherit_legacy_qualified_count(self):
        clock = ManualClock()

        def reader(_receipt):
            raise ConversationBindingError(
                "covered account history contains no matching request",
                code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason=TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value,
                recovery_scan={},
                recovery_coverage_version=1,
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="paid-binding",
            provider_account_identity="paid-account",
            recovery_no_result_reads=2,
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        result = service.recover("owner", "attempt-1", True)

        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_no_result_reads"], 1)
        self.assertNotIn(RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD, result)
        with service._db() as db:
            stored = json.loads(db.execute(
                "SELECT receipt FROM requests WHERE owner=? AND id=?",
                ("owner", "attempt-1"),
            ).fetchone()[0])
        self.assertEqual(stored[RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD], 1)

    def test_exact_root_lookup_anchor_is_persisted_for_future_reads(self):
        clock = ManualClock()

        def reader(_receipt):
            return {
                "status": "unknown",
                "binding_status": "unknown",
                "conversation_id": "recovered-chat",
                "parent_message_id": "original-request-node",
                "request_parent_message_id": "",
                "recovery_reason": "REQUEST_RESULT_NOT_FOUND",
            }

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="paid-binding",
            provider_account_identity="paid-account",
        )

        recovered = service.read("owner", "attempt-1")

        self.assertEqual(recovered["conversation_id"], "recovered-chat")
        self.assertEqual(recovered["parent_message_id"], "original-request-node")
        self.assertIn("request_parent_message_id", recovered)
        self.assertEqual(recovered["request_parent_message_id"], "")
        self.assertEqual(recovered["recovery_no_result_reads"], 0)

    def test_missing_conversation_scan_timeout_never_qualifies_as_no_result(self):
        clock = ManualClock()
        service = TextTaskService(
            self.path,
            executor=self.queue,
            clock=clock,
            recovery_reader=lambda _receipt: (_ for _ in ()).throw(
                TimeoutError("recent conversation recovery scan exceeded its time budget")
            ),
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="paid-binding",
            provider_account_identity="paid-account",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        for _ in range(3):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS + 1)

        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_error_code"], "RECOVERY_READ_FAILED")
        self.assertEqual(result.get("recovery_no_result_reads", 0), 0)
        self.assertNotEqual(result.get("error_code"), "RESULT_UNRECOVERABLE")

    def test_oversized_recent_response_never_qualifies_as_no_result(self):
        clock = ManualClock()
        service = TextTaskService(
            self.path,
            executor=self.queue,
            clock=clock,
            recovery_reader=lambda _receipt: (_ for _ in ()).throw(
                RuntimeError("recent conversations response exceeds the requested limit")
            ),
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="paid-binding",
            provider_account_identity="paid-account",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        for _ in range(3):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS + 1)

        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["recovery_error_code"], "RECOVERY_READ_FAILED")
        self.assertEqual(result.get("recovery_no_result_reads", 0), 0)
        self.assertNotEqual(result.get("error_code"), "RESULT_UNRECOVERABLE")

    def test_qualified_recovery_backoff_ignores_old_attempts_but_rate_limit_does_not(self):
        clock = ManualClock()

        def missing_reader(_receipt):
            raise ConversationBindingError(
                "original request is absent",
                code="CONVERSATION_BINDING_MISMATCH",
                recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=missing_reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat", recovery_attempt=99,
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        qualified = service.recover("owner", "attempt-1", True)

        self.assertEqual(qualified["recovery_attempt"], 100)
        self.assertEqual(qualified["recovery_no_result_reads"], 1)
        self.assertEqual(
            qualified["recovery_next_at"] - clock(),
            TextTaskService.RECOVERY_BASE_BACKOFF_SECONDS,
        )

        class RateLimitError(RuntimeError):
            status_code = 429

        rate_limit_path = self.path.with_name("rate-limit.sqlite3")
        rate_limit_body = {**self.body, "client_request_id": "rate-limit-attempt"}
        rate_limited = TextTaskService(
            rate_limit_path,
            executor=QueuedExecutor(),
            clock=clock,
            recovery_reader=lambda _receipt: (_ for _ in ()).throw(
                RateLimitError("upstream status=429")
            ),
        )
        rate_limited.submit("owner", rate_limit_body)
        rate_limited._update(
            "owner", "rate-limit-attempt", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat", recovery_attempt=99,
        )

        limited = rate_limited.recover("owner", "rate-limit-attempt", True)

        self.assertEqual(limited["recovery_attempt"], 100)
        self.assertEqual(limited.get("recovery_no_result_reads", 0), 0)
        self.assertEqual(limited["recovery_error_code"], "RECOVERY_RATE_LIMITED")
        self.assertEqual(
            limited["recovery_next_at"] - clock(),
            TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS,
        )

    def test_recovery_distinguishes_transport_rate_limit_and_auth_without_leaking_details(self):
        clock = ManualClock()

        class RateLimitError(RuntimeError):
            status_code = 429
            retry_after = 47

        class AuthError(RuntimeError):
            status_code = 401

        scenarios = (
            ("transport", ConnectionError("proxy token=secret"), "RECOVERY_TRANSPORT_FAILED", None),
            ("rate", RateLimitError("body token=secret"), "RECOVERY_RATE_LIMITED", 47),
            ("auth", AuthError("credential token=secret"), "RECOVERY_AUTH_REQUIRED", None),
        )
        for name, failure, expected_code, expected_retry_after in scenarios:
            with self.subTest(name=name):
                path = self.path.with_name(f"{name}.sqlite3")
                body = {**self.body, "client_request_id": f"{name}-attempt"}
                service = TextTaskService(
                    path,
                    executor=QueuedExecutor(),
                    clock=clock,
                    recovery_reader=lambda _receipt, failure=failure: (_ for _ in ()).throw(failure),
                )
                service.submit("owner", body)
                service._update(
                    "owner", f"{name}-attempt", status="unknown",
                    error_code="CONVERSATION_OUTCOME_UNKNOWN",
                    provider_binding_id="binding", provider_account_identity="account",
                    conversation_id="chat",
                )

                result = service.recover("owner", f"{name}-attempt")

                self.assertEqual(result["recovery_error_code"], expected_code)
                self.assertEqual(result.get("recovery_retry_after_seconds"), expected_retry_after)
                if expected_retry_after is not None:
                    self.assertEqual(result["recovery_next_at"] - clock(), expected_retry_after)
                self.assertNotIn(b"token=secret", path.read_bytes())

    def test_unrecoverable_opt_in_does_not_count_running_or_read_failures(self):
        clock = ManualClock()
        results = iter([
            {"status": "running", "recovery_reason": "REQUEST_RESULT_INCOMPLETE"},
            RuntimeError("network unavailable"),
            {"status": "running", "recovery_reason": "REQUEST_RESULT_INCOMPLETE"},
        ])

        def reader(_receipt):
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        for delay in (31, 61, 121):
            result = service.recover("owner", "attempt-1", True)
            self.assertEqual(result["status"], "unknown")
            self.assertEqual(result.get("recovery_no_result_reads", 0), 0)
            clock.advance(delay)

    def test_slow_missing_conversation_scan_persists_progress_across_restart(self):
        recovery_clock = ManualClock()

        class ScanClock:
            value = 0.0

            @classmethod
            def monotonic(cls):
                return cls.value

            @classmethod
            def advance(cls, seconds):
                cls.value += seconds

        class SlowBackend:
            def __init__(self):
                self.list_calls = 0
                self.detail_calls = []

            def _list_recent_conversations(self, *, offset, **_kwargs):
                self.list_calls += 1
                ScanClock.advance(1.5)
                update_time = 1100 if offset == 0 else 900
                return [
                    {
                        "id": f"conversation-{offset + index}",
                        "update_time": update_time - index,
                    }
                    for index in range(20)
                ]

            def _get_conversation(self, conversation_id, *, timeout_secs, **_kwargs):
                self.detail_calls.append((conversation_id, timeout_secs))
                ScanClock.advance(9.5)
                return {"conversation_id": conversation_id, "mapping": {}}

        backend = SlowBackend()

        def reader(receipt):
            located, _document = ConversationBindingService._locate_text_request_conversation(
                backend, receipt,
            )
            return located

        service = TextTaskService(
            self.path,
            executor=self.queue,
            clock=recovery_clock,
            recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="paid-account",
        )
        recovery_clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        with mock.patch(
            "services.conversation_binding_service.time.monotonic",
            side_effect=ScanClock.monotonic,
        ):
            first = service.recover("owner", "attempt-1", True)
            self.assertEqual(first["status"], "unknown")
            self.assertEqual(
                first["recovery_reason"],
                TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value,
            )
            self.assertEqual(first.get("recovery_no_result_reads", 0), 0)
            self.assertNotIn(RECOVERY_CONVERSATION_SCAN_FIELD, first)
            self.assertEqual(first["recovery_next_at"], recovery_clock() + 30)

            with service._db() as db:
                stored = json.loads(db.execute(
                    "SELECT receipt FROM requests WHERE owner=? AND id=?",
                    ("owner", "attempt-1"),
                ).fetchone()[0])
            self.assertEqual(stored[RECOVERY_CONVERSATION_SCAN_FIELD]["next_index"], 2)

            restarted = TextTaskService(
                self.path,
                executor=QueuedExecutor(),
                clock=recovery_clock,
                recovery_reader=reader,
            )
            result = first
            for _ in range(19):
                recovery_clock.advance(TextTaskService.RECOVERY_BASE_BACKOFF_SECONDS + 1)
                result = restarted.recover("owner", "attempt-1", True)

        # The second persisted page is checked both before and after its next
        # offset is followed; the remaining recovery windows only finish it.
        self.assertEqual(backend.list_calls, 4)
        self.assertEqual(
            [conversation_id for conversation_id, _timeout in backend.detail_calls],
            [f"conversation-{index}" for index in range(40)],
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(
            result["recovery_reason"],
            TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value,
        )
        self.assertEqual(result["recovery_no_result_reads"], 1)
        self.assertNotIn(RECOVERY_CONVERSATION_SCAN_FIELD, result)
        with restarted._db() as db:
            stored = json.loads(db.execute(
                "SELECT receipt FROM requests WHERE owner=? AND id=?",
                ("owner", "attempt-1"),
            ).fetchone()[0])
        self.assertNotIn(RECOVERY_CONVERSATION_SCAN_FIELD, stored)

    def test_scan_progress_uses_short_delay_but_network_failure_keeps_attempt_backoff(self):
        clock = ManualClock()
        state = {
            "identity": {
                "provider_binding_id": "binding",
                "provider_account_identity": "paid-account",
                "client_conversation_id": "product-gallery",
                "request_message_id": "request-message",
            },
            "conversation_ids": ["conversation-one"],
            "next_offset": 1,
            "coverage_complete": True,
            "time_order_valid": False,
            "last_update_time": None,
            "next_index": 0,
            "matches": [],
        }
        failures = iter([
            ConversationBindingError(
                "budget exhausted",
                code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason=TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value,
                recovery_scan=state,
            ),
            ConversationBindingError(
                "upstream read failed",
                code="RECOVERY_READ_FAILED",
                recovery_scan=state,
            ),
        ])

        def reader(_receipt):
            raise next(failures)

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="paid-account",
            request_message_id="request-message", recovery_attempt=21,
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        progressed = service.recover("owner", "attempt-1", True)
        self.assertEqual(progressed["recovery_next_at"], clock() + 30)
        clock.advance(31)
        failed = service.recover("owner", "attempt-1", True)

        self.assertEqual(
            failed["recovery_next_at"],
            clock() + TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS,
        )
        self.assertEqual(failed["recovery_error_code"], "RECOVERY_READ_FAILED")
        self.assertEqual(failed.get("recovery_no_result_reads", 0), 0)

    def test_missing_text_conversation_requires_replacement_chat(self):
        clock = ManualClock()

        def reader(_receipt):
            raise ConversationBindingError(
                "chat missing", code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason="CONVERSATION_NOT_FOUND",
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="missing-chat", parent_message_id="old-parent",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        for delay in (31, 61, 121):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(delay)

        self.assertEqual(result["error_code"], "RESULT_UNRECOVERABLE")
        self.assertTrue(result["recovery_requires_new_conversation"])
        self.assertEqual(result["provider_binding_id"], "binding")
        self.assertEqual(result["conversation_id"], "missing-chat")
        self.assertEqual(result["parent_message_id"], "old-parent")

    def test_terminal_empty_text_result_is_retryable_but_running_is_not(self):
        clock = ManualClock()
        reasons = iter([
            "REQUEST_RESULT_INCOMPLETE",
            "REQUEST_RESULT_TERMINAL_EMPTY",
            "REQUEST_RESULT_TERMINAL_EMPTY",
            "REQUEST_RESULT_TERMINAL_EMPTY",
        ])

        def reader(_receipt):
            return {"status": "running", "recovery_reason": next(reasons)}

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        for delay in (31, 61, 121, 241):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(delay)

        self.assertEqual(result["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(result["recovery_no_result_reads"], 3)
        self.assertFalse(result["recovery_requires_new_conversation"])

    def test_missing_result_qualifies_but_invalid_mapping_contract_does_not(self):
        clock = ManualClock()
        service = TextTaskService(
            self.path,
            executor=self.queue,
            clock=clock,
            recovery_reader=lambda _receipt: {
                "status": "unknown",
                "recovery_reason": "REQUEST_RESULT_NOT_FOUND",
            },
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        for delay in (31, 61, 121):
            result = service.recover("owner", "attempt-1", True)
            clock.advance(delay)

        self.assertEqual(result["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(result["recovery_no_result_reads"], 3)

        invalid_path = self.path.with_name("invalid-mapping.sqlite3")

        def invalid_reader(_receipt):
            raise ConversationBindingError(
                "conversation mapping is missing or invalid",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )

        invalid_service = TextTaskService(
            invalid_path,
            executor=QueuedExecutor(),
            clock=clock,
            recovery_reader=invalid_reader,
        )
        invalid_body = {**self.body, "client_request_id": "invalid-mapping"}
        invalid_service.submit("owner", invalid_body)
        invalid_service._update(
            "owner", "invalid-mapping", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        for delay in (31, 61, 121):
            invalid_result = invalid_service.recover(
                "owner", "invalid-mapping", True,
            )
            clock.advance(delay)

        self.assertEqual(invalid_result["status"], "unknown")
        self.assertEqual(
            invalid_result["recovery_error_code"],
            "CONVERSATION_BINDING_CONTRACT_INVALID",
        )
        self.assertEqual(invalid_result.get("recovery_no_result_reads", 0), 0)
        self.assertNotEqual(invalid_result.get("error_code"), "RESULT_UNRECOVERABLE")

    def test_missing_anchor_waits_while_current_node_is_active_then_recovers(self):
        clock = ManualClock()
        document = {
            "conversation_id": "chat",
            "current_node": "assistant-running",
            "mapping": {
                "assistant-running": {
                    "message": {
                        "id": "assistant-running",
                        "author": {"role": "assistant"},
                        "status": "in_progress",
                    },
                },
            },
        }
        class Backend:
            def _get_conversation(self, _conversation_id):
                return document

        backend = Backend()

        def actual_reader(receipt):
            return ConversationBindingService._read_text_request_result(backend, receipt)

        service = TextTaskService(
            self.path,
            executor=self.queue,
            clock=clock,
            recovery_reader=actual_reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)

        for _ in range(3):
            active = service.recover("owner", "attempt-1", True)
            self.assertEqual(active["status"], "unknown")
            self.assertEqual(active["recovery_reason"], "REQUEST_RESULT_INCOMPLETE")
            self.assertEqual(active.get("recovery_no_result_reads", 0), 0)
            clock.advance(TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS + 1)

        document["mapping"]["assistant-running"]["message"].update({
            "status": "finished_successfully",
            "end_turn": True,
        })
        for _ in range(3):
            recovered = service.recover("owner", "attempt-1", True)
            clock.advance(TextTaskService.RECOVERY_MAX_BACKOFF_SECONDS + 1)

        self.assertEqual(recovered["status"], "failed")
        self.assertEqual(recovered["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(recovered["recovery_no_result_reads"], 3)

    def test_latest_valid_chat_evidence_clears_an_older_404_marker(self):
        clock = ManualClock()
        reasons = iter([
            "CONVERSATION_NOT_FOUND",
            "REQUEST_MESSAGE_NOT_FOUND",
            "REQUEST_MESSAGE_NOT_FOUND",
        ])

        def reader(_receipt):
            reason = next(reasons)
            raise ConversationBindingError(
                "bounded read has no result", code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason=reason,
            )

        service = TextTaskService(
            self.path, executor=self.queue, clock=clock, recovery_reader=reader,
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        first = service.recover("owner", "attempt-1", True)
        self.assertTrue(first["recovery_requires_new_conversation"])
        clock.advance(31)
        service.recover("owner", "attempt-1", True)
        clock.advance(61)
        final = service.recover("owner", "attempt-1", True)

        self.assertEqual(final["error_code"], "RESULT_UNRECOVERABLE")
        self.assertFalse(final["recovery_requires_new_conversation"])

    def test_default_recovery_does_not_authorize_replacement(self):
        clock = ManualClock()
        service = TextTaskService(
            self.path, executor=self.queue, clock=clock,
            recovery_reader=lambda _receipt: {
                "status": "running", "recovery_reason": "REQUEST_BRANCH_SUPERSEDED",
            },
        )
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding", provider_account_identity="account",
            conversation_id="chat",
        )
        clock.advance(TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1)
        for attempt, delay in enumerate((31, 61, 121), 1):
            result = service.recover("owner", "attempt-1")
            self.assertEqual(result["status"], "failed" if attempt == 3 else "unknown")
            self.assertEqual(result.get("recovery_no_result_reads", 0), attempt)
            clock.advance(delay)

    def test_late_runner_updates_cannot_regress_recovered_success(self):
        clock = ManualClock()

        def reader(receipt):
            return {"status": "succeeded", "content": "fresh", "parent_message_id": "fresh-answer",
                    "binding_status": "bound"}

        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat", waiting={"reason": "previous_result_unverified"})
        recovered = service.read("owner", "attempt-1")
        self.assertEqual(recovered["status"], "succeeded")
        self.assertIsNone(recovered["error_code"])

        with service.store.connect() as db:
            persisted = service.store.read_receipt(db, "text", "owner", "attempt-1")
        self.assertIsNone(persisted.get("waiting"))

        def stale_update():
            service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                            parent_message_id="stale-answer")

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(stale_update) for _ in range(2)]
            for future in futures:
                future.result(timeout=2)
        final = service.read("owner", "attempt-1")
        self.assertEqual(final["status"], "succeeded")
        self.assertEqual(final["content"], "fresh")
        self.assertEqual(final["parent_message_id"], "fresh-answer")
        self.assertIsNone(final["error_code"])

    def test_expired_old_recovery_cannot_overwrite_newer_success(self):
        clock = ManualClock()
        calls = []
        first_started, release_first = threading.Event(), threading.Event()

        def reader(receipt):
            calls.append(receipt["recovery_attempt"])
            if len(calls) == 1:
                first_started.set()
                release_first.wait(2)
                return {"status": "running"}
            return {"status": "succeeded", "content": "fresh", "conversation_id": "chat",
                    "parent_message_id": "fresh-answer", "binding_status": "bound"}

        service = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id="binding", provider_account_identity="account",
                        conversation_id="chat")
        restarted = TextTaskService(self.path, executor=self.queue, clock=clock, recovery_reader=reader)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                old_read = pool.submit(service.read, "owner", "attempt-1")
                self.assertTrue(first_started.wait(1))
                clock.advance(TextTaskService.RECOVERY_LEASE_SECONDS + 1)
                fresh = restarted.read("owner", "attempt-1")
                self.assertEqual(fresh["status"], "succeeded")
                self.assertEqual(fresh["content"], "fresh")
                release_first.set()
                old_read.result(timeout=2)
        finally:
            release_first.set()
        final = restarted.read("owner", "attempt-1")
        self.assertEqual(final["status"], "succeeded")
        self.assertEqual(final["content"], "fresh")
        self.assertEqual(calls, [1, 2])
        self.assertEqual(len(self.queue.calls), 1, "recovery must not resubmit the original text")

    def test_restart_replays_only_unstarted_requests_with_same_input_and_message_identity(self):
        writes = []
        service = TextTaskService(self.path, lambda body, on_cursor: writes.append(body) or {"content": "ok"}, self.queue)
        first = service.submit("owner", self.body)
        service._update("owner", "attempt-1", _input_ref=None)  # Pre-migration receipt without durable input.
        restarted = TextTaskService(self.path, service.runner, self.queue)
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "not_started")
        with self.assertRaises(ConversationBindingError):
            restarted.submit("owner", {**self.body, "model": "changed"})
        restarted.submit("owner", self.body)
        self.queue.run()  # Old process cannot later run a transferred queued receipt.
        self.assertEqual(writes, [])
        self.queue.run()
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]["_request_message_id"], first["request_message_id"])
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "succeeded")

    def test_running_request_after_restart_remains_unknown_and_never_resubmits(self):
        service = TextTaskService(self.path, executor=self.queue)
        service.submit("owner", self.body)
        service._update("owner", "attempt-1", status="running")
        restarted = TextTaskService(self.path, executor=self.queue)
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "unknown")
        restarted.submit("owner", self.body)
        self.assertEqual(len(self.queue.calls), 1)

    def test_legacy_account_rejection_before_any_chat_reuses_the_original_request(self):
        def rejected(body, on_cursor):
            on_cursor({"provider_binding_id": "wrong-plan", "provider_account_identity": "free"})
            raise ConversationBindingError("bound account cannot serve model")
        service = TextTaskService(self.path, rejected, self.queue)
        original = service.submit("owner", self.body)
        self.queue.run()
        self.assertEqual(service.read("owner", "attempt-1")["status"], "not_started")
        service.runner = lambda body, on_cursor: {"content": "done", "conversation_id": "new-product-chat"}
        service.submit("owner", self.body)
        self.queue.run()
        self.assertEqual(service.read("owner", "attempt-1")["request_message_id"], original["request_message_id"])
        self.assertEqual(service.read("owner", "attempt-1")["status"], "succeeded")
        # Simulate a legacy receipt written by an older owner. The normal
        # update path must reject this kind of late callback after success.
        with service._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", ("owner", "attempt-1")).fetchone()
            legacy_failed = {**json.loads(row[0]), "status": "failed", "error_code": "CONVERSATION_BINDING_UNAVAILABLE"}
            db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?",
                       (json.dumps(legacy_failed), "owner", "attempt-1"))
        self.assertEqual(service.read("owner", "attempt-1")["status"], "failed", "existing chats cannot be reclassified as never sent")

    def test_ready_continuation_precedes_queued_new_products(self):
        executor = ContinuationExecutor(max_workers=1)
        started, finish = threading.Event(), threading.Event()
        order = []
        def run(body):
            order.append(body["id"])
            if body["id"] == "first":
                started.set()
                finish.wait(3)
        try:
            first = executor.submit(run, {"id": "first"})
            self.assertTrue(started.wait(1))
            gallery = executor.submit(run, {"id": "new-gallery"})
            copy = executor.submit(run, {"id": "ready-copy", "conversation_id": "same-chat"})
            finish.set()
            for future in (first, gallery, copy):
                future.result(timeout=3)
            self.assertEqual(order, ["first", "ready-copy", "new-gallery"])
        finally:
            finish.set()
            executor.shutdown()

    def test_prebinding_unavailable_reuses_same_original_request_once(self):
        def runner(body, on_cursor):
            if body["client_request_id"] == "attempt-1":
                raise ConversationBindingError("no account", code="CONVERSATION_BINDING_UNAVAILABLE")
            return {"content": "ok"}
        service = TextTaskService(self.path, runner, self.queue)
        service.submit("owner", self.body)
        service.submit("owner", {**self.body, "client_request_id": "attempt-2"})
        self.queue.run()
        original = service.read("owner", "attempt-1")
        self.assertEqual(original["status"], "not_started")
        with self.assertRaises(ConversationBindingError):
            service.submit("owner", {**self.body, "model": "changed"})
        service.runner = lambda body, on_cursor: {"content": "recovered"}
        service.submit("owner", self.body)
        self.queue.run()
        self.assertEqual(service.read("owner", "attempt-2")["status"], "succeeded")
        self.queue.run()
        recovered = service.read("owner", "attempt-1")
        self.assertEqual(recovered["status"], "succeeded")
        self.assertEqual(recovered["request_message_id"], original["request_message_id"])

    def test_partial_prebinding_identity_does_not_rearm(self):
        service = TextTaskService(self.path, executor=self.queue)
        service.submit("owner", self.body)
        service._update(
            "owner", "attempt-1", status="failed", error_code="CONVERSATION_BINDING_UNAVAILABLE",
            provider_binding_id="binding-only",
        )
        self.assertEqual(service.read("owner", "attempt-1")["status"], "failed")

    def test_slow_upstream_does_not_block_submission_or_readback(self):
        started, finish = threading.Event(), threading.Event()
        def runner(body, on_cursor):
            started.set()
            finish.wait(3)
            return {"content": "ok"}
        with ThreadPoolExecutor(max_workers=1) as executor:
            service = TextTaskService(self.path, runner, executor)
            try:
                service.submit("owner", self.body)
                self.assertTrue(started.wait(1))
                self.assertEqual(service.read("owner", "attempt-1")["status"], "running")
            finally:
                finish.set()

    def test_http_submission_returns_receipt_and_reads_are_owner_scoped(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient
        from unittest import mock
        from api.ai import create_router
        service = TextTaskService(self.path, executor=self.queue)
        app = FastAPI(); app.include_router(create_router())
        with mock.patch("api.ai.text_task_service", service), mock.patch("api.ai.filter_or_log", mock.AsyncMock()), mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}):
            with TestClient(app) as client:
                response = client.post("/api/conversation-bindings/text", json=self.body, headers={"Authorization": "owner"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["status"], "queued")
                self.assertEqual(client.get("/api/conversation-bindings/text-requests/attempt-1", headers={"Authorization": "owner"}).json()["status"], "queued")
                self.assertEqual(client.get("/api/conversation-bindings/text-requests/attempt-1", headers={"Authorization": "other"}).json()["status"], "not_found")
                recovered = client.post(
                    "/api/conversation-bindings/text-requests/attempt-1/recover",
                    json={"allow_unrecoverable_retry": True},
                    headers={"Authorization": "owner"},
                )
                self.assertEqual(recovered.status_code, 200, recovered.text)
                self.assertEqual(recovered.json()["status"], "queued")
        self.assertEqual(len(self.queue.calls), 1)

    def test_http_durable_id_conflict_precedes_enabled_ai_review(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router
        from services import content_filter

        service = TextTaskService(self.path, executor=self.queue)
        app = FastAPI()
        app.include_router(create_router())
        review_response = mock.Mock(status_code=200, text="ALLOW")
        review_response.json.return_value = {
            "choices": [{"message": {"content": "ALLOW"}}],
        }
        review_config = {
            "enabled": True,
            "base_url": "https://review.test",
            "api_key": "review-test-key",
            "model": "review-model",
        }
        original_config = content_filter.config.data
        configured = {**original_config, "ai_review": review_config}
        with (
            mock.patch("api.ai.text_task_service", service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            mock.patch.object(content_filter.config, "data", configured),
            mock.patch("services.content_filter.requests.post", return_value=review_response) as review,
            TestClient(app) as client,
        ):
            first = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json()["status"], "queued")
            self.assertEqual(review.call_count, 1)
            self.assertEqual(len(self.queue.calls), 1)

            same = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
            self.assertEqual(same.status_code, 200, same.text)
            self.assertEqual(same.json()["status"], "queued")
            self.assertEqual(review.call_count, 1, "same durable request reuses its review")
            self.assertEqual(len(self.queue.calls), 1)

            conflict = client.post(
                "/api/conversation-bindings/text",
                json={
                    **self.body,
                    "messages": [{"role": "user", "content": "different input"}],
                },
                headers={"Authorization": "owner"},
            )
            self.assertEqual(conflict.status_code, 409, conflict.text)
            self.assertEqual(
                conflict.json()["detail"]["code"],
                "CONVERSATION_REQUEST_CONFLICT",
            )
            self.assertEqual(review.call_count, 1, "conflict must not call external review")
            self.assertEqual(len(self.queue.calls), 1, "conflict must not schedule execution")

            new_request = client.post(
                "/api/conversation-bindings/text",
                json={**self.body, "client_request_id": "attempt-2"},
                headers={"Authorization": "owner"},
            )
            self.assertEqual(new_request.status_code, 200, new_request.text)
            self.assertEqual(review.call_count, 2)
            self.assertEqual(len(self.queue.calls), 2)

    def test_http_not_started_replay_reschedules_without_another_ai_review(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api.ai import create_router
        from services import content_filter

        app = FastAPI()
        app.include_router(create_router())
        review_response = mock.Mock(status_code=200, text="ALLOW")
        review_response.json.return_value = {
            "choices": [{"message": {"content": "ALLOW"}}],
        }
        configured = {
            **content_filter.config.data,
            "ai_review": {
                "enabled": True,
                "base_url": "https://review.test",
                "api_key": "review-test-key",
                "model": "review-model",
            },
        }
        first_queue = QueuedExecutor()
        first_service = TextTaskService(self.path, executor=first_queue)
        with (
            mock.patch("api.ai.text_task_service", first_service),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            mock.patch.object(content_filter.config, "data", configured),
            mock.patch("services.content_filter.requests.post", return_value=review_response) as review,
            TestClient(app) as client,
        ):
            first = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
        self.assertEqual(first.status_code, 200, first.text)
        original_message_id = first.json()["request_message_id"]
        self.assertEqual(review.call_count, 1)
        self.assertEqual(len(first_queue.calls), 1)

        first_service._update("owner", "attempt-1", _input_ref=None)  # Pre-migration receipt.
        restarted_queue = QueuedExecutor()
        restarted = TextTaskService(self.path, executor=restarted_queue)
        self.assertEqual(restarted.read("owner", "attempt-1")["status"], "not_started")
        with (
            mock.patch("api.ai.text_task_service", restarted),
            mock.patch("api.ai.require_identity", side_effect=lambda token: {"id": token, "role": "admin"}),
            mock.patch.object(content_filter.config, "data", configured),
            mock.patch("services.content_filter.requests.post", return_value=review_response) as review,
            TestClient(app) as client,
        ):
            replay = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
            self.assertEqual(replay.status_code, 200, replay.text)
            self.assertEqual(replay.json()["status"], "queued")
            self.assertEqual(replay.json()["request_message_id"], original_message_id)
            self.assertEqual(review.call_count, 0)
            self.assertEqual(len(restarted_queue.calls), 1)

            conflict = client.post(
                "/api/conversation-bindings/text",
                json={
                    **self.body,
                    "messages": [{"role": "user", "content": "different input"}],
                },
                headers={"Authorization": "owner"},
            )
            self.assertEqual(conflict.status_code, 409, conflict.text)
            self.assertEqual(review.call_count, 0)
            self.assertEqual(len(restarted_queue.calls), 1)

            queued = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
            self.assertEqual(queued.json()["status"], "queued")
            self.assertEqual(review.call_count, 0)
            self.assertEqual(len(restarted_queue.calls), 1)

            restarted._update(
                "owner", "attempt-1", status="succeeded", content="done",
            )
            succeeded = client.post(
                "/api/conversation-bindings/text",
                json=self.body,
                headers={"Authorization": "owner"},
            )
            self.assertEqual(succeeded.json()["status"], "succeeded")
            self.assertEqual(review.call_count, 0)
            self.assertEqual(len(restarted_queue.calls), 1)

    def test_last_user_message_has_the_saved_identity_for_text_and_gallery(self):
        from services.openai_backend_api import OpenAIBackendAPI
        backend = object.__new__(OpenAIBackendAPI)
        backend.text_request_message_id = "request-user-turn"
        for final in ["copy", [{"type": "text", "text": "gallery"}]]:
            rows = backend._api_messages_to_conversation_messages([
                {"role": "user", "content": "previous"}, {"role": "assistant", "content": "old answer"},
                {"role": "user", "content": final}])
            self.assertEqual(rows[-1]["id"], "request-user-turn")
            self.assertEqual(len({row["id"] for row in rows}), 3)

    def test_bad_last_image_is_rejected_before_any_attachment_upload(self):
        from io import BytesIO
        from PIL import Image
        from services.openai_backend_api import InvalidImageInputError, OpenAIBackendAPI
        buffer = BytesIO()
        Image.new("RGB", (2, 2), "pink").save(buffer, format="WEBP")
        good = {"type": "image", "data": buffer.getvalue(), "mime": "image/webp"}
        jpeg = BytesIO()
        Image.new("RGB", (32, 32), "pink").save(jpeg, format="JPEG")
        truncated = jpeg.getvalue()[:-8]
        # This regression must distinguish verification from actual decoding.
        with Image.open(BytesIO(truncated)) as candidate:
            candidate.verify()
        with self.assertRaises(OSError), Image.open(BytesIO(truncated)) as candidate:
            candidate.load()
        backend = object.__new__(OpenAIBackendAPI)
        backend.access_token = "fixture-token"
        backend._upload_image = mock.Mock(return_value={"file_id": "file", "width": 2, "height": 2,
                                                       "file_size": 10, "mime_type": "image/webp", "file_name": "original.webp"})
        for bad in (b'<svg xmlns="http://www.w3.org/2000/svg"/>', b"PRIVATE_INVALID_IMAGE", truncated):
            for separate_message in (False, True):
                with self.subTest(bad=bad[:4], separate_message=separate_message):
                    invalid = {"type": "image", "data": bad, "mime": "image/svg+xml"}
                    messages = [{"role": "user", "content": [good] * 5}]
                    if separate_message:
                        messages.append({"role": "user", "content": [invalid]})
                    else:
                        messages[0]["content"].append(invalid)
                    with self.assertRaises(InvalidImageInputError) as caught:
                        backend._api_messages_to_conversation_messages(messages)
                    self.assertNotIn("PRIVATE", str(caught.exception))
                    backend._upload_image.assert_not_called()
        rows = backend._api_messages_to_conversation_messages([
            {"role": "user", "content": [good] * 5 + [{"type": "text", "text": "original prompt"}]}])
        self.assertEqual(backend._upload_image.call_count, 5)
        self.assertEqual(rows[0]["content"]["parts"][-1], "original prompt")

    def test_invalid_image_is_terminal_unsent_and_does_not_query_upstream_result(self):
        from contextlib import nullcontext
        from services.openai_backend_api import OpenAIBackendAPI
        recovery = mock.Mock(side_effect=AssertionError("no sent result exists"))
        service = TextTaskService(self.path, ConversationBindingService().complete_text, self.queue,
                                  recovery_reader=recovery)
        body = {**self.body, "model": "fixture-text", "provider_binding_id": "binding-a",
                "provider_account_identity": "account-a"}
        validator = object.__new__(OpenAIBackendAPI)
        validator._upload_image = mock.Mock()
        def invalid_events(*args, **kwargs):
            return validator._api_messages_to_conversation_messages([
                {"role": "user", "content": [{"type": "image", "data": b"<svg/>", "mime": "image/svg+xml"}]}])
        backend = mock.Mock()
        with (
            mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account-a"),
            mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="fixture-token"),
            mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()),
            mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend),
            mock.patch("services.conversation_binding_service.conversation_events", side_effect=invalid_events),
        ):
            service.submit("owner", body)
            self.queue.run()
        receipt = service.read("owner", "attempt-1")
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["error_code"], "INVALID_IMAGE_INPUT")
        self.assertEqual(receipt["upstream_outcome"], "not_sent")
        self.assertFalse(receipt["recovery_retryable"])
        self.assertIsNone(receipt["recovery_next_at"])
        self.assertEqual(receipt["original_failure_phase"], "image_input_validation")
        self.assertIs(receipt["upstream_submission_started"], False)
        self.assertIs(receipt["upstream_unfinished"], False)
        backend.get_conversation_parent_message_id.assert_not_called()
        validator._upload_image.assert_not_called()
        restarted = TextTaskService(self.path, executor=self.queue, recovery_reader=recovery)
        self.assertEqual(restarted.read("owner", "attempt-1")["error_code"], "INVALID_IMAGE_INPUT")
        self.assertEqual(restarted.submit("owner", body)["status"], "failed")
        self.assertEqual(self.queue.calls, [])
        recovery.assert_not_called()

        with service.store.connect() as db:
            stored = service.store.read_receipt(db, "text", "owner", "attempt-1")
        for contradiction in ({"_submission_started": True}, {"_submission_started": None},
                              {"_executing": True}, {"_turn_reserved": True}, {"upstream_unfinished": True},
                              {"upstream_submission_started": True}, {"send_count": 1},
                              {"_last_sent_sequence": 1}, {"content": "saved answer"},
                              {"original_failure_phase": None}, {"original_failure_phase": "stream_read"},
                              {"original_exception_category": None}, {"original_exception_category": "transport"},
                              {"recovery_requires_new_conversation": True},
                              {"_execution_timeline": [{"stage": "send_call_started"}]}):
            with self.subTest(contradiction=contradiction):
                self.assertNotIn("upstream_submission_started", service._public({**stored, **contradiction}))

    def test_recovery_requires_this_requests_user_turn_not_previous_answer(self):
        from services.conversation_binding_service import ConversationBindingService
        from unittest import mock
        from contextlib import nullcontext
        backend = mock.Mock()
        previous = {"id": "old-answer", "author": {"role": "assistant"}, "status": "finished_successfully", "end_turn": True,
                    "content": {"content_type": "text", "parts": ["old gallery result"]}}
        backend._get_conversation.return_value = {"conversation_id": "chat", "current_node": "old-answer", "mapping": {"old-answer": {"message": previous}}}
        receipt = {"provider_binding_id": "binding", "provider_account_identity": "account", "client_conversation_id": "copy",
                   "conversation_id": "chat", "request_message_id": "new-user"}
        with mock.patch("services.conversation_binding_service.account_service.get_bound_account_identity", return_value="account"), mock.patch("services.conversation_binding_service.account_service.get_bound_text_access_token", return_value="synthetic"), mock.patch("services.conversation_binding_service.account_service.conversation_binding_lock", return_value=nullcontext()), mock.patch("services.conversation_binding_service.OpenAIBackendAPI", return_value=backend):
            with self.assertRaises(ConversationBindingError):
                ConversationBindingService().read_text_request(receipt)
            backend._get_conversation.return_value = {"conversation_id": "chat", "current_node": "new-answer", "mapping": {
                "new-user": {"parent": "old-answer", "message": {"id": "new-user", "author": {"role": "user"}}},
                "new-answer": {"parent": "new-user", "message": {**previous, "id": "new-answer", "content": {"content_type": "text", "parts": ["new copy"]}}}}}
            result = ConversationBindingService().read_text_request(receipt)
            self.assertEqual(result["content"], "new copy")

    def test_bound_text_keeps_chat_history_while_unbound_behavior_is_unchanged(self):
        from services.openai_backend_api import OpenAIBackendAPI
        backend = object.__new__(OpenAIBackendAPI)
        args = ([{"role": "user", "content": "gallery"}], "gpt-5-6-instant", "UTC")
        self.assertTrue(backend._conversation_payload(*args)["history_and_training_disabled"])
        backend.retain_bound_conversation = True
        self.assertFalse(backend._conversation_payload(*args)["history_and_training_disabled"])

    def test_target_text_high_maps_only_at_conversation_transport_boundary(self):
        from services.openai_backend_api import OpenAIBackendAPI

        backend = object.__new__(OpenAIBackendAPI)
        messages = [{"role": "user", "content": "copy"}]
        target = backend._conversation_payload(
            messages, "gpt-5-6-thinking", "UTC", thinking_effort=" HIGH ",
        )
        self.assertEqual(target["thinking_effort"], "extended")
        self.assertEqual(
            backend._conversation_payload(
                messages, "gpt-5-6-thinking-pro", "UTC", thinking_effort="high",
            )["thinking_effort"],
            "high",
        )

    def test_image_settings_keep_high_unchanged(self):
        from services.config import config
        from services.openai_backend_api import OpenAIBackendAPI

        backend = object.__new__(OpenAIBackendAPI)
        backend.image_upstream_model = "gpt-5-6-thinking"
        with mock.patch.object(type(config), "default_thinking_effort", new_callable=mock.PropertyMock, return_value="high"):
            self.assertEqual(backend._image_model_settings("gpt-image-2"), ("gpt-5-6-thinking", "high"))

    def test_target_transport_mapping_preserves_durable_high_input_and_unknown_receipt(self):
        from services.openai_backend_api import OpenAIBackendAPI

        body = {
            **self.body,
            "model": "gpt-5-6-thinking",
            "thinking_effort": "high",
        }
        service = TextTaskService(
            self.path,
            executor=self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        request_id, request_hash = service._submission_identity("owner", body)
        payload = object.__new__(OpenAIBackendAPI)._conversation_payload(
            body["messages"], body["model"], "UTC", thinking_effort=body["thinking_effort"],
        )
        self.assertEqual(payload["thinking_effort"], "extended")
        self.assertEqual(body["thinking_effort"], "high")
        self.assertEqual(service.submit("owner", body)["status"], "queued")
        self.assertEqual(service._submission_identity("owner", body), (request_id, request_hash))
        service._update(
            "owner", request_id,
            status="unknown",
            error_code="CONVERSATION_OUTCOME_UNKNOWN",
            provider_binding_id="binding",
            provider_account_identity="account",
            conversation_id="conversation",
        )
        restarted = TextTaskService(
            self.path,
            executor=self.queue,
            recovery_reader=lambda _receipt: {"status": "running"},
        )
        self.assertEqual(restarted.read("owner", request_id)["status"], "unknown")
        self.assertEqual(restarted.submit("owner", body)["status"], "unknown")
        self.assertEqual(len(self.queue.calls), 1, "an UNKNOWN receipt must not resubmit")


if __name__ == "__main__":
    unittest.main()
