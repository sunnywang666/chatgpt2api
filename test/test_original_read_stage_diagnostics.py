"""A failed original-result read must reveal where its finite budget went."""
import json
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from services.account_request_pacing import AccountRequestClock, AccountRequestDeadlineExceeded
from services.conversation_binding_service import safe_recovery_read_error
from services.text_task_service import TextTaskService


class OriginalReadStageDiagnosticsTests(unittest.TestCase):
    def test_deadline_before_http_records_local_stage_without_request_or_secret(self):
        clock = AccountRequestClock("original-read-stage-" + uuid.uuid4().hex)
        sent = []
        with self.assertRaises(AccountRequestDeadlineExceeded) as caught:
            clock.request(lambda *_a, **_kw: sent.append(True), "GET",
                          "https://provider/backend-api/conversation/secret-chat",
                          _account_request_deadline_monotonic=time.monotonic() - 1)
        self.assertEqual(sent, [])
        evidence = TextTaskService._generic_recovery_read_error(caught.exception, exact_original_read=True)
        self.assertIn(evidence["read_stage"], {"before_http", "account_wait"})
        self.assertIsNone(evidence["transport_elapsed_secs"])
        self.assertGreaterEqual(evidence["elapsed_secs"], 0)
        self.assertNotIn("secret-chat", json.dumps(evidence))

    def test_transport_timeout_is_distinct_from_local_wait(self):
        clock = AccountRequestClock("original-read-stage-" + uuid.uuid4().hex)
        sent = []

        def timeout(*_args, **_kwargs):
            sent.append(True)
            raise TimeoutError("secret-chat-and-token")

        with self.assertRaises(TimeoutError) as caught:
            clock.request(timeout, "GET", "https://provider/backend-api/conversation/secret-chat",
                          _account_request_deadline_monotonic=time.monotonic() + 10)
        evidence = TextTaskService._generic_recovery_read_error(caught.exception, exact_original_read=True)
        self.assertEqual(len(sent), 1)
        self.assertEqual(evidence["read_stage"], "transport_started")
        self.assertIsNotNone(evidence["transport_elapsed_secs"])
        self.assertNotIn("secret-chat", json.dumps(evidence))
        self.assertNotIn("token", json.dumps(evidence))

    def test_post_transport_account_lock_wait_is_not_network_time(self):
        clock = AccountRequestClock("original-read-stage-" + uuid.uuid4().hex)
        actual_acquire = clock.lock.acquire
        completed = False
        delayed = False

        def acquire(*args, **kwargs):
            nonlocal delayed
            if completed and not delayed:
                delayed = True
                time.sleep(0.2)
            return actual_acquire(*args, **kwargs)

        def fail_immediately(*_args, **_kwargs):
            nonlocal completed
            completed = True
            raise TimeoutError("private transport failure")

        with patch.object(clock.lock, "acquire", side_effect=acquire):
            with self.assertRaises(TimeoutError) as caught:
                clock.request(fail_immediately, "GET",
                              "https://provider/backend-api/conversation/secret-chat",
                              _account_request_deadline_monotonic=time.monotonic() + 10)
        evidence = TextTaskService._generic_recovery_read_error(caught.exception, exact_original_read=True)
        self.assertTrue(delayed)
        self.assertEqual(evidence["read_stage"], "transport_started")
        self.assertLess(evidence["transport_elapsed_secs"], 0.1)
        self.assertGreaterEqual(evidence["elapsed_secs"] - evidence["transport_elapsed_secs"], 0.18)

    def test_pacing_deadline_before_http_is_explicit_account_wait(self):
        clock = AccountRequestClock("original-read-stage-" + uuid.uuid4().hex)
        clock.next_request = time.monotonic() + 5
        clock._save()
        sent = []
        with self.assertRaises(AccountRequestDeadlineExceeded) as caught:
            clock.request(lambda *_a, **_kw: sent.append(True), "GET",
                          "https://provider/backend-api/conversation/secret-chat",
                          _account_request_deadline_monotonic=time.monotonic() + 1)
        evidence = TextTaskService._generic_recovery_read_error(caught.exception, exact_original_read=True)
        self.assertEqual(sent, [])
        self.assertEqual(evidence["read_stage"], "account_wait")
        self.assertIsNone(evidence["transport_elapsed_secs"])

    def test_diagnostic_rejects_unbounded_or_extra_fields(self):
        base = {"phase": "conversation_detail", "category": "timeout", "http_status": None,
                "retry_after_seconds": None, "candidate_ref": None}
        self.assertEqual(safe_recovery_read_error(base), base)
        self.assertIsNone(safe_recovery_read_error({**base, "read_stage": "secret"}))
        self.assertIsNone(safe_recovery_read_error({**base, "elapsed_secs": float("inf")}))
        self.assertIsNone(safe_recovery_read_error({**base, "url": "secret"}))

    def test_timeout_before_account_pacer_is_not_labeled_transport(self):
        evidence = TextTaskService._generic_recovery_read_error(
            TimeoutError("private binding-lock diagnostic"), exact_original_read=True)
        self.assertEqual(evidence["read_stage"], "before_account_request")
        self.assertNotIn("private", json.dumps(evidence))

    def test_recovery_persists_stage_without_changing_unknown_outcome(self):
        class Deferred:
            def submit(self, *_args):
                pass

        with tempfile.TemporaryDirectory() as directory:
            service = TextTaskService(Path(directory) / "tasks.sqlite3", executor=Deferred())
            request_id = "original-read-stage"
            service.submit("owner", {
                "client_request_id": request_id, "client_conversation_id": "same-chat",
                "messages": [{"role": "user", "content": "private original prompt"}],
            })
            service._update("owner", request_id, status="unknown",
                            error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                            _submission_started=True, provider_binding_id="binding",
                            provider_account_identity="account", conversation_id="chat",
                            request_message_id="original-user", recovery_claim_id="claim")
            error = {"phase": "conversation_detail", "category": "timeout", "http_status": None,
                     "retry_after_seconds": None, "candidate_ref": None,
                     "read_stage": "account_wait", "local_wait_secs": 59.5,
                     "transport_elapsed_secs": None, "elapsed_secs": 60.0}
            result = service._finish_recovery("owner", request_id, "claim",
                                              error_code="RECOVERY_READ_FAILED", read_error=error)
            self.assertEqual(result["status"], "unknown")
            with service.store.connect() as db:
                stored = service.store.read_receipt(db, "text", "owner", request_id)
            self.assertEqual(stored["recovery_last_read_error"], error)
            self.assertEqual(stored["upstream_outcome"], "unknown")
            self.assertNotIn("private original prompt", json.dumps(stored["recovery_last_read_error"]))


if __name__ == "__main__":
    unittest.main()
