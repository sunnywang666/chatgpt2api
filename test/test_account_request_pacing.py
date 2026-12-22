import threading
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from services.account_request_pacing import AccountRequestClock
from services import account_request_pacing as pacing
from services.config import config
from services.request_context import current_sender_exact_read, executing
from services.openai_backend_api import OpenAIBackendAPI as _PreparedActualBackend
from test import test_image_thread_continuity as _prepared_images

prepared_authority_runtime = _prepared_images.runtime
_PREPARED_SOURCE = _prepared_images.SOURCE


@pytest.mark.parametrize("poll", [1, 5])
def test_waiting_original_keeps_its_fifo_position_across_other_reads(monkeypatch, poll):
    now = [1000.0]
    clock = AccountRequestClock("synthetic")
    monkeypatch.setattr(pacing.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pacing, "_clock_for_account", lambda _: ("synthetic", clock))
    monkeypatch.setattr(pacing, "account_pacing_snapshot", lambda *a, **kw: {"next_at": now[0]})
    account = {"account_id": "synthetic"}
    old, later = "original-result:old", "original-result:later"

    def reserve(owner, **opts):
        return pacing.reserve_account_original_read(account, owner, **opts)

    def preflight():
        with clock.lock:
            assert clock._ordinary_read_turn("preflight", now[0], 0, deadline=now[0] + 30)

    preflight()
    assert not reserve(old)
    assert not reserve(later, allow_wait_behind=True, max_ticket_wait_seconds=720)
    for tick in range(poll, 66, poll):
        now[0] = 1000.0 + tick
        preflight()
        state = {}
        assert not reserve(old, allow_new=False, diagnostic=state)
        assert state["reason"] == "fifo_not_head" and state["fifo_position"] == 2
        assert not reserve(later, allow_wait_behind=True, max_ticket_wait_seconds=720)
        assert not reserve("original-result:extra")
        assert [e["owner"] for e in clock.ordinary_read_queue] == ["preflight", old, later]
    with clock.lock:
        clock._release_ordinary_read("preflight")
        clock.next_request = now[0] + 60
    assert not reserve(old)
    assert [e["owner"] for e in clock.ordinary_read_queue] == [old, later]
    now[0] += 60
    assert reserve(old)


class Response:
    status_code = 200
    headers = {"x-request-id": "fixture-request"}

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def iter_lines(self):
        yield b'data: {"type":"message"}'


class Context:
    owner = "owner"
    request_id = "request"

    def __init__(self, name):
        self.name = name
        self.released = 0
        self.stages = []

    def before_send(self):
        self.stages.append("before_send")

    def release_turn(self):
        self.released += 1

    def record_stage(self, stage, **fields):
        self.stages.append(stage)

    def log_fields(self):
        return {"model": "gpt-5 fixture", "operation": "text", "source": "key:test"}

    def attempt_timing_fields(self):
        return getattr(self, "_attempt_timing", {})


class LocalAttemptTimingTests(unittest.TestCase):
    def test_attempt_log_separates_wait_guard_marker_and_network_time(self):
        from services import account_request_pacing as pacing
        now = [100.0]
        clock = AccountRequestClock("timing-fixture")
        clock.next_request = 102.0
        context = Context("timing")
        context.claimed_at = 1000099.0
        context._attempt_timing = {"backend_construct_secs": .4, "binding_lock_wait_secs": .6,
                                   "final_guard_writer_wait_secs": .8, "final_guard_transaction_secs": 1.2}
        turn_acquire, clock_acquire = clock.turn_lock.acquire, clock.lock.acquire

        def acquire_turn(*args, **kwargs):
            result = turn_acquire(*args, **kwargs)
            now[0] += .25
            return result

        def acquire_clock(*args, **kwargs):
            result = clock_acquire(*args, **kwargs)
            now[0] += .75
            return result

        def guard():
            now[0] += 3.0

        def stage(name, **fields):
            if name == "send_call_started":
                now[0] += .2

        sent = []

        def send(*args, **kwargs):
            sent.append((args, kwargs))
            now[0] += .4
            return Response()

        with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "time", side_effect=lambda: 1000000 + now[0]), \
             patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(clock.turn_lock, "acquire", side_effect=acquire_turn), \
             patch.object(clock.lock, "acquire", side_effect=acquire_clock), \
             patch.object(context, "before_send", side_effect=guard), \
             patch.object(context, "record_stage", side_effect=stage), \
             patch.object(pacing.logger, "info") as log, executing(context):
            response = clock.request(send, "POST", "https://provider/backend-api/conversation",
                                     json={"model": "test", "secret_fixture": "never-log-input"})
        attempts = [call.args[0] for call in log.call_args_list
                    if call.args[0].get("event") == "account_http_attempt"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(attempts), 1)
        for field, expected in {"turn_wait_secs": .25, "clock_wait_secs": .75,
                                "pace_wait_secs": 1., "send_guard_secs": 3.,
                                "send_marker_secs": .2, "post_guard_to_http_secs": .2,
                                "claim_to_local_start_secs": 1., "claim_to_http_secs": 6.2,
                                "backend_construct_secs": .4, "binding_lock_wait_secs": .6,
                                "final_guard_writer_wait_secs": .8, "final_guard_transaction_secs": 1.2,
                                "headers_elapsed_secs": .4}.items():
            self.assertAlmostEqual(attempts[0][field], expected)
        self.assertNotIn("never-log-input", json.dumps(attempts))

    def test_attempt_log_omits_nonfinite_claim_and_context_timings(self):
        from services import account_request_pacing as pacing
        clock = AccountRequestClock("timing-fixture-nonfinite")
        context = Context("timing")
        context.claimed_at = float("nan")
        context._attempt_timing = {"backend_construct_secs": float("inf"), "binding_lock_wait_secs": -1}
        with patch.object(pacing.logger, "info") as log, executing(context):
            clock.request(lambda *_args, **_kwargs: Response(), "GET", "https://provider/")
        attempt = next(call.args[0] for call in log.call_args_list
                       if call.args[0].get("event") == "account_http_attempt")
        self.assertNotIn("claim_to_local_start_secs", attempt)
        self.assertNotIn("claim_to_http_secs", attempt)
        self.assertNotIn("backend_construct_secs", attempt)
        self.assertNotIn("binding_lock_wait_secs", attempt)


class ResponseReceiptLockTests(unittest.TestCase):
    def test_header_receipt_wait_does_not_block_other_preparation_or_lose_send_floor(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming), tempfile.TemporaryDirectory() as directory, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: .05)), \
                 patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
                path = Path(directory) / "clock.json"
                first_clock = AccountRequestClock("receipt-lock", path)
                entered, release, peer_sent = threading.Event(), threading.Event(), threading.Event()
                peer_done = threading.Event()
                errors, responses, starts = [], [], []

                class WaitingReceipt(Context):
                    def record_stage(self, stage, **fields):
                        if stage == "response_headers_received":
                            entered.set()
                            if not release.wait(3):
                                raise TimeoutError("receipt test was not released")
                        super().record_stage(stage, **fields)

                context = WaitingReceipt("first")
                first_response = Response()

                def send_first(*args, **kwargs):
                    starts.append(time.monotonic())
                    return first_response

                def run_first():
                    try:
                        with executing(context):
                            responses.append(first_clock.request(send_first, "POST",
                                "https://provider/backend-api/conversation", stream=streaming))
                    except BaseException as exc:
                        errors.append(exc)

                def run_peer():
                    try:
                        other = AccountRequestClock("receipt-lock", path)
                        def send(*args, **kwargs):
                            starts.append(time.monotonic())
                            peer_sent.set()
                            return Response()
                        other.request(send, "POST", "https://provider/backend-api/sentinel/chat-requirements",
                                      _account_request_deadline_monotonic=time.monotonic() + 1)
                    except BaseException as exc:
                        errors.append(exc)
                    finally:
                        peer_done.set()

                first = threading.Thread(target=run_first)
                peer = threading.Thread(target=run_peer)
                first.start()
                try:
                    self.assertTrue(entered.wait(2))
                    # The response is not exposed, and its generation capacity
                    # remains reserved, until this receipt write completes.
                    self.assertFalse(responses)
                    self.assertEqual(context.released, 0)
                    peer.start()
                    self.assertTrue(peer_sent.wait(2), "receipt I/O still holds the account clock")
                    self.assertGreaterEqual(starts[1] - starts[0], .045)
                    # The send callback fires before the durable actual-start
                    # correction. Read that floor only after request returns,
                    # while the first response receipt is still blocked.
                    self.assertTrue(peer_done.wait(2))
                    self.assertFalse(errors)
                    restarted = AccountRequestClock("receipt-lock", path)
                    self.assertGreaterEqual(restarted.next_request, starts[1] + .045)
                finally:
                    release.set()
                    first.join(3)
                    if peer.ident is not None:
                        peer.join(3)
                self.assertFalse(errors)
                self.assertEqual(responses, [first_response])
                self.assertEqual(context.stages[:3],
                                 ["before_send", "send_call_started", "response_headers_received"])
                if streaming:
                    self.assertEqual(context.released, 0)
                    list(first_response.iter_lines())
                    self.assertLess(context.stages.index("response_headers_received"),
                                    context.stages.index("first_output"))
                self.assertEqual(context.released, 1)

    def test_429_cooldown_is_durable_before_header_receipt_wait(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
            path = Path(directory) / "clock.json"
            entered, release = threading.Event(), threading.Event()
            errors = []

            class WaitingReceipt(Context):
                def record_limit(self, observed):
                    self.limit = observed

                def record_stage(self, stage, **fields):
                    if stage == "response_headers_received":
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("receipt test was not released")
                    super().record_stage(stage, **fields)

            context = WaitingReceipt("limited")
            limited = Response()
            limited.status_code, limited.headers = 429, {"Retry-After": "123"}

            def run_first():
                try:
                    with executing(context):
                        AccountRequestClock("limited", path).request(lambda *a, **k: limited,
                            "POST", "https://provider/backend-api/conversation")
                except BaseException as exc:
                    errors.append(exc)

            worker = threading.Thread(target=run_first)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                restarted = AccountRequestClock("limited", path)
                self.assertGreater(restarted.cooldown_until - time.monotonic(), 120)
                self.assertEqual(restarted.last_rate_limit_evidence["retry_after_seconds"], 123)
                sent = []
                with self.assertRaises(AccountRequestDeadlineExceeded):
                    restarted.request(lambda *a, **k: sent.append(True), "GET",
                        "https://provider/backend-api/models",
                        _account_request_deadline_monotonic=time.monotonic() + .05)
                self.assertFalse(sent)
            finally:
                release.set()
                worker.join(3)
            self.assertFalse(errors)
            self.assertIn("response_headers_received", context.stages)

    def test_http_retry_after_starts_when_headers_arrive_before_clock_reacquisition(self):
        from services import account_request_pacing as pacing

        now = [10000.0]
        response = Response()
        response.status_code, response.headers = 429, {"Retry-After": "6"}

        def transport_log(entry):
            # The concurrent GET has received its headers. Its caller still
            # needs to rejoin the worker and reconcile under the account clock.
            if entry.get("event") == "account_http_attempt":
                now[0] += 4

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "time", side_effect=lambda: now[0]), \
             patch.object(pacing.logger, "info", side_effect=transport_log):
            path = Path(directory) / "clock.json"
            AccountRequestClock("late-429", path).request(
                lambda *_args, **_kwargs: response, "GET", "https://provider/backend-api/models")
            self.assertEqual(now[0], 10004.0)
            self.assertEqual(AccountRequestClock("late-429", path).cooldown_until, 10006.0)

    def test_header_receipt_failure_closes_original_response_without_resending(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                clock, response, context = AccountRequestClock("receipt-failure"), Response(), Context("failed")
                stages, sent = [], []
                def record(stage, **fields):
                    stages.append(stage)
                    if stage == "response_headers_received":
                        raise OSError("receipt write failed")
                def send(*args, **kwargs):
                    sent.append(True)
                    return response
                with patch.object(context, "record_stage", side_effect=record), executing(context):
                    with self.assertRaises(OSError):
                        clock.request(send, "POST", "https://provider/backend-api/conversation", stream=streaming)
                self.assertEqual(sent, [True])
                self.assertIn("send_call_started", stages)
                self.assertTrue(response.closed)
                self.assertEqual(context.released, 1)
                self.assertTrue(clock.lock.acquire(blocking=False))
                clock.lock.release()


class ReadBurstAndCapacityTests(unittest.TestCase):
    def test_busy_read_slot_does_not_make_ready_post_yield_to_fifo_reader(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_max_inflight", property(lambda _: 1)):
            path = Path(directory) / "clock.json"
            clock = AccountRequestClock("fixture", path)
            first = clock.request(lambda *a, **k: Response(), "GET",
                                  "https://provider/conversation/first", stream=True)
            queued, errors, sent = threading.Event(), [], []

            def queued_read():
                try:
                    AccountRequestClock("fixture", path).request(
                        lambda *a, **k: Response(), "GET", "https://provider/conversation/second",
                        _account_request_deadline_monotonic=time.monotonic() + 2)
                except BaseException as exc:
                    errors.append(exc)

            worker = threading.Thread(target=queued_read)
            worker.start()
            try:
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    if AccountRequestClock("fixture", path).ordinary_read_queue:
                        queued.set()
                        break
                    time.sleep(.01)
                self.assertTrue(queued.is_set())
                self.assertEqual(clock.request(
                    lambda *a, **k: sent.append(True) or Response(), "POST", "https://provider/conversation",
                    _account_request_deadline_monotonic=time.monotonic() + .2).status_code, 200)
                self.assertEqual(sent, [True])
            finally:
                first.close()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])

    def test_stream_close_holds_read_slot_until_async_stream_finishes(self):
        from concurrent.futures import Future
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_max_inflight", property(lambda _: 1)):
            for failed in (False, True):
                with self.subTest(failed=failed):
                    path = Path(directory) / f"clock-{failed}.json"
                    future, released = Future(), threading.Event()
                    response = Response()
                    response.stream_task = future
                    clock = AccountRequestClock("fixture", path)
                    stream = clock.request(lambda *a, **k: response, "GET",
                                           "https://provider/conversation/original", stream=True)
                    stream.close()
                    with clock.lock:
                        self.assertIsNone(clock._try_read_slot())
                    future.add_done_callback(lambda _: released.set())
                    if failed:
                        future.set_exception(OSError("fixture"))
                        self.assertIsInstance(future.exception(), OSError)
                    else:
                        future.set_result(None)
                    self.assertTrue(released.wait(1))
                    with clock.lock:
                        slot = clock._try_read_slot()
                        self.assertIsNotNone(slot)
                        slot.release()

    def test_burst_clock_survives_restart_without_config_credit_grant(self):
        import services.account_request_pacing as pacing
        now, starts = [10000.0], []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "time", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 45)), \
             patch.object(type(config), "account_conversation_read_burst", property(lambda _: 4)):
            path = Path(directory) / "clock.json"
            for _ in range(5):
                AccountRequestClock("fixture", path).request(
                    lambda *a, **k: starts.append(now[0]) or Response(),
                    "GET", "https://provider/conversation/original")
            self.assertEqual(starts[:4], [10000.0] * 4)
            self.assertEqual(starts[4], 10045.0)
            # Reconfiguring an exhausted clock cannot turn debt into a new burst.
            with patch.object(type(config), "account_conversation_read_burst", property(lambda _: 100)):
                AccountRequestClock("fixture", path).request(
                    lambda *a, **k: starts.append(now[0]) or Response(),
                    "GET", "https://provider/conversation/original")
            self.assertEqual(starts[-1], 10090.0)

    def test_archive_preget_patch_ordinary_confirm_scales_without_changing_fifo(self):
        from services import account_request_pacing as pacing
        from services.request_context import guarding_archive
        for interval, expected in ((45, [10000.0, 10000.0, 10045.0, 10090.0]),
                                   (30, [10000.0, 10000.0, 10030.0, 10060.0])):
            with self.subTest(interval=interval), tempfile.TemporaryDirectory() as directory:
                now, sent = [10000.0], []
                with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
                     patch.object(pacing.time, "time", side_effect=lambda: 1700000000 + now[0]), \
                     patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
                     patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                     patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
                     patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: interval)):
                    clock = AccountRequestClock("fixture", Path(directory) / "clock.json")
                    def send(method, url, **_kwargs):
                        sent.append((method, url.rsplit("/", 1)[-1], now[0]))
                        return Response()
                    with guarding_archive(lambda: None, read_owner="archive-work"):
                        clock.request(send, "GET", "https://provider/backend-api/conversation/archive")
                        clock.request(send, "PATCH", "https://provider/backend-api/conversation/archive",
                                      json={"is_archived": True})
                    clock.request(send, "GET", "https://provider/backend-api/conversation/original")
                    with guarding_archive(lambda: None, read_owner="archive-work"):
                        clock.request(send, "GET", "https://provider/backend-api/conversation/archive")
                self.assertEqual([at for _, _, at in sent], expected)
                self.assertEqual([method for method, _, _ in sent], ["GET", "PATCH", "GET", "GET"])

    def test_interval_downgrade_does_not_repay_persisted_read_debt_early(self):
        from services import account_request_pacing as pacing
        now, sent = [10000.0], []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 45)), \
             patch.object(type(config), "account_conversation_read_burst", property(lambda _: 1)):
            path = Path(directory) / "clock.json"
            AccountRequestClock("fixture", path).request(
                lambda *_args, **_kwargs: sent.append(now[0]) or Response(),
                "GET", "https://provider/backend-api/conversation/original")
            with patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 30)):
                AccountRequestClock("fixture", path).request(
                    lambda *_args, **_kwargs: sent.append(now[0]) or Response(),
                    "GET", "https://provider/backend-api/conversation/original")
        self.assertEqual(sent, [10000.0, 10045.0])

    def test_explicit_retry_after_is_preserved_across_reload_without_local_minimum(self):
        from services import account_request_pacing as pacing
        now, sent = [10000.0], []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "time", side_effect=lambda: now[0]), \
             patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
            path = Path(directory) / "clock.json"
            def limited(*_args, **_kwargs):
                sent.append(now[0])
                response = Response()
                response.status_code, response.headers = 429, {"Retry-After": "7"}
                return response
            AccountRequestClock("fixture", path).request(limited, "GET", "https://provider/backend-api/conversation/original")
            reloaded = AccountRequestClock("fixture", path)
            self.assertEqual(reloaded.cooldown_until, 10007.0)
            reloaded.request(limited, "GET", "https://provider/backend-api/conversation/original")
            final = AccountRequestClock("fixture", path)
        self.assertEqual(sent, [10000.0, 10007.0])
        self.assertEqual(final.cooldown_until, 10014.0)
        self.assertEqual(final.rate_failures, 2)

    def test_per_account_inflight_cap_releases_after_transport(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_max_inflight", property(lambda _: 2)):
            path = Path(directory) / "clock.json"
            entered, release, gate = threading.Event(), threading.Event(), threading.Lock()
            active, peak, errors = [0], [0], []

            def send(*args, **kwargs):
                with gate:
                    active[0] += 1
                    peak[0] = max(peak[0], active[0])
                    if active[0] == 2:
                        entered.set()
                try:
                    self.assertTrue(release.wait(3))
                    return Response()
                finally:
                    with gate:
                        active[0] -= 1

            def read():
                try:
                    AccountRequestClock("fixture", path).request(
                        send, "GET", "https://provider/conversation/original",
                        _account_request_deadline_monotonic=time.monotonic() + 4)
                except BaseException as exc:
                    errors.append(exc)

            workers = [threading.Thread(target=read) for _ in range(4)]
            for worker in workers:
                worker.start()
            try:
                self.assertTrue(entered.wait(2))
                time.sleep(.1)
                self.assertEqual(peak[0], 2)
            finally:
                release.set()
                for worker in workers:
                    worker.join(5)
            self.assertEqual(errors, [])
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            self.assertEqual(len(list(path.parent.glob("clock.read-*.lock"))), 2)


class ProductionOrdinaryReadEdgeTests(unittest.TestCase):
    """Exercise the production clock protocol without candidate-only APIs."""

    def setUp(self):
        from types import SimpleNamespace
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = [10000.0]
        self.clock = AccountRequestClock("account", Path(self.tmp.name) / "clock.json")
        self.sent = []
        for item in [
            patch("services.account_request_pacing.time.monotonic", side_effect=lambda: self.now[0]),
            patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + self.now[0]),
            patch("services.account_request_pacing.uuid.uuid4", return_value=SimpleNamespace(hex="original-reader")),
            patch.object(type(config), "account_request_interval_secs", property(lambda _: 1.0)),
            patch.object(type(config), "account_message_interval_secs", property(lambda _: 0.0)),
            patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60.0)),
        ]:
            item.start()
            self.addCleanup(item.stop)

    def book(self, delay=0):
        # Caller already holds the existing clock in the nested callback cases.
        self.assertTrue(self.clock._ordinary_read_turn("original-reader", self.now[0], delay))

    def send(self, method, url, **kwargs):
        self.sent.append((method, url.rsplit("/", 1)[-1], self.now[0]))
        return Response()

    def original(self):
        return self.clock.request(self.send, "GET", "https://provider/backend-api/conversation/original")

    def advance(self, delay):
        self.now[0] += delay

    def read_on_yield(self, delay):
        if self.clock.ordinary_read_queue:
            self.assertFalse(self.clock.lock.locked())
            self.original()
        self.advance(delay)

    def _held(self):
        from unittest.mock import Mock
        from services.pool_admission import ExecutionContext
        admission = Mock(CLAIM_SECONDS=300, _stop=threading.Event(), _worker_lock=threading.Lock())
        admission.clock.side_effect = lambda: self.now[0]
        admission.before_send.return_value = None
        ctx = ExecutionContext(admission, "text", "owner", "turn", "claim", claimed_at=self.now[0])
        ctx.held_listing_conversation = ("account", "active")
        ctx.wait_during_preparation = self.advance
        ctx.release_turn = Mock()
        ctx.record_stage = Mock()
        ctx.log_fields = lambda: {}
        return ctx

    def _competing_read(self, delay, ready_at, owner):
        self.advance(delay)
        if self.now[0] < ready_at or self.sent or self.now[0] >= ready_at + 90:
            return
        # A separate process wakes first at the real account floor.
        peer = AccountRequestClock("account", self.clock.state_path)
        with peer.lock:
            if peer._ordinary_read_turn(owner, self.now[0], 0):
                peer._consume_read(self.now[0])
                self.sent.append(("GET", "other", self.now[0]))
                peer._release_ordinary_read(owner)

    def test_held_read_and_next_preflight_keep_first_available_credit(self):
        # Observed local waits were 144.69s (reply) and 154.13s (preflight).
        # In both cases another reader consumed the first 90s interval.
        for sent, delay in ((True, 54.69), (False, 64.13)):
            with self.subTest(sent=sent), patch.object(
                type(config), "account_conversation_read_interval_secs", property(lambda _: 90.)
            ), patch.object(type(config), "account_conversation_read_burst", property(lambda _: 1)):
                self.sent.clear()
                self.now[0] += 500
                ready = self.now[0] + delay
                with self.clock.lock:
                    self.clock.next_conversation_read = ready
                    self.clock.conversation_read_bucket = None
                    self.clock._save()
                with self.clock.lock:
                    ready = self.clock.next_conversation_read  # persisted wall-clock precision
                ctx = self._held()
                ctx._send_committed = sent
                ctx._sender_exact_until = self.now[0] + 300
                ctx.owns_sender_exact_read = Mock(return_value=True)
                ctx.wait_during_preparation = lambda s: self._competing_read(s, ready, "original-reader")
                token = current_sender_exact_read.set((ctx, "identity", "active", "message") if sent else None)
                try:
                    with executing(ctx), patch.object(pacing.time, "sleep", side_effect=ctx.wait_during_preparation):
                        self.clock.request(self.send, "GET", "https://chatgpt.com/backend-api/conversation/active",
                                           _account_request_deadline_monotonic=ready + 200)
                        if not sent:
                            self.clock.request(self.send, "POST", "https://chatgpt.com/backend-api/conversation",
                                               json={"conversation_id": "active"},
                                               _account_request_deadline_monotonic=ready + 5)
                finally:
                    current_sender_exact_read.reset(token)
                expected = [("GET", "active", ready)]
                if not sent:
                    expected.append(("POST", "conversation", ready + 1))
                self.assertEqual(self.sent, expected)
                with patch.object(pacing.time, "sleep", side_effect=self.advance):
                    self.original()
                self.assertEqual(self.sent[-1], ("GET", "original", ready + 90))
                self.assertEqual(self.clock.ordinary_read_queue, [])

    def test_live_waiters_keep_order_and_ordinary_reader_progress_across_restart(self):
        now = self.now[0]
        held = ["held-original-result:" + str(i) for i in range(4)]
        with self.clock.lock:
            self.book()
            for owner in held:
                self.clock._ordinary_read_turn(owner, now, 1)
            self.clock._ordinary_read_turn("original-reader-2", now, 1)
            self.assertEqual([q["owner"] for q in self.clock.ordinary_read_queue],
                             [*held[:3], "original-reader", held[3], "original-reader-2"])
            self.clock._complete_read_turn(held[0])
            self.clock._release_ordinary_read(held[1])  # cancellation spends no credit
            self.clock._complete_read_turn(held[2])
        peer = AccountRequestClock("account", self.clock.state_path)
        with peer.lock:
            self.assertTrue(peer._ordinary_read_turn(held[3], now, 1))
            peer._complete_read_turn(held[3])
        with self.clock.lock:
            self.assertFalse(self.clock._ordinary_read_turn(held[0], now, 1))
            self.assertTrue(self.clock._ordinary_read_turn("original-reader", now, 1))
            self.clock._complete_read_turn("original-reader")
            self.assertEqual([q["owner"] for q in self.clock.ordinary_read_queue],
                             [held[0], "original-reader-2"])
            self.assertTrue(self.clock._ordinary_read_turn("next", now + 32, 0))

    def test_held_sender_cannot_spend_other_readers_credit_during_429(self):
        class Limited(Response):
            status_code = 429
            headers = {"Retry-After": "120"}

        def limited(*args, **kwargs):
            self.send(*args, **kwargs)
            return Limited()

        with executing(self._held()):
            self.clock.request(limited, "GET", "https://chatgpt.com/backend-api/conversation/active")
        self.clock = AccountRequestClock("account", self.clock.state_path)
        with self.clock.lock:
            self.book()
        with executing(self._held()), self.assertRaises(pacing.AccountRequestDeadlineExceeded):
            self.clock.request(self.send, "GET", "https://chatgpt.com/backend-api/conversation/active",
                               _account_request_deadline_monotonic=self.now[0] + 4)
        self.assertEqual(self.sent, [("GET", "active", 10000.)])
        self.assertEqual([q["owner"] for q in self.clock.ordinary_read_queue], ["original-reader"])
        self.assertFalse(self.clock.lock.locked())

    def test_sent_program_exact_read_uses_credit_but_not_history_fifo(self):
        with self.clock.lock:
            self.book(); self.clock.next_conversation_read=10003; self.clock._save()
        ctx=self._held();ctx._send_committed=True
        ctx.admission._stop.set()  # already-sent original may still finish its read
        ctx._sender_exact_until=self.now[0]+300
        ctx.owns_sender_exact_read=Mock(return_value=True)
        marker=current_sender_exact_read.set((ctx,'identity','active','message'))
        try:
            with executing(ctx), patch.object(pacing.time,'sleep',side_effect=self.advance):
                self.clock.request(self.send,'GET','https://chatgpt.com/backend-api/conversation/active',
                                   _account_request_deadline_monotonic=10005)
        finally: current_sender_exact_read.reset(marker)
        self.assertEqual(self.sent,[('GET','active',10003)])
        self.assertEqual([r['owner'] for r in self.clock.ordinary_read_queue],['original-reader'])
        ctx.owns_sender_exact_read.assert_called()

    def test_lost_during_real_floor_wait_demotes_before_http(self):
        with self.clock.lock:
            self.book(); self.clock.next_conversation_read=10002; self.clock._save()
        ctx=self._held();ctx._send_committed=True;ctx._sender_exact_until=self.now[0]+300
        ctx.owns_sender_exact_read=Mock(side_effect=[True,False])
        marker=current_sender_exact_read.set((ctx,'identity','active','message'))
        try:
            with executing(ctx), patch.object(pacing.time,'sleep',side_effect=self.advance), \
                 patch.object(pacing.uuid,'uuid4',return_value=type('U',(),{'hex':'other-reader'})), \
                 self.assertRaises(pacing.AccountRequestDeadlineExceeded):
                self.clock.request(self.send,'GET','https://chatgpt.com/backend-api/conversation/active',
                                   _account_request_deadline_monotonic=10005)
        finally: current_sender_exact_read.reset(marker)
        self.assertEqual(self.sent,[])
        self.assertEqual(ctx.owns_sender_exact_read.call_count,2)

    def test_lost_or_unscoped_context_remains_ordinary(self):
        for mode in ('lost','other_chat','archive','recovery','no_marker'):
            self.now[0]+=100
            self.sent.clear()
            with self.clock.lock: self.book();self.clock._save()
            ctx=self._held();ctx._send_committed=True
            ctx._sender_exact_until=self.now[0]+300
            ctx.owns_sender_exact_read=Mock(return_value=mode!='lost')
            marker=current_sender_exact_read.set(None if mode=='no_marker' else (ctx,'identity','active','message'))
            recovery=pacing.current_original_read_owner.set('recovery' if mode=='recovery' else None)
            archive=pacing.current_archive_guard.set((lambda:None) if mode=='archive' else None)
            try:
                with executing(ctx), patch.object(pacing.time,'sleep',side_effect=self.advance), \
                     patch.object(pacing.uuid,'uuid4',return_value=type('U',(),{'hex':'other-reader'})), \
                     self.assertRaises(pacing.AccountRequestDeadlineExceeded):
                    name='different' if mode=='other_chat' else 'active'
                    self.clock.request(self.send,'GET','https://chatgpt.com/backend-api/conversation/'+name,
                                        _account_request_deadline_monotonic=self.now[0]+3)
            finally:
                pacing.current_archive_guard.reset(archive);pacing.current_original_read_owner.reset(recovery)
                current_sender_exact_read.reset(marker)
            self.assertEqual(self.sent,[])

    def test_held_conversation_preflight_uses_real_read_credit_without_queueing_after_history(self):
        with self.clock.lock:
            self.book()
            self.clock.cooldown_until = 10003
            self.clock.next_conversation_read = 10007
            self.clock._save()
        with executing(self._held()), patch.object(pacing.uuid, "uuid4", return_value=type("U", (), {"hex":"live-query"})):
            self.clock.request(self.send, "GET", "https://chatgpt.com/backend-api/conversation/active",
                               _account_request_deadline_monotonic=10020)
        self.assertEqual(self.sent, [("GET", "active", 10007)])
        self.assertEqual([r["owner"] for r in self.clock.ordinary_read_queue], ["original-reader"])
        self.assertGreater(self.clock.next_conversation_read, 10007)
        with patch.object(pacing.time, "sleep", side_effect=self.advance):
            self.original()
        self.assertEqual(self.sent[-1], ("GET", "original", 10067))

    def test_held_conversation_send_does_not_give_its_ready_edge_to_a_history_poll(self):
        with self.clock.lock:
            self.book()
            self.clock._save()
        ctx = self._held()
        with executing(ctx):
            self.clock.request(self.send, "POST", "https://chatgpt.com/backend-api/conversation",
                               json={"conversation_id": "active"}, _account_request_deadline_monotonic=10005)
        self.assertEqual(self.sent, [("POST", "conversation", 10000)])
        self.assertEqual([r["owner"] for r in self.clock.ordinary_read_queue], ["original-reader"])
        ctx.admission.before_send.assert_called_once()

    def test_held_text_body_and_real_turn_interval_are_both_preserved(self):
        with self.clock.lock:
            self.book()
            self.clock.next_turn = 10004
            self.clock._save()
        sent = []
        def send(method, url, **options):
            sent.append(options)
            return self.send(method, url, **options)
        with executing(self._held()):
            self.clock.request(send, "POST", "https://chatgpt.com/backend-api/conversation",
                               data='{"conversation_id":"active"}', _account_request_conversation="active",
                               _account_request_deadline_monotonic=10009)
        self.assertEqual(self.sent, [("POST", "conversation", 10004)])
        self.assertEqual(sent[0]["data"], '{"conversation_id":"active"}')
        self.assertNotIn("_account_request_conversation", sent[0])
        self.assertEqual([r["owner"] for r in self.clock.ordinary_read_queue], ["original-reader"])

    def test_held_image_prepare_and_send_use_the_same_chat_and_keep_the_archive_reservation(self):
        with self.clock.lock:
            self.book()
            self.clock.archive_read_owner = "reserved"
            self.clock.archive_read_until = 10002
            self.clock._save()
        ctx = self._held()
        ctx.kind = "image"
        with executing(ctx):
            self.clock.request(self.send, "GET", "https://chatgpt.com/backend-api/conversation/active",
                               _account_request_deadline_monotonic=10009)
            for suffix in ("/prepare", ""):
                self.clock.request(self.send, "POST", "https://chatgpt.com/backend-api/f/conversation"+suffix,
                                   json={"conversation_id": "active"}, _account_request_deadline_monotonic=10009)
        self.assertEqual(self.sent, [("GET","active",10002),("POST","prepare",10003),("POST","conversation",10004)])
        self.assertEqual([r["owner"] for r in self.clock.ordinary_read_queue], ["original-reader"])

    def test_held_conversation_does_not_prioritize_another_chat_or_a_recovery_read(self):
        for kind in ("different", "recovery", "other_account", "no_claim"):
            with self.subTest(kind=kind):
                self.now[0] += 100
                ctx = self._held()
                if kind == "other_account":
                    ctx.held_listing_conversation = ("other", "active")
                if kind == "no_claim":
                    ctx.claimed_at = None
                with self.clock.lock:
                    self.book()
                    self.clock._save()
                name = "different" if kind == "different" else "active"
                marker = pacing.current_original_read_owner.set("original-result:old" if kind == "recovery" else None)
                try:
                    with executing(ctx), patch.object(pacing.time, "sleep", side_effect=self.advance), \
                            patch.object(pacing.uuid, "uuid4", return_value=type("U", (), {"hex":"other-reader"})), \
                            self.assertRaises(pacing.AccountRequestDeadlineExceeded):
                        self.clock.request(self.send, "GET", "https://chatgpt.com/backend-api/conversation/"+name,
                                           _account_request_deadline_monotonic=self.now[0]+3)
                finally:
                    pacing.current_original_read_owner.reset(marker)
                self.assertEqual(self.sent, [])

    def test_ready_original_precedes_generic_http_and_preflight(self):
        for method, path, preflight in [
            ("POST", "conversation", False), ("POST", "files", False),
            ("GET", "me", False), ("POST", "conversation", True),
        ]:
            with self.subTest(path=path, preflight=preflight):
                self.now[0] += 100
                self.sent.clear()
                with self.clock.lock:
                    self.book()
                options = ({"_account_request_preflight": lambda read: read(
                    "GET", "https://provider/backend-api/conversation/preflight")} if preflight else {})
                with patch("services.account_request_pacing.time.sleep", side_effect=self.read_on_yield):
                    self.clock.request(self.send, method, "https://provider/backend-api/" + path, **options)
                expected = [("GET", "original")]
                if preflight:
                    expected.append(("GET", "preflight"))
                self.assertEqual([(m, p) for m, p, _ in self.sent], expected + [(method, path)])
                self.assertTrue(all(b[2] - a[2] >= 1 for a, b in zip(self.sent, self.sent[1:])))

    def test_nonconcurrent_upload_yields_when_both_floors_become_due(self):
        with self.clock.lock:
            self.clock.next_request = self.clock.next_conversation_read = 10010
            self.book(10)
            self.clock._save()
        injected = []
        def wait(delay):
            self.assertFalse(self.clock.lock.locked())
            self.advance(delay)
            if not injected:
                injected.append(True)
                self.original()
        # Only the first wait needs to yield; following ordinary HTTP retains
        # production's existing response serialization.
        def first_wait(delay):
            if not injected:
                wait(delay)
            else:
                self.advance(delay)
        with patch("services.account_request_pacing.time.sleep", side_effect=first_wait):
            self.clock.request(self.send, "POST", "https://provider/backend-api/files")
        self.assertEqual(self.sent, [("GET", "original", 10010), ("POST", "files", 10011)])

    def test_read_can_become_due_inside_raw_preflight_callback(self):
        def preflight(read):
            self.assertTrue(self.clock.lock.locked())
            self.book()
            read("GET", "https://provider/backend-api/conversation/preflight")
        with patch("services.account_request_pacing.time.sleep", side_effect=self.read_on_yield):
            self.clock.request(self.send, "POST", "https://provider/backend-api/conversation",
                               _account_request_preflight=preflight)
        self.assertEqual(self.sent, [("GET", "original", 10000), ("GET", "preflight", 10001),
                                    ("POST", "conversation", 10002)])

    def test_post_preflight_wait_yields_to_newly_due_original(self):
        def preflight(read):
            read("GET", "https://provider/backend-api/conversation/preflight")
            self.book(1)
        injected = []
        def wait(delay):
            self.assertFalse(self.clock.lock.locked())
            self.advance(delay)
            if not injected:
                injected.append(True)
                self.original()
        with patch("services.account_request_pacing.time.sleep",
                   side_effect=lambda delay: wait(delay) if not injected else self.advance(delay)):
            self.clock.request(self.send, "POST", "https://provider/backend-api/conversation",
                               _account_request_preflight=preflight)
        self.assertEqual(self.sent, [("GET", "preflight", 10000), ("GET", "original", 10001),
                                    ("POST", "conversation", 10002)])

    def test_read_floor_or_read_cooldown_does_not_block_lawful_upload(self):
        for cooldown in (False, True):
            with self.subTest(cooldown=cooldown):
                self.now[0] += 100
                with self.clock.lock:
                    self.book()
                    if cooldown:
                        self.clock.conversation_read_rate_failures = 1
                        self.clock.last_conversation_read_rate_limit = self.now[0]
                        self.clock.next_conversation_read = 0
                    else:
                        self.clock.next_conversation_read = self.now[0] + 60
                    self.clock._save()
                with patch("services.account_request_pacing.time.sleep", side_effect=AssertionError("no wait")):
                    self.clock.request(self.send, "POST", "https://provider/backend-api/files")
                self.assertEqual(self.sent[-1], ("POST", "files", self.now[0]))

    def test_cancel_and_deadline_leave_original_owner_and_release_locks(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        self.book()
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                context = Context("generic")
                options = {} if cancelled else {"_account_request_deadline_monotonic": self.now[0] + .5}
                error = KeyboardInterrupt if cancelled else AccountRequestDeadlineExceeded
                with executing(context), patch("services.account_request_pacing.time.sleep", side_effect=KeyboardInterrupt), \
                     self.assertRaises(error):
                    self.clock.request(self.send, "POST", "https://provider/backend-api/conversation", **options)
                self.assertEqual(context.released, 1)
                self.assertFalse(self.clock.lock.locked())
                self.assertFalse(self.clock.turn_lock.locked())
                self.assertEqual([e["owner"] for e in self.clock.ordinary_read_queue], ["original-reader"])
                self.assertEqual(self.sent, [])

    def test_cancel_inside_preflight_yield_releases_clock_and_turn(self):
        def preflight(read):
            self.book()
            read("GET", "https://provider/backend-api/conversation/preflight")
        context = Context("generic")
        with executing(context), patch("services.account_request_pacing.time.sleep", side_effect=KeyboardInterrupt), \
             self.assertRaises(KeyboardInterrupt):
            self.clock.request(self.send, "POST", "https://provider/backend-api/conversation",
                               _account_request_preflight=preflight)
        self.assertEqual(context.released, 1)
        self.assertFalse(self.clock.lock.locked())
        self.assertFalse(self.clock.turn_lock.locked())
        self.assertEqual(self.sent, [])
        self.assertEqual(self.clock.ordinary_read_queue[0]["owner"], "original-reader")

    def test_expired_original_pruned_after_restart_without_new_state_fields(self):
        self.book()
        before = set(json.loads(self.clock.state_path.read_text()))
        self.now[0] += 31
        self.clock = AccountRequestClock("account", self.clock.state_path)
        with patch("services.account_request_pacing.time.sleep", side_effect=AssertionError("no wait")):
            self.clock.request(self.send, "POST", "https://provider/backend-api/files")
        after = json.loads(self.clock.state_path.read_text())
        self.assertEqual(set(after), before)
        self.assertEqual(after["ordinary_read_queue"], [])

    def test_archive_patch_readback_then_ordinary_preserve_owner(self):
        from services.request_context import guarding_archive
        self.book(60)
        self.clock.archive_read_owner = "archive"
        self.clock.archive_read_until = self.now[0] + 5
        self.clock._save()
        with guarding_archive(lambda: None, read_owner="archive"), \
             patch("services.account_request_pacing.time.sleep", side_effect=self.advance):
            self.clock.request(self.send, "PATCH", "https://provider/backend-api/conversation/original",
                               json={"is_archived": True})
            self.original()
        self.assertIsNone(self.clock.archive_read_owner)
        self.assertEqual(self.clock.ordinary_read_queue[0]["owner"], "original-reader")
        self.now[0] = 10061
        self.original()
        self.assertEqual(self.sent, [("PATCH", "original", 10000), ("GET", "original", 10001),
                                    ("GET", "original", 10061)])
        self.assertEqual(self.clock.ordinary_read_queue, [])

    def test_archive_read_rechecks_when_waiting_ordinary_reader_finishes_early(self):
        """A stale FIFO lease must not consume this archive GET's whole deadline."""
        from services.request_context import guarding_archive
        self.clock.last_read_was_archive = True
        self.book(60)
        # The preceding archive and this ordinary reader still have burst
        # credit, so once the reader actually starts, the next archive GET is
        # lawful immediately.  The old code slept for its 60-second lease and
        # failed a five-second archive deadline before the reader could run.
        self.clock.conversation_read_bucket = {
            "credit": 2.0, "at": self.now[0], "interval": 60.0, "capacity": 3,
        }
        self.clock._save()

        def yield_to_original(delay):
            self.assertLessEqual(delay, 1.0)
            errors = []
            def run_original():
                try:
                    self.original()
                except BaseException as exc:
                    errors.append(exc)
            worker = threading.Thread(target=run_original)
            worker.start()
            worker.join(1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])
            self.advance(delay)

        with guarding_archive(lambda: None, read_owner="archive-next"), \
             patch.object(type(config), "account_conversation_read_burst", property(lambda _: 3)), \
             patch("services.account_request_pacing.time.sleep", side_effect=yield_to_original):
            self.clock.request(self.send, "GET", "https://provider/backend-api/conversation/archive-next",
                               _account_request_deadline_monotonic=self.now[0] + 5)

        self.assertEqual([(method, name) for method, name, _ in self.sent],
                         [("GET", "original"), ("GET", "archive-next")])
        self.assertLess(self.sent[-1][2], 10005)
        self.assertEqual(self.clock.ordinary_read_queue, [])

    def test_archive_waiter_reloads_another_clock_instances_early_ordinary_release(self):
        """The ProcessMutex reload after a bounded wait observes another worker's release."""
        from services.request_context import guarding_archive
        holder = AccountRequestClock("holder", self.clock.state_path)
        with holder.lock:
            holder.last_read_was_archive = True
            self.assertTrue(holder._ordinary_read_turn("original-reader", self.now[0], 60))
            holder._save()
        waiter = AccountRequestClock("waiter", self.clock.state_path)

        def release_from_other_clock(delay):
            self.assertLessEqual(delay, 1.0)
            releaser = AccountRequestClock("releaser", self.clock.state_path)
            with releaser.lock:
                releaser._release_ordinary_read("original-reader")
            self.advance(delay)

        with guarding_archive(lambda: None, read_owner="archive-next"), \
             patch("services.account_request_pacing.time.sleep", side_effect=release_from_other_clock):
            waiter.request(self.send, "GET", "https://provider/backend-api/conversation/archive-next",
                           _account_request_deadline_monotonic=self.now[0] + 5)

        self.assertEqual(self.sent, [("GET", "archive-next", 10001.0)])
        self.assertEqual(waiter.ordinary_read_queue, [])

    def test_archive_read_rechecks_without_overtaking_other_archive_owner(self):
        """A different archive ticket is dynamic, but its current owner goes first."""
        from services.request_context import guarding_archive
        self.clock.archive_read_owner = "archive-first"
        self.clock.archive_read_until = self.now[0] + 60
        self.clock._save()

        def finish_first_archive(delay):
            self.assertLessEqual(delay, 1.0)
            self.advance(delay)
            # The current owner completed its already-admitted read.  It must
            # appear before this waiter gets its next bounded recheck.
            self.sent.append(("GET", "archive-first", self.now[0]))
            with self.clock.lock:
                self.clock.archive_read_owner = None
                self.clock.archive_read_until = 0.0
                self.clock._save()

        with guarding_archive(lambda: None, read_owner="archive-next"), \
             patch("services.account_request_pacing.time.sleep", side_effect=finish_first_archive):
            self.clock.request(self.send, "GET", "https://provider/backend-api/conversation/archive-next",
                               _account_request_deadline_monotonic=self.now[0] + 5)

        self.assertEqual([(method, name) for method, name, _ in self.sent],
                         [("GET", "archive-first"), ("GET", "archive-next")])

    def test_archive_reservation_recheck_never_credits_or_bypasses_real_read_cooldown(self):
        """A dynamic reservation poll cannot turn a provider cooldown into local credit."""
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        from services.request_context import guarding_archive
        self.clock.archive_read_owner = "archive-first"
        self.clock.archive_read_until = self.now[0] + 60
        self.clock.conversation_read_rate_failures = 1
        self.clock.last_conversation_read_rate_limit = self.now[0]
        self.clock._save()
        credited = []
        with guarding_archive(lambda: None, read_owner="archive-next"), \
             patch("services.account_request_pacing.time.sleep", side_effect=AssertionError("cooldown must not sleep/send")), \
             self.assertRaises(AccountRequestDeadlineExceeded):
            self.clock.request(self.send, "GET", "https://provider/backend-api/conversation/archive-next",
                               _account_request_deadline_monotonic=self.now[0] + 5,
                               _account_request_local_wait=credited.append)
        self.assertEqual(self.sent, [])
        self.assertEqual(credited, [])

    def test_h10_m60_finite_competing_sequence(self):
        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 10.0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 60.0)), \
             patch("services.account_request_pacing.time.sleep", side_effect=self.read_on_yield):
            self.clock.request(self.send, "POST", "https://provider/backend-api/conversation")
            self.now[0] = 10010
            with self.clock.lock:
                self.book()
            self.clock.request(self.send, "POST", "https://provider/backend-api/files")
            self.clock.request(self.send, "POST", "https://provider/backend-api/conversation")
        self.assertEqual(self.sent, [("POST", "conversation", 10000), ("GET", "original", 10010),
                                    ("POST", "files", 10020), ("POST", "conversation", 10060)])

    def test_file_wait_releases_shared_clock_and_honors_a_later_cooldown(self):
        # A file operation used to sleep through a provider backoff while
        # holding the cross-process clock needed to read or extend that floor.
        with self.clock.lock:
            self.clock.limited(120, retry_after_present=True)
        peer = AccountRequestClock("account", self.clock.state_path)
        delays = []

        def progress(delay):
            self.assertLess(len(delays), 2)
            self.assertTrue(peer.lock.acquire(blocking=False))
            try:
                self.assertEqual(peer.cooldown_until, self.now[0] + delay)
                if not delays:
                    peer.limited(180, retry_after_present=True)
            finally:
                peer.lock.release()
            delays.append(delay)
            self.advance(delay)

        with patch("services.account_request_pacing.time.sleep", side_effect=progress):
            self.clock.request(self.send, "POST", "https://provider/backend-api/files")
        self.assertEqual(delays, [120, 60])
        self.assertEqual(self.sent, [("POST", "files", 10180)])
        self.assertFalse(self.clock.lock.locked())

    def test_file_wait_uses_original_deadline_when_another_process_extends_backoff(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        with self.clock.lock:
            self.clock.limited(120, retry_after_present=True)

        def extend(delay):
            peer = AccountRequestClock("account", self.clock.state_path)
            self.assertTrue(peer.lock.acquire(blocking=False))
            try:
                peer.limited(300, retry_after_present=True)
            finally:
                peer.lock.release()
            self.advance(delay)

        with patch("services.account_request_pacing.time.sleep", side_effect=extend):
            with self.assertRaises(AccountRequestDeadlineExceeded):
                self.clock.request(self.send, "POST", "https://provider/backend-api/files",
                                   _account_request_deadline_monotonic=self.now[0] + 150)
        self.assertEqual(self.sent, [])
        self.assertFalse(self.clock.lock.locked())
        self.assertEqual(AccountRequestClock("account", self.clock.state_path).cooldown_until, 10300)

    def test_429_after_original_preserves_global_cooldown_on_restart(self):
        self.book()
        def limited(method, url, **kwargs):
            response = self.send(method, url, **kwargs)
            response.status_code = 429
            response.headers = {"Retry-After": "12"}
            return response
        with patch("services.account_request_pacing.time.sleep", side_effect=self.read_on_yield):
            response = self.clock.request(limited, "POST", "https://provider/backend-api/files")
        self.assertEqual(response.status_code, 429)
        restarted = AccountRequestClock("account", self.clock.state_path)
        self.assertGreaterEqual(restarted.cooldown_until, self.now[0] + 12)
        self.assertEqual(restarted.ordinary_read_queue, [])


class AccountRequestPacingTests(unittest.TestCase):
    def test_retry_connection_window_checked_again_in_io_worker(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import services.account_request_pacing as pacing
        for worker_delay in (6, 15, 20):
            with self.subTest(worker_delay=worker_delay):
                now = [100.]
                fake_time = SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1700000000 + now[0],
                                            sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
                original_thread = threading.Thread
                def delayed_thread(*args, **kwargs):
                    target = kwargs.pop("target")
                    def delayed(*target_args):
                        now[0] += worker_delay
                        target(*target_args)
                    return original_thread(*args, target=delayed, **kwargs)
                with tempfile.TemporaryDirectory() as directory, patch.object(pacing, "time", fake_time), \
                     patch.object(pacing, "config", SimpleNamespace(account_request_interval_secs=0,
                                                                  account_conversation_read_interval_secs=30)), \
                     patch.object(pacing.threading, "Thread", delayed_thread):
                    clock = AccountRequestClock("fixture", Path(directory)/"clock.json")
                    raw = Mock(side_effect=AssertionError("late worker must not start another connection"))
                    with self.assertRaises(pacing.AccountReadRetryBudgetInsufficient):
                        clock.request(raw, "GET", "https://fixture.invalid/conversation/original", timeout=60,
                                      _account_request_deadline_monotonic=115., _account_request_minimum_budget_secs=10.)
                    raw.assert_not_called()
                    self.assertEqual(clock.ordinary_read_queue, [])
                    self.assertFalse(clock.lock.locked())

    def test_zero_http_spacing_preserves_durable_message_and_429_waits(self):
        from services.config import ConfigStore
        import services.account_request_pacing as pacing
        for limited_path in ("/conversation/original", "/backend-api/me"):
            with self.subTest(limited_path=limited_path), tempfile.TemporaryDirectory() as tmp:
                settings_path = Path(tmp) / "config.json"
                settings_path.write_text(json.dumps({"auth-key": "test-only"}))
                settings = ConfigStore(settings_path)
                settings.update({"account_request_interval_secs": 0,
                                 "account_message_interval_secs": 5,
                                 "account_conversation_read_interval_secs": 0})
                path, now, sent = Path(tmp) / "clock.json", [10000.0], []
                def send(method, url, **kwargs):
                    sent.append(now[0])
                    response = Response()
                    if len(sent) == 3:
                        response.status_code = 429
                        response.headers = {"Retry-After": "120"}
                    return response
                def sleep(seconds):
                    now[0] += seconds
                with patch.object(pacing, "config", ConfigStore(settings_path)), \
                     patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
                     patch.object(pacing.time, "time", side_effect=lambda: 1700000000 + now[0]), \
                     patch.object(pacing.time, "sleep", side_effect=sleep):
                    for method, url in (("POST", "/conversation"), ("POST", "/conversation"),
                                        ("GET", limited_path), ("GET", limited_path)):
                        AccountRequestClock("account", path).request(send, method, "https://provider" + url)
                    self.assertEqual(sent, [10000, 10005, 10005, 10125])

    def test_persisted_zero_http_spacing_allows_reads_to_overlap(self):
        from services.config import ConfigStore
        import services.account_request_pacing as pacing
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "config.json"
            settings_path.write_text(json.dumps({"auth-key": "test-only"}))
            settings = ConfigStore(settings_path)
            settings.update({"account_request_interval_secs": 0,
                             "account_message_interval_secs": 5,
                             "account_conversation_read_interval_secs": 0})
            path = Path(tmp) / "clock.json"
            all_entered = threading.Barrier(4)
            errors, responses = [], []
            def send(*args, **kwargs):
                # All four transports must enter before any response returns.
                all_entered.wait(timeout=3)
                return Response()
            def read(index):
                try:
                    responses.append(AccountRequestClock("account", path).request(
                        send, "GET", f"https://provider/conversation/{index}"))
                except BaseException as exc:
                    errors.append(exc)
            with patch.object(pacing, "config", ConfigStore(settings_path)):
                workers = [threading.Thread(target=read, args=(i,)) for i in range(4)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(5)
                self.assertTrue(all(not worker.is_alive() for worker in workers))
                self.assertEqual(errors, [])
                self.assertEqual(len(responses), 4)
                self.assertEqual(AccountRequestClock("account", path).ordinary_read_queue, [])

    def test_account_metadata_does_not_block_original_result_delivery(self):
        init_body = {"gizmo_id": None, "requested_default_model": None,
                     "conversation_id": None, "timezone_offset_min": -480}
        for method, path, body in (
            ("GET", "/backend-api/me", None),
            ("POST", "/backend-api/conversation/init", init_body),
            ("GET", "/backend-api/accounts/check/v4-2023-04-27", None),
        ):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                state = Path(tmp) / "clock.json"
                entered, release, delivered = threading.Event(), threading.Event(), threading.Event()
                errors, sent = [], []
                def send(verb, url, **kwargs):
                    sent.append((verb, url))
                    if url.endswith(path):
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("test metadata was not released")
                    return Response()
                def metadata():
                    try:
                        AccountRequestClock("account", state).request(send, method, "https://provider" + path, json=body)
                    except BaseException as exc:
                        errors.append(exc)
                def read():
                    try:
                        AccountRequestClock("account", state).request(send, "GET", "https://provider/conversation/original")
                        delivered.set()
                    except BaseException as exc:
                        errors.append(exc)
                worker, reader = threading.Thread(target=metadata), threading.Thread(target=read)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    reader.start()
                    self.assertTrue(delivered.wait(1), "slow account metadata blocked original result delivery")
                    self.assertTrue(worker.is_alive())
                finally:
                    release.set()
                    worker.join(4)
                    if reader.ident is not None:
                        reader.join(4)
                self.assertFalse(worker.is_alive() or reader.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(len(sent), 2, "metadata or original result was replayed")

    def test_canonical_bootstrap_releases_clock_after_persisting_floor(self):
        for bootstrap_url in ("https://provider", "https://provider/"):
            for peer_method, peer_path, peer_body in (
                ("POST", "/backend-api/sentinel/chat-requirements/prepare", {"p": "fixture"}),
                ("GET", "/backend-api/conversation/original", None),
            ):
                with self.subTest(bootstrap_url=bootstrap_url, peer_path=peer_path), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: .05)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                    state = Path(tmp) / "clock.json"
                    entered, release, peer_sent = threading.Event(), threading.Event(), threading.Event()
                    errors, starts, persisted_floors = [], [], []

                    def send(method, url, **kwargs):
                        starts.append((method, url, time.monotonic()))
                        if url == bootstrap_url:
                            entered.set()
                            if not release.wait(3):
                                raise TimeoutError("bootstrap was not released")
                        else:
                            persisted_floors.append(AccountRequestClock("account", state).next_request)
                            peer_sent.set()
                        return Response()

                    def bootstrap():
                        try:
                            AccountRequestClock("account", state).request(send, "GET", bootstrap_url)
                        except BaseException as exc:
                            errors.append(exc)

                    def peer():
                        try:
                            AccountRequestClock("account", state).request(
                                send, peer_method, "https://provider" + peer_path, json=peer_body,
                            )
                        except BaseException as exc:
                            errors.append(exc)

                    worker, follower = threading.Thread(target=bootstrap), threading.Thread(target=peer)
                    worker.start()
                    try:
                        self.assertTrue(entered.wait(1))
                        follower.start()
                        self.assertTrue(peer_sent.wait(2), "slow bootstrap blocked the next legal account request")
                        self.assertTrue(worker.is_alive())
                        self.assertEqual(len(starts), 2)
                        self.assertGreaterEqual(starts[1][2] - starts[0][2], .045)
                        self.assertGreaterEqual(persisted_floors[0], starts[0][2] + .045)
                    finally:
                        release.set()
                        worker.join(4)
                        follower.join(4)
                    self.assertFalse(worker.is_alive() or follower.is_alive())
                    self.assertEqual(errors, [])

    def test_buffered_metadata_success_returns_without_reacquiring_busy_clock(self):
        cases = (
            ("GET", "/", None),
            ("GET", "/backend-api/me", None),
            ("GET", "/backend-api/accounts/check/v4-2023-04-27", None),
            ("POST", "/backend-api/conversation/init", {
                "gizmo_id": None, "requested_default_model": None,
                "conversation_id": None, "timezone_offset_min": -480,
            }),
        )
        for method, suffix, body in cases:
            with self.subTest(path=suffix), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)):
                path = Path(tmp) / "clock.json"
                first, other = AccountRequestClock("account", path), AccountRequestClock("account", path)
                entered, release, delivered = threading.Event(), threading.Event(), threading.Event()
                response, responses, errors, calls = Response(), [], [], []

                def send(*args, **kwargs):
                    calls.append(args)
                    entered.set()
                    if not release.wait(3):
                        raise TimeoutError("metadata response was not released")
                    return response

                def read():
                    try:
                        responses.append(first.request(send, method, "https://provider" + suffix, json=body))
                    except BaseException as exc:
                        errors.append(exc)
                    finally:
                        delivered.set()

                worker = threading.Thread(target=read)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    # A distinct instance owns the shared process lock after
                    # the first request's actual-start floor is persisted.
                    with other.lock:
                        other.limited(120, retry_after_present=True)
                        other.ordinary_read_queue = [{"owner": "later-original", "until": time.monotonic() + 150}]
                        other._save()
                        newer_state = path.read_bytes()
                        release.set()
                        self.assertTrue(delivered.wait(1), "received metadata 200 waited for an unrelated clock holder")
                        self.assertEqual(errors, [])
                        self.assertEqual(responses, [response])
                        self.assertFalse(response.closed)
                        self.assertEqual(path.read_bytes(), newer_state, "late 200 overwrote newer cooldown or FIFO")
                finally:
                    release.set()
                    worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(len(calls), 1)

    def test_claimed_text_preparation_continues_during_another_tasks_io(self):
        paths = (("/sentinel/chat-requirements/prepare", {"p": "own-proof"}),
                 ("/sentinel/chat-requirements/finalize", {"prepare_token": "own-token",
                                                         "proof_token": "", "turnstile_token": ""}),
                 ("/conversation", None))
        for path, body in paths:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: .05)), \
                 patch.object(type(config), "account_message_interval_secs", property(lambda _: .1)):
                state = Path(tmp) / "clock.json"
                first, second = Context("first"), Context("second")
                first.native_text_turn = second.native_text_turn = True
                entered, release = threading.Event(), threading.Event()
                starts, errors = [], []
                base = "https://chatgpt.com/backend-api"
                def send(method, url, **kwargs):
                    starts.append(time.monotonic())
                    if url == base + path:
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("test transport still blocked")
                    return Response()

                def first_task():
                    try:
                        with executing(first):
                            opts = {"json": body} if body else {"stream": True, "_account_request_model": "gpt"}
                            result = AccountRequestClock("account", state).request(send, "POST", base + path, **opts)
                            result.close()
                    except BaseException as exc:
                        errors.append(exc)
                sender = threading.Thread(target=first_task)
                sender.start()
                try:
                    self.assertTrue(entered.wait(1))
                    with executing(second):
                        AccountRequestClock("account", state).request(send, "GET", "https://chatgpt.com/",
                            _account_request_deadline_monotonic=time.monotonic() + 1)
                    self.assertEqual(len(starts), 2)
                    self.assertGreaterEqual(starts[1] - starts[0], .045)
                    self.assertTrue(sender.is_alive())
                    self.assertEqual(first.stages.count("before_send"), int(body is None))
                    if body is None:
                        self.assertGreaterEqual(AccountRequestClock("account", state).next_turn, starts[0] + .095)
                finally:
                    release.set()
                    sender.join(4)
                self.assertEqual(errors, [])

    def test_unrelated_clock_save_preserves_exact_previous_turn_timestamp(self):
        from services import account_request_pacing as pacing
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(pacing.time, "monotonic", return_value=100.0),
              patch.object(pacing.time, "time", return_value=1100.0) as wall):
            state = Path(tmp) / "clock.json"
            clock = AccountRequestClock("account", state)
            clock.last_turn_started = 99.0
            clock._save()
            first = json.loads(state.read_text())["last_turn_started"]
            self.assertEqual(first, 1099.0)
            clock = AccountRequestClock("account", state)
            # The offset samples can differ across unrelated HTTP completions.
            wall.return_value += .000020
            clock.cooldown_until = 200.0
            clock._save()
            self.assertEqual(json.loads(state.read_text())["last_turn_started"], first)
            clock.last_turn_started = 101.0
            clock._save()
            second = json.loads(state.read_text())["last_turn_started"]
            self.assertEqual(second, 1101.000020)
            wall.return_value += .000030
            clock._save()
            self.assertEqual(json.loads(state.read_text())["last_turn_started"], second)

    def test_next_text_turn_uses_actual_interval_while_previous_headers_are_pending(self):
        from concurrent.futures import ThreadPoolExecutor
        from services import account_request_pacing as pacing
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)),
              patch.object(type(config), "account_message_interval_secs", property(lambda _: .25))):
            state = Path(tmp) / "clock.json"
            first_sent, release_first = threading.Event(), threading.Event()
            waiting, allow_second = threading.Event(), threading.Event()
            starts = []
            real_sleep = time.sleep
            def pause_turn_wait(delay):
                if threading.current_thread().name.startswith("next-turn") and delay > .05:
                    waiting.set()
                    if not allow_second.wait(2):
                        raise TimeoutError("next-turn wait was not released")
                real_sleep(delay)

            def generate(first):
                context = Context("first" if first else "next")
                context.record_limit = context.stages.append
                context.native_text_turn = True
                def send(*_args, **_kwargs):
                    starts.append(time.monotonic())
                    response = Response()
                    if first:
                        first_sent.set()
                        if not release_first.wait(3):
                            raise TimeoutError("first headers were not released")
                        response.status_code, response.headers = 429, {"Retry-After": "120"}
                    return response
                with executing(context):
                    response = AccountRequestClock("account", state).request(
                        send, "POST", "https://chatgpt.com/backend-api/conversation",
                        stream=True, _account_request_model="gpt")
                    response.close()
                    return response.status_code

            with (patch.object(pacing.time, "sleep", side_effect=pause_turn_wait),
                  ThreadPoolExecutor(1) as first_worker,
                  ThreadPoolExecutor(1, thread_name_prefix="next-turn") as second_worker):
                first = first_worker.submit(generate, True)
                try:
                    self.assertTrue(first_sent.wait(1))
                    second = second_worker.submit(generate, False)
                    self.assertTrue(waiting.wait(1), "next turn waited for previous headers")
                    # A turn-specific wait cannot reserve the account for all HTTP.
                    AccountRequestClock("account", state).request(
                        lambda *_a, **_kw: Response(), "GET", "https://chatgpt.com/",
                        _account_request_deadline_monotonic=time.monotonic() + .3)
                    allow_second.set()
                    self.assertEqual(second.result(timeout=2), 200)
                    second_turn = json.loads(state.read_text())["last_turn_started"]
                    self.assertFalse(first.done())
                finally:
                    allow_second.set()
                    release_first.set()
                self.assertEqual(first.result(timeout=2), 429)
            self.assertEqual(len(starts), 2)
            self.assertGreaterEqual(starts[1] - starts[0], .245)
            restarted = AccountRequestClock("account", state)
            self.assertAlmostEqual(json.loads(state.read_text())["last_turn_started"], second_turn, places=5)
            self.assertGreater(restarted.cooldown_until, time.monotonic() + 100)

    def test_noncanonical_root_and_requirements_post_retain_send_fence(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        cases = (
            ("GET", "/?bootstrap=1", None),
            ("GET", "/?", None),
            ("GET", "?", None),
            ("GET", "////", None),
            ("GET", "/backend-api/other", None),
            ("POST", "/", {}),
            ("POST", "/backend-api/sentinel/chat-requirements/prepare", {"p": "fixture"}),
        )
        for method, path_suffix, body in cases:
            with self.subTest(method=method, path=path_suffix), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                state = Path(tmp) / "clock.json"
                entered, release = threading.Event(), threading.Event()
                sent, errors = [], []

                def send(request_method, url, **kwargs):
                    sent.append((request_method, url))
                    entered.set()
                    if not release.wait(3):
                        raise TimeoutError("locked request was not released")
                    return Response()

                def locked_request():
                    try:
                        AccountRequestClock("account", state).request(
                            send, method, "https://provider" + path_suffix, json=body,
                        )
                    except BaseException as exc:
                        errors.append(exc)

                def result_read():
                    try:
                        AccountRequestClock("account", state).request(
                            send, "GET", "https://provider/backend-api/conversation/original",
                            _account_request_deadline_monotonic=time.monotonic() + .05,
                        )
                    except BaseException as exc:
                        errors.append(exc)

                worker, reader = threading.Thread(target=locked_request), threading.Thread(target=result_read)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    reader.start()
                    time.sleep(.1)
                    self.assertEqual(len(sent), 1, "noncanonical root or requirements POST escaped the send fence")
                finally:
                    release.set()
                    worker.join(4)
                    reader.join(4)
                self.assertFalse(worker.is_alive() or reader.is_alive())
                self.assertEqual(len(sent), 1)
                self.assertEqual(len(errors), 1)
                self.assertIsInstance(errors[0], AccountRequestDeadlineExceeded)

    def test_waiting_fifo_reader_rechecks_at_fractional_http_pace(self):
        for http_interval, expected_wait in ((.1, .1), (.5, .5), (5, 1)):
            with self.subTest(http_interval=http_interval):
                now = [10000.0]
                sent, sleeps = [], []
                clock = AccountRequestClock("account")
                clock.ordinary_read_queue = [{"owner": "earlier", "until": 10030}]
                def sleep(seconds):
                    sleeps.append(seconds)
                    self.assertEqual(sent, [], "later reader bypassed the queued owner")
                    self.assertEqual(clock.ordinary_read_queue[0]["owner"], "earlier")
                    # The earlier reader takes its turn while this caller waits.
                    with clock.lock:
                        clock._release_ordinary_read("earlier")
                    now[0] += seconds
                with patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
                     patch("services.account_request_pacing.time.sleep", side_effect=sleep), \
                     patch.object(type(config), "account_request_interval_secs", property(lambda _: http_interval)), \
                     patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                    clock.request(lambda *a, **k: sent.append(now[0]) or Response(),
                                  "GET", "https://provider/conversation/original")
                self.assertEqual(sleeps, [expected_wait])
                self.assertEqual(sent, [10000 + expected_wait])
                self.assertEqual(clock.ordinary_read_queue, [])

    def test_metadata_preserves_read_queue_and_persisted_http_floor(self):
        now = [10000.0]
        sent = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 2)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            path = Path(tmp) / "clock.json"
            clock = AccountRequestClock("account", path)
            clock.next_conversation_read = 10300
            clock.ordinary_read_queue = [{"owner": "waiting-original", "until": 10300}]
            clock.archive_read_owner, clock.archive_read_until = "archive", 10200
            clock._save()
            def sleep(seconds):
                # Another clock instance can inspect/admit work during pacing;
                # only the network-start reservation needs the process lock.
                other = AccountRequestClock("account", path)
                self.assertTrue(other.lock.acquire(blocking=False))
                other.lock.release()
                now[0] += seconds
            with patch("services.account_request_pacing.time.sleep", side_effect=sleep):
                for endpoint in ("me", "accounts/check/v4-2023-04-27"):
                    AccountRequestClock("account", path).request(
                        lambda *a, **kw: sent.append(now[0]) or Response(),
                        "GET", "https://provider/backend-api/" + endpoint)
            self.assertEqual(sent, [10000, 10002])
            restored = AccountRequestClock("account", path)
            self.assertAlmostEqual(restored.next_request, 10004, delta=1e-6)
            self.assertEqual(restored.next_conversation_read, 10300)
            self.assertEqual(restored.ordinary_read_queue, [{"owner": "waiting-original", "until": 10300}])
            self.assertEqual(restored.archive_read_owner, "archive")
            self.assertEqual(restored.archive_read_until, 10200)

    def test_late_metadata_or_result_does_not_erase_concurrent_429(self):
        for slow_path, limited_path, scope in (
            ("/", "/conversation/original", "conversation_read"),
            ("/backend-api/me", "/conversation/original", "conversation_read"),
            ("/conversation/original", "/backend-api/me", "account"),
            ("/backend-api/accounts/check/v4-2023-04-27", "/backend-api/me", "account"),
        ):
            with self.subTest(slow_path=slow_path, limited_path=limited_path), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                path = Path(tmp) / "clock.json"
                entered, release = threading.Event(), threading.Event()
                errors = []
                def send(method, url, **kwargs):
                    response = Response()
                    if url.endswith(slow_path):
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("concurrent account request remained serialized")
                    else:
                        response.status_code = 429
                        response.headers = {}
                    return response
                def slow():
                    try:
                        AccountRequestClock("account", path).request(send, "GET", "https://provider" + slow_path)
                    except BaseException as exc:
                        errors.append(exc)
                worker = threading.Thread(target=slow)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    AccountRequestClock("account", path).request(send, "GET", "https://provider" + limited_path)
                    before = json.loads(path.read_text())
                finally:
                    release.set()
                    worker.join(4)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                after = json.loads(path.read_text())
                self.assertEqual(after["last_rate_limit_evidence"]["scope"], scope)
                for field in ("rate_failures", "conversation_read_rate_failures", "last_rate_limit_evidence"):
                    self.assertEqual(after[field], before[field])
                for field in ("cooldown_until", "next_conversation_read"):
                    self.assertGreaterEqual(after[field], before[field] - .001)

    def test_non_metadata_init_or_write_retains_send_fence(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        for endpoint, body in (
            ("/backend-api/conversation/init", {"conversation_id": "existing"}),
            ("/backend-api/conversation/init", {"gizmo_id": None, "requested_default_model": None,
                                              "conversation_id": None, "timezone_offset_min": -480,
                                              "prompt": "an actual operation"}),
            ("/backend-api/files", {}),
        ):
            with self.subTest(endpoint=endpoint, body=body), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                path = Path(tmp) / "clock.json"
                entered, release = threading.Event(), threading.Event()
                errors, sent = [], []
                def send(method, url, **kwargs):
                    sent.append(method)
                    entered.set()
                    if not release.wait(3):
                        raise TimeoutError("test write was not released")
                    return Response()
                def write():
                    try:
                        AccountRequestClock("account", path).request(send, "POST", "https://provider" + endpoint, json=body)
                    except BaseException as exc:
                        errors.append(exc)
                read_errors, deadline_set = [], threading.Event()
                deadline = [0.0]
                def read():
                    try:
                        deadline[0] = time.monotonic() + .05
                        deadline_set.set()
                        AccountRequestClock("account", path).request(send, "GET", "https://provider/conversation/original",
                            _account_request_deadline_monotonic=deadline[0])
                    except BaseException as exc:
                        read_errors.append(exc)
                worker, reader = threading.Thread(target=write), threading.Thread(target=read)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    reader.start()
                    self.assertTrue(deadline_set.wait(1))
                    # Deadline cleanup can wait for the write's lock. Keep the
                    # lock owner controlled here, rather than waiting for the
                    # reader to finish before releasing that same owner.
                    time.sleep(max(0, deadline[0] - time.monotonic()) + .05)
                    self.assertEqual(sent, ["POST"])
                finally:
                    release.set()
                    worker.join(4)
                    if reader.ident is not None:
                        reader.join(4)
                self.assertFalse(worker.is_alive() or reader.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(len(read_errors), 1)
                self.assertIsInstance(read_errors[0], AccountRequestDeadlineExceeded)
                self.assertEqual(sent, ["POST"])

    def test_fractional_http_floor_preserves_model_floor_and_retry_after(self):
        now = [10000.0]
        sent = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: .1)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 5)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
            path = Path(tmp) / "clock.json"

            def send(method, url, **kwargs):
                sent.append((method, now[0]))
                response = Response()
                if url.endswith("/limited"):
                    response.status_code = 429
                    response.headers = {"Retry-After": "30"}
                return response

            # A new clock instance must keep the fractional persisted floor.
            for name in ("first", "second"):
                AccountRequestClock("account", path).request(send, "GET", "https://provider/conversation/" + name)
            # Persisted wall-clock floats lose sub-microsecond precision.
            self.assertAlmostEqual(sent[1][1] - sent[0][1], .1, delta=1e-6)
            for _ in range(2):
                AccountRequestClock("account", path).request(send, "POST", "https://provider/conversation")
            self.assertGreaterEqual(sent[3][1] - sent[2][1], 5)
            AccountRequestClock("account", path).request(send, "GET", "https://provider/conversation/limited")
            AccountRequestClock("account", path).request(send, "GET", "https://provider/conversation/recovered")
            self.assertGreaterEqual(sent[-1][1] - sent[-2][1], 30)

    def test_attachment_lookup_keeps_http_pace_without_consuming_conversation_read_turn(self):
        now = [10000.0]
        sent = []
        with patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 1)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            clock = AccountRequestClock("account")
            clock.next_request = 10001
            clock.next_conversation_read = 10060
            def send(method, url, **kwargs):
                sent.append(now[0])
                return Response()
            url = "https://provider/backend-api/conversation/c/attachment/a/download"
            clock.request(send, "GET", url)
            self.assertEqual(sent, [10001])
            self.assertEqual(clock.next_conversation_read, 10060)
            clock.cooldown_until = 10010
            clock.request(send, "GET", url)
            self.assertEqual(sent, [10001, 10010])
            self.assertEqual(clock.next_conversation_read, 10060)

    def test_later_result_reader_cannot_overtake_waiting_reader(self):
        now = [10000.0]
        a_waiting, b_waiting, release_a, release_b = (threading.Event() for _ in range(4))
        b_decided, a_sent = threading.Event(), threading.Event()
        sent, errors = [], []
        sleeps = {"earlier": 0, "later": 0}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            path = Path(tmp) / "clock.json"
            earlier = AccountRequestClock("account", path)
            earlier.next_conversation_read = 10060
            earlier._save()
            later = AccountRequestClock("account", path)

            def send(method, url, **kwargs):
                name = url.rsplit("/", 1)[-1]
                sent.append((name, now[0]))
                (a_sent if name == "earlier" else b_decided).set()
                return Response()

            def sleep(seconds):
                name = threading.current_thread().name
                sleeps[name] += 1
                if sleeps[name] == 1:
                    (a_waiting if name == "earlier" else b_waiting).set()
                    if not (release_a if name == "earlier" else release_b).wait(2):
                        raise TimeoutError("reader was not released")
                elif name == "later":
                    b_decided.set()
                    if not a_sent.wait(2):
                        raise TimeoutError("earlier reader was starved")
                    now[0] = 10120
                else:
                    # The earlier caller may reacquire the file lock after its
                    # response while the later caller is persisting its turn.
                    # Yield for that OS-lock retry without moving the shared
                    # synthetic clock beyond the two explicitly released turns.
                    threading.Event().wait(0.001)

            def read(clock, name):
                try:
                    clock.request(send, "GET", "https://provider/conversation/" + name)
                except BaseException as exc:
                    errors.append(exc)

            with patch("services.account_request_pacing.time.sleep", side_effect=sleep):
                a = threading.Thread(target=read, args=(earlier, "earlier"), name="earlier")
                b = threading.Thread(target=read, args=(later, "later"), name="later")
                a.start()
                try:
                    self.assertTrue(a_waiting.wait(1))
                    b.start()
                    self.assertTrue(b_waiting.wait(1))
                    now[0] = 10060
                    release_b.set()  # The later caller wins the OS lock race.
                    self.assertTrue(b_decided.wait(1))
                    self.assertEqual(sent, [], "later reader stole the earlier reader's turn")
                finally:
                    release_a.set()
                    release_b.set()
                    a.join(3)
                    if b.ident is not None:
                        b.join(3)
            self.assertFalse(a.is_alive() or b.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(sent, [("earlier", 10060), ("later", 10120)])
            self.assertEqual(AccountRequestClock("account", path).ordinary_read_queue, [])

    def test_original_reads_overlap_without_holding_generation_send_lock(self):
        from services.request_context import current_request
        entered, release = threading.Event(), threading.Event()
        calls, errors = [], []
        context = Context("first-read")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
            path = Path(tmp) / "clock.json"
            first = AccountRequestClock("account", path)
            second = AccountRequestClock("account", path)
            def send(method, url, **kwargs):
                calls.append((method, url.rsplit("/", 1)[-1], current_request.get()))
                if url.endswith("/first"):
                    entered.set()
                    if not release.wait(2):
                        raise TimeoutError("concurrent read/send remained blocked")
                return Response()
            def read():
                try:
                    with executing(context):
                        first.request(send, "GET", "https://provider/conversation/first")
                except BaseException as exc:
                    errors.append(exc)
            worker = threading.Thread(target=read)
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                second.request(send, "GET", "https://provider/conversation/second")
                second.request(send, "POST", "https://provider/conversation")
                self.assertTrue(worker.is_alive(), "first read must still be receiving")
            finally:
                release.set()
                worker.join(3)
            self.assertEqual(errors, [])
            self.assertEqual([(m, name) for m, name, _ in calls],
                             [("GET", "first"), ("GET", "second"), ("POST", "conversation")])
            self.assertIs(calls[0][2], context)
            self.assertEqual(AccountRequestClock("account", path).ordinary_read_queue, [])

    def test_late_original_read_success_preserves_other_read_cooldown(self):
        for retry_after in (None, "120"):
            with self.subTest(retry_after=retry_after), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                path = Path(tmp) / "clock.json"
                first, second = AccountRequestClock("account", path), AccountRequestClock("account", path)
                entered, release = threading.Event(), threading.Event()
                errors = []
                def send(method, url, **kwargs):
                    response = Response()
                    if url.endswith("/first"):
                        entered.set()
                        if not release.wait(2):
                            raise TimeoutError("second read remained serialized")
                    else:
                        response.status_code = 429
                        response.headers = {} if retry_after is None else {"Retry-After": retry_after}
                    return response
                def read():
                    try:
                        first.request(send, "GET", "https://provider/conversation/first")
                    except BaseException as exc:
                        errors.append(exc)
                worker = threading.Thread(target=read)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1))
                    second.request(send, "GET", "https://provider/conversation/second")
                    before = json.loads(path.read_text())
                finally:
                    release.set()
                    worker.join(3)
                self.assertEqual(errors, [])
                after = json.loads(path.read_text())
                for field in ("rate_failures", "conversation_read_rate_failures", "last_rate_limit_evidence"):
                    self.assertEqual(after[field], before[field])
                self.assertGreaterEqual(after["cooldown_until"], before["cooldown_until"] - 0.001)
                self.assertGreaterEqual(after["next_conversation_read"], before["next_conversation_read"] - 0.001)
                self.assertEqual(after["last_rate_limit_evidence"]["scope"],
                                 "conversation_read" if retry_after is None else "account")

    def test_read_transport_error_is_joined_and_preserves_newer_reservation(self):
        entered, release = threading.Event(), threading.Event()
        errors = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
            path = Path(tmp) / "clock.json"
            first, second = AccountRequestClock("account", path), AccountRequestClock("account", path)
            def send(method, url, **kwargs):
                entered.set()
                if not release.wait(2):
                    raise AssertionError("other reader could not reserve")
                raise ConnectionError("controlled transport failure")
            def read():
                try:
                    first.request(send, "GET", "https://provider/conversation/first")
                except BaseException as exc:
                    errors.append(exc)
            worker = threading.Thread(target=read)
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                with second.lock:
                    second._ordinary_read_turn("later-reader", time.monotonic(), 60)
                    second.next_conversation_read = time.monotonic() + 60
                    second._save()
            finally:
                release.set()
                worker.join(3)
            self.assertEqual([type(exc) for exc in errors], [ConnectionError])
            reloaded = AccountRequestClock("account", path)
            self.assertGreater(reloaded.next_conversation_read, time.monotonic())
            self.assertEqual([entry["owner"] for entry in reloaded.ordinary_read_queue], ["later-reader"])

    def test_failed_read_floor_save_keeps_lock_and_reconciles_received_limit(self):
        for transport_error in (False, True):
            with self.subTest(transport_error=transport_error), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
                path = Path(tmp) / "clock.json"
                clock, other = AccountRequestClock("account", path), AccountRequestClock("account", path)
                entered, release = threading.Event(), threading.Event()
                response = Response()
                response.status_code, response.headers = 429, {}
                saved, started = clock._save, threading.Thread.start
                failure_injected = False
                lock_was_held = []
                def send(*args, **kwargs):
                    entered.set()
                    if not release.wait(2):
                        raise TimeoutError("floor failure was not injected")
                    acquired = other.lock.acquire(blocking=False)
                    lock_was_held.append(not acquired)
                    if acquired:
                        other.lock.release()
                    if transport_error:
                        raise ConnectionError("controlled transport failure")
                    return response
                def start_and_wait(worker):
                    started(worker)
                    self.assertTrue(entered.wait(1))
                def save():
                    nonlocal failure_injected
                    if entered.is_set() and not failure_injected:
                        failure_injected = True
                        release.set()
                        raise KeyboardInterrupt("controlled caller interruption")
                    saved()
                with patch.object(threading.Thread, "start", start_and_wait), patch.object(clock, "_save", save):
                    with self.assertRaises(KeyboardInterrupt) as caught:
                        clock.request(send, "GET", "https://provider/conversation/original")
                self.assertEqual(lock_was_held, [True])
                self.assertFalse(clock.lock.locked())
                if transport_error:
                    self.assertIsInstance(caught.exception.__cause__, ConnectionError)
                else:
                    self.assertTrue(response.closed)
                    self.assertEqual(AccountRequestClock("account", path).conversation_read_rate_failures, 1)

    def test_read_reacquire_failure_closes_response_without_unlocked_save(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)):
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            response = Response()
            # A received limit still requires durable shared cooldown merging;
            # a buffered 200 now returns without this unnecessary second lock.
            response.status_code = 429
            original = clock.lock.acquire
            acquiring = 0
            def acquire(*args, **kwargs):
                nonlocal acquiring
                acquiring += 1
                if acquiring == 2:
                    raise OSError("controlled clock reload failure")
                return original(*args, **kwargs)
            with patch.object(clock.lock, "acquire", acquire):
                with self.assertRaisesRegex(OSError, "controlled clock reload failure"):
                    clock.request(lambda *a, **kw: response, "GET", "https://provider/conversation/original")
            self.assertTrue(response.closed)
            self.assertFalse(clock.lock.locked())

    def test_crashed_result_reader_expires_after_restart_without_blocking_post(self):
        now, sent = [10000.0], []
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=lambda delay: now.__setitem__(0, now[0] + delay)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            path = Path(tmp) / "clock.json"
            original = AccountRequestClock("account", path)
            original.next_conversation_read = 10060
            with original.lock:
                self.assertTrue(original._ordinary_read_turn("crashed-worker", now[0], 60))
            restarted = AccountRequestClock("account", path)
            def send(method, *args, **kwargs):
                sent.append((method, now[0]))
                return Response()
            restarted.request(send, "POST", "https://provider/conversation")
            restarted.request(send, "GET", "https://provider/conversation/result")
            self.assertEqual([method for method, _ in sent], ["POST", "GET"])
            self.assertEqual(sent[0][1], 10000)
            self.assertAlmostEqual(sent[1][1], 10090, delta=1e-6)
            self.assertEqual(AccountRequestClock("account", path).ordinary_read_queue, [])

    def test_archive_read_booking_survives_restart_and_yields_to_waiting_result(self):
        from services.request_context import guarding_archive
        now = [10000.0]
        sent = []
        injected = [False]
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            path = Path(tmp) / "clock.json"
            original = AccountRequestClock("account", path)
            original.next_conversation_read = now[0] + 60
            with original.lock:
                self.assertTrue(original._reserve_archive_read("old-work-v1", now[0]))
            clock = AccountRequestClock("account", path)
            def send(method, url, **kwargs):
                sent.append((method, url.rsplit("/", 1)[-1], now[0]))
                return Response()
            def advance(seconds):
                self.assertFalse(clock.lock.locked())
                if not injected[0]:
                    injected[0] = True
                    clock.request(send, "POST", "https://provider/conversation",
                                  _account_request_deadline_monotonic=now[0] + .5)
                    now[0] = 10060
                    archive = AccountRequestClock("account", path)
                    with guarding_archive(lambda: None, read_owner="old-work-v1"):
                        archive.request(send, "GET", "https://provider/conversation/archive-first")
                    with archive.lock:
                        self.assertFalse(archive._reserve_archive_read("old-work-v1", now[0]))
                    now[0] = 10065
                else:
                    now[0] += seconds
            with patch("services.account_request_pacing.time.sleep", side_effect=advance):
                clock.request(send, "GET", "https://provider/conversation/result")
                with guarding_archive(lambda: None, read_owner="old-work-v1"):
                    clock.request(send, "GET", "https://provider/conversation/archive-readback")
            self.assertEqual([(m, name) for m, name, _ in sent], [
                ("POST", "conversation"), ("GET", "archive-first"),
                ("GET", "result"), ("GET", "archive-readback")])
            self.assertEqual([at for _, _, at in sent], [10000, 10060, 10120, 10180])

    def test_abandoned_archive_read_booking_expires_without_blocking_post(self):
        now = [10000.0]
        sent = []
        with patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=lambda delay: now.__setitem__(0, now[0] + delay)), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
            clock = AccountRequestClock()
            clock.next_conversation_read = now[0] + 60
            with clock.lock:
                self.assertTrue(clock._reserve_archive_read("abandoned", now[0]))
                self.assertFalse(clock._reserve_archive_read("another-work", now[0]))
            def send(method, *args, **kwargs):
                sent.append((method, now[0]))
                return Response()
            clock.request(send, "POST", "https://provider/conversation")
            clock.request(send, "GET", "https://provider/conversation/result")
            self.assertEqual(sent, [("POST", 10000), ("GET", 10065)])
            clock.next_conversation_read = now[0] + 300
            with clock.lock:
                self.assertFalse(clock._reserve_archive_read("too-late", now[0]))

    def test_archive_attempt_consumes_booking_on_rate_limit_or_transport_error(self):
        from services.request_context import guarding_archive
        for outcome in ("rate_limit", "transport"):
            with self.subTest(outcome=outcome), \
                 patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                 patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 60)):
                clock = AccountRequestClock()
                with clock.lock:
                    self.assertTrue(clock._reserve_archive_read("original", time.monotonic()))
                def send(*args, **kwargs):
                    if outcome == "transport":
                        raise OSError("transport interrupted")
                    response = Response()
                    response.status_code = 429
                    return response
                with guarding_archive(lambda: None, read_owner="original"):
                    if outcome == "transport":
                        with self.assertRaises(OSError):
                            clock.request(send, "GET", "https://provider/conversation/original")
                    else:
                        self.assertEqual(clock.request(send, "GET", "https://provider/conversation/original").status_code, 429)
                        self.assertGreater(clock.next_conversation_read, time.monotonic())
                        self.assertEqual(clock.rate_failures, 0)
                self.assertIsNone(clock.archive_read_owner)
                self.assertFalse(clock.lock.locked())

    def test_waiter_persistence_failure_releases_shared_clock(self):
        clock = AccountRequestClock()
        clock.next_conversation_read = time.monotonic() + 60
        with patch.object(clock, "_save", side_effect=OSError("fixture")), self.assertRaises(OSError):
            clock.request(lambda *a, **k: self.fail("unexpected send"), "GET", "https://provider/conversation/original")
        self.assertFalse(clock.lock.locked())

    def test_conversation_read_floor_survives_restart_and_transport_failure(self):
        now = [10000.0]
        sent = []
        def advance(seconds):
            now[0] += seconds
        def send(method, url, **kwargs):
            sent.append((method, now[0]))
            if len(sent) == 1:
                raise OSError("read outcome unknown")
            return Response()
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=advance), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 1)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 5)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 15)):
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            save = clock._save
            def slow_save():
                advance(.25)
                save()
            clock._save = slow_save
            with self.assertRaises(OSError):
                clock.request(send, "GET", "https://provider/conversation/original")
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            self.assertEqual(clock.ordinary_read_queue, [])
            self.assertGreaterEqual(clock.next_conversation_read, sent[0][1] + 15)
            clock.request(send, "POST", "https://provider/conversation")
            self.assertLess(sent[1][1] - sent[0][1], 15)
            clock.request(send, "GET", "https://provider/conversation/other")
            self.assertGreaterEqual(sent[2][1] - sent[0][1], 15)
            self.assertEqual([s[0] for s in sent], ["GET", "POST", "GET"])

    def test_waiting_conversation_read_does_not_lock_generation_send(self):
        sleeping = threading.Event()
        finish_wait = threading.Event()
        errors = []
        sent = []
        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 15)):
            clock = AccountRequestClock("account")
            clock.next_conversation_read = time.monotonic() + 15
            def sleep_without_holding_lock(seconds):
                sleeping.set()
                if not finish_wait.wait(2):
                    raise TimeoutError("generation was blocked by waiting read")
            def send(method, *args, **kwargs):
                sent.append(method)
                return Response()
            def read():
                try:
                    clock.request(send, "GET", "https://provider/conversation/original")
                except BaseException as exc:
                    errors.append(exc)
            with patch("services.account_request_pacing.time.sleep", side_effect=sleep_without_holding_lock):
                worker = threading.Thread(target=read)
                worker.start()
                try:
                    self.assertTrue(sleeping.wait(1))
                    clock.request(send, "POST", "https://provider/conversation",
                                  _account_request_deadline_monotonic=time.monotonic() + .5)
                    self.assertEqual(sent, ["POST"])
                finally:
                    clock.next_conversation_read = 0
                    finish_wait.set()
                    worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(sent, ["POST", "GET"])

    def test_read_deadline_is_unsent_and_explicit_retry_after_still_cools_generation(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        now = [10000.0]
        sent = []
        def advance(seconds):
            now[0] += seconds
        def send(method, url, **kwargs):
            sent.append((method, now[0]))
            response = Response()
            if method == "GET":
                response.status_code = 429
                response.headers = {"Retry-After": "123"}
            return response
        with tempfile.TemporaryDirectory() as tmp, \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=advance), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 15)):
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            clock.next_conversation_read = now[0] + 15
            with self.assertRaises(AccountRequestDeadlineExceeded):
                clock.request(send, "GET", "https://provider/conversation/original",
                              _account_request_deadline_monotonic=now[0] + 5)
            self.assertEqual(sent, [])
            self.assertFalse(clock.lock.locked())
            self.assertEqual(clock.ordinary_read_queue, [])
            clock.request(send, "GET", "https://provider/conversation/original")
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            self.assertEqual(clock.last_rate_limit_evidence["phase"], "conversation_read")
            clock.request(send, "POST", "https://provider/conversation")
            self.assertGreaterEqual(sent[1][1] - sent[0][1], 123)

    def test_legacy_clock_and_submission_preflight_keep_existing_semantics(self):
        import json
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 15)):
            path = Path(tmp) / "clock.json"
            clock = AccountRequestClock("account", path)
            clock._save()
            old = json.loads(path.read_text())
            del old["next_conversation_read"]
            path.write_text(json.dumps(old))
            clock = AccountRequestClock("account", path)
            self.assertLess(clock.next_conversation_read, time.monotonic())
            clock.next_conversation_read = time.monotonic() + 100
            clock._save()
            sent = []
            clock.request(lambda method, *a, **kw: sent.append(method) or Response(),
                          "POST", "https://provider/conversation",
                          _account_request_deadline_monotonic=time.monotonic() + 1,
                          _account_request_preflight=lambda read: read("GET", "https://provider/conversation/original"))
            self.assertEqual(sent, ["GET", "POST"])

    def test_http_attempt_evidence_counts_preflight_and_send_without_secrets(self):
        with patch("services.account_request_pacing.logger.info") as log, \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
            clock = AccountRequestClock("account-hash")
            response = Response()
            response.headers = {"Set-Cookie": "secret-cookie"}
            clock.request(lambda *a, **kw: response, "POST", "https://provider/conversation?secret-query",
                          json={"messages": ["secret-prompt"]}, headers={"Authorization": "secret-token"},
                          _account_request_preflight=lambda read: read("GET", "https://provider/conversation/secret-id"))
            attempts = [c.args[0] for c in log.call_args_list if c.args[0].get("event") == "account_http_attempt"]
            self.assertEqual([(e["method"], e["phase"], e["status_code"]) for e in attempts],
                             [("GET", "conversation_preflight", 200), ("POST", "conversation", 200)])
            self.assertNotIn("secret-", repr(attempts))
            self.assertTrue(all(e["started_at"] > 0 and e["headers_elapsed_secs"] >= 0 for e in attempts))

    def test_http_attempt_evidence_records_transport_failure_but_not_unsent_deadline(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        with patch("services.account_request_pacing.logger.info") as log:
            clock = AccountRequestClock("account-hash")
            def fail(*args, **kwargs):
                raise OSError("secret-transport-detail")
            with self.assertRaises(OSError):
                clock.request(fail, "GET", "https://provider/conversation/secret-id")
            with self.assertRaises(AccountRequestDeadlineExceeded):
                clock.request(fail, "GET", "https://provider/conversation/secret-id",
                              _account_request_deadline_monotonic=time.monotonic() - 1)
            attempts = [c.args[0] for c in log.call_args_list if c.args[0].get("event") == "account_http_attempt"]
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["outcome"], "transport_error")
            self.assertEqual(attempts[0]["transport_error_type"], "OSError")
            self.assertIsNone(attempts[0]["status_code"])
            self.assertNotIn("secret-", repr(attempts))

    def test_transport_diagnostics_keep_only_safe_category_code_and_send_timeout(self):
        from enum import IntEnum
        class Code(IntEnum):
            TIMEOUT = 28
        class PrivateError(TimeoutError):
            pass
        cases = [(PrivateError("secret-token-and-url"), Code.TIMEOUT, "TimeoutError", 28),
                 (RuntimeError("secret-token-and-url"), "secret-code", "other", None),
                 (RuntimeError("secret-token-and-url"), True, "other", None)]
        for error, code, category, expected in cases:
            error.code = code
            with self.subTest(category=category, code=expected), \
                 patch("services.account_request_pacing.logger.info") as log:
                def fail(*args, **kwargs):
                    raise error
                clock = AccountRequestClock("account-hash")
                with self.assertRaises(type(error)) as caught:
                    clock.request(fail, "GET", "https://provider/conversation/secret-id", timeout=12.5)
                self.assertIs(caught.exception, error)
                attempt = next(c.args[0] for c in log.call_args_list
                               if c.args[0].get("event") == "account_http_attempt")
                self.assertEqual(attempt["transport_error_type"], category)
                self.assertEqual(attempt["transport_error_code"], expected)
                self.assertEqual(attempt["request_timeout_secs"], 12.5)
                self.assertIsNone(attempt["status_code"])
                self.assertNotIn("secret-", repr(attempt))
                self.assertNotIn("PrivateError", repr(attempt))

    def test_diagnostic_extraction_failure_cannot_replace_transport_exception(self):
        class BadCode(OSError):
            @property
            def code(self):
                raise ValueError("secret-property")
            @property
            def response(self):
                raise ValueError("secret-response")
        error = BadCode("secret-original")
        with patch("services.account_request_pacing.logger.info") as log:
            def fail(*args, **kwargs):
                raise error
            with self.assertRaises(OSError) as caught:
                AccountRequestClock("account-hash").request(
                    fail, "GET", "https://provider/conversation/secret-id", timeout=10 ** 1000)
            self.assertIs(caught.exception, error)
            attempt = next(c.args[0] for c in log.call_args_list
                           if c.args[0].get("event") == "account_http_attempt")
            self.assertEqual(attempt["transport_error_type"], "OSError")
            self.assertIsNone(attempt["transport_error_code"])
            self.assertIsNone(attempt["request_timeout_secs"])
            self.assertNotIn("secret-", repr(attempt))

    def test_partial_transport_response_keeps_only_finite_allowlisted_metrics(self):
        from types import SimpleNamespace
        from curl_cffi import CurlInfo
        error = OSError("secret-original")
        error.response = SimpleNamespace(status_code=200, infos={
            CurlInfo.TOTAL_TIME: 12.5, CurlInfo.CONNECT_TIME: .2,
            CurlInfo.NAMELOOKUP_TIME: float("nan"), CurlInfo.APPCONNECT_TIME: True,
            CurlInfo.PRETRANSFER_TIME: -1, CurlInfo.STARTTRANSFER_TIME: "secret-time",
            CurlInfo.NUM_CONNECTS: 1, CurlInfo.OS_ERRNO: 0,
            CurlInfo.SIZE_DOWNLOAD_T: 5, CurlInfo.HTTP_CONNECTCODE: 200,
            CurlInfo.EFFECTIVE_URL: "secret-url", CurlInfo.PRIMARY_IP: "secret-address",
        })
        with patch("services.account_request_pacing.logger.info") as log:
            def fail(*args, **kwargs):
                raise error
            with self.assertRaises(OSError) as caught:
                AccountRequestClock("account-hash").request(fail, "GET", "https://provider/conversation/secret-id")
            self.assertIs(caught.exception, error)
            attempt = next(c.args[0] for c in log.call_args_list
                           if c.args[0].get("event") == "account_http_attempt")
            self.assertEqual(attempt["outcome"], "transport_error")
            self.assertIsNone(attempt["status_code"])
            self.assertEqual(attempt["transport_response_status"], 200)
            self.assertEqual(attempt["transport_details"], {
                "total_secs": 12.5, "connect_secs": .2, "num_connects": 1,
                "os_errno": 0, "downloaded_bytes": 5, "http_connect_code": 200})
            self.assertNotIn("secret-", repr(attempt))

    def test_explicit_fast_message_spacing_keeps_http_floor_and_persisted_cooldown(self):
        from services.config import ConfigStore
        for http, message in ((1, 0), (0, .1), (.1, .1)):
            with self.subTest(http=http, message=message), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "config.json").write_text('{"auth-key":"test-only-pacing-config"}')
                settings = ConfigStore(Path(tmp) / "config.json")
                settings.update({"account_request_interval_secs": http,
                                 "account_message_interval_secs": message})
                settings = ConfigStore(Path(tmp) / "config.json")
                now = [10000.0]
                def advance(seconds): now[0] += seconds
                sent = []
                def send(*_args, **_kwargs):
                    sent.append(now[0])
                    return Response()
                with patch("services.account_request_pacing.config", settings), \
                     patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
                     patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
                     patch("services.account_request_pacing.time.sleep", side_effect=advance):
                    path = Path(tmp) / "clock.json"
                    clock = AccountRequestClock("account", path)
                    clock.request(send, "POST", "https://provider/backend-api/conversation")
                    clock = AccountRequestClock("account", path)
                    clock.request(send, "POST", "https://provider/backend-api/conversation")
                    self.assertGreaterEqual(sent[1] - sent[0] + .000001, max(http, message))
                    class Limited(Response):
                        status_code = 429
                        headers = {"Retry-After": "123"}
                    clock.request(lambda *_args, **_kwargs: Limited(), "POST", "https://provider/backend-api/conversation")
                    limited_at = now[0]
                    clock = AccountRequestClock("account", path)
                    clock.request(send, "POST", "https://provider/backend-api/conversation")
                    self.assertGreaterEqual(sent[-1] - limited_at, 123)

    def test_actual_send_gap_includes_slow_fence_and_durable_clock_write(self):
        for method, message_interval, fail_first in (("GET", 0, False), ("POST", 5, False), ("GET", 0, True), ("POST", 5, True)):
            with self.subTest(method=method, fail_first=fail_first), tempfile.TemporaryDirectory() as tmp:
                now = [10000.0]
                def advance(seconds):
                    now[0] += seconds

                with patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
                     patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
                     patch("services.account_request_pacing.time.sleep", side_effect=advance), \
                     patch.object(type(config), "account_request_interval_secs", property(lambda _: 2)), \
                     patch.object(type(config), "account_message_interval_secs", property(lambda _: message_interval)):
                    clock = AccountRequestClock("account", Path(tmp) / "clock.json")
                    save = clock._save
                    saves = []
                    def slow_first_save():
                        if not saves:
                            advance(0.25)
                        saves.append(now[0])
                        save()
                    clock._save = slow_first_save
                    sent = []
                    def send(*args, **kwargs):
                        sent.append(now[0])
                        if fail_first and len(sent) == 1:
                            raise OSError("transport outcome unknown")
                        return Response()
                    class SlowFence(Context):
                        def before_send(self):
                            super().before_send()
                            if not sent:
                                advance(0.25)
                    context = SlowFence("slow-durable-fence")
                    kwargs = {"_account_request_before_send": lambda: advance(0.25)}
                    with executing(context):
                        if fail_first:
                            with self.assertRaises(OSError):
                                clock.request(send, method, "https://provider/backend-api/conversation", **kwargs)
                            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
                        else:
                            clock.request(send, method, "https://provider/backend-api/conversation", **kwargs)
                        clock.request(send, method, "https://provider/backend-api/conversation")
                    self.assertGreaterEqual(sent[1] - sent[0], max(2, message_interval))
                    restarted = AccountRequestClock("account", Path(tmp) / "clock.json")
                    self.assertGreaterEqual(restarted.next_request, sent[-1] + 2 - 0.001)
                    if method == "POST":
                        self.assertGreaterEqual(restarted.next_turn, sent[-1] + message_interval - 0.001)

    def test_preflight_get_obeys_actual_send_gap_after_slow_clock_write(self):
        now = [10000.0]
        def advance(seconds):
            now[0] += seconds
        with patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.sleep", side_effect=advance), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 2)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
            clock = AccountRequestClock("account")
            writes = []
            def slow_first_save():
                if not writes:
                    advance(0.25)
                writes.append(now[0])
            clock._save = slow_first_save
            sent = []
            def send(method, url, **kwargs):
                sent.append((method, now[0]))
                return Response()
            clock.request(send, "POST", "https://provider/backend-api/conversation",
                          _account_request_preflight=lambda read: read("GET", "https://provider/backend-api/conversation/original"))
            self.assertEqual([x[0] for x in sent], ["GET", "POST"])
            self.assertGreaterEqual(sent[1][1] - sent[0][1], 2)

    def test_metadata_429_keeps_account_cooldown_and_retry_after(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")

            class RateLimitedResponse(Response):
                status_code = 429
                headers = {"Retry-After": "123"}

            response = clock.request(
                lambda *_args, **_kwargs: RateLimitedResponse(),
                "GET",
                "https://chatgpt.com/backend-api/models",
            )

            self.assertEqual(response.status_code, 429)
            self.assertGreaterEqual(clock.cooldown_until - time.monotonic(), 122)
            restarted = AccountRequestClock("account", Path(tmp) / "clock.json")
            self.assertEqual(restarted.last_rate_limit_evidence["phase"], "account_read")
            self.assertEqual(restarted.last_rate_limit_evidence["retry_after_seconds"], 123)

    def test_archive_429_retains_phase_without_generation_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            response = Response();response.status_code = 429
            clock.request(lambda *a, **kw: response, "PATCH",
                          "https://chatgpt.com/backend-api/conversation/private-conversation-id",
                          json={"is_archived": True})
            saved = AccountRequestClock("account", Path(tmp) / "clock.json").last_rate_limit_evidence
            self.assertEqual(saved["phase"], "conversation_archive")
            self.assertEqual(saved["upstream_request_id"], "fixture-request")
            self.assertNotIn("private-conversation-id", str(saved))

    def test_stream_lock_is_released_at_headers_not_stream_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = AccountRequestClock("account", Path(tmp) / "clock.json")
            responses = []
            contexts = [Context("a"), Context("b")]

            def send(method, url, **kwargs):
                response = Response()
                responses.append(response)
                return response

            with patch.object(type(config), "account_request_interval_secs", new_callable=lambda: property(lambda _: 0)), \
                 patch.object(type(config), "account_message_interval_secs", new_callable=lambda: property(lambda _: 0)):
                with executing(contexts[0]):
                    first = clock.request(send, "POST", "https://provider/backend-api/conversation",
                                          json={"model": "gpt-5 fixture"}, stream=True)

                second_done = threading.Event()

                def second_request():
                    with executing(contexts[1]):
                        clock.request(send, "POST", "https://provider/backend-api/conversation",
                                      json={"model": "gpt-5 fixture"}, stream=True)
                    second_done.set()

                worker = threading.Thread(target=second_request)
                worker.start()
                worker.join(1)
                self.assertTrue(second_done.is_set(), "second send remained serialized behind first response stream")
                self.assertEqual(len(responses), 2)
                self.assertEqual(contexts[0].released, 0)
                list(first.iter_lines())
                self.assertEqual(contexts[0].released, 1)
                worker.join(1)


class ReadRateLimitIsolationTests(unittest.TestCase):
    def setUp(self):
        self.now = 10000.0
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "clock.json"
        for target, kwargs in (
            ("services.account_request_pacing.time.monotonic", {"side_effect": lambda: self.now}),
            ("services.account_request_pacing.time.time", {"side_effect": lambda: 1700000000 + self.now}),
            ("services.account_request_pacing.time.sleep", {"side_effect": self.advance}),
        ):
            mock = patch(target, **kwargs)
            mock.start()
            self.addCleanup(mock.stop)
        for field, value in (("account_request_interval_secs", 1),
                             ("account_message_interval_secs", 5),
                             ("account_conversation_read_interval_secs", 30)):
            mock = patch.object(type(config), field, property(lambda _, value=value: value))
            mock.start()
            self.addCleanup(mock.stop)
        self.sent = []

    def advance(self, seconds):
        self.now += seconds

    def send(self, method, url, **kwargs):
        self.sent.append((method, self.now))
        response = Response()
        if method == "GET":
            response.status_code = 429  # No provider Retry-After.
        return response

    def test_parallel_read_limits_share_one_persisted_backoff_then_escalate_on_retry(self):
        all_sent = threading.Barrier(7)
        release = [threading.Event() for _ in range(6)]
        errors = []

        def send(method, url, **kwargs):
            index = int(url.rsplit("/", 1)[1])
            all_sent.wait(timeout=3)
            if not release[index].wait(5):
                raise TimeoutError("test response was not released")
            response = Response()
            response.status_code = 200 if index == 4 else 429
            response.headers = {}
            return response

        def read(index):
            try:
                AccountRequestClock("account", self.path).request(
                    send, "GET", f"https://provider/conversation/{index}")
            except BaseException as exc:
                errors.append(exc)

        def sleep(seconds):
            # Mutex/FIFO contention must yield to the real worker, not let six
            # threads race to advance the shared fake clock hundreds of seconds.
            if seconds <= 1:
                threading.Event().wait(0.001)
            else:
                self.advance(seconds)

        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0)), \
             patch("services.account_request_pacing.time.sleep", side_effect=sleep):
            workers = [threading.Thread(target=read, args=(i,)) for i in range(6)]
            for worker in workers:
                worker.start()
            try:
                all_sent.wait(timeout=3)
                # A slow 200 and four more 429s cannot clear, multiply or extend
                # the first limit. Every reader uses a separately loaded clock.
                for index in (2, 4, 0, 5, 1, 3):
                    self.advance(1)
                    release[index].set()
                    workers[index].join(3)
                    self.assertFalse(workers[index].is_alive())
                    restored = AccountRequestClock("account", self.path)
                    self.assertEqual(restored.conversation_read_rate_failures, 1)
                    self.assertEqual(restored.last_conversation_read_rate_limit, 10001)
                    self.assertEqual(restored.next_conversation_read, 10061)
                    self.assertEqual(restored.rate_failures, 0)
            finally:
                for event in release:
                    event.set()
                for worker in workers:
                    worker.join(3)
            self.assertEqual(errors, [])
            self.assertTrue(restored.last_rate_limit_evidence["same_read_incident"])
            # A new original read after the existing cooldown is a new attempt.
            AccountRequestClock("account", self.path).request(
                self.send, "GET", "https://provider/conversation/original")
            self.assertEqual(self.sent, [("GET", 10061)])
            restored = AccountRequestClock("account", self.path)
            self.assertEqual(restored.conversation_read_rate_failures, 2)
            self.assertEqual(restored.next_conversation_read, 10181)
            self.assertFalse(restored.last_rate_limit_evidence["same_read_incident"])

    def test_explicit_retry_after_is_not_grouped_with_inflight_read_limit(self):
        clock = AccountRequestClock("account", self.path)
        with clock.lock:
            clock.limited(evidence={"phase": "conversation_read"}, read_sent_at=9999)
        restored = AccountRequestClock("account", self.path)
        with restored.lock:
            restored.limited(120, evidence={"phase": "conversation_read"},
                             retry_after_present=True, read_sent_at=9999)
        self.assertEqual(restored.conversation_read_rate_failures, 1)
        self.assertEqual(restored.rate_failures, 1)
        self.assertEqual(restored.cooldown_until, 10120)
        self.assertEqual(restored.last_rate_limit_evidence["scope"], "account")
        self.assertFalse(restored.last_rate_limit_evidence["same_read_incident"])

    def test_conversation_read_limits_do_not_delay_model_posts_after_restart(self):
        first = AccountRequestClock("account", self.path)
        other = AccountRequestClock("account", self.path)
        for clock in (first, other):
            clock.request(self.send, "GET", "https://provider/conversation/original")
            restarted = AccountRequestClock("account", self.path)
            restarted.request(self.send, "POST", "https://provider/conversation")
        self.assertEqual(self.sent, [("GET", 10000), ("POST", 10001),
                                     ("GET", 10060), ("POST", 10061)])
        self.assertEqual(restarted.rate_failures, 0)
        self.assertEqual(restarted.conversation_read_rate_failures, 2)
        self.assertEqual(restarted.next_turn, 10066)
        self.assertEqual(restarted.next_conversation_read, 10180)
        self.assertEqual(restarted.last_rate_limit_evidence["scope"], "conversation_read")
        from services.account_request_pacing import account_pacing_snapshot
        import hashlib
        identity = {"account_id": "fixture-account"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "account_request_clocks" / (hashlib.sha256(b"fixture-account").hexdigest() + ".json")
            path.parent.mkdir()
            path.write_bytes(self.path.read_bytes())
            with patch("services.account_request_pacing.DATA_DIR", Path(root)):
                post = account_pacing_snapshot(identity)
                read = account_pacing_snapshot(identity, include_turn=False, include_conversation_read=True)
            self.assertEqual(post["next_at"], 1700010066)
            self.assertEqual(read["next_at"], 1700010180)
            self.assertEqual(read["cooldown_until"], 1700010180)

    def test_read_provider_backoff_is_not_credited_as_local_wait(self):
        from services.account_request_pacing import AccountRequestDeadlineExceeded
        clock = AccountRequestClock("account", self.path)
        clock.request(self.send, "GET", "https://provider/conversation/original")
        credited = []
        with self.assertRaises(AccountRequestDeadlineExceeded):
            clock.request(self.send, "GET", "https://provider/conversation/original",
                          _account_request_deadline_monotonic=self.now + 5,
                          _account_request_local_wait=credited.append)
        self.assertEqual(self.sent, [("GET", 10000)])
        self.assertEqual(credited, [])
        self.assertEqual(clock.ordinary_read_queue, [])

    def test_explicit_zero_retry_after_is_account_scoped_without_new_embargo(self):
        clock = AccountRequestClock("account", self.path)
        response = Response()
        response.status_code, response.headers = 429, {"Retry-After": "0"}
        at = self.now
        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
            clock.request(lambda *a, **k: response, "GET", "https://provider/conversation/original")
            clock.request(self.send, "POST", "https://provider/conversation")
        self.assertEqual(self.now, at)
        self.assertEqual(self.sent[-1], ("POST", at))
        self.assertEqual(clock.cooldown_until, at)
        self.assertEqual(clock.rate_failures, 1)
        self.assertEqual(clock.conversation_read_rate_failures, 0)
        self.assertEqual(clock.last_rate_limit_evidence["scope"], "account")

    def test_missing_or_malformed_retry_after_keeps_prior_fallback_and_scope(self):
        for label, headers, expected_scope, global_failures, read_failures, cooldown in (
            ("missing", {}, "conversation_read", 0, 1, 0),
            ("malformed", {"Retry-After": "invalid"}, "account", 1, 0, 60),
            ("empty", {"Retry-After": ""}, "account", 1, 0, 60),
        ):
            with self.subTest(retry_after=label):
                clock = AccountRequestClock("account-" + label)
                response = Response()
                response.status_code, response.headers = 429, headers
                clock.request(lambda *a, **k: response, "GET", "https://provider/conversation/original")
                self.assertEqual(clock.rate_failures, global_failures)
                self.assertEqual(clock.conversation_read_rate_failures, read_failures)
                self.assertEqual(clock.last_rate_limit_evidence["scope"], expected_scope)
                if expected_scope == "account":
                    self.assertEqual(clock.cooldown_until, self.now + cooldown)
                else:
                    self.assertEqual(clock.next_conversation_read, self.now + 60)

    def test_http_date_retry_after_uses_its_exact_remaining_delay(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from services import account_request_pacing as pacing

        fixed_now = datetime(2030, 1, 1, tzinfo=timezone.utc)

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now if tz else fixed_now.replace(tzinfo=None)

        clock = AccountRequestClock("account", self.path)
        response = Response()
        response.status_code = 429
        response.headers = {"Retry-After": format_datetime(fixed_now + timedelta(seconds=6), usegmt=True)}
        with patch.object(pacing, "datetime", FixedDateTime):
            clock.request(lambda *a, **k: response, "GET", "https://provider/conversation/original")
        self.assertEqual(clock.cooldown_until, self.now + 6)
        self.assertEqual(clock.last_rate_limit_evidence["retry_after_seconds"], 6)

    def test_elapsed_http_date_is_account_scoped_without_new_embargo(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from services import account_request_pacing as pacing

        fixed_now = datetime(2030, 1, 1, tzinfo=timezone.utc)

        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now if tz else fixed_now.replace(tzinfo=None)

        clock = AccountRequestClock("account", self.path)
        response = Response()
        response.status_code = 429
        response.headers = {"Retry-After": format_datetime(fixed_now - timedelta(seconds=1), usegmt=True)}
        with patch.object(pacing, "datetime", FixedDateTime):
            clock.request(lambda *a, **k: response, "GET", "https://provider/conversation/original")
        self.assertEqual(clock.cooldown_until, self.now)
        self.assertEqual(clock.rate_failures, 1)
        self.assertEqual(clock.conversation_read_rate_failures, 0)
        self.assertEqual(clock.last_rate_limit_evidence["scope"], "account")

    def test_short_explicit_retry_after_cannot_shorten_existing_embargo(self):
        clock = AccountRequestClock("account", self.path)
        with clock.lock:
            clock.limited(20, retry_after_present=True)
            clock.limited(6, retry_after_present=True)
        self.assertEqual(clock.cooldown_until, self.now + 20)

    def test_read_and_global_limits_expire_independently(self):
        clock = AccountRequestClock("account", self.path)
        with clock.lock:
            clock.limited(evidence={"phase": "conversation_read"})
        self.now = 10200
        with clock.lock:
            clock.limited(evidence={"phase": "conversation"})
        self.now = 10901
        clock.request(lambda *a, **k: Response(), "GET", "https://provider/conversation/original")
        self.assertEqual(clock.conversation_read_rate_failures, 0)
        self.assertEqual(clock.rate_failures, 1)
        self.assertEqual(clock.next_conversation_read, 10961)  # Still globally backed off.
        with clock.lock:
            clock.limited(evidence={"phase": "conversation_read"})
        self.now = 11101
        clock.request(self.send, "POST", "https://provider/conversation")
        self.assertEqual(clock.rate_failures, 0)
        self.assertEqual(clock.conversation_read_rate_failures, 1)
        self.assertEqual(clock.next_turn, 11106)

    def test_old_mixed_history_remains_global_until_natural_expiry(self):
        clock = AccountRequestClock("account", self.path)
        with clock.lock:
            clock.limited(evidence={"phase": "conversation"})
            clock.limited(evidence={"phase": "conversation"})
        saved = json.loads(self.path.read_text())
        saved.pop("conversation_read_rate_failures", None)
        saved.pop("last_conversation_read_rate_limit", None)
        saved["last_rate_limit_evidence"]["phase"] = "conversation_read"
        self.path.write_text(json.dumps(saved))
        restored = AccountRequestClock("account", self.path)
        restored.request(self.send, "POST", "https://provider/conversation")
        self.assertEqual(self.sent, [("POST", 10120)])
        self.assertEqual(restored.rate_failures, 2)
        self.assertEqual(restored.conversation_read_rate_failures, 0)
        self.assertEqual(restored.next_turn, 10140)
        self.now = 10901
        restored.request(self.send, "POST", "https://provider/conversation")
        self.assertEqual(restored.rate_failures, 0)
        self.assertEqual(restored.next_turn, 10906)

    def test_unknown_metadata_prepare_post_and_archive_limits_remain_global(self):
        for method, url, body in (
            ("GET", "https://provider/models", None),
            ("POST", "https://provider/conversation/prepare", None),
            ("POST", "https://provider/conversation", None),
            ("PATCH", "https://provider/conversation/original", {"is_archived": True}),
        ):
            with self.subTest(method=method, url=url):
                clock = AccountRequestClock()
                response = Response()
                response.status_code = 429
                at = self.now
                clock.request(lambda *a, **k: response, method, url, json=body)
                self.assertEqual(clock.rate_failures, 1)
                self.assertEqual(clock.conversation_read_rate_failures, 0)
                self.assertEqual(clock.cooldown_until, at + 60)


def test_native_partial_response_timeout_keeps_stage_snapshot(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    from curl_cffi import requests
    from curl_cffi.requests.exceptions import Timeout
    import services.account_request_pacing as pacing
    from services.config import ConfigStore

    release = threading.Event()
    received = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            received.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"hello")
            self.wfile.flush()
            release.wait(2)
            self.close_connection = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    session = requests.Session(trust_env=False)
    raw_send = session.request
    session.request = lambda method, url, **kw: raw_send(
        method, f"http://127.0.0.1:{server.server_port}" + urlsplit(url).path, **kw)
    (tmp_path / "config.json").write_text(json.dumps({"auth-key": "test-only"}))
    settings = ConfigStore(tmp_path / "config.json")
    settings.update({"account_request_interval_secs": 0, "account_conversation_read_interval_secs": 0})
    monkeypatch.setattr(pacing, "config", settings)
    monkeypatch.setattr(pacing, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pacing, "_clocks", {})
    pacing.pace_account_session(session, {"account_id": "fixture-only"}, "fixture-token")
    caller_curl = session.curl
    try:
        with patch("services.account_request_pacing.logger.info") as log:
            with __import__("pytest").raises(Timeout) as caught:
                session.get("https://chatgpt.com/backend-api/conversation/original", timeout=.2)
            attempt = next(c.args[0] for c in log.call_args_list
                           if c.args[0].get("event") == "account_http_attempt")
        assert attempt["outcome"] == "transport_error"
        assert attempt["transport_error_code"] == 28 and attempt["status_code"] is None
        assert attempt["transport_response_status"] == 200
        metrics = attempt["transport_details"]
        assert metrics["downloaded_bytes"] == 5
        assert metrics["num_connects"] == 1
        assert 0 <= metrics["connect_secs"] <= metrics["starttransfer_secs"] < metrics["total_secs"]
        assert .15 <= metrics["total_secs"] < 1
        assert len(received) == 1, "diagnostics must not retry"
        # Keep the exception/traceback/response alive: cleanup must not wait
        # for their collection, and must not close the caller's own handle.
        assert caught.value.response.curl._curl is None
        assert caller_curl._curl is not None
    finally:
        release.set()
        session.close()
        server.shutdown()
        server.server_close()


def test_native_joined_read_releases_only_worker_handle_and_keeps_buffered_result(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    from curl_cffi import requests
    import services.account_request_pacing as pacing
    from services.config import ConfigStore
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            body = b'{"original":"saved"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    session = requests.Session(trust_env=False)
    caller_curl = session.curl
    raw_send = session.request
    session.request = lambda method, url, **kw: raw_send(
        method, f"http://127.0.0.1:{server.server_port}"+urlsplit(url).path, **kw)
    (tmp_path/"config.json").write_text(json.dumps({"auth-key":"test-only"}))
    settings = ConfigStore(tmp_path/"config.json")
    settings.update({"account_request_interval_secs":0, "account_conversation_read_interval_secs":0})
    monkeypatch.setattr(pacing, "config", settings)
    monkeypatch.setattr(pacing, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pacing, "_clocks", {})
    pacing.pace_account_session(session, {"account_id":"fixture-only"}, "fixture-token")
    try:
        results = [session.get("https://chatgpt.com/backend-api/conversation/original", timeout=1)
                   for _ in range(2)]
        assert all(response.json()=={"original":"saved"} for response in results)
        assert all(response.curl._curl is None for response in results)
        assert caller_curl._curl is not None
        asset = session.get("https://object.example/asset", timeout=1)
        assert asset.json()=={"original":"saved"}
        assert asset.curl is caller_curl and caller_curl._curl is not None
    finally:
        session.close(); server.shutdown(); server.server_close()


def test_native_get_connect_cap_preserves_total_deadline(tmp_path, monkeypatch):
    import socketserver
    from urllib.parse import urlsplit
    from curl_cffi import requests
    from curl_cffi.requests.exceptions import Timeout
    import services.account_request_pacing as pacing
    from services.config import ConfigStore
    from services.conversation_binding_service import ConversationBindingService
    release = threading.Event()
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(4096)  # Receive ClientHello, then deliberately withhold TLS.
            release.wait(2)
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    session = requests.Session(trust_env=False)
    raw_send = session.request
    transport_timeouts = []
    def redirected_send(method, url, **kw):
        transport_timeouts.append(kw.get("timeout"))
        return raw_send(method, f"https://127.0.0.1:{server.server_address[1]}"+urlsplit(url).path, **kw)
    session.request = redirected_send
    (tmp_path / "config.json").write_text(json.dumps({"auth-key":"test-only"}))
    settings = ConfigStore(tmp_path / "config.json")
    settings.update({"account_request_interval_secs":0, "account_conversation_read_interval_secs":0})
    monkeypatch.setattr(pacing, "config", settings)
    monkeypatch.setattr(pacing, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pacing, "_clocks", {})
    pacing.pace_account_session(session, {"account_id":"fixture-only"}, "fixture-token")
    try:
        with patch("services.account_request_pacing.logger.info") as log:
            started = time.monotonic()
            with __import__("pytest").raises(Timeout) as caught:
                session.get("https://chatgpt.com/backend-api/conversation/original", timeout=.8,
                            _account_request_deadline_monotonic=started+.7,
                            _account_request_connect_timeout_secs=.15)
        assert .1 <= time.monotonic()-started < .6
        assert ConversationBindingService._retryable_direct_read_connection(caught.value)
        attempt = next(c.args[0] for c in log.call_args_list if c.args[0].get("event")=="account_http_attempt")
        # The deadline is capped again in the worker immediately before it
        # enters transport, so scheduler delay may legitimately leave less
        # than the caller's initial .7 seconds.  It must still be a positive
        # remainder of that deadline, then be split into the requested
        # connect cap plus the rest of the same total budget.
        assert 0 < attempt["request_timeout_secs"] <= .7
        assert len(transport_timeouts) == 1
        connect_timeout, remaining_timeout = transport_timeouts[0]
        assert connect_timeout == min(.15, attempt["request_timeout_secs"])
        assert remaining_timeout >= 0
        assert connect_timeout + remaining_timeout == attempt["request_timeout_secs"]
        assert attempt["transport_details"]["appconnect_secs"] == 0
        assert attempt["transport_details"]["downloaded_bytes"] == 0
        assert attempt.get("transport_response_status") is None
    finally:
        release.set()
        session.close()
        server.shutdown()
        server.server_close()


def test_manual_read_budget_shares_credit_across_two_fifo_reads_without_extending_other_gets():
    """One manual source observation may wait through two existing read floors."""
    import services.account_request_pacing as pacing
    import services.request_context as request_context
    from services.request_context import manual_conversation_read_budget, operation_effective_deadline

    now = [100.0]
    sent = []
    clock = AccountRequestClock("manual-budget-shared")

    def send(*_args, **_kwargs):
        sent.append(now[0])
        return Response()

    with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(request_context.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
         patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 45.0)), \
         patch.object(type(config), "account_conversation_read_burst", property(lambda _: 1)):
        clock.request(send, "GET", "https://provider/backend-api/conversation/other")
        now[0] = 102.0
        with manual_conversation_read_budget(60.0, 180.0) as budget:
            for suffix in ("manual-a", "manual-b"):
                clock.request(send, "GET", f"https://provider/backend-api/conversation/{suffix}",
                              _account_request_deadline_monotonic=operation_effective_deadline(),
                              _account_request_local_wait=budget.record_local_pacing_wait,
                              _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                              _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
                if suffix == "manual-a":
                    assert operation_effective_deadline() == 205.0
            assert operation_effective_deadline() == 250.0
            assert budget.local_wait_credit_remaining == 92.0
    assert sent == [100.0, 145.0, 190.0]


def test_manual_read_budget_never_credits_backoff_or_outlives_nested_deadline():
    import services.account_request_pacing as pacing
    import services.request_context as request_context
    from services.request_context import (manual_conversation_read_budget, operation_deadline,
                                          operation_effective_deadline)

    now = [100.0]
    clock = AccountRequestClock("manual-budget-backoff")
    clock.conversation_read_rate_failures = 1
    clock.last_conversation_read_rate_limit = now[0]
    sent = []
    with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(request_context.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(pacing.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)), \
         patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 45.0)):
        with manual_conversation_read_budget(60.0, 180.0) as budget:
            with unittest.TestCase().assertRaises(pacing.AccountRequestDeadlineExceeded):
                clock.request(lambda *_args, **_kwargs: sent.append(now[0]) or Response(), "GET",
                              "https://provider/backend-api/conversation/manual-backoff",
                              _account_request_deadline_monotonic=operation_effective_deadline(),
                              _account_request_local_wait=budget.record_local_pacing_wait,
                              _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                              _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
            assert budget.deadline == 160.0
            assert budget.local_wait_credit_remaining == 180.0
            with operation_deadline(110.0):
                assert operation_effective_deadline() == 110.0
                assert budget.reserve_local_wait_credit() == 0.0
                assert budget.record_local_pacing_wait(45.0) == 0.0
                assert operation_effective_deadline() == 110.0
        # Exercise the shorter inherited hard deadline through the pacer: the
        # normal FIFO floor cannot turn an outer 30-second remainder into the
        # manual path's nominal 180-second local-wait credit.
        clock.conversation_read_rate_failures = 0
        clock.next_conversation_read = 145.0
        with operation_deadline(130.0):
            with manual_conversation_read_budget(60.0, 180.0) as budget:
                with unittest.TestCase().assertRaises(pacing.AccountRequestDeadlineExceeded):
                    clock.request(lambda *_args, **_kwargs: sent.append(now[0]) or Response(), "GET",
                                  "https://provider/backend-api/conversation/manual-inherited-hard",
                                  _account_request_deadline_monotonic=operation_effective_deadline(),
                                  _account_request_local_wait=budget.record_local_pacing_wait,
                                  _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                                  _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
                assert budget.deadline == 130.0
    assert sent == []


def test_manual_read_network_time_is_shared_and_never_resets_for_the_second_get():
    import services.account_request_pacing as pacing
    import services.request_context as request_context
    from services.request_context import manual_conversation_read_budget, operation_effective_deadline

    now = [100.0]
    clock = AccountRequestClock("manual-budget-network")
    timeouts = []

    def send(_method, _url, **kwargs):
        timeouts.append(kwargs["timeout"])
        # The first transport consumes forty of the same 60-second budget;
        # the second starts with only its remaining twenty seconds.
        now[0] += 40.0 if len(timeouts) == 1 else 21.0
        return Response()

    with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(request_context.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0.0)):
        with manual_conversation_read_budget(60.0, 180.0) as budget:
            for suffix in ("network-first", "network-second"):
                clock.request(send, "GET", f"https://provider/backend-api/conversation/{suffix}", timeout=60.0,
                              _account_request_deadline_monotonic=operation_effective_deadline(),
                              _account_request_local_wait=budget.record_local_pacing_wait,
                              _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                              _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
            with unittest.TestCase().assertRaises(pacing.AccountRequestDeadlineExceeded):
                clock.request(send, "GET", "https://provider/backend-api/conversation/network-expired", timeout=60.0,
                              _account_request_deadline_monotonic=operation_effective_deadline(),
                              _account_request_local_wait=budget.record_local_pacing_wait,
                              _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                              _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
    assert timeouts == [60.0, 20.0]


def test_manual_read_fifo_ticket_survives_credited_wait_and_hard_failure_cleans_up():
    import services.account_request_pacing as pacing
    import services.request_context as request_context
    from services.request_context import manual_conversation_read_budget, operation_effective_deadline

    now = [100.0]
    clock = AccountRequestClock("manual-budget-fifo")
    clock.next_conversation_read = 190.0
    sent = []

    def sleep(seconds):
        now[0] = 161.0
        with clock.lock:
            owner = clock.ordinary_read_queue[0]["owner"]
            clock._ordinary_read_turn("later-reader", now[0], 0.0, deadline=220.0)
            assert clock.ordinary_read_queue[0]["owner"] == owner
        now[0] = 100.0 + seconds

    with patch.object(pacing.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(request_context.time, "monotonic", side_effect=lambda: now[0]), \
         patch.object(pacing.time, "sleep", side_effect=sleep), \
         patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 0.0)):
        with manual_conversation_read_budget(60.0, 180.0) as budget:
            clock.request(lambda *_args, **_kwargs: sent.append(now[0]) or Response(), "GET",
                          "https://provider/backend-api/conversation/manual-fifo",
                          _account_request_deadline_monotonic=operation_effective_deadline(),
                          _account_request_local_wait=budget.record_local_pacing_wait,
                          _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                          _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
        assert [entry["owner"] for entry in clock.ordinary_read_queue] == ["later-reader"]
        clock._release_ordinary_read("later-reader")
        clock.next_conversation_read = now[0] + 241.0
        with manual_conversation_read_budget(60.0, 180.0) as budget:
            with unittest.TestCase().assertRaises(pacing.AccountRequestDeadlineExceeded):
                clock.request(lambda *_args, **_kwargs: sent.append(now[0]) or Response(), "GET",
                              "https://provider/backend-api/conversation/manual-hard-stop",
                              _account_request_deadline_monotonic=operation_effective_deadline(),
                              _account_request_local_wait=budget.record_local_pacing_wait,
                              _account_request_local_wait_credit_remaining=budget.reserve_local_wait_credit,
                              _account_request_local_wait_reservation_deadline=budget.reservation_deadline)
        assert clock.ordinary_read_queue == []
    assert sent == [190.0]


if __name__ == "__main__":
    unittest.main()


# Prepared authority contention: retain only this original in-memory payload.
def _authority_case(r, monkeypatch, *, failure="once", change=None, history=False):
    from services.pool_admission import AccountAuthorityBusy
    from services.text_task_service import TextTaskService

    text = TextTaskService(r.store.path, runner=lambda *_a, **_kw: None, admission=r.admission, clock=lambda: 1000.0)
    r.admission.register("text", lambda *_args: None)
    messages = [{"role": "user", "content": [{"type": "image", "data": _PREPARED_SOURCE, "mime": "image/png"}]}]
    if history:
        messages[:0] = [
            {"role": "user", "content": "previous turn"},
            {"role": "assistant", "content": "previous answer"},
        ]
    text.submit(
        "fixture-owner",
        {
            "client_request_id": "authority-original",
            "client_conversation_id": "fixture-client",
            "model": "fixture-text",
            "messages": messages,
        },
    )

    def read_text(rid):
        with r.store.connect() as db:
            return r.store.read_receipt(db, "text", "fixture-owner", rid)

    r.read = read_text
    ctx = r.admission.claim_next()
    assert ctx
    with r.store.connect() as db:
        input_hash = db.execute(
            "SELECT request_hash FROM requests WHERE owner=? AND id=?", (ctx.owner, ctx.request_id)
        ).fetchone()[0]
    ctx._prepared_input_identity = (input_hash, r.read("authority-original")["_input_ref"])
    mid = "fixture-original-message"
    conversation = "fixture-conversation"
    parent = "fixture-parent"
    r.admission.update_claim(
        ctx,
        request_message_id=mid,
        conversation_id=conversation,
        parent_message_id=parent,
        request_parent_message_id=parent,
        _submission_parent_message_id=parent,
        provider_binding_id="binding-0",
        client_conversation_id="fixture-client",
    )
    clock = AccountRequestClock("fixture-authority")
    for name in ("account_request_interval_secs", "account_message_interval_secs"):
        monkeypatch.setattr(type(config), name, property(lambda _: 0))
    monkeypatch.setattr(ctx, "image_capability_refresh", lambda: None)
    original_guard = r.admission._before_send_guard
    calls = []
    waits = []
    sent = []
    uploads = []

    def guard(context, *, send_call_started=False):
        calls.append(context.claim)
        if failure == "always" or len(calls) == 1:
            raise AccountAuthorityBusy("account authority busy")
        return original_guard(context, send_call_started=send_call_started)

    monkeypatch.setattr(r.admission, "_before_send_guard", guard)

    def wait(_generation, _timeout):
        assert clock.turn_lock.acquire(blocking=False)
        clock.turn_lock.release()
        assert clock.lock.acquire(blocking=False)
        clock.lock.release()
        waits.append(True)
        if change:
            change(r, ctx)

    monkeypatch.setattr(r.admission, "wait_capacity", wait)
    backend = _PreparedActualBackend.__new__(_PreparedActualBackend)
    backend.access_token = "fixture-token"
    backend.text_request_message_id = mid

    def upload(*_args):
        uploads.append(True)
        return {
            "file_id": "fixture",
            "width": 3,
            "height": 4,
            "file_size": len(_PREPARED_SOURCE),
            "mime_type": "image/png",
            "file_name": "f.png",
        }

    backend._upload_image = upload
    messages = backend._api_messages_to_conversation_messages(
        [{"role": "user", "content": [{"type": "image", "data": _PREPARED_SOURCE, "mime": "image/png"}]}]
    )
    payload = {"action": "next", "messages": messages, "conversation_id": conversation, "parent_message_id": parent}
    authority = ("account-0", "fixture-upstream", "fixture-token", "web")

    def send(*a, **kw):
        sent.append(json.loads(kw["data"]))
        return Response()

    return ctx, clock, payload, authority, send, calls, waits, sent, uploads


def test_prepared_authority_transient_busy_reuses_one_upload(prepared_authority_runtime, monkeypatch):
    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch)
    with executing(ctx):
        response = clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    response.close()
    assert len(uploads) == len(sent) == len(waits) == 1 and len(calls) == 2
    assert sent[0] == payload and ctx.receipt()["_submission_started"] is True
    assert not hasattr(ctx, "_prepared_authority_fence")


def test_prepared_authority_persistent_busy_returns_original_unsent(prepared_authority_runtime, monkeypatch):
    from services.pool_admission import AccountAuthorityBusy

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    with executing(ctx), pytest.raises(AccountAuthorityBusy):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    row = r.read("authority-original")
    assert len(calls) == 3 and len(waits) == 2 and not sent and len(uploads) == 1
    assert (
        row["status"] == "queued"
        and not row["_submission_started"]
        and row["waiting"]["reasons"] == ["account_authority_busy"]
    )
    assert not hasattr(ctx, "_prepared_authority_fence")


@pytest.mark.parametrize(
    "change",
    [
        "pause",
        "identity",
        "token",
        "binding",
        "disabled",
        "account_id",
        "parent",
        "request_parent",
        "submission_parent",
        "input",
        "input_hash",
        "model",
        "cancelled",
        "expired",
        "unknown",
        "sent",
        "stop",
    ],
)
def test_prepared_authority_rechecks_changes_before_transport(prepared_authority_runtime, monkeypatch, change):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime

    def mutate(r, ctx):
        if change == "stop":
            r.admission._stop.set()
            return
        if change == "input_hash":
            with r.store.transaction() as db:
                db.execute(
                    "UPDATE requests SET request_hash=? WHERE owner=? AND id=?",
                    ("different-hash", ctx.owner, ctx.request_id),
                )
            return
        if change == "token":
            rows = r.admission._rows
            monkeypatch.setattr(
                r.admission, "_rows", lambda: [dict(a, access_token="different-token") for a in rows()]
            )
            return
        if change in ("identity", "binding", "disabled", "account_id"):
            updates = {
                "identity": {"provider_account_identity": "different"},
                "binding": {"conversation_binding_ids": ["different-binding"]},
                "disabled": {"status": "禁用"},
                "account_id": {"account_id": "different-account"},
            }
            r.admission.accounts.update_account("fixture-token", updates[change], quiet=True)
            return
        fields = {
            "pause": {"_send_hold": True},
            "parent": {"parent_message_id": "different-parent"},
            "request_parent": {"request_parent_message_id": "different-parent"},
            "submission_parent": {"_submission_parent_message_id": "different-parent"},
            "input": {"_input_ref": "different-input"},
            "model": {"model": "different-model"},
            "cancelled": {"status": "cancelled"},
            "expired": {"_claim_until": 999},
            "unknown": {"upstream_outcome": "unknown", "upstream_submission_started": True},
            "sent": {"_submission_started": True},
        }
        r.admission.update_claim(ctx, **fields[change])

    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch, change=mutate)
    preflights = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
            _account_request_preflight=lambda _read: preflights.append(True),
        )
    assert not sent and len(uploads) == 1
    if change in (
        "identity",
        "token",
        "binding",
        "disabled",
        "account_id",
        "pause",
        "cancelled",
        "unknown",
        "sent",
        "expired",
    ):
        assert preflights == [True]


def test_prepared_authority_unrelated_snapshot_change_reloads_and_rechecks(prepared_authority_runtime, monkeypatch):
    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch)
    # Exercise the real final guard, including its whole-account snapshot comparison.
    original_guard = type(r.admission)._before_send_guard.__get__(r.admission)
    monkeypatch.setattr(r.admission, "_before_send_guard", original_guard)
    compare = r.admission._same_account_authority
    comparisons = []

    def changed_once(old, new):
        comparisons.append((len(old), len(new)))
        return False if len(comparisons) == 1 else compare(old, new)

    monkeypatch.setattr(r.admission, "_same_account_authority", changed_once)
    with executing(ctx):
        response = clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    response.close()
    assert len(comparisons) == 2 and len(uploads) == len(sent) == len(waits) == 1
    assert ctx.receipt()["_submission_started"] is True


def test_prepared_authority_without_identity_keeps_original_behavior(prepared_authority_runtime, monkeypatch):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(send, "POST", "https://fixture.invalid/backend-api/conversation", data=json.dumps(payload))
    assert len(calls) == 1 and not waits and not sent


def test_prepared_authority_respects_earlier_outer_deadline(prepared_authority_runtime, monkeypatch):
    from services.account_request_pacing import AccountRequestDeadlineExceeded

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )

    def slow_wait(*args):
        time.sleep(0.04)

    monkeypatch.setattr(r.admission, "wait_capacity", slow_wait)
    with executing(ctx), pytest.raises(AccountRequestDeadlineExceeded):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
            _account_request_deadline_monotonic=time.monotonic() + 0.01,
        )
    assert not sent and len(uploads) == 1


def test_prepared_authority_total_budget_stops_retries(prepared_authority_runtime, monkeypatch):
    from services.pool_admission import AccountAuthorityBusy

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    actual = time.monotonic
    offset = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: actual() + offset[0])

    def exhaust(*args):
        offset[0] = 31.0

    monkeypatch.setattr(r.admission, "wait_capacity", exhaust)
    with executing(ctx), pytest.raises(AccountAuthorityBusy):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    assert len(calls) == 1 and not sent and len(uploads) == 1
    assert r.read("authority-original")["waiting"]["reasons"] == ["account_authority_busy"]


def test_prepared_authority_multi_send_is_not_deferred(prepared_authority_runtime, monkeypatch):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    r.admission.update_claim(ctx, _expected_sends=2)
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    assert len(calls) == 1 and not waits and not sent


def test_prepared_authority_lost_heartbeat_never_reaches_second_preflight(prepared_authority_runtime, monkeypatch):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime

    def lost(r, ctx):
        ctx._preparation_until = (999, time.monotonic() - 1)
        ctx._renewal_ended.set()

    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch, change=lost)
    preflights = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
            _account_request_preflight=lambda _read: preflights.append(True),
        )
    assert preflights == [True] and not sent and len(uploads) == 1


def test_prepared_authority_settings_lock_respects_remaining_budget(
    prepared_authority_runtime, monkeypatch, tmp_path
):
    import fcntl
    from services.pool_admission import AccountAuthorityBusy

    admission = prepared_authority_runtime.admission
    monkeypatch.setattr(admission, "settings", None)
    monkeypatch.setattr(config, "_resource_path", tmp_path / "resources.json")
    with (tmp_path / "resources.lock").open("a+b") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        with pytest.raises(AccountAuthorityBusy), admission._settings_guard(deadline=started + 0.03):
            pytest.fail("exclusive settings lock must prevent entry")
        assert time.monotonic() - started < 0.5
        fcntl.flock(held, fcntl.LOCK_UN)
    with admission._settings_guard(deadline=time.monotonic() + 0.5):
        pass


def test_prepared_authority_product_pause_blocks_retry_preflight(prepared_authority_runtime, monkeypatch):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime

    def pause(r, _ctx):
        with r.admission.store.transaction() as db:
            r.admission.store.set_runtime(
                db,
                "product-work-fixture",
                {"admission_control": {"state": "paused", "version": 1, "slot_held": False}},
            )

    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch, change=pause)
    r.admission.update_claim(ctx, _product_work_key="product-work-fixture")
    preflights = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
            _account_request_preflight=lambda _read: preflights.append(True),
        )
    assert preflights == [True] and not sent and len(uploads) == 1


@pytest.mark.parametrize("mode", ["first", "verified_tail", "history"])
def test_prepared_authority_actual_text_stream_cursor_paths(prepared_authority_runtime, monkeypatch, mode):
    from types import SimpleNamespace

    r = prepared_authority_runtime
    ctx, clock, _payload, authority, _send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, history=mode == "history"
    )
    uploads.clear()
    if mode == "first":
        r.admission.update_claim(ctx, conversation_id="", parent_message_id="")
        conversation, actual_root = "", ""
    else:
        r.admission.update_claim(ctx, conversation_id="fixture-conversation", parent_message_id="old-frozen-root")
        conversation, actual_root = "fixture-conversation", "verified-new-tail"
    backend = _PreparedActualBackend.__new__(_PreparedActualBackend)
    backend.access_token = "fixture-token"
    backend.base_url = "https://chatgpt.com"
    backend.text_request_message_id = "fixture-original-message"
    backend.text_cursor_callback = lambda fields: r.admission.update_claim(ctx, **fields)
    backend._bootstrap = lambda: None
    backend._get_chat_requirements = lambda: None
    backend._chat_target = lambda: ("/backend-api/conversation", "UTC")
    backend._conversation_headers = lambda *_args: {}

    def upload(*_args):
        uploads.append(True)
        return {
            "file_id": "fixture",
            "width": 3,
            "height": 4,
            "file_size": len(_PREPARED_SOURCE),
            "mime_type": "image/png",
            "file_name": "f.png",
        }

    backend._upload_image = upload

    def transport(_method, _url, **kw):
        sent.append(json.loads(kw["data"]))
        return Response()

    backend.session = SimpleNamespace(
        post=lambda url, **kw: clock.request(transport, "POST", url, _account_prepared_authority=authority, **kw)
    )

    class ReachedStream(Exception):
        pass

    def stop_after_transport(*_args, **_kwargs):
        raise ReachedStream()

    backend._iter_sse_payloads_capped = stop_after_transport

    def real_execution(_context, body):
        with pytest.raises(ReachedStream):
            next(
                backend.stream_conversation(
                    messages=body["messages"],
                    model="fixture-text",
                    conversation_id=conversation,
                    parent_message_id=actual_root,
                )
            )

    r.admission.register("text", real_execution)
    monkeypatch.setattr(r.admission, "_prepare_firstsend_model_capability", lambda _context: None)
    del ctx._prepared_input_identity  # execute must establish it from the retained input.
    r.admission.execute(ctx)
    assert len(uploads) == len(sent) == len(waits) == 1 and len(calls) == 2
    receipt = r.read("authority-original")
    assert receipt["_submission_parent_message_id"] == sent[0]["parent_message_id"]
    assert sent[0]["messages"][-1]["id"] == receipt["request_message_id"]
    if mode == "history":
        assert len(sent[0]["messages"]) == 3
        assert receipt["request_parent_message_id"] == sent[0]["messages"][-2]["id"] != actual_root
    else:
        assert receipt["request_parent_message_id"] == sent[0]["parent_message_id"]
    if mode == "first":
        assert (
            "conversation_id" not in sent[0]
            and not receipt.get("conversation_id")
            and not receipt.get("parent_message_id")
        )
    else:
        assert sent[0]["conversation_id"] == conversation and receipt["parent_message_id"] == "old-frozen-root"
        assert sent[0]["parent_message_id"] == "verified-new-tail"


def test_prepared_authority_stop_wakes_actual_capacity_wait(prepared_authority_runtime, monkeypatch):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    reached = threading.Event()
    errors = []
    actual_wait = type(r.admission).wait_capacity.__get__(r.admission)

    def wait(generation, timeout):
        reached.set()
        actual_wait(generation, timeout)

    monkeypatch.setattr(r.admission, "wait_capacity", wait)

    def run():
        try:
            with executing(ctx):
                clock.request(
                    send,
                    "POST",
                    "https://fixture.invalid/backend-api/conversation",
                    data=json.dumps(payload),
                    _account_prepared_authority=authority,
                )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert reached.wait(2)
    started = time.monotonic()
    r.admission.stop(timeout=0)
    thread.join(1)
    assert not thread.is_alive() and time.monotonic() - started < 1
    assert len(calls) == 1 and not sent and len(uploads) == 1 and len(errors) == 1
    assert isinstance(errors[0], AdmissionLost) or type(errors[0]).__name__ == "BackgroundReadStopped"


def test_prepared_authority_image_receipt_keeps_original_rejection(prepared_authority_runtime, monkeypatch):
    from services.pool_admission import AccountAuthorityBusy
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    r.submit("image-original", thread=None)
    ctx = r.admission.claim_next()
    r.admission.update_claim(
        ctx,
        request_message_id="fixture-message",
        conversation_id="fixture-conversation",
        parent_message_id="fixture-parent",
        request_parent_message_id="fixture-parent",
        _submission_parent_message_id="fixture-parent",
        provider_binding_id="binding-0",
        client_conversation_id="fixture-client",
    )
    calls = []

    def guard(*_args, **_kwargs):
        calls.append(True)
        raise AccountAuthorityBusy("account authority busy")

    monkeypatch.setattr(r.admission, "_before_send_guard", guard)
    with executing(ctx), pytest.raises(AdmissionLost) as exc:
        ctx.before_send_with_marker(
            defer_prepared_capacity=True,
            prepared_message_id="fixture-message",
            prepared_authority=("account-0", "fixture-upstream", "fixture-token", "web"),
            prepared_cursor=("fixture-conversation", "fixture-parent", "fixture-parent"),
        )
    assert not isinstance(
        exc.value,
        __import__("services.pool_admission", fromlist=["PreparedAuthorityDeferred"]).PreparedAuthorityDeferred,
    )
    assert calls == [True] and not hasattr(ctx, "_prepared_authority_fence")


@pytest.mark.parametrize(
    "change",
    ["missing_root", "wrong_root", "different_conversation", "multiple_messages", "missing_binding", "mutable_json"],
)
def test_prepared_authority_unproven_actual_root_does_not_defer(prepared_authority_runtime, monkeypatch, change):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    if change == "missing_root":
        r.admission.update_claim(ctx, _submission_parent_message_id="")
    if change == "wrong_root":
        r.admission.update_claim(ctx, _submission_parent_message_id="another-root")
    if change == "different_conversation":
        payload["conversation_id"] = "another-conversation"
    if change == "multiple_messages":
        payload["messages"].insert(0, dict(payload["messages"][0], id="other"))
    if change == "missing_binding":
        r.admission.update_claim(ctx, provider_binding_id="")
    kwargs = {"json": payload} if change == "mutable_json" else {"data": json.dumps(payload)}
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            _account_prepared_authority=authority,
            **kwargs,
        )
    assert len(calls) == 1 and not waits and not sent and len(uploads) == 1


@pytest.mark.parametrize("state", ["missing", "closing", "unheld", "paused", "other_owner"])
def test_prepared_authority_invalid_product_parent_stops_before_retry_preflight(
    prepared_authority_runtime, monkeypatch, state
):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime

    def mutate(r, ctx):
        if state == "missing":
            return
        control = {"state": "active", "version": 1, "slot_held": True}
        parent = {
            "key": "product-work-fixture",
            "owner": ctx.owner,
            "source": None,
            "state": "active",
            "slot_held": True,
            "admission_control": control,
        }
        if state == "closing":
            parent["state"] = "closing"
        if state == "unheld":
            parent["slot_held"] = False
        if state == "paused":
            control["state"] = "paused"
        if state == "other_owner":
            parent["owner"] = "another-owner"
        with r.store.transaction() as db:
            r.store.set_runtime(db, "product-work-fixture", parent)

    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(r, monkeypatch, change=mutate)
    r.admission.update_claim(ctx, _product_work_key="product-work-fixture")
    preflights = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
            _account_request_preflight=lambda _read: preflights.append(True),
        )
    assert preflights == [True] and not sent and len(uploads) == 1


@pytest.mark.parametrize("change", ["no_verified_execution", "changed_hash_before_guard"])
def test_prepared_authority_requires_original_verified_execution(prepared_authority_runtime, monkeypatch, change):
    from services.request_context import AdmissionLost

    r = prepared_authority_runtime
    ctx, clock, payload, authority, send, calls, waits, sent, uploads = _authority_case(
        r, monkeypatch, failure="always"
    )
    if change == "no_verified_execution":
        del ctx._prepared_input_identity
    else:
        with r.store.transaction() as db:
            db.execute(
                "UPDATE requests SET request_hash=? WHERE owner=? AND id=?", ("new-hash", ctx.owner, ctx.request_id)
            )
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(
            send,
            "POST",
            "https://fixture.invalid/backend-api/conversation",
            data=json.dumps(payload),
            _account_prepared_authority=authority,
        )
    assert len(calls) == 1 and not waits and not sent


def test_prepared_authority_snapshot_releases_reader_before_waiting_for_durable_requeue(
    prepared_authority_runtime, monkeypatch
):
    from services.pool_admission import AccountAuthorityBusy

    r = prepared_authority_runtime
    ctx, _, _, _, _, _, _, sent, _ = _authority_case(r, monkeypatch)
    reject = r.admission._reject_before_send
    release_attempt = []
    with r.store.connect() as other:
        other.execute("BEGIN EXCLUSIVE")

        def requeue(context, error):
            release_attempt.append(time.monotonic())
            other.rollback()  # Release the competing writer only after the read gave up.
            reject(context, error)

        monkeypatch.setattr(r.admission, "_reject_before_send", requeue)
        started = time.monotonic()
        ctx._prepared_authority_deadline = started + 0.04
        with pytest.raises(AccountAuthorityBusy), r.admission._prepared_read(ctx) as db:
            db.execute("SELECT id FROM requests LIMIT 1").fetchone()
    assert len(release_attempt) == 1 and release_attempt[0] - started < 0.8
    assert not sent and r.read(ctx.request_id)["status"] == "queued"
