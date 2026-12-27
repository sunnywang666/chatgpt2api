"""Independent data and fake time; these are not production capacity samples."""
import hashlib
import json
import multiprocessing
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime, timezone

from services.account_service import AccountService
from services.account_request_pacing import AccountRequestClock
from services.model_service import ModelRoute
from services.storage.json_storage import JSONStorageBackend
from utils.log import logger
from services.task_store import LocalWriterBusy, ReceiptProjection, SendHoldRejected, TaskStore
from services.pool_admission import PoolAdmission
from services.request_context import current_request, AdmissionLost, executing
from services.text_task_service import TextTaskService
from services.conversation_binding_service import ConversationBindingService
from services.image_task_service import ImageTaskService
from services import product_work, workflow_scheduling


class Clock:
    def __init__(self):
        self.now = 1000.0
    def __call__(self):
        return self.now


def build(root, clock=None):
    root = Path(root)
    accounts = AccountService(JSONStorageBackend(root / "accounts.json"))
    accounts.refresh_image_capability = lambda account_ref: None  # metadata is fixture-controlled
    store = TaskStore(root / "text_tasks.sqlite3")
    admission = PoolAdmission(store, accounts, clock=clock or (lambda: 1000.0),
                              settings=lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4},
                              model_types=lambda _: {"Plus"}, pacing=lambda a, now: {"next_at": now})
    return accounts, store, admission


def claim_worker(root, ready, start, result):
    _, _, admission = build(root)
    ready.put(True)
    start.wait(5)
    context = admission.claim_next()
    result.put(None if context is None else (context.request_id, context.claim))


def scoped_claim_worker(root, ready, start, result):
    from services.config import ConfigStore
    root = Path(root)
    accounts, store, admission = build(root)
    config = ConfigStore(root / "config.json")
    admission.settings = config.resource_settings
    ready.put(True)
    start.wait(5)
    context = admission.claim_next()
    result.put(None if context is None else (context.request_id, context.claim))


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = []
        self.write_accounts(1)
        self.clock = Clock()
        self.accounts, self.store, self.admission = build(self.root, self.clock)
        self.calls = []
        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            self.calls.append((context.owner, context.request_id, body))
            return {"content": "done"}
        self.text = TextTaskService(self.store.path, runner=runner, admission=self.admission, clock=self.clock)
        self.admission.register("text", lambda ctx, body: self.text._run(ctx.owner, ctx.request_id, body))
        self.images = ImageTaskService(self.root / "image_tasks.json", admission=self.admission, store=self.store)

    def write_accounts(self, count):
        self.rows = [{"access_token": "fixture-token-" + str(i), "account_id": "upstream-" + str(i),
                      "provider_account_identity": "account-" + str(i), "type": "Plus", "status": "正常",
                      "quota": 999, "source_type": "web", "conversation_binding_ids": ["binding-" + str(i)],
                      "limits_progress": [{"feature_name": "image_gen", "remaining": 999}],
                      "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
                     for i in range(count)]
        (self.root / "accounts.json").write_text(json.dumps(self.rows))

    def submit(self, name, owner="happy", source=None, **values):
        body = {"client_request_id": name, "client_conversation_id": "session-" + name,
                "model": "fixture-text", "messages": [{"role": "user", "content": "private original input"}], **values}
        return self.text.submit(owner, body, source=source)

    def image(self, name, owner="happy"):
        return self.images.submit_generation({"id": owner, "role": "user", "external_image_client": True},
                                             client_task_id=name, prompt="private image input", model="gpt-image-2", size=None)

    def test_depleted_peer_cannot_hide_an_unobserved_account(self):
        from services.model_service import ModelRoute
        self.clock.now = datetime.now(timezone.utc).timestamp()
        self.write_accounts(2)
        accounts, _, restarted = build(self.root, self.clock)
        restarted.register("text", self.admission.handlers["text"])
        accounts.update_account("fixture-token-0", {"limits_progress": [{"feature_name": "fixture-text", "remaining": 0}],
            "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat()}, quiet=True)
        restarted.model_types = lambda _: ModelRoute(frozenset(["Plus"]), account_identities=frozenset(["account-0"]),
                                                     observed_account_identities=frozenset(["account-0"]))
        self.submit("unobserved-peer", source="internal:listing")
        self.assertIsNone(restarted.claim_next())
        self.assertEqual(restarted._quota_checks, {})
        restarted.model_types = lambda _: ModelRoute(frozenset(["Plus"]), account_identities=frozenset(["account-0"]),
                                                     observed_account_identities=frozenset(["account-0", "account-1"]))
        self.assertIsNone(restarted.claim_next())
        self.assertIn("account-0", restarted._quota_checks)  # peer explicitly did not list this model

    def test_depleted_clock_does_not_suppress_unrelated_account_health_or_capacity_refresh(self):
        self.clock.now = datetime.now(timezone.utc).timestamp()
        token = "fixture-token-0"
        for other, expected in [(0, []), (7, [token]), (None, [token])]:
            self.accounts.update_account(token, {"limits_progress": [{"feature_name": "fixture-text", "remaining": 0},
                {"feature_name": "image_gen", "remaining": other}],
                "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat()}, quiet=True)
            if other == 0:
                self.submit("wait-for-text", source="internal:listing")
            self.assertIsNone(self.admission.claim_next())
            self.assertIn("account-0", self.admission._quota_checks)
            self.assertEqual(self.accounts.automatic_refresh_candidates([token]), expected)
        self.assertEqual(self.calls, [])

    def test_depleted_rows_do_not_infer_zero_for_an_absent_image_or_another_waiting_model(self):
        self.clock.now = datetime.now(timezone.utc).timestamp()
        token = "fixture-token-0"
        limits = [{"feature_name": "fixture-text", "remaining": 0}]
        self.accounts.update_account(token, {"limits_progress": limits,
            "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat()}, quiet=True)
        self.submit("text-is-empty", source="internal:listing")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.accounts.automatic_refresh_candidates([token]), [token])
        self.accounts.update_account(token, {"limits_progress": [*limits, {"feature_name": "image_gen", "remaining": 0}]}, quiet=True)
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.accounts.automatic_refresh_candidates([token]), [])
        self.submit("unknown-model", model="fixture-other", source="internal:listing")
        self.assertEqual(self.admission.claim_next().request_id, "unknown-model")
        self.assertEqual(self.accounts.automatic_refresh_candidates([token]), [token])

    def test_depleted_chat_queue_rechecks_each_account_once_per_half_hour_and_recovers_originals(self):
        self.clock.now = datetime.now(timezone.utc).timestamp()
        start = self.clock.now
        checked = []

        def observe(remaining):
            self.accounts.update_account("fixture-token-0", {
                "limits_progress": [{"feature_name": "fixture-text", "remaining": remaining},
                                    {"feature_name": "image_gen", "remaining": remaining}],
                "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat(),
                "quota": remaining}, quiet=True)

        observe(0)
        for n in range(14):
            self.submit(f"waiting-{n}", source="internal:listing")
        self.image("waiting-image")
        self.assertIsNone(self.admission.claim_next())
        with self.store.connect() as db:
            waiting = self.store.read_receipt(db, "text", "happy", "waiting-0")["waiting"]
            self.assertEqual(waiting["action"], "check_account_quota")
            self.assertEqual(waiting["next_check_at"], start + 1800)
        def refresh(ref):
            checked.append(ref)
            observe(0 if len(checked) == 1 else 2)
        self.accounts.refresh_image_capability = refresh
        for delta in (1, 30, 1799):
            self.clock.now = start + delta
            self.admission._refresh_waiting_image_capabilities()
            self.assertIsNone(self.admission.claim_next())
        self.assertEqual(checked, [])
        self.clock.now = start + 1800
        self.assertTrue(self.admission._refresh_waiting_image_capabilities())
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(len(checked), 1)
        self.assertEqual(self.calls, [])
        self.clock.now = start + 3599
        self.admission._refresh_waiting_image_capabilities()
        self.assertEqual(len(checked), 1)
        self.clock.now = start + 3600
        self.assertTrue(self.admission._refresh_waiting_image_capabilities())
        self.assertEqual(len(checked), 2)
        first = self.admission.claim_next()
        self.assertIsNotNone(first)
        self.assertIn(first.request_id, {"waiting-0", "waiting-image"})
        self.assertFalse(first.receipt().get("_submission_started"))
        self.assertEqual(self.calls, [])

    def test_text_only_depleted_watch_survives_restart_and_never_guesses_an_unknown_balance(self):
        self.clock.now = datetime.now(timezone.utc).timestamp()
        start = self.clock.now
        self.accounts.update_account("fixture-token-0", {
            "limits_progress": [{"feature_name": "fixture-text", "remaining": 0}],
            "capacity_observed_at": datetime.fromtimestamp(start, timezone.utc).isoformat()}, quiet=True)
        self.submit("original-chat", source="internal:listing")
        self.assertIsNone(self.admission.claim_next())
        self.clock.now += 1720
        accounts, store, restarted = build(self.root, self.clock)
        restarted.register("text", self.admission.handlers["text"])
        calls = []
        def refresh(ref):
            calls.append(ref)
            accounts.update_account("fixture-token-0", {"limits_progress": [{"feature_name": "fixture-text", "remaining": 3}],
                "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat()}, quiet=True)
        accounts.refresh_image_capability = refresh
        self.assertIsNone(restarted.claim_next())
        restarted._refresh_waiting_image_capabilities()
        self.assertEqual(calls, [])
        self.clock.now += 80
        restarted._start_image_capability_refresh()
        self.assertIsNotNone(restarted._image_refresh_thread)
        restarted._image_refresh_thread.join(timeout=2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(restarted.claim_next().request_id, "original-chat")
        self.assertEqual(self.calls, [])

    def test_depleted_model_does_not_block_another_model_or_early_capacity_update(self):
        self.clock.now = datetime.now(timezone.utc).timestamp()
        self.accounts.update_account("fixture-token-0", {
            "limits_progress": [{"feature_name": "fixture-text", "remaining": 0}],
            "capacity_observed_at": datetime.fromtimestamp(self.clock.now, timezone.utc).isoformat()}, quiet=True)
        self.submit("limited", source="internal:listing")
        self.assertIsNone(self.admission.claim_next())
        self.submit("other", model="fixture-other", source="internal:listing")
        chosen = self.admission.claim_next()
        self.assertEqual(chosen.request_id, "other")
        self.admission.execute(chosen)
        before = self.admission.capacity_generation()
        self.accounts.update_account("fixture-token-0", {"limits_progress": [{"feature_name": "fixture-text", "remaining": 4}]}, quiet=True)
        self.assertGreater(self.admission.capacity_generation(), before)
        self.assertEqual(self.admission.claim_next().request_id, "limited")

    def test_drain_late_claim_is_not_handed_to_a_handler_and_restarts_on_the_same_id(self):
        self.submit("stopped-during-claim")
        claimed, called = [], threading.Event()
        claim_next = self.admission.claim_ready

        def late_claim():
            batch = claim_next()
            claimed.extend(batch)
            self.admission._stop.set()
            return batch

        def unexpected(_context, _body):
            called.set()

        self.admission.register("text", unexpected)
        with patch.object(self.admission, "claim_ready", late_claim):
            self.admission._loop()
        self.assertEqual(len(claimed), 1)
        self.assertIsNotNone(claimed[0])
        self.assertFalse(called.wait(.2))
        self.assertIsNone(self.admission.claim_next())
        self._assert_drained_original(claimed[0])

    def _assert_drained_original(self, context):
        with self.store.connect() as db:
            row = self.store.read_receipt(db, context.kind, context.owner, context.request_id)
        self.assertEqual(row["status"], "queued")
        self.assertFalse(row["_executing"] or row["_submission_started"] or row["_turn_reserved"])
        self.assertIsNone(row.get("_claim_id"))
        self.assertEqual(row["waiting"]["reasons"], ["provider_stopping"])
        self.assertEqual(row["_execution_timeline"][-1]["reason"], "provider_stopping")
        self.assertNotIn("send_guard_passed", [e["stage"] for e in row["_execution_timeline"]])
        self.clock.now += 2
        _, _, after = build(self.root, self.clock)
        resumed = after.claim_next()
        self.assertEqual((resumed.owner, resumed.request_id), (context.owner, context.request_id))
        self.assertNotEqual(resumed.claim, context.claim)
        self.assertEqual(resumed.receipt()["_input_ref"], row["_input_ref"])

    def test_drain_during_account_discovery_preserves_original_stop_receipt(self):
        self.submit("drained-during-discovery")
        claim = self.admission.claim_next()
        read_accounts = self.admission._read_account_authority

        def drain_before_writer():
            accounts = read_accounts()
            # A background scan began while the original still held its lease.
            # The preflight worker gives it back before that scan gets SQLite.
            self.admission.stop()
            with self.assertRaises(AdmissionLost):
                claim.before_send_with_marker()
            return accounts

        with patch.object(self.admission, "_read_account_authority", side_effect=drain_before_writer):
            self.assertEqual(self.admission.claim_ready(), ())
        self.assertFalse(self.calls)
        self._assert_drained_original(claim)

    def test_drain_before_intent_uses_original_before_send_rejection(self):
        self.submit("drain-intent")
        context = self.admission.claim_next()
        self.admission.stop()
        with self.assertRaises(AdmissionLost):
            context.before_send_with_marker()
        self._assert_drained_original(context)

    def test_drain_during_uncommitted_send_marker_rolls_it_back(self):
        self.submit("drain-marker")
        context = self.admission.claim_next()
        write = self.store.write_receipt

        def stop_in_writer(db, kind, owner, rid, record, *args, **kwargs):
            value = write(db, kind, owner, rid, record, *args, **kwargs)
            if record.get("_submission_started"):
                self.admission._stop.set()
            return value

        with patch.object(self.store, "write_receipt", stop_in_writer):
            with self.assertRaises(AdmissionLost):
                context.before_send_with_marker()
        self._assert_drained_original(context)

    def test_drain_waits_for_actual_sender_to_store_receipt_before_returning(self):
        sent, respond, stopped = threading.Event(), threading.Event(), threading.Event()
        self.submit("in-flight-at-stop")

        def send(body, on_cursor):
            current_request.get().before_send_with_marker()
            sent.set()
            if not respond.wait(4):
                raise TimeoutError("test response withheld")
            return {"content": "saved at shutdown"}

        def stop():
            self.admission.stop()
            stopped.set()

        self.text.runner = send
        self.admission.start()
        try:
            self.assertTrue(sent.wait(3))
            stopper = threading.Thread(target=stop)
            stopper.start()
            self.assertTrue(self.admission._stop.wait(1))
            self.assertFalse(stopped.wait(.15), "shutdown completed with an unsaved response")
        finally:
            respond.set()
            self.admission.stop()
            if sent.is_set():
                stopper.join(2)
        self.assertTrue(stopped.is_set())
        row = self.read("text", "happy", "in-flight-at-stop")
        self.assertEqual((row["status"], row["content"]), ("succeeded", "saved at shutdown"))
        self.assertFalse(row["_executing"])
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in row["_execution_timeline"]), 1)
        self.assertIsNone(build(self.root, self.clock)[2].claim_next())

    def test_drain_waits_for_original_read_and_releases_unlaunched_permit(self):
        opened, answer, stopped = threading.Event(), threading.Event(), threading.Event()
        releases, calls = [], []

        def read(owner, request_id):
            calls.append((owner, request_id))
            opened.set()
            answer.wait(4)

        def stop():
            self.admission.stop()
            stopped.set()

        with patch.object(self.admission, "_acquire_original_read", return_value=(None, lambda: releases.append(1))):
            self.assertTrue(self.admission._dispatch_original_read("text", "owner", "existing", read, {}))
            self.assertTrue(opened.wait(2))
            stopper = threading.Thread(target=stop)
            stopper.start()
            try:
                self.assertTrue(self.admission._stop.wait(1))
                self.assertFalse(stopped.wait(.15), "old result read is still in flight")
                self.assertFalse(self.admission._dispatch_original_read("text", "owner", "late", read, {}))
            finally:
                answer.set()
                stopper.join(2)
        self.assertTrue(stopped.is_set())
        self.assertEqual(calls, [("owner", "existing")])
        self.assertEqual(len(releases), 2)

    def test_drain_interrupts_unsent_file_backoff_and_requeues_only_the_original(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("preparing-at-stop")
        waiting, finished = threading.Event(), threading.Event()
        clock = AccountRequestClock("fixture")
        clock.cooldown_until = time.monotonic() + 120
        contexts, attempted = [], []
        original_wait = self.admission._capacity_condition.wait

        def observe(timeout=None):
            if timeout and timeout > 60:
                waiting.set()
            return original_wait(timeout)

        def prepare(body, on_cursor):
            contexts.append(current_request.get())
            try:
                clock.request(lambda *a, **kw: attempted.append("file"), "POST", "https://provider/backend-api/files")
            finally:
                finished.set()

        self.text.runner = prepare
        with patch.object(self.admission._capacity_condition, "wait", side_effect=observe):
            self.admission.start()
            try:
                self.assertTrue(waiting.wait(3))
            finally:
                self.admission.stop()
        self.assertTrue(finished.wait(1))
        self.assertEqual(attempted, [])
        self.assertFalse(clock.lock.locked())
        self._assert_drained_original(contexts[0])

    def test_drain_cancels_queued_binding_get_before_first_send_and_releases_fifo(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("binding-get-before-send")
        clock = AccountRequestClock("binding-fixture")
        clock.cooldown_until = time.monotonic() + 3
        registered, finished = threading.Event(), threading.Event()
        contexts, attempted = [], []
        original_turn = clock._ordinary_read_turn

        def observe(*args, **kwargs):
            result = original_turn(*args, **kwargs)
            registered.set()
            return result

        def prepare(body, on_cursor):
            contexts.append(current_request.get())
            try:
                clock.request(lambda *a, **kw: attempted.append("get"), "GET",
                              "https://provider/backend-api/conversation/previous")
            finally:
                finished.set()

        self.text.runner = prepare
        with patch.object(clock, "_ordinary_read_turn", side_effect=observe):
            self.admission.start()
            try:
                self.assertTrue(registered.wait(3))
                self.assertTrue(self.admission.stop(timeout=1), "binding GET waited for the full cooldown")
            finally:
                self.admission.stop(timeout=5)
        self.assertTrue(finished.is_set())
        self.assertFalse(attempted)
        self.assertFalse(clock.ordinary_read_queue)
        self.assertFalse(clock.lock.locked())
        self._assert_drained_original(contexts[0])

    def test_drain_waiting_for_second_binding_releases_only_owned_lock_and_closes_backend(self):
        from services import conversation_binding_service as binding
        self.submit("waiting-for-source-lock")
        first, other = threading.Lock(), threading.Lock()
        blocked = threading.Event()
        other.acquire()
        contexts, order = [], []
        backend = SimpleNamespace(close=lambda: order.append("close"))

        def lookup(name, client):
            order.append(name)
            if name == "second":
                blocked.set()
                return other
            return first

        def run(body, on_cursor):
            ctx = current_request.get()
            contexts.append(ctx)
            ctx.gallery_handoff_original = dict(provider_binding_id="first", client_conversation_id="a",
                                                provider_account_identity="account-0")
            return binding.ConversationBindingService().complete_text(dict(
                provider_binding_id="second", client_conversation_id="b",
                provider_account_identity="account-0", messages=[{"role": "user", "content": "hello"}]))

        self.text.runner = run
        with (patch.object(binding.account_service, "get_bound_account_identity", return_value="account-0"),
              patch.object(binding.account_service, "get_bound_text_access_token", return_value="local"),
              patch.object(binding.account_service, "conversation_binding_lock", side_effect=lookup),
              patch.object(binding, "OpenAIBackendAPI", return_value=backend)):
            self.admission.start()
            try:
                self.assertTrue(blocked.wait(3))
                self.assertTrue(first.locked())
                self.assertTrue(self.admission.stop(timeout=1))
                self.assertTrue(other.locked())
                self.assertFalse(first.locked())
            finally:
                other.release()
                self.admission.stop(timeout=3)
        self.assertEqual(order, ["first", "second", "close"])
        self._assert_drained_original(contexts[0])

    def test_drain_between_lock_acquire_and_use_releases_owned_binding(self):
        from services.request_context import bounded_lock
        self.submit("stop-binding-race")
        context = self.admission.claim_next()
        held = threading.Lock()

        def acquire(timeout):
            acquired = held.acquire(timeout=timeout)
            self.admission.stop()
            return acquired

        lock = SimpleNamespace(acquire=acquire, release=held.release)
        with self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
            with executing(context), bounded_lock(lock, stop_preparation=True):
                self.fail("entered a stopped binding")
        self.assertFalse(held.locked())
        self._assert_drained_original(context)

    def test_drain_during_read_capacity_wait_releases_only_this_position(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("capacity-stop")
        context = self.admission.claim_next()
        clock = AccountRequestClock("capacity")
        calls = []

        def wait(delay):
            clock.ordinary_read_queue.append(dict(owner="next", until=time.monotonic() + 30))
            self.admission.stop()

        with (executing(context), patch.object(clock, "_try_read_slot", return_value=None),
              patch.object(clock.read_capacity_changed, "wait", side_effect=wait)):
            with self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
                clock.request(lambda *a, **kw: calls.append("send"), "GET",
                              "https://provider/backend-api/conversation/old")
        self.assertEqual(calls, [])
        self.assertEqual([x["owner"] for x in clock.ordinary_read_queue], ["next"])
        self._assert_drained_original(context)

    def test_drain_does_not_abort_binding_read_already_in_transport(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("binding-get-on-wire")
        context = self.admission.claim_next()
        entered, answer = threading.Event(), threading.Event()
        clock = AccountRequestClock("wire")
        result = SimpleNamespace(status_code=200, headers={})
        returned = []

        def send(*args, **kwargs):
            entered.set()
            if not answer.wait(4):
                raise TimeoutError("response withheld")
            return result

        def running():
            with executing(context):
                returned.append(clock.request(send, "GET", "https://provider/backend-api/conversation/old"))
                with self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
                    context.before_send_with_marker()

        worker = self.admission._start_worker("test-running-get", running)
        try:
            self.assertTrue(entered.wait(3))
            self.assertFalse(self.admission.stop(timeout=.1))
        finally:
            answer.set()
            worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(returned, [result])
        self._assert_drained_original(context)

    def test_drain_does_not_interrupt_confirmation_after_send(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("sent-original-get")
        context = self.admission.claim_next()
        context.before_send_with_marker()
        self.admission.stop()
        clock = AccountRequestClock("result")
        result = SimpleNamespace(status_code=200, headers={})
        with executing(context):
            response = clock.request(lambda *a, **kw: result, "GET",
                                     "https://provider/backend-api/conversation/old")
        self.assertIs(response, result)
        self.assertTrue(context.receipt()["_submission_started"])
        self.assertNotEqual(context.receipt()["status"], "queued")

    def test_drain_can_interrupt_real_binding_lookup_while_account_state_is_held(self):
        self.submit("account-lock-stop")
        context = self.admission.claim_next()
        entered, done = threading.Event(), threading.Event()
        errors = []

        def lookup():
            with executing(context):
                entered.set()
                try:
                    self.accounts.conversation_binding_lock("binding", "customer")
                except AdmissionLost as exc:
                    errors.append(str(exc))
                finally:
                    done.set()

        thread = threading.Thread(target=lookup)
        try:
            with self.accounts._lock:
                thread.start()
                self.assertTrue(entered.wait(2))
                self.admission.stop()
                self.assertTrue(done.wait(1), "binding registry waited for the account transaction")
        finally:
            thread.join(2)
        self.assertEqual(errors, ["PROVIDER_STOPPING"])
        self._assert_drained_original(context)

    def test_drain_after_image_prefix_preserves_marker_during_next_binding_read(self):
        from services.account_request_pacing import AccountRequestClock
        self.image("partial-drain-read")
        context = self.admission.claim_next()
        self.admission.update_claim(context, _expected_sends=2)
        context.image_slot(0)
        context.before_send_with_marker()
        context.image_slot_complete(0)
        context.image_slot(1)
        self.admission.stop()
        clock = AccountRequestClock("slot")
        with executing(context), self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
            clock.request(lambda *a, **kw: self.fail("GET after stop"), "GET",
                          "https://provider/backend-api/conversation/old")
        row = context.receipt()
        self.assertEqual((row["_completed_slot"], row["_last_sent_sequence"]), (0, 0))
        self.assertTrue(row["_submission_started"])
        self.assertNotEqual(row["status"], "queued")
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in row["_execution_timeline"]), 1)

    def test_drain_preserves_archive_and_reserved_original_read_even_in_nested_context(self):
        from services.account_request_pacing import AccountRequestClock
        from services.request_context import guarding_archive, reserving_original_read
        self.submit("archive-read")
        context = self.admission.claim_next()
        self.admission.stop()
        guard = []
        response = SimpleNamespace(status_code=200, headers={})
        for scope in (guarding_archive(lambda: guard.append(1), read_owner="archiver"),
                      reserving_original_read("original-results")):
            clock = AccountRequestClock("archive")
            with executing(context), scope:
                self.assertIs(clock.request(lambda *args, **kw: response, "GET",
                                            "https://provider/backend-api/conversation/old"), response)
            self.assertFalse(clock.ordinary_read_queue)
        self.assertTrue(guard)

    def test_unsent_read_ticket_is_short_even_if_shutdown_cannot_take_cleanup_lock(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("long-read")
        context = self.admission.claim_next()
        clock = AccountRequestClock("blocked")
        clock.cooldown_until = time.monotonic() + 1800
        delays = []

        def stop_and_hold(delay):
            delays.append(delay)
            self.admission.stop()
            self.assertTrue(clock.lock.acquire(blocking=False))
            return True

        with (executing(context), patch.object(self.admission._capacity_condition, "wait", side_effect=stop_and_hold)):
            try:
                with self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
                    clock.request(lambda *a, **kw: self.fail("sent"), "GET",
                                  "https://provider/backend-api/conversation/old")
                self.assertTrue(clock.lock.locked())
                self.assertEqual(len(clock.ordinary_read_queue), 1)
                self.assertLessEqual(clock.ordinary_read_queue[0]["until"], time.monotonic() + 30)
                self.assertGreater(clock.cooldown_until, time.monotonic() + 1750)
                self.assertLess(delays[0], 30)
            finally:
                if clock.lock.locked():
                    clock.lock.release()
        self._assert_drained_original(context)

    def test_drain_preparation_get_through_text_service_keeps_original_retryable(self):
        from services import conversation_binding_service as binding
        from services.account_request_pacing import AccountRequestClock
        self.submit("preflight-through-text")
        contexts, closed, sends = [], [], []
        clock = AccountRequestClock("text-preflight")
        clock.cooldown_until = time.monotonic() + 900
        registered = threading.Event()

        def fetch(conversation):
            contexts.append(current_request.get())
            return clock.request(lambda *a, **kw: sends.append("GET"), "GET",
                                 "https://provider/backend-api/conversation/" + conversation)

        def run(body, on_cursor):
            return binding.ConversationBindingService().complete_text(dict(
                provider_binding_id="binding", client_conversation_id="local",
                provider_account_identity="account-0", conversation_id="previous",
                parent_message_id="parent", messages=[{"role": "user", "content": "hello"}]))

        backend = SimpleNamespace(close=lambda: closed.append(1), _get_conversation=fetch)
        self.text.runner = run
        original_wait = self.admission._capacity_condition.wait

        def notify(delay=None):
            if delay and delay > 5:
                registered.set()
            return original_wait(delay)

        with (patch.object(binding.account_service, "get_bound_account_identity", return_value="account-0"),
              patch.object(binding.account_service, "get_bound_text_access_token", return_value="local"),
              patch.object(binding.account_service, "conversation_binding_lock",
                           side_effect=self.accounts.conversation_binding_lock),
              patch.object(binding, "OpenAIBackendAPI", return_value=backend),
              patch.object(self.admission._capacity_condition, "wait", side_effect=notify)):
            self.admission.start()
            try:
                self.assertTrue(registered.wait(3))
            finally:
                self.assertTrue(self.admission.stop())
        self.assertEqual((closed, sends), ([1], []))
        self.assertFalse(clock.ordinary_read_queue)
        self._assert_drained_original(contexts[0])

    def test_lost_heartbeat_releases_stale_binding_and_fifo_without_stopping_the_pool(self):
        from services.account_request_pacing import AccountRequestClock
        from services.request_context import bounded_lock
        self.submit("lost-during-prepare")
        claim = self.admission.claim_next()
        self.admission.CLAIM_SECONDS = .6
        clock = AccountRequestClock("long-queue")
        clock.cooldown_until = time.monotonic() + 900
        binding = threading.Lock()
        registered = threading.Event()
        sends = []
        original = clock._ordinary_read_turn

        def ticket(*args, **kwargs):
            result = original(*args, **kwargs)
            registered.set()
            return result

        def waiting(body, on_cursor):
            with bounded_lock(binding, stop_preparation=True):
                clock.request(lambda *a, **kw: sends.append("GET"), "GET",
                              "https://provider/backend-api/conversation/old")
                current_request.get().before_send_with_marker()
                sends.append("POST")

        self.text.runner = waiting
        with patch.object(clock, "_ordinary_read_turn", side_effect=ticket):
            worker = self.admission._start_worker("test-old-preparation", self.admission.execute, claim)
            try:
                self.assertTrue(registered.wait(3))
                self.assertTrue(binding.locked())
                self.clock.now += 35
                successor = self.admission.claim_next()
                self.assertIsNotNone(successor)
                self.assertNotEqual(claim.claim, successor.claim)
                snapshot = successor.receipt()
                worker.join(2)
                self.assertFalse(worker.is_alive(), "stale owner kept its binding after renewal was rejected")
                self.assertFalse(binding.locked())
                self.assertFalse(clock.ordinary_read_queue)
                self.assertFalse(self.admission._stop.is_set())
                self.assertEqual(successor.receipt(), snapshot)
                self.assertEqual(sends, [])
                def succeed(body, on_cursor):
                    with bounded_lock(binding, stop_preparation=True):
                        current_request.get().before_send_with_marker()
                        sends.append("POST")
                        return {"content":"new owner"}
                self.text.runner = succeed
                self.admission.execute(successor)
                self.assertEqual(sends, ["POST"])
                self.assertEqual(successor.receipt()["content"], "new owner")
            finally:
                self.admission.stop(timeout=3)

    def test_failed_heartbeat_honours_last_committed_lease_then_interrupts_fifo(self):
        from services.account_request_pacing import AccountRequestClock
        self.submit("interrupted-renewal")
        updates = []
        update = self.text._update

        def collect(*args, **changes):
            result = update(*args, **changes)
            updates.append(changes.get("status"))
            return result

        self.admission.CLAIM_SECONDS = .75
        claim = self.admission.claim_next()
        clock = AccountRequestClock("interrupted-renewal")
        clock.cooldown_until = time.monotonic() + 900
        entered = threading.Event()
        sends = []
        original = clock._ordinary_read_turn

        def ticket(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            return result

        def waiting(body, on_cursor):
            clock.request(lambda *a, **kw: sends.append("GET"), "GET",
                          "https://provider/backend-api/conversation/old")
            current_request.get().before_send_with_marker()
            sends.append("POST")

        self.text.runner = waiting
        with (patch.object(clock, "_ordinary_read_turn", side_effect=ticket),
              patch.object(self.text, "_update", side_effect=collect),
              patch.object(self.admission, "renew_claim", side_effect=OSError("storage unavailable"))):
            worker = self.admission._start_worker("test-interrupted-renewal", self.admission.execute, claim)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(claim._renewal_ended.wait(2))
                self.assertTrue(worker.is_alive())
                self.assertEqual(len(clock.ordinary_read_queue), 1)
                # The test wall clock is frozen. Even then the last known
                # lease must expire, without waiting for the 900s cooldown.
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertFalse(clock.ordinary_read_queue)
                self.assertFalse(sends)
                self.assertFalse(self.admission._stop.is_set())
                saved = claim.receipt()
                self.assertFalse(saved.get("_submission_started"))
                self.assertEqual(saved["status"], "queued")
                self.assertNotIn("unknown", updates)
                self.assertIsNone(saved.get("_claim_id"))
                self.clock.now += 2
                successor = self.admission.claim_next()
                self.assertEqual(successor.request_id, claim.request_id)
                self.assertNotEqual(successor.claim, claim.claim)

                def finish(body, on_cursor):
                    current_request.get().before_send_with_marker()
                    sends.append("POST")
                    return {"content": "resumed"}

                self.text.runner = finish
                self.admission.execute(successor)
                self.assertEqual(sends, ["POST"])
                self.assertEqual(successor.receipt()["content"], "resumed")
            finally:
                self.admission.stop(timeout=3)

    def test_lost_heartbeat_wrapped_binding_error_keeps_unsent_original_in_both_handlers(self):
        from services.conversation_binding_service import ConversationBindingError
        from services.request_context import bounded_lock
        received = []

        def blocked(*args, **kw):
            context = current_request.get()
            self.assertTrue(context._renewal_ended.wait(2))
            try:
                with bounded_lock(threading.Lock(), stop_preparation=True):
                    received.append("stale upstream call")
            except AdmissionLost as exc:
                received.append(context.kind)
                raise ConversationBindingError("read aborted", code="CONVERSATION_OUTCOME_UNKNOWN") from exc

        self.text.runner = blocked
        self.images.generation_handler = blocked
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        with patch.object(self.admission, "renew_claim", side_effect=AdmissionLost("claim expired")):
            for kind, submit in (("text", self.submit), ("image", self.image)):
                with self.subTest(kind=kind):
                    submit(f"unsent-wrapped-{kind}")
                    context = self.admission.claim_next()
                    self.assertEqual(context.kind, kind)
                    with patch.object(self.admission, "CLAIM_SECONDS", .15):
                        self.admission.execute(context)
                    receipt = context.receipt()
                    self.assertEqual(receipt["status"], "queued")
                    self.assertEqual(receipt["upstream_outcome"], "not_sent")
                    self.assertFalse(receipt.get("_submission_started"))
                    self.assertIsNone(receipt.get("_claim_id"))
                    self.assertNotEqual(receipt.get("error_code"), "CONVERSATION_OUTCOME_UNKNOWN")
        self.assertEqual(received, ["text", "image"])

    def test_lost_heartbeat_during_terminal_image_proof_keeps_original_pending(self):
        from services.image_thread import ImageThreadError
        self.image("terminal-recheck")
        context = self.admission.claim_next()
        marker = {"proof_kind": "confirmed", "previous_request_id": "original"}
        self.admission.update_claim(context, _confirmed_terminal_successor=marker)
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))

        def interrupted(identity, request_id):
            self.assertTrue(context._renewal_ended.wait(2))
            try:
                context.check_preparation_owner()
            except AdmissionLost as exc:
                raise ImageThreadError("IMAGE_THREAD_READ_UNAVAILABLE") from exc

        with (patch.object(self.images, "failure_continuation", side_effect=interrupted) as reader,
              patch.object(self.admission, "renew_claim", side_effect=AdmissionLost("revoked")),
              patch.object(self.admission, "CLAIM_SECONDS", .15)):
            self.admission.execute(context)
        reader.assert_called_once()
        saved = context.receipt()
        self.assertEqual(saved["status"], "queued")
        self.assertEqual(saved["_confirmed_terminal_successor"], marker)
        self.assertIsNone(saved.get("_claim_id"))
        self.assertFalse(saved.get("_submission_started"))
        self.assertNotEqual(saved.get("error_code"), "COMPLETION_CONFIRMED_IMAGE_UNAVAILABLE")
        self.clock.now += 2
        self.assertEqual(self.admission.claim_next().request_id, context.request_id)

    def test_lost_heartbeat_abandons_waiting_lock_without_releasing_its_holder(self):
        from services.request_context import bounded_lock
        self.submit("lost-at-lock")
        claim = self.admission.claim_next()
        self.admission.CLAIM_SECONDS = .6
        binding = threading.Lock()
        registration = threading.Event()
        acquired = []

        def waiting(body, on_cursor):
            registration.set()
            with bounded_lock(binding, stop_preparation=True):
                acquired.append("stale")

        self.text.runner = waiting
        with binding:
            worker = self.admission._start_worker("test-lost-binding", self.admission.execute, claim)
            try:
                self.assertTrue(registration.wait(3))
                self.clock.now += 35
                successor = self.admission.claim_next()
                self.assertIsNotNone(successor)
                saved = successor.receipt()
                worker.join(2)
                self.assertFalse(worker.is_alive(), "lost worker waited for someone else's lock")
                self.assertTrue(binding.locked())
                self.assertEqual(saved, successor.receipt())
                self.assertFalse(acquired)
            finally:
                self.admission.stop(timeout=3)

    def _image_for_drain(self):
        self.image("image-original")
        with self.store.transaction() as db:
            row = self.store.read_receipt(db, "image", "happy", "image-original")
            row.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN", error="unknown",
                       upstream_outcome="unknown", _submission_started=True, _turn_reserved=True,
                       conversation_id="old-conversation", request_message_id="old-send")
            self.store.write_receipt(db, "image", "happy", "image-original", row)
        return row

    def test_drain_waits_for_image_poll_and_persistence(self):
        self._image_for_drain()
        entered, respond, finished = threading.Event(), threading.Event(), threading.Event()

        def poll(key, *_):
            entered.set()
            try:
                self.assertTrue(respond.wait(4))
                self.images._update_task(key, status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                                         recovery_next_at=5400)
            finally:
                finished.set()

        with patch.object(self.images, "_run_resume_poll", poll):
            self.images.resume_poll({"id": "happy"}, "image-original")
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(self.admission.stop(timeout=.05))
            finally:
                respond.set()
                self.assertTrue(finished.wait(2))
                self.assertTrue(self.admission.stop(timeout=2))
        row = self.read("image", "happy", "image-original")
        self.assertFalse(row["_executing"])
        self.assertTrue(row["_submission_started"])
        self.assertEqual((row["request_message_id"], row["recovery_next_at"]), ("old-send", 5400))

    def test_drain_refuses_late_image_resume_without_changing_receipt(self):
        self._image_for_drain()
        before = self.read("image", "happy", "image-original")
        self.admission.stop()
        with patch.object(self.images, "_run_resume_poll") as poll:
            self.images.resume_poll({"id": "happy"}, "image-original")
            self.assertEqual(before, self.read("image", "happy", "image-original"))
            poll.assert_not_called()

    def test_drain_failed_image_launch_leaves_the_unchanged_original(self):
        self._image_for_drain()
        before = self.read("image", "happy", "image-original")
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("launch failed")):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                self.images.resume_poll({"id": "happy"}, "image-original")
        self.assertEqual(before, self.read("image", "happy", "image-original"))
        self.assertTrue(self.admission.stop(timeout=0))

    def test_drain_rolled_back_image_claim_never_polls(self):
        self._image_for_drain()
        before = self.read("image", "happy", "image-original")
        with patch.object(self.images, "_run_resume_poll") as poll:
            with patch.object(self.images, "_save_locked", side_effect=RuntimeError("commit failed")):
                with self.assertRaisesRegex(RuntimeError, "commit failed"):
                    self.images.resume_poll({"id": "happy"}, "image-original")
            self.assertTrue(self.admission.stop(timeout=2))
            self.assertEqual(before, self.read("image", "happy", "image-original"))
            poll.assert_not_called()

    def test_drain_between_image_slots_preserves_the_sent_prefix(self):
        self.image("partial-drain")
        context = self.admission.claim_next()
        self.admission.update_claim(context, _expected_sends=2)
        context.image_slot(0)
        context.before_send_with_marker()
        context.image_slot_complete(0)
        self.admission.update_claim(context, _scheduling={"min_send_interval_seconds": 120})
        self.admission.stop()
        with patch("services.pool_admission.time.sleep", side_effect=AssertionError("sleep after stop")):
            with self.assertRaisesRegex(AdmissionLost, "PROVIDER_STOPPING"):
                context.image_slot(1)
        row = context.receipt()
        self.assertEqual((row["_completed_slot"], row["_last_sent_sequence"]), (0, 0))
        self.assertTrue(row["_submission_started"])
        self.assertNotEqual(row["status"], "queued")
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in row["_execution_timeline"]), 1)

    def test_drain_keeps_submitted_original_and_finishes_its_response(self):
        self.submit("drain-after-send")
        context = self.admission.claim_next()

        def in_flight(_body, on_cursor):
            context.before_send_with_marker()
            self.admission.stop()
            return {"content": "saved-after-stop"}

        self.text.runner = in_flight
        self.admission.execute(context)
        with self.store.connect() as db:
            row = self.store.read_receipt(db, "text", "happy", context.request_id)
        self.assertEqual((row["status"], row.get("content")), ("succeeded", "saved-after-stop"))
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in row["_execution_timeline"]), 1)
        self.assertIsNone(build(self.root, self.clock)[2].claim_next())

    def test_free_chat_summary_claim_and_send_use_observed_model(self):
        self.accounts.update_account("fixture-token-0", {"type": "Free"})
        self.admission.model_types = lambda _: ModelRoute(
            account_types=frozenset({"free"}), account_identities=frozenset({"account-0"}))
        row = self.admission.resource_snapshot()["accounts"][0]
        self.assertTrue(row["chat_eligible"])
        self.assertEqual(row["image"]["dispatchable_now"], 1)
        self.submit("free-text")
        context = self.admission.claim_next()
        self.assertIsNotNone(context)
        self.admission.execute(context)
        self.assertEqual([item[1] for item in self.calls], ["free-text"])

    def test_free_image_uses_live_model_evidence_and_respects_chat_concurrency(self):
        from services.model_service import ModelCatalogService
        self.accounts.update_account("fixture-token-0", {"type": "Free", "limits_progress": [
            {"feature_name": "image_gen", "remaining": 5}]})
        catalog = ModelCatalogService(self.accounts)
        self.assertEqual(len(catalog.image_capability_rows()), 1)
        self.image("first")
        self.image("second")
        context = self.admission.claim_next()
        self.assertIsNotNone(context)
        context.before_send()
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["image"]["dispatchable_now"], 0)

    def test_free_image_generic_quota_alone_cannot_enable_generation(self):
        self.accounts.update_account("fixture-token-0", {"type": "Free", "limits_progress": []})
        self.image("no-observation")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["image"]["dispatchable_now"], 0)

    def test_unrecognized_plan_image_claim_requires_live_capacity(self):
        self.accounts.update_account("fixture-token-0", {"type": "Pro Max"})
        self.image("image-with-capability")
        context = self.admission.claim_next()
        self.assertIsNotNone(context)
        self.accounts.update_account("fixture-token-0", {"limits_progress": [
            {"feature_name": "image_gen", "remaining": 0}]})
        with self.assertRaises(AdmissionLost):
            context.before_send()

    def test_inactive_text_work_does_not_refresh_catalog_and_resume_keeps_id(self):
        self.submit("paused-catalog")
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "paused-catalog")
            key = "work:paused-catalog"
            receipt["_work_key"] = key
            self.store.write_receipt(db, "text", "happy", "paused-catalog", receipt)
            self.store.set_runtime(db, key, {"key": key, "state": "paused", "slot_held": False})
        with patch.object(self.admission, "_types", return_value={"Plus"}) as route:
            self.assertIsNone(self.admission.claim_next())
            route.assert_not_called()
            with self.store.transaction() as db:
                work = self.store.runtime(db, key)
                work["state"] = "active"
                self.store.set_runtime(db, key, work)
            context = self.admission.claim_next()
            self.assertEqual(context.request_id, "paused-catalog")
            route.assert_called_once_with("fixture-text")
        self.assertEqual(self.calls, [])

    def test_recovery_loop_rescans_due_original_while_claim_pass_blocks(self):
        """A later due original is not held behind a synchronous claim pass."""
        self.submit("later-original")
        self.text._update(
            "happy", "later-original", status="unknown",
            provider_account_identity="account-0", provider_binding_id="binding-0",
            conversation_id="later-original", request_message_id="message-later-original",
            _submission_started=True, _turn_reserved=False, _executing=False,
            upstream_outcome="unknown", recovery_next_at=self.clock() + 1,
        )
        claim_entered, release_claim, claim_finished = threading.Event(), threading.Event(), threading.Event()
        first_scan, dispatched = threading.Event(), threading.Event()
        scan_count = [0]
        original_recover_one = self.admission.recover_one

        def slow_claim():
            claim_entered.set()
            release_claim.wait(5)
            claim_finished.set()
            return None

        def recover(*, background=False):
            self.assertTrue(background)
            scan_count[0] += 1
            try:
                return original_recover_one(background=background)
            finally:
                if scan_count[0] == 1:
                    first_scan.set()

        self.admission.claim_ready = slow_claim
        self.admission.recover_one = recover
        self.admission.recoveries["text"] = lambda _owner, request_id: (
            dispatched.set() if request_id == "later-original" else None)
        worker = threading.Thread(target=self.admission._loop, name="fixture-admission-loop")
        worker.start()
        try:
            self.assertTrue(claim_entered.wait(1))
            self.assertTrue(first_scan.wait(1))
            self.clock.now += 1
            self.assertTrue(dispatched.wait(2))
            self.assertFalse(claim_finished.is_set())
        finally:
            self.admission._stop.set()
            release_claim.set()
            self.admission.wake()
            worker.join(2)
        recovery = self.admission._recovery_thread
        if recovery is not None:
            recovery.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(recovery is not None and recovery.is_alive())
        self.assertGreaterEqual(scan_count[0], 2)

    def test_daemon_saves_result_and_replenishes_without_consumer_polling(self):
        """The consumer can disconnect after acceptance; Provider owns progress."""
        first_started, release_first = threading.Event(), threading.Event()
        finished = {name: threading.Event() for name in ("first", "next")}
        sends = []

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            sends.append(context.request_id)
            if context.request_id == "first":
                first_started.set()
                self.assertTrue(release_first.wait(5))
            else:
                # The next send observes the first result already committed.
                with self.store.connect() as db:
                    saved = self.store.read_receipt(db, "text", "happy", "first")
                self.assertEqual(saved["status"], "succeeded")
                self.assertEqual(saved["content"], "saved-first")
            return {"content": "saved-" + context.request_id}

        self.text.runner = runner
        execute = self.admission.execute
        def observed_execute(context):
            try:
                execute(context)
            finally:
                finished[context.request_id].set()
        self.admission.execute = observed_execute
        self.submit("first")
        self.submit("next")
        with patch.object(self.text, "read", side_effect=AssertionError("consumer read is not required")), \
             patch.object(self.admission, "_start_image_capability_refresh", return_value=None):
            self.admission.start()
            try:
                self.assertTrue(first_started.wait(3))
                self.assertEqual(sends, ["first"])
                with self.store.connect() as db:
                    self.assertEqual(self.store.read_receipt(db, "text", "happy", "next")["status"], "queued")
                release_first.set()
                self.assertTrue(finished["next"].wait(3))
                self.assertTrue(finished["first"].wait(3))
            finally:
                release_first.set()
                self.admission.stop()
                for event in finished.values():
                    event.wait(3)
                if self.admission._recovery_thread is not None:
                    self.admission._recovery_thread.join(2)
        self.assertEqual(sends, ["first", "next"])
        restarted = TextTaskService(self.store.path, runner=lambda *_a, **_k: self.fail("must not resend"))
        for name in finished:
            saved = restarted.read_snapshot("happy", name)
            self.assertEqual(saved["status"], "succeeded")
            self.assertEqual(saved["content"], "saved-" + name)

    def test_image_daemon_saves_result_and_replenishes_without_consumer_polling(self):
        first_started, release_first = threading.Event(), threading.Event()
        finished = {name: threading.Event() for name in ("image-first", "image-next")}
        sends = []
        self.admission.settings = lambda: {"image_account_concurrency": 1, "codex_max_concurrency": 1}

        def generate(payload):
            context = current_request.get()
            context.before_send()
            sends.append(context.request_id)
            if context.request_id == "image-first":
                first_started.set()
                self.assertTrue(release_first.wait(5))
            else:
                with self.store.connect() as db:
                    saved = self.store.read_receipt(db, "image", "happy", "image-first")
                self.assertEqual(saved["status"], "success")
                self.assertEqual(saved["data"], [{"b64_json": "aGVsbG8="}])
            return {"data": [{"b64_json": "aGVsbG8="}],
                    "_provider_binding_id": payload["provider_binding_id"],
                    "_provider_account_identity": payload["provider_account_identity"],
                    "_conversation_id": "chat-" + context.request_id,
                    "_parent_message_id": "final-" + context.request_id}

        self.images = ImageTaskService(self.root / "image_tasks.json", admission=self.admission,
                                       store=self.store, generation_handler=generate)
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        execute = self.admission.execute
        def observed_execute(context):
            try:
                execute(context)
            finally:
                finished[context.request_id].set()
        self.admission.execute = observed_execute
        self.image("image-first")
        self.image("image-next")
        with patch.object(self.images, "list_tasks", side_effect=AssertionError("consumer read is not required")), \
             patch.object(self.admission, "_start_image_capability_refresh", return_value=None):
            self.admission.start()
            try:
                self.assertTrue(first_started.wait(3))
                self.assertEqual(sends, ["image-first"])
                release_first.set()
                self.assertTrue(finished["image-next"].wait(3))
                self.assertTrue(finished["image-first"].wait(3))
            finally:
                release_first.set()
                self.admission.stop()
                for event in finished.values():
                    event.wait(3)
                if self.admission._recovery_thread is not None:
                    self.admission._recovery_thread.join(2)
        self.assertEqual(sends, ["image-first", "image-next"])
        with self.store.connect() as db:
            for name in finished:
                saved = self.store.read_receipt(db, "image", "happy", name)
                self.assertEqual(saved["status"], "success")
                self.assertEqual(saved["data"], [{"b64_json": "aGVsbG8="}])

    def test_restarted_daemon_recovers_original_and_replenishes_without_consumer(self):
        """Persisted UNKNOWN needs only the Provider's original-read worker."""
        from unittest.mock import Mock
        from test.test_unknown_turn_recovery import document

        self.submit("original")
        self.text._update(
            "happy", "original", status="unknown", _submission_started=True,
            _turn_reserved=True, _executing=False, upstream_outcome="unknown",
            provider_binding_id="binding-0", provider_account_identity="account-0",
            conversation_id="original-conversation", request_message_id="original-user",
            request_parent_message_id="parent", recovery_next_at=0,
        )
        self.submit("next-after-recovery")
        self.assertIsNone(self.admission.claim_next())
        original_reads, sends = [], []
        finished = threading.Event()

        def reader(receipt):
            original_reads.append(receipt["request_id"])
            upstream = document(receipt)
            upstream["mapping"][upstream["current_node"]]["message"]["content"]["parts"] = ["recovered-original"]
            return ConversationBindingService._read_text_request_result(Mock(), receipt, document=upstream)

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            sends.append(context.request_id)
            return {"content": "next-result"}

        # Rebuild the service from disk before starting the ordinary daemon.
        self.text = TextTaskService(self.store.path, runner=runner, recovery_reader=reader,
                                    admission=self.admission, clock=self.clock)
        self.admission.recoveries["text"] = self.text.read
        execute = self.admission.execute
        def observed_execute(context):
            try:
                execute(context)
            finally:
                finished.set()
        self.admission.execute = observed_execute
        with patch.object(self.admission, "_start_image_capability_refresh", return_value=None):
            self.admission.start()
            try:
                self.assertTrue(finished.wait(4))
            finally:
                self.admission.stop()
                if self.admission._recovery_thread is not None:
                    self.admission._recovery_thread.join(2)
        self.assertEqual(original_reads, ["original"])
        self.assertEqual(sends, ["next-after-recovery"])
        with self.store.connect() as db:
            original = self.store.read_receipt(db, "text", "happy", "original")
            following = self.store.read_receipt(db, "text", "happy", "next-after-recovery")
        self.assertEqual(original["status"], "succeeded")
        self.assertEqual(original["content"], "recovered-original")
        self.assertEqual(original["request_message_id"], "original-user")
        self.assertFalse(original["_turn_reserved"])
        self.assertEqual(following["status"], "succeeded")
        self.assertEqual(following["content"], "next-result")

    def test_recovery_candidate_reads_preserve_terminal_payloads_and_late_completion(self):
        large_saved = [{"b64_json": "completed-payload-must-not-be-decoded" * 10000}]
        rows = {
            "saved": {"status": "success", "data": large_saved},
            "ready": {"status": "success", "data": large_saved, "_completion": {"state": "result_ready"}},
            "closed": {"status": "success", "data": large_saved, "_completion": {"state": "completed"}},
            "late": {"status": "success", "data": [{"b64_json": "original"}],
                     "_completion": {"state": "needs_attention", "next_at": None}},
            "ended-assets": {"status": "error", "error_code": "RESULT_UNRECOVERABLE",
                             "_attempt_finished_at": 900, "_pending_image_result_ids": {"file_ids": ["original-file"]}},
            "historical-unknown": {"status": "unknown"},
            "paused": {"status": "unknown", "_recovery_paused": True},
        }
        with self.store.transaction() as db:
            for rid, row in rows.items():
                self.store.write_receipt(db, "image", "happy", rid, {"id": rid, "owner_id": "happy", **row})
        loads = json.loads
        def candidate_decode(raw):
            self.assertNotIn("completed-payload-must-not-be-decoded", raw)
            return loads(raw)
        with self.store.connect() as db, patch("services.task_store.json.loads", side_effect=candidate_decode):
            recovery = list(self.store.receipts(db, statuses=("unknown", "failed", "error")))
            completion = list(self.store.receipts(db, statuses=("unknown", "failed", "error"),
                                                  include_pending_completion=True))
            pending = list(self.store.receipts(db, statuses=(), include_pending_completion=True))
        self.assertEqual({r[2] for r in recovery}, {"ended-assets", "historical-unknown", "paused"})
        self.assertEqual({r[2] for r in completion}, {"late", "ended-assets", "historical-unknown", "paused"})
        self.assertEqual({r[2] for r in pending}, {"late"})
        # Candidate selection must not erase history or change ordinary reads.
        with self.store.connect() as db:
            all_rows = {rid: row for _, _, rid, row in self.store.receipts(db)}
            self.assertEqual(set(all_rows), set(rows))
            for rid, row in rows.items():
                self.assertEqual(all_rows[rid], {"id": rid, "owner_id": "happy", **row})
                self.assertEqual(self.store.read_receipt(db, "image", "happy", rid), all_rows[rid])

    def test_due_original_read_reserves_the_account_read_fifo_before_dispatch(self):
        """A due recovery must not repeatedly lose a one-credit read edge."""
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.config import config

        now, sent, started = [1000.0], [], threading.Event()
        finished = threading.Event()
        ordinary_waiting, release_ordinary = threading.Event(), threading.Event()
        ordinary_errors = []
        account = self.rows[0]
        identity = account["account_id"]
        key = hashlib.sha256(identity.encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {
            "provider_account_identity": account["provider_account_identity"],
            "provider_binding_id": "binding-0",
            "client_conversation_id": "due-conversation",
            "conversation_id": "due-conversation",
        }

        def send(method, url, **kwargs):
            sent.append((url.rsplit("/", 1)[-1], now[0]))
            return type("Response", (), {"status_code": 200, "headers": {}})()

        def recover(owner, request_id):
            AccountRequestClock(key[:12], path).request(
                send, "GET", "https://provider/conversation/due-conversation")
            started.set()

        def ordinary_read():
            try:
                AccountRequestClock(key[:12], path).request(
                    send, "GET", "https://provider/conversation/ordinary-reader")
            except BaseException as exc:
                ordinary_errors.append(exc)

        def wait(seconds):
            if threading.current_thread().name == "ordinary-reader" and not ordinary_waiting.is_set():
                ordinary_waiting.set()
                if not release_ordinary.wait(2):
                    raise TimeoutError("ordinary reader was not released")
                # This is a scheduling handoff to let the due FIFO owner
                # consume its already-due credit.  It is not an account-pacing
                # wait, so it must not advance the shared virtual clock.
                return
            now[0] += seconds

        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch.object(self.admission, "wake", side_effect=finished.set), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 90
            clock._save()
            self.admission.pacing = None

            # Before the edge, recovery has no worker slot but must take a FIFO
            # position.  This assertion is the pre-fix red edge: old dispatch
            # returned here without a ticket at all.
            self.assertFalse(self.admission._dispatch_original_read("text", "happy", "due", recover, receipt))
            self.assertEqual(len(AccountRequestClock(key[:12], path).ordinary_read_queue), 1)
            now[0] += 90
            with patch("services.account_request_pacing.time.sleep", side_effect=wait):
                ordinary = threading.Thread(target=ordinary_read, name="ordinary-reader")
                ordinary.start()
                try:
                    self.assertTrue(ordinary_waiting.wait(2))
                    self.assertTrue(self.admission._dispatch_original_read("text", "happy", "due", recover, receipt))
                    self.assertTrue(started.wait(2))
                    self.assertEqual(sent, [("due-conversation", 1090.0)])
                    # ``started`` is set by recover() before the dispatcher's
                    # finally block drops the FIFO ticket.  Wait for that
                    # cleanup before letting the ordinary reader race again.
                    self.assertTrue(finished.wait(2))
                finally:
                    release_ordinary.set()
                    ordinary.join(3)
            self.assertFalse(ordinary.is_alive())
            self.assertEqual(ordinary_errors, [])
            self.assertEqual(sent, [("due-conversation", 1090.0), ("ordinary-reader", 1180.0)])

    def test_second_admission_does_not_release_another_dispatchers_original_ticket(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.config import config

        now, entered, allow_return, released = [1000.0], threading.Event(), threading.Event(), threading.Event()
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": account["provider_account_identity"],
                   "provider_binding_id": "binding-0", "client_conversation_id": "same-original",
                   "conversation_id": "same-original"}
        peer = PoolAdmission(self.store, self.accounts, clock=self.clock,
                             settings=self.admission.settings, model_types=self.admission.model_types)

        def recover(owner, request_id):
            entered.set()
            self.assertTrue(allow_return.wait(2))

        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 90
            clock._save()
            self.admission.pacing = None
            self.assertFalse(self.admission._dispatch_original_read("text", "happy", "same", recover, receipt))
            now[0] += 90
            from services.account_request_pacing import release_account_original_read as real_release
            def release(account_row, owner):
                result = real_release(account_row, owner)
                released.set()
                return result
            with patch("services.account_request_pacing.release_account_original_read", side_effect=release):
                self.assertTrue(self.admission._dispatch_original_read("text", "happy", "same", recover, receipt))
                self.assertTrue(entered.wait(2))
                before = list(AccountRequestClock(key[:12], path).ordinary_read_queue)
                self.assertFalse(peer._dispatch_original_read("text", "happy", "same", recover, receipt))
                self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, before)
                allow_return.set()
                self.assertTrue(released.wait(2))
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])

    def test_preaccept_fifo_diagnostic_keeps_its_future_ticket(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.config import config

        now = [1000.0]
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": account["provider_account_identity"],
                   "provider_binding_id": "binding-0", "client_conversation_id": "same-original",
                   "conversation_id": "same-original"}
        diagnostic = {}
        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 90
            clock._save()
            self.admission.pacing = None
            self.assertFalse(self.admission.read_original_if_ready("happy", "same", lambda *_args: None, receipt,
                                                                   diagnostic=diagnostic))
            self.assertEqual(diagnostic, {"reason": "clock_not_due", "account_clock_prefix": key[:12],
                                          "ticket_state": "own", "ticket_retained": True, "fifo_position": 1,
                                          "read_due_in_ms": 90000})
            self.assertEqual(len(AccountRequestClock(key[:12], path).ordinary_read_queue), 1)

    def test_advanced_preaccept_waits_for_own_ticket_and_background_yields(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.config import config

        now = [1000.0]
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": account["provider_account_identity"],
                   "provider_binding_id": "binding-0", "client_conversation_id": "same-original",
                   "conversation_id": "same-original"}
        recovered, background, concurrent = [], [], []
        held_background_permit = [None]
        observed_physical_overlap = []

        def complete_background(*_args):
            background.append(True)
            current = AccountRequestClock(key[:12], path)
            current.next_conversation_read = now[0] + 90
            current._save()

        class Stop:
            dispatched = False

            def is_set(self):
                return False

            def wait(self, seconds):
                now[0] += seconds
                if not concurrent:
                    concurrent.append(self_admission.read_original_if_ready(
                        "happy", "same", lambda *_args: "second-fresh", receipt,
                        reservation_scope="advanced-preaccept", wait_for_ready_seconds=720,
                    ))
                if not self.dispatched and now[0] >= 1080:
                    permit = self_admission._acquire_original_read(
                        "text", "background", "same", receipt, require_text_reservation=True,
                    )
                    if not permit:
                        raise AssertionError("background head did not acquire its due read")
                    # Hold a real physical-read permit across the next renew.
                    # The advanced caller must retain its private FIFO ticket
                    # without taking this permit's slot or starting another GET.
                    held_background_permit[0] = permit
                    self.dispatched = True
                elif held_background_permit[0] is not None and now[0] >= 1090:
                    current = AccountRequestClock(key[:12], path)
                    observed_physical_overlap.append(len(current.ordinary_read_queue))
                    self_admission._run_original_read(
                        held_background_permit[0], complete_background, "background", "same",
                    )
                    held_background_permit[0] = None
                return False

        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.pool_admission.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 80
            clock._save()
            self.admission.pacing = None
            self.admission._stop = Stop()
            self_admission = self.admission

            # A normal background reader already owns the only ordinary ticket.
            # The advanced caller may queue exactly behind it; ordinary recovery
            # sees that private ticket and cannot retake the next read edge.
            self.assertFalse(self.admission._acquire_original_read(
                "text", "background", "same", receipt, require_text_reservation=True,
            ))
            result = self.admission.read_original_if_ready(
                "happy", "same", lambda *_args: recovered.append(True) or "fresh", receipt,
                reservation_scope="advanced-preaccept", wait_for_ready_seconds=720,
            )
            self.assertEqual(result, "fresh")
            self.assertEqual(recovered, [True])
            self.assertEqual(background, [True])
            self.assertEqual(concurrent, [False])
            self.assertEqual(observed_physical_overlap, [2])
            self.assertGreaterEqual(now[0], 1170)
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])

    def test_advanced_preaccept_stop_releases_its_private_ticket(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.config import config

        now = [1000.0]
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": account["provider_account_identity"],
                   "provider_binding_id": "binding-0", "client_conversation_id": "same-original",
                   "conversation_id": "same-original"}

        class Stop:
            def is_set(self):
                return False

            def wait(self, _seconds):
                return True

        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.pool_admission.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 1
            clock._save()
            self.admission.pacing = None
            self.admission._stop = Stop()
            diagnostic = {}

            self.assertFalse(self.admission.read_original_if_ready(
                "happy", "same", lambda *_args: "unexpected", receipt,
                diagnostic=diagnostic, reservation_scope="advanced-preaccept", wait_for_ready_seconds=120,
            ))
            self.assertEqual(diagnostic["reason"], "stopped")
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])

    def test_advanced_preaccept_renews_due_head_while_physical_read_finishes(self):
        from services import account_request_pacing as pacing
        from services.config import config
        from services.pool_admission import physical_conversation_key

        now = [1000.0]
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": account["provider_account_identity"],
                   "provider_binding_id": "binding-0", "client_conversation_id": "same-original",
                   "conversation_id": "same-original"}
        physical_key = physical_conversation_key(receipt)
        waits, fresh = [], []

        class Stop:
            calls = 0

            def is_set(self):
                return False

            def wait(self, seconds):
                waits.append(seconds)
                now[0] += seconds
                if self.calls == 0:
                    self_admission._original_read_slots.acquire()
                    with self_admission._original_read_lock:
                        self_admission._original_reads.add(physical_key)
                elif self.calls == 1:
                    with self_admission._original_read_lock:
                        self_admission._original_reads.discard(physical_key)
                    self_admission._original_read_slots.release()
                self.calls += 1
                return False

        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.pool_admission.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: 1700000000 + now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 1
            clock._save()
            self.admission.pacing = None
            self.admission._stop = Stop()
            self_admission = self.admission

            result = self.admission.read_original_if_ready(
                "happy", "same", lambda *_args: fresh.append(True) or "fresh", receipt,
                reservation_scope="advanced-preaccept", wait_for_ready_seconds=720,
            )
            self.assertEqual(result, "fresh")
            self.assertEqual(fresh, [True])
            self.assertEqual(waits, [1.0, 5.0])
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])

    def test_active_physical_read_does_not_leave_another_receipts_ticket(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock

        entered, allow_return, finished = threading.Event(), threading.Event(), threading.Event()
        account = self.rows[0]
        key = hashlib.sha256(account["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": "account-0", "conversation_id": "same-conversation"}
        def recover(owner, request_id):
            AccountRequestClock(key[:12], path).request(
                lambda *_args, **_kwargs: type("Response", (), {"status_code": 200, "headers": {}})(),
                "GET", "https://provider/conversation/same-conversation")
            entered.set()
            allow_return.wait(2)
        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch.object(self.admission, "wake", side_effect=finished.set):
            self.admission.pacing = None
            self.assertTrue(self.admission._dispatch_original_read("text", "happy", "first", recover, receipt))
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])
                self.assertFalse(self.admission._dispatch_original_read("text", "happy", "second", recover, receipt))
                self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])
            finally:
                allow_return.set()
                self.assertTrue(finished.wait(2))

    def test_async_image_recovery_keeps_existing_pacing_without_text_ticket(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock
        from services.request_context import current_original_read_owner
        from services.config import config

        now, owners, finished = [1000.0], [], threading.Event()
        key = hashlib.sha256(self.rows[0]["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        receipt = {"provider_account_identity": "account-0", "conversation_id": "image"}
        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch("services.account_request_pacing.time.monotonic", side_effect=lambda: now[0]), \
             patch("services.account_request_pacing.time.time", side_effect=lambda: now[0]), \
             patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_conversation_read_interval_secs", property(lambda _: 90)), \
             patch.object(self.admission, "wake", side_effect=finished.set):
            clock = AccountRequestClock(key[:12], path)
            clock.next_conversation_read = now[0] + 90
            clock._save()
            self.admission.pacing = None
            recover = lambda *_args: owners.append(current_original_read_owner.get())
            self.assertFalse(self.admission._dispatch_original_read("image", "happy", "image", recover, receipt))
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])
            now[0] += 90
            self.clock.now = now[0]
            self.assertTrue(self.admission._dispatch_original_read("image", "happy", "image", recover, receipt))
            self.assertTrue(finished.wait(2))
            self.assertEqual(owners, [None])
            self.assertEqual(AccountRequestClock(key[:12], path).ordinary_read_queue, [])

    def test_original_read_invalid_clock_does_not_block_other_accounts(self):
        from services import account_request_pacing as pacing
        from services.account_request_pacing import AccountRequestClock

        self.write_accounts(2)
        self.admission.pacing = None
        key = hashlib.sha256(self.rows[0]["account_id"].encode()).hexdigest()
        path = self.root / "account_request_clocks" / f"{key}.json"
        AccountRequestClock(key[:12], path)._save()
        saved = json.loads(path.read_text())
        invalid_clocks = [
            {key: value for key, value in saved.items() if key != "next_request"},
            {**saved, "next_request": True},
            {key: value for key, value in saved.items() if key != "rate_failures"},
            {**saved, "rate_failures": float("inf")},
        ]
        calls, finished = [], threading.Event()
        def recover(owner, request_id):
            calls.append(request_id)
        with patch.object(pacing, "DATA_DIR", self.root), \
             patch.object(pacing, "_clocks", {}), \
             patch.object(self.admission, "wake", side_effect=finished.set):
            for invalid in invalid_clocks:
                with self.subTest(invalid=invalid):
                    before = json.dumps(invalid)
                    path.write_text(before)
                    self.assertFalse(self.admission._dispatch_original_read(
                        "text", "happy", "invalid", recover,
                        {"provider_account_identity": "account-0", "conversation_id": "invalid"}))
                    self.assertEqual(path.read_text(), before)
            self.assertTrue(self.admission._dispatch_original_read(
                "text", "happy", "healthy", recover,
                {"provider_account_identity": "account-1", "conversation_id": "healthy"}))
            self.assertTrue(finished.wait(2))
            self.assertEqual(calls, ["healthy"])

    def test_send_guard_does_not_decode_unrelated_saved_images(self):
        self.image("new-independent")
        context = self.admission.claim_next()
        self.admission.update_claim(context, _image_thread={"protocol": "image-thread-v1", "id": "new-thread"})
        marker = "unrelated-saved-image-must-stay-on-disk"
        saved = {"id": "old-saved", "owner_id": "happy", "status": "success",
                 "data": [{"b64_json": marker * 10000}], "upstream_unfinished": False}
        with self.store.transaction() as db:
            self.store.write_receipt(db, "image", "happy", "old-saved", saved)
        loads = json.loads
        def guarded_decode(raw):
            self.assertNotIn(marker, raw)
            return loads(raw)
        with patch("services.task_store.json.loads", side_effect=guarded_decode):
            context.before_send()
        self.assertTrue(self.read("image", "happy", "new-independent")["_submission_started"])
        self.assertEqual(self.read("image", "happy", "old-saved"), saved)

    def test_chat_send_capacity_guard_does_not_decode_unrelated_saved_images(self):
        self.submit("new-independent")
        context = self.admission.claim_next()
        marker = "unrelated-saved-image-must-stay-on-disk"
        saved = {"id": "old-saved", "owner_id": "happy", "status": "success",
                 "data": [{"b64_json": marker * 10000}], "upstream_unfinished": False}
        with self.store.transaction() as db:
            self.store.write_receipt(db, "image", "happy", "old-saved", saved)
        loads = json.loads
        def guarded_decode(raw):
            self.assertNotIn(marker, raw)
            return loads(raw)
        with patch("services.task_store.json.loads", side_effect=guarded_decode):
            context.before_send()
        self.assertTrue(self.read("text", "happy", "new-independent")["_submission_started"])
        self.assertEqual(self.read("image", "happy", "old-saved"), saved)

    def test_physical_chat_send_guard_reads_active_receipts_once(self):
        self.submit("single-snapshot")
        context = self.admission.claim_next()
        self.admission.update_claim(
            context, conversation_id="single-snapshot-conversation",
            provider_account_identity="account-0", provider_binding_id="binding-0",
        )
        original = self.store.claim_receipts
        calls = []

        def tracked(*args, **kwargs):
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        with patch.object(self.store, "claim_receipts", side_effect=tracked):
            context.before_send()
        self.assertEqual(len(calls), 1)
        self.assertTrue(self.read("text", "happy", "single-snapshot")["_submission_started"])

    def test_send_marker_reads_occupancy_and_finished_evidence_in_one_pass(self):
        self.submit("one-pass")
        context = self.admission.claim_next()
        queries = []
        connect = self.store._connect

        def traced(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(queries.append)
            return db

        with patch.object(self.store, "_connect", side_effect=traced):
            context.before_send_with_marker()
        scans = [sql.split(" FROM ", 1)[1].split()[0] for sql in queries
                 if "SELECT rowid," in sql and "_claim_receipt_projection" in sql]
        self.assertEqual(scans, ["requests", "image_requests"])
        self.assertTrue(self.read("text", "happy", "one-pass")["_submission_started"])

    def test_unused_legacy_image_evidence_cannot_block_independent_text(self):
        self.submit("own-text")
        context = self.admission.claim_next()
        with self.store.transaction() as db:
            for key, field in (("old-retry", {"_same_session_retry_of": "unrelated"}),
                               ("old-transfer", {"_advanced_session": {}})):
                # These malformed terminal images have no owner or task ID.
                # They are neither active nor part of a text-only correction.
                db.execute("INSERT INTO image_requests VALUES(?,?)",
                           (key, json.dumps({"status": "succeeded", **field})))
        context.before_send_with_marker()
        self.assertTrue(self.read("text", "happy", "own-text")["_submission_started"])

    def test_send_guard_projects_hot_occupancy_and_conflicts_without_reparsing_history(self):
        # Every send shares this writer. Looking up two small transfer proofs
        # must not run json_extract / json_type on every historical result.
        with self.store.transaction() as db:
            queries = []
            db.set_trace_callback(queries.append)
            statuses = ("queued", "running", "not_started", "unknown", "failed", "error")
            self.store.send_guard_receipts(db, statuses)
            self.store.send_guard_receipts(db, statuses, turn_only=True)
            self.store.capacity_transfer_candidates(db)
            self.store.conversation_receipts(db, [{"conversation_id": "one"}])
            self.store.text_successor_links(db)
            db.set_trace_callback(None)
            scans = [q for q in queries if "INDEXED BY " in q]
            self.assertEqual(len(scans), 9)
            for query in scans:
                program = list(db.execute("EXPLAIN " + query))
                parses = [op[5] for op in program if op[1] in {"Function", "PureFunc"}
                          and str(op[5]).startswith(("json_extract(", "json_type(", "json_remove("))]
                self.assertEqual(parses, [], query[:120])

    def test_batched_projection_keeps_each_receipt_with_its_identity_across_rowid_ranges(self):
        with self.store.transaction() as db:
            for i in range(520):
                owner, rid = 'team-"\\\n' + str(i % 3), str(600 - i) + '\t"] , ["'
                row = {"id": rid, "owner_id": owner, "status": ("running", "failed", "unknown")[i % 3],
                       "_sequence": i, "note": ['a \n b', {"literal": "null", "n": 1e-7, "flag": True}],
                       "content": None if i % 2 else "body-" + str(i)}
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash", json.dumps(row)))
                if i % 30 == 0:
                    row.pop("content")
                    row["data"] = [{"url": "test-" + str(i)}]
                    db.execute("INSERT INTO image_requests VALUES(?,?)", (owner + ":" + rid, json.dumps(row)))
            direct = self.store.claim_receipts(db)
            batched = self.store.claim_receipts(db, dashboard=True)
            self.assertEqual([(k, o, r, dict(v)) for k, o, r, v in batched],
                             [(k, o, r, dict(v)) for k, o, r, v in direct])
            db.execute("INSERT INTO requests VALUES('owner','invalid','hash',NULL)")
            with self.assertRaises((TypeError, ValueError)):
                self.store.claim_receipts(db, dashboard=True)

    def test_shared_projection_reads_keep_writer_and_unmapped_reader_consistent(self):
        self.submit("preserve-read")
        with self.store.transaction() as db:
            modes = ("journal_mode", "synchronous", "locking_mode", "busy_timeout")
            before = [db.execute("PRAGMA " + x).fetchone() for x in modes]
            queries = []
            db.set_trace_callback(queries.append)
            def keys():
                return [(kind, owner, rid, row["status"]) for kind, owner, rid, row in
                        self.store.claim_receipts(db, statuses=("queued", "running"))]

            mapped = keys()
            self.assertTrue(db.in_transaction)
            self.assertEqual(mapped, [("text", "happy", "preserve-read", "queued")])
            # The same hot path must work with SQLite's optional mapping off.
            db.execute("PRAGMA mmap_size=0")
            self.assertEqual(keys(), mapped)
            db.set_trace_callback(None)
            self.assertEqual(sum(s.startswith("PRAGMA mmap_size=") for s in queries), 2)
            self.assertEqual([db.execute("PRAGMA " + x).fetchone() for x in modes], before)
            self.assertTrue(db.in_transaction)

    def test_guard_includes_overlapping_legacy_rows_in_the_right_sets(self):
        statuses = ("queued", "not_started", "running", "unknown", "failed", "error")
        variants = [
            {"status": "running"}, {"status": "unknown", "_advanced_session": {}},
            {"status": "succeeded", "_completion": {"state": "pending"}, "_same_session_retry_of": "a",
             "_supersedes_incomplete": True},
            {"status": "succeeded", "_terminal_empty_correction_of": None},
            {"status": "succeeded", "_supersedes_incomplete": 1, "upstream_unfinished": "1"},
            {"status": "success", "_completion": {}, "_advanced_session": []},
            {"status": None, "upstream_unfinished": 1}, {"_completion": {"state": None}},
            {"status": "succeeded", "_completion": {"state": "result_ready"}, "_advanced_session": {}},
            {"status": "succeeded", "_same_session_retry_of": None, "upstream_unfinished": True},
            {"status": "succeeded", "_completion": {"state": "completed"}, "_supersedes_incomplete": True},
            {"status": "success", "_completion": "pending"}, {"_advanced_session": {}},
            {"status": "failed", "_terminal_empty_correction_of": "a"}, {"status": "not_started"},
        ]
        def keys(rows):
            return [(k, owner, rid) for k, owner, rid, _ in rows]

        with self.store.transaction() as db:
            for owner in ("second", "first"):
                for i, variant in enumerate(variants):
                    raw = json.dumps({**variant, "request_id": str(i), "id": str(i), "owner_id": owner,
                                      "content": "saved text", "data": [{"b64_json": "saved image"}]})
                    db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, str(i), "hash", raw))
                    db.execute("INSERT INTO image_requests VALUES(?,?)", (owner + ":" + str(i), raw))
            actual = self.store.send_guard_receipts(db, statuses)
            occupancy = self.store.receipts(db, statuses=statuses, include_pending_completion=True,
                                            include_upstream_unfinished=True)
            self.assertEqual(keys(actual[0]), keys(occupancy))
            self.assertEqual(keys(actual[1]), [("text", "second", "3"), ("text", "first", "3")])
            self.assertTrue(all(isinstance(row, ReceiptProjection) for group in actual for *_, row in group))
            self.assertEqual(actual[1][0][3]["content"], "saved text")
            self.assertEqual(actual[0][-1][3]["data"], [{"b64_json": "saved image"}])

    def test_final_guard_does_not_decode_unrelated_active_result_payloads(self):
        self.submit("ready-to-send")
        context = self.admission.claim_next()
        marker = "unrelated-active-result-must-not-enter-send-guard"
        self.image("unrelated-active-image", owner="other-owner")
        with self.store.transaction() as db:
            other = self.store.read_receipt(db, "image", "other-owner", "unrelated-active-image")
            other.update(status="failed", upstream_unfinished=False,
                         error_code="INPUT_REJECTED", upstream_outcome="not_sent",
                         data=[{"b64_json": marker * 30000}])
            self.store.write_receipt(db, "image", "other-owner", "unrelated-active-image", other)
        decode = json.loads

        def no_payload(raw, *args, **kwargs):
            self.assertNotIn(marker, raw)
            return decode(raw, *args, **kwargs)

        with patch("services.task_store.json.loads", side_effect=no_payload):
            context.before_send_with_marker()
        self.assertTrue(self.read("text", "happy", "ready-to-send")["_submission_started"])
        self.assertEqual(self.read("image", "other-owner", "unrelated-active-image"), other)

    def test_successor_seek_ignores_unrelated_archived_history_and_excludes_the_current_step(self):
        with self.store.transaction() as db:
            db.executemany("INSERT INTO requests VALUES(?,?,?,?)", (
                ("our", "old-" + str(i), "h", json.dumps({"status": "succeeded",
                 "_supersedes_request_id": "parent-" + str(i)})) for i in range(4096)))
            for rid, owner, data in (("primary", "our", {"_supersedes_request_id": "root"}),
                                     ("child", "our", {"_codex_fallback_of": "root"}),
                                     ("both", "our", {"_supersedes_request_id": "root", "_codex_fallback_of": "root"}),
                                     ("foreign", "other", {"_supersedes_request_id": "root"})):
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash-" + rid, json.dumps(data)))
            statements = []
            db.set_trace_callback(statements.append)
            try:
                rows = self.store.text_successors(db, "our", "root", include_fallback=True, exclude_id="primary")
                self.assertCountEqual(list(rows), [("child",), ("both",)])
                self.assertFalse(list(self.store.text_successors(db, "our", "missing")))
            finally:
                db.set_trace_callback(None)
            steps = [row[3] for sql in statements for row in db.execute("EXPLAIN QUERY PLAN " + sql)]
            for suffix in ("parent", "fallback"):
                self.assertTrue(any("SEARCH" in op and "requests_successor_" + suffix in op
                                    and "<expr>=?" in op for op in steps), steps)
            self.assertFalse(any("SCAN requests" in op for op in steps), steps)

    def test_continuation_lookups_only_open_the_matching_full_receipts(self):
        with self.store.transaction() as db:
            for owner, rid, fields in (
                ("a", "primary", {"_supersedes_request_id": "1"}),
                ("a", "fallback", {"_codex_fallback_of": "1"}),
                ("a", "both", {"_supersedes_request_id": "1", "_codex_fallback_of": "1"}),
                ("a", "numeric", {"_supersedes_request_id": 1, "continue_before_queued_image_id": 7}),
                ("b", "foreign", {"_supersedes_request_id": "1", "continue_before_queued_image_id": "7"}),
                ("a", "marker", {"continue_before_queued_image_id": "7"}),
                ("a", "unrelated", {"content": "x" * 1_000_000}),
            ):
                raw = json.dumps({"status": "succeeded", "request_id": rid, **fields})
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash-" + rid, raw))
            queries = []
            db.set_trace_callback(queries.append)
            self.assertEqual(set(self.store.text_successors(db, "a", "1")), {("primary",), ("both",)})
            rows = self.store.text_successors(db, "a", "1", include_fallback=True, with_receipts=True)
            self.assertCountEqual([(rid, digest, json.loads(raw)["request_id"]) for rid, digest, raw in rows],
                                  [(rid, "hash-" + rid, rid) for rid in ("primary", "fallback", "both")])
            self.assertIsNone(self.store.sole_text_successor(db, "a", "1"))
            self.assertEqual(self.store.sole_text_successor(db, "b", "1")[:2], ("foreign", "hash-foreign"))
            self.assertEqual([json.loads(raw)["request_id"] for (raw,) in
                              self.store.queued_image_continuations(db, "a", "7")], ["marker"])
            db.set_trace_callback(None)
            root = db.execute("SELECT rootpage FROM sqlite_master WHERE name='requests'").fetchone()[0]
            for query in queries:
                program = list(db.execute("EXPLAIN " + query))
                tables = {op[2] for op in program if op[1] == "OpenRead" and op[3] == root}
                # Reading a body is allowed only after seeking the matching row.
                for op in program:
                    if op[1] == "Column" and op[2] in tables:
                        self.assertTrue(any(prev[1] in {"SeekRowid", "DeferredSeek"}
                                            and (prev[2] == op[2] or prev[4] == op[2])
                                            for prev in program[:op[0]]), query)
                        self.assertNotIn("Rewind", [p[1] for p in program if p[2] == op[2]], query)

    def test_guard_projection_matches_full_occupancy_filter_and_stays_index_only(self):
        variants = [
            {"status": "queued"}, {"status": "unknown", "_recovery_paused": True},
            {"status": "failed", "upstream_unfinished": True},
            {"status": "succeeded", "_completion": {"state": "needs_attention"}},
            {"status": "success", "_completion": {}},
            {"status": None, "upstream_unfinished": 1},
            {"upstream_unfinished": True}, {"status": "success"},
            {"status": "succeeded", "_completion": {"state": "completed"}},
            {"status": "succeeded", "_completion": {"state": "result_ready"}},
            {"status": "succeeded", "_completion": None},
        ]
        with self.store.transaction() as db:
            for i, variant in enumerate(variants):
                receipt = {**variant, "request_id": str(i), "id": str(i), "owner_id": "owner",
                           "content": "original body", "data": [{"b64_json": "original image"}]}
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("owner", str(i), "hash", json.dumps(receipt)))
                db.execute("INSERT INTO image_requests VALUES(?,?)", ("owner:" + str(i), json.dumps(receipt)))
            for statuses in (None, (), ("queued", "failed", "unknown")):
                for completion in (False, True):
                    for unfinished in (False, True):
                        kwargs = dict(statuses=statuses, include_pending_completion=completion,
                                      include_upstream_unfinished=unfinished)
                        expected = list(self.store.receipts(db, **kwargs))
                        queries = []
                        db.set_trace_callback(queries.append)
                        actual = self.store.claim_receipts(db, **kwargs)
                        if statuses and completion and unfinished:
                            guard, _ = self.store.send_guard_receipts(db, statuses)
                            self.assertEqual([(k, o, i) for k, o, i, _ in guard],
                                             [(k, o, i) for k, o, i, _ in expected])
                        db.set_trace_callback(None)
                        self.assertEqual({(k, o, i): dict(r) for k, o, i, r in actual},
                                         {(k, o, i): r for k, o, i, r in expected})
                        for query in queries:
                            if not query.startswith("SELECT rowid"):
                                continue
                            table = "image_requests" if " FROM image_requests " in query else "requests"
                            root = db.execute("SELECT rootpage FROM sqlite_master WHERE name=?",
                                              (table + "_claim_receipt_projection",)).fetchone()[0]
                            program = list(db.execute("EXPLAIN " + query))
                            indexes = {op[2] for op in program if op[1] == "OpenRead" and op[3] == root}
                            # SQLite may materialize the scalar status IN-list;
                            # that is not a read from the canonical receipt table.
                            indexes.update(op[2] for op in program if op[1] == "OpenEphemeral")
                            self.assertTrue(all(op[2] in indexes for op in program
                                                if op[1] in {"Column", "RowData", "VColumn"}), program)

    def test_chat_capacity_pending_completion_does_not_become_physical_occupancy(self):
        self.submit("physical-current")
        context = self.admission.claim_next()
        self.admission.update_claim(
            context, conversation_id="physical-capacity", provider_account_identity="account-0",
            provider_binding_id="binding-0",
        )
        self.image("pending-completion-peer", owner="other")
        with self.store.transaction() as db:
            peer = self.store.read_receipt(db, "image", "other", "pending-completion-peer")
            peer.update(status="success", provider_account_identity="account-0", provider_binding_id="binding-0",
                        conversation_id="physical-capacity", upstream_unfinished=False, _sequence=0,
                        _completion={"state": "needs_attention"})
            self.store.write_receipt(db, "image", "other", "pending-completion-peer", peer)
        original = __import__("services.pool_admission", fromlist=["physical_conversation_key"]).physical_conversation_key
        checked = []

        def tracked(receipt):
            checked.append(receipt.get("request_id") or receipt.get("id"))
            return original(receipt)

        with patch("services.pool_admission.physical_conversation_key", side_effect=tracked):
            context.before_send()
        self.assertNotIn("pending-completion-peer", checked)

    def test_succeeded_chat_transfer_does_not_reenter_physical_occupancy(self):
        self.image("physical-current-image")
        context = self.admission.claim_next()
        self.admission.update_claim(
            context, conversation_id="physical-transfer", provider_account_identity="account-0",
            provider_binding_id="binding-0",
        )
        self.submit("succeeded-transfer-peer", owner="other")
        with self.store.transaction() as db:
            peer = self.store.read_receipt(db, "text", "other", "succeeded-transfer-peer")
            peer.update(status="succeeded", provider_account_identity="account-0", provider_binding_id="binding-0",
                        conversation_id="physical-transfer", upstream_unfinished=False, _sequence=0,
                        _same_session_retry_of="original-transfer")
            self.store.write_receipt(db, "text", "other", "succeeded-transfer-peer", peer)
        original = __import__("services.pool_admission", fromlist=["physical_conversation_key"]).physical_conversation_key
        checked = []

        def tracked(receipt):
            checked.append(receipt.get("request_id") or receipt.get("id"))
            return original(receipt)

        with patch("services.pool_admission.physical_conversation_key", side_effect=tracked):
            context.before_send()
        self.assertNotIn("succeeded-transfer-peer", checked)

    def test_invalid_send_count_blocks_only_the_original_group_until_repaired(self):
        self.submit("bad", client_conversation_id="reserved")
        self.submit("later", client_conversation_id="reserved")
        self.submit("other")
        with self.store.transaction() as db:
            first = self.store.read_receipt(db, "text", "happy", "bad")
            first["_expected_sends"] = "unreadable"
            self.store.write_receipt(db, "text", "happy", "bad", first)
        independent = self.admission.claim_next()
        self.assertEqual(independent.request_id, "other")
        self.admission.execute(independent)
        self.assertIsNone(self.admission.claim_next())
        rejected = self.read("text", "happy", "bad")
        self.assertIn("invalid_send_count", rejected["waiting"]["reasons"])
        self.assertEqual(rejected["waiting"]["action"], "check_original_receipt")
        self.assertEqual(rejected["_input_ref"], first["_input_ref"])
        self.assertFalse(rejected.get("_submission_started"))
        self.assertIn("earlier_group_request_unfinished", self.read("text", "happy", "later")["waiting"]["reasons"])
        with self.store.transaction() as db:
            rejected["_expected_sends"] = "1"
            self.store.write_receipt(db, "text", "happy", "bad", rejected)
        self.assertEqual(self.admission.claim_next().request_id, "bad")

    def test_invalid_count_after_claim_cannot_release_or_send_a_turn(self):
        self.image("in-flight")
        claim = self.admission.claim_next()
        self.admission.update_claim(claim, _expected_sends={"old": 2}, _turn_reserved=True)
        claim.release_turn()
        self.assertTrue(self.read("image", "happy", "in-flight")["_turn_reserved"])
        with self.assertRaisesRegex(AdmissionLost, "send count"):
            claim.before_send_with_marker()
        saved = self.read("image", "happy", "in-flight")
        # A failed final guard proves this preparation never sent. Release
        # its local claim and retain the same blocked original, not a new job.
        self.assertFalse(saved["_turn_reserved"])
        self.assertEqual(saved["status"], "queued")
        self.assertEqual(saved["waiting"]["reasons"], ["invalid_send_count"])
        self.assertEqual(saved["waiting"]["action"], "check_original_receipt")
        self.assertFalse(saved.get("_submission_started"))
        self.assertFalse(any(e.get("stage") == "send_call_started" for e in saved.get("_execution_timeline", [])))

    def test_legacy_send_count_keeps_absent_single_and_explicit_multi_slot(self):
        from services.pool_admission import expected_send_count
        self.assertEqual(expected_send_count({}), 1)
        for value, count in (("01", 1), ("2", 2), (2.0, 2), (4, 4)):
            self.assertEqual(expected_send_count({"_expected_sends": value}), count)

    def test_unreadable_count_never_releases_a_possible_image_slot(self):
        from services.pool_admission import image_generation_active, image_result_stage
        for value in ("broken", 0, False, {}, [2], 1.5, "-3"):
            with self.subTest(value=value):
                row = {"status": "error", "_expected_sends": value, "upstream_unfinished": True,
                       "_upstream_terminal": True, "request_message_id": "original"}
                self.assertTrue(image_generation_active("image", row, False))
                self.assertEqual(image_result_stage(dict(row, status="running")), "needs_attention")
                self.assertEqual(image_result_stage(dict(row, status="running", result_file_ids=["saved"])),
                                 "assets_discovered")
                downloaded = dict(row, status="running", _pending_image_output={"output_ref": "saved", "coverage": {}})
                self.assertEqual(image_result_stage(downloaded), "downloaded_waiting_original_confirmation")

    def test_terminal_history_does_not_parse_old_dispatch_fields_or_hide_unfinished_images(self):
        self.submit("independent")
        old = {"id": "archived", "owner_id": "other", "status": "success",
               "_account_resource": "legacy", "_expected_sends": "legacy-unknown",
               "upstream_unfinished": False, "data": [{"b64_json": "saved"}]}
        occupied = {"id": "awaiting", "owner_id": "other", "status": "success",
                    "provider_account_identity": "account-0", "upstream_unfinished": True}
        with self.store.transaction() as db:
            for row in (old, occupied):
                self.store.write_receipt(db, "image", "other", row["id"], row)
        claim = self.admission.claim_next()
        self.assertEqual(claim.request_id, "independent")
        with self.store.connect() as db:
            view = self.admission._snapshot(self.admission._rows(), self.store.claim_receipts(db),
                                            self.admission.settings(), {}, self.clock(), {}, db=db,
                                            capacity_only=True)
            self.assertEqual(sum(r.occupied for r in view.resources if r.key.startswith("image:")), 1)
        claim.before_send_with_marker()
        self.assertEqual(self.read("image", "other", "archived"), old)
        self.assertEqual(self.read("image", "other", "awaiting"), occupied)

    def test_send_guard_preserves_legacy_unfinished_image_capacity(self):
        self.image("new-image")
        context = self.admission.claim_next()
        current = self.read("image", "happy", "new-image")
        self.admission.settings = lambda: {"image_account_concurrency": 1}
        legacy = {"id": "legacy", "owner_id": "happy", "status": "success",
                  "upstream_unfinished": True, "_account_resource": current["_account_resource"]}
        with self.store.transaction() as db:
            self.store.write_receipt(db, "image", "happy", "legacy", legacy)
        with self.assertRaisesRegex(AdmissionLost, "capacity decreased"):
            context.before_send()
        self.assertFalse(self.read("image", "happy", "new-image")["_submission_started"])
        self.assertEqual(self.read("image", "happy", "legacy"), legacy)

    def test_send_guard_preserves_numeric_unfinished_receipt_selection(self):
        self.image("new-image")
        context = self.admission.claim_next()
        current = self.read("image", "happy", "new-image")
        self.admission.settings = lambda: {"image_account_concurrency": 1}
        legacy = {"id": "legacy", "owner_id": "happy", "status": "success",
                  "upstream_unfinished": 1.0, "_account_resource": current["_account_resource"]}
        with self.store.transaction() as db:
            self.store.write_receipt(db, "image", "happy", "legacy", legacy)
        from services.pool_admission import image_generation_active

        def selected_legacy(kind, receipt, active):
            # This asserts only parity with TaskStore's SQL `=1` candidate
            # selection. Real image-generation semantics remain strict bool.
            return receipt.get("id") == "legacy" or image_generation_active(kind, receipt, active)

        with patch("services.pool_admission.image_generation_active", side_effect=selected_legacy):
            with self.assertRaisesRegex(AdmissionLost, "capacity decreased"):
                context.before_send()

    def test_image_after_completed_replacement_rechecks_cursor_and_keeps_original_unknown(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 4}
        binding = dict(client_conversation_id="copy-session", provider_binding_id="binding-0",
                       provider_account_identity="account-0", conversation_id="copy-thread")
        self.submit("old-copy", source="internal:listing", **binding, parent_message_id="preceding",
                    product_work={"product_ref": "product", "step_ref": "copy"})
        with self.store.transaction() as db:
            old = self.store.read_receipt(db, "text", "happy", "old-copy")
            old.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                       _submission_started=True, _turn_reserved=False, _executing=False,
                       _result_wait_ended_at=self.clock(), request_message_id="old-message")
            self.store.write_receipt(db, "text", "happy", "old-copy", old)
            digest = db.execute("select request_hash from requests where owner=? and id=?",
                                ("happy", "old-copy")).fetchone()[0]
            child = dict(old, request_id="replacement", request_message_id="child-message",
                         parent_message_id="child-final", status="succeeded", upstream_outcome="completed",
                         _upstream_terminal=True, content="saved copy", _sequence=old["_sequence"] + 1,
                         _supersedes_request_id="old-copy", _supersedes_request_message_id="old-message",
                         _submission_parent_message_id="preceding", _supersedes_input_hash=digest,
                         _supersedes_incomplete=True, _turn_end_evidence=dict(conversation_id="copy-thread",
                         request_message_id="child-message", final_message_id="child-final"),
                         _workbench_derived_input=TextTaskService._workbench_derived_marker(
                             original_input_hash=digest, child_input_hash="child-hash",
                             mode="incomplete", derivation_kind="fixture"))
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("happy", "replacement", "child-hash", json.dumps(child)))
        identity = {"id": "happy", "role": "admin", "_trusted_source": "internal:listing"}
        self.images.submit_generation(identity, client_task_id="primary", prompt="image", size=None,
                                     model="gpt-image-2", **binding, parent_message_id="child-final",
                                     product_work={"product_ref": "product", "step_ref": "primary"})
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "primary")
            image["_sequence"] = child["_sequence"] + 1
            self.store.write_receipt(db, "image", "happy", "primary", image)
        ctx = self.admission.claim_next()
        self.assertIsNotNone(ctx, self.read("image", "happy", "primary").get("waiting"))
        self.assertEqual(ctx.request_id, "primary")
        # A changed cursor after claim must still lose send authority.
        self.admission.update_claim(ctx, parent_message_id="different-turn")
        with self.assertRaisesRegex(AdmissionLost, "physical conversation is occupied"):
            ctx.before_send()
        self.assertFalse(self.read("image", "happy", "primary")["_submission_started"])
        self.clock.now += 2
        ctx = self.admission.claim_next()
        self.admission.update_claim(ctx, parent_message_id="child-final")
        # A second registered child, even in another conversation, makes the
        # predecessor ambiguous. Check the transaction before the real marker.
        with self.store.transaction() as db:
            fork = dict(child, request_id="fork", conversation_id="elsewhere")
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("happy", "fork", "fork-hash", json.dumps(fork)))
        with self.assertRaisesRegex(AdmissionLost, "physical conversation is occupied"):
            ctx.before_send()
        with self.store.transaction() as db:
            db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("happy", "fork"))
        self.clock.now += 2
        ctx = self.admission.claim_next()
        ctx.before_send_with_marker()
        self.assertTrue(self.read("image", "happy", "primary")["_submission_started"])
        self.assertEqual(self.read("text", "happy", "old-copy"), old)
        with self.assertRaisesRegex(AdmissionLost, "already submitted"):
            ctx.before_send()

    def test_send_guard_preserves_cross_protocol_legacy_conversation_occupancy(self):
        self.submit("text-next")
        context = self.admission.claim_next()
        self.admission.update_claim(context, conversation_id="original-conversation")
        legacy = {"id": "legacy-image", "owner_id": "other-owner", "status": "success",
                  "upstream_unfinished": True, "provider_account_identity": "account-0",
                  "conversation_id": "original-conversation", "_sequence": 0}
        with self.store.transaction() as db:
            self.store.write_receipt(db, "image", "other-owner", "legacy-image", legacy)
        with self.assertRaisesRegex(AdmissionLost, "physical conversation is occupied"):
            context.before_send()
        self.assertFalse(self.read("text", "happy", "text-next")["_submission_started"])
        self.assertEqual(self.read("image", "other-owner", "legacy-image"), legacy)

    def test_product_image_skips_irrelevant_failed_legacy_history(self):
        from services.pool_admission import _legacy_image_missing_message_anchors, physical_conversation_key
        image = dict(_product_work_key="product_work:current", provider_binding_id="binding-0",
                     provider_account_identity="account-0", conversation_id="legacy-thread",
                     client_conversation_id="listing")
        self.assertTrue(physical_conversation_key(image))
        with self.store.connect() as db, patch.object(self.store, "claim_receipts", return_value=()) as history:
            self.assertEqual(_legacy_image_missing_message_anchors(
                self.store, db, "happy", image, self.clock()), ())
            history.assert_not_called()
            image.pop("_product_work_key")
            self.assertEqual(_legacy_image_missing_message_anchors(
                self.store, db, "happy", image, self.clock()), ())
            history.assert_called_once_with(db, statuses=("failed",))

    def test_legacy_image_uses_only_terminal_missing_message_successor_cursor(self):
        from services.pool_admission import (_image_follows_terminal_missing_message_successor,
                                             _legacy_image_missing_message_anchors)

        self.admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 4}
        binding = dict(client_conversation_id="legacy-listing", provider_binding_id="binding-0",
                       provider_account_identity="account-0", conversation_id="legacy-thread")
        self.submit("missing-original", source="internal:listing", **binding,
                    parent_message_id="prior-final")
        with self.store.transaction() as db:
            old = self.store.read_receipt(db, "text", "happy", "missing-original")
            old.update(status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown",
                       _submission_started=True, _executing=False, _turn_reserved=False,
                       recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
                       _attempt_reason="ORIGINAL_REQUEST_MESSAGE_NOT_FOUND",
                       _attempt_finished_at=self.clock(), _execution_wait_ended_at=self.clock(),
                       request_message_id="missing-user", _submission_parent_message_id="prior-final")
            self.store.write_receipt(db, "text", "happy", "missing-original", old)
            digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                ("happy", "missing-original")).fetchone()[0]
            child = dict(old, request_id="saved-successor", status="succeeded", error_code=None,
                         upstream_outcome="completed", _upstream_terminal=True,
                         _attempt_reason=None, _attempt_finished_at=None, recovery_reason=None,
                         request_message_id="successor-user", parent_message_id="successor-final",
                         content="saved prompt", _sequence=old["_sequence"] + 1,
                         _supersedes_request_id="missing-original", _supersedes_input_hash=digest,
                         _supersedes_request_message_id="missing-user",
                         _submission_parent_message_id="prior-final")
            db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                       ("happy", "saved-successor", "successor-hash", json.dumps(child)))
        identity = {"id": "happy", "role": "admin", "_trusted_source": "internal:listing"}
        self.images.submit_generation(identity, client_task_id="original-image", prompt="image", size=None,
                                      model="gpt-image-2", **binding, parent_message_id="successor-final")
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "original-image")
            image["_sequence"] = child["_sequence"] + 1
            self.store.write_receipt(db, "image", "happy", "original-image", image)
        with self.store.connect() as db:
            self.assertTrue(_image_follows_terminal_missing_message_successor(
                self.store, db, "happy", image, old, self.clock()))
        context = self.admission.claim_next()
        self.assertEqual(context.request_id, "original-image")
        with self.store.connect() as db:
            context.legacy_missing_message_anchors = _legacy_image_missing_message_anchors(
                self.store, db, "happy", self.read("image", "happy", "original-image"), self.clock())
        self.assertEqual(context.legacy_missing_message_anchors, (("prior-final", "missing-user"),))
        with self.store.transaction() as db:
            fork = dict(child, request_id="competing-successor", conversation_id="different-thread")
            db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                       ("happy", "competing-successor", "fork-hash", json.dumps(fork)))
        with self.assertRaisesRegex(AdmissionLost, "physical conversation is occupied"):
            context.before_send_with_marker()
        self.assertFalse(self.read("image", "happy", "original-image")["_submission_started"])
        with self.store.transaction() as db:
            db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("happy", "competing-successor"))
        self.clock.now += 2
        context = self.admission.claim_next()
        self.assertEqual(context.request_id, "original-image")
        with self.store.connect() as db:
            context.legacy_missing_message_anchors = _legacy_image_missing_message_anchors(
                self.store, db, "happy", self.read("image", "happy", "original-image"), self.clock())
        context.before_send_with_marker()
        self.assertTrue(self.read("image", "happy", "original-image")["_submission_started"])
        self.assertEqual(self.read("text", "happy", "missing-original"), old)

    def test_missing_message_successor_never_releases_other_image_or_unknown_original(self):
        from services.pool_admission import _image_follows_terminal_missing_message_successor

        old = dict(request_id="old", status="failed", error_code="RESULT_UNRECOVERABLE",
                   upstream_outcome="unknown", recovery_reason="REQUEST_MESSAGE_NOT_FOUND",
                   _attempt_reason="ORIGINAL_REQUEST_MESSAGE_NOT_FOUND", _attempt_finished_at=self.clock(),
                   _execution_wait_ended_at=self.clock(), _source="internal:listing",
                   provider_account_identity="account-0", provider_binding_id="binding-0",
                   client_conversation_id="same", conversation_id="chat", parent_message_id="prior",
                   request_message_id="old-user", _input_ref="input", _route="chat",
                   _operation="text", model="fixture-text", _sequence=1)
        child = dict(old, request_id="child", status="succeeded", error_code=None,
                     upstream_outcome="completed", _upstream_terminal=True, _submission_started=True,
                     recovery_reason=None, _attempt_reason=None, _attempt_finished_at=None,
                     _supersedes_request_id="old", _supersedes_input_hash="hash",
                     _supersedes_request_message_id="old-user",
                     _submission_parent_message_id="prior", request_message_id="child-user",
                     parent_message_id="child-final", content="saved", _sequence=2)
        image = dict(old, parent_message_id="child-final", _sequence=3)

        class Sole:
            def sole_text_successor(self, _db, _owner, _request_id):
                return ("child", "child-hash", json.dumps(child))

        store = Sole()
        self.assertTrue(_image_follows_terminal_missing_message_successor(
            store, None, "happy", image, old, self.clock()))
        for changed in ({"parent_message_id": "different-final"}, {"client_conversation_id": "other"},
                        {"_product_work_key": "foreign-product"}):
            with self.subTest(changed=changed):
                self.assertFalse(_image_follows_terminal_missing_message_successor(
                    store, None, "happy", {**image, **changed}, old, self.clock()))
        with self.subTest(changed="old still active"):
            self.assertFalse(_image_follows_terminal_missing_message_successor(
                store, None, "happy", image, {**old, "_executing": True}, self.clock()))
        with self.subTest(changed="successor incomplete"):
            child["_upstream_terminal"] = False
            self.assertFalse(_image_follows_terminal_missing_message_successor(
                store, None, "happy", image, old, self.clock()))

    def test_preparation_holds_worker_and_order_but_not_the_shared_send_slot(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("slow-prepare")
        preparing = self.admission.claim_next()
        view = self.admission.resource_snapshot()
        self.assertEqual((view["chat_turn"]["inflight"], view["image"]["inflight"]), (0, 0))
        self.assertEqual(view["queue"]["saving_images"], 0)
        self.assertEqual(view["execution"]["image_workers_active"], 1)
        self.assertGreater(view["execution"]["active_input_bytes"], 0)
        self.assertFalse(preparing.receipt()["_turn_reserved"])
        self.submit("ready-copy")
        ready = self.admission.claim_next()
        self.assertEqual(ready.request_id, "ready-copy")
        ready.before_send()
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 1)
        with self.assertRaisesRegex(AdmissionLost, "Chat account capacity"):
            preparing.before_send()
        self.assertEqual(preparing.receipt()["status"], "queued")
        self.assertFalse(preparing.receipt()["_submission_started"])
        ready.terminal(True)
        self.clock.now += 1
        retry = self.admission.claim_next()
        self.assertEqual(retry.request_id, "slow-prepare")
        retry.before_send()
        self.assertEqual(self.admission.resource_snapshot()["image"]["inflight"], 1)
        with self.assertRaises(AdmissionLost):
            preparing.before_send()
        self.assertEqual(retry.receipt()["_claim_id"], retry.claim)

    def test_text_preparation_keeps_session_exclusive_but_can_yield_to_a_ready_image(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.submit("first", client_conversation_id="one-thread")
        preparing = self.admission.claim_next()
        self.submit("blocked", client_conversation_id="one-thread")
        self.image("unrelated")
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 0)
        image = self.admission.claim_next()
        self.assertEqual(image.request_id, "unrelated")
        image.before_send()
        self.assertIsNone(self.admission.claim_next())
        with self.assertRaisesRegex(AdmissionLost, "Chat account capacity"):
            preparing.before_send()
        self.assertFalse(preparing.receipt()["_submission_started"])
        self.assertEqual(self.read("text", "happy", "blocked")["status"], "queued")

    def test_prepared_image_and_text_compete_for_one_last_turn_inside_send_fence(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("img")
        image = self.admission.claim_next()
        self.submit("copy")
        text = self.admission.claim_next()
        self.assertIsNotNone(text)
        barrier = threading.Barrier(2)
        def compete(ctx):
            barrier.wait(timeout=5)
            try:
                ctx.before_send_with_marker()
                return True
            except AdmissionLost:
                return False
        with ThreadPoolExecutor(2) as pool:
            outcomes = list(pool.map(compete, (image, text)))
        self.assertCountEqual(outcomes, (True, False))
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 1)
        for ctx, sent in zip((image, text), outcomes):
            receipt = ctx.receipt()
            self.assertIs(receipt["_submission_started"], sent)
            self.assertIs(receipt["_turn_reserved"], sent)
            if not sent:
                self.assertEqual(receipt["status"], "queued")
                self.assertFalse(receipt["_executing"])
                self.assertFalse(any(e["stage"] == "send_call_started" for e in receipt["_execution_timeline"]))

    def test_image_result_releases_the_last_shared_turn_before_local_save(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("slow-save")
        first = self.admission.claim_next()
        first.before_send()
        self.submit("ready")
        self.assertIsNone(self.admission.claim_next())
        self.images._update_task("happy:slow-save", request_message_id="original-message",
                                 upstream_outcome="generated", upstream_unfinished=False,
                                 result_file_ids=["original-file"])
        view = self.admission.resource_snapshot()
        self.assertEqual((view["chat_turn"]["inflight"], view["image"]["inflight"]), (0, 0))
        self.assertEqual(view["execution"]["image_workers_active"], 1)
        next_turn = self.admission.claim_next()
        self.assertEqual(next_turn.request_id, "ready")
        next_turn.before_send()
        self.assertEqual(first.receipt()["status"], "running")

    def test_original_image_read_does_not_temporarily_free_an_unknown_turn(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("pending")
        first = self.admission.claim_next()
        first.before_send()
        first.release_turn()
        self.admission.update_claim(first, status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                                    upstream_outcome="unknown", upstream_unfinished=True, _executing=False,
                                    conversation_id="original", request_message_id="original-message")
        self.submit("waiting")
        self.assertIsNone(self.admission.claim_next())
        with patch("services.image_task_service.threading.Thread.start") as launch:
            self.images.resume_poll({"id": "happy", "role": "user", "external_image_client": True}, "pending")
        launch.assert_called_once()
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 1)
        self.assertIsNone(self.admission.claim_next())

    def test_two_images_can_prepare_but_only_one_can_use_last_generation_slot(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("older")
        first = self.admission.claim_next()
        self.clock.now += 1
        self.image("ready")
        later = self.admission.claim_next()
        self.assertEqual(later.request_id, "ready")
        later.before_send()
        with self.assertRaisesRegex(AdmissionLost, "image capacity"):
            first.before_send()
        self.assertFalse(first.receipt()["_submission_started"])
        view = self.admission.resource_snapshot()
        self.assertEqual((view["chat_turn"]["inflight"], view["image"]["inflight"]), (1, 1))
        self.assertEqual(first.receipt()["status"], "queued")

    def test_three_accounts_slow_preparation_never_books_eighteen_unsent_turns(self):
        self.write_accounts(3)
        self.admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 2,
                                           "codex_max_concurrency": 4}
        for i in range(6):
            self.image(f"img-{i}")
        images = [self.admission.claim_next() for _ in range(6)]
        for i in range(13):
            self.submit(f"text-{i:02}")
        texts = [self.admission.claim_next() for _ in range(13)]
        self.assertTrue(all(images + texts))
        before = self.admission.resource_snapshot()
        self.assertEqual((before["chat_turn"]["inflight"], before["image"]["inflight"]), (0, 0))
        self.assertEqual((before["execution"]["chat_workers_active"], before["execution"]["image_workers_active"]), (13, 6))
        for ctx in images + texts[:12]:
            ctx.before_send()
        with self.assertRaisesRegex(AdmissionLost, "Chat account capacity"):
            texts[-1].before_send()
        full = self.admission.resource_snapshot()
        self.assertEqual([(r["chat_turn"]["occupied"], r["image"]["occupied"]) for r in full["accounts"]], [(6, 2)] * 3)
        self.assertEqual(texts[-1].receipt()["status"], "queued")
        self.assertFalse(texts[-1].receipt()["_submission_started"])

    def test_stalled_setup_yields_one_extra_local_worker_per_account_only_when_due(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 2, "codex_max_concurrency": 4}
        for i in range(5):
            self.submit(f"sent-{i}")
            self.admission.claim_next().before_send()
        self.submit("slow")
        slow = self.admission.claim_next()
        self.submit("other")
        self.submit("excess")
        self.assertIsNone(self.admission.claim_next())
        self.clock.now += 1
        self.admission.pacing = lambda account, now: {"next_at": now + 10, "cooldown_until": 0}
        self.assertIsNone(self.admission.claim_next())
        self.admission.pacing = lambda account, now: {"next_at": now}
        with patch.object(self.admission, "text_workers", 6):
            self.assertIsNone(self.admission.claim_next())
        other = self.admission.claim_next()
        self.assertIsNotNone(other)
        self.assertEqual(other.request_id, "other")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 5)
        other.before_send()
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 6)
        order = slow.receipt()["_sequence"]
        with self.assertRaises(AdmissionLost):
            slow.before_send()
        self.assertEqual(slow.receipt()["_sequence"], order)
        self.assertFalse(slow.receipt()["_submission_started"])
        self.assertIsNone(self.admission.claim_next())
        self.clock.now += 1
        other.terminal(True)
        self.assertEqual(self.admission.claim_next().request_id, "slow")

    def test_image_setup_cannot_claim_two_extra_workers_for_one_free_turn(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 2, "codex_max_concurrency": 4}
        for i in range(3):
            self.image(f"im-{i}")
        first = self.admission.claim_next()
        self.clock.now += 1
        second = self.admission.claim_next()
        self.assertEqual(second.request_id, "im-1")
        self.assertIsNone(self.admission.claim_next())
        second.before_send()
        self.clock.now += 1
        self.assertIsNone(self.admission.claim_next())
        self.assertFalse(first.receipt()["_submission_started"])

    def test_independent_image_preparation_uses_capacity_before_next_send_clock(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 2}
        self.admission.pacing = lambda account, now: {"next_at": now + 30, "cooldown_until": 0}
        for name in ("first", "second", "third"):
            self.image(name)
        first = self.admission.claim_next()
        self.assertIsNotNone(first)
        second = self.admission.claim_next()
        self.assertIsNotNone(second)
        self.assertEqual({first.request_id, second.request_id}, {"first", "second"})
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.calls, [])  # Claiming prepares work; it never sends.

    def test_preparation_still_waits_for_cooldown_or_unreadable_account_clock(self):
        self.image("original")
        self.admission.pacing = lambda account, now: {"next_at": now + 30, "cooldown_until": now + 20}
        self.assertIsNone(self.admission.claim_next())
        self.admission.pacing = lambda account, now: {"next_at": None, "cooldown_until": None}
        self.assertIsNone(self.admission.claim_next())
        self.admission.pacing = lambda account, now: {"next_at": now + 30, "cooldown_until": now - 1}
        self.assertEqual(self.admission.claim_next().request_id, "original")

    def test_legacy_explicitly_unsent_retry_retains_real_input_for_restart(self):
        body = {"client_request_id": "legacy", "client_conversation_id": "legacy-session",
                "model": "fixture-text", "_public_route": "chat", "messages": [{"role": "user", "content": "original"}]}
        self.text.submit("happy", body)
        with self.store.transaction() as db:
            old = self.store.read_receipt(db, "text", "happy", "legacy")
            old.update(status="failed", error_code="TEXT_TASK_CAPACITY_EXCEEDED", upstream_outcome="not_sent", _input_ref=None)
            self.store.write_receipt(db, "text", "happy", "legacy", old)
        self.text.submit("happy", body)
        _, _, restarted = build(self.root, self.clock)
        restarted.register("text", lambda ctx, value: self.text._run(ctx.owner, ctx.request_id, value))
        restarted.execute(restarted.claim_next())
        self.assertEqual(self.text.read("happy", "legacy")["status"], "succeeded")
        self.assertEqual(len(self.calls), 1)

    def test_terminal_text_success_can_complete_work_before_admission_finally(self):
        from services.pool_admission import ExecutionContext
        from services.work_lifecycle import WorkLifecycleError, WorkLifecycleService

        lifecycle = WorkLifecycleService(self.text, self.images, clock=self.clock)
        self.submit("terminal-work", _public_route="chat", _public_session_ref="terminal-work")

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            # The upstream call is still active here, so the work must remain
            # protected even though the fixture will return a result next.
            with self.assertRaisesRegex(WorkLifecycleError, "WORK_TURN_UNFINISHED"):
                lifecycle.update("text", {"id": "happy"}, "terminal-work", "completed", True)
            return {"content": "done"}

        saved = {}
        original_record_stage = ExecutionContext.record_stage

        def record_stage(context, stage, **extra):
            if stage == "artifact_saved":
                saved["receipt"] = context.receipt()
                saved["work"] = lifecycle.update(
                    "text", {"id": "happy"}, "terminal-work", "completed", True,
                )
            return original_record_stage(context, stage, **extra)

        self.text.runner = runner
        with patch.object(ExecutionContext, "record_stage", new=record_stage):
            context = self.admission.claim_next()
            self.assertIsNotNone(context)
            self.admission.execute(context)

        self.assertEqual(saved["receipt"]["status"], "succeeded")
        self.assertFalse(saved["receipt"]["_executing"])
        self.assertEqual(saved["work"]["state"], "completed")
        self.assertFalse(saved["work"]["slot_held"])

    def test_terminal_image_success_can_complete_work_before_admission_finally(self):
        from services.pool_admission import ExecutionContext
        from services.work_lifecycle import WorkLifecycleError, WorkLifecycleService

        lifecycle = WorkLifecycleService(self.text, self.images, clock=self.clock)

        def handler(payload):
            context = current_request.get()
            context.before_send()
            # The handler has not returned a result yet, so it remains an
            # active upstream turn and must still reject work completion.
            with self.assertRaisesRegex(WorkLifecycleError, "WORK_TURN_UNFINISHED"):
                lifecycle.update("image", {"id": "happy"}, "terminal-image", "completed", True)
            return {
                "data": [{"url": "https://provider.test/finished.png"}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "terminal-image-conversation",
                "_parent_message_id": "terminal-image-parent",
            }

        self.images.generation_handler = handler
        self.images.submit_generation(
            {"id": "happy", "role": "user", "external_image_client": True},
            client_task_id="terminal-image", prompt="private image input", model="gpt-image-2", size=None,
            scheduling={"workflow_id": "batch", "workflow_concurrency": 1},
        )
        self.admission.register(
            "image",
            lambda context, body: self.images._run_task(
                context.owner + ":" + context.request_id, body["mode"], body["payload"], body["identity"],
                str(body["payload"].get("model") or "gpt-image-2"),
            ),
        )

        saved = {}
        original_record_stage = ExecutionContext.record_stage

        def record_stage(context, stage, **extra):
            if stage == "artifact_saved":
                saved["receipt"] = context.receipt()
                saved["work"] = lifecycle.update(
                    "image", {"id": "happy"}, "terminal-image", "completed", True,
                )
            return original_record_stage(context, stage, **extra)

        with patch.object(ExecutionContext, "record_stage", new=record_stage):
            context = self.admission.claim_next()
            self.assertIsNotNone(context)
            self.assertEqual(context.kind, "image")
            self.admission.execute(context)

        self.assertEqual(saved["receipt"]["status"], "success")
        self.assertFalse(saved["receipt"]["_executing"])
        self.assertFalse(saved["receipt"]["upstream_unfinished"])
        self.assertEqual(saved["work"]["state"], "completed")
        self.assertFalse(saved["work"]["slot_held"])

    def read(self, kind, owner, name):
        with self.store.connect() as db:
            return self.store.read_receipt(db, kind, owner, name)

    def observe_successor_scan_wait(self, request_id, predicate):
        """Expose the real loop's scan and subsequent Event.wait without waking it."""
        observed, waiting = threading.Event(), threading.Event()
        real_event, real_claim = self.admission._event, self.admission.claim_ready

        class ObservedEvent:
            def set(_self):
                real_event.set()

            def clear(_self):
                real_event.clear()

            def wait(_self, timeout=None):
                if observed.is_set():
                    waiting.set()
                return real_event.wait(timeout)

        def claim_next():
            claim = real_claim()
            receipt = self.read("text", "happy", request_id)
            if receipt is not None and predicate[0](receipt):
                observed.set()
            return claim

        self.admission._event = ObservedEvent()
        self.admission.claim_ready = claim_next

        def restore():
            self.admission._event = real_event
            self.admission.claim_ready = real_claim

        return observed, waiting, restore

    def test_pending_public_successor_claims_immediately_and_rechecks_original_before_send(self):
        session = {"client_conversation_id": "public-chain", "_public_route": "chat", "_public_session_ref": "public-chain"}
        self.submit("first", **session)
        self.submit("next", **session, _previous_request_id="first")
        with self.store.transaction() as db:
            original = self.store.read_receipt(db, "text", "happy", "first")
            original.update(status="succeeded", upstream_outcome="completed", provider_binding_id="binding-0",
                            provider_account_identity="account-0", conversation_id="chat-0", parent_message_id="answer-0")
            self.store.write_receipt(db, "text", "happy", "first", original)
        claim = self.admission.claim_next()
        self.assertIsNotNone(claim)
        self.assertEqual(claim.request_id, "next")
        self.assertIsNone(self.admission.claim_next())
        for key, changed in (("status", "unknown"), ("upstream_outcome", "unknown"),
                             ("parent_message_id", "drift"), ("provider_account_identity", "other")):
            with self.subTest(key=key):
                with self.store.transaction() as db:
                    self.store.write_receipt(db, "text", "happy", "first", {**original, key: changed})
                with self.assertRaises(AdmissionLost):
                    claim.before_send()
                self.assertEqual(self.calls, [])
                with self.store.transaction() as db:
                    self.store.write_receipt(db, "text", "happy", "first", original)
                self.clock.now += 2
                claim = self.admission.claim_next()
                self.assertIsNotNone(claim)
        self.admission.execute(claim)
        self.assertEqual(len(self.calls), 1)
        sent = self.calls[0][2]
        self.assertEqual(sent["parent_message_id"], "answer-0")
        self.assertEqual(sent["conversation_id"], "chat-0")

    def test_loop_wakes_and_sends_due_public_successor_after_predecessor_finishes(self):
        """A completed sequential turn releases its already-queued successor."""
        first_started, release_first, second_sent = threading.Event(), threading.Event(), threading.Event()
        finished = {request_id: threading.Event() for request_id in ("first", "second")}
        execute = self.admission.execute

        def tracked_execute(context):
            try:
                return execute(context)
            finally:
                finished[context.request_id].set()

        self.admission.execute = tracked_execute

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            self.calls.append((context.owner, context.request_id, body))
            if context.request_id == "first":
                first_started.set()
                self.assertTrue(release_first.wait(2))
                return {"content": "first result", "provider_binding_id": "binding-0",
                        "provider_account_identity": "account-0", "conversation_id": "chat-0",
                        "parent_message_id": "first-parent", "upstream_outcome": "completed"}
            second_sent.set()
            return {"content": "second result", "provider_binding_id": "binding-0",
                    "provider_account_identity": "account-0", "conversation_id": "chat-0",
                    "parent_message_id": "second-parent", "upstream_outcome": "completed"}

        self.text.runner = runner
        session = {"client_conversation_id": "wake-chain", "_public_route": "chat",
                   "_public_session_ref": "wake-chain"}
        self.submit("first", **session)
        predicate = [lambda receipt: receipt.get("_public_previous_waiting") is True]
        successor_scanned, successor_waiting, restore = self.observe_successor_scan_wait("second", predicate)
        self.admission.start()
        try:
            self.assertTrue(first_started.wait(1))
            accepted = self.submit("second", **session, _previous_request_id="first")
            self.assertEqual(accepted["status"], "queued")
            self.assertTrue(successor_scanned.wait(1))
            self.assertTrue(successor_waiting.wait(1), "B submit wake must be consumed before A finishes")
            started_at = time.monotonic()
            release_first.set()
            self.assertTrue(second_sent.wait(.75), "completion wake must not wait for the one-second loop timeout")
            self.assertLess(time.monotonic() - started_at, .75)
            self.assertEqual([request_id for _, request_id, _ in self.calls], ["first", "second"])
            deadline = time.monotonic() + 1
            second = self.read("text", "happy", "second")
            while second["status"] != "succeeded" and time.monotonic() < deadline:
                time.sleep(.01)
                second = self.read("text", "happy", "second")
            self.assertEqual(second["status"], "succeeded")
            self.assertEqual(second["provider_account_identity"], "account-0")
            self.assertEqual(second["conversation_id"], "chat-0")
            self.assertEqual(second["_submission_parent_message_id"], "first-parent")
        finally:
            release_first.set()
            self.admission.stop()
            # A succeeded receipt precedes artifact_saved and execute cleanup.
            # Keep the fixture DB alive until both daemon executions finish.
            if first_started.is_set():
                self.assertTrue(finished["first"].wait(2))
            if second_sent.is_set():
                self.assertTrue(finished["second"].wait(2))
            if self.admission._recovery_thread is not None:
                self.admission._recovery_thread.join(2)
            restore()

    def test_loop_keeps_public_successor_queued_after_unknown_predecessor(self):
        """Wakeups must not turn an UNKNOWN original into a successor send."""
        from services.conversation_binding_service import ConversationBindingError

        first_started, release_first, second_sent = threading.Event(), threading.Event(), threading.Event()

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            if context.request_id == "first":
                first_started.set()
                self.assertTrue(release_first.wait(2))
                raise ConversationBindingError("fixture unknown", code="CONVERSATION_OUTCOME_UNKNOWN")
            second_sent.set()
            return {"content": "must not send"}

        self.text.runner = runner
        session = {"client_conversation_id": "unknown-chain", "_public_route": "chat",
                   "_public_session_ref": "unknown-chain"}
        self.submit("first", **session)
        predicate = [lambda receipt: receipt.get("_public_previous_waiting") is True]
        successor_scanned, successor_waiting, restore = self.observe_successor_scan_wait("second", predicate)
        self.admission.start()
        try:
            self.assertTrue(first_started.wait(1))
            self.submit("second", **session, _previous_request_id="first")
            self.assertTrue(successor_scanned.wait(1))
            self.assertTrue(successor_waiting.wait(1))
            successor_scanned.clear()
            predicate[0] = lambda receipt: (
                receipt.get("_public_previous_waiting_reason") == "CHAT_PREVIOUS_REQUEST_UNKNOWN")
            release_first.set()
            self.assertTrue(successor_scanned.wait(.75), "A completion wake must rescan B")
            self.assertEqual(self.read("text", "happy", "first")["status"], "unknown")
            self.assertFalse(second_sent.is_set())
            second = self.read("text", "happy", "second")
            self.assertEqual(second["status"], "queued")
            self.assertEqual(second["_public_previous_waiting_reason"], "CHAT_PREVIOUS_REQUEST_UNKNOWN")
        finally:
            release_first.set()
            self.admission.stop()
            if self.admission._recovery_thread is not None:
                self.admission._recovery_thread.join(2)
            restore()

    def test_loop_keeps_public_successor_queued_until_account_pacing_is_due(self):
        """Completion wake reevaluates B but never bypasses its account clock."""
        first_started, release_first, second_sent = threading.Event(), threading.Event(), threading.Event()
        finished = {request_id: threading.Event() for request_id in ("first", "second")}
        execute = self.admission.execute

        def tracked_execute(context):
            try:
                return execute(context)
            finally:
                finished[context.request_id].set()

        self.admission.execute = tracked_execute

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            if context.request_id == "first":
                first_started.set()
                self.assertTrue(release_first.wait(2))
                return {"content": "first result", "provider_binding_id": "binding-0",
                        "provider_account_identity": "account-0", "conversation_id": "chat-0",
                        "parent_message_id": "first-parent", "upstream_outcome": "completed"}
            second_sent.set()
            return {"content": "must not send"}

        self.text.runner = runner
        session = {"client_conversation_id": "paced-chain", "_public_route": "chat",
                   "_public_session_ref": "paced-chain"}
        self.submit("first", **session)
        predicate = [lambda receipt: receipt.get("_public_previous_waiting") is True]
        successor_scanned, successor_waiting, restore = self.observe_successor_scan_wait("second", predicate)
        self.admission.start()
        try:
            self.assertTrue(first_started.wait(1))
            self.submit("second", **session, _previous_request_id="first")
            self.assertTrue(successor_scanned.wait(1))
            self.assertTrue(successor_waiting.wait(1))
            successor_scanned.clear()
            predicate[0] = lambda receipt: (
                receipt.get("status") == "queued" and not receipt.get("_public_previous_waiting"))
            self.admission.pacing = lambda _account, now: {"next_at": now + 60}
            release_first.set()
            self.assertTrue(successor_scanned.wait(.75), "A completion wake must re-evaluate paced B")
            self.assertEqual(self.read("text", "happy", "first")["status"], "succeeded")
            self.assertFalse(second_sent.is_set())
            second = self.read("text", "happy", "second")
            self.assertEqual(second["status"], "queued")
            self.assertNotIn("_public_previous_waiting", second)
        finally:
            release_first.set()
            self.admission.stop()
            # The completion wake precedes outcome persistence. Keep the
            # fixture directory alive until the daemon execution has exited.
            if first_started.is_set():
                self.assertTrue(finished["first"].wait(2))
            if second_sent.is_set():
                self.assertTrue(finished["second"].wait(2))
            if self.admission._recovery_thread is not None:
                self.admission._recovery_thread.join(2)
            restore()

    def test_unbound_turn_projection_agrees_with_full_occupancy_and_keeps_competitors(self):
        self.terminal_empty_correction_pair()
        statuses = ("queued", "not_started", "running", "unknown", "failed", "error")
        owner = "happy"
        with self.store.transaction() as db:
            def check(expected):
                counts = []
                for narrow in (False, True):
                    current, corrections = self.store.send_guard_receipts(db, statuses, turn_only=narrow)
                    rows = current + corrections
                    snapshot = self.admission._snapshot(self.admission._rows(), rows, self.admission._settings(),
                                                        {}, self.clock(), {}, db=db, capacity_only=True)
                    counts.append([s.occupied for s in snapshot.resources if s.key.startswith("chat_turn:")])
                self.assertEqual(counts, [[expected], [expected]])
                return rows

            def insert(rid, kind="text", **extra):
                row = {"request_id": rid, "id": rid, "owner_id": owner, "status": "unknown",
                       "provider_account_identity": "account-0", **extra}
                if kind == "text":
                    self.store.insert_text_request(db, owner, rid, "hash-" + rid, row)
                else:
                    self.store.write_receipt(db, kind, owner, rid, row)

            check(0)
            insert("retired", _upstream_terminal=True)
            check(0)
            insert("numeric", _upstream_terminal=1)
            check(1)
            insert("old-running", status="running", _submission_started=True, _turn_reserved=False)
            check(2)
            insert("legacy", status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown")
            check(3)
            insert("unknown-image", "image", status="error", upstream_unfinished=True)
            check(4)
            insert("second-correction", status="succeeded", _terminal_empty_correction_of="original")
            insert("prior-session", status="queued", _same_session_retry_of="old-running")
            insert("image-link", "image", status="queued", _confirmed_terminal_successor={})
            rows = check(4)
            self.assertTrue({"correction", "second-correction", "prior-session", "image-link"}
                            <= {rid for _, _, rid, _ in rows})
            insert("unbound", provider_account_identity=None)
            check(None)

    def test_unbound_send_rechecks_conservative_refusal_in_original_transaction(self):
        self.submit("new-first-turn")
        context = self.admission.claim_next()
        read = self.store.send_guard_receipts
        seen = []

        def read_guard(db, statuses, *, turn_only=False):
            self.assertTrue(db.in_transaction)
            seen.append((db, turn_only))
            rows, corrections = read(db, statuses, turn_only=turn_only)
            if turn_only:
                # A missing transfer proof can only over-count a turn. Keep
                # that extra reservation until the complete read succeeds.
                rows.append(("text", "happy", "pending", {"status": "unknown"}))
            return rows, corrections

        with patch.object(self.store, "send_guard_receipts", side_effect=read_guard):
            context.before_send_with_marker()
        self.assertEqual([narrow for _, narrow in seen], [True, False])
        self.assertIs(seen[0][0], seen[1][0])
        self.assertTrue(self.read("text", "happy", "new-first-turn")["_submission_started"])

    def test_first_text_send_does_not_deserialize_the_entire_waiting_queue_or_ended_turns(self):
        self.submit("first")
        ctx = self.admission.claim_next()
        marker = "unrelated scheduling history " * 12
        with self.store.transaction() as db:
            for key, state in [("other", "queued"), ("ended", "unknown"), ("old-error", "failed")]:
                row = {"request_id": key, "status": state, "_submission_started": state != "queued",
                       "_upstream_terminal": state != "queued", "metadata": marker}
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("happy", key, "hash", json.dumps(row)))
        loads = json.loads

        def decode(raw):
            self.assertNotIn(marker, raw)
            return loads(raw)

        with patch("services.task_store.json.loads", side_effect=decode):
            ctx.before_send_with_marker()
        self.assertTrue(self.read("text", "happy", "first")["_submission_started"])

    def test_recovery_keeps_reserved_success_lineage_and_does_not_decode_inert_answers(self):
        marker = "retired answer metadata " * 12
        variants = [
            ("done", {"status": "succeeded", "metadata": marker}),
            ("reserved", {"status": "succeeded", "_turn_reserved": True}),
            ("parent", {"status": "succeeded"}),
            ("derived", {"status": "succeeded", "_supersedes_incomplete": True, "_supersedes_request_id": "parent"}),
            ("competing", {"status": "succeeded", "_codex_fallback_of": "parent"}),
            ("empty", {"status": "succeeded", "_terminal_empty_correction_of": "lost"}),
            ("completion", {"status": "succeeded", "_completion": {}}),
            ("session", {"status": "succeeded", "_same_session_retry_of": "other"}),
            ("original", {"status": "unknown", "_upstream_terminal": True}),
            ("queued", {"status": "queued"}),
        ]
        with self.store.transaction() as db:
            for rid, row in variants:
                db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                           ("happy", rid, "hash-" + rid, json.dumps({"request_id": rid, **row})))
            db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                       ("unrelated", "parent", "other", json.dumps({"status": "succeeded", "metadata": marker})))
            loads = json.loads

            def decode(raw):
                self.assertNotIn(marker, raw)
                return loads(raw)

            with patch("services.task_store.json.loads", side_effect=decode):
                rows, hashes = self.store.recovery_text_snapshot(db)
            self.assertEqual([(owner, rid) for _, owner, rid, _ in rows],
                             [("happy", rid) for rid, _ in variants if rid != "done"])
            self.assertEqual(hashes, {("happy", "parent"): "hash-parent"})

    def test_image_recovery_seeks_only_pending_originals_in_acceptance_order(self):
        # A successful picture can occupy hundreds of KB. Polling one missing
        # result must not parse every completed picture on every worker tick.
        for name in ("saved", "z-first", "a-second"):
            self.image(name)
        with self.store.transaction() as db:
            for name in ("saved", "z-first", "a-second"):
                r = self.store.read_receipt(db, "image", "happy", name)
                if name == "saved":
                    r.update(status="success", data=[{"b64_json": "A" * 500_000}])
                else:
                    r.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                             conversation_id="chat-" + name, request_message_id="image-" + name,
                             next_poll_at=0, client_conversation_id="client-" + name,
                             provider_binding_id="binding-0", provider_account_identity="account-0")
                self.store.write_receipt(db, "image", "happy", name, r)
        recovered, sql = [], []
        self.admission.recoveries["image"] = lambda owner, rid: recovered.append((owner, rid))
        connect = self.store.connect

        @contextmanager
        def traced(*args, **kwargs):
            with connect(*args, **kwargs) as db:
                db.set_trace_callback(sql.append)
                yield db

        with patch.object(self.store, "connect", traced):
            self.admission.recover_one()
        self.assertEqual(recovered, [("happy", "z-first")])
        self.assertEqual(self.calls, [])
        queries = [q for q in sql if "FROM image_requests" in q and "status" in q]
        self.assertTrue(queries)
        with connect() as db:
            for q in queries:
                plan = [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + q)]
                self.assertFalse(any(step.startswith("SCAN image_requests") for step in plan), plan)
                self.assertTrue(any("image_requests_claim_receipt_projection" in step for step in plan), plan)
            self.assertEqual(self.store.read_receipt(db, "image", "happy", "saved")["data"][0]["b64_json"], "A" * 500_000)

    def test_completed_image_with_iso_creation_time_cannot_stop_text_recovery(self):
        self.image("saved-image")
        self.submit("original", provider_binding_id="binding-0", provider_account_identity="account-0")
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "saved-image")
            self.assertIsInstance(image["created_at"], str)
            image.update(status="success", next_poll_at=0)
            self.store.write_receipt(db, "image", "happy", "saved-image", image)
            original = self.store.read_receipt(db, "text", "happy", "original")
            original.update(status="unknown", request_message_id="original-user-message", recovery_next_at=900)
            self.store.write_receipt(db, "text", "happy", "original", original)
        recovered = []
        self.admission.recoveries["text"] = lambda owner, request_id: recovered.append((owner, request_id))
        self.admission.recover_one()
        self.assertEqual(recovered, [("happy", "original")])
        self.assertEqual(self.read("image", "happy", "saved-image"), image)
        self.assertEqual(self.read("text", "happy", "original"), original)
        self.assertEqual(self.calls, [])

    def test_recovery_order_uses_retry_clocks_across_text_and_iso_dated_images(self):
        self.image("unknown-image")
        self.submit("unknown-text", provider_binding_id="binding-0", provider_account_identity="account-0")
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "unknown-image")
            image.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN", conversation_id="original-conversation",
                         request_message_id="image-message", next_poll_at=0, client_conversation_id="image-client",
                         provider_binding_id="binding-0", provider_account_identity="account-0")
            self.store.write_receipt(db, "image", "happy", "unknown-image", image)
            original = self.store.read_receipt(db, "text", "happy", "unknown-text")
            original.update(status="unknown", request_message_id="text-message", recovery_next_at=950)
            self.store.write_receipt(db, "text", "happy", "unknown-text", original)
        recovered = []
        def read_image(owner, request_id):
            recovered.append(("image", request_id))
            with self.store.transaction() as db:
                row = self.store.read_receipt(db, "image", owner, request_id)
                row["next_poll_at"] = self.clock() + 60
                self.store.write_receipt(db, "image", owner, request_id, row)
        self.admission.recoveries["image"] = read_image
        self.admission.recoveries["text"] = lambda owner, request_id: recovered.append(("text", request_id))
        self.admission.recover_one()
        self.admission.recover_one()
        self.assertEqual(recovered, [("image", "unknown-image"), ("text", "unknown-text")])
        self.assertEqual(self.calls, [])

    def test_explicit_recovery_suppression_preserves_receipt_and_stops_recovery(self):
        self.submit("suppressed-text", provider_binding_id="binding-0", provider_account_identity="account-0")
        self.image("suppressed-image")
        with self.store.transaction() as db:
            text = self.store.read_receipt(db, "text", "happy", "suppressed-text")
            text.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                        request_message_id="text-message", recovery_next_at=0,
                        _recovery_suppressed=True, _recovery_suppressed_reason="manual_reset")
            self.store.write_receipt(db, "text", "happy", "suppressed-text", text)
            image = self.store.read_receipt(db, "image", "happy", "suppressed-image")
            image.update(status="error", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                         conversation_id="image-conversation", request_message_id="image-message",
                         upstream_unfinished=True, next_poll_at=0,
                         _recovery_suppressed=True, _recovery_suppressed_reason="manual_reset")
            self.store.write_receipt(db, "image", "happy", "suppressed-image", image)
        recovered = []
        self.admission.recoveries["text"] = lambda owner, request_id: recovered.append(("text", request_id))
        self.admission.recoveries["image"] = lambda owner, request_id: recovered.append(("image", request_id))
        self.admission.recover_one()
        self.assertEqual(recovered, [])
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 0)
        saved_text = self.read("text", "happy", "suppressed-text")
        self.assertEqual(saved_text["status"], "unknown")
        self.assertTrue(saved_text["_recovery_suppressed"])
        self.assertEqual(saved_text["request_message_id"], "text-message")

    def test_full_waiting_request_uses_new_account_without_resubmit(self):
        self.submit("a")
        first = self.admission.claim_next()
        first.before_send()
        self.submit("waiting", owner="wb")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "wb", "waiting")["status"], "queued")
        self.write_accounts(2)
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, "waiting")
        self.admission.execute(next_context)
        self.assertEqual(self.text.read("wb", "waiting")["status"], "succeeded")
        self.assertEqual(self.calls[0][2]["provider_account_identity"], "account-1")
        self.assertEqual(self.read("text", "happy", "a")["_claim_id"], first.claim)

    def test_same_account_chat_capacity_can_overlap_without_changing_image_capacity(self):
        self.admission.settings = lambda: {
            "image_account_concurrency": 4,
            "chat_account_concurrency": 2,
            "codex_max_concurrency": 4,
        }
        self.submit("first", owner="happy", client_conversation_id="session-a")
        self.submit("second", owner="wb", client_conversation_id="session-b")
        first = self.admission.claim_next()
        first.before_send()
        second = self.admission.claim_next()
        self.assertIsNotNone(second)
        self.assertEqual(first.receipt()["provider_account_identity"], second.receipt()["provider_account_identity"])
        self.assertEqual(self.admission.resource_snapshot()["accounts"][0]["chat_turn"]["capacity"], 2)
        timeline = self.read("text", "happy", "first")["_execution_timeline"]
        self.assertEqual([item["stage"] for item in timeline], ["accepted", "execution_claimed", "send_guard_passed"])

    def test_scoped_second_chat_slot_uses_only_one_bound_original_and_never_opens_other_accounts(self):
        self.write_accounts(4)
        settings = {"image_account_concurrency": 4, "chat_account_concurrency": 1,
                    "codex_max_concurrency": 4}
        self.admission.settings = lambda: settings
        for index in range(4):
            self.submit("active-" + str(index), owner="owner-" + str(index),
                        provider_account_identity="account-" + str(index),
                        provider_binding_id="binding-" + str(index))
            active = self.admission.claim_next()
            self.assertEqual(active.request_id, "active-" + str(index))
            active.before_send()
        self.submit("ordinary-wait", owner="other", provider_account_identity="account-1",
                    provider_binding_id="binding-1")
        self.submit("later-same-account", owner="happy", provider_account_identity="account-0",
                    provider_binding_id="binding-0")
        self.submit("chosen-original", owner="wb", provider_account_identity="account-0",
                    provider_binding_id="binding-0")
        self.assertIsNone(self.admission.claim_next())
        settings["temporary_chat_second_slot"] = {
            "account_identity": "account-0", "request_id": "chosen-original", "expires_at": 1010}
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["slots_total"], 5)
        extra = self.admission.claim_next()
        self.assertEqual(extra.request_id, "chosen-original")
        self.assertEqual(extra.receipt()["provider_account_identity"], "account-0")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "later-same-account")["status"], "queued")
        self.assertEqual(self.read("text", "other", "ordinary-wait")["status"], "queued")
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["slots_total"], 4)
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 4)
        extra.before_send()
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 5)
        self.assertEqual(self.read("text", "wb", "chosen-original")["status"], "running")

    def test_scoped_second_slot_expires_without_restarting_or_resending(self):
        settings = {"image_account_concurrency": 4, "chat_account_concurrency": 1,
                    "codex_max_concurrency": 4,
                    "temporary_chat_second_slot": {"account_identity": "account-0",
                                                   "request_id": "chosen", "expires_at": 1001}}
        self.admission.settings = lambda: settings
        self.submit("active", provider_account_identity="account-0", provider_binding_id="binding-0")
        active = self.admission.claim_next()
        active.before_send()
        self.submit("chosen", owner="wb", provider_account_identity="account-0", provider_binding_id="binding-0")
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["slots_total"], 2)
        self.clock.now = 1002
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["slots_total"], 1)
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "wb", "chosen")["status"], "queued")

    def test_scoped_second_slot_does_not_advance_same_conversation_or_unknown_turn(self):
        settings = {"image_account_concurrency": 4, "chat_account_concurrency": 1,
                    "codex_max_concurrency": 4,
                    "temporary_chat_second_slot": {"account_identity": "account-0",
                                                   "request_id": "chosen", "expires_at": 1010}}
        self.admission.settings = lambda: settings
        self.submit("active", client_conversation_id="same",
                    provider_account_identity="account-0", provider_binding_id="binding-0")
        active = self.admission.claim_next()
        active.before_send()
        self.submit("chosen", client_conversation_id="same",
                    provider_account_identity="account-0", provider_binding_id="binding-0")
        self.assertIsNone(self.admission.claim_next())
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "active")
            receipt.update(status="unknown", _executing=False)
            self.store.write_receipt(db, "text", "happy", "active", receipt)
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["slots_total"], 1)
        self.assertIsNone(self.admission.claim_next())

    def test_disable_restore_and_quota_restore_wake_original_image(self):
        self.rows[0]["managed_disabled"] = True
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.image("image")
        self.assertIsNone(self.admission.claim_next())
        self.rows[0].update(managed_disabled=False, quota=0, limits_progress=[{"feature_name": "image_gen", "remaining": 0}])
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.assertIsNone(self.admission.claim_next())
        self.rows[0]["quota"] = 999
        self.rows[0]["limits_progress"] = [{"feature_name": "image_gen", "remaining": 999}]
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.assertEqual(self.admission.claim_next().request_id, "image")

    def test_bound_account_never_moves_to_new_account(self):
        self.submit("bound", provider_binding_id="binding-0", provider_account_identity="account-0")
        self.write_accounts(2)
        self.rows[0]["managed_disabled"] = True
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "bound")["provider_account_identity"], "account-0")

    def test_four_to_five_accounts_adds_only_real_image_capacity(self):
        # Four is a fixture parameter, never a Production default change.
        self.write_accounts(4)
        for index in range(16):
            self.image("pending-" + str(index))
            ctx = self.admission.claim_next()
            self.assertIsNotNone(ctx)
            ctx.before_send()
            ctx.release_turn()  # Model stream ended, async image still pending.
        self.image("original-waiting")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["image"]["slots_total"], 16)
        self.write_accounts(5)
        self.assertEqual(self.admission.resource_snapshot()["image"]["slots_total"], 20)
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, "original-waiting")
        self.assertEqual(next_context.receipt()["provider_account_identity"], "account-4")

    def test_changed_quota_between_claim_and_send_is_fenced(self):
        self.image("reserved")
        ctx = self.admission.claim_next()
        self.rows[0]["quota"] = 0
        self.rows[0]["limits_progress"] = [{"feature_name": "image_gen", "remaining": 0}]
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        with self.assertRaises(AdmissionLost):
            ctx.before_send()
        self.assertFalse(ctx.receipt()["_submission_started"])

    def test_read_only_capacity_never_reserves_a_turn(self):
        self.submit("queued")
        before = self.store.path.read_bytes()
        for _ in range(3):
            snapshot = self.admission.resource_snapshot()
            self.assertEqual(snapshot["queue"]["queued"], 1)
            self.assertEqual(snapshot["accounts"][0]["chat_turn"]["occupied"], 0)
        self.assertEqual(before, self.store.path.read_bytes())
        self.assertEqual(self.admission.claim_next().request_id, "queued")

    def assert_sent_text_keeps_capacity_until_result(self, transport_error=False):
        from services.account_request_pacing import AccountRequestClock
        from services.config import config
        from services.request_context import executing

        self.write_accounts(2)  # Spare global workers must not hide an account overflow.
        self.admission.settings = lambda: {"image_account_concurrency": 4,
                                          "chat_account_concurrency": 1,
                                          "codex_max_concurrency": 4}
        for name in ("original", "next"):
            self.submit(name, provider_account_identity="account-0", provider_binding_id="binding-0")
        original = self.admission.claim_next()
        sends = []

        class Response:
            status_code, headers = 200, {}
            def close(self):
                pass
            def iter_lines(self):
                yield b'data: {"type":"message"}'

        def send(*args, **kwargs):
            sends.append(original.request_id)
            if transport_error:
                raise TimeoutError("fixture transport stopped after submission")
            return Response()

        clock = AccountRequestClock("fixture", self.root / "clock.json")
        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
             patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)), \
             executing(original):
            if transport_error:
                with self.assertRaises(TimeoutError):
                    clock.request(send, "POST", "https://provider/backend-api/conversation", stream=True)
            else:
                response = clock.request(send, "POST", "https://provider/backend-api/conversation", stream=True)
                response.close()  # Actual pacing callback; result classification has not run yet.

        self.assertEqual(original.receipt()["status"], "running")
        self.assertFalse(original.receipt()["_turn_reserved"])
        self.assertEqual(self.admission.resource_snapshot()["accounts"][0]["chat_turn"]["occupied"], 1)
        self.assertIsNone(self.admission.claim_next())
        self.text._update("happy", "original", status="unknown", upstream_outcome="unknown", _executing=False)
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["accounts"][0]["chat_turn"]["occupied"], 1)
        self.text._update("happy", "original", status="succeeded", content="original saved answer")
        following = self.admission.claim_next()
        self.assertEqual(following.request_id, "next")
        following.before_send()
        self.assertEqual(self.admission.resource_snapshot()["accounts"][0]["chat_turn"]["occupied"], 1)
        self.assertEqual(sends, ["original"])

    def test_sent_text_stream_close_cannot_admit_an_extra_turn_before_result(self):
        self.assert_sent_text_keeps_capacity_until_result()

    def test_sent_text_transport_failure_cannot_admit_an_extra_turn_before_result(self):
        self.assert_sent_text_keeps_capacity_until_result(transport_error=True)

    def assert_capacity_read_does_not_deadlock_claim(self, read):
        from services.config import ConfigStore
        path = self.root / "config.json"
        path.write_text(json.dumps({"auth-key": "fixture-only"}))
        config = ConfigStore(path)
        config.update_resource_settings(0, 4, 4, 2)
        # Bound the same reentrant-lock wait so a regression fails instead of
        # hanging the test process. The account and SQLite locks remain real.
        settings_lock = threading.RLock()
        class BoundedSettingsLock:
            def __enter__(self):
                if not settings_lock.acquire(timeout=2):
                    raise TimeoutError("settings/account lock inversion")
            def __exit__(self, *args):
                settings_lock.release()
        config._update_lock = BoundedSettingsLock()
        self.admission.settings = config.resource_settings
        self.submit("original")
        before = self.read("text", "happy", "original")
        settings_held, reader_at_lock = threading.Event(), threading.Event()
        settings_guard = self.admission._settings_guard
        account_guard = self.admission._account_guard
        errors, claims, snapshots = [], [], []

        @contextmanager
        def observed_settings_guard():
            if threading.current_thread().name == "capacity-reader":
                reader_at_lock.set()
            with settings_guard():
                yield

        @contextmanager
        def observed_account_guard():
            with account_guard():
                if threading.current_thread().name == "capacity-reader":
                    reader_at_lock.set()
                yield

        self.admission._settings_guard = observed_settings_guard
        self.admission._account_guard = observed_account_guard

        def claim():
            try:
                with config.resource_settings_guard():
                    settings_held.set()
                    if not reader_at_lock.wait(3):
                        raise TimeoutError("reader did not reach a lock")
                    claims.append(self.admission.claim_next())
            except Exception as error:
                errors.append(error)

        def observe():
            try:
                if not settings_held.wait(3):
                    raise TimeoutError("claim did not hold settings")
                snapshots.append(read())
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=claim),
                   threading.Thread(target=observe, name="capacity-reader")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(6)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(snapshots), 1)
        self.assertEqual([context.request_id for context in claims], ["original"])
        after = self.read("text", "happy", "original")
        self.assertEqual(after["request_message_id"], before["request_message_id"])
        self.assertFalse(after["_submission_started"])
        self.assertEqual(self.calls, [])

    def test_resource_read_and_original_claim_do_not_deadlock(self):
        self.assert_capacity_read_does_not_deadlock_claim(self.admission.resource_snapshot)

    def test_slow_resource_history_does_not_block_capacity_claim_or_send(self):
        self.assert_slow_resource_read_releases_guards("history")

    def test_slow_resource_planner_does_not_block_capacity_claim_or_send(self):
        self.assert_slow_resource_read_releases_guards("planner")

    def test_slow_model_read_does_not_block_capacity_claim_or_send(self):
        self.assert_slow_resource_read_releases_guards("planner", models=True)

    def test_dashboard_batches_keep_full_index_metadata_order_and_lazy_results(self):
        # Cross two batch boundaries. Reversed ids exercise covering-index order
        # versus rowid order, including escaped text and a sparse last group.
        with self.store.transaction() as db:
            for i in range(271):
                key = str(1000 - i) + '"雪\n'
                receipt = dict(status=("succeeded", "unknown", "queued")[i % 3],
                               request_id=key, owner_id="owner", id=key,
                               _execution_timeline=[dict(stage="accepted", at=i)],
                               content="payload-" + key if i % 3 == 0 else None)
                if i % 7 == 0:
                    receipt.update(_supersedes_incomplete=True, _supersedes_request_id="prior")
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("owner", key, "hash", json.dumps(receipt)))
                db.execute("INSERT INTO image_requests VALUES(?,?)", ("owner:" + key, json.dumps(
                    {**receipt, "data": [{"b64_json": "image-" + key}]})))
                self.store.set_runtime(db, "product_work:" + key, {"state": "active", "value": key})
            db.execute("DELETE FROM requests WHERE rowid=17")
            db.execute("UPDATE image_requests SET rowid=10001 WHERE rowid=14")
            self.store.set_runtime(db, "work:test", {"state": "paused", "slot_held": False})
            self.store.set_runtime(db, "workflow_send:fixture", {"at": 0.25})
            self.store.set_runtime(db, "other", {"ignore": True})
        with self.store.connect() as db:
            expected = self.store.claim_receipts(db)
            statements = []
            db.set_trace_callback(statements.append)
            with patch.object(ReceiptProjection, "_hydrate", side_effect=AssertionError("payload read")):
                actual = self.store.claim_receipts(db, dashboard=True)
            db.set_trace_callback(None)
            self.assertEqual(len(statements), 2)
            for statement in statements:
                self.assertLessEqual(len(db.execute(statement).fetchall()), 4)
                # SQLite can silently recompute the projection from the full
                # receipt if a surrounding aggregate flattens the indexed read.
                table = "image_requests" if " FROM image_requests " in statement else "requests"
                root = db.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (table,)).fetchone()[0]
                program = list(db.execute("EXPLAIN " + statement))
                base = {op[2] for op in program if op[1] == "OpenRead" and op[3] == root}
                self.assertFalse(any(op[1] in {"Column", "RowData"} and op[2] in base for op in program))
            self.assertEqual(actual, expected)
            self.assertEqual(self.store.dashboard_runtime(db, "product_work:%"), product_work.state_snapshot(self.store, db))
            self.assertEqual((self.store.dashboard_runtime(db, "work:%"),
                              self.store.dashboard_runtime(db, "workflow_send:%")),
                             workflow_scheduling.state_snapshot(self.store, db))

    def test_claim_reads_history_in_pages_inside_the_live_writer(self):
        # Count SQLite/Python row crossings instead of timing contending
        # threads. The caller must still see both ends of every page.
        with self.store.transaction() as db:
            for i in range(271):
                rid = f"saved-{300-i}"
                saved = {"owner_id": "prior", "status": "succeeded", "request_id": rid,
                         "content": "saved", "upstream_outcome": "completed"}
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("prior", rid, "hash", json.dumps(saved)))
                db.execute("INSERT INTO image_requests VALUES(?,?)", ("prior:" + rid, json.dumps(
                    {**saved, "id": rid, "status": "success", "data": [{"url": rid}]})))
                key = "product_work:" + rid
                self.store.set_runtime(db, key, {"key": key, "state": "completed", "members": []})
        self.submit("first")
        self.submit("second")
        txn, snapshot = self.store.transaction, self.admission._snapshot
        rows, views = [], []

        @contextmanager
        def count_rows(*args, **kwargs):
            with txn(*args, **kwargs) as db:
                def counted(cursor, row):
                    rows.append(1)
                    return row
                db.row_factory = counted
                yield db

        def inspect(accounts, receipts, settings, types, now, cursor, workflow_state, product_state, **kwargs):
            views.append(([rid for kind, _, rid, _ in receipts if kind == "text"],
                          [rid for kind, _, rid, _ in receipts if kind == "image"], set(product_state)))
            return snapshot(accounts, receipts, settings, types, now, cursor, workflow_state, product_state, **kwargs)

        with patch.object(self.store, "transaction", count_rows), patch.object(self.admission, "_snapshot", inspect):
            claim = self.admission.claim_next()
        self.assertEqual(claim.request_id, "first")
        history = [f"saved-{300-i}" for i in range(271)]
        self.assertEqual(views, [(["first", "second"], [], set())])
        self.assertLess(len(rows), 128)
        # The full history reader still sees every saved turn, in rowid order,
        # in the same bounded pages. No evidence was retired by the claim.
        rows.clear()
        with count_rows() as db:
            saved = self.store.claim_receipts(db, dashboard=True)
            parents = self.store.dashboard_runtime(db, "product_work:%")
        self.assertEqual([rid for kind, _, rid, _ in saved if kind == "text"], history + ["first", "second"])
        self.assertEqual([rid for kind, _, rid, _ in saved if kind == "image"], history)
        self.assertEqual(set(parents), {"product_work:" + rid for rid in history})
        self.assertLess(len(rows), 128)

    def test_claim_does_not_reopen_all_finished_steps_of_parked_products(self):
        """Being part of a product is not an active reservation or a cross-turn proof."""
        with self.store.transaction() as db:
            def product(i, state="active"):
                key = "product_work:parked-" + str(i)
                row = dict(key=key, state="active", slot_held=True, source="internal:listing",
                           owner="prior", product_ref="product-work-v1:" + str(i),
                           members=[dict(kind="text", owner="prior", request_id=f"tail-{i}", step_ref="tail")],
                           admission_control=dict(state=state, version=1, slot_held=state == "pausing"))
                self.store.set_runtime(db, key, row)
                return key

            def save(key, rid, *, owner="prior", kind="text", **fields):
                row = dict(owner_id=owner, request_id=rid, id=rid, _product_work_key=key,
                           status="succeeded" if kind == "text" else "success",
                           _claim_id="retired", _turn_reserved=False, _executing=False,
                           upstream_outcome="completed", content="retained", data=[{"url": rid}])
                row.update(fields)
                if kind == "text":
                    db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash", json.dumps(row)))
                else:
                    db.execute("INSERT INTO image_requests VALUES(?,?)", (owner + ":" + rid, json.dumps(row)))

            for i in range(40):
                key = product(i, "active" if i % 2 else "paused")
                for t in range(10):
                    save(key, f"done-{i}-{t}", kind="text" if t % 2 else "image")
                save(key, f"tail-{i}", status="unknown", upstream_outcome="unknown")
            save(key, "live", _turn_reserved=True)
            save(key, "review", _gallery_recognition={"queued": True})
            save(key, "correction", _same_session_retry_of="tail-39")
            active = product("queued")
            save(active, "cursor")
            save(active, "older-step")
            save(active, "after-cursor", status="queued", _previous_request_id="cursor")
            save(key, "ongoing", kind="image", upstream_unfinished=True)
            save(product("pausing", "pausing"), "finishing")
            rejected = product("reject")
            save(rejected, "rejected", status="failed", error_code="MODEL_NOT_FOUND")
            save(rejected, "conflict", owner="other", kind="image")
            parents = self.store.admission_products(db)
            selected = self.store.admission_receipts(db, parents)
            ids = {rid for _, _, rid, _ in selected}
            self.assertEqual(ids, {f"tail-{i}" for i in range(40)} | {
                "live", "review", "correction", "cursor", "older-step", "after-cursor", "ongoing",
                "finishing", "rejected", "conflict"})
            # A first-turn reallocation checks both product and session uniqueness.
            save(key, "other-session", owner="other", client_conversation_id="still-active")
            save("product_work:parked-0", "resume", status="queued", kind="image")
            scoped = self.store.admission_receipts(db, parents, sessions={"still-active"})
            self.assertEqual({rid for _, _, rid, _ in scoped} - ids,
                             {"other-session", "resume"} | {f"done-0-{t}" for t in range(10)})
            self.assertEqual(self.store.read_receipt(db, "text", "prior", "done-0-1")["content"], "retained")

    def test_admission_projection_rechecks_raw_receipt_changes_and_live_parents(self):
        # A plain SQL writer may add or clear a hold without changing status.
        # Static evidence follows that write. Parent membership is resolved
        # afresh, even if the receipt itself was not touched.
        with self.store.transaction() as db:
            for kind, rid in (("text", "t"), ("image", "i")):
                row = {"owner_id": "other", "id": rid, "request_id": rid,
                       "status": "succeeded" if kind == "text" else "success",
                       "_product_work_key": "product_work:x", "_claim_id": "ended",
                       "_executing": False, "_turn_reserved": False}
                if kind == "text":
                    db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("other", rid, "hash", json.dumps(row)))
                else:
                    db.execute("INSERT INTO image_requests VALUES(?,?)", ("other:" + rid, json.dumps(row)))

            def selected(parents=None):
                return [rid for _, _, rid, _ in self.store.admission_receipts(db, parents or {})]

            self.assertEqual(selected(), [])
            self.assertEqual(selected({"product_work:x": {"state": "open"}}), ["t", "i"])
            self.assertEqual(selected(), [])
            for table in ("requests", "image_requests"):
                db.execute(f"UPDATE {table} SET receipt=json_set(receipt,'$._executing',json('true'))")
            self.assertEqual(selected(), ["t", "i"])
            for table in ("requests", "image_requests"):
                db.execute(f"UPDATE {table} SET receipt=json_set(receipt,'$._executing',json('false'))")
            self.assertEqual(selected(), [])

    def test_admission_reads_live_siblings_original_cursors_and_uncertain_turns_from_indexes(self):
        with self.store.transaction() as db:
            open_key = "product_work:open"
            paused_key = "product_work:pausing"
            for key, detail in ((open_key, {"state": "active"}),
                                (paused_key, {"state": "completed", "admission_control": {"state": "pausing"}}),
                                ("product_work:closed", {"state": "completed", "slot_held": False})):
                self.store.set_runtime(db, key, dict(detail, key=key, members=[]))

            def save(kind, rid, owner="old", **fields):
                row = {"owner_id": owner, "request_id": rid, "id": rid,
                       "status": "succeeded" if kind == "text" else "success",
                       "content": "saved answer", "data": [{"url": rid}], **fields}
                if kind == "text":
                    db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash", json.dumps(row)))
                else:
                    db.execute("INSERT INTO image_requests VALUES(?,?)", (owner + ":" + rid, json.dumps(row)))

            for kind in ("text", "image"):
                save(kind, "retired", _product_work_key="product_work:closed",
                     _claim_id="old", _executing=False, _turn_reserved=False)
                save(kind, "outside-product", owner="other", client_conversation_id="bound-before-send")
                save(kind, "active-sibling", _product_work_key=open_key)
                save(kind, "pausing-sibling", _product_work_key=paused_key)
                save(kind, "not-retired", _claim_id="ambiguous")
                save(kind, "old-turn", _turn_reserved=1)
                save(kind, "saved-recovery", _recovery_claim_id="not-closed")
                save(kind, "unfinished", upstream_unfinished=True)
                save(kind, "unknown-outcome", upstream_outcome="unknown")
                save(kind, "continuation", _same_session_retry_of="unfinished")
                save(kind, "paused", status="failed" if kind == "text" else "error", _recovery_paused=True)
                save(kind, "cursor")
                save(kind, "cursor", owner="unrelated")
                save(kind, "completion")
                save(kind, "queued", status="queued", _completion_of="completion",
                     **({"_previous_request_id": "cursor"} if kind == "text" else
                        {"_image_thread": {"previous_task_id": "cursor", "edit_source_task_id": "source"}}))
            save("text", "original")
            save("text", "successor", _supersedes_request_id="original")
            save("text", "conflict", _codex_fallback_of="original")
            save("image", "source")
            all_rows = self.store.claim_receipts(db, dashboard=True)
            parents = self.store.admission_products(db)
            self.assertEqual(set(parents), {open_key, paused_key})
            statements = []
            db.set_trace_callback(statements.append)
            try:
                rows = self.store.admission_receipts(db, parents, sessions={"bound-before-send"})
            finally:
                db.set_trace_callback(None)
            self.assertEqual([row[:3] for row in rows],
                             [row[:3] for row in all_rows if row[2] != "retired" and row[1] != "unrelated"])
            self.assertEqual(next(r["content"] for k, _, rid, r in rows if k == "text" and rid == "cursor"),
                             "saved answer")
            tables = {row[0] for row in db.execute(
                "SELECT rootpage FROM sqlite_master WHERE name IN ('requests','image_requests')")}
            # Include both active-parent lookups. An apparent index search with
            # MULTI-INDEX OR can still decode every original prompt and image.
            queries = [sql for sql in statements if "_claim_receipt_projection" in sql]
            self.assertEqual(len(queries), 4)
            for sql in queries:
                plan = list(db.execute("EXPLAIN " + sql))
                raw = {p[2] for p in plan if p[1] in ("OpenRead", "ReopenIdx") and p[3] in tables}
                self.assertFalse([op for op in plan if op[2] in raw and op[1] in ("Column", "RowData")])

    def test_dashboard_overlapping_views_share_only_inflight_history(self):
        self.submit("waiting")
        read, wait = self.store.claim_receipts, Future.result
        for fail in (False, True):
            with self.subTest(fail=fail), ThreadPoolExecutor(1) as pool:
                entered, release = threading.Event(), threading.Event()

                def history(db, **kwargs):
                    result = read(db, **kwargs)
                    if entered.is_set():
                        release.set()  # A duplicate query must fail the count assertion.
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("unreleased history")
                    if fail:
                        raise OSError("history unavailable")
                    return result

                def joined(future, *args, **kwargs):
                    release.set()
                    return wait(future, *args, **kwargs)

                with patch.object(self.store, "claim_receipts", side_effect=history) as reads:
                    first = pool.submit(self.admission.resource_snapshot)
                    try:
                        self.assertTrue(entered.wait(5))
                        with patch.object(Future, "result", joined):
                            if fail:
                                with self.assertRaisesRegex(OSError, "history unavailable"):
                                    self.admission.model_resources([])
                            else:
                                self.assertEqual(self.admission.model_resources([]), {})
                    finally:
                        release.set()
                    if fail:
                        with self.assertRaisesRegex(OSError, "history unavailable"):
                            first.result(5)
                    else:
                        self.assertEqual(first.result(5)["queue"]["queued"], 1)
                    self.assertEqual(reads.call_count, 1)
                with patch.object(self.store, "claim_receipts", wraps=read) as after:
                    self.assertEqual(self.admission.resource_snapshot()["queue"]["queued"], 1)
                    after.assert_called_once()

    def test_dashboard_new_account_or_settings_get_fresh_history_during_model_read(self):
        entered, release = threading.Event(), threading.Event()
        read = self.store.claim_receipts

        def history(db, **kwargs):
            result = read(db, **kwargs)
            if not entered.is_set():
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("unreleased model read")
            return result

        with ThreadPoolExecutor(1) as pool, patch.object(self.store, "claim_receipts", side_effect=history) as reads:
            first = pool.submit(self.admission.model_resources, [])
            try:
                self.assertTrue(entered.wait(5))
                settings = {**self.admission._settings(), "codex_max_concurrency": 2}
                with patch.object(self.admission, "_settings", return_value=settings):
                    self.assertEqual(self.admission.resource_snapshot()["codex"]["server_limit"], 2)
                self.write_accounts(5)
                with patch.object(self.admission, "_rows", return_value=self.rows):
                    self.assertEqual(len(self.admission.resource_snapshot()["accounts"]), 5)
                self.assertEqual(reads.call_count, 3)
            finally:
                release.set()
            self.assertEqual(first.result(5), {})

    def test_dashboard_reads_only_metadata_and_preserves_unknown_and_queued(self):
        self.submit("sent")
        self.admission.claim_next().before_send()
        self.text._update("happy", "sent", status="unknown", upstream_outcome="unknown", _executing=False)
        self.submit("waiting")
        self.submit("saved-text")
        self.image("saved-image")
        with self.store.transaction() as db:
            for kind, name, fields in (
                ("text", "saved-text", dict(status="succeeded", content="x" * 100000, upstream_outcome="completed")),
                ("image", "saved-image", dict(status="success", data=[{"b64_json": "x" * 100000}], upstream_unfinished=False)),
            ):
                receipt = self.store.read_receipt(db, kind, "happy", name)
                receipt.update(fields)
                self.store.write_receipt(db, kind, "happy", name, receipt)
        before = self.read("text", "happy", "sent")
        with patch.object(self.store, "receipts", side_effect=AssertionError("full history scan")), \
                patch.object(ReceiptProjection, "_hydrate", side_effect=AssertionError("unrelated result body")), \
                patch.object(self.admission, "_missing_node_unfinished_by_conversation",
                             side_effect=AssertionError("dispatch planner")):
            summary = self.admission.resource_snapshot()
            self.admission.model_resources([])
        self.assertEqual(summary["chat_turn"]["inflight"], 1)
        self.assertEqual(summary["queue"]["queued"], 1)
        self.assertEqual(summary["execution"]["image_workers_limit"], 2 * summary["image"]["slots_total"])
        self.assertEqual(self.read("text", "happy", "sent"), before)
        self.assertEqual(self.calls, [])

    def test_missing_successor_parent_does_not_abort_other_products_or_release_orphan(self):
        self.submit("orphan")
        self.submit("independent")
        with self.store.transaction() as db:
            child = self.store.read_receipt(db, "text", "happy", "orphan")
            child.update(_supersedes_request_id="missing", _supersedes_incomplete=True)
            self.store.write_receipt(db, "text", "happy", "orphan", child)
        self.assertFalse(TextTaskService._supersede_order_link(None, child))
        context = self.admission.claim_next()
        self.assertEqual(context.request_id, "independent")
        self.admission.execute(context)
        self.assertEqual([item[1] for item in self.calls], ["independent"])
        self.assertIsNone(self.admission.claim_next())
        saved = self.read("text", "happy", "orphan")
        self.assertEqual(saved["status"], "queued")
        self.assertFalse(saved["_submission_started"])
        self.assertEqual(saved["_supersedes_request_id"], "missing")

    def test_claim_and_send_skip_unfinished_capacity_transfers_without_releasing_original(self):
        self.submit("sent")
        self.admission.claim_next().before_send()
        self.text._update("happy", "sent", status="unknown", upstream_outcome="unknown", _executing=False)
        self.submit("child")
        with self.store.transaction() as db:
            for name in ("sent", "child"):
                receipt = self.store.read_receipt(db, "text", "happy", name)
                receipt["_product_work_key"] = "product_work:untouched"
                if name == "child":
                    receipt.update(_supersedes_request_id="sent", _supersedes_incomplete=True,
                                   status="failed", _submission_started=True)
                self.store.write_receipt(db, "text", "happy", name, receipt)
            full = self.store.claim_receipts(db)
            with patch.object(product_work, "advanced_capacity_originals", side_effect=AssertionError("no success")), \
                    patch.object(product_work, "advanced_session_capacity_originals", side_effect=AssertionError("no session")):
                for final in (False, True):
                    snapshot = self.admission._snapshot(self.admission._rows(), full, self.admission.settings(),
                                                         {}, self.clock(), {}, db=db, capacity_only=final)
                    self.assertEqual(sum(r.occupied for r in snapshot.resources if r.key.startswith("chat_turn:")), 1)

    def test_dashboard_skips_unfinished_transfer_proofs_without_releasing_original(self):
        self.submit("sent")
        self.admission.claim_next().before_send()
        self.text._update("happy", "sent", status="unknown", upstream_outcome="unknown", _executing=False)
        self.submit("child")
        with self.store.transaction() as db:
            for name in ("sent", "child"):
                receipt = self.store.read_receipt(db, "text", "happy", name)
                receipt["_product_work_key"] = "product_work:test"
                if name == "child":
                    receipt.update(_supersedes_request_id="sent", _supersedes_incomplete=True,
                                   status="failed", _submission_started=True)
                self.store.write_receipt(db, "text", "happy", name, receipt)
        with patch.object(product_work, "advanced_capacity_originals", side_effect=AssertionError("no success")), \
                patch.object(product_work, "advanced_session_capacity_originals", side_effect=AssertionError("no session")):
            self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 1)
            self.admission.model_resources([])

    def assert_slow_resource_read_releases_guards(self, phase, *, models=False):
        self.submit("original")
        before = self.read("text", "happy", "original")
        # Exercise both shared locks, not just the account-only fixture path.
        settings_lock = threading.RLock()
        self.admission._settings_guard = lambda: settings_lock
        entered, release, writer_done = (threading.Event() for _ in range(3))
        result, errors = {}, []
        original_receipts, original_snapshot = self.store.claim_receipts, self.admission._snapshot

        def pause_reader():
            if threading.current_thread().name == "slow-resource-reader":
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release resource reader")

        def receipts(db, **kwargs):
            saved = original_receipts(db, **kwargs)
            if phase == "history":
                pause_reader()
            return saved

        def snapshot(*args, **kwargs):
            if phase == "planner":
                pause_reader()
            return original_snapshot(*args, **kwargs)

        def observe():
            try:
                result["snapshot"] = self.admission.model_resources([]) if models else self.admission.resource_snapshot()
            except BaseException as exc:
                errors.append(exc)

        def dispatch():
            try:
                result["capacity"] = self.admission.observe_product_capacity_limit({})
                result["context"] = self.admission.claim_next()
                result["context"].before_send()
            except BaseException as exc:
                errors.append(exc)
            finally:
                writer_done.set()

        with patch.object(self.store, "claim_receipts", side_effect=receipts), \
                patch.object(self.admission, "_snapshot", side_effect=snapshot):
            reader = threading.Thread(target=observe, name="slow-resource-reader")
            writer = threading.Thread(target=dispatch)
            reader.start()
            try:
                self.assertTrue(entered.wait(2))
                writer.start()
                self.assertTrue(writer_done.wait(2), "resource observation blocked dispatch")
            finally:
                release.set()
                reader.join(5)
                if writer.ident is not None:
                    writer.join(5)
        self.assertFalse(reader.is_alive())
        self.assertFalse(writer.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result["context"].request_id, "original")
        self.assertGreater(result["capacity"], 0)
        if models:
            self.assertEqual(result["snapshot"], {})
        else:
            self.assertEqual(result["snapshot"]["chat_turn"]["inflight"], 0)
        after = self.read("text", "happy", "original")
        self.assertEqual(after["request_message_id"], before["request_message_id"])
        fresh = self.admission.resource_snapshot()
        self.assertEqual(fresh["chat_turn"]["inflight"], 1)
        self.assertEqual(self.calls, [])

    def test_resource_observation_detaches_nested_account_and_settings_values(self):
        with self.admission._account_guard():
            rows = self.admission._rows()
        settings = {**self.admission._settings(), "chat_account_concurrency": 1}
        original_snapshot = self.admission._snapshot

        def changed_while_planning(*args, **kwargs):
            rows[0]["limits_progress"][0]["remaining"] = 0
            settings["chat_account_concurrency"] = 6
            return original_snapshot(*args, **kwargs)

        with patch.object(self.admission, "_rows", return_value=rows), \
                patch.object(self.admission, "_settings", return_value=settings):
            before = self.admission.resource_snapshot()
            with patch.object(self.admission, "_snapshot", side_effect=changed_while_planning):
                during = self.admission.resource_snapshot()
            after = self.admission.resource_snapshot()
        self.assertEqual(during, before)
        self.assertEqual(after["settings"]["chat_account_concurrency"], 6)
        self.assertEqual(after["image"]["slots_total"], 0)
        self.assertGreater(before["image"]["slots_total"], 0)

    def test_model_resource_read_and_original_claim_do_not_deadlock(self):
        self.assert_capacity_read_does_not_deadlock_claim(lambda: self.admission.model_resources([]))

    def test_ordinary_company_and_internal_take_turns_on_one_occupancy(self):
        for i in range(5):
            self.submit("bulk" + str(i), source="company:happy")
        self.submit("listing-wb", owner="admin", source="internal:wb-to-ozon")
        self.submit("listing-ozon", owner="admin", source="internal:ozon-to-wb")
        self.submit("ordinary", owner="key-user", source="key:key-user")
        for _ in range(4):
            ctx = self.admission.claim_next()
            self.assertIsNotNone(ctx)
            self.assertIsNone(self.admission.claim_next())
            self.admission.execute(ctx)
        self.assertEqual({name for _, name, _ in self.calls}, {"bulk0", "listing-wb", "listing-ozon", "ordinary"})

    def test_same_session_blocks_later_turn_only_not_other_sources(self):
        self.write_accounts(2)
        self.submit("first", client_conversation_id="same")
        self.submit("second", client_conversation_id="same")
        first = self.admission.claim_next()
        first.before_send()
        self.submit("other", owner="wb")
        self.assertEqual(self.admission.claim_next().request_id, "other")
        self.assertIsNone(self.admission.claim_next())

    def _bound_directory(self, first):
        from test.test_model_catalog_service import FakeBackend, model_list
        from services.model_service import ModelCatalogService

        self.write_accounts(2)
        self.accounts.update_account("fixture-token-0", {"type": "Free"})
        self.accounts.refresh_access_token = lambda token, **kwargs: token
        outcomes = {"": model_list(), "fixture-token-0": first, "fixture-token-1": model_list("peer-model")}
        probes = []
        catalog = ModelCatalogService(self.accounts, clock=self.clock, observed_clock=self.clock,
            backend_factory=lambda access_token="": FakeBackend(access_token, outcomes, probes, []))
        self.addCleanup(catalog._executor.shutdown)
        self.admission.model_types = catalog.route_for_model
        self.submit("bound-cold", provider_binding_id="binding-0", provider_account_identity="account-0")
        return catalog, outcomes, probes

    def _bound_directory_checks(self):
        receipt = self.read("text", "happy", "bound-cold")
        self.assertEqual(receipt["status"], "queued")
        details = receipt["waiting"]["admission_diagnostics"]["account_eligibility"]
        self.assertNotIn("account-0", json.dumps(details))
        return {check for row in details for check in row["failed_checks"]}

    def test_bound_catalog_retry_not_postponed_by_peer_watch(self):
        from test.test_model_catalog_service import model_list
        catalog, outcomes, probes = self._bound_directory(TimeoutError())
        self.submit("later-peer", model="peer-model")
        peer = self.admission.claim_next()
        self.assertEqual(peer.request_id, "later-peer")
        self.assertEqual(peer.receipt()["provider_account_identity"], "account-1")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(probes.count("fixture-token-0"), 1)
        outcomes["fixture-token-0"] = model_list("fixture-text")
        self.clock.now += catalog.DISCOVERY_RETRY_SECONDS
        self.assertTrue(catalog.observe_bound_model_at_send("fixture-token-1", "account-1", "peer-model"))
        resumed = self.admission.claim_next()
        self.assertIsNotNone(resumed)
        self.assertEqual((resumed.request_id, resumed.receipt()["provider_account_identity"]), ("bound-cold", "account-0"))
        self.assertEqual(probes.count("fixture-token-0"), 2)
        self.assertEqual(self.calls, [])

    def test_bound_catalog_failure_and_missing_model_are_distinct(self):
        from test.test_model_catalog_service import model_list
        catalog, outcomes, probes = self._bound_directory(TimeoutError())
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self._bound_directory_checks(), {"catalog_unavailable"})
        outcomes["fixture-token-0"] = model_list("different-model")
        outcomes["fixture-token-1"] = model_list("fixture-text")
        self.clock.now += catalog.DISCOVERY_RETRY_SECONDS
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self._bound_directory_checks(), {"model_not_listed"})
        self.clock.now += 1
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(probes.count("fixture-token-0"), 2)
        self.assertEqual(self.calls, [])

    def test_catalog_exception_does_not_reject_later_independent_model(self):
        self.submit("bound-cold", provider_binding_id="binding-0", provider_account_identity="account-0")
        self.submit("independent", model="available")
        def route(model):
            if model == "fixture-text":
                raise TimeoutError()
            return {"Plus"}
        self.admission.model_types = route
        self.assertEqual(self.admission.claim_next().request_id, "independent")
        self.assertEqual(self._bound_directory_checks(), {"catalog_unavailable"})
        self.assertEqual(self.calls, [])

    def test_bound_catalog_peer_refresh_cannot_extend_expired_positive(self):
        from test.test_model_catalog_service import model_list
        catalog, outcomes, probes = self._bound_directory(model_list("fixture-text"))
        self.assertEqual(catalog.route_for_model("fixture-text").account_identities, {"account-0"})
        outcomes["fixture-token-0"] = TimeoutError()
        self.clock.now += 300
        self.assertTrue(catalog.observe_bound_model_at_send("fixture-token-1", "account-1", "peer-model"))
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(probes.count("fixture-token-0"), 2)
        self.assertEqual(self._bound_directory_checks(), {"catalog_unavailable"})
        self.assertEqual(self.calls, [])

    def test_durable_model_route_never_claims_same_plan_unobserved_account(self):
        self.accounts.add_account_items([{
            "access_token": "fixture-token-observed", "account_id": "upstream-observed",
            "provider_account_identity": "account-observed", "type": "Plus", "status": "正常",
            "quota": 999, "source_type": "web", "conversation_binding_ids": ["binding-observed"],
        }])
        self.admission.model_types = lambda _model: ModelRoute(
            account_types=frozenset({"Plus"}), account_identities=frozenset({"account-observed"}),
        )
        self.submit("observed-only")

        context = self.admission.claim_next()

        self.assertIsNotNone(context)
        receipt = self.read("text", "happy", "observed-only")
        self.assertEqual(receipt["provider_account_identity"], "account-observed")

    def terminal_empty_correction_pair(self):
        session = "same-public-session"
        # Public Chat stores the caller's session reference separately from
        # its owner-scoped hashed group used by the admission planner.
        group = "public-session-" + hashlib.sha256(("happy\0session\0" + session).encode()).hexdigest()
        self.assertNotEqual(group, session)
        self.submit("original", client_conversation_id=group,
                    _public_route="chat", _public_session_ref=session)
        original = self.read("text", "happy", "original")
        evidence = {"conversation_id": "original-conversation",
                    "request_message_id": original["request_message_id"],
                    "final_message_id": "empty-final", "observed_at": 100.0}
        with self.store.transaction() as db:
            original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                            recovery_reason="REQUEST_RESULT_TERMINAL_EMPTY",
                            _upstream_terminal=True, _turn_reserved=False,
                            provider_binding_id="binding-0",
                            provider_account_identity="account-0",
                            conversation_id="original-conversation",
                            _turn_end_evidence=evidence)
            self.store.write_receipt(db, "text", "happy", "original", original)
        self.submit("correction", client_conversation_id=group,
                    _public_route="chat", _public_session_ref=session,
                    _previous_request_id="original", _continue_after_terminal_empty=True)
        return evidence

    def test_verified_terminal_empty_correction_claims_once_without_changing_original(self):
        evidence = self.terminal_empty_correction_pair()
        original = self.read("text", "happy", "original")
        correction = self.read("text", "happy", "correction")
        self.assertEqual(correction["_terminal_empty_correction_of"], "original")
        self.assertTrue(self.store.load_input(correction["_input_ref"]))
        self.text.recovery_reader = lambda receipt: {
            "status": "unknown", "recovery_reason": "REQUEST_RESULT_TERMINAL_EMPTY",
            "provider_binding_id": receipt["provider_binding_id"],
            "provider_account_identity": receipt["provider_account_identity"],
            "client_conversation_id": receipt["client_conversation_id"],
            "conversation_id": receipt["conversation_id"],
            "_turn_end_evidence": evidence,
        }
        claim = self.admission.claim_next()
        self.assertIsNotNone(claim)
        self.assertEqual(claim.request_id, "correction")
        self.assertIsNone(self.admission.claim_next())
        self.admission.execute(claim)
        self.assertEqual([(owner, request_id) for owner, request_id, _ in self.calls],
                         [("happy", "correction")])
        self.assertEqual(self.read("text", "happy", "original"), original)
        self.assertEqual(self.read("text", "happy", "correction")["status"], "succeeded")

    def test_invalid_terminal_empty_link_never_clears_original_order_barrier(self):
        self.terminal_empty_correction_pair()
        original = self.read("text", "happy", "original")
        correction = self.read("text", "happy", "correction")
        cases = (
            ("correction", "_terminal_empty_correction_of", "other-request"),
            ("correction", "_previous_request_id", "other-request"),
            ("correction", "_public_session_ref", "other-session"),
            ("correction", "parent_message_id", "wrong-final"),
            ("correction", "provider_binding_id", "wrong-binding"),
            ("correction", "provider_account_identity", "wrong-account"),
            ("correction", "_input_ref", None),
            ("original", "_upstream_terminal", False),
            ("original", "recovery_reason", "REQUEST_RESULT_INCOMPLETE"),
        )
        for name, field, value in cases:
            with self.subTest(name=name, field=field):
                with self.store.transaction() as db:
                    row = dict(original if name == "original" else correction)
                    row[field] = value
                    self.store.write_receipt(db, "text", "happy", name, row)
                self.assertIsNone(self.admission.claim_next())
                waiting = self.read("text", "happy", "correction")["waiting"]
                self.assertIn("earlier_group_request_unfinished", waiting["reasons"])
                with self.store.transaction() as db:
                    self.store.write_receipt(db, "text", "happy", name,
                                             original if name == "original" else correction)

    def completed_terminal_empty_correction(self):
        evidence = self.terminal_empty_correction_pair()
        self.text.recovery_reader = lambda receipt: {
            "status": "unknown", "recovery_reason": "REQUEST_RESULT_TERMINAL_EMPTY",
            **{key: receipt[key] for key in (
                "provider_binding_id", "provider_account_identity",
                "client_conversation_id", "conversation_id")},
            "_turn_end_evidence": evidence,
        }
        runner = self.text.runner
        def completed_runner(body, on_cursor):
            result = runner(body, on_cursor)
            on_cursor({"parent_message_id": "correction-final"})
            return {**result, "parent_message_id": "correction-final"}
        self.text.runner = completed_runner
        self.admission.execute(self.admission.claim_next())
        correction = self.read("text", "happy", "correction")
        self.assertEqual(correction["status"], "succeeded")
        self.assertEqual(correction["_submission_parent_message_id"], evidence["final_message_id"])
        self.assertEqual(correction["parent_message_id"], "correction-final")
        self.submit("successor", client_conversation_id=correction["client_conversation_id"],
                    _public_route="chat", _public_session_ref=correction["_public_session_ref"],
                    _previous_request_id="correction")

    def test_completed_correction_allows_successor_after_cursor_advance_and_restart(self):
        self.completed_terminal_empty_correction()
        original = self.read("text", "happy", "original")
        self.assertEqual(original["status"], "unknown")
        self.assertEqual(self.read("text", "happy", "successor")["parent_message_id"], "correction-final")
        _, _, restarted = build(self.root, self.clock)
        claim = restarted.claim_next()
        self.assertIsNotNone(claim)
        self.assertEqual(claim.request_id, "successor")
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "original"), original)

    def test_completed_correction_still_requires_original_submission_anchor_and_identity(self):
        self.completed_terminal_empty_correction()
        correction = self.read("text", "happy", "correction")
        original = self.read("text", "happy", "original")
        for field, value in (
            ("_submission_parent_message_id", None),
            ("_submission_parent_message_id", "wrong-final"),
            ("provider_account_identity", "wrong-account"),
            ("_previous_request_id", "wrong-request"),
            ("_public_session_ref", "wrong-session"),
            ("status", "unknown"),
        ):
            with self.subTest(field=field, value=value):
                with self.store.transaction() as db:
                    self.store.write_receipt(db, "text", "happy", "correction", {**correction, field: value})
                self.assertIsNone(self.admission.claim_next())
                self.assertIn("earlier_group_request_unfinished",
                              self.read("text", "happy", "successor")["waiting"]["reasons"])
                self.assertEqual(self.read("text", "happy", "original"), original)
        with self.store.transaction() as db:
            self.store.write_receipt(db, "text", "happy", "correction", correction)

    def test_terminal_empty_correction_competing_workers_claim_only_once(self):
        self.terminal_empty_correction_pair()
        workers = [build(self.root, self.clock)[2] for _ in range(2)]
        start = threading.Barrier(3)
        def claim(worker):
            start.wait()
            return worker.claim_next()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(claim, worker) for worker in workers]
            start.wait()
            claims = [future.result() for future in futures]
        self.assertEqual([ctx.request_id for ctx in claims if ctx is not None], ["correction"])
        self.assertIsNone(self.admission.claim_next())

    def test_ordinary_unknown_still_blocks_same_session_successor(self):
        self.submit("original", client_conversation_id="same")
        self.submit("successor", client_conversation_id="same")
        with self.store.transaction() as db:
            original = self.store.read_receipt(db, "text", "happy", "original")
            original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN")
            self.store.write_receipt(db, "text", "happy", "original", original)
        self.assertIsNone(self.admission.claim_next())
        self.assertIn("earlier_group_request_unfinished",
                      self.read("text", "happy", "successor")["waiting"]["reasons"])

    def test_succeeded_same_session_original_releases_queued_successor(self):
        self.submit("original", client_conversation_id="same")
        self.submit("successor", client_conversation_id="same")

        self.admission.execute(self.admission.claim_next())

        original = self.read("text", "happy", "original")
        self.assertEqual(original["status"], "succeeded")
        successor = self.admission.claim_next()
        self.assertIsNotNone(successor)
        self.assertEqual(successor.request_id, "successor")

    def test_unknown_turn_uses_remaining_capacity_without_overclaiming_same_variant(self):
        self.admission.settings = lambda: {
            "chat_account_concurrency": 3,
            "image_account_concurrency": 4,
            "codex_max_concurrency": 4,
        }
        self.submit("sent")
        sent = self.admission.claim_next()
        sent.before_send()
        self.text._update("happy", "sent", status="unknown", upstream_outcome="unknown", _executing=False)
        for request_id in ("queued-1", "queued-2", "queued-3"):
            self.submit(request_id)

        claimed = [self.admission.claim_next(), self.admission.claim_next()]

        self.assertEqual({context.request_id for context in claimed}, {"queued-1", "queued-2"})
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "queued-3")["status"], "queued")
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 1)
        for prepared in claimed:
            prepared.before_send()
        account = self.admission.resource_snapshot()["accounts"][0]["chat_turn"]
        self.assertEqual((account["capacity"], account["occupied"]), (3, 3))

    def test_paused_unknown_still_blocks_same_session_successor(self):
        self.submit("original", client_conversation_id="same")
        self.submit("successor", client_conversation_id="same")
        with self.store.transaction() as db:
            original = self.store.read_receipt(db, "text", "happy", "original")
            original.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                            _recovery_paused=True, _attempt_finished_at=self.clock())
            self.store.write_receipt(db, "text", "happy", "original", original)
        self.assertIsNone(self.admission.claim_next())
        self.assertIn("earlier_group_request_unfinished",
                      self.read("text", "happy", "successor")["waiting"]["reasons"])

    def test_snapshot_skips_only_planner_terminal_records(self):
        """Terminal history remains in the input but is not a planner request."""
        for request_id in ("succeeded", "failed-known", "paused-unknown", "failed-unknown", "queued"):
            self.submit(request_id, client_conversation_id="projection-" + request_id)
        with self.store.transaction() as db:
            succeeded = self.store.read_receipt(db, "text", "happy", "succeeded")
            succeeded.update(status="succeeded", content="saved", upstream_outcome="completed")
            self.store.write_receipt(db, "text", "happy", "succeeded", succeeded)
            failed_known = self.store.read_receipt(db, "text", "happy", "failed-known")
            failed_known.update(status="failed", error_code="INPUT_REJECTED", upstream_outcome="not_sent")
            self.store.write_receipt(db, "text", "happy", "failed-known", failed_known)
            paused = self.store.read_receipt(db, "text", "happy", "paused-unknown")
            paused.update(status="unknown", _recovery_paused=True, _attempt_finished_at=self.clock())
            self.store.write_receipt(db, "text", "happy", "paused-unknown", paused)
            failed_unknown = self.store.read_receipt(db, "text", "happy", "failed-unknown")
            failed_unknown.update(status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown")
            self.store.write_receipt(db, "text", "happy", "failed-unknown", failed_unknown)
            receipts = list(self.store.receipts(db))
            snapshot = self.admission._snapshot(
                self.rows, receipts, self.admission.settings(), {"fixture-text": {"Plus"}}, self.clock(),
                self.store.runtime(db, "fairness", {}),
                workflow_scheduling.state_snapshot(self.store, db), product_work.state_snapshot(self.store, db), db=db,
            )
        request_ids = {request.ref.request_id for request in snapshot.requests}
        self.assertNotIn("succeeded", request_ids)
        self.assertNotIn("failed-known", request_ids)
        self.assertTrue({"paused-unknown", "failed-unknown", "queued"} <= request_ids)

    def test_capacity_only_snapshot_matches_full_chat_turns(self):
        self.write_accounts(2)
        self.admission.settings = lambda: {
            "chat_account_concurrency": 2,
            "image_account_concurrency": 4,
            "codex_max_concurrency": 4,
        }
        for request_id, account in (("running", "account-0"), ("paused", "account-0"),
                                    ("failed-unknown", "account-1")):
            self.submit(request_id, provider_account_identity=account,
                        provider_binding_id="binding-" + account.rsplit("-", 1)[1])
        with self.store.transaction() as db:
            running = self.store.read_receipt(db, "text", "happy", "running")
            running.update(status="running", _executing=True, _claim_id="live", _claim_until=self.clock() + 30,
                           _submission_started=True, _turn_reserved=True)
            self.store.write_receipt(db, "text", "happy", "running", running)
            paused = self.store.read_receipt(db, "text", "happy", "paused")
            paused.update(status="unknown", _recovery_paused=True, _attempt_finished_at=self.clock())
            self.store.write_receipt(db, "text", "happy", "paused", paused)
            failed = self.store.read_receipt(db, "text", "happy", "failed-unknown")
            failed.update(status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown")
            self.store.write_receipt(db, "text", "happy", "failed-unknown", failed)
        self.terminal_empty_correction_pair()
        with self.store.connect() as db:
            receipts = list(self.store.receipts(db))
            rows, settings = self.admission._rows(), self.admission.settings()
            full = self.admission._snapshot(
                rows, receipts, settings, {"fixture-text": {"Plus"}}, self.clock(),
                self.store.runtime(db, "fairness", {}),
                workflow_scheduling.state_snapshot(self.store, db), product_work.state_snapshot(self.store, db), db=db,
            )
            capacity = self.admission._snapshot(rows, receipts, settings, {}, self.clock(), {}, db=db,
                                                capacity_only=True)
        turns = lambda snapshot: sorted((resource.key, resource.capacity, resource.occupied, resource.next_at)
                                        for resource in snapshot.resources if resource.key.startswith("chat_turn:"))
        self.assertEqual(turns(capacity), turns(full))

    def test_final_guard_capacity_projection_serializes_with_next_claim(self):
        self.write_accounts(2)
        self.admission.settings = lambda: {
            "chat_account_concurrency": 1,
            "image_account_concurrency": 4,
            "codex_max_concurrency": 4,
        }
        self.submit("first", owner="first")
        self.submit("second", owner="second")
        first = self.admission.claim_next()
        entered, release, guard_done = threading.Event(), threading.Event(), threading.Event()
        result, errors = {}, []
        original_snapshot = self.admission._snapshot

        def hold_capacity_snapshot(*args, **kwargs):
            if kwargs.get("capacity_only"):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("test did not release final guard")
            return original_snapshot(*args, **kwargs)

        with patch.object(self.admission, "_snapshot", side_effect=hold_capacity_snapshot):
            guard = threading.Thread(target=lambda: (first.before_send(), guard_done.set()))
            guard.start()
            self.assertTrue(entered.wait(2))

            def claim():
                try:
                    result["context"] = self.admission.claim_next()
                except BaseException as exc:
                    errors.append(exc)

            claimer = threading.Thread(target=claim)
            claimer.start()
            time.sleep(.05)
            self.assertTrue(claimer.is_alive())
            release.set()
            guard.join(2)
            claimer.join(2)
        self.assertTrue(guard_done.is_set())
        self.assertEqual(errors, [])
        self.assertEqual(result["context"].request_id, "second")

    def test_final_occupancy_scan_yields_account_lock_and_rechecks_edits_before_intent(self):
        self.submit("slow-send-scan")
        claim = self.admission.claim_next()
        scanned, resume = threading.Event(), threading.Event()
        original = self.admission._snapshot

        def hold(*args, **kwargs):
            view = original(*args, **kwargs)
            if kwargs.get("capacity_only"):
                scanned.set()
                if not resume.wait(4):
                    raise TimeoutError("test did not release occupancy scan")
            return view

        with patch.object(self.admission, "_snapshot", side_effect=hold), ThreadPoolExecutor(2) as executor:
            sending = executor.submit(claim.before_send_with_marker)
            try:
                self.assertTrue(scanned.wait(2))
                edit = executor.submit(self.accounts.update_account, "fixture-token-0", {"status": "禁用"})
                edit.result(timeout=1)
            finally:
                resume.set()
            with self.assertRaises(AdmissionLost):
                sending.result(timeout=2)
        row = claim.receipt()
        self.assertFalse(row.get("_submission_started"))
        self.assertFalse(row.get("_turn_reserved"))
        self.assertFalse(any(e["stage"] == "send_call_started" for e in row["_execution_timeline"]))
        self.assertEqual(row["waiting"]["reasons"], ["account_authority_busy"])

    def test_final_guard_is_not_mistaken_for_slow_preparation(self):
        self.submit("already-prepared")
        claim = self.admission.claim_next()
        self.submit("not-yet-prepared")
        reached, release = threading.Event(), threading.Event()
        authority = self.admission._read_account_authority

        def waiting():
            if threading.current_thread().name.startswith("prepared-send"):
                reached.set()
                if not release.wait(4):
                    raise TimeoutError("guard did not resume")
            return authority()

        with patch.object(self.admission, "_read_account_authority", waiting), ThreadPoolExecutor(
                1, thread_name_prefix="prepared-send") as executor:
            sending = executor.submit(claim.before_send_with_marker)
            try:
                self.assertTrue(reached.wait(2))
                self.clock.now += 2
                self.assertIsNone(self.admission.claim_next(), "same turn was already at the send guard")
            finally:
                release.set()
            sending.result(timeout=2)
        self.assertTrue(claim.receipt()["_submission_started"])
        self.assertEqual(self.read("text", "happy", "not-yet-prepared")["status"], "queued")

    def test_slow_planning_snapshot_releases_account_lock_for_capacity_read(self):
        """The expensive planner must not serialize a read-only capacity view."""
        self.submit("slow-planner")
        snapshot_entered, release_snapshot, capacity_done = (threading.Event() for _ in range(3))
        result, errors = {}, []
        original_snapshot = self.admission._snapshot

        def paused_snapshot(*args, **kwargs):
            if threading.current_thread().name == "slow-planning-claimer":
                snapshot_entered.set()
                if not release_snapshot.wait(2):
                    raise TimeoutError("test did not release planner")
            return original_snapshot(*args, **kwargs)

        def claim():
            try:
                result["context"] = self.admission.claim_next()
            except BaseException as exc:
                errors.append(exc)

        def read_capacity():
            try:
                result["capacity"] = self.admission.resource_snapshot()
            except BaseException as exc:
                errors.append(exc)
            finally:
                capacity_done.set()

        with patch.object(self.admission, "_snapshot", side_effect=paused_snapshot):
            claimer = threading.Thread(target=claim, name="slow-planning-claimer")
            claimer.start()
            self.assertTrue(snapshot_entered.wait(2))
            reader = threading.Thread(target=read_capacity)
            reader.start()
            self.assertTrue(capacity_done.wait(.5))
            release_snapshot.set()
            claimer.join(2)
            reader.join(2)
        self.assertFalse(claimer.is_alive())
        self.assertFalse(reader.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result["capacity"]["accounts"][0]["chat_turn"]["capacity"], 1)
        self.assertEqual(result["context"].request_id, "slow-planner")

    def test_account_drift_during_planning_leaves_no_claim_or_affinity(self):
        """A changed full account snapshot cancels rather than replans in place."""
        self.submit("drifted-planner")
        snapshot_entered, release_snapshot = threading.Event(), threading.Event()
        result, errors = {}, []
        original_snapshot = self.admission._snapshot

        def paused_snapshot(*args, **kwargs):
            snapshot_entered.set()
            if not release_snapshot.wait(2):
                raise TimeoutError("test did not release planner")
            return original_snapshot(*args, **kwargs)

        def claim():
            try:
                result["context"] = self.admission.claim_next()
            except BaseException as exc:
                errors.append(exc)

        with patch.object(self.admission, "_snapshot", side_effect=paused_snapshot):
            worker = threading.Thread(target=claim)
            worker.start()
            self.assertTrue(snapshot_entered.wait(2))
            self.accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
            release_snapshot.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertIsNone(result["context"])
        receipt = self.read("text", "happy", "drifted-planner")
        self.assertEqual(receipt["status"], "queued")
        self.assertIsNone(receipt.get("_claim_id"))
        self.assertFalse(receipt.get("_turn_reserved"))
        self.assertFalse(receipt.get("_executing"))
        self.assertIsNone(receipt.get("provider_binding_id"))
        with self.store.connect() as db:
            self.assertEqual(self.store.runtime(db, "fairness", {}), {})

    def test_account_created_timestamp_refresh_does_not_cancel_claim(self):
        self.submit("timestamp-refresh")
        original_snapshot = self.admission._snapshot

        def refreshed_snapshot(*args, **kwargs):
            result = original_snapshot(*args, **kwargs)
            self.accounts.update_account("fixture-token-0", {"created_at": "2020-01-01 00:00:00"}, quiet=True)
            return result

        with patch.object(self.admission, "_snapshot", side_effect=refreshed_snapshot):
            self.assertEqual(self.admission.claim_next().request_id, "timestamp-refresh")

    def test_final_account_guard_covers_claim_transaction_commit(self):
        self.submit("commit-guard")
        original_transaction = self.store.transaction
        observed = []

        @contextmanager
        def checked_transaction(**kwargs):
            with original_transaction(**kwargs) as db:
                yield db
                observed.append(self.accounts._lock._is_owned())

        with patch.object(self.store, "transaction", side_effect=checked_transaction):
            self.assertEqual(self.admission.claim_next().request_id, "commit-guard")
        self.assertEqual(observed, [True])

    def test_restart_loads_actual_multimodal_input_and_claims_once(self):
        self.submit("original", messages=[{"role": "user", "content": [(b"original image", "image.png", "image/png")]}])
        _, _, restarted = build(self.root, self.clock)
        restarted.register("text", self.admission.handlers["text"])
        context = restarted.claim_next()
        restarted.execute(context)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][2]["messages"][0]["content"][0][0], b"original image")
        self.assertIsNone(self.admission.claim_next())
        receipt = self.text.read("happy", "original")
        self.assertNotIn("_input_ref", receipt)
        self.assertNotIn(b"original image", self.store.path.read_bytes())
        self.assertEqual(self.store.input_dir.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(p.stat().st_mode & 0o777 == 0o600 for p in self.store.input_dir.iterdir()))

    def _submit_listing_edit(self):
        self.images.submit_edit({"id": "happy", "role": "admin", "_trusted_source": "internal:listing"},
                                client_task_id="prepared", prompt="one reference", model="gpt-image-2",
                                size=None, images=[(b"original", "ref.jpg", "image/jpeg")],
                                client_conversation_id="prepared-session", retain_conversation=True,
                                provider_binding_id="binding-0", provider_account_identity="account-0")

    def test_requeued_listing_edit_starts_its_budget_at_the_new_active_attempt(self):
        from types import SimpleNamespace
        from services.protocol.conversation import _active_poll_timeout
        from services.image_task_service import IMAGE_ACTIVE_BUDGET_SECONDS
        self._submit_listing_edit()
        with self.store.transaction() as db:
            row = self.store.read_receipt(db, "image", "happy", "prepared")
            row.update(_submission_started=False, upstream_submission_started=False, upstream_outcome="not_submitted",
                       active_attempt_started_at=10, active_attempt_deadline_at=310, started_ts=10,
                       _execution_timeline=[{"stage": "execution_claimed", "at": 10}])
            self.store.write_receipt(db, "image", "happy", "prepared", row)
        observations = []

        def edit(payload):
            progress = payload["progress_callback"]
            prior = progress.active_deadline_at
            deadline = progress.start_active_attempt()
            timeout = _active_poll_timeout(SimpleNamespace(progress_callback=progress), 25)
            current_request.get().before_send()
            observations.append((prior, deadline, timeout))
            return {"data": [{"url": "https://example.invalid/image"}],
                    "_provider_binding_id": "binding-0", "_provider_account_identity": "account-0",
                    "_conversation_id": "edit-chat", "_parent_message_id": "edit-message"}

        self.images.edit_handler = edit
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        context = self.admission.claim_next()
        self.admission.execute(context)
        saved = context.receipt()
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0], (None, saved["active_attempt_started_at"] + IMAGE_ACTIVE_BUDGET_SECONDS, 25))
        self.assertEqual(saved["status"], "success")
        self.assertIsNone(self.admission.claim_next())

    def test_expired_unsent_image_claim_discards_only_the_stale_attempt_clock(self):
        self._submit_listing_edit()
        original = self.admission.claim_next()
        self.assertEqual(original.kind, "image")
        now = self.clock.now
        self.admission.update_claim(original, active_attempt_started_at=now,
                                    active_attempt_deadline_at=now + 300, started_ts=now,
                                    upstream_submission_started=False, upstream_outcome="not_submitted")
        before = self.read("image", "happy", "prepared")
        self.clock.now += 330
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, original.request_id)
        self.assertNotEqual(next_context.claim, original.claim)
        after = self.read("image", "happy", "prepared")
        for field in ("active_attempt_started_at", "active_attempt_deadline_at", "started_ts"):
            self.assertIsNone(after.get(field), field)
        for field in ("_input_ref", "client_conversation_id", "provider_account_identity",
                      "provider_binding_id", "request_message_id", "request_hash"):
            self.assertEqual(after.get(field), before.get(field), field)
        with self.assertRaises(AdmissionLost):
            original.before_send()
        self.admission.update_claim(next_context, active_attempt_started_at=self.clock.now,
                                    active_attempt_deadline_at=self.clock.now + 300, started_ts=self.clock.now)
        next_context.before_send()
        self.clock.now += 330
        self.assertIsNone(self.admission.claim_next())
        submitted = self.read("image", "happy", "prepared")
        self.assertTrue(submitted["_submission_started"])
        self.assertEqual(submitted["active_attempt_deadline_at"], now + 630)
        self.assertEqual(submitted["active_attempt_started_at"], now + 330)

    def test_expired_unsent_claim_is_fenced_and_sent_claim_is_unknown(self):
        self.submit("original")
        old = self.admission.claim_next()
        self.clock.now += 31
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, old.request_id)
        self.assertNotEqual(next_context.claim, old.claim)
        with self.assertRaises(AdmissionLost):
            old.before_send()
        next_context.before_send()
        self.clock.now += 31
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "original")["status"], "unknown")
        self.write_accounts(2)
        self.assertIsNone(self.admission.claim_next())

    def test_catalog_prefilter_retains_live_text_but_planner_keeps_saved_image_data(self):
        expected_models = set()
        for status in ("queued", "running", "not_started"):
            self.submit("catalog-" + status)
            with self.store.transaction() as db:
                receipt = self.store.read_receipt(db, "text", "happy", "catalog-" + status)
                receipt.update(status=status, model="catalog-" + status)
                self.store.write_receipt(db, "text", "happy", "catalog-" + status, receipt)
            expected_models.add("catalog-" + status)
        self.image("saved-catalog-image")
        data = [{"b64_json": "saved-source-preserved" * 1000}]
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "image", "happy", "saved-catalog-image")
            receipt.update(status="success", data=data, upstream_unfinished=False)
            self.store.write_receipt(db, "image", "happy", "saved-catalog-image", receipt)
        catalog_calls, reads = [], []
        self.admission.model_types = lambda model: catalog_calls.append(model) or {"Plus"}
        original = self.store.claim_receipts
        def observed(db, **kwargs):
            rows = list(original(db, **kwargs))
            reads.append((kwargs, rows))
            return iter(rows)
        with patch.object(self.store, "claim_receipts", side_effect=observed):
            self.admission.claim_next()
        with self.store.connect() as db, \
             patch.object(self.store, "read_receipt", wraps=self.store.read_receipt) as canonical_reads:
            saved = next(receipt for kind, owner, request_id, receipt in self.store.claim_receipts(db)
                         if (kind, owner, request_id) == ("image", "happy", "saved-catalog-image"))
            self.assertIsInstance(saved, ReceiptProjection)
            self.assertIn("data", saved)
            self.assertNotIn(("image", "happy", "saved-catalog-image"),
                             [call.args[-3:] for call in canonical_reads.call_args_list])
            self.assertEqual(saved["data"], data)
            self.assertIn(("image", "happy", "saved-catalog-image"),
                          [call.args[-3:] for call in canonical_reads.call_args_list])
        self.assertTrue(expected_models <= set(catalog_calls))
        filtered = [rows for args, rows in reads if args.get("statuses") == ("queued", "running", "not_started")]
        self.assertEqual(len(filtered), 1)
        self.assertNotIn("saved-catalog-image", [rid for _, _, rid, _ in filtered[0]])
        self.assertEqual(self.read("image", "happy", "saved-catalog-image")["data"], data)

    def test_claim_projection_upgrades_coalesced_keys_without_retyping_originals(self):
        from services import task_store as storage

        # Reopen the immediately preceding schema, including the two kinds
        # of successor key present in the text index only.
        with self.store.transaction() as db:
            for i, key in enumerate((None, 17, "17", True, "1", "会话", "", 2.5, ["17"], {"id": 17})):
                row = {"status": "unknown", "owner_id": "owner", "id": str(i),
                       "conversation_id": key, "_supersedes_request_id": key,
                       "_codex_fallback_of": key, "data": [{"b64_json": "x" * 8192}]}
                encoded = json.dumps(row)
                db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("owner", str(i), "hash", encoded))
                db.execute("INSERT INTO image_requests VALUES(?,?)", ("owner:" + str(i), encoded))
            tables = ("requests", "image_requests")
            before = {table: list(db.execute(f"SELECT * FROM {table} ORDER BY rowid")) for table in tables}
            for table in tables:
                index = f"{table}_claim_receipt_projection"
                sql = db.execute("SELECT sql FROM sqlite_master WHERE name=?", (index,)).fetchone()[0]
                for current, key in ((storage._CLAIM_STATUS, "status"), (storage._CONVERSATION, "conversation_id"),
                                     (storage._SUCCESSOR_PARENT, "_supersedes_request_id"),
                                     (storage._SUCCESSOR_FALLBACK, "_codex_fallback_of")):
                    sql = sql.replace(current, f"coalesce(json_extract(receipt,'$.{key}'),NULL)")
                db.execute(f"DROP INDEX {index}")
                db.execute(sql)

        updated = TaskStore(self.store.path)
        with updated.connect() as db:
            for table in tables:
                self.assertEqual(list(db.execute(f"SELECT * FROM {table} ORDER BY rowid")), before[table])
            rows = updated.conversation_receipts(db, [{"conversation_id": "17"}])
            self.assertEqual([(k, i) for k, _, i, _ in rows], [("text", "2"), ("image", "2")])
            links = updated.text_successor_links(db)
            self.assertEqual(links[("owner", "17")], {"2"})
            self.assertEqual(links[("owner", "1")], {"4"})
            self.assertEqual(links[("owner", "会话")], {"5"})
            self.assertFalse(any(not isinstance(key[1], str) for key in links))
            self.assertEqual(list(db.execute("PRAGMA integrity_check")), [("ok",)])

    def test_claim_projection_upgrades_legacy_indexes_without_changing_receipts(self):
        from services import task_store as storage

        legacy_metadata = "json_remove(receipt,'$.content','$.data')"
        with self.store.transaction() as db:
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", (
                "owner", "text", "original-hash", json.dumps({
                    "status": "unknown", "content": "saved text" * 1000,
                    "_recovery_paused": True, "nested": {"null": None, "empty": []}})))
            db.execute("INSERT INTO image_requests VALUES(?,?)", (
                "owner:image", json.dumps({"owner_id": "owner", "id": "image", "status": "success",
                                          "data": [{"b64_json": "saved image" * 1000}]})))
            before = {table: list(db.execute(f"SELECT * FROM {table}"))
                      for table in ("requests", "image_requests")}
            for table, identity in (("requests", "owner,id"), ("image_requests", "task_key")):
                index = f"{table}_claim_receipt_projection"
                db.execute(f"DROP INDEX {index}")
                db.execute(f"CREATE INDEX {index} ON {table}"
                           f"({storage._CLAIM_STATUS},{identity},{legacy_metadata},"
                           f"{storage._CONTENT_TYPE},{storage._DATA_TYPE})")

        # Failing the second rebuild must roll back the first one as well.
        interrupted = TaskStore(self.store.path)
        connection = interrupted._connect()
        connection.set_authorizer(lambda action, name, *_:
            storage.sqlite3.SQLITE_DENY if action == storage.sqlite3.SQLITE_CREATE_INDEX
            and name == "image_requests_claim_receipt_projection" else storage.sqlite3.SQLITE_OK)
        with patch.object(interrupted, "_connect", return_value=connection), \
             self.assertRaises(storage.sqlite3.DatabaseError):
            interrupted.initialize()
        with self.store.connect() as db:
            for table in before:
                self.assertEqual(list(db.execute(f"SELECT * FROM {table}")), before[table])
                definition = db.execute("SELECT sql FROM sqlite_master WHERE name=?",
                                        (f"{table}_claim_receipt_projection",)).fetchone()[0]
                self.assertNotIn("CAST(", definition)

        upgraded = TaskStore(self.store.path)
        with upgraded.connect() as db:
            for table in before:
                self.assertEqual(list(db.execute(f"SELECT * FROM {table}")), before[table])
                definition = db.execute("SELECT sql FROM sqlite_master WHERE name=?",
                                        (f"{table}_claim_receipt_projection",)).fetchone()[0]
                self.assertIn(storage._CLAIM_METADATA, definition)
            for kind, owner, request_id, projected in upgraded.claim_receipts(db):
                self.assertEqual(dict(projected), upgraded.read_receipt(db, kind, owner, request_id))

        # Another process/startup must reuse the migrated index, not rebuild it.
        statements = []
        reopened = TaskStore(self.store.path)
        connect = reopened._connect
        def traced_connect(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(statements.append)
            return db
        with patch.object(reopened, "_connect", side_effect=traced_connect):
            reopened.initialize()
        self.assertFalse(any(sql.startswith(("DROP INDEX", "CREATE INDEX requests_claim_receipt_projection",
                                             "CREATE INDEX image_requests_claim_receipt_projection"))
                             for sql in statements))

    def test_claim_receipts_keeps_legacy_rowid_order_without_sql_temp_sort(self):
        """The covering compact scans retain historical text-then-image order using scalar rowid sorting."""
        from services import task_store as storage

        with self.store.transaction() as db:
            db.execute("INSERT INTO requests(owner,id,request_hash,receipt) VALUES(?,?,?,?)", (
                "text-null", "text-first", "hash-text-first",
                json.dumps({"request_id": "text-first", "status": None, "marker": "null-status"}),
            ))
            db.execute("INSERT INTO requests(owner,id,request_hash,receipt) VALUES(?,?,?,?)", (
                "text-missing", "text-second", "hash-text-second",
                json.dumps({"request_id": "text-second", "marker": "missing-status"}),
            ))
            db.execute("INSERT INTO requests(owner,id,request_hash,receipt) VALUES(?,?,?,?)", (
                "text-queued", "text-third", "hash-text-third",
                json.dumps({"request_id": "text-third", "status": "queued", "marker": "queued-status"}),
            ))
            db.execute("INSERT INTO image_requests(task_key,receipt) VALUES(?,?)", (
                "image-success:image-first",
                json.dumps({"id": "image-first", "owner_id": "image-success", "status": "success"}),
            ))
            db.execute("INSERT INTO image_requests(task_key,receipt) VALUES(?,?)", (
                "image-missing:image-second",
                json.dumps({"id": "image-second", "owner_id": "image-missing", "marker": "missing-status"}),
            ))

            rows = self.store.claim_receipts(db)
            self.assertEqual([(kind, owner, request_id) for kind, owner, request_id, _ in rows], [
                ("text", "text-null", "text-first"),
                ("text", "text-missing", "text-second"),
                ("text", "text-queued", "text-third"),
                ("image", "image-success", "image-first"),
                ("image", "image-missing", "image-second"),
            ])
            mapped = {(kind, owner, request_id): receipt for kind, owner, request_id, receipt in rows}
            self.assertIn("status", mapped[("text", "text-null", "text-first")])
            self.assertIsNone(mapped[("text", "text-null", "text-first")]["status"])
            self.assertNotIn("status", mapped[("text", "text-missing", "text-second")])
            self.assertNotIn("status", mapped[("image", "image-missing", "image-second")])
            self.assertEqual(self.store.claim_receipts(db, statuses=[]), [])
            self.assertEqual([(kind, owner, request_id) for kind, owner, request_id, _ in
                              self.store.claim_receipts(db, statuses=("queued",))],
                             [("text", "text-queued", "text-third")])

            def assert_index_only_without_sort(query, index):
                # Older SQLite versions omit "COVERING" for expression indexes
                # even when the VM never reads the table. Check the actual
                # column cursors instead of that version-dependent label.
                root = db.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (index,)).fetchone()[0]
                program = list(db.execute("EXPLAIN " + query))
                index_cursors = {op[2] for op in program if op[1] == "OpenRead" and op[3] == root}
                self.assertTrue(index_cursors, program)
                reads = [op for op in program if op[1] in {"Column", "RowData", "VColumn"}]
                self.assertTrue(reads, program)
                self.assertTrue(all(op[2] in index_cursors for op in reads), program)
                self.assertFalse(any(op[1] in {"SorterOpen", "SorterInsert", "SorterSort", "Sort"}
                                     for op in program), program)
                plan = [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + query)]
                self.assertFalse(any("TEMP B-TREE" in detail for detail in plan), plan)

            for table, columns in (("requests", f"rowid,owner,id,{storage._CLAIM_METADATA},{storage._CONTENT_TYPE},{storage._DATA_TYPE}"),
                                   ("image_requests", f"rowid,task_key,{storage._CLAIM_METADATA},{storage._CONTENT_TYPE},{storage._DATA_TYPE}")):
                index = f"{table}_claim_receipt_projection"
                query = f"SELECT {columns} FROM {table} INDEXED BY {index}"
                assert_index_only_without_sort(query, index)
                assert_index_only_without_sort(query + f" WHERE {storage._CLAIM_STATUS} IN ('queued')", index)
                # Both regressions must still fail: consulting the canonical
                # large receipt, and restoring SQL sorting of compact JSON.
                with self.assertRaises(AssertionError):
                    assert_index_only_without_sort(query.replace("SELECT ", "SELECT receipt, ", 1), index)
                with self.assertRaises(AssertionError):
                    assert_index_only_without_sort(query + " ORDER BY rowid", index)

    def test_unknown_originals_do_not_probe_catalog_but_keep_order_fence(self):
        from services.pool_admission import unfinished
        catalog_calls = []
        self.admission.model_types = lambda model: catalog_calls.append(model) or {"Plus"}
        for name, values in [
            ("unknown", {"status": "unknown"}),
            ("failed-unknown", {"status": "failed", "error_code": "RESULT_UNRECOVERABLE",
                                "upstream_outcome": "unknown"}),
            ("completed-original", {"status": "failed", "error_code": "RESULT_UNRECOVERABLE",
                                    "upstream_outcome": "unknown", "_attempt_finished_at": 999,
                                    "_completion": {"state": "completed", "selected_id": "saved-child"}}),
        ]:
            self.submit(name, provider_binding_id="binding-0", provider_account_identity="account-0")
            with self.store.transaction() as db:
                receipt = self.store.read_receipt(db, "text", "happy", name)
                receipt.update(values)
                self.store.write_receipt(db, "text", "happy", name, receipt)
            self.assertIsNone(self.admission.claim_next())
            saved = self.read("text", "happy", name)
            self.assertTrue(unfinished("text", saved))
            for key, value in values.items():
                self.assertEqual(saved[key], value)
        self.assertEqual(catalog_calls, [])

    def test_not_started_blocks_its_chain_without_consuming_an_independent_claim(self):
        session = "not-started-chain"
        self.submit("not-started", source="shared", client_conversation_id=session)
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "not-started")
            receipt["status"] = "not_started"
            self.store.write_receipt(db, "text", "happy", "not-started", receipt)
        self.submit("same-chain", source="shared", client_conversation_id=session)
        self.submit("independent", owner="other", source="shared")

        context = self.admission.claim_next()

        self.assertIsNotNone(context)
        self.assertEqual(context.request_id, "independent")
        original = self.read("text", "happy", "not-started")
        self.assertEqual(original["status"], "not_started")
        self.assertFalse(original["_submission_started"])
        self.assertEqual(self.calls, [])
        self.assertIn("earlier_group_request_unfinished",
                      self.read("text", "happy", "same-chain")["waiting"]["reasons"])

    def test_expired_unsent_worker_releases_execution_marker_for_work_pause(self):
        from services.work_lifecycle import WorkLifecycleService
        self.submit("stopped-unsent", _public_session_ref="session-stopped-unsent")
        old = self.admission.claim_next()
        self.clock.now += 31
        with self.store.transaction() as db:
            self.admission._recover_claims(db, list(self.store.receipts(db)), self.clock())
        receipt = self.read("text", "happy", "stopped-unsent")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(receipt["_executing"])
        self.assertIsNone(receipt["_claim_until"])
        with self.assertRaises(AdmissionLost):
            old.before_send()
        lifecycle = WorkLifecycleService(self.text, self.images, clock=self.clock)
        work = lifecycle.update("text", {"id": "happy"}, "stopped-unsent", "paused")
        self.assertEqual(work["state"], "paused")
        self.assertFalse(work["slot_held"])
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.calls, [])

    def test_new_queued_text_still_discovers_models_for_admission(self):
        catalog_calls = []
        self.admission.model_types = lambda model: catalog_calls.append(model) or {"Plus"}
        self.submit("new-work")
        self.assertEqual(self.admission.claim_next().request_id, "new-work")
        self.assertEqual(catalog_calls, ["fixture-text"])

    def test_legacy_fenced_unsent_marker_is_cleared_without_changing_original_input(self):
        self.submit("legacy-unsent")
        with self.store.transaction() as db:
            row = self.store.read_receipt(db, "text", "happy", "legacy-unsent")
            row.update(_executing=True, _claim_id=None, _claim_until=999, _submission_started=False)
            self.store.write_receipt(db, "text", "happy", "legacy-unsent", row)
            self.admission._recover_claims(db, list(self.store.receipts(db)), self.clock())
        saved = self.read("text", "happy", "legacy-unsent")
        self.assertEqual(saved, {**row, "_executing": False, "_claim_until": None})
        self.assertEqual(self.calls, [])

    def test_legacy_marker_cleanup_does_not_change_sent_or_owned_work(self):
        for index, change in enumerate((
                {"status": "unknown"}, {"_claim_id": "live", "_claim_until": 2000},
                {"_submission_started": True}, {"_executing": False})):
            with self.subTest(change=change):
                rid = "preserved-" + str(index)
                self.submit(rid)
                with self.store.transaction() as db:
                    row = self.store.read_receipt(db, "text", "happy", rid)
                    row.update(_executing=True, _claim_id=None, _claim_until=999,
                               _submission_started=False)
                    row.update(change)
                    self.store.write_receipt(db, "text", "happy", rid, row)
                    self.admission._recover_claims(db, [("text", "happy", rid, row.copy())], self.clock())
                self.assertEqual(self.read("text", "happy", rid), row)
        self.assertEqual(self.calls, [])

    def test_expired_captured_image_claim_preserves_real_failure_or_uses_neutral_state(self):
        for prior_code in (None, "RECOVERY_TIMED_OUT"):
            with self.subTest(prior_code=prior_code):
                rid = "captured-" + str(prior_code)
                self.image(rid)
                context = self.admission.claim_next()
                context.before_send()
                context.record_stage("send_call_started")
                detail = {"phase": "collect_image_result", "type": "TimeoutError", "at": 1000}
                self.admission.update_claim(context, result_file_ids=["original-file"],
                    recovery_error_code=prior_code, last_recovery_failure=detail)
                self.clock.now += 31
                self.assertIsNone(self.admission.claim_next())
                record = self.read("image", "happy", rid)
                self.assertEqual(record["recovery_error_code"], prior_code or "RECOVERY_RESULT_INCOMPLETE")
                self.assertEqual(record["last_recovery_failure"], detail)
                self.assertEqual(record["recovery_phase"], "download_image_result")
                self.assertEqual(record["result_file_ids"], ["original-file"])
                self.assertFalse(record["upstream_unfinished"])
                self.assertEqual(sum(e["stage"] == "send_call_started" for e in record["_execution_timeline"]), 1)

    def test_account_disabled_between_claim_and_send_is_not_sent(self):
        self.submit("original")
        context = self.admission.claim_next()
        self.rows[0]["managed_disabled"] = True
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        with self.assertRaises(AdmissionLost):
            context.before_send()
        self.assertFalse(self.read("text", "happy", "original")["_submission_started"])

    def test_claim_maintenance_releases_account_lock_before_fresh_disabled_selection(self):
        """Receipt-only maintenance must not block an unrelated capability read.

        The account is disabled while that maintenance is paused.  Claiming must
        acquire the account authority only afterwards, observe the new state,
        and leave the request unsent.  The existing final-guard regression
        above covers a later disable after a successful claim.
        """
        self.submit("maintenance-window")
        entered, release, claimed, capacity_done = (threading.Event() for _ in range(4))
        result, timings = {}, {}
        original_expire = workflow_scheduling.expire_unsent

        def paused_expire(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return original_expire(*args, **kwargs)

        def read_capacity():
            try:
                result["capacity"] = self.admission.observe_product_capacity_limit(timings)
            finally:
                capacity_done.set()

        with patch.object(workflow_scheduling, "expire_unsent", side_effect=paused_expire):
            worker = threading.Thread(target=lambda: (result.setdefault("claim", self.admission.claim_next()),
                                                       claimed.set()))
            worker.start()
            reader = None
            try:
                self.assertTrue(entered.wait(2))

                reader = threading.Thread(target=read_capacity)
                reader.start()
                self.assertTrue(capacity_done.wait(.5))
                self.assertEqual(result["capacity"], 1)

                self.accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
            finally:
                release.set()
                worker.join(2)
                if reader is not None:
                    reader.join(2)

        self.assertTrue(claimed.is_set())
        self.assertIsNone(result["claim"])
        receipt = self.read("text", "happy", "maintenance-window")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(receipt["_submission_started"])

    def test_two_worker_processes_compete_for_one_original_slot(self):
        self.submit("one")
        self.submit("two", owner="wb")
        mp = multiprocessing.get_context("spawn")
        ready, results, start = mp.Queue(), mp.Queue(), mp.Event()
        children = [mp.Process(target=claim_worker, args=(str(self.root), ready, start, results)) for _ in range(2)]
        for child in children:
            child.start()
        for _ in children:
            self.assertTrue(ready.get(timeout=15))
        start.set()
        claimed = [results.get(timeout=15) for _ in children]
        for child in children:
            child.join(timeout=10)
            self.assertEqual(child.exitcode, 0)
        self.assertEqual(sum(value is not None for value in claimed), 1)

    def test_two_workers_compete_for_only_the_named_extra_chat_claim(self):
        from services.config import ConfigStore
        (self.root / "config.json").write_text(json.dumps({"auth-key": "fixture-admin"}))
        config = ConfigStore(self.root / "config.json")
        self.submit("active", provider_account_identity="account-0", provider_binding_id="binding-0")
        active = self.admission.claim_next()
        active.before_send()
        self.submit("other", owner="happy", provider_account_identity="account-0", provider_binding_id="binding-0")
        self.submit("chosen", owner="wb", provider_account_identity="account-0", provider_binding_id="binding-0")
        config.update_temporary_chat_second_slot(0, {
            "account_identity": "account-0", "request_id": "chosen", "expires_at": 1100})
        mp = multiprocessing.get_context("spawn")
        ready, results, start = mp.Queue(), mp.Queue(), mp.Event()
        children = [mp.Process(target=scoped_claim_worker,
                               args=(str(self.root), ready, start, results)) for _ in range(2)]
        for child in children:
            child.start()
        for _ in children:
            self.assertTrue(ready.get(timeout=15))
        start.set()
        claimed = [results.get(timeout=15) for _ in children]
        for child in children:
            child.join(timeout=10)
            self.assertEqual(child.exitcode, 0)
        self.assertEqual([value[0] for value in claimed if value is not None], ["chosen"])
        self.assertEqual(self.read("text", "happy", "other")["status"], "queued")

    def test_stopped_scoped_slot_cannot_claim_or_send_original(self):
        from services.config import ConfigStore
        (self.root / "config.json").write_text(json.dumps({"auth-key": "fixture-admin"}))
        config = ConfigStore(self.root / "config.json")
        self.admission.settings = config.resource_settings
        self.submit("active", provider_account_identity="account-0", provider_binding_id="binding-0")
        self.admission.claim_next().before_send()
        self.submit("chosen", owner="wb", provider_account_identity="account-0", provider_binding_id="binding-0")
        config.update_temporary_chat_second_slot(0, {
            "account_identity": "account-0", "request_id": "chosen", "expires_at": 1100})
        config.update_temporary_chat_second_slot(1, None)
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "wb", "chosen")["status"], "queued")

        config.update_temporary_chat_second_slot(2, {
            "account_identity": "account-0", "request_id": "chosen", "expires_at": 1100})
        chosen = self.admission.claim_next()
        self.assertEqual(chosen.request_id, "chosen")
        config.update_temporary_chat_second_slot(3, None)
        with self.assertRaises(AdmissionLost):
            chosen.before_send()
        self.assertFalse(self.read("text", "wb", "chosen")["_submission_started"])
        self.admission.execute(chosen)
        self.assertEqual(self.read("text", "wb", "chosen")["status"], "queued")
        self.assertEqual(self.calls, [])

    def test_stop_interleaved_with_scoped_claim_cannot_send_after_stop(self):
        from services.config import ConfigStore
        (self.root / "config.json").write_text(json.dumps({"auth-key": "fixture-admin"}))
        config = ConfigStore(self.root / "config.json")
        self.admission.settings = config.resource_settings
        self.submit("active", provider_account_identity="account-0", provider_binding_id="binding-0")
        self.admission.claim_next().before_send()
        self.submit("chosen", owner="wb", provider_account_identity="account-0", provider_binding_id="binding-0")
        config.update_temporary_chat_second_slot(0, {
            "account_identity": "account-0", "request_id": "chosen", "expires_at": 1100})

        snapshot_ready, release_claim = threading.Event(), threading.Event()
        original_snapshot = self.admission._snapshot
        def paused_snapshot(*args, **kwargs):
            result = original_snapshot(*args, **kwargs)
            snapshot_ready.set()
            if not release_claim.wait(5):
                raise AssertionError("claim was not released")
            return result
        self.admission._snapshot = paused_snapshot
        claim_result, stop_result = {}, {}
        def claim():
            try:
                claim_result["context"] = self.admission.claim_next()
            except Exception as error:
                claim_result["error"] = error
        def stop():
            try:
                stop_result["settings"] = config.update_temporary_chat_second_slot(1, None)
            except Exception as error:
                stop_result["error"] = error
        claimant = threading.Thread(target=claim)
        stopper = threading.Thread(target=stop)
        claimant.start()
        try:
            self.assertTrue(snapshot_ready.wait(5))
            stopper.start()
        finally:
            release_claim.set()
        claimant.join(10)
        stopper.join(10)
        self.assertFalse(claimant.is_alive())
        self.assertFalse(stopper.is_alive())
        self.assertNotIn("error", claim_result)
        self.assertNotIn("error", stop_result)
        self.assertEqual(stop_result["settings"]["revision"], 2)
        chosen = claim_result["context"]
        self.assertEqual(chosen.request_id, "chosen")
        with self.assertRaises(AdmissionLost):
            chosen.before_send()
        receipt = self.read("text", "wb", "chosen")
        self.assertFalse(receipt["_submission_started"])
        self.assertNotIn("send_guard_passed", [item["stage"] for item in receipt["_execution_timeline"]])

    def test_scoped_claim_expired_before_send_does_not_submit(self):
        from services.config import ConfigStore
        (self.root / "config.json").write_text(json.dumps({"auth-key": "fixture-admin"}))
        config = ConfigStore(self.root / "config.json")
        self.admission.settings = config.resource_settings
        self.submit("active", provider_account_identity="account-0", provider_binding_id="binding-0")
        self.admission.claim_next().before_send()
        self.submit("chosen", owner="wb", provider_account_identity="account-0", provider_binding_id="binding-0")
        config.update_temporary_chat_second_slot(0, {
            "account_identity": "account-0", "request_id": "chosen", "expires_at": 1001})
        chosen = self.admission.claim_next()
        self.assertEqual(chosen.request_id, "chosen")
        self.clock.now = 1002
        with self.assertRaises(AdmissionLost):
            chosen.before_send()
        self.assertFalse(self.read("text", "wb", "chosen")["_submission_started"])

    def test_duplicate_upstream_account_does_not_double_turn_capacity(self):
        self.write_accounts(2)
        self.rows[1]["account_id"] = self.rows[0]["account_id"]
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.submit("one")
        self.submit("two", owner="wb")
        self.assertIsNotNone(self.admission.claim_next())
        self.assertIsNone(self.admission.claim_next())

    def test_private_input_drift_never_runs(self):
        self.submit("original")
        receipt = self.read("text", "happy", "original")
        path = self.store.input_dir / receipt["_input_ref"]
        path.write_text(path.read_text().replace("private original input", "tampered original input"))
        self.admission.execute(self.admission.claim_next())
        self.assertEqual(self.calls, [])
        self.assertEqual(self.text.read("happy", "original")["error_code"], "TASK_INPUT_UNAVAILABLE")

    def test_verified_terminal_wakes_nineteenth_text_while_first_sender_drains(self):
        self.write_accounts(3)
        admission = self.admission
        admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 2,
                                      "codex_max_concurrency": 4}
        for i in range(19):
            self.submit(f"message-{i}")
        claims = [admission.claim_next() for _ in range(18)]
        for claim in claims:
            claim.before_send()
        first = claims[0]
        first.release_turn()  # Closing an SSE stream alone is not a final answer.
        self.assertIsNone(admission.claim_next())
        self.assertEqual(admission.resource_snapshot()["chat_turn"]["inflight"], 18)

        sent, finished = [], threading.Event()
        execute = admission.execute

        def run(body, on_cursor):
            current = current_request.get()
            current.before_send()
            sent.append((current.request_id, admission.resource_snapshot()))
            return {"content": "done"}

        def tracked(context):
            try:
                execute(context)
            finally:
                finished.set()

        self.text.runner = run
        admission.execute = tracked
        waiting, wait = threading.Event(), admission._event.wait

        def wait_for_wake(timeout):
            waiting.set()
            return wait(10)  # Do not let the one-second fallback satisfy the test.

        admission._event.wait = wait_for_wake
        admission.start()
        try:
            self.assertTrue(waiting.wait(2))
            first.terminal(True)
            first.terminal(True)  # Duplicate notification is not additional capacity.
            self.assertTrue(finished.wait(2), "the released Chat turn must admit the 19th request")
        finally:
            admission.stop()
            if admission._recovery_thread is not None:
                admission._recovery_thread.join(2)
            admission._event.wait = wait
        self.assertEqual([name for name, _ in sent], ["message-18"])
        snapshot = sent[0][1]
        self.assertEqual([a["chat_turn"]["occupied"] for a in snapshot["accounts"]], [6, 6, 6])
        self.assertEqual(snapshot["image"]["slots_total"], 6)
        self.assertEqual(snapshot["execution"]["chat_workers_active"], 19)
        self.assertEqual(snapshot["execution"]["chat_workers_limit"], 19)
        self.assertTrue(first.receipt()["_executing"])
        self.assertEqual(self.read("text", "happy", "message-18")["status"], "succeeded")
        self.assertIsNone(admission.claim_next())

    def test_terminal_text_cleanup_is_bounded_and_keeps_input_and_explicit_worker_limits(self):
        admission = self.admission
        for name in ("old", "next", "last"):
            self.submit(name)
        first = admission.claim_next()
        first.before_send()
        first.terminal(False)
        self.assertIsNone(admission.claim_next())
        admission.update_claim(first, _upstream_terminal=True)  # Still reserved.
        self.assertIsNone(admission.claim_next())
        admission.update_claim(first, _turn_reserved=False, _submission_started=False)
        self.assertIsNone(admission.claim_next())  # No sent turn to retire.
        admission.update_claim(first, _submission_started=True)
        first.terminal(True)
        with patch.object(admission, "text_workers", 1):
            self.assertIsNone(admission.claim_next())
        with patch.object(admission, "MAX_ACTIVE_INPUT_BYTES", first.receipt()["_input_bytes"]):
            self.assertIsNone(admission.claim_next())
        second = admission.claim_next()
        self.assertIsNotNone(second)
        self.assertEqual(second.request_id, "next")
        second.before_send()
        self.assertIsNone(admission.claim_next())
        second.terminal(True)
        snapshot = admission.resource_snapshot()
        self.assertEqual(snapshot["chat_turn"]["inflight"], 0)
        self.assertEqual(snapshot["execution"]["chat_workers_active"], 2)
        self.assertEqual(snapshot["execution"]["chat_workers_limit"], 2)
        self.assertIsNone(admission.claim_next(), "slow local cleanup cannot grow without bound")
        admission.update_claim(first, status="succeeded", _executing=False)
        self.assertEqual(admission.claim_next().request_id, "last")

    def test_workers_scale_with_usable_physical_accounts_beyond_four(self):
        self.write_accounts(3)
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 4, "codex_max_concurrency": 4}
        for i in range(7):
            self.submit("many-" + str(i))
        claims = [self.admission.claim_next() for _ in range(6)]
        self.assertTrue(all(claims))
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.admission.resource_snapshot()["execution"]["chat_workers_limit"], 6)
        self.assertEqual(len({c.receipt()["provider_account_identity"] for c in claims}), 3)
        self.write_accounts(4)
        self.assertEqual(self.admission.claim_next().request_id, "many-6")

    def test_claim_next_uses_compact_terminal_history_without_losing_six_slot_fairness(self):
        """Unrelated saved bodies stay durable but never enter the six-slot planner."""
        self.admission.settings = lambda: {
            "chat_account_concurrency": 6,
            "image_account_concurrency": 4,
            "codex_max_concurrency": 4,
        }
        for index in range(7):
            self.submit("ordinary-" + str(index))
        text_marker = "terminal-text-must-not-cross-claim-decoder"
        image_marker = "terminal-image-must-not-cross-claim-decoder"
        self.submit("saved-text", owner="archived-text")
        self.image("saved-image", owner="archived-image")
        with self.store.transaction() as db:
            text = self.store.read_receipt(db, "text", "archived-text", "saved-text")
            text.update(status="succeeded", upstream_outcome="completed", content=text_marker * 30000)
            self.store.write_receipt(db, "text", "archived-text", "saved-text", text)
            image = self.store.read_receipt(db, "image", "archived-image", "saved-image")
            image.update(status="success", upstream_unfinished=False,
                         data=[{"b64_json": image_marker * 30000}])
            self.store.write_receipt(db, "image", "archived-image", "saved-image", image)

        decode = json.loads
        decoded_payloads = []

        def claim_decode(raw, *args, **kwargs):
            if text_marker in raw or image_marker in raw:
                decoded_payloads.append(raw)
            return decode(raw, *args, **kwargs)

        with patch("services.task_store.json.loads", side_effect=claim_decode):
            claimed = [self.admission.claim_next() for _ in range(6)]
            seventh = self.admission.claim_next()
            self.admission.execute(claimed[0])
            released_slot_claim = self.admission.claim_next()
            no_duplicate_claim = self.admission.claim_next()

        self.assertEqual(decoded_payloads, [])
        self.assertEqual([context.request_id for context in claimed],
                         ["ordinary-" + str(index) for index in range(6)])
        self.assertIsNone(seventh)
        self.assertEqual(self.read("text", "happy", "ordinary-0")["status"], "succeeded")
        self.assertEqual(released_slot_claim.request_id, "ordinary-6")
        self.assertIsNone(no_duplicate_claim)
        self.assertEqual(self.read("text", "happy", "ordinary-6")["status"], "running")
        snapshot = self.admission.resource_snapshot()
        self.assertEqual(snapshot["execution"]["chat_workers_limit"], 6)
        self.assertEqual(snapshot["execution"]["chat_workers_active"], 6)
        self.assertEqual(snapshot["chat_turn"]["inflight"], 0)
        for prepared in [*claimed[1:], released_slot_claim]:
            prepared.before_send()
        snapshot = self.admission.resource_snapshot()
        self.assertEqual([account["chat_turn"]["occupied"] for account in snapshot["accounts"]], [6])
        with self.store.connect() as db:
            claim_view = {(kind, owner, request_id): receipt
                          for kind, owner, request_id, receipt in self.store.claim_receipts(db)}
            self.assertIsInstance(claim_view[("text", "archived-text", "saved-text")], ReceiptProjection)
            self.assertIn("content", claim_view[("text", "archived-text", "saved-text")])
            self.assertIsInstance(claim_view[("image", "archived-image", "saved-image")], ReceiptProjection)
            self.assertIn("data", claim_view[("image", "archived-image", "saved-image")])
            self.assertEqual(claim_view[("text", "archived-text", "saved-text")]["content"], text_marker * 30000)
            self.assertEqual(claim_view[("image", "archived-image", "saved-image")]["data"],
                             [{"b64_json": image_marker * 30000}])
        self.assertEqual(self.read("text", "archived-text", "saved-text")["content"], text_marker * 30000)
        self.assertEqual(self.read("image", "archived-image", "saved-image")["data"],
                         [{"b64_json": image_marker * 30000}])

    def test_claim_next_uses_late_public_predecessor_metadata_without_body_hydration(self):
        """A public successor needs its predecessor cursor, never the saved answer body."""
        session = {
            "client_conversation_id": "late-public-chain",
            "_public_route": "chat",
            "_public_session_ref": "late-public-chain",
        }
        self.submit("late-parent", **session)
        self.submit("late-child", **session, _previous_request_id="late-parent")
        marker = "late-predecessor-body-must-hydrate-for-dependent-child"
        with self.store.transaction() as db:
            parent = self.store.read_receipt(db, "text", "happy", "late-parent")
            parent.update(status="succeeded", upstream_outcome="completed",
                          provider_binding_id="binding-0", provider_account_identity="account-0",
                          conversation_id="late-conversation", parent_message_id="late-final",
                          content=marker * 30000)
            self.store.write_receipt(db, "text", "happy", "late-parent", parent)
        with self.store.connect() as db:
            before = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?",
                                ("happy", "late-parent")).fetchone()[0]

        decode = json.loads
        hydrated = []

        def observe_hydration(raw, *args, **kwargs):
            if marker in raw:
                hydrated.append(raw)
            return decode(raw, *args, **kwargs)

        with patch("services.task_store.json.loads", side_effect=observe_hydration):
            child = self.admission.claim_next()

        self.assertIsNotNone(child)
        self.assertEqual(child.request_id, "late-child")
        self.assertEqual(hydrated, [])
        with self.store.connect() as db:
            after = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?",
                               ("happy", "late-parent")).fetchone()[0]
        self.assertEqual(after, before)
        original = self.read("text", "happy", "late-parent")
        self.assertEqual(original["content"], marker * 30000)
        self.assertEqual(original["parent_message_id"], "late-final")
        claimed = child.receipt()
        self.assertEqual(claimed["provider_account_identity"], "account-0")
        self.assertEqual(claimed["conversation_id"], "late-conversation")
        self.assertEqual(claimed["_submission_parent_message_id"], "late-final")

    def test_lazy_claim_projection_preserves_legacy_linked_image_and_nullable_status_on_write(self):
        """Lazy payloads keep legacy linkage and missing/null status intact when a caller persists an update."""
        image_marker = "legacy-linked-image-result-must-survive-lazy-write"
        text_marker = "null-status-text-result-must-survive-lazy-write"
        self.image("legacy-linked", owner="legacy-owner")
        self.submit("null-status", owner="null-owner")
        with self.store.transaction() as db:
            legacy = self.store.read_receipt(db, "image", "legacy-owner", "legacy-linked")
            legacy.pop("status")
            legacy.update(
                upstream_unfinished=False,
                _product_work_key="product_work:legacy-linked",
                _product_work={"product_ref": "legacy-product", "step_ref": "main-image"},
                _image_thread={"protocol": "image-thread-v1", "previous_task_id": "earlier-image"},
                data=[{"b64_json": image_marker * 30000}],
            )
            self.store.write_receipt(db, "image", "legacy-owner", "legacy-linked", legacy)
            nullable = self.store.read_receipt(db, "text", "null-owner", "null-status")
            nullable.update(status=None, content=text_marker * 30000)
            self.store.write_receipt(db, "text", "null-owner", "null-status", nullable)

        with self.store.transaction() as db:
            rows = {(kind, owner, request_id): receipt
                    for kind, owner, request_id, receipt in self.store.claim_receipts(db)}
            legacy = rows[("image", "legacy-owner", "legacy-linked")]
            nullable = rows[("text", "null-owner", "null-status")]
            self.assertIsInstance(legacy, ReceiptProjection)
            self.assertNotIn("status", legacy)
            self.assertIn("data", legacy)
            self.assertEqual(legacy["_product_work_key"], "product_work:legacy-linked")
            self.assertEqual(legacy["_image_thread"]["previous_task_id"], "earlier-image")
            # Nested compact scheduling state is already mutable. Hydrating an
            # omitted result for a normal comparison must not replace it with
            # the stale canonical nested object.
            legacy["_image_thread"]["previous_task_id"] = "mutated-before-hydration"
            self.assertNotEqual(legacy["data"], [{"b64_json": "different"}])
            self.assertIn("status", nullable)
            self.assertIsNone(nullable["status"])
            self.assertIn("content", nullable)
            legacy["waiting"] = {"reasons": ["legacy-observation"]}
            nullable["waiting"] = {"reasons": ["null-status-observation"]}
            self.store.write_receipt(db, "image", "legacy-owner", "legacy-linked", legacy)
            self.store.write_receipt(db, "text", "null-owner", "null-status", nullable)

        legacy = self.read("image", "legacy-owner", "legacy-linked")
        self.assertNotIn("status", legacy)
        self.assertEqual(legacy["data"], [{"b64_json": image_marker * 30000}])
        self.assertEqual(legacy["_product_work_key"], "product_work:legacy-linked")
        self.assertEqual(legacy["_image_thread"]["previous_task_id"], "mutated-before-hydration")
        self.assertEqual(legacy["waiting"], {"reasons": ["legacy-observation"]})
        nullable = self.read("text", "null-owner", "null-status")
        self.assertIn("status", nullable)
        self.assertIsNone(nullable["status"])
        self.assertEqual(nullable["content"], text_marker * 30000)
        self.assertEqual(nullable["waiting"], {"reasons": ["null-status-observation"]})

    def test_generated_image_save_releases_image_capacity_but_preserves_receipt_and_memory(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        self.image("saving")
        first = self.admission.claim_next()
        first.before_send()
        self.image("next")
        self.assertIsNone(self.admission.claim_next())
        self.admission.update_claim(first, upstream_unfinished=False, result_file_ids=["original-file"], request_message_id="original-message")
        before = first.receipt()
        snapshot = self.admission.resource_snapshot()
        self.assertEqual(snapshot["image"]["inflight"], 0)
        self.assertEqual(snapshot["queue"]["saving_images"], 1)
        self.assertGreater(snapshot["execution"]["active_input_bytes"], 0)
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, "next")
        next_context.before_send()
        for context in (first, next_context):
            event = next(e for e in context.receipt()["_execution_timeline"] if e["stage"] == "send_guard_passed")
            self.assertEqual(event["image_capacity_at_send"], 1)
            self.assertEqual(event["image_occupied_at_send_including_current"], 1)
            self.assertNotIn("original-file", json.dumps(event))
        self.assertEqual(first.receipt(), before)

    def test_unknown_or_multi_send_image_keeps_generation_capacity(self):
        from services.pool_admission import image_generation_active
        self.assertTrue(image_generation_active("image", {"status": "error", "upstream_unfinished": True}, True))
        self.assertTrue(image_generation_active("image", {"upstream_unfinished": False}, True))
        self.assertTrue(image_generation_active("text", {"_operation": "image", "_upstream_terminal": True, "_expected_sends": 2}, True))
        self.assertFalse(image_generation_active("text", {"_operation": "image", "_upstream_terminal": True, "_expected_sends": 1}, True))

    def test_same_source_people_rotate_and_cursor_survives_restart(self):
        for i in range(8):
            self.submit("bulk-" + str(i), owner="person-a", source="internal:happy")
        self.submit("small", owner="person-b", source="internal:happy")
        first = self.admission.claim_next()
        self.assertEqual(first.owner, "person-a")
        self.admission.execute(first)
        _, _, restarted = build(self.root, self.clock)
        self.assertEqual(restarted.claim_next().owner, "person-b")

    def test_product_image_lane_rotates_after_text_without_changing_text_order(self):
        """A ready main image gets the next released bound turn, not a new priority."""
        source = "internal:listing"
        for request_id in ("older-copy", "later-copy"):
            self.submit(request_id, source=source, product_work={
                "product_ref": request_id, "step_ref": "copy",
            })
        self.images.submit_generation(
            {"id": "happy", "role": "admin", "external_image_client": True,
             "_trusted_source": source},
            client_task_id="main-image", prompt="private image input", model="gpt-image-2", size=None,
            # The image is a later AI step of the claimed product, so it must
            # retain that product admission marker rather than consume a new
            # product slot.
            product_work={"product_ref": "older-copy", "step_ref": "image"},
        )

        first = self.admission.claim_next()
        self.assertEqual((first.kind, first.request_id), ("text", "older-copy"))
        # Simulate the completed original turning over its account slot.  The
        # successful claim already persisted the existing fairness cursor.
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "older-copy")
            receipt.update(status="succeeded", upstream_outcome="completed", _attempt_finished_at=self.clock.now,
                           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "text", "happy", "older-copy", receipt)

        second = self.admission.claim_next()
        self.assertEqual((second.kind, second.request_id), ("image", "main-image"))

    def test_non_product_requests_keep_their_existing_sequence_lane(self):
        source = "internal:listing"
        self.submit("older-copy", source=source)
        self.submit("later-copy", source=source)
        self.images.submit_generation(
            {"id": "happy", "role": "user", "external_image_client": True,
             "_trusted_source": source},
            client_task_id="later-image", prompt="private image input", model="gpt-image-2", size=None,
        )
        first = self.admission.claim_next()
        self.assertEqual((first.kind, first.request_id), ("text", "older-copy"))
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "older-copy")
            receipt.update(status="succeeded", upstream_outcome="completed", _attempt_finished_at=self.clock.now,
                           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "text", "happy", "older-copy", receipt)
        second = self.admission.claim_next()
        self.assertEqual((second.kind, second.request_id), ("text", "later-copy"))

    def test_product_image_lane_keeps_conversation_and_capacity_guards(self):
        source = "internal:listing"
        self.submit("same-conversation-copy", source=source, product_work={
            "product_ref": "copy-product", "step_ref": "copy",
        })
        self.images.submit_generation(
            {"id": "happy", "role": "admin", "external_image_client": True,
             "_trusted_source": source},
            client_task_id="same-conversation-image", prompt="private image input", model="gpt-image-2", size=None,
            product_work={"product_ref": "image-product", "step_ref": "image"},
        )
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "same-conversation-image")
            image["client_conversation_id"] = "session-same-conversation-copy"
            self.store.write_receipt(db, "image", "happy", "same-conversation-image", image)

        first = self.admission.claim_next()
        self.assertEqual((first.kind, first.request_id), ("text", "same-conversation-copy"))
        self.assertIsNone(self.admission.claim_next())
        image = self.read("image", "happy", "same-conversation-image")
        self.assertEqual(image["waiting"]["reasons"], ["earlier_group_request_unfinished"])

        # A distinct product image still needs both the account Chat turn and
        # image-generation resource; a lane does not bypass either limit.
        with self.store.transaction() as db:
            copy = self.store.read_receipt(db, "text", "happy", "same-conversation-copy")
            copy.update(status="succeeded", upstream_outcome="completed", _attempt_finished_at=self.clock.now,
                        _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "text", "happy", "same-conversation-copy", copy)
        self.submit("occupied-turn", owner="other", source="internal:other")
        with self.store.transaction() as db:
            holder = self.store.read_receipt(db, "text", "other", "occupied-turn")
            holder.update(status="running", upstream_outcome="unknown", _submission_started=True,
                          _executing=True, _turn_reserved=True, _claim_id="fixture-claim",
                          _claim_until=self.clock.now + 60, provider_binding_id="binding-0",
                          provider_account_identity="account-0", conversation_id="occupied-conversation")
            self.store.write_receipt(db, "text", "other", "occupied-turn", holder)
        self.assertIsNone(self.admission.claim_next())
        image = self.read("image", "happy", "same-conversation-image")
        self.assertEqual(image["waiting"]["reasons"], ["resource_full"])

    def test_chat_text_and_image_send_edges_follow_completed_read_capacity_marker(self):
        self.admission.settings = lambda: {
            "chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 4,
        }
        self.submit("unreadable-original")
        original_context = self.admission.claim_next()
        self.assertEqual(original_context.request_id, "unreadable-original")
        with self.store.transaction() as db:
            original = self.store.read_receipt(db, "text", "happy", "unreadable-original")
            original.update(
                status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                _submission_started=True, _turn_reserved=False, _executing=False,
                _claim_id=None, _claim_until=None, conversation_id="original-conversation",
                recovery_attempt=9,
            )
            self.store.write_receipt(db, "text", "happy", "unreadable-original", original)

        def unavailable(_receipt):
            error = ConnectionError("fixture original GET unavailable")
            error._original_result_get_attempted = True
            raise error

        self.text.recovery_reader = unavailable
        self.assertEqual(self.text.read("happy", "unreadable-original")["status"], "unknown")
        original = self.read("text", "happy", "unreadable-original")
        self.assertEqual(original["recovery_attempt"], 10)
        self.assertEqual(original["recovery_next_at"], self.clock.now + 300)
        self.assertEqual(original["_result_read_capacity_released_at"], self.clock.now)
        self.assertEqual(self.admission.resource_snapshot()["chat_turn"]["inflight"], 0)

        # The first failed exact GET makes unrelated work sendable immediately;
        # it does not wait for the next original result read.
        self.submit("text-pass")
        text_pass = self.admission.claim_next()
        self.assertEqual(text_pass.request_id, "text-pass")
        text_pass.before_send()
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "text-pass")
            receipt.update(status="succeeded", upstream_outcome="completed", _attempt_finished_at=self.clock.now,
                           _executing=False, _turn_reserved=False, _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "text", "happy", "text-pass", receipt)

        self.image("image-pass")
        image_pass = self.admission.claim_next()
        self.assertEqual((image_pass.kind, image_pass.request_id), ("image", "image-pass"))
        image_pass.before_send()
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "image", "happy", "image-pass")
            receipt.update(status="success", upstream_unfinished=False, _executing=False,
                           _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "image", "happy", "image-pass", receipt)

        def progress_reader(content):
            def read(receipt):
                request = receipt["request_message_id"]
                final = "progress-" + content
                doc = {"conversation_id": receipt["conversation_id"], "current_node": final, "mapping": {
                    request: {"parent": "parent", "message": {"id": request, "author": {"role": "user"}}},
                    final: {"parent": request, "message": {"id": final, "author": {"role": "assistant"},
                        "status": "in_progress", "end_turn": None, "channel": "final",
                        "content": {"content_type": "text", "parts": [content]}}},
                }}
                return ConversationBindingService._read_text_request_result(None, receipt, document=doc)
            return read

        # Claim an image while the original marker releases its account. A real
        # identity-safe original node update before POST must fence the image.
        self.clock.now = original["recovery_next_at"] + 1
        self.image("image-race")
        image_race = self.admission.claim_next()
        self.assertEqual((image_race.kind, image_race.request_id), ("image", "image-race"))
        self.text.recovery_reader = progress_reader("verified-one")
        self.assertEqual(self.text.read("happy", "unreadable-original")["status"], "unknown")
        original = self.read("text", "happy", "unreadable-original")
        self.assertNotIn("_result_read_capacity_released_at", original)
        with self.assertRaisesRegex(AdmissionLost, "Chat account capacity changed"):
            image_race.before_send()
        image = self.read("image", "happy", "image-race")
        self.assertFalse(image["_submission_started"])
        self.assertEqual(image["waiting"]["reasons"], ["chat_capacity_changed"])
        # Retire this deliberately fenced image before exercising the text edge.
        with self.store.transaction() as db:
            image = self.store.read_receipt(db, "image", "happy", "image-race")
            image.update(status="error", upstream_unfinished=False, _attempt_finished_at=self.clock.now,
                         _executing=False, _claim_id=None, _claim_until=None)
            self.store.write_receipt(db, "image", "happy", "image-race", image)

        # The next scheduled read is still bounded to five minutes. Its completed
        # exact GET failure releases local capacity again; a later
        # verified node update fences a claimed text request at the same edge.
        self.clock.now = original["recovery_next_at"] + 1
        self.text.recovery_reader = unavailable
        self.assertEqual(self.text.read("happy", "unreadable-original")["status"], "unknown")
        original = self.read("text", "happy", "unreadable-original")
        self.assertIn("_result_read_capacity_released_at", original)
        self.clock.now = original["recovery_next_at"] + 1
        self.submit("text-race")
        text_race = self.admission.claim_next()
        self.assertEqual(text_race.request_id, "text-race")
        self.text.recovery_reader = progress_reader("verified-two")
        self.assertEqual(self.text.read("happy", "unreadable-original")["status"], "unknown")
        with self.assertRaisesRegex(AdmissionLost, "Chat account capacity changed"):
            text_race.before_send()
        text = self.read("text", "happy", "text-race")
        self.assertFalse(text["_submission_started"])
        self.assertEqual(text["waiting"]["reasons"], ["chat_capacity_changed"])

    def test_image_wire_request_does_not_consume_text_worker_budget(self):
        self.admission.text_workers = 1
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 4, "codex_max_concurrency": 4}
        self.submit("image-wire")
        with self.store.transaction() as db:
            r = self.store.read_receipt(db, "text", "happy", "image-wire")
            r.update(_operation="image", model="gpt-image-2")
            self.store.write_receipt(db, "text", "happy", "image-wire", r)
        first = self.admission.claim_next()
        self.assertEqual(first.request_id, "image-wire")
        self.submit("recognition")
        self.assertEqual(self.admission.claim_next().request_id, "recognition")
        self.assertEqual(self.admission.resource_snapshot()["execution"]["chat_workers_active"], 1)

    def test_bad_identity_row_cannot_break_dynamic_capacity_or_leak_input(self):
        self.rows.append({"access_token": "unverified", "type": "Plus", "status": "正常", "quota": 999})
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.submit("blocked", provider_binding_id="binding-missing", provider_account_identity="missing")
        self.assertIsNone(self.admission.claim_next())
        snapshot = self.admission.resource_snapshot()
        self.assertEqual(snapshot["queue"]["by_reason"], {"bound_account_unavailable": 1})
        self.assertNotIn("private original input", json.dumps(snapshot))
        self.assertNotIn("fixture-token", json.dumps(snapshot))

    def test_waiting_diagnostics_redact_account_eligibility_failures(self):
        cases = (
            ("disabled", lambda: self.rows[0].update(managed_disabled=True), "account_disabled"),
            ("source", lambda: self.rows[0].update(source_type="codex"), "source_not_authorized"),
            ("plan", lambda: self.rows[0].update(type="Free"), "model_plan_not_allowed"),
            ("identity", lambda: self.rows.append({**self.rows[0], "account_id": "duplicate-upstream",
                                                     "access_token": "fixture-token-duplicate"}), "identity_not_unique"),
            ("model-plan", lambda: setattr(self.admission, "model_types", lambda _model: ModelRoute(
                account_types=frozenset({"Pro"}), account_identities=frozenset({"account-0"}))), "model_plan_not_allowed"),
            ("model-account", lambda: setattr(self.admission, "model_types", lambda _model: ModelRoute(
                account_types=frozenset({"Plus"}), account_identities=frozenset({"other-account"}))), "model_account_not_allowed"),
            ("limit", lambda: self.rows[0].update(limits_progress=[{"feature_name": "fixture-text", "remaining": 0}]), "model_limit_zero"),
        )
        for name, configure, expected in cases:
            with self.subTest(name=name):
                self.write_accounts(1)
                self.admission.model_types = lambda _: {"Plus"}
                configure()
                (self.root / "accounts.json").write_text(json.dumps(self.rows))
                self.submit("diagnostic-" + name, provider_account_identity="account-0", provider_binding_id="binding-0")

                self.assertIsNone(self.admission.claim_next())

                waiting = self.read("text", "happy", "diagnostic-" + name)["waiting"]
                details = waiting["admission_diagnostics"]
                checks = {check for item in details["account_eligibility"] for check in item["failed_checks"]}
                self.assertIn(expected, checks)
                serialized = json.dumps(details)
                self.assertNotIn("account-0", serialized)
                self.assertNotIn("fixture-token", serialized)
                self.assertNotIn("private original input", serialized)
                self.assertIn("snapshot_revision", details)

    def test_waiting_diagnostics_preserve_missing_bound_offer_fact(self):
        self.submit("missing-offer", provider_account_identity="absent-account",
                    provider_binding_id="absent-binding")

        self.assertIsNone(self.admission.claim_next())

        waiting = self.read("text", "happy", "missing-offer")["waiting"]
        self.assertEqual(waiting["reasons"], ["bound_account_unavailable"])
        details = waiting["admission_diagnostics"]
        self.assertEqual(details["account_eligibility"][0]["failed_checks"], ["matching_offer_missing"])
        self.assertNotIn("absent-account", json.dumps(details))

    def test_waiting_diagnostics_report_redacted_resource_limit(self):
        self.submit("running", provider_account_identity="account-0", provider_binding_id="binding-0")
        running = self.admission.claim_next()
        running.before_send()
        self.submit("waiting-resource", provider_account_identity="account-0", provider_binding_id="binding-0")

        self.assertIsNone(self.admission.claim_next())

        waiting = self.read("text", "happy", "waiting-resource")["waiting"]
        details = waiting["admission_diagnostics"]
        turn = next(item for item in details["resource_limits"] if item["family"] == "chat_turn")
        self.assertEqual((turn["capacity"], turn["occupied"], turn["required_units"]), (1, 1, 1))
        self.assertEqual(turn["blockers"], ["resource_full"])
        self.assertTrue(turn["occupied_known"])
        serialized = json.dumps(details)
        self.assertNotIn("account-0", serialized)
        self.assertNotIn("fixture-token", serialized)
        self.assertNotIn("private original input", serialized)

    def test_unchanged_deferred_waiting_diagnostics_do_not_rewrite_receipts(self):
        self.accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
        self.submit("blocked-diagnostic")
        self.assertIsNone(self.admission.claim_next())
        initial = self.read("text", "happy", "blocked-diagnostic")["waiting"]
        self.assertIn("admission_diagnostics", initial)
        # Snapshot UUID/time are diagnostic stamps only. An unchanged blocked
        # queue must not serialize its receipt again on every admission tick.
        with patch.object(self.store, "write_receipt", wraps=self.store.write_receipt) as writes:
            self.assertIsNone(self.admission.claim_next())
        writes.assert_not_called()
        self.assertEqual(self.read("text", "happy", "blocked-diagnostic")["waiting"], initial)

    def test_receipt_pages_keep_queued_identity_and_avoid_reopening_every_waiter(self):
        self.accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
        self.submit("seed")
        seed = self.read("text", "happy", "seed")
        keys = set()
        with self.store.transaction() as db:
            for i in range(270):
                rid = f"queued-{i}"
                key = "product_work:" + rid
                keys.add(key)
                self.store.set_runtime(db, key, {"key": key, "state": "active", "members": []})
                row = {**seed, "request_id": rid, "_sequence": 500 + i,
                       "client_conversation_id": "isolated-" + rid, "note": "原记录 " + rid}
                db.execute("INSERT INTO requests VALUES (?,?,?,?)", ("happy", rid, "test-hash", json.dumps(row)))
            self.store.set_runtime(db, "product_work:other", {"key": "other"})
            crossings = []
            def counted(cursor, row):
                crossings.append(1)
                return row
            db.row_factory = counted
            originals, _ = self.store.recovery_text_snapshot(db)
            parents = product_work.state_snapshot(self.store, db, keys=keys)
            active, _ = self.store.send_guard_receipts(db, ("running", "queued", "unknown"))
            self.assertEqual(set(parents), keys)
            expected = ["seed", *[f"queued-{i}" for i in range(270)]]
            self.assertEqual([rid for _, _, rid, _ in originals], expected)
            self.assertEqual([rid for _, _, rid, _ in active], expected)
            self.assertEqual(active[-1][3]["note"], "原记录 queued-269")
            self.assertLess(len(crossings), 50)
        self.assertIsNone(self.admission.claim_next())
        with (patch.object(self.store, "read_receipt", wraps=self.store.read_receipt) as reads,
              patch.object(self.store, "write_receipt", wraps=self.store.write_receipt) as writes):
            self.assertIsNone(self.admission.claim_next())
        self.assertLess(reads.call_count, 10)
        writes.assert_not_called()
        self.assertIn("admission_diagnostics", self.read("text", "happy", "queued-269")["waiting"])

    def test_changed_waits_keep_canonical_payloads_owner_and_commit_order(self):
        changes = []
        originals = {}
        with self.store.transaction() as db:
            for i in range(132):
                kind = ("text", "image")[i % 2]
                owner, rid = f"org-{i % 4}", f"step-{i // 4}"
                row = {"owner_id": owner, "id": rid, "request_id": rid, "status": "queued",
                       "_source": "internal:listing", "_product_work_key": f"product_work:{i}",
                       "content": "原回复" if kind == "text" else None,
                       "data": ["原图" * (40000 if i == 65 else 1)], "counter": 2**60 + i}
                raw = json.dumps(row, ensure_ascii=False)[:-1] + ',"waiting":null,"waiting":{"old":true}}'
                if kind == "text":
                    db.execute("INSERT INTO requests VALUES (?,?,?,?)", (owner, rid, "hash", raw))
                else:
                    db.execute("INSERT INTO image_requests VALUES (?,?)", (owner + ":" + rid, raw))
                originals[kind, owner, rid] = row
                changes.append((kind, owner, rid, {"reasons": ["等待", str(i)], "next_check_at": None}))
        with patch.object(self.store._local_order, "committed") as notified:
            with self.assertRaisesRegex(RuntimeError, "rollback"):
                with self.store.transaction() as db:
                    self.store.update_waiting(db, changes)
                    raise RuntimeError("rollback")
            notified.assert_not_called()
            with self.store.transaction() as db:
                self.assertEqual(self.store.read_receipt(db, *changes[0][:3])["waiting"], {"old": True})
                queries = []
                db.set_trace_callback(queries.append)
                self.store.update_waiting(db, changes)
                db.set_trace_callback(None)
                notified.assert_not_called()
                self.assertLess(len(queries), 20)
                for kind, owner, rid, waiting in changes:
                    current = self.store.read_receipt(db, kind, owner, rid)
                    self.assertEqual(current, {**originals[kind, owner, rid], "waiting": waiting})
                first = changes[0][:3]
                self.store.update_waiting(db, [(*first, {"step": 1}), (*first, {"step": 2})])
                self.assertEqual(self.store.read_receipt(db, *first)["waiting"], {"step": 2})
            notified.assert_called_once()
            committed = notified.call_args.args[0]
            for owner in {o for _, o, _, _ in changes}:
                self.assertEqual(list(committed[owner, "internal:listing"]),
                                 [(k, rid) for k, o, rid, _ in changes if o == owner])

    def test_full_turn_poll_preserves_wait_until_capacity_or_real_pacing_changes(self):
        self.submit("running")
        running = self.admission.claim_next()
        running.before_send()
        self.submit("next")
        self.assertIsNone(self.admission.claim_next())
        initial = self.read("text", "happy", "next")["waiting"]
        details = initial["admission_diagnostics"]
        self.assertTrue(any(r["next_at"] == details["observed_at"] and r["blockers"] == ["resource_full"]
                            for r in details["resource_limits"]))
        with patch.object(self.store, "write_receipt", wraps=self.store.write_receipt) as writes:
            self.clock.now += 1.25
            self.assertIsNone(self.admission.claim_next())
            writes.assert_not_called()
        self.assertEqual(self.read("text", "happy", "next")["waiting"], initial)

        # A real account deadline changes the blocker even while the turn is full.
        deadline = self.clock.now + 5
        self.admission.pacing = lambda account, now: {"next_at": deadline}
        for extension in (0, 3):
            deadline += extension
            self.clock.now += 1
            self.assertIsNone(self.admission.claim_next())
            current = self.read("text", "happy", "next")["waiting"]
            self.assertTrue(any(r.get("next_at") == deadline and "account_or_shared_pacing" in r["blockers"]
                                for r in current["admission_diagnostics"]["resource_limits"]))
        running.terminal(True)
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "next")["waiting"]["next_check_at"], deadline)
        self.clock.now = deadline
        self.assertEqual(self.admission.claim_next().request_id, "next")

    def test_large_paused_queue_builds_one_offer_per_account_capability(self):
        """Paused history remains visible, but cannot multiply identical offers."""
        self.write_accounts(4)
        self.admission.settings = lambda: {
            "chat_account_concurrency": 6,
            "image_account_concurrency": 4,
            "codex_max_concurrency": 4,
        }
        self.submit("dispatchable")
        with self.store.transaction() as db:
            for index in range(1244):
                request_id = "paused-" + str(index)
                work_key = "work:paused-" + str(index)
                receipt = {
                    "id": request_id,
                    "request_id": request_id,
                    "status": "queued",
                    "_route": "chat",
                    "_operation": "text",
                    "model": "fixture-text",
                    "_source": "fixture",
                    "_work_key": work_key,
                    "_sequence": index + 2,
                    "client_conversation_id": "paused-session-" + str(index),
                    "_input_bytes": 1,
                    "created_at": self.clock(),
                    "_submission_started": False,
                }
                db.execute("INSERT INTO requests(owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                           ("paused-owner", request_id, "paused-hash-" + str(index), json.dumps(receipt)))
                self.store.set_runtime(db, work_key, {"key": work_key, "state": "paused", "slot_held": False})
            for index in range(1015):
                key = "product_work:paused-" + str(index)
                self.store.set_runtime(db, key, {"key": key, "state": "paused", "owner": "paused-owner"})

        from services.admission_planner import Offer
        with patch("services.pool_admission.Offer", wraps=Offer) as offers:
            context = self.admission.claim_next()

        self.assertEqual(context.request_id, "dispatchable")
        # Four accounts × the one queued (chat, fixture-text, text) capability.
        # The 1,244 paused rows still receive their existing work-state deferral.
        self.assertEqual(offers.call_count, 4)
        self.assertIn("work_not_active", self.read("text", "paused-owner", "paused-0")["waiting"]["reasons"])

    def test_waiting_diagnostic_unknown_resource_family_is_redacted(self):
        from services.admission_planner import OfferDiagnostic, ResourceBlock
        from services.pool_admission import waiting_admission_diagnostics

        details = waiting_admission_diagnostics(1000, "fixture-snapshot", (
            OfferDiagnostic("private-account", resource_blocks=(ResourceBlock(
                "private-resource:fixture-secret", 1, None, 1, None,
                ("occupancy_unknown", "unapproved-blocker")),)),
            OfferDiagnostic("private-account", ineligible_reasons=(
                "account_disabled", "unapproved-check")),
        ))

        resource = details["resource_limits"][0]
        self.assertEqual(resource["family"], "other")
        self.assertEqual(resource["blockers"], ["occupancy_unknown"])
        self.assertEqual(details["account_eligibility"][0]["failed_checks"], ["account_disabled"])
        serialized = json.dumps(details)
        self.assertNotIn("private-account", serialized)
        self.assertNotIn("private-resource", serialized)
        self.assertNotIn("fixture-secret", serialized)

    def test_waiting_diagnostic_projection_is_bounded_after_persistence(self):
        from services.pool_admission import (WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES,
                                             WAITING_DIAGNOSTIC_MAX_JSON_BYTES,
                                             WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES,
                                             waiting_admission_diagnostics)
        from services.admission_planner import OfferDiagnostic, ResourceBlock

        self.write_accounts(1000)
        for row in self.rows:
            row["managed_disabled"] = True
        (self.root / "accounts.json").write_text(json.dumps(self.rows))
        self.submit("bounded-diagnostics")

        self.assertIsNone(self.admission.claim_next())

        stored = self.read("text", "happy", "bounded-diagnostics")["waiting"]["admission_diagnostics"]
        self.assertEqual(len(stored["account_eligibility"]), WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES)
        self.assertEqual(stored["omitted_account_eligibility"], 1000 - WAITING_DIAGNOSTIC_MAX_ACCOUNT_ENTRIES)
        self.assertTrue(stored["truncated"])
        self.assertLessEqual(len(json.dumps(stored, ensure_ascii=False, separators=(",", ":")).encode()),
                             WAITING_DIAGNOSTIC_MAX_JSON_BYTES)

        resource_details = waiting_admission_diagnostics(1000, "a" * 32, tuple(
            OfferDiagnostic("account-" + str(index), resource_blocks=(ResourceBlock(
                "chat_turn:resource-" + str(index), 1, 1, 1, 1000,
                ("resource_full",)),))
            for index in range(1000)
        ))
        self.assertEqual(len(resource_details["resource_limits"]), WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES)
        self.assertEqual(resource_details["omitted_resource_limits"], 1000 - WAITING_DIAGNOSTIC_MAX_RESOURCE_ENTRIES)
        self.assertLessEqual(len(json.dumps(resource_details, ensure_ascii=False, separators=(",", ":")).encode()),
                             WAITING_DIAGNOSTIC_MAX_JSON_BYTES)

    def test_slow_image_saves_have_bounded_local_workers_without_holding_generation(self):
        self.admission.settings = lambda: {"chat_account_concurrency": 2, "image_account_concurrency": 1, "codex_max_concurrency": 4}
        for name in ("save-a", "save-b"):
            self.image(name)
            context = self.admission.claim_next()
            context.before_send()
            self.admission.update_claim(context, upstream_unfinished=False, result_file_ids=[name],
                                        request_message_id=name, _upstream_terminal=True)
        self.image("third")
        self.assertIsNone(self.admission.claim_next())
        self.submit("text-still-runs")
        self.assertEqual(self.admission.claim_next().request_id, "text-still-runs")
        resource = self.admission.resource_snapshot()
        self.assertEqual(resource["image"]["inflight"], 0)
        self.assertEqual(resource["image"]["dispatchable_now"], 0)
        self.assertEqual(resource["execution"]["image_workers_active"], 2)
        self.assertEqual(resource["execution"]["image_workers_limit"], 2)
        with self.store.transaction() as db:
            saved = self.store.read_receipt(db, "image", "happy", "save-a")
            saved.update(status="success", _executing=False)
            self.store.write_receipt(db, "image", "happy", "save-a", saved)
        self.assertEqual(self.admission.claim_next().request_id, "third")

    def test_finished_outcome_records_original_once_without_replay(self):
        self.submit("metrics")
        context = self.admission.claim_next()
        self.admission.execute(context)
        context.record_outcome()
        finished = [item for item in context.receipt()["_execution_timeline"] if item["stage"] == "task_finished"]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["task_status"], "succeeded")
        self.assertEqual(finished[0]["queue_wait_seconds"], 0)
        self.assertEqual(len(self.calls), 1)

    def test_saved_text_is_idle_for_immediate_account_handoff_before_bookkeeping(self):
        from services.advanced_session_successor import _idle

        self.submit("copy", source="internal:listing")
        ctx = self.admission.claim_next()
        saved = []
        stage = ctx.record_stage

        def observe(name, **extra):
            if name == "artifact_saved":
                saved.append(ctx.receipt())
            return stage(name, **extra)

        ctx.record_stage = observe
        self.admission.execute(ctx)
        self.assertEqual(len(saved), 1)
        row = saved[0]
        self.assertEqual((row["status"], row["content"], row["_claim_id"]),
                         ("succeeded", "done", ctx.claim))
        self.assertTrue(_idle(row, self.clock()), "saved copy still blocks its next image until lease expiry")
        self.assertTrue(_idle(ctx.receipt(), self.clock()))
        self.assertEqual(len(self.calls), 1)
        for key in ("_recovery_paused", "_send_hold", "_turn_reserved", "_executing",
                    "recovery_claim_id", "_recovery_claim_id"):
            with self.subTest(key=key):
                self.assertFalse(_idle({**row, key: True}, self.clock()))
        with self.assertRaises(AdmissionLost):
            self.admission.renew_claim(ctx)
        stages = [s.get("stage") for s in ctx.receipt()["_execution_timeline"]]
        self.assertIn("artifact_saved", stages)
        self.assertIn("task_finished", stages)

    def test_terminal_commit_wakes_independent_claim_before_slow_outcome_observation(self):
        first_saved, outcome_started, release_outcome, next_started = (
            threading.Event(), threading.Event(), threading.Event(), threading.Event())

        class WakeOnlyEvent:
            def __init__(self):
                self.event = threading.Event()

            def clear(self):
                self.event.clear()

            def set(self):
                self.event.set()

            def wait(self, _timeout=None):
                return self.event.wait()

        self.admission._event = WakeOnlyEvent()

        def runner(body, on_cursor):
            context = current_request.get()
            context.before_send()
            if context.request_id == "first":
                return {"content": "saved-first"}
            with self.store.connect() as db:
                saved = self.store.read_receipt(db, "text", "happy", "first")
            self.assertEqual((saved["status"], saved["content"], saved["_executing"]),
                             ("succeeded", "saved-first", False))
            next_started.set()
            return {"content": "saved-next"}

        self.text.runner = runner
        self.submit("first")
        self.submit("next")
        first = self.admission.claim_next()
        original_record_outcome = first.record_outcome

        def slow_record_outcome():
            saved = first.receipt()
            self.assertEqual((saved["status"], saved["_executing"]), ("succeeded", False))
            first_saved.set()
            outcome_started.set()
            self.assertTrue(release_outcome.wait(3), "outcome observation was never released")
            return original_record_outcome()

        first.record_outcome = slow_record_outcome
        self.admission.start()
        worker = threading.Thread(target=self.admission.execute, args=(first,))
        worker.start()
        second_completed = False
        try:
            self.assertTrue(first_saved.wait(2))
            self.assertTrue(outcome_started.wait(2))
            # The old ordering wakes only after this blocked observation, so
            # this independent request would remain queued here.
            self.assertTrue(next_started.wait(.5))
            release_outcome.set()
            worker.join(3)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                saved = self.read("text", "happy", "next")
                if (saved["status"] == "succeeded" and saved["_executing"] is False
                        and any(stage.get("stage") == "task_finished"
                                for stage in saved.get("_execution_timeline", []))):
                    second_completed = True
                    break
                time.sleep(.01)
            self.assertTrue(second_completed)
        finally:
            if not second_completed:
                # Stop the real loop before releasing the slow observation so
                # a failing old-order run cannot leave a late child worker.
                self.admission.stop()
            release_outcome.set()
            worker.join(3)
            if second_completed:
                self.admission.stop()
            if self.admission._recovery_thread is not None:
                self.admission._recovery_thread.join(2)
        self.assertFalse(worker.is_alive())

    def test_final_guard_timing_includes_transaction_exit_commit(self):
        now = [100.0]

        class DelayedCommitStore:
            @contextmanager
            def transaction(self):
                now[0] += 1  # writer acquisition
                try:
                    yield object()
                finally:
                    now[0] += 5  # commit/fsync after the guarded body

        class TimingContext:
            def __init__(self):
                self.timing = {}

            def record_attempt_timing(self, **timing):
                self.timing.update(timing)

        admission = PoolAdmission.__new__(PoolAdmission)
        admission.store = DelayedCommitStore()
        admission.settings = lambda: {}
        admission.accounts = SimpleNamespace(admission_transaction=nullcontext, list_accounts=lambda: [])
        context = TimingContext()
        with patch("services.pool_admission.time.monotonic", side_effect=lambda: now[0]):
            with admission._final_guard_transaction(context):
                now[0] += 2
        self.assertEqual(context.timing["final_guard_writer_wait_secs"], 1)
        self.assertEqual(context.timing["final_guard_transaction_secs"], 7)

    def test_image_artifact_stage_follows_commit_and_does_not_repeat_on_read(self):
        from services.request_context import executing
        self.image("saved-image")
        context = self.admission.claim_next()
        original_record = context.record_stage
        observed = []
        def record(stage, **extra):
            saved = context.receipt()
            self.assertEqual(saved["status"], "success")
            self.assertEqual(saved["data"], [{"b64_json": "cG5n"}])
            observed.append(stage)
            return original_record(stage, **extra)
        context.record_stage = record
        with executing(context):
            self.images._update_task("happy:saved-image", status="success", data=[{"b64_json": "cG5n"}])
            self.images._update_task("happy:saved-image", status="success", data=[{"b64_json": "cG5n"}])
        self.assertEqual(observed, ["artifact_saved"])
        saved = context.receipt()
        event = next(e for e in saved["_execution_timeline"] if e["stage"] == "artifact_saved")
        self.assertEqual(event["image_count"], 1)
        self.assertFalse(any(e["stage"] == "send_call_started" for e in saved["_execution_timeline"]))

    def test_image_artifact_observation_failure_cannot_undo_saved_result(self):
        from services.request_context import executing
        self.image("saved-image")
        context = self.admission.claim_next()
        with patch.object(context, "record_stage", side_effect=RuntimeError("observation unavailable")), executing(context):
            self.images._update_task("happy:saved-image", status="success", data=[{"b64_json": "cG5n"}])
        self.assertEqual(context.receipt()["status"], "success")

    def test_image_artifact_is_not_announced_when_persistence_fails(self):
        from services.request_context import executing
        self.image("saved-image")
        context = self.admission.claim_next()
        with patch.object(context, "record_stage") as record, \
                patch.object(self.images, "_save_locked", side_effect=RuntimeError("storage unavailable")), \
                executing(context), self.assertRaisesRegex(RuntimeError, "storage unavailable"):
            self.images._update_task("happy:saved-image", status="success", data=[{"b64_json": "cG5n"}])
        record.assert_not_called()
        self.assertNotEqual(context.receipt()["status"], "success")

    def test_unsent_image_preparation_failure_retires_claim_after_sender_exit(self):
        self._assert_unsent_image_retires("getting_token", "chat_requirements")

    def test_unsent_reference_upload_failure_retires_claim_after_sender_exit(self):
        self._assert_unsent_image_retires("uploading", "upload_image_reference")

    def _assert_unsent_image_retires(self, progress, phase):
        from services.protocol.conversation import ImageGenerationError
        def fail(payload):
            payload["progress_callback"](progress)
            raise ImageGenerationError("preparation failed", code="IMAGE_GENERATION_NOT_SUBMITTED",
                                       upstream_submitted=False)
        self.images.generation_handler = fail
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        self.image("unsent-preparation")
        context = self.admission.claim_next()
        self.admission.execute(context)
        receipt = context.receipt()
        self.assertEqual(receipt["error_code"], "RESULT_UNRECOVERABLE")
        self.assertEqual(receipt["last_recovery_failure"]["phase"], phase)
        self.assertFalse(receipt["_executing"])
        self.assertFalse(receipt["_turn_reserved"])
        self.assertEqual(receipt["_claim_id"], context.claim)
        self.assertFalse(receipt["_submission_started"])
        self.assertIsNone(receipt.get("_last_sent_sequence"))

    def test_unsent_capacity_wait_is_not_logged_as_terminal_failure(self):
        self.image("unsent")
        context = self.admission.claim_next()
        def unavailable(ctx, body):
            self.admission.update_claim(ctx, status="error", error_code="IMAGE_RESOURCE_UNAVAILABLE", upstream_unfinished=False)
        self.admission.register("image", unavailable)
        self.admission.execute(context)
        receipt = self.read("image", "happy", "unsent")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(any(item["stage"] == "task_finished" for item in receipt["_execution_timeline"]))
        failure = receipt["_execution_timeline"][-1]
        self.assertEqual(failure["stage"], "pre_submit_failure")
        self.assertEqual(failure["error_code"], "IMAGE_RESOURCE_UNAVAILABLE")

    def test_invalid_text_image_releases_slot_without_requeue_across_restart(self):
        from services.conversation_binding_service import ConversationBindingError
        def invalid(body, on_cursor):
            raise ConversationBindingError("invalid attachment", code="INVALID_IMAGE_INPUT")
        self.text.runner = invalid
        self.submit("bad-image")
        context = self.admission.claim_next()
        before = context.receipt()
        self.admission.execute(context)
        failed = context.receipt()
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["upstream_outcome"], "not_sent")
        self.assertFalse(failed["_submission_started"])
        self.assertFalse(failed["_executing"])
        self.assertFalse(failed["_turn_reserved"])
        self.assertEqual(failed["_input_ref"], before["_input_ref"])
        self.assertFalse(failed["recovery_retryable"])
        self.clock.now += 1000
        _, _, restarted = build(self.root, self.clock)
        self.assertIsNone(restarted.claim_next())
        self.submit("next-ready")
        next_context = restarted.claim_next()
        self.assertEqual(next_context.request_id, "next-ready")

    def test_unsent_binding_reason_is_preserved_in_timeline_on_requeue(self):
        self.image("binding-unavailable")
        context = self.admission.claim_next()
        def unavailable(ctx, body):
            self.admission.update_claim(ctx, status="error", error_code="CONVERSATION_BINDING_UNAVAILABLE",
                                        last_recovery_failure={"binding_reason": "image_capacity_stale"})
        self.admission.register("image", unavailable)
        self.admission.execute(context)
        receipt = self.read("image", "happy", "binding-unavailable")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(receipt["_submission_started"])
        self.assertEqual(receipt["_execution_timeline"][-1]["binding_reason"], "image_capacity_stale")

    def test_unsent_exception_retains_reason_and_retries_only_original_once(self):
        self.image("prepare-failed")
        context = self.admission.claim_next()
        def fail_before_send(ctx, body):
            self.admission.update_claim(ctx, progress="starting_generation")
            raise RuntimeError("private request body and credential must not be logged")
        self.admission.register("image", fail_before_send)
        with self.assertLogs("chatgpt2api", level="WARNING") as captured:
            self.admission.execute(context)
        receipt = self.read("image", "happy", "prepare-failed")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(receipt["_submission_started"])
        failure = receipt["_execution_timeline"][-1]
        self.assertEqual(failure["stage"], "pre_submit_failure")
        self.assertEqual(failure["phase"], "before_submit")
        self.assertEqual(failure["error_type"], "RuntimeError")
        self.assertNotIn("private request body", json.dumps(receipt))
        self.assertNotIn("private request body", "\n".join(captured.output))
        self.assertFalse(any(item["stage"] == "send_call_started" for item in receipt["_execution_timeline"]))
        self.clock.now += 2
        next_context = self.admission.claim_next()
        self.assertEqual(next_context.request_id, "prepare-failed")
        sends = []
        def succeed(ctx, body):
            ctx.before_send()
            ctx.record_stage("send_call_started")
            sends.append(ctx.request_id)
            self.admission.update_claim(ctx, status="success", upstream_unfinished=False)
        self.admission.register("image", succeed)
        self.admission.execute(next_context)
        final = self.read("image", "happy", "prepare-failed")
        self.assertEqual(final["status"], "success")
        self.assertEqual(sends, ["prepare-failed"])
        self.assertEqual(sum(item["stage"] == "pre_submit_failure" for item in final["_execution_timeline"]), 1)
        self.assertEqual(sum(item["stage"] == "send_call_started" for item in final["_execution_timeline"]), 1)

    def test_guard_rejection_after_preparation_records_reason_and_reclaims_original_once(self):
        self.image("prepared-expired")
        context = self.admission.claim_next()
        sends = []
        def expired_after_prepare(ctx, body):
            self.clock.now += self.admission.CLAIM_SECONDS + 1
            ctx.before_send()
            sends.append(ctx.request_id)
        self.admission.register("image", expired_after_prepare)
        with self.assertLogs("chatgpt2api", level="WARNING") as captured:
            self.admission.execute(context)
        receipt = self.read("image", "happy", "prepared-expired")
        self.assertEqual(receipt["status"], "queued")
        self.assertFalse(receipt["_submission_started"])
        self.assertEqual(sends, [])
        failures = [e for e in receipt["_execution_timeline"] if e["stage"] == "pre_submit_failure"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["reason"], "claim_expired")
        self.assertEqual(failures[0]["error_type"], "AdmissionLost")
        self.assertNotIn("private image input", "\n".join(captured.output))
        self.clock.now += 2
        renewed = self.admission.claim_next()
        self.assertEqual(renewed.request_id, context.request_id)
        def succeed(ctx, body):
            ctx.before_send()
            ctx.record_stage("send_call_started")
            sends.append(ctx.request_id)
            self.admission.update_claim(ctx, status="success", upstream_unfinished=False)
        self.admission.register("image", succeed)
        self.admission.execute(renewed)
        final = self.read("image", "happy", "prepared-expired")
        self.assertEqual(sends, ["prepared-expired"])
        self.assertEqual(final["status"], "success")
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in final["_execution_timeline"]), 1)
        self.assertEqual(sum(e["stage"] == "pre_submit_failure" for e in final["_execution_timeline"]), 1)

    def test_guard_distinguishes_account_capability_and_binding_rejections(self):
        cases = (
            ({"managed_disabled": True}, "account_unavailable"),
            ({"capacity_used_since_observation": True}, "image_capability_unavailable"),
            ({"conversation_binding_ids": []}, "image_binding_changed"),
        )
        original = dict(self.rows[0])
        for index, (changes, reason) in enumerate(cases):
            with self.subTest(reason=reason):
                self.rows[0] = dict(original)
                (self.root / "accounts.json").write_text(json.dumps(self.rows))
                request_id = "guard-" + str(index)
                self.image(request_id)
                context = self.admission.claim_next()
                self.assertEqual(context.request_id, request_id)
                self.rows[0].update(changes)
                (self.root / "accounts.json").write_text(json.dumps(self.rows))
                with self.assertLogs("chatgpt2api", level="WARNING") as captured:
                    with self.assertRaises(AdmissionLost):
                        context.before_send()
                receipt = self.read("image", "happy", request_id)
                self.assertEqual(receipt["status"], "queued")
                self.assertFalse(receipt["_submission_started"])
                failures = [e for e in receipt["_execution_timeline"] if e["stage"] == "pre_submit_failure"]
                self.assertEqual(failures[-1]["reason"], reason)
                self.assertNotIn("fixture-token", "\n".join(captured.output))
                self.assertNotIn("private image input", "\n".join(captured.output))

    def _exercise_slow_account_reload(self, send):
        self.write_accounts(2)
        self.submit("slow-account-active")
        active = self.admission.claim_next()
        self.submit("slow-account-next", owner="second")
        pending = self.admission.claim_next() if send else None
        entered, release = threading.Event(), threading.Event()
        original = self.accounts._load_accounts

        def stopped_read():
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test did not release the account read")
            return original()

        with patch.object(self.accounts, "_load_accounts", side_effect=stopped_read), \
                ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(pending.before_send if send else self.admission.claim_next)
            try:
                self.assertTrue(entered.wait(2))
                self.admission.renew_claim(active, busy_timeout_secs=.25)
                self.assertFalse(future.done())
            finally:
                release.set()
            result = future.result(timeout=2)
        if send:
            self.assertTrue(self.read("text", "second", "slow-account-next")["_submission_started"])
        else:
            self.assertEqual(result.request_id, "slow-account-next")
        self.assertEqual(self.calls, [])

    def test_account_reload_does_not_hold_the_writer_at_claim(self):
        self._exercise_slow_account_reload(False)

    def test_account_reload_does_not_hold_the_writer_at_send(self):
        self._exercise_slow_account_reload(True)

    def test_claim_timing_starts_after_slow_planning_on_the_original(self):
        self.submit("planned")
        original = self.admission._snapshot

        def plan(*args, **kwargs):
            snapshot = original(*args, **kwargs)
            self.clock.now += self.admission.CLAIM_SECONDS + 1
            return snapshot

        with patch.object(self.admission, "_snapshot", side_effect=plan):
            claimed = self.admission.claim_next()
        self.assertEqual(claimed.claimed_at, self.clock())
        self.assertEqual(self.read("text", "happy", "planned")["_claim_until"],
                         self.clock() + self.admission.CLAIM_SECONDS)
        self.admission.execute(claimed)
        self.assertEqual(len(self.calls), 1)

    def _check_elapsed_guard(self, kind, *, wait_deadline=False, at_write=True):
        name = "elapsed-" + kind
        (self.image if kind == "image" else self.submit)(name)
        ctx = self.admission.claim_next()
        self.assertEqual(ctx.request_id, name)
        with self.store.transaction() as db:
            before = self.store.read_receipt(db, kind, "happy", name)
            if wait_deadline:
                due = self.clock() + 2
                when = datetime.fromtimestamp(due, timezone.utc).isoformat()
                before["_scheduling"] = {"workflow_id": "original", "wait_deadline": when}
                self.store.write_receipt(db, kind, "happy", name, before)
            else:
                due = before["_claim_until"]
        # Advance the fixture clock only while inside the real guard's
        # SQLite transaction. A rejected send must also roll back its marker.
        delayed = []
        method = "write_receipt" if at_write else "read_receipt"
        original = getattr(self.store, method)

        def slow(db, row_kind, owner, request, *args, **kwargs):
            result = original(db, row_kind, owner, request, *args, **kwargs)
            if (not delayed and db.in_transaction and row_kind == kind and request == name
                    and (not at_write or args[0].get("_submission_started"))):
                delayed.append(request)
                self.clock.now = due
            return result

        with patch.object(self.store, method, side_effect=slow):
            with self.assertRaisesRegex(AdmissionLost, "WAIT_DEADLINE_EXCEEDED" if wait_deadline else "claim expired"):
                ctx.before_send_with_marker()
        self.assertEqual(delayed, [name])
        current = self.read(kind, "happy", name)
        self.assertFalse(current.get("_submission_started"))
        self.assertFalse(current.get("_turn_reserved"))
        self.assertFalse(current.get("_executing"))
        self.assertNotIn("send_call_started", [e["stage"] for e in current["_execution_timeline"]])
        for key in ("_input_ref", "request_hash", "provider_binding_id"):
            self.assertEqual(current.get(key), before.get(key))
        if wait_deadline:
            self.assertEqual(current.get("error_code"), "WAIT_DEADLINE_EXCEEDED")
            self.assertEqual(current.get("upstream_outcome"), "not_sent")
            from services.workflow_scheduling import group
            with self.store.connect() as db:
                self.assertIsNone(self.store.runtime(db, "workflow_send:" + group(before), None))
            self.assertIsNone(self.admission.claim_next())
        else:
            self.assertEqual(current["status"], "queued")
            self.clock.now += 2
            next_ctx = self.admission.claim_next()
            self.assertEqual(next_ctx.request_id, name)
            self.assertNotEqual(next_ctx.claim, ctx.claim)
            with self.assertRaises(AdmissionLost):
                ctx.before_send()
            next_ctx.before_send()
            self.assertTrue(self.read(kind, "happy", name)["_submission_started"])
        self.assertEqual(self.calls, [])

    def test_text_send_expires_during_final_guard_receipt_read(self):
        self._check_elapsed_guard("text", at_write=False)

    def test_image_send_expires_while_persisting_intent(self):
        self._check_elapsed_guard("image")

    def test_text_send_wait_deadline_crossed_inside_guard_is_durable(self):
        self._check_elapsed_guard("text", wait_deadline=True)

    def test_image_send_wait_deadline_crossed_before_capacity_checks(self):
        self._check_elapsed_guard("image", wait_deadline=True, at_write=False)

    def _check_delayed_send_commit(self, kind):
        name = "slow-commit-" + kind
        (self.image if kind == "image" else self.submit)(name)
        ctx = self.admission.claim_next()
        with self.store.transaction() as db:
            before = self.store.read_receipt(db, kind, "happy", name)
            if kind == "image":
                due = self.clock() + 2
                before["_scheduling"] = {"workflow_id": name,
                    "wait_deadline": datetime.fromtimestamp(due, timezone.utc).isoformat()}
                self.store.write_receipt(db, kind, "happy", name, before)
            else:
                due = before["_claim_until"]
        original = self.store.transaction
        stalled = []

        @contextmanager
        def slow_commit(*args, **kwargs):
            with original(*args, **kwargs) as db:
                yield db
                row = self.store.read_receipt(db, kind, "happy", name)
                if not stalled and row.get("_submission_started"):
                    stalled.append(name)
                    self.clock.now = due

        with patch.object(self.store, "transaction", slow_commit):
            with self.assertRaisesRegex(AdmissionLost, "WAIT_DEADLINE_EXCEEDED" if kind == "image" else "claim expired"):
                ctx.before_send_with_marker()
        self.assertEqual(stalled, [name])
        marked = self.read(kind, "happy", name)
        self.assertTrue(marked["_submission_started"])
        self.assertIn("send_call_started", [e["stage"] for e in marked["_execution_timeline"]])
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        self.assertIsNone(self.admission.claim_next())
        unknown = self.read(kind, "happy", name)
        self.assertEqual(unknown["status"], "unknown" if kind == "text" else "error")
        self.assertEqual(unknown["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
        self.assertTrue(unknown["_submission_started"])
        self.assertEqual(unknown.get("_input_ref"), before.get("_input_ref"))
        self.assertEqual(self.calls, [])

    def test_text_send_commit_itself_crosses_claim_expiry(self):
        self._check_delayed_send_commit("text")

    def test_image_send_commit_itself_crosses_wait_deadline(self):
        self._check_delayed_send_commit("image")

    def test_heartbeat_finishes_on_its_saved_result_without_extending_the_lease(self):
        self.submit("saved-before-exit")
        context = self.admission.claim_next()
        context.before_send()
        self.admission.update_claim(context, status="succeeded", content="done", _turn_reserved=False,
                                    upstream_outcome="completed", _upstream_terminal=True, upstream_unfinished=False)
        saved = self.read("text", "happy", context.request_id)
        self.assertIs(self.admission.renew_claim(context), False)
        self.assertEqual(self.read("text", "happy", context.request_id), saved)
        with self.assertRaises(AdmissionLost):
            context.before_send()
        self.admission.update_claim(context, _claim_id="different")
        with self.assertRaises(AdmissionLost):
            self.admission.renew_claim(context)

    def test_heartbeat_stops_after_image_data_commit_without_assuming_a_text_outcome(self):
        self.image("saved-image")
        context = self.admission.claim_next()
        context.before_send()
        self.admission.update_claim(context, status="success", data=[{"b64_json": "b2s="}],
                                    _turn_reserved=False, upstream_outcome="generated", upstream_unfinished=False)
        saved = self.read("image", "happy", context.request_id)
        self.assertIs(self.admission.renew_claim(context), False)
        self.assertEqual(self.read("image", "happy", context.request_id), saved)
        for inconsistent in ({"data": []}, {"data": [{"b64_json": "b2s="}], "upstream_unfinished": True}):
            self.admission.update_claim(context, **inconsistent)
            with self.assertRaises(AdmissionLost):
                self.admission.renew_claim(context)

    def test_heartbeat_cannot_restart_an_expired_unclaimed_turn(self):
        self.submit("expired-stalled")
        previous = self.admission.claim_next()
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        with self.assertRaises(AdmissionLost):
            self.admission.renew_claim(previous)
        with self.assertRaises(AdmissionLost):
            previous.before_send()
        self.assertEqual(self.calls, [])

    def test_heartbeat_cannot_restart_an_already_sent_unknown_turn(self):
        self.submit("late-receipt")
        claim = self.admission.claim_next()
        result_pending, release = threading.Event(), threading.Event()

        def runner(body, on_cursor):
            current_request.get().before_send()
            self.calls.append(("happy", "late-receipt", body))
            result_pending.set()
            if not release.wait(5):
                raise TimeoutError("test did not release the original response")
            return {"content": "late exact result"}

        self.text.runner = runner
        with ThreadPoolExecutor(max_workers=1) as executor:
            original = executor.submit(self.admission.execute, claim)
            try:
                self.assertTrue(result_pending.wait(2))
                self.clock.now += self.admission.CLAIM_SECONDS + 1
                self.assertIsNone(self.admission.claim_next())
                before = self.read("text", "happy", "late-receipt")
                self.assertEqual(before["status"], "unknown")
                with self.assertRaises(AdmissionLost):
                    self.admission.renew_claim(claim)
                with self.assertRaises(AdmissionLost):
                    claim.before_send()
                self.assertEqual(before, self.read("text", "happy", "late-receipt"))
            finally:
                release.set()
            original.result(timeout=2)
        exact = self.read("text", "happy", "late-receipt")
        self.assertEqual((exact["status"], exact["content"]), ("succeeded", "late exact result"))
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(len(self.calls), 1)

    def test_mixed_model_probe_cannot_hold_the_admission_loop_on_a_busy_account_file(self):
        self.submit("chat")
        self.submit("native")
        self.text._update("happy", "native", _route="codex")
        self.admission.codex = SimpleNamespace()
        with ThreadPoolExecutor(1) as executor:
            with self.accounts.admission_transaction():
                self.assertIsNone(executor.submit(self.admission.claim_next).result(timeout=1.5))
        self.assertEqual(self.admission._next_codex_probe, 0)
        for key in ("chat", "native"):
            row = self.read("text", "happy", key)
            self.assertEqual(row["status"], "queued")
            self.assertFalse(row.get("_submission_started"))
        self.assertFalse(self.calls)

    def test_waiting_image_probe_does_not_consume_refresh_window_on_account_contention(self):
        self.image("queued-image")
        with ThreadPoolExecutor(1) as executor:
            with self.accounts.admission_transaction():
                self.assertFalse(executor.submit(self.admission._refresh_waiting_image_capabilities).result(timeout=1.5))
        self.assertEqual(self.admission._next_image_probe, 0)
        self.assertEqual(self.read("image", "happy", "queued-image")["status"], "queued")

    def test_bound_image_defers_before_backend_if_account_file_locks_after_identity_read(self):
        from services.protocol import conversation
        self.image("image-check")
        context = self.admission.claim_next()
        request = conversation.ConversationRequest(model="gpt-image-2", prompt="fixture",
            client_conversation_id="fixture-image", provider_binding_id="binding-0",
            provider_account_identity="account-0", retain_conversation=True)
        identity_read, next_step = threading.Event(), threading.Event()
        get_identity = self.accounts.get_bound_account_identity

        def identify(binding):
            result = get_identity(binding)
            identity_read.set()
            self.assertTrue(next_step.wait(4))
            return result

        def run():
            with executing(context):
                with self.assertRaises(conversation.ImageGenerationError) as caught:
                    conversation._generate_bound_single_image(request, 1, 1)
                return caught.exception

        with patch.object(conversation, "account_service", self.accounts), \
             patch.object(self.accounts, "get_bound_account_identity", side_effect=identify), \
             patch.object(conversation, "OpenAIBackendAPI") as backend, ThreadPoolExecutor(1) as executor:
            future = executor.submit(run)
            self.assertTrue(identity_read.wait(2))
            with self.accounts.admission_transaction():
                next_step.set()
                error = future.result(timeout=2)
            self.assertEqual(error.code, "CONVERSATION_BINDING_UNAVAILABLE")
            self.assertIs(error.upstream_submitted, False)
            self.assertEqual(error.binding_reason, "account_authority_busy")
            backend.assert_not_called()

    def test_legacy_completed_slot_alone_is_not_an_unsent_image_after_restart(self):
        from services.task_store import original_send_uncertain
        row = {"status": "queued", "data": [], "_submission_started": False,
               "_send_sequence": 0, "upstream_outcome": "not_submitted"}
        self.assertFalse(original_send_uncertain("image", row))
        self.assertTrue(original_send_uncertain("image", {**row, "_completed_slot": 0}))

    def test_second_image_binding_failure_cannot_make_the_first_generation_unsent(self):
        from services.protocol.conversation import ImageGenerationError
        sends = []
        def generate(payload):
            ctx = current_request.get()
            self.admission.update_claim(ctx, _expected_sends=2)
            ctx.image_slot(0)
            ctx.before_send()
            sends.append(ctx.request_id)
            ctx.image_slot_complete(0)
            ctx.image_slot(1)
            error = ImageGenerationError("catalog busy before second image",
                provider_binding_id=payload["provider_binding_id"],
                provider_account_identity=payload["provider_account_identity"],
                code="CONVERSATION_BINDING_UNAVAILABLE", upstream_submitted=False)
            error.binding_reason = "account_authority_busy"
            raise error

        self.images = ImageTaskService(self.root / "image_tasks.json", admission=self.admission,
                                       store=self.store, generation_handler=generate)
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        self.image("partial")
        ctx = self.admission.claim_next()
        self.admission.execute(ctx)
        saved = ctx.receipt()
        self.assertEqual(sends, ["partial"])
        self.assertEqual(saved["_completed_slot"], 0)
        self.assertEqual(saved["_last_sent_sequence"], 0)
        self.assertEqual(saved["upstream_outcome"], "unknown")
        self.assertEqual(saved["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
        self.assertTrue(saved["_submission_started"])
        self.assertNotEqual(saved["status"], "queued")
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(sends, ["partial"])

    def test_locked_image_binding_releases_its_worker_and_daemon_resumes_same_request_once(self):
        from services.protocol import conversation
        from queue import Queue
        # Use elapsed wall time for both the busy lock and the no-send backoff.
        self.admission.clock = time.time
        identity_read, proceed = threading.Event(), threading.Event()
        attempts, sent, finished = [], [], Queue()
        get_identity = self.accounts.get_bound_account_identity

        def identify(binding):
            value = get_identity(binding)
            identity_read.set()
            assert proceed.wait(5)
            return value

        def generate(payload):
            ctx = current_request.get()
            attempts.append((ctx.request_id, ctx.claim, payload["provider_account_identity"]))
            if len(attempts) == 1:
                request = conversation.ConversationRequest(model="gpt-image-2", prompt="fixture",
                    client_conversation_id="fixture-image", provider_binding_id=payload["provider_binding_id"],
                    provider_account_identity=payload["provider_account_identity"], retain_conversation=True)
                return conversation._generate_bound_single_image(request, 1, 1)
            ctx.before_send()
            sent.append(ctx.request_id)
            return {"data": [{"b64_json": "aGVsbG8="}], "_provider_binding_id": payload["provider_binding_id"],
                    "_provider_account_identity": payload["provider_account_identity"],
                    "_conversation_id": "original", "_parent_message_id": "complete"}

        self.images = ImageTaskService(self.root / "image_tasks.json", admission=self.admission,
                                       store=self.store, generation_handler=generate)
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        execute = self.admission.execute
        def observe(ctx):
            execute(ctx)
            finished.put(ctx.receipt())
        self.admission.execute = observe
        self.image("original")
        with patch.object(conversation, "account_service", self.accounts), \
             patch.object(self.accounts, "get_bound_account_identity", side_effect=identify), \
             patch.object(conversation, "OpenAIBackendAPI") as backend:
            try:
                self.admission.start()
                self.assertTrue(identity_read.wait(4))
                with self.accounts.admission_transaction():
                    proceed.set()
                    waiting = finished.get(timeout=3)
                    self.assertEqual(waiting["status"], "queued")
                    self.assertFalse(waiting.get("_submission_started"))
                    self.assertFalse(waiting.get("_executing"))
                    self.assertFalse(waiting.get("_turn_reserved"))
                    self.assertFalse(sent)
                saved = finished.get(timeout=6)
                self.assertEqual(saved["status"], "success")
                self.assertEqual(saved["data"], [{"b64_json": "aGVsbG8="}])
                self.assertEqual(sent, ["original"])
                self.assertEqual([a[0] for a in attempts], ["original", "original"])
                self.assertEqual(attempts[0][2], attempts[1][2])
                self.assertNotEqual(attempts[0][1], attempts[1][1])
                backend.assert_not_called()
            finally:
                proceed.set()
                self.admission.stop()
                if self.admission._recovery_thread is not None:
                    self.admission._recovery_thread.join(2)

    def test_busy_image_capability_preflight_returns_to_send_fence_without_holding_the_worker(self):
        self.image("preflight-image")
        ctx = self.admission.claim_next()
        with ThreadPoolExecutor(1) as executor:
            with self.accounts.admission_transaction():
                self.assertIsNone(executor.submit(ctx.image_capability_refresh).result(timeout=1.5))
                with self.assertRaises(AdmissionLost):
                    executor.submit(ctx.before_send).result(timeout=1.5)
        waiting = ctx.receipt()
        self.assertFalse(waiting.get("_submission_started"))
        self.assertEqual(waiting["waiting"]["reasons"], ["account_authority_busy"])
        self.assertIsNone(self.admission.claim_next())
        self.clock.now += 2  # Respect the original no-send deferral.
        resumed = self.admission.claim_next()
        self.assertEqual(resumed.request_id, ctx.request_id)
        self.assertNotEqual(resumed.claim, ctx.claim)

    def test_daemon_reclaims_expired_unsent_after_account_lock_opens_without_consumer_poll(self):
        self.submit("interrupted")
        stale = self.admission.claim_next()
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        self.submit("following")
        ended = {key: threading.Event() for key in ("interrupted", "following")}
        busy = threading.Event()
        execute = self.admission.execute

        def observe(context):
            try:
                execute(context)
            finally:
                ended[context.request_id].set()

        def log(entry):
            if entry.get("reason") == "account_authority_busy":
                busy.set()

        with patch.object(self.admission, "execute", side_effect=observe), \
                patch.object(self.admission, "_start_image_capability_refresh", return_value=None), \
                patch("services.pool_admission.logger.warning", side_effect=log):
            try:
                with self.accounts.admission_transaction():
                    self.admission.start()
                    self.assertTrue(busy.wait(2))
                    self.assertEqual(self.calls, [])
                # No wake, claim or public task read. Only the normal daemon runs.
                for event in ended.values():
                    self.assertTrue(event.wait(5))
            finally:
                self.admission.stop()
                if self.admission._recovery_thread is not None:
                    self.admission._recovery_thread.join(2)
        with self.assertRaises(AdmissionLost):
            stale.before_send()
        self.assertEqual([entry[1] for entry in self.calls], ["interrupted", "following"])
        for key in ended:
            self.assertEqual(self.read("text", "happy", key)["status"], "succeeded")

    def test_late_image_after_heartbeat_exhaustion_keeps_original_without_new_send(self):
        pending, release, exhausted = threading.Event(), threading.Event(), threading.Event()
        sends = []

        def generate(payload):
            context = current_request.get()
            context.before_send()
            sends.append(context.request_id)
            pending.set()
            if not release.wait(6):
                raise TimeoutError("test did not release the late image")
            return {"data": [{"b64_json": "aGVsbG8="}],
                    "_provider_binding_id": payload["provider_binding_id"],
                    "_provider_account_identity": payload["provider_account_identity"],
                    "_conversation_id": "chat-late", "_parent_message_id": "image-final"}

        def log(entry):
            if entry.get("stage") == "claim_heartbeat_exhausted":
                exhausted.set()

        self.images = ImageTaskService(self.root / "image_tasks.json", admission=self.admission,
                                       store=self.store, generation_handler=generate)
        self.admission.register("image", lambda ctx, body: self.images._run_task(
            ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        self.image("image-late")
        with patch.object(self.admission, "CLAIM_SECONDS", .3), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS", .02), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_RETRY_SECS", .01), \
                patch("services.pool_admission.logger.warning", side_effect=log), \
                ThreadPoolExecutor(max_workers=1) as executor:
            claim = self.admission.claim_next()
            worker = executor.submit(self.admission.execute, claim)
            try:
                self.assertTrue(pending.wait(2))
                with self.store.transaction():
                    self.assertTrue(exhausted.wait(2))
                self.clock.now += 1
                self.assertIsNone(self.admission.claim_next())
                unknown = self.read("image", "happy", "image-late")
                self.assertEqual(unknown["status"], "error")
                self.assertEqual(unknown["error_code"], "CONVERSATION_OUTCOME_UNKNOWN")
                self.assertTrue(unknown["_submission_started"])
                with self.assertRaises(AdmissionLost):
                    self.admission.renew_claim(claim)
                with self.assertRaises(AdmissionLost):
                    claim.before_send()
                self.assertEqual(self.read("image", "happy", "image-late"), unknown)
            finally:
                release.set()
            worker.result(timeout=2)
        saved = self.read("image", "happy", "image-late")
        self.assertEqual((saved["status"], saved["data"]), ("success", [{"b64_json": "aGVsbG8="}]))
        self.assertEqual(saved["_input_ref"], unknown["_input_ref"])
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(sends, ["image-late"])

    def test_external_account_replacement_aborts_both_claim_and_send(self):
        peer, _, _ = build(self.root, self.clock)
        self.submit("peer-disabled")
        snapshot = self.admission._snapshot

        def disable(*args, **kwargs):
            result = snapshot(*args, **kwargs)
            peer.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
            return result

        with patch.object(self.admission, "_snapshot", side_effect=disable):
            self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.read("text", "happy", "peer-disabled")["status"], "queued")
        self.assertIsNone(self.admission.claim_next())
        peer.update_account("fixture-token-0", {"managed_disabled": False, "status": "正常"}, quiet=True)
        claim = self.admission.claim_next()
        preload = self.admission._read_account_authority

        def disable_before_writer():
            old = preload()
            peer.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
            return old

        with patch.object(self.admission, "_read_account_authority", side_effect=disable_before_writer), \
                self.assertRaisesRegex(AdmissionLost, "account authority busy"):
            claim.before_send()
        current = self.read("text", "happy", "peer-disabled")
        self.assertFalse(current["_submission_started"])
        self.assertEqual(current["status"], "queued")
        self.clock.now += 2
        self.assertIsNone(self.admission.claim_next())
        self.assertEqual(self.calls, [])

    def _exercise_busy_account_writer(self, stage):
        self.write_accounts(2)
        self.submit("still-active")
        active = self.admission.claim_next()
        self.submit("contender", owner="second")
        sending = self.admission.claim_next() if stage.startswith("send") else None
        if stage.startswith("send"):
            self.assertIsNotNone(sending)
        # Freeze the account authority at each acquisition independently, using
        # the real AccountStateLock, its file lock and a separate SQLite writer.
        at_guard, locked = threading.Event(), threading.Event()
        guard = self.accounts.admission_transaction()
        take = guard.acquire
        nth = 2 if stage in ("commit", "send-commit") else 1

        def intercept(*args, **kwargs):
            nonlocal nth
            if threading.current_thread().name.startswith("contender"):
                nth -= 1
                if nth == 0:
                    at_guard.set()
                    self.assertTrue(locked.wait(2))
            return take(*args, **kwargs)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="contender") as executor, \
                patch.object(guard, "acquire", side_effect=intercept):
            collision = executor.submit(sending.before_send if sending else self.admission.claim_next)
            self.assertTrue(at_guard.wait(2))
            with guard:
                locked.set()
                self.admission.renew_claim(active, busy_timeout_secs=.5)
                if sending:
                    with self.assertRaisesRegex(AdmissionLost, "account authority busy"):
                        collision.result(timeout=1)
                else:
                    self.assertIsNone(collision.result(timeout=1))
                waiting = self.read("text", "second", "contender")
                self.assertEqual(waiting["status"], "queued")
                self.assertFalse(waiting.get("_submission_started"))
                if sending:
                    self.assertEqual(waiting["waiting"]["reasons"], ["account_authority_busy"])
                self.assertEqual(self.calls, [])
        self.clock.now += 2
        picked = self.admission.claim_next()
        self.assertEqual((picked.request_id, picked.owner), ("contender", "second"))
        if sending:
            self.assertNotEqual(picked.claim, sending.claim)
            with self.assertRaises(AdmissionLost):
                sending.before_send()
        self.admission.execute(active)
        self.admission.execute(picked)
        self.assertEqual([entry[1] for entry in self.calls], ["still-active", "contender"])
        self.assertIsNone(self.admission.claim_next())

    def test_busy_account_reader_releases_writer_before_planning(self):
        self._exercise_busy_account_writer("plan")

    def test_busy_account_reader_releases_writer_before_claim_commit(self):
        self._exercise_busy_account_writer("commit")

    def test_busy_account_reader_releases_writer_at_final_send_guard(self):
        self._exercise_busy_account_writer("send")

    def test_busy_account_reader_releases_writer_at_send_recheck(self):
        self._exercise_busy_account_writer("send-commit")

    def test_text_progress_and_image_writers_keep_their_place_against_later_claims(self):
        # Text, image and admission can hold separate handles to one store.
        # Stall just before SQLite acquires its native lock to make the race
        # deterministic. Readers and an unrelated store must remain free.
        self.submit("progress")
        self.image("progress-image")
        self.store.initialize()
        for service, persist in (
            (self.text, lambda: self.text._update("happy", "progress", conversation_id="read-original")),
            (self.images, lambda: self.images._update_task("happy:progress-image", conversation_id="image-original")),
        ):
            with self.subTest(writer=type(service).__name__):
                reached, release = threading.Event(), threading.Event()
                original = service.store._connect
                def held(**kwargs):
                    db = original(**kwargs)
                    if threading.current_thread().name.startswith("pending-result"):
                        def trace(sql):
                            if sql == "BEGIN IMMEDIATE":
                                reached.set()
                                release.wait(4)
                        db.set_trace_callback(trace)
                    return db

                peer = TaskStore(self.store.path)
                peer.initialize()
                with patch.object(service.store, "_connect", side_effect=held), ThreadPoolExecutor(
                        1, thread_name_prefix="pending-result") as workers:
                    future = workers.submit(persist)
                    try:
                        self.assertTrue(reached.wait(2))
                        with self.store.connect() as db:
                            self.assertEqual(db.execute("SELECT 1").fetchone()[0], 1)
                        with TaskStore(self.root / "other.sqlite3").transaction(busy_timeout_secs=.2) as other:
                            self.assertEqual(other.execute("SELECT 1").fetchone()[0], 1)
                        from services.task_store import LocalWriterBusy
                        with self.assertRaises(LocalWriterBusy):
                            with peer.transaction(busy_timeout_secs=.05):
                                self.fail("a different handle overtook an earlier writer")
                    finally:
                        release.set()
                    future.result(timeout=2)
                with peer.transaction(busy_timeout_secs=.3) as db:
                    self.assertEqual(db.execute("SELECT 1").fetchone()[0], 1)
        self.assertEqual(self.read("text", "happy", "progress")["conversation_id"], "read-original")
        self.assertEqual(self.read("image", "happy", "progress-image")["conversation_id"], "image-original")

    def test_pending_receipt_writer_precedes_later_admission_without_blocking_reads(self):
        # SQLite's busy handler sleeps between polls. A later admission can
        # otherwise repeatedly win the gap before a waiting receipt retries.
        before_begin, release, later, overtook = (threading.Event() for _ in range(4))
        original = self.store._connect
        order = []
        first = threading.local()

        def observed(**kwargs):
            db = original(**kwargs)
            if getattr(first, "saving", False):
                def trace(statement):
                    if statement == "BEGIN IMMEDIATE":
                        before_begin.set()
                        release.wait(3)
                db.set_trace_callback(trace)
            return db

        def write(saving):
            first.saving = saving
            if not saving:
                later.set()
            with self.store.transaction() as db:
                order.append("receipt" if saving else "plan")
                if not saving and not release.is_set():
                    overtook.set()
                self.store.set_runtime(db, "test-writer", order)

        self.store.initialize()
        with patch.object(self.store, "_connect", side_effect=observed), ThreadPoolExecutor(2) as workers:
            save = workers.submit(write, True)
            try:
                self.assertTrue(before_begin.wait(2))
                plan = workers.submit(write, False)
                self.assertTrue(later.wait(2))
                with self.store.connect() as reader:
                    self.assertIsNone(self.store.runtime(reader, "test-writer"))
                self.assertFalse(overtook.wait(.15))
                # The first writer is descheduled before SQLite has the lock.
                # Even an expired wait must not jump ahead into that gap.
                import sqlite3
                with self.assertRaises(sqlite3.OperationalError) as timed_out:
                    with self.store.transaction(busy_timeout_secs=.02):
                        self.fail("an expired waiter overtook the earlier receipt")
                self.assertTrue(self.admission._sqlite_lock_contention(timed_out.exception))
            finally:
                release.set()
            save.result(3)
            plan.result(3)
        self.assertEqual(order, ["receipt", "plan"])

    def test_local_write_deadline_keeps_sqlite_busy_and_releases_turn_after_rollback(self):
        import sqlite3
        with ThreadPoolExecutor(1) as worker:
            def waiting():
                with self.store.transaction(busy_timeout_secs=.03):
                    self.fail("concurrent write during original transaction")
            with self.assertRaisesRegex(ValueError, "fixture rollback"):
                with self.store.transaction() as db:
                    self.store.set_runtime(db, "test-writer", ["discard"])
                    with self.assertRaises(sqlite3.OperationalError) as failed:
                        worker.submit(waiting).result(2)
                    self.assertTrue(self.admission._sqlite_lock_contention(failed.exception))
                    raise ValueError("fixture rollback")
            with self.store.transaction(busy_timeout_secs=.3) as db:
                self.assertIsNone(self.store.runtime(db, "test-writer"))

    def test_delayed_start_and_slow_commit_do_not_add_a_second_heartbeat_interval(self):
        self.submit("late-start")
        claim = self.admission.claim_next()
        done = threading.Event()
        duration = self.admission.CLAIM_SECONDS
        self.clock.now += duration * .75
        waits = []
        until = []
        transaction = self.store.transaction

        @contextmanager
        def slow_commit(**kwargs):
            with transaction(**kwargs) as db:
                yield db
                if not until:
                    self.clock.now += duration * .75
            until.append(claim.receipt()["_claim_until"])

        def advance(seconds):
            waits.append(seconds)
            if len(waits) == 3:
                done.set()
            self.clock.now += seconds
            return done.is_set()

        offset = time.monotonic() - self.clock.now
        timer = SimpleNamespace(monotonic=lambda: offset + self.clock.now)
        with patch.object(done, "wait", advance), patch.object(self.store, "transaction", slow_commit), \
                patch("services.pool_admission.time", timer):
            heart = self.admission._start_claim_heartbeat(claim, done, name="delayed-lease")
            heart.join(2)
            done.set()
            self.assertFalse(heart.is_alive())
        self.assertEqual(len(until), 2)
        self.assertEqual(waits[:2], [0, 0])
        self.assertAlmostEqual(waits[2], duration / 3)
        self.assertEqual(until[1] - until[0], duration * .75)
        self.assertEqual(claim.receipt()["_claim_id"], claim.claim)
        self.assertFalse(claim.receipt()["_submission_started"])

    def test_renewal_keeps_fifo_place_until_its_lease_budget_instead_of_rejoining(self):
        # The scheduler loads many waiting receipts in one transaction. A later
        # writer must not overtake a heartbeat on each short SQLite retry tick.
        self.submit("fifo-live")
        peer = TaskStore(self.store.path)
        peer.initialize()
        done = threading.Event()
        order = peer._local_order

        def wait_for_place(count):
            until = time.monotonic() + 2
            while time.monotonic() < until:
                with order.condition:
                    if len(order.turns) >= count:
                        return
                time.sleep(.001)
            self.fail("writer did not join the original database queue")

        def later_reader():
            with peer.transaction() as db:
                return peer.read_receipt(db, "text", "happy", "fifo-live")

        with patch.object(self.admission, "CLAIM_SECONDS", 1.2), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS", .04), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_RETRY_SECS", .01), \
                ThreadPoolExecutor(1) as workers:
            claim = self.admission.claim_next()
            self.clock.now += .4
            with self.store.transaction():
                heart = self.admission._start_claim_heartbeat(claim, done, name="fifo-lease")
                self.addCleanup(done.set)
                wait_for_place(2)
                later = workers.submit(later_reader)
                wait_for_place(3)
                time.sleep(.12)
            try:
                row = later.result(timeout=2)
                self.assertEqual(row["_claim_id"], claim.claim)
                self.assertEqual(row["_claim_until"], self.clock.now + 1.2)
                self.assertFalse(row["_submission_started"])
            finally:
                done.set()
                heart.join(2)
        self.assertFalse(heart.is_alive())
        self.assertFalse(order.turns)
        self.admission.execute(claim)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.read("text", "happy", "fifo-live")["status"], "succeeded")

    def test_scheduled_renewal_cannot_extend_a_claim_that_expires_in_the_local_queue(self):
        self.submit("local-expiry")
        claim = self.admission.claim_next()
        original = claim.receipt()
        order = self.store._local_order
        self.clock.now = original["_claim_until"] - .05
        with ThreadPoolExecutor(1) as workers:
            with self.store.transaction():
                deadline = time.monotonic() + 3
                renewal = workers.submit(self.admission.renew_claim, claim,
                                          writer_deadline=deadline, busy_timeout_secs=.02)
                while time.monotonic() < deadline:
                    with order.condition:
                        if len(order.turns) == 2:
                            break
                    time.sleep(.002)
                else:
                    self.fail("renewal never waited for the local writer")
                self.clock.now += .1
            with self.assertRaises(AdmissionLost):
                renewal.result(timeout=1)
        self.assertEqual(self.read("text", "happy", claim.request_id), original)
        with self.assertRaises(AdmissionLost):
            claim.before_send()
        self.assertFalse(self.calls)
        deferred = self.read("text", "happy", claim.request_id)
        self.assertFalse(deferred["_submission_started"])
        self.assertEqual(deferred["status"], "queued")
        self.assertIsNone(self.admission.claim_next())
        self.clock.now = deferred["waiting"]["next_check_at"]
        current = self.admission.claim_next()
        self.assertEqual(current.request_id, claim.request_id)
        self.assertNotEqual(current.claim, claim.claim)
        self.admission.execute(current)
        self.assertEqual(len(self.calls), 1)

    def test_live_renewal_can_finish_before_unstarted_admission_scan(self):
        self.submit("same-owner")
        claim = self.admission.claim_next()
        self.assertTrue(claim)
        original = self.admission._snapshot
        self.clock.now += 20
        order = self.store._local_order
        observed = []

        def slow_scan(*args, **kwargs):
            observed.append(self.store.read_receipt(kwargs["db"], "text", "happy", claim.request_id)["_claim_until"])
            self.clock.now += 12  # The scan lasts longer than the remaining 10s.
            return original(*args, **kwargs)

        def renew():
            return self.admission.renew_claim(claim, writer_deadline=time.monotonic() + 5)

        def queued(n):
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                with order.condition:
                    if len(order.turns) == n:
                        return
                time.sleep(.002)
            self.fail("writer did not reach the local queue")

        with patch.object(self.admission, "_snapshot", side_effect=slow_scan), ThreadPoolExecutor(2) as pool:
            with self.store.transaction():
                planner = pool.submit(self.admission.claim_next)
                queued(2)
                heartbeat = pool.submit(renew)
                queued(3)
            self.assertTrue(heartbeat.result(timeout=5))
            self.assertIsNone(planner.result(timeout=5))
        self.assertEqual(len(observed), 1)
        row = self.read("text", "happy", claim.request_id)
        self.assertEqual(row["_claim_id"], claim.claim)
        self.assertEqual(observed[0], row["_claim_until"])
        self.assertGreater(row["_claim_until"], self.clock())
        self.assertFalse(row["_submission_started"])
        self.assertFalse(self.calls)

    def test_renewals_never_pass_a_pending_control_write_or_starve_a_plan(self):
        order = self.store._local_order
        calls = []

        def write(name, role):
            with self.store.transaction(writer_role=role, writer_deadline=time.monotonic() + 5):
                calls.append(name)

        def queue(pool, name, role, count):
            job = pool.submit(write, name, role)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                with order.condition:
                    if len(order.turns) == count:
                        return job
                time.sleep(.002)
            self.fail("writer did not reach the local queue")

        with ThreadPoolExecutor(5) as pool:
            with self.store.transaction():
                jobs = [queue(pool, name, role, i + 2) for i, (name, role) in enumerate([
                    ("older", "plan"), ("pause", "ordinary"), ("next", "plan"),
                    ("text", "renew"), ("image", "renew")])]
            for job in jobs:
                job.result(timeout=5)
            self.assertEqual(calls, ["older", "pause", "text", "image", "next"])
            with self.store.transaction(writer_role="renew", writer_deadline=time.monotonic() + 5):
                pending = queue(pool, "due", "plan", 2)
                later = queue(pool, "late", "renew", 3)
            pending.result(timeout=5)
            later.result(timeout=5)
            self.assertEqual(calls[-2:], ["due", "late"])
        self.assertFalse(order.turns)

    def test_queued_text_and_image_renewals_keep_ownership_and_cancel_individually(self):
        self.write_accounts(3)
        self.admission.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 2,
                                           "codex_max_concurrency": 4}
        for i in range(3):
            self.image(f"busy-img-{i}")
        claims = [self.admission.claim_next() for _ in range(3)]
        for i in range(6):
            self.submit(f"busy-text-{i}")
        claims.extend(self.admission.claim_next() for _ in range(6))
        self.assertEqual([c.kind for c in claims], ["image"] * 3 + ["text"] * 6)
        old = [c.receipt() for c in claims]
        self.clock.now += 10
        finished = threading.Event()
        order = self.store._local_order
        with ThreadPoolExecutor(len(claims)) as workers:
            with self.store.transaction() as db:
                deadline = time.monotonic() + 5
                pending = [workers.submit(self.admission.renew_claim, c, busy_timeout_secs=.02,
                                          writer_deadline=deadline, cancelled=finished if i == 0 else None)
                           for i, c in enumerate(claims)]
                while time.monotonic() < deadline:
                    with order.condition:
                        if len(order.turns) == len(claims) + 1:
                            break
                    time.sleep(.002)
                else:
                    self.fail("text and image renewals were not waiting together")
                finished.set()
                from services.task_store import LocalWriterBusy
                with self.assertRaises(LocalWriterBusy):
                    pending[0].result(timeout=1)
                # Reassign one different turn before the old heartbeat reaches
                # the writer. A stale owner must never extend the replacement.
                replaced = dict(old[1], _claim_id="new-image-owner")
                self.store.write_receipt(db, "image", "happy", claims[1].request_id, replaced)
                time.sleep(.06)
                self.assertTrue(all(not job.done() for job in pending[1:]))
            with self.assertRaises(AdmissionLost):
                pending[1].result(timeout=1)
            self.assertTrue(all(job.result(timeout=2) for job in pending[2:]))
        self.assertFalse(order.turns)
        for i, c in enumerate(claims):
            saved = self.read(c.kind, "happy", c.request_id)
            expected = (old[0] if i == 0 else replaced if i == 1
                        else dict(old[i], _claim_until=self.clock.now + self.admission.CLAIM_SECONDS))
            self.assertEqual(saved, expected)
        with self.assertRaises(AdmissionLost):
            claims[1].before_send()
        self.assertFalse(self.calls)

    def test_admitted_text_starts_in_claim_and_rechecks_without_a_second_writer(self):
        self.submit("one-start", source="internal:listing",
                    product_work={"product_ref": "one-start", "step_ref": "copy"})
        claim = self.admission.claim_next()
        started = self.clock()
        self.clock.now += 2
        runner = self.text.runner
        preparations = []
        with patch.object(self.text.store, "transaction", wraps=self.text.store.transaction) as writer:
            def prepare(body, on_cursor):
                preparations.append((writer.call_count, claim.receipt().get("started_at")))
                return runner(body, on_cursor)
            self.text.runner = prepare
            self.admission.execute(claim)
        self.assertEqual(preparations, [(0, started)])
        self.assertEqual(claim.receipt()["started_at"], started)
        self.assertEqual(claim.receipt()["status"], "succeeded")
        self.assertEqual(len(self.calls), 1)

    def test_admitted_text_rechecks_hold_status_and_claim_before_preparation(self):
        self.submit("stop-before-prepare")
        claim = self.admission.claim_next()
        original = claim.receipt()
        body = {"_admission_claim": claim.claim}
        with patch.object(self.text, "runner") as runner:
            for change in ({"_send_hold": True}, {"status": "queued"}, {"_claim_id": "other"}):
                with self.subTest(change=change):
                    with self.store.transaction() as db:
                        self.store.write_receipt(db, "text", claim.owner, claim.request_id, {**original, **change})
                    with patch.object(self.text.store, "transaction", wraps=self.text.store.transaction) as writer:
                        self.text._run(claim.owner, claim.request_id, body)
                    runner.assert_not_called()
                    writer.assert_not_called()
                    self.assertEqual(claim.receipt(), {**original, **change})

    def test_recording_progress_does_not_replan_but_a_real_turn_release_wakes_waiters(self):
        self.submit("progress-only", source="internal:listing",
                    product_work={"product_ref": "progress-product", "step_ref": "progress-copy"})
        claim = self.admission.claim_next()
        claim.before_send()
        self.admission._event.clear()
        before = self.admission.capacity_generation()
        stages = ["send_call_started", "response_headers_received", "first_output", "stream_finished"]
        for stage in stages:
            claim.record_stage(stage)
        saved = claim.receipt()
        self.assertEqual([entry["stage"] for entry in saved["_execution_timeline"][-4:]], stages)
        self.assertTrue(saved["_turn_reserved"])
        self.assertEqual(self.admission.capacity_generation(), before)
        self.assertFalse(self.admission._event.is_set())
        claim.terminal(True)
        self.assertFalse(claim.receipt()["_turn_reserved"])
        self.assertEqual(claim.receipt()["_execution_timeline"][-1]["stage"], "upstream_terminal")
        self.assertTrue(self.admission._event.is_set())
        self.assertEqual(self.admission.capacity_generation(), before + 1)
        self.admission._event.clear()
        self.admission.update_claim(claim, _execution_timeline=claim.receipt()["_execution_timeline"],
                                    _executing=False)
        self.assertTrue(self.admission._event.is_set())
        self.assertEqual(self.admission.capacity_generation(), before + 2)

    def test_claim_renewal_does_not_publish_a_new_product_turn_or_wake_the_planner(self):
        self.submit("lease-only", source="internal:listing",
                    product_work={"product_ref": "lease-product", "step_ref": "lease-source"})
        claim = self.admission.claim_next()
        before = self.read("text", "happy", "lease-only")
        generation = self.admission.capacity_generation()
        changes = []
        self.clock.now += 3
        with self.store.product_changes("happy", "internal:listing", changes.append):
            self.assertTrue(self.admission.renew_claim(claim))
            self.assertEqual(changes, [])
            self.assertEqual(self.admission.capacity_generation(), generation)
            after = self.read("text", "happy", "lease-only")
            self.assertEqual(after.pop("_claim_until"), before.pop("_claim_until") + 3)
            self.assertEqual(after, before)
            self.admission.execute(claim)
        self.assertTrue(changes)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.read("text", "happy", "lease-only")["status"], "succeeded")

    def test_persistent_sqlite_contention_stops_heartbeat_and_fences_old_executor(self):
        # Bypass the process-wide turn queue as a separate SQLite writer would.
        @contextmanager
        def external_writer():
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                yield

        self._check_persistent_writer_contention(external_writer(), local=False)

    def test_local_queue_timeout_also_stops_heartbeat_and_fences_old_executor(self):
        for holder in (self.store, TaskStore(self.store.path)):
            with self.subTest(same_instance=holder is self.store):
                self._check_persistent_writer_contention(holder.transaction(), local=True,
                                                         name=f"local-{len(self.calls)}")

    def _check_persistent_writer_contention(self, holder, *, local, name="one-original"):
        sent_before = len(self.calls)
        self.submit(name)
        claim = self.admission.claim_next()
        done = threading.Event()
        with patch.object(self.admission, "CLAIM_SECONDS", .18), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS", .01), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_RETRY_SECS", .01), \
                patch("services.pool_admission.logger.warning") as logged, holder:
            heart = self.admission._start_claim_heartbeat(claim, done, name="held-writer")
            try:
                heart.join(1)
                self.assertFalse(heart.is_alive(), "a blocked writer must not cause endless retries")
                events = [entry.args[0] for entry in logged.call_args_list]
                self.assertEqual([e["stage"] for e in events],
                                 ["claim_heartbeat_failed", "claim_heartbeat_exhausted"])
                if local:
                    self.assertTrue(all(e["error_type"] == "LocalWriterBusy" and "sqlite_errorcode" not in e
                                        for e in events))
                else:
                    self.assertTrue(all(e["sqlite_errorcode"] == 5 for e in events))
                self.assertNotIn(name, str(events))
            finally:
                done.set()
                heart.join(1)
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        recovered = self.admission.claim_next()
        self.assertEqual(recovered.request_id, claim.request_id)
        self.assertNotEqual(recovered.claim, claim.claim)
        with self.assertRaises(AdmissionLost):
            claim.before_send()
        self.admission.execute(recovered)
        self.assertEqual(len(self.calls), sent_before + 1)

    def test_claim_renewal_uses_writer_acquisition_time_after_sqlite_contention(self):
        self.submit("heartbeat-contention")
        context = self.admission.claim_next()
        with self.store.connect() as db:
            before = self.store.read_receipt(db, "text", "happy", "heartbeat-contention")
        original = {key: before.get(key) for key in (
            "request_hash", "_input_ref", "provider_binding_id", "provider_account_identity",
            "client_conversation_id", "request_message_id",
        )}
        holder = self.store._connect()
        holder.execute("BEGIN IMMEDIATE")
        started, finished, errors = threading.Event(), threading.Event(), []

        def renew():
            started.set()
            try:
                self.admission.renew_claim(context)
            except BaseException as exc:
                errors.append(exc)
            finally:
                finished.set()

        worker = threading.Thread(target=renew)
        worker.start()
        try:
            self.assertTrue(started.wait(1))
            time.sleep(.05)
            self.assertFalse(finished.is_set(), "renewal must wait for the real SQLite writer")
            self.clock.now += self.admission.CLAIM_SECONDS + 1
            holder.commit()
        finally:
            if holder.in_transaction:
                holder.rollback()
            holder.close()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        with self.store.connect() as db:
            renewed = self.store.read_receipt(db, "text", "happy", "heartbeat-contention")
        self.assertEqual(renewed["_claim_id"], context.claim)
        self.assertEqual(renewed["_claim_until"], self.clock() + self.admission.CLAIM_SECONDS)
        self.assertEqual({key: renewed.get(key) for key in original}, original)
        # The strict send guard sees the fresh writer-time lease. No handler or
        # upstream POST runs as part of a heartbeat renewal.
        context.before_send()
        self.assertEqual(self.calls, [])
        with self.store.connect() as db:
            guarded = self.store.read_receipt(db, "text", "happy", "heartbeat-contention")
        self.assertTrue(guarded["_submission_started"])
        self.assertEqual({key: guarded.get(key) for key in original}, original)

    def test_busy_heartbeat_retries_real_sqlite_timeout_and_allows_exactly_one_send(self):
        self.submit("heartbeat-busy")
        context = self.admission.claim_next()
        holders = []
        busy_seen, renewed = threading.Event(), threading.Event()
        renew = self.admission.renew_claim

        def observed_renew(ctx, **kwargs):
            result = renew(ctx, **kwargs)
            renewed.set()
            return result

        def runner(body, on_cursor):
            # The normal handler has reached its external-call boundary. Hold
            # the writer only now, so this is the real heartbeat contention,
            # rather than blocking initial handler bookkeeping.
            holder = self.store._connect()
            holders.append(holder)
            holder.execute("BEGIN IMMEDIATE")
            try:
                self.assertTrue(busy_seen.wait(2), "real SQLite writer timeout was not observed")
                holder.commit()
                self.assertTrue(renewed.wait(2), "heartbeat must retry after the short writer timeout")
            finally:
                if holder.in_transaction:
                    holder.rollback()
                holder.close()
            current_request.get().before_send()
            self.calls.append(("happy", "heartbeat-busy", body))
            return {"content": "done"}

        def capture(entry):
            if entry.get("stage") == "claim_heartbeat_failed":
                busy_seen.set()

        self.text.runner = runner
        # This case measures retry after a real 10 ms SQLite timeout. Give
        # the writer thread time to wake and release it within the test lease.
        with patch.object(self.admission, "CLAIM_SECONDS", .3), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS", .01), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_RETRY_SECS", .01), \
                patch.object(self.admission, "renew_claim", side_effect=observed_renew), \
                patch("services.pool_admission.logger.warning", side_effect=capture):
            self.admission.execute(context)
        self.assertTrue(busy_seen.is_set())
        self.assertTrue(renewed.is_set())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.read("text", "happy", "heartbeat-busy")["status"], "succeeded")

    def test_recovery_heartbeat_retries_after_real_sqlite_timeout_without_sending(self):
        self.image("recovery-heartbeat")
        context = self.admission.claim_next()
        holders = []
        busy_seen, renewed = threading.Event(), threading.Event()
        renew = self.admission.renew_claim

        def observed_renew(ctx, **kwargs):
            result = renew(ctx, **kwargs)
            renewed.set()
            return result

        def recover():
            holder = self.store._connect()
            holders.append(holder)
            holder.execute("BEGIN IMMEDIATE")
            try:
                self.assertTrue(busy_seen.wait(2), "recovery heartbeat did not hit the held writer")
                holder.commit()
                self.assertTrue(renewed.wait(2), "recovery heartbeat did not retry")
            finally:
                if holder.in_transaction:
                    holder.rollback()
                holder.close()

        def capture(entry):
            if entry.get("stage") == "claim_heartbeat_failed":
                busy_seen.set()

        with patch.object(self.admission, "CLAIM_SECONDS", .3), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_WRITER_TIMEOUT_SECS", .01), \
                patch.object(self.admission, "CLAIM_HEARTBEAT_RETRY_SECS", .01), \
                patch.object(self.admission, "renew_claim", side_effect=observed_renew), \
                patch("services.pool_admission.logger.warning", side_effect=capture):
            self.admission.run_recovery(context, recover, ())
        current = self.read("image", "happy", "recovery-heartbeat")
        self.assertTrue(busy_seen.is_set())
        self.assertTrue(renewed.is_set())
        self.assertFalse(current["_executing"])
        self.assertEqual(self.calls, [])

    def test_recovery_replaced_claim_is_fenced_without_sending(self):
        self.image("recovery-fenced")
        context = self.admission.claim_next()
        with self.store.transaction() as db:
            current = self.store.read_receipt(db, "image", "happy", "recovery-fenced")
            original = {key: current.get(key) for key in ("request_hash", "_input_ref", "provider_binding_id")}
            current["_claim_id"] = "other-recovery"
            self.store.write_receipt(db, "image", "happy", "recovery-fenced", current)

        def would_send():
            context.before_send()
            self.calls.append(("happy", "recovery-fenced"))

        with self.assertRaises(AdmissionLost):
            self.admission.run_recovery(context, would_send, ())
        current = self.read("image", "happy", "recovery-fenced")
        self.assertEqual(current["_claim_id"], "other-recovery")
        self.assertFalse(current["_submission_started"])
        self.assertEqual({key: current.get(key) for key in original}, original)
        self.assertEqual(self.calls, [])

    def test_renew_claim_fences_replaced_claim_without_sending(self):
        self.submit("heartbeat-fenced")
        context = self.admission.claim_next()
        with self.store.transaction() as db:
            current = self.store.read_receipt(db, "text", "happy", "heartbeat-fenced")
            original = {key: current.get(key) for key in ("request_hash", "_input_ref", "provider_binding_id")}
            current["_claim_id"] = "other-executor"
            self.store.write_receipt(db, "text", "happy", "heartbeat-fenced", current)
        with self.assertRaises(AdmissionLost):
            self.admission.renew_claim(context)
        with self.assertRaises(AdmissionLost):
            context.before_send()
        with self.store.connect() as db:
            current = self.store.read_receipt(db, "text", "happy", "heartbeat-fenced")
        self.assertEqual(current["_claim_id"], "other-executor")
        self.assertFalse(current["_submission_started"])
        self.assertEqual({key: current.get(key) for key in original}, original)
        self.assertEqual(self.calls, [])

    def test_expired_claim_without_heartbeat_is_reclaimed_without_replaying_input(self):
        self.submit("heartbeat-dead")
        old = self.admission.claim_next()
        with self.store.connect() as db:
            before = self.store.read_receipt(db, "text", "happy", "heartbeat-dead")
        original = {key: before.get(key) for key in ("request_hash", "_input_ref", "provider_binding_id")}
        self.clock.now += self.admission.CLAIM_SECONDS + 1
        renewed = self.admission.claim_next()
        self.assertIsNotNone(renewed)
        self.assertEqual(renewed.request_id, old.request_id)
        self.assertNotEqual(renewed.claim, old.claim)
        with self.assertRaises(AdmissionLost):
            old.before_send()
        with self.store.connect() as db:
            current = self.store.read_receipt(db, "text", "happy", "heartbeat-dead")
        self.assertEqual(current["_claim_id"], renewed.claim)
        self.assertFalse(current["_submission_started"])
        self.assertEqual({key: current.get(key) for key in original}, original)
        self.assertEqual(self.calls, [])

    def test_guard_reason_and_non_transient_heartbeat_diagnostics_do_not_log_exception_text(self):
        from services.pool_admission import record_unsent_failure
        import sqlite3

        self.image("heartbeat")
        context = self.admission.claim_next()
        with patch("services.pool_admission.logger.warning") as logged:
            receipt = {}
            record_unsent_failure(context, receipt, self.clock(), "AdmissionLost", reason="private credential")
            self.assertNotIn("private credential", str(logged.call_args_list))
            self.assertNotIn("reason", receipt["_execution_timeline"][0])
        error = sqlite3.OperationalError("private credential and database path")
        error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
        failed = threading.Event()
        def reject_renewal(ctx, **kwargs):
            failed.set()
            raise error
        def capture(entry):
            if entry.get("stage") == "claim_heartbeat_failed":
                failed.set()
        def succeed(ctx, body):
            self.assertTrue(failed.wait(2), "heartbeat failure was not observed")
            ctx.before_send()
            ctx.record_stage("send_call_started")
            self.admission.update_claim(ctx, status="success", upstream_unfinished=False)
        self.admission.register("image", succeed)
        with patch.object(self.admission, "CLAIM_SECONDS", .03), \
                patch.object(self.admission, "renew_claim", side_effect=reject_renewal), \
                patch("services.pool_admission.logger.warning", side_effect=capture) as logged:
            self.admission.execute(context)
        entries = [call.args[0] for call in logged.call_args_list
                   if call.args[0].get("stage") == "claim_heartbeat_failed"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["error_type"], "OperationalError")
        self.assertEqual(entries[0]["request_ref"], hashlib.sha256(b"happy:heartbeat").hexdigest()[:24])
        self.assertNotIn("private credential", str(logged.call_args_list))
        self.assertEqual(self.read("image", "happy", "heartbeat")["status"], "success")

    def test_unsent_diagnostic_does_not_attribute_old_attempt_progress(self):
        self.image("stale-progress")
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "image", "happy", "stale-progress")
            receipt["progress"] = "starting_generation"
            self.store.write_receipt(db, "image", "happy", "stale-progress", receipt)
        context = self.admission.claim_next()
        self.admission.register("image", lambda *args: self.fail("handler must not start"))
        with patch.object(self.store, "load_input", side_effect=RuntimeError("before handler")):
            self.admission.execute(context)
        receipt = self.read("image", "happy", "stale-progress")
        self.assertEqual(receipt["status"], "queued")
        self.assertEqual(receipt["_execution_timeline"][-1]["phase"], "before_submit")
        self.assertFalse(receipt["_submission_started"])

    def test_send_hold_skips_exact_original_then_releases_same_input_and_id(self):
        self.submit("held")
        self.submit("independent", owner="other")
        with self.store.connect() as db:
            before = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", ("happy", "held")).fetchone()[0]
        hold = self.store.set_text_send_hold("happy", "held", True, expected_version=0)
        self.assertEqual(hold["state"], "held")
        independent = self.admission.claim_next()
        self.assertEqual(independent.request_id, "independent")
        self.admission.execute(independent)
        self.assertEqual(self.store.set_text_send_hold("happy", "held", False, expected_version=hold["version"])["state"], "active")
        context = self.admission.claim_next()
        self.assertEqual((context.owner, context.request_id), ("happy", "held"))
        with self.store.connect() as db:
            after = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", ("happy", "held")).fetchone()[0]
        self.assertEqual(after, before)
        self.assertFalse(self.read("text", "happy", "held")["_submission_started"])

    def test_send_hold_preserves_same_conversation_order_but_not_independent_work(self):
        self.submit("held")
        self.submit("following")
        self.submit("independent", owner="other")
        with self.store.transaction() as db:
            for request_id, sequence in (("held", 1), ("following", 2)):
                receipt = self.store.read_receipt(db, "text", "happy", request_id)
                receipt.update(provider_account_identity="account-0", provider_binding_id="binding-0",
                               conversation_id="same-conversation", _sequence=sequence)
                self.store.write_receipt(db, "text", "happy", request_id, receipt)
        self.store.set_text_send_hold("happy", "held", True, expected_version=0)
        self.assertEqual(self.admission.claim_next().request_id, "independent")
        self.assertIsNone(self.admission.claim_next())

    def test_send_hold_and_claim_have_deterministic_writer_ordering(self):
        self.submit("hold-first")
        original_write = self.store.write_receipt
        hold_writer, release_hold, claim_done = threading.Event(), threading.Event(), threading.Event()
        hold_result, claim_result = {}, {}

        def hold_first_write(db, kind, owner, request_id, receipt):
            if request_id == "hold-first" and receipt.get("_send_hold") is True:
                hold_writer.set()
                self.assertTrue(release_hold.wait(2))
            return original_write(db, kind, owner, request_id, receipt)

        with patch.object(self.store, "write_receipt", side_effect=hold_first_write):
            holder = threading.Thread(target=lambda: hold_result.setdefault(
                "value", self.store.set_text_send_hold("happy", "hold-first", True, expected_version=0)))
            holder.start()
            self.assertTrue(hold_writer.wait(2))
            claimer = threading.Thread(target=lambda: (claim_result.setdefault("value", self.admission.claim_next()), claim_done.set()))
            claimer.start()
            self.assertFalse(claim_done.wait(.05))
            release_hold.set()
            holder.join(2)
            claimer.join(2)
        self.assertEqual(hold_result["value"]["state"], "held")
        self.assertIsNone(claim_result["value"])

        self.submit("claim-first")
        original_snapshot = self.admission._snapshot
        claim_writer, release_claim, hold_done = threading.Event(), threading.Event(), threading.Event()
        claim_result, hold_result = {}, {}

        def claim_first_snapshot(*args, **kwargs):
            claim_writer.set()
            self.assertTrue(release_claim.wait(2))
            return original_snapshot(*args, **kwargs)

        with patch.object(self.admission, "_snapshot", side_effect=claim_first_snapshot):
            claimer = threading.Thread(target=lambda: claim_result.setdefault("value", self.admission.claim_next()))
            claimer.start()
            self.assertTrue(claim_writer.wait(2))

            def hold_after_claim_writer():
                try:
                    hold_result["value"] = self.store.set_text_send_hold("happy", "claim-first", True, expected_version=0)
                except SendHoldRejected as exc:
                    hold_result["value"] = exc.code
                finally:
                    hold_done.set()

            holder = threading.Thread(target=hold_after_claim_writer)
            holder.start()
            self.assertFalse(hold_done.wait(.05))
            release_claim.set()
            claimer.join(2)
            holder.join(2)
        self.assertIsNotNone(claim_result["value"])
        self.assertEqual(hold_result["value"], "SEND_HOLD_IN_FLIGHT")

    def test_send_hold_final_guard_rejects_a_stale_held_receipt(self):
        self.submit("guard")
        context = self.admission.claim_next()
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "guard")
            receipt["_send_hold"] = True
            self.store.write_receipt(db, "text", "happy", "guard", receipt)
        with self.assertRaisesRegex(AdmissionLost, "send hold"):
            context.before_send_with_marker()
        receipt = self.read("text", "happy", "guard")
        self.assertFalse(receipt["_submission_started"])
        self.assertFalse(any(event["stage"] == "send_call_started"
                             for event in receipt["_execution_timeline"]))

    def test_native_text_stream_preserves_peer_preparation_429_and_final_send_fence(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import urlsplit
        from curl_cffi.requests import Session
        from services import account_request_pacing as pacing

        self.submit("stream")
        first = self.admission.claim_next()
        self.submit("peer")
        second = self.admission.claim_next()
        entered, release, received = threading.Event(), threading.Event(), []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                received.append(self.path)
                if self.path == "/backend-api/conversation":
                    entered.set()
                    if not release.wait(3):
                        return
                    self.send_response(200)
                    body = b"data: [DONE]\n\n"
                else:
                    self.send_response(429)
                    self.send_header("Retry-After", "120")
                    body = b"limited"
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = "https://chatgpt.com/backend-api"
        def route_local(session):
            raw = session.request
            session.request = lambda method, target, **kw: raw(
                method, f"http://127.0.0.1:{server.server_port}" + urlsplit(target).path, **kw)
            pacing.pace_account_session(session, {"account_id": "test-only"}, "fixture")
        def generate(session, context, timeout):
            with executing(context):
                return session.post(url + "/conversation", stream=True, _account_request_model="gpt",
                                    timeout=2, _account_request_deadline_monotonic=time.monotonic() + timeout)
        try:
            with (Session(trust_env=False) as a, Session(trust_env=False) as b,
                  patch.object(pacing, "_clocks", {}), patch.object(pacing, "DATA_DIR", self.root),
                  patch.object(type(pacing.config), "account_request_interval_secs", property(lambda _: 0)),
                  patch.object(type(pacing.config), "account_message_interval_secs", property(lambda _: 0)),
                  ThreadPoolExecutor(1) as worker):
                route_local(a)
                route_local(b)
                pending = worker.submit(generate, a, first, 3)
                try:
                    self.assertTrue(entered.wait(2))
                    with executing(second):
                        limited = b.post(url + "/sentinel/chat-requirements/prepare", json={"p": "peer"},
                                         timeout=1, _account_request_deadline_monotonic=time.monotonic() + 1)
                        self.assertEqual(limited.status_code, 429)
                finally:
                    release.set()
                response = pending.result(timeout=3)
                self.assertIn(b"data: [DONE]", list(response.iter_lines()))
                response.close()
                with self.assertRaises(pacing.AccountRequestDeadlineExceeded):
                    generate(b, second, .1)
                with self.assertRaises(AdmissionLost):
                    first.before_send_with_marker()
                self.assertEqual(received, ["/backend-api/conversation", "/backend-api/sentinel/chat-requirements/prepare"])
                self.assertFalse(self.read("text", "happy", "stream")["_turn_reserved"])
                self.assertFalse(self.read("text", "happy", "peer").get("_submission_started"))
        finally:
            release.set()
            server.shutdown()
            server.server_close()

    def test_final_guard_commits_send_marker_in_its_single_receipt_write(self):
        original_write = self.store.write_receipt

        def capture_writes(writes):
            def capture_write(*args, **kwargs):
                writes.append((args[3], args[4].get("_submission_started")))
                return original_write(*args, **kwargs)
            return capture_write

        # This is the exact former split: final guard then a separate marker
        # receipt write. Keep it as the compatibility baseline for the merged
        # real-context path below.
        self.submit("legacy-marker")
        legacy = self.admission.claim_next()
        legacy_writes = []
        with patch.object(self.store, "write_receipt", side_effect=capture_writes(legacy_writes)):
            legacy.before_send()
            legacy.record_stage("send_call_started")
        self.assertEqual(legacy_writes, [("legacy-marker", True), ("legacy-marker", True)])
        self.admission.update_claim(legacy, status="succeeded", upstream_outcome="completed",
                                    upstream_unfinished=False, _turn_reserved=False)

        self.submit("marker")
        context = self.admission.claim_next()
        writes = []
        with patch.object(self.store, "write_receipt", side_effect=capture_writes(writes)):
            marker = context.before_send_with_marker()
        receipt = self.read("text", "happy", "marker")
        stages = [event["stage"] for event in receipt["_execution_timeline"]]
        self.assertEqual(writes, [("marker", True)])
        self.assertEqual(stages[-2:], ["send_guard_passed", "send_call_started"])
        self.assertEqual(marker["stage"], "send_call_started")
        self.assertTrue(receipt["_submission_started"] and receipt["_turn_reserved"])

    def test_paced_send_skips_second_marker_writer_while_sqlite_is_busy(self):
        from services.config import config
        self.submit("marker-contention")
        context = self.admission.claim_next()
        clock = AccountRequestClock("marker-contention", self.root / "marker-clock.json")
        writer_started, release_writer, sent = threading.Event(), threading.Event(), threading.Event()
        peer = []
        original_commit = context.before_send_with_marker

        def hold_writer():
            with self.store.transaction() as db:
                self.store.set_runtime(db, "marker-contention-writer", {"held": True})
                writer_started.set()
                release_writer.wait(3)

        def commit_then_contend():
            marker = original_commit()
            worker = threading.Thread(target=hold_writer)
            peer.append(worker)
            worker.start()
            self.assertTrue(writer_started.wait(2))
            return marker

        context.before_send_with_marker = commit_then_contend

        class Response:
            status_code = 200
            headers = {}

            def close(self):
                return None

        response, errors = [], []

        def run():
            try:
                with executing(context):
                    response.append(clock.request(
                        lambda *_args, **_kwargs: (sent.set(), Response())[1],
                        "POST", "https://provider/backend-api/conversation", json={"model": "fixture-text"},
                    ))
            except BaseException as exc:
                errors.append(exc)

        with patch.object(type(config), "account_request_interval_secs", property(lambda _: 0)), \
                patch.object(type(config), "account_message_interval_secs", property(lambda _: 0)):
            worker = threading.Thread(target=run)
            worker.start()
            try:
                self.assertTrue(sent.wait(2), "second marker write waited behind SQLite contention")
            finally:
                release_writer.set()
                worker.join(3)
                for thread in peer:
                    thread.join(3)
        self.assertFalse(errors)
        self.assertEqual(len(response), 1)
        self.assertEqual(sum(event["stage"] == "send_call_started"
                             for event in self.read("text", "happy", "marker-contention")["_execution_timeline"]), 1)

    def test_drain_during_clock_persistence_fences_direct_transport(self):
        self._check_drain_after_intent(stream=False)

    def test_drain_during_clock_persistence_fences_threaded_transport(self):
        self._check_drain_after_intent(stream=True)

    def _check_drain_after_intent(self, *, stream):
        self.submit("stop-at-transport")
        context = self.admission.claim_next()
        clock = AccountRequestClock("stop-at-transport", self.root / "floor.json")
        save, sent, committed = clock._save, [], []

        def persist():
            save()
            if context._send_committed and not committed:
                committed.append(True)
                self.admission.stop(timeout=0)

        def would_send(_context, _body):
            url = ("https://chatgpt.com" if stream else "https://provider") + "/backend-api/conversation"
            clock.request(lambda *_a, **_kw: sent.append(True), "POST", url,
                          json={"model": "fixture-text"}, stream=stream,
                          _account_request_model="fixture-text")

        self.admission.register("text", would_send)
        with patch.object(clock, "_save", side_effect=persist):
            self.admission.execute(context)
        receipt = self.read("text", "happy", "stop-at-transport")
        self.assertEqual(committed, [True])
        self.assertEqual(sent, [])
        self.assertEqual((receipt["status"], receipt["error_code"]), ("unknown", "CONVERSATION_OUTCOME_UNKNOWN"))
        self.assertTrue(receipt["_submission_started"])
        self.assertEqual(sum(e["stage"] == "send_call_started" for e in receipt["_execution_timeline"]), 1)
        self.assertIsNone(build(self.root, self.clock)[2].claim_next())

    def test_clock_floor_persistence_failure_keeps_committed_marker_unknown_and_unsent(self):
        self.submit("marker-floor-failure")
        context = self.admission.claim_next()
        clock = AccountRequestClock("marker-floor-failure", self.root / "marker-failure-clock.json")
        sent = []

        def would_send(_context, _body):
            clock.request(lambda *_args, **_kwargs: sent.append(True), "POST",
                          "https://provider/backend-api/conversation", json={"model": "fixture-text"})

        self.admission.register("text", would_send)
        with patch.object(clock, "_save", side_effect=OSError("fixture floor persistence failed")):
            self.admission.execute(context)
        receipt = self.read("text", "happy", "marker-floor-failure")
        self.assertEqual(sent, [])
        self.assertEqual((receipt["status"], receipt["error_code"]), ("unknown", "CONVERSATION_OUTCOME_UNKNOWN"))
        self.assertTrue(receipt["_submission_started"])
        self.assertTrue(any(event["stage"] == "send_call_started"
                            for event in receipt["_execution_timeline"]))
        self.assertIsNone(self.admission.claim_next())

    def test_send_hold_deadline_expires_without_revival(self):
        self.submit("deadline")
        with self.store.transaction() as db:
            receipt = self.store.read_receipt(db, "text", "happy", "deadline")
            receipt["_scheduling"] = {"wait_deadline": datetime.fromtimestamp(
                self.clock.now + 1, timezone.utc).isoformat()}
            self.store.write_receipt(db, "text", "happy", "deadline", receipt)
        with patch("services.task_store.time.time", return_value=self.clock.now):
            self.store.set_text_send_hold("happy", "deadline", True, expected_version=0)
        self.clock.now += 2
        self.assertIsNone(self.admission.claim_next())
        with patch("services.task_store.time.time", return_value=self.clock.now), \
                self.assertRaisesRegex(SendHoldRejected, "SEND_HOLD_WAIT_DEADLINE_EXCEEDED"):
            self.store.set_text_send_hold("happy", "deadline", False, expected_version=1)
        receipt = self.read("text", "happy", "deadline")
        self.assertEqual((receipt["status"], receipt["error_code"]), ("failed", "WAIT_DEADLINE_EXCEEDED"))


class WriterDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = TaskStore(Path(self.temp.name) / 'tasks.sqlite')
        self.store.initialize()

    def test_fast_commit_and_rollback_are_unchanged_and_silent(self):
        with patch.object(logger, 'info') as warning, patch.object(time, 'perf_counter', return_value=10.0):
            with self.store.transaction() as db:
                db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('owner', 'rid', 'h', '{}'))
            with self.assertRaisesRegex(ValueError, 'private value'):
                with self.store.transaction() as db:
                    db.execute('UPDATE requests SET receipt=?', ('{"status":"changed"}',))
                    raise ValueError('private value')
            with self.store.connect() as db:
                self.assertEqual(db.execute('SELECT receipt FROM requests').fetchone()[0], '{}')
            warning.assert_not_called()

    def test_slow_connection_reports_scope_after_close_without_query_details(self):
        now = [10.0]
        with patch.object(logger, "info") as log, patch.object(time, "perf_counter", side_effect=lambda: now[0]):
            with self.store.connect() as db:
                db.execute("BEGIN")
                db.execute("SELECT ? FROM requests", ("private-id",)).fetchone()
                now[0] += 2
                log.assert_not_called()
            log.assert_called_once_with({"event": "task_connection_slow", "caller": "other", "total_ms": 2000.0})

    def test_fifo_timeout_and_slow_writer_log_only_safe_metrics(self):
        entered, release = threading.Event(), threading.Event()
        errors = []
        now = [10.0]

        def holder():
            try:
                with self.store.transaction():
                    entered.set()
                    release.wait(5)
            except BaseException as exc:
                errors.append(exc)
        with patch.object(logger, 'info') as warning, patch.object(time, 'perf_counter', side_effect=lambda: now[0]):
            t = threading.Thread(target=holder)
            t.start()
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(LocalWriterBusy):
                    with self.store.transaction(busy_timeout_secs=.05, writer_deadline=time.monotonic()+.08):
                        pass
                now[0] += 1.05
            finally:
                release.set()
                t.join(5)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            events = [call.args[0] for call in warning.call_args_list]
            busy = next(event for event in events if event['error'] == 'local_writer_busy')
            slow = next(event for event in events if event['error'] is None)
            self.assertEqual(busy['queue_depth'], 1)
            self.assertIsNone(busy['begin_ms'])
            self.assertGreaterEqual(slow['body_ms'], 1000)
            self.assertIsNotNone(slow['exit_ms'])
            self.assertEqual(set(busy), {'event', 'caller', 'total_ms', 'connect_ms', 'queue_ms',
                                         'begin_ms', 'body_ms', 'writer_ms', 'exit_ms', 'queue_depth', 'error'})
            self.assertFalse(self.store._local_order.turns)
            with self.store.transaction() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM requests').fetchone()[0], 0)

    def test_sqlite_busy_has_no_exception_text(self):
        with sqlite3.connect(self.store.path, isolation_level=None) as blocker:
            blocker.execute('BEGIN IMMEDIATE')
            try:
                with patch.object(logger, 'info') as warning:
                    with self.assertRaises(sqlite3.OperationalError):
                        with self.store.transaction(busy_timeout_secs=.05):
                            pass
                    event = warning.call_args.args[0]
                    self.assertEqual(event['error'], 'sqlite_busy_or_locked')
                    self.assertIsNotNone(event['begin_ms'])
                    self.assertNotIn('locked', repr({k: v for k, v in event.items() if k != 'error'}))
            finally:
                blocker.execute('ROLLBACK')


if __name__ == "__main__":
    unittest.main()
