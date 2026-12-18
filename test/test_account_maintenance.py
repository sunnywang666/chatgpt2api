"""Contention and shutdown behavior using local account files and fake remotes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from services.account_service import AccountService
from services.storage.json_storage import JSONStorageBackend


class AccountObservationTests(unittest.TestCase):
    def test_scheduled_keepalive_rechecks_due_state_after_an_observation_saved_a_result(self):
        workspace = "11111111-1111-4111-8111-111111111111"
        for updated in ("new", "old"):
            with self.subTest(updated=updated), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "accounts.json"
                path.write_text(json.dumps([{
                    "access_token": "old", "refresh_token": "saved", "user_id": "example",
                    "account_id": workspace, "provider_account_identity": "same",
                    "conversation_binding_ids": ["bound"], "source_type": "web",
                    "created_at": "2020-01-01T00:00:00+00:00", "type": "Plus", "status": "异常",
                }]))
                service = AccountService(JSONStorageBackend(path))
                pending = service.list_refresh_token_keepalive_tokens()
                self.assertEqual(pending, ["old"])
                revision = service.inspect_bound_chat_for_watch("bound", "same", "test")["revision"]
                with (patch.object(service, "_request_access_token_refresh",
                                   return_value={"access_token": updated, "refresh_token": "rotated"}) as exchange,
                      patch.object(service, "_verified_chat_info", return_value=(("example", workspace), {"status": "正常"}))):
                    self.assertEqual(service.refresh_bound_chat_for_watch("bound", "same", revision)["state"], "observed")
                    self.assertEqual(service.list_refresh_token_keepalive_tokens(), [])
                    self.assertEqual(service.keepalive_refresh_tokens(pending)["refreshed"], 0)
                    exchange.assert_called_once()
                self.assertEqual(AccountService(JSONStorageBackend(path)).get_account(updated)["refresh_token"], "rotated")

    def test_still_due_keepalive_runs_once_and_preserves_result(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "accounts.json"
            path.write_text(json.dumps([{
                "access_token": "old", "refresh_token": "saved",
                "created_at": "2020-01-01T00:00:00+00:00", "status": "正常",
            }]))
            service = AccountService(JSONStorageBackend(path))
            pending = service.list_refresh_token_keepalive_tokens()
            self.assertEqual(pending, ["old"])
            with patch.object(service, "_request_access_token_refresh",
                              return_value={"access_token": "new", "refresh_token": "rotated"}) as exchange:
                self.assertEqual(service.keepalive_refresh_tokens(pending * 2)["refreshed"], 1)
                self.assertEqual(service.keepalive_refresh_tokens(pending)["refreshed"], 0)
                exchange.assert_called_once()
            self.assertEqual(AccountService(JSONStorageBackend(path)).get_account("new")["refresh_token"], "rotated")

    def test_keepalive_finishes_started_update_but_does_not_start_the_next_after_stop(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "accounts.json"
            path.write_text(json.dumps([{
                "access_token": name, "refresh_token": name + "-saved",
                "created_at": "2020-01-01T00:00:00+00:00", "status": "正常",
            } for name in ("first", "second")]))
            service = AccountService(JSONStorageBackend(path))
            stop = threading.Event()

            def complete(*_args, **_kwargs):
                stop.set()
                return {"access_token": "rotated", "refresh_token": "new"}

            with patch.object(service, "_request_access_token_refresh", side_effect=complete) as exchange:
                result = service.keepalive_refresh_tokens(["first", "second"], stop_event=stop)
                self.assertEqual(result["refreshed"], 1)
                exchange.assert_called_once()
            saved = AccountService(JSONStorageBackend(path))
            self.assertEqual(saved.get_account("rotated")["refresh_token"], "new")
            self.assertEqual(saved.get_account("second")["refresh_token"], "second-saved")

    def test_refresh_and_due_observation_cannot_exchange_the_same_revision_twice(self):
        from services.account_state_lock import AccountStateBusy, bounded_maintenance_waits

        workspace = "11111111-1111-4111-8111-111111111111"
        for watch_first in (False, True):
            with self.subTest(watch_first=watch_first), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "accounts.json"
                path.write_text(json.dumps([{
                    "access_token": "old", "refresh_token": "saved", "user_id": "example",
                    "account_id": workspace, "provider_account_identity": "same",
                    "conversation_binding_ids": ["bound"], "source_type": "web",
                    "type": "Plus", "status": "异常",
                }]))
                service = AccountService(JSONStorageBackend(path))
                revision = service.inspect_bound_chat_for_watch("bound", "same", "test")["revision"]
                entered, release = threading.Event(), threading.Event()
                exchanged = []

                def exchange(previous, *_args, **_kwargs):
                    exchanged.append(previous)
                    entered.set()
                    if not release.wait(6):
                        raise AssertionError("owner never released")
                    return {"access_token": "new", "refresh_token": "rotated"}

                def watch():
                    return service.refresh_bound_chat_for_watch("bound", "same", revision)

                def maintain():
                    with bounded_maintenance_waits():
                        return service.refresh_access_token("old")

                with (patch.object(service, "_request_access_token_refresh", side_effect=exchange),
                      patch.object(service, "_token_needs_refresh", side_effect=lambda value, **_: value == "old"),
                      patch.object(service, "_verified_chat_info", return_value=(("example", workspace), {"status": "正常"})),
                      ThreadPoolExecutor(max_workers=2) as pool):
                    first, second = (watch, maintain) if watch_first else (maintain, watch)
                    owner = pool.submit(first)
                    try:
                        self.assertTrue(entered.wait(2))
                        observer = pool.submit(second)
                        if watch_first:
                            self.assertIsInstance(observer.exception(timeout=3), AccountStateBusy)
                        else:
                            self.assertEqual(observer.result(timeout=3)["state"], "unknown")
                    finally:
                        release.set()
                    owner.result(timeout=2)
                    # Neither a delayed old observation nor the next scheduled
                    # read may consume the new result as another refresh.
                    self.assertEqual(watch()["reason"], "credential_changed")
                    self.assertEqual(maintain(), "new")
                    self.assertEqual(exchanged, ["saved"])
                    persisted = AccountService(JSONStorageBackend(path))
                    self.assertEqual(persisted.get_account("new")["refresh_token"], "rotated")

    def test_watcher_drain_interrupts_nested_metadata_cooldown_and_mutex_wait(self):
        """Exercise watcher -> refresh pool -> user-info pool -> account clock."""
        import time
        from api import support
        from services.account_request_pacing import AccountRequestClock
        from services.openai_backend_api import OpenAIBackendAPI
        from services.text_task_service import text_task_service

        for busy in (False, True):
            with self.subTest(busy=busy):
                stop, waiting, finished = (threading.Event() for _ in range(3))
                calls = []
                clock = AccountRequestClock("watcher-drain")
                clock.cooldown_until = time.monotonic() + 1.5
                original = clock.lock.acquire
                if busy:
                    self.assertTrue(original())
                def observe_acquire(*args, **kwargs):
                    waiting.set()
                    return original(*args, **kwargs)

                def profile():
                    try:
                        clock.request(lambda *_a, **_kw: calls.append("http"), "GET",
                                      "https://local.invalid/backend-api/me")
                    finally:
                        finished.set()

                def refresh(*_):
                    backend = object.__new__(OpenAIBackendAPI)
                    backend.access_token = "fixture"
                    backend._get_me = profile
                    backend._get_conversation_init = lambda: {}
                    backend._get_default_account = lambda: {}
                    return backend.get_user_info()

                with (patch.object(clock.lock, "acquire", observe_acquire),
                      patch.object(support.account_service, "list_limited_tokens", return_value=[]),
                      patch.object(support.account_service, "list_normal_tokens", return_value=["fixture"]),
                      patch.object(support.account_service, "list_expiring_access_tokens", return_value=[]),
                      patch.object(support.account_service, "list_refresh_token_keepalive_tokens", return_value=[]),
                      patch.object(support.account_service, "fetch_remote_info", refresh),
                      patch.object(support.account_service, "list_accounts", return_value=[]),
                      patch.object(text_task_service.eligibility_watch, "observe_due"),
                      patch.object(text_task_service.eligibility_watch, "next_due_at", return_value=None)):
                    worker = support.start_limited_account_watcher(stop)
                    try:
                        self.assertTrue(waiting.wait(2))
                        stop.set()
                        self.assertTrue(finished.wait(.7), "shutdown still waits for the account clock")
                        if busy:
                            self.assertTrue(clock.lock.locked(), "another owner's clock must stay held")
                    finally:
                        stop.set()
                        if busy:
                            clock.lock.release()
                        worker.join(3)
                    self.assertFalse(worker.is_alive())
                    self.assertFalse(calls)
                    self.assertFalse(clock.lock.locked())

    def test_watcher_drain_leaves_queued_probes_for_the_next_start(self):
        from api import support
        from services.text_task_service import text_task_service

        stop, release = threading.Event(), threading.Event()
        ten = threading.Barrier(11)
        started = []
        def refresh(token, *_):
            started.append(token)
            if len(started) <= 10:
                ten.wait(3)
                release.wait(3)
            return None

        with (patch.object(support.account_service, "list_limited_tokens", return_value=[]),
              patch.object(support.account_service, "list_normal_tokens", return_value=[f"fixture-{i}" for i in range(25)]),
              patch.object(support.account_service, "list_expiring_access_tokens", return_value=[]),
              patch.object(support.account_service, "list_refresh_token_keepalive_tokens", return_value=[]),
              patch.object(support.account_service, "fetch_remote_info", refresh),
              patch.object(support.account_service, "list_accounts", return_value=[]),
              patch.object(text_task_service.eligibility_watch, "observe_due"),
              patch.object(text_task_service.eligibility_watch, "next_due_at", return_value=None)):
            worker = support.start_limited_account_watcher(stop)
            try:
                ten.wait(3)
            finally:
                stop.set()
                release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(started), 10, "only already-entered probes can finish")

    def test_stop_between_refresh_and_keepalive_prevents_a_new_operation(self):
        from api import support
        from services.text_task_service import text_task_service

        stop = threading.Event()
        with (patch.object(support.account_service, "list_limited_tokens", return_value=[]),
              patch.object(support.account_service, "list_normal_tokens", return_value=["one"]),
              patch.object(support.account_service, "list_expiring_access_tokens", return_value=[]),
              patch.object(support.account_service, "list_refresh_token_keepalive_tokens", return_value=["two"]),
              patch.object(support.account_service, "refresh_accounts", side_effect=lambda *_: stop.set()),
              patch.object(support.account_service, "keepalive_refresh_tokens") as keepalive,
              patch.object(text_task_service.eligibility_watch, "observe_due"),
              patch.object(text_task_service.eligibility_watch, "next_due_at", return_value=None)):
            worker = support.start_limited_account_watcher(stop)
            worker.join(timeout=3)
            self.assertTrue(stop.is_set())
            self.assertFalse(worker.is_alive())
            keepalive.assert_not_called()

    def test_health_does_not_wait_for_a_free_regular_http_worker(self):
        from api import system
        from anyio import to_thread
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        occupied, release = threading.Event(), threading.Event()
        app = FastAPI()
        app.include_router(system.create_router("test"))

        @app.get("/occupy")
        async def occupy():
            limiter = to_thread.current_default_thread_limiter()
            previous = limiter.total_tokens
            limiter.total_tokens = 1

            def long_request():
                occupied.set()
                release.wait(5)

            try:
                await to_thread.run_sync(long_request)
            finally:
                limiter.total_tokens = previous

        with tempfile.TemporaryDirectory() as root:
            service = AccountService(JSONStorageBackend(Path(root) / "accounts.json"))
            with (patch("services.account_service.account_service", service),
                  TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool):
                long_request = pool.submit(client.get, "/occupy")
                try:
                    self.assertTrue(occupied.wait(2))
                    reply = pool.submit(client.get, "/health?format=json").result(timeout=2)
                    self.assertEqual(reply.status_code, 200)
                    self.assertEqual(reply.json()["accounts"]["total"], 0)
                    self.assertFalse(long_request.done())
                finally:
                    release.set()
                    long_request.result(timeout=2)

    def test_pending_maintenance_cannot_starve_a_due_original_observation(self):
        from api import support
        from services.text_task_service import text_task_service

        stop, started, release, observed = (threading.Event() for _ in range(4))

        def unfinished(*_):
            started.set()
            release.wait(5)

        def observe(**_):
            if started.wait(2):
                observed.set()

        with (patch.object(support.account_service, "list_limited_tokens", return_value=[]),
              patch.object(support.account_service, "list_normal_tokens", return_value=["one"]),
              patch.object(support.account_service, "list_expiring_access_tokens", return_value=[]),
              patch.object(support.account_service, "list_refresh_token_keepalive_tokens", return_value=[]),
              patch.object(support.account_service, "refresh_accounts", side_effect=unfinished) as refresh,
              patch.object(text_task_service.eligibility_watch, "observe_due", side_effect=observe),
              patch.object(text_task_service.eligibility_watch, "next_due_at", return_value=None)):
            worker = support.start_limited_account_watcher(stop)
            try:
                self.assertTrue(started.wait(2))
                self.assertTrue(observed.wait(2), "watcher blocked by a maintenance operation")
                refresh.assert_called_once_with(["one"])
            finally:
                stop.set()
                release.set()
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())

    def test_saved_edit_with_busy_readback_is_not_safe_to_replay(self):
        from api import accounts
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from services.account_state_lock import AccountStateBusy

        app = FastAPI()
        app.include_router(accounts.create_router())
        with (patch.object(accounts, "require_admin", return_value={"role": "admin"}),
              patch.object(accounts, "account_service") as service,
              TestClient(app) as client):
            service.update_account.return_value = {"quota": 12}
            service.list_accounts.side_effect = AccountStateBusy()
            response = client.post("/api/accounts/update", json={"access_token": "example", "quota": 12})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["detail"]["code"], "ACCOUNT_UPDATE_RESULT_UNKNOWN")
            service.update_account.assert_called_once_with("example", {"quota": 12})
            service.list_accounts.assert_called_once_with()

    def test_maintenance_does_not_queue_behind_a_busy_refresh_or_send_twice(self):
        from services.account_state_lock import AccountStateBusy, bounded_maintenance_waits

        def attempt(refresh):
            with bounded_maintenance_waits():
                refresh("example", force=True)

        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(max_workers=2) as pool:
            service = AccountService(JSONStorageBackend(Path(root) / "accounts.json"))
            with (patch.object(service, "_get_account_for_token") as lookup,
                  service._token_refresh_lock):
                work = [pool.submit(attempt, refresh) for refresh in
                        (service.refresh_access_token, service.refresh_codex_access_token)]
                for pending in work:
                    self.assertIsInstance(pending.exception(timeout=3), AccountStateBusy)
                lookup.assert_not_called()

    def test_busy_maintenance_does_not_suppress_the_original_receipt_watcher(self):
        from api import support
        from services.account_state_lock import AccountStateBusy
        from services.text_task_service import text_task_service

        stop = threading.Event()
        with (patch.object(support.account_service, "list_limited_tokens", side_effect=AccountStateBusy()),
              patch.object(text_task_service.eligibility_watch, "observe_due") as observe,
              patch.object(text_task_service.eligibility_watch, "next_due_at", return_value=None),
              patch.object(stop, "wait", side_effect=lambda *_: stop.set())):
            worker = support.start_limited_account_watcher(stop)
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            observe.assert_called_once_with(max_groups=2, stop_event=stop)

    def test_refresh_worker_leaves_a_busy_account_to_its_owner_without_starting_remote_work(self):
        # Like a scheduled refresh, use its real executor. Stand in for the
        # network only after the first account read, never trigger a login.
        from services.account_state_lock import AccountStateBusy, AccountStateLock
        with tempfile.TemporaryDirectory() as root:
            service = AccountService(JSONStorageBackend(Path(root) / "accounts.json"))
            self.assertIsInstance(service._lock, AccountStateLock)
            started = threading.Event()
            sent = []

            def fetch(*_args):
                started.set()
                service.get_account("test-account")
                sent.append(True)

            with (patch.object(service, "fetch_remote_info", fetch),
                  ThreadPoolExecutor(max_workers=1) as caller):
                with service._lock:
                    work = caller.submit(service.refresh_accounts, ["test-account"])
                    self.assertTrue(started.wait(2))
                    # A timeout raised by Future.result is not a completed
                    # operation. Shutdown must also be able to join this pool.
                    done = threading.Event()
                    work.add_done_callback(lambda _: done.set())
                    self.assertTrue(done.wait(3), "refresh executor still waiting on another owner")
                    self.assertTrue(service._lock._is_owned())
                    self.assertEqual(sent, [])
                self.assertIsInstance(work.exception(), AccountStateBusy)
            self.assertEqual(service.list_accounts(), [])

    def test_health_and_account_views_survive_contention_and_resume_without_stale_counts(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import accounts, system

        with tempfile.TemporaryDirectory() as root:
            service = AccountService(JSONStorageBackend(Path(root) / "accounts.json"))
            app = FastAPI()
            app.include_router(system.create_router("test"))
            app.include_router(accounts.create_router())

            @app.get("/unrelated")
            async def unrelated():
                return threading.get_ident()

            def hold_lock(held, release):
                with service._lock:
                    held.set()
                    release.wait(4)

            with (patch("services.account_service.account_service", service),
                  patch.object(accounts, "account_service", service),
                  patch.object(accounts, "require_admin", return_value={"role": "admin"}),
                  TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool):
                loop_thread = client.get("/unrelated").json()
                for path, method in (("/health?format=json", "get_stats"), ("/api/accounts", "list_accounts")):
                    with self.subTest(path=path):
                        held, release, started = threading.Event(), threading.Event(), threading.Event()
                        owner = pool.submit(hold_lock, held, release)
                        callers = []
                        original = getattr(service, method)

                        def observe():
                            callers.append(threading.get_ident())
                            started.set()
                            return original()

                        try:
                            self.assertTrue(held.wait(2))
                            with patch.object(service, method, observe):
                                request = pool.submit(client.get, path)
                                self.assertTrue(started.wait(2))
                                self.assertNotIn(loop_thread, callers)
                                self.assertEqual(client.get("/unrelated").json(), loop_thread)
                                result = request.result(timeout=3)
                            self.assertEqual(result.status_code, 503)
                            self.assertEqual(result.json()["detail"]["code"], "ACCOUNT_AUTHORITY_BUSY")
                            self.assertFalse(owner.done(), "the observer must not release another thread's lock")
                        finally:
                            release.set()
                            owner.result(timeout=2)
                        response = client.get(path)
                        self.assertEqual(response.status_code, 200)
                        if method == "get_stats":
                            self.assertEqual(response.json()["accounts"]["total"], 0)
                        else:
                            self.assertEqual(response.json()["items"], [])
