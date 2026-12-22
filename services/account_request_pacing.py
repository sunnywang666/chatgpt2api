"""One upstream request clock per account, shared by text, images and polling.

This is pacing, not a promise of an upstream quota. Never retry a request here:
the owning task still decides whether an operation may safely be submitted.
"""
from __future__ import annotations

import hashlib
import fcntl
import json
import math
import os
import threading
import time
import uuid
from contextvars import copy_context
from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from curl_cffi import CurlInfo

from services.config import DATA_DIR, config
from services.account_state_lock import BackgroundReadStopped, background_read_stop
from utils.log import logger
from services.request_context import (current_request, current_archive_guard, current_archive_read_owner,
                                      current_archive_observation, current_archive_step,
                                      current_original_read_owner, current_sender_exact_read)


# libcurl times are cumulative from request start, not individual phase durations.
# Never collect URL/IP/header/body fields in this diagnostic projection.
_TRANSPORT_INFO_FIELDS = {
    CurlInfo.NAMELOOKUP_TIME: "namelookup_secs",
    CurlInfo.CONNECT_TIME: "connect_secs",
    CurlInfo.APPCONNECT_TIME: "appconnect_secs",
    CurlInfo.PRETRANSFER_TIME: "pretransfer_secs",
    CurlInfo.STARTTRANSFER_TIME: "starttransfer_secs",
    CurlInfo.TOTAL_TIME: "total_secs",
    CurlInfo.NUM_CONNECTS: "num_connects",
    CurlInfo.OS_ERRNO: "os_errno",
    CurlInfo.HTTP_CONNECTCODE: "http_connect_code",
    CurlInfo.SIZE_DOWNLOAD_T: "downloaded_bytes",
}


def _transport_snapshot(response):
    """Use the library's pre-reset snapshot even when perform raised."""
    result = {}
    try:
        status = getattr(response, "status_code", None)
        if type(status) is int and 100 <= status <= 599:
            result["transport_response_status"] = status
        infos = getattr(response, "infos", None)
        if isinstance(infos, dict):
            values = {}
            for info, name in _TRANSPORT_INFO_FIELDS.items():
                value = infos.get(info)
                if name.endswith("_secs"):
                    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 86400:
                        values[name] = round(float(value), 6)
                elif type(value) is int and 0 <= value <= 2 ** 53:
                    values[name] = value
            if values:
                result["transport_details"] = values
    except Exception:
        # A diagnostic accessor must not replace the original transport error.
        pass
    return result


def _prepared_upload(kwargs):
    """Identify a completed upload and both parents of its actual outbound user turn."""
    body = kwargs.get("json")
    if body is None and isinstance(kwargs.get("data"), (str, bytes)):
        try:
            body = json.loads(kwargs["data"])
        except (ValueError, TypeError):
            return None, None
    if not isinstance(body, dict) or body.get("action") != "next":
        return None, None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None, None
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        author = message.get("author")
        if not isinstance(author, dict) or author.get("role") != "user":
            continue
        content = message.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not isinstance(message.get("id"), str):
            return None, None
        if not any(isinstance(part, dict) and part.get("content_type") == "image_asset_pointer"
                   and isinstance(part.get("asset_pointer"), str)
                   and part["asset_pointer"].startswith("file-service://")
                   and len(part["asset_pointer"]) > len("file-service://") for part in parts):
            return None, None
        conversation, root = body.get("conversation_id"), body.get("parent_message_id")
        cursor = None
        # A batched history is sent as one immutable body. Its last user
        # replies to the preceding message, not directly to the POST root.
        ids = [m.get("id") for m in messages if isinstance(m, dict)]
        if (messages[-1] is message and len(ids) == len(messages)
                and all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids)
                and isinstance(root, str) and root and root not in ids
                and (conversation is None or isinstance(conversation, str))):
            cursor = (conversation or None, ids[-2] if len(ids) > 1 else root, root)
        return message["id"], cursor
    return None, None


class ProcessMutex:
    """The existing pacing clock/turn lock, shared by workers on this data root."""
    def __init__(self, path=None, on_acquire=None):
        self.path, self.on_acquire = path, on_acquire
        self.local = threading.Lock()
        self.fd = None

    def acquire(self, blocking=True, timeout=-1):
        deadline = time.monotonic() + timeout if timeout >= 0 else None
        if not self.local.acquire(blocking, timeout):
            return False
        try:
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                while True:
                    try:
                        fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if not blocking or (deadline is not None and time.monotonic() >= deadline):
                            self.release()
                            return False
                        time.sleep(min(0.05, max(0, deadline - time.monotonic())) if deadline is not None else 0.05)
            if self.on_acquire:
                self.on_acquire()
            return True
        except BaseException:
            self.release()
            raise

    def release(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.local.release()

    def locked(self):
        return self.local.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class AccountRequestDeadlineExceeded(TimeoutError):
    """A caller's finite request budget elapsed before an upstream send began."""
    pass


class AccountReadRetryBudgetInsufficient(AccountRequestDeadlineExceeded):
    """An original GET retry no longer has its minimum connection window."""


def _backoff_seconds(failures):
    return min(900.0, 60.0 * (2 ** min(max(0, failures - 1), 4)))


def _read_policy(now, rate_failures, last_limit, read_failures, last_read_limit):
    failures = max(rate_failures if now - last_limit < 900 else 0,
                   read_failures if now - last_read_limit < 900 else 0)
    interval = min(300.0, getattr(config, "account_conversation_read_interval_secs", 0.0)
                   * 2 ** min(failures, 4))
    # A real limit disables bursts until the existing backoff history expires.
    capacity = 1 if failures or not interval else getattr(config, "account_conversation_read_burst", 1)
    return interval, capacity


def _read_credit(bucket, now, interval, capacity, floor):
    """Project the existing account clock without mutating/reserving a read."""
    if not interval:
        return 0.0, now, max(now, floor)
    if bucket is None:
        credit, at = 1.0, floor
    else:
        credit, at = bucket["credit"], bucket["at"]
    credit = min(float(capacity), credit + max(0.0, now - at) / interval)
    if bucket is not None and (bucket["interval"], bucket["capacity"]) != (interval, capacity):
        # A configuration change never grants a fresh burst. Existing idle time
        # can retain one due GET, then the new policy accrues normally.
        credit = min(credit, 1.0)
    at = max(now, at)
    return credit, at, max(floor, at + max(0.0, 1.0 - credit) * interval)


def _checked_read_bucket(bucket, offset=0.0):
    if bucket is None:
        return None
    if (not isinstance(bucket, dict) or set(bucket) != {"credit", "at", "interval", "capacity"}
            or any(type(bucket[k]) not in (int, float) or not math.isfinite(bucket[k])
                   for k in ("credit", "at", "interval"))
            or type(bucket["capacity"]) is not int or not 1 <= bucket["capacity"] <= 100
            or not 0 <= bucket["credit"] <= bucket["capacity"] or not 0 <= bucket["interval"] <= 300):
        raise ValueError("Invalid saved conversation read credits")
    return {**bucket, "at": bucket["at"] - offset}


class AccountRequestClock:
    def __init__(self, account_key="", state_path: Path | None = None) -> None:
        self.account_key = account_key
        self.state_path = state_path
        self.lock = ProcessMutex(state_path.with_suffix(".lock") if state_path else None, self._load)
        self.turn_lock = ProcessMutex(state_path.with_suffix(".turn.lock") if state_path else None)
        self.next_request = 0.0
        self.next_turn = 0.0
        self.next_conversation_read = 0.0
        self.conversation_read_bucket = None
        self.read_slots = {}
        self.read_capacity_changed = threading.Event()
        self.archive_read_owner = None
        self.archive_read_until = 0.0
        self.ordinary_read_wait_until = 0.0
        self.ordinary_read_queue = []
        self.last_read_was_archive = False
        self.cooldown_until = 0.0
        self.rate_failures = 0
        self.last_rate_limit = 0.0
        self.conversation_read_rate_failures = 0
        self.last_conversation_read_rate_limit = 0.0
        self.last_rate_limit_evidence = None
        self.last_turn_started = None
        self._persisted_turn = (None, None)
        self._load()

    def _load(self):
        if self.state_path is None or not self.state_path.exists():
            return
        saved = json.loads(self.state_path.read_text())
        offset = time.time() - time.monotonic()
        for field in ("next_request", "next_turn", "cooldown_until", "last_rate_limit"):
            value = float(saved[field])
            if not math.isfinite(value):
                raise ValueError("Invalid saved account request clock")
            setattr(self, field, value - offset)
        self.rate_failures = max(0, int(saved["rate_failures"]))
        # Old clocks may contain mixed limit history. Keep their global backoff;
        # the last evidence alone cannot reconstruct all previous limit phases.
        self.conversation_read_rate_failures = max(0, int(saved.get("conversation_read_rate_failures", 0)))
        read_limit_at = float(saved.get("last_conversation_read_rate_limit", 0.0))
        if not math.isfinite(read_limit_at):
            raise ValueError("Invalid saved conversation read limit")
        self.last_conversation_read_rate_limit = read_limit_at - offset
        self.last_rate_limit_evidence = saved.get("last_rate_limit_evidence")
        read_at = float(saved.get("next_conversation_read", 0.0))
        if not math.isfinite(read_at):
            raise ValueError("Invalid saved conversation read clock")
        self.next_conversation_read = read_at - offset
        self.conversation_read_bucket = _checked_read_bucket(saved.get("conversation_read_bucket"), offset)
        for field in ("archive_read_until", "ordinary_read_wait_until"):
            value = float(saved.get(field, 0.0))
            if not math.isfinite(value):
                raise ValueError("Invalid saved read reservation")
            setattr(self, field, value - offset)
        self.archive_read_owner = saved.get("archive_read_owner")
        self.ordinary_read_queue = []
        for entry in saved.get("ordinary_read_queue", []):
            until = float(entry["until"])
            if not isinstance(entry.get("owner"), str) or not math.isfinite(until):
                raise ValueError("Invalid saved result read reservation")
            passes = entry.get("held_passes", 0)
            if type(passes) is not int or not 0 <= passes <= 3:
                raise ValueError("Invalid held read precedence")
            self.ordinary_read_queue.append({"owner": entry["owner"], "until": until - offset,
                                             **({"held_passes": passes} if passes else {})})
        self.last_read_was_archive = saved.get("last_read_was_archive") is True
        started = saved.get("last_turn_started")
        if started is not None:
            self.last_turn_started = float(started) - offset
            self._persisted_turn = (self.last_turn_started, float(started))

    def _save(self):
        if self.state_path is None:
            return
        offset = time.time() - time.monotonic()
        saved = {field: getattr(self, field) + offset for field in
                 ("next_request", "next_turn", "next_conversation_read", "cooldown_until", "last_rate_limit")}
        saved["rate_failures"] = self.rate_failures
        saved["conversation_read_rate_failures"] = self.conversation_read_rate_failures
        saved["last_conversation_read_rate_limit"] = self.last_conversation_read_rate_limit + offset
        saved["last_rate_limit_evidence"] = self.last_rate_limit_evidence
        saved.update(archive_read_owner=self.archive_read_owner,
                     archive_read_until=self.archive_read_until + offset,
                     ordinary_read_wait_until=self.ordinary_read_wait_until + offset,
                     last_read_was_archive=self.last_read_was_archive)
        saved["ordinary_read_queue"] = [
            {"owner": entry["owner"], "until": entry["until"] + offset,
             **({"held_passes": entry["held_passes"]} if entry.get("held_passes") else {})}
            for entry in self.ordinary_read_queue]
        # A late response may save rate-limit state after a newer turn.
        # Keep that turn's exact wall time across offset resampling.
        prior_start, prior_wall = self._persisted_turn
        saved["last_turn_started"] = (prior_wall if self.last_turn_started == prior_start
                                      else None if self.last_turn_started is None
                                      else self.last_turn_started + offset)
        if self.conversation_read_bucket is not None:
            saved["conversation_read_bucket"] = {**self.conversation_read_bucket,
                                                  "at": self.conversation_read_bucket["at"] + offset}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        with temporary.open("w") as handle:
            json.dump(saved, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.state_path)
        self._persisted_turn = (self.last_turn_started, saved["last_turn_started"])

    @staticmethod
    def _held_read_owner(owner):
        return owner.startswith("held-original-result:")

    def _rebalance_read_queue(self, queue):
        # Up to three live original reads may precede the oldest ordinary
        # waiter. Within each lane retain the existing FIFO order. The debt
        # is stored on the existing ordinary ticket and survives restarts.
        held = [entry for entry in queue if self._held_read_owner(entry["owner"])]
        ordinary = [entry for entry in queue if not self._held_read_owner(entry["owner"])]
        if not ordinary:
            return held
        count = max(0, 3 - ordinary[0].get("held_passes", 0))
        return held[:count] + ordinary[:1] + held[count:] + ordinary[1:]

    def _complete_read_turn(self, owner):
        if self._held_read_owner(owner):
            held_index = next((i for i, entry in enumerate(self.ordinary_read_queue)
                               if entry["owner"] == owner), None)
            ordinary = next(((i, entry) for i, entry in enumerate(self.ordinary_read_queue)
                             if not self._held_read_owner(entry["owner"])), None)
            if held_index is not None and ordinary and held_index < ordinary[0]:
                ordinary[1]["held_passes"] = min(3, ordinary[1].get("held_passes", 0) + 1)
        self._release_ordinary_read(owner)

    def _ordinary_read_turn(self, owner, now, delay, *, deadline=None):
        # Sleeping outside the send lock is essential, but waking readers must
        # not race for every read edge: a busy reader could starve other results.
        # Keep FIFO reservations in the existing cross-process clock. Renew at
        # each wake; a dead worker's reservation expires without clearing tasks.
        queue = [entry for entry in self.ordinary_read_queue if entry["until"] > now]
        changed = len(queue) != len(self.ordinary_read_queue)
        entry = next((entry for entry in queue if entry["owner"] == owner), None)
        expires = now + max(0, delay) + 30
        if deadline is not None:
            expires = min(expires, deadline)
        if entry is None:
            entry = {"owner": owner, "until": expires}
            queue.append(entry)
            changed = True
        # Renew at the boundary too. A reader polling every five seconds
        # would otherwise wake on its expiry and lose its place.
        elif (entry["until"] <= now + max(0, delay) + 5
              or deadline is not None and entry["until"] > deadline):
            entry["until"] = expires
            changed = True
        ordered = self._rebalance_read_queue(queue)
        changed = changed or ordered != queue
        self.ordinary_read_queue = ordered
        self.ordinary_read_wait_until = max(entry["until"] for entry in ordered)
        if changed:
            self._save()
        return ordered[0]["owner"] == owner

    def _release_ordinary_read(self, owner):
        queue = [entry for entry in self.ordinary_read_queue if entry["owner"] != owner]
        if len(queue) == len(self.ordinary_read_queue):
            return
        self.ordinary_read_queue = self._rebalance_read_queue(queue)
        self.ordinary_read_wait_until = max((entry["until"] for entry in queue), default=0.0)
        self._save()

    def _reserve_archive_read(self, owner, now):
        """Called with the existing clock lock; reserve one GET, never a POST."""
        if not getattr(config, "account_conversation_read_interval_secs", 0.0):
            return True
        ready = max(now, self.next_request, self.cooldown_until, self._read_ready(now))
        if ready - now >= 235:
            return False  # An archive HTTP step has a 240 second finite budget.
        if self.archive_read_owner and self.archive_read_until > now:
            return self.archive_read_owner == owner
        if self.last_read_was_archive and self.ordinary_read_wait_until > now:
            return False
        self.archive_read_owner = owner
        self.archive_read_until = ready + 5
        self._save()
        return True

    def _expire_backoff(self):
        now = time.monotonic()
        if self.rate_failures and now - self.last_rate_limit >= 900:
            self.rate_failures = 0
        if self.conversation_read_rate_failures and now - self.last_conversation_read_rate_limit >= 900:
            self.conversation_read_rate_failures = 0

    def _read_cooldown_until(self):
        if not self.conversation_read_rate_failures:
            return 0.0
        return self.last_conversation_read_rate_limit + _backoff_seconds(self.conversation_read_rate_failures)

    def _read_ready(self, now):
        interval, capacity = _read_policy(now, self.rate_failures, self.last_rate_limit,
                                         self.conversation_read_rate_failures, self.last_conversation_read_rate_limit)
        return max(self._read_cooldown_until(),
                   _read_credit(self.conversation_read_bucket, now, interval, capacity,
                                self.next_conversation_read)[2])

    def _consume_read(self, now):
        interval, capacity = _read_policy(now, self.rate_failures, self.last_rate_limit,
                                         self.conversation_read_rate_failures, self.last_conversation_read_rate_limit)
        credit, _, ready = _read_credit(self.conversation_read_bucket, now, interval, capacity,
                                       self.next_conversation_read)
        if ready > now + 0.000001 or self._read_cooldown_until() > now:
            raise AccountRequestDeadlineExceeded("conversation read credit is not ready")
        remaining = max(0.0, credit - 1.0) if interval else 0.0
        self.conversation_read_bucket = {"credit": remaining, "at": now,
                                         "interval": interval, "capacity": capacity}
        self.next_conversation_read = now + max(0.0, 1.0 - remaining) * interval

    def _try_read_slot(self):
        """Claim one durable per-account read slot, releasing on process exit."""
        limit = getattr(config, "account_conversation_read_max_inflight", 0)
        indices = set(self.read_slots)
        if self.state_path is not None:
            prefix = self.state_path.stem + ".read-"
            for path in self.state_path.parent.glob(prefix + "*.lock"):
                suffix = path.name[len(prefix):-len(".lock")]
                if suffix.isdigit():
                    indices.add(int(suffix))
        candidate, busy = None, 0
        try:
            for index in sorted(indices):
                slot = self.read_slots.get(index)
                if slot is None:
                    slot = ProcessMutex(self.state_path.with_suffix(f".read-{index}.lock") if self.state_path else None)
                    self.read_slots[index] = slot
                if not slot.acquire(blocking=False):
                    busy += 1
                elif candidate is None:
                    candidate = slot
                else:
                    slot.release()
            if limit and busy >= limit:
                if candidate is not None:
                    candidate.release()
                return None
            if candidate is None:
                index = max(indices, default=-1) + 1
                slot = ProcessMutex(self.state_path.with_suffix(f".read-{index}.lock") if self.state_path else None)
                self.read_slots[index] = slot
                if not slot.acquire(blocking=False):
                    return None
                candidate = slot
            return candidate
        except BaseException:
            if candidate is not None:
                candidate.release()
            raise

    def _read_slot_available(self):
        """Check current capacity for send-edge priority without claiming it."""
        limit = getattr(config, "account_conversation_read_max_inflight", 0)
        if not limit:
            return True
        indices = set(self.read_slots)
        if self.state_path is not None:
            prefix = self.state_path.stem + ".read-"
            for path in self.state_path.parent.glob(prefix + "*.lock"):
                suffix = path.name[len(prefix):-len(".lock")]
                if suffix.isdigit():
                    indices.add(int(suffix))
        busy = 0
        for index in indices:
            slot = self.read_slots.get(index)
            if slot is None:
                slot = ProcessMutex(self.state_path.with_suffix(f".read-{index}.lock") if self.state_path else None)
                self.read_slots[index] = slot
            if slot.acquire(blocking=False):
                slot.release()
            else:
                busy += 1
        return busy < limit

    def limited(self, retry_after=None, *, evidence=None, retry_after_present=False,
                read_sent_at=None, received_at=None):
        # A conversation GET limit without Retry-After backs off that read lane.
        # Explicit provider waits and limits from other/unknown phases retain
        # the account-wide protection. Successful unrelated HTTP never resets it.
        self._expire_backoff()
        read_only = ((evidence or {}).get("phase") == "conversation_read"
                     and not retry_after_present and retry_after is None)
        now = time.monotonic()
        same_read_incident = (read_only and read_sent_at is not None
                              and self.conversation_read_rate_failures > 0
                              and read_sent_at <= self.last_conversation_read_rate_limit)
        if read_only:
            # Reads already in flight when a limit was observed belong to that
            # incident. Count every response, but do not turn one parallel burst
            # into several exponential retries or extend its persisted deadline.
            if not same_read_incident:
                self.conversation_read_rate_failures += 1
                self.last_conversation_read_rate_limit = now
                self.next_conversation_read = max(
                    self.next_conversation_read, now + _backoff_seconds(self.conversation_read_rate_failures))
            failures = self.conversation_read_rate_failures
            wait = max(0.0, self._read_cooldown_until() - now)
        else:
            self.rate_failures += 1
            self.last_rate_limit = now
            failures = self.rate_failures
            # A valid upstream hint, including zero, supplies this incident's
            # deadline. Reacquiring the clock must not restart that countdown
            # or erase a longer deadline another response already established.
            deadline = (now + _backoff_seconds(failures) if retry_after is None
                        else (now if received_at is None else received_at) + retry_after)
            self.cooldown_until = max(self.cooldown_until, deadline)
            wait = max(0.0, self.cooldown_until - now)
        context = current_request.get()
        observed = {"layer": "upstream_chatgpt", "phase": "unknown", "origin": "http_429",
                    **(evidence or {}), "retry_after_seconds": retry_after or 0.0,
                    "scope": "conversation_read" if read_only else "account",
                    "same_read_incident": same_read_incident,
                    "cooldown_seconds": wait,
                    "cooldown_until": time.time() + wait,
                    "observed_at": time.time(), "account": self.account_key}
        if context is not None:
            observed["request_ref"] = hashlib.sha256((context.owner + ":" + context.request_id).encode()).hexdigest()[:24]
        # Metadata/archiving calls have no generation context. Keep their
        # bounded, sanitized evidence with the cooldown across restarts too.
        self.last_rate_limit_evidence = observed
        self._save()
        if context is not None:
            context.record_limit(observed)
        logger.warning({"event": "account_rate_limited", "account": self.account_key,
                        "consecutive_limits": failures,
                        "retry_after_secs": retry_after or 0.0, "cooldown_secs": wait, **observed})

    def request(self, send, method, url, **kwargs):
        io_cleanup = kwargs.pop("_account_request_io_cleanup", None)
        deadline_at = kwargs.pop("_account_request_deadline_monotonic", None)
        minimum_budget = kwargs.pop("_account_request_minimum_budget_secs", None)
        if type(minimum_budget) not in (int, float) or not math.isfinite(minimum_budget) or minimum_budget <= 0:
            minimum_budget = None
        local_wait = kwargs.pop("_account_request_local_wait", None)
        local_wait_credit_remaining = kwargs.pop("_account_request_local_wait_credit_remaining", None)
        local_wait_reservation_deadline = kwargs.pop("_account_request_local_wait_reservation_deadline", None)
        before_send = kwargs.pop("_account_request_before_send", None)
        preflight = kwargs.pop("_account_request_preflight", None)
        prepared_authority = kwargs.pop("_account_prepared_authority", None)
        transport_model = kwargs.pop("_account_request_model", None)
        transport_conversation = kwargs.pop("_account_request_conversation", None)
        if not isinstance(deadline_at, (int, float)) or isinstance(deadline_at, bool):
            deadline_at = None

        # Existing attempt logs separate local waiting from upstream response
        # time without adding a receipt write or changing any pacing decision.
        local_started_at = time.time()
        local_started_monotonic = time.monotonic()
        transport_started_monotonic = None
        transport_finished_monotonic = None
        local_stage = "before_http"
        local_seconds = {"clock_wait_secs": 0.0, "turn_wait_secs": 0.0,
                         "pace_wait_secs": 0.0, "send_guard_secs": 0.0,
                         "send_marker_secs": 0.0, "post_guard_to_http_secs": 0.0}

        def remaining_budget() -> float | None:
            if deadline_at is None:
                return None
            return float(deadline_at) - time.monotonic()

        def check_stopped():
            if preparing is not None:
                preparing.check_preparation_owner()
            if stop is not None and stop.is_set():
                if preparing is not None:
                    preparing.reject_stopped_preparation()
                raise BackgroundReadStopped("background observation stopped")

        def acquire_with_budget(lock) -> None:
            nonlocal local_stage
            local_stage = "account_wait"
            started = time.monotonic()
            try:
                if stop is not None:
                    # A metadata or unsent preparation thread must be able to
                    # leave a busy local mutex *or* a cross-process flock.
                    while True:
                        check_stopped()
                        remaining = remaining_budget()
                        if remaining is not None and remaining <= 0:
                            raise AccountRequestDeadlineExceeded("account request deadline elapsed before upstream send")
                        if lock.acquire(timeout=.2 if remaining is None else min(.2, remaining)):
                            local_stage = "before_http"
                            return
                remaining = remaining_budget()
                if remaining is None:
                    lock.acquire()
                    local_stage = "before_http"
                    return
                if remaining <= 0 or not lock.acquire(timeout=remaining):
                    raise AccountRequestDeadlineExceeded("account request deadline elapsed before upstream send")
                local_stage = "before_http"
            finally:
                key = "turn_wait_secs" if lock is self.turn_lock else "clock_wait_secs"
                local_seconds[key] += max(0.0, time.monotonic() - started)

        def cap_timeout_before_send() -> None:
            remaining = remaining_budget()
            if remaining is None:
                return
            if minimum_budget is not None and remaining < minimum_budget:
                raise AccountReadRetryBudgetInsufficient("original read retry connection budget unavailable")
            if remaining <= 0:
                raise AccountRequestDeadlineExceeded("account request deadline elapsed before upstream send")
            timeout = kwargs.get("timeout")
            if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
                kwargs["timeout"] = max(0.001, min(float(timeout), remaining))

        def wait_for_pace(delay: float, message: str, reason="account_pace") -> None:
            nonlocal deadline_at, local_stage
            local_stage = "account_wait"
            remaining = remaining_budget()
            # Credit only our configured pacing wait. A provider cooldown is
            # still bounded by the caller's deadline and is never shortened.
            provider_wait = max(self.cooldown_until, self._read_cooldown_until() if is_conversation_read else 0)
            credit = callable(local_wait) and provider_wait <= time.monotonic()
            credit_limit = None
            if credit and callable(local_wait_credit_remaining):
                try:
                    available = local_wait_credit_remaining()
                    credit_limit = (float(available) if isinstance(available, (int, float))
                                    and not isinstance(available, bool) and math.isfinite(available) else 0.0)
                    credit_limit = max(0.0, credit_limit)
                except Exception:
                    credit_limit = 0.0
                # A manual read's extension starts only while its ordinary
                # processing/network budget is still alive. Locks and CPU
                # work never gain a second deadline through this hook.
                credit = credit and remaining is not None and remaining > 0 and credit_limit > 0
            if remaining is not None and (remaining <= 0 or (not credit and delay >= remaining)
                                          or (credit_limit is not None and delay > remaining + credit_limit)):
                raise AccountRequestDeadlineExceeded(message)
            started_wait = time.monotonic()
            if reason == "read_concurrency":
                self.read_capacity_changed.wait(delay)
            elif stop is not None:
                wait = preparing.wait_during_preparation if preparing is not None else stop.wait
                if wait(delay):
                    check_stopped()
            else:
                time.sleep(delay)
            elapsed = max(0.0, time.monotonic() - started_wait)
            local_seconds["pace_wait_secs"] += elapsed
            if credit and elapsed:
                credited = local_wait(elapsed)
                if not isinstance(credited, (int, float)) or isinstance(credited, bool) or not math.isfinite(credited):
                    credited = elapsed
                credited = max(0.0, min(elapsed, float(credited)))
                if deadline_at is not None:
                    deadline_at += credited
            local_stage = "before_http"

        request_target = str(url).split("#", 1)[0]
        parsed_url = urlparse(request_target)
        raw_path = parsed_url.path
        path = raw_path.rstrip("/")
        is_turn = str(method).upper() == "POST" and (path.endswith("/conversation") or path.endswith("/responses"))
        context = current_request.get()
        phase = "conversation" if is_turn else "prepare" if path.endswith("/conversation/prepare") else "account_read"
        if "/conversation/" in path and str(method).upper() == "PATCH":
            phase = "conversation_update"
            body = kwargs.get("json")
            if isinstance(body, dict) and isinstance(body.get("is_archived"), bool):
                phase = "conversation_archive" if body["is_archived"] else "conversation_restore"
        elif "/conversation/" in path and "/attachment/" not in path and str(method).upper() == "GET":
            phase = "conversation_read"
        is_conversation_read = phase == "conversation_read"
        # Only explicitly identified read-only account observations may receive
        # outside the pacing lock.  A conversation bootstrap is a canonical
        # root GET only: do not normalize query, repeated-slash, POST, or other
        # account paths into this allowance.  Other account_read operations
        # include writes and authentication; the phase alone is not sufficient.
        metadata_kind = {
            ("GET", "/backend-api/me"): "account_profile",
            ("GET", "/backend-api/accounts/check/v4-2023-04-27"): "account_subscription",
        }.get((str(method).upper(), path))
        if (str(method).upper() == "GET" and raw_path in {"", "/"}
                and not parsed_url.query and "?" not in request_target):
            metadata_kind = "account_bootstrap"
        body = kwargs.get("json")
        if (str(method).upper() == "POST" and path == "/backend-api/conversation/init"
                and isinstance(body, dict)
                and set(body) == {"gizmo_id", "requested_default_model", "conversation_id", "timezone_offset_min"}
                and all(body[k] is None for k in ("gizmo_id", "requested_default_model", "conversation_id"))
                and isinstance(body["timezone_offset_min"], (int, float))
                and not isinstance(body["timezone_offset_min"], bool)):
            metadata_kind = "account_limits"
        # Only a claimed native text task has its own backend Session and
        # prepare/finalize token. Neither step submits the conversation.
        native_post = getattr(context, "native_text_turn", False) and str(method).upper() == "POST"
        requirements_base = "https://chatgpt.com/backend-api/sentinel/chat-requirements/"
        text_preparation = (native_post and not kwargs.get("stream") and isinstance(body, dict)
                            and ((url == requirements_base + "prepare" and set(body) == {"p"})
                                 or (url == requirements_base + "finalize"
                                     and set(body) == {"prepare_token", "proof_token", "turnstile_token"})))
        text_stream = (native_post and url == "https://chatgpt.com/backend-api/conversation"
                       and bool(transport_model) and kwargs.get("stream") is True)
        concurrent_io = is_conversation_read or metadata_kind is not None or text_preparation or text_stream
        # Only abort a new observation or a proven pre-send wait. Receipts,
        # ongoing reads and an already-submitted turn still have to settle.
        from services.pool_admission import ExecutionContext
        binding_read = (is_conversation_read and current_original_read_owner.get() is None
                        and current_archive_guard.get() is None and current_archive_read_owner.get() is None)
        preparing = (context if isinstance(context, ExecutionContext) and context.is_preparing()
                     and (binding_read or phase in ("account_read", "prepare", "conversation")) else None)
        observation = metadata_kind is not None or (str(method).upper() == "GET" and path.endswith("/models"))
        stop = (preparing.admission._stop if preparing is not None else
                background_read_stop.get() if observation else None)
        archive_guard = current_archive_guard.get() if phase in {
            "conversation_read", "conversation_archive", "conversation_restore"} else None
        read_owner = current_archive_read_owner.get() if archive_guard is not None else None
        original_read_owner = current_original_read_owner.get() if is_conversation_read else None
        # A live product is continuing its own conversation. Its pre-send
        # check and next message need no place behind background lookups.
        # Use the same read credit, concurrency, cooldown and send clocks.
        sender = current_sender_exact_read.get() if binding_read else None
        sender_context = (context if isinstance(context, ExecutionContext) and isinstance(sender, tuple)
                          and len(sender) == 4 and sender[0] is context else None)
        held = (preparing.held_listing_conversation if preparing is not None else
                sender_context.held_listing_conversation if sender_context is not None else None)
        same_account = bool(held and held[0] == self.account_key)
        sender_check = bool(sender_context and same_account and sender[2] == held[1]
                            and raw_path == "/backend-api/conversation/" + held[1] and not parsed_url.query)
        live_check = bool(same_account and binding_read and raw_path == "/backend-api/conversation/" + held[1]
                          and not parsed_url.query and (preparing is not None or sender_check))
        target_conversation = body.get("conversation_id") if isinstance(body, dict) else transport_conversation
        live_send = (preparing is not None and same_account and (text_preparation or (
            str(method).upper() == "POST" and target_conversation == held[1]
            and raw_path in ("/backend-api/conversation", "/backend-api/f/conversation",
                             "/backend-api/f/conversation/prepare"))))
        ordinary_owner = (("held-original-result:" + uuid.uuid4().hex) if live_check else
                          (original_read_owner or uuid.uuid4().hex)
                          if is_conversation_read and not read_owner else None)
        ordinary_registered = False
        read_slot = None
        read_slot_transferred = False
        read_slot_release_lock = threading.Lock()

        def release_read_slot():
            nonlocal read_slot
            with read_slot_release_lock:
                slot, read_slot = read_slot, None
            if slot is not None:
                slot.release()
                self.read_capacity_changed.set()
        if archive_guard is not None:
            archive_guard()
            # Each HTTP step must finish inside the renewed 300s work claim.
            # Revalidate again after pacing, immediately before the send edge.
            archive_deadline = time.monotonic() + 240
            deadline_at = min(deadline_at, archive_deadline) if deadline_at is not None else archive_deadline
        raw_model = (kwargs.get("json") or {}).get("model") if isinstance(kwargs.get("json"), dict) else None
        if not isinstance(raw_model, str) or len(raw_model) > 160:
            raw_model = transport_model
        model = raw_model if isinstance(raw_model, str) and len(raw_model) <= 160 else None
        request_ref = hashlib.sha256((context.owner + ":" + context.request_id).encode()).hexdigest()[:24] if context else None
        archive_observation = (current_archive_observation.get() or {}) if archive_guard is not None else {}
        request_ref = request_ref or archive_observation.get("request_ref")

        def context_timing_fields(started_at):
            """Project finite, request-local timings into the existing attempt log."""
            fields = {}
            claimed_at = getattr(context, "claimed_at", None) if context is not None else None
            if (type(claimed_at) in (int, float) and math.isfinite(claimed_at)
                    and math.isfinite(local_started_at) and math.isfinite(started_at)):
                fields.update(
                    claim_to_local_start_secs=round(max(0.0, local_started_at - claimed_at), 6),
                    claim_to_http_secs=round(max(0.0, started_at - claimed_at), 6),
                )
            attempt_fields = getattr(context, "attempt_timing_fields", None) if context is not None else None
            if callable(attempt_fields):
                try:
                    for key, value in attempt_fields().items():
                        if (key in {"backend_construct_secs", "binding_lock_wait_secs",
                                    "final_guard_writer_wait_secs", "final_guard_transaction_secs"}
                                and type(value) in (int, float) and math.isfinite(value) and value >= 0):
                            fields[key] = round(value, 6)
                except Exception:
                    pass  # Optional diagnostics never alter transport behavior.
            return fields

        retry_after = received_at = None

        def observed_send(send_method, send_url, send_phase, *, read_started=None, **send_kwargs):
            nonlocal retry_after, received_at, transport_started_monotonic, transport_finished_monotonic
            # Count actual transport attempts, including metadata/preflight GETs.
            # Never log URLs, request bodies/headers, response bodies or exception
            # messages: conversation URLs and signed downloads can contain secrets.
            endpoint = urlparse(str(send_url)).path.rstrip("/")
            endpoint_kind = metadata_kind or send_phase
            if "/attachment/" in endpoint:
                endpoint_kind = "attachment"
            elif "/files/" in endpoint or endpoint.endswith("/files"):
                endpoint_kind = "files"
            elif endpoint.endswith("/tasks"):
                endpoint_kind = "tasks"
            elif endpoint.endswith("/models"):
                endpoint_kind = "models"
            elif "/sentinel/" in endpoint:
                endpoint_kind = "requirements"
            elif endpoint.endswith("/conversations"):
                endpoint_kind = "conversation_list"
            response = None
            transport_error = None
            transport_code = None
            transport_snapshot = {}
            if preparing is not None:
                preparing.begin_transport()
            else:
                check_stopped()
            started = time.monotonic()
            started_at = time.time()
            if is_conversation_read:
                transport_started_monotonic = started
            try:
                if read_started is not None:
                    read_started(started)
                response = send(send_method, send_url, **send_kwargs)
                if getattr(response, "status_code", None) == 429:
                    received_at = time.monotonic()
                    retry_after = _parse_retry_after((getattr(response, "headers", None) or {}).get("Retry-After"))
                return response
            except Exception as exc:
                # This bit is intentionally transient: a direct original-result
                # reader may release only after this actual conversation GET
                # entered transport. Pacer/credential/deadline errors happen
                # before observed_send and therefore never receive it. Candidate
                # scans are still rejected later by their candidate evidence.
                if is_conversation_read:
                    try:
                        exc._original_result_get_attempted = True
                    except Exception:
                        pass
                # Exception messages/URLs may contain credentials. Retain only
                # known class names and a numeric transport code for diagnosis.
                names = {"TimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout", "ConnectionError",
                         "ConnectionResetError", "SSLError", "ProxyError", "DNSError", "OSError",
                         "CurlError", "RequestsError", "RequestException", "CertificateVerifyError"}
                transport_error = next((cls.__name__ for cls in type(exc).__mro__
                                        if cls.__name__ in names), "other")
                try:
                    code = getattr(exc, "code", None)
                except Exception:
                    code = None
                if isinstance(code, int) and not isinstance(code, bool) and 0 <= code <= 999:
                    transport_code = int(code)
                try:
                    transport_snapshot = _transport_snapshot(getattr(exc, "response", None))
                except Exception:
                    pass
                raise
            finally:
                if is_conversation_read:
                    # The caller may still wait to reacquire the account lock
                    # after this I/O thread completes. Keep that wait out of
                    # the measured upstream transport duration.
                    transport_finished_monotonic = time.monotonic()
                verb = str(send_method).upper()
                status = getattr(response, "status_code", None)
                try:
                    timeout = send_kwargs.get("timeout")
                    timeout = (float(timeout) if isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
                               and math.isfinite(timeout) and timeout > 0 else None)
                except (ValueError, TypeError, OverflowError):
                    timeout = None
                logger.info({"event": "account_http_attempt", "account": self.account_key,
                             "request_ref": request_ref, "layer": "upstream_chatgpt",
                             "work_ref": archive_observation.get("work_ref"),
                             "archive_step": current_archive_step.get() if archive_guard is not None else None,
                             "method": verb if verb in {"GET", "POST", "PATCH", "PUT", "DELETE", "HEAD", "OPTIONS"} else "OTHER",
                             "phase": send_phase, "endpoint_kind": endpoint_kind, "started_at": started_at,
                             "headers_elapsed_secs": round(time.monotonic() - started, 6),
                             "local_started_at": local_started_at,
                             **context_timing_fields(started_at),
                             **{key: round(value, 6) for key, value in local_seconds.items()},
                             "status_code": status if isinstance(status, int) and not isinstance(status, bool) else None,
                             "outcome": "response" if response is not None else "transport_error",
                             "transport_error_type": transport_error, "transport_error_code": transport_code,
                             **(transport_snapshot if response is None else _transport_snapshot(response)),
                             "request_timeout_secs": timeout,
                             "stream": bool(send_kwargs.get("stream"))})
        # Serialize only the send edge. The account activity reservation lives
        # in PoolAdmission until the response stream is terminal; holding this
        # file lock for the whole stream would silently force capacity back to 1.
        if is_turn:
            acquire_with_budget(self.turn_lock)
        pacing_held = is_turn
        turn_held = is_turn
        release_lock = threading.Lock()

        def release_pacing():
            nonlocal pacing_held
            with release_lock:
                if pacing_held:
                    pacing_held = False
                    self.turn_lock.release()

        def release_turn():
            nonlocal turn_held
            with release_lock:
                if turn_held:
                    turn_held = False
                    if context is not None and not getattr(context, "_prepared_authority_rejected", False):
                        context.release_turn()

        def wait_for_send_edge(message):
            # Enter and return with the existing clock held. The ordinary-read
            # FIFO remains the admission order; credit only changes its due edge.
            nonlocal clock_held
            while True:
                now = time.monotonic()
                delay = max(self.next_request, self.cooldown_until,
                            self.next_turn if is_turn else 0.0) - now
                yield_to_read = False
                if not is_conversation_read:
                    queue = [entry for entry in self.ordinary_read_queue if entry["until"] > now]
                    if len(queue) != len(self.ordinary_read_queue):
                        self.ordinary_read_queue = queue
                        self.ordinary_read_wait_until = max((entry["until"] for entry in queue), default=0.0)
                        self._save()
                    archive_busy = self.archive_read_owner and self.archive_read_until > now
                    if queue and not archive_busy and (not live_send or delay > 0):
                        read_ready = max(self.next_request, self.cooldown_until, self._read_ready(now))
                        if read_ready <= now and self._read_slot_available():
                            delay = max(delay, min(1.0, max(0.1, config.account_request_interval_secs)))
                            yield_to_read = True
                        elif delay > 0 and read_ready <= now + delay:
                            # A queued read becomes due during our pacing wait.
                            # Let it wake instead of sleeping across its edge
                            # while holding the clock needed by that reader.
                            yield_to_read = True
                # A legal metadata/preparation request can run while this
                # turn alone is waiting for its later message interval.
                turn_only_wait = text_stream and self.next_turn > max(now, self.next_request, self.cooldown_until)
                # A provider-wide Retry-After can be minutes long. Keep the
                # durable floor, not the shared clock, while it is in force.
                # Reacquire and reload: a peer may have extended it meanwhile.
                if not yield_to_read and not turn_only_wait and self.cooldown_until <= now:
                    if delay > 0:
                        wait_for_pace(delay, message)
                    return
                self.lock.release()
                clock_held = False
                wait_for_pace(delay, message)
                acquire_with_budget(self.lock)
                clock_held = True
                check_stopped()
                self._expire_backoff()

        try:
            while True:
                # This check is read-only and deliberately outside the account
                # lock. Loss of authority demotes only priority, never the read.
                revoked = sender_check and live_check and not sender_context.owns_sender_exact_read(*sender[1:])
                acquire_with_budget(self.lock)
                try:
                    now = time.monotonic()
                    if (sender_check and live_check and (revoked or sender_context._renewal_ended.is_set()
                            or now >= sender_context._sender_exact_until)):
                        if ordinary_registered:
                            self._release_ordinary_read(ordinary_owner)
                            ordinary_registered = False
                        live_check = False
                        ordinary_owner = uuid.uuid4().hex
                    wait_reason = "account_pace"
                    read_delay = max(self.next_request, self.cooldown_until,
                                     self._read_ready(now) if is_conversation_read else 0) - now
                    if is_conversation_read and read_owner:
                        if not self._reserve_archive_read(read_owner, now):
                            other = self.archive_read_until if self.archive_read_until > now else 0.0
                            ordinary = self.ordinary_read_wait_until if self.last_read_was_archive else 0.0
                            # Another archive ticket or an ordinary FIFO lease can
                            # finish and release early.  It is a dynamic admission
                            # condition, unlike the persisted pacing floors above:
                            # recheck it on the ordinary reader's bounded polling
                            # cadence instead of sleeping through its whole lease.
                            # Keep real read/cooldown/request floors intact.
                            reservation_wait = max(0.0, other - now, ordinary - now)
                            if reservation_wait:
                                retry_check = min(1.0, max(0.1, config.account_request_interval_secs))
                                read_delay = max(read_delay, min(reservation_wait, retry_check))
                    elif live_check:
                        if self.archive_read_owner and self.archive_read_until > now:
                            read_delay = max(read_delay, min(1.0, self.archive_read_until - now))
                        if read_delay > 0 or self.ordinary_read_queue:
                            # The same FIFO also keeps an active reader's place while it
                            # sleeps outside the account mutex. An idle clock needs no ticket.
                            read_delay = min(read_delay, 10.0)
                            reservation_deadline = now + 30 if deadline_at is None else min(deadline_at, now + 30)
                            is_head = self._ordinary_read_turn(
                                ordinary_owner, now, read_delay, deadline=reservation_deadline,
                            )
                            ordinary_registered = True
                            if not is_head:
                                read_delay = max(read_delay, min(1.0, max(0.1, config.account_request_interval_secs)))
                    elif is_conversation_read and ordinary_owner:
                        if self.archive_read_owner and self.archive_read_until > now:
                            read_delay = max(read_delay, self.archive_read_until - now)
                        reservation_deadline = deadline_at
                        if callable(local_wait_reservation_deadline):
                            try:
                                value = local_wait_reservation_deadline()
                                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                                        and math.isfinite(value)):
                                    reservation_deadline = value
                            except Exception:
                                pass
                        if preparing is not None:
                            # Renew a preparation ticket while waiting, keeping
                            # the same FIFO position and real provider floors.
                            # A crash or a contended cleanup cannot leave a
                            # dead owner in front for an entire long cooldown.
                            read_delay = min(read_delay, 10.0)
                            reservation_deadline = (now + 30 if reservation_deadline is None
                                                    else min(reservation_deadline, now + 30))
                        ordinary_turn = self._ordinary_read_turn(
                            ordinary_owner, now, read_delay, deadline=reservation_deadline,
                        )
                        ordinary_registered = True
                        if not ordinary_turn:
                            # Give the reserved reader time to wake. Do not
                            # consume another full upstream interval locally,
                            # or add a whole second to fractional HTTP pacing.
                            retry_check = min(1.0, max(0.1, config.account_request_interval_secs))
                            read_delay = max(read_delay, retry_check)
                    if is_conversation_read and read_delay <= 0:
                        self.read_capacity_changed.clear()
                        read_slot = self._try_read_slot()
                        if read_slot is None:
                            read_delay, wait_reason = 0.1, "read_concurrency"
                        else:
                            wait_reason = "account_pace"
                except BaseException:
                    self.lock.release()
                    raise
                if not concurrent_io or read_delay <= 0:
                    break
                # Waiting for a safe read must not occupy the shared send-edge lock
                # and delay a generation POST that is otherwise ready. Reload
                # all deadlines under the cross-process lock after waking.
                self.lock.release()
                wait_for_pace(read_delay, "account request deadline elapsed during read wait",
                              wait_reason)
            clock_held = True
            response = None
            clean_response = False
            floor_durable = False
            marker_persisted = False
            post_guard_started = None
            try:
                from services.pool_admission import PreparedAuthorityDeferred, PreparedCapacityDeferred
                prepared_message_id, prepared_cursor = (None, None)
                if isinstance(context, ExecutionContext) and is_turn and path.endswith("/conversation"):
                    prepared_message_id, prepared_cursor = _prepared_upload(kwargs)
                capacity_deadline = None
                authority_deadline = None
                authority_retries = 0
                original_deadline = deadline_at
                while True:
                    generation = context.admission.capacity_generation() if prepared_message_id else None
                    try:
                        check_stopped()
                        self._expire_backoff()
                        wait_for_send_edge("account request deadline elapsed during cooldown wait")
                        check_stopped()
                        if authority_deadline is not None:
                            # Do not issue another preflight using a stale session.
                            context.verify_prepared_authority()
                        refresh = (getattr(context, "image_capability_refresh", lambda: None)()
                                   if context is not None and is_turn else None)
                        if refresh is not None:
                            # Prepared images must not loop through uploads because
                            # their capacity observation expired during local pacing.
                            # Metadata uses this same clock: release it before reading,
                            # retain the original turn, then apply its new pace and all
                            # ordinary claim/binding/capacity guards again.
                            self.lock.release()
                            clock_held = False
                            refresh_deadline = time.monotonic() + 240
                            if deadline_at is not None:
                                refresh_deadline = min(refresh_deadline, deadline_at)
                            refresh(refresh_deadline)
                            acquire_with_budget(self.lock)
                            clock_held = True
                            self._expire_backoff()
                            wait_for_send_edge("account request deadline elapsed after capability read")
                        if preflight is not None:
                            # A superseded original may arrive during the cooldown.
                            # Keep the raw, non-credit preflight path. Its send edge
                            # also yields to eligible ordinary reads without recursively
                            # entering the paced session or retaining their clock.
                            def read_original(read_method, read_url, **read_kwargs):
                                if str(read_method).upper() != "GET":
                                    raise ValueError("submission preflight must be read-only")
                                wait_for_send_edge("preflight deadline elapsed")
                                remaining = remaining_budget()
                                if remaining is not None:
                                    if remaining <= 0:
                                        raise AccountRequestDeadlineExceeded("preflight deadline elapsed")
                                    read_kwargs["timeout"] = min(float(read_kwargs.get("timeout", 60)), remaining)
                                self.next_request = time.monotonic() + min(60.0, config.account_request_interval_secs * 2 ** min(self.rate_failures, 4))
                                self._save()
                                sent_at = time.monotonic()
                                try:
                                    response = observed_send(read_method, read_url, "conversation_preflight", **read_kwargs)
                                finally:
                                    # Persisting the reservation can itself take time.
                                    # Correct its floor from the actual transport edge
                                    # before another caller can acquire this clock.
                                    self.next_request = max(self.next_request, sent_at + min(60.0, config.account_request_interval_secs * 2 ** min(self.rate_failures, 4)))
                                    self._save()
                                if response.status_code == 429:
                                    request_id = (response.headers.get("x-request-id") or response.headers.get("openai-request-id"))
                                    safe_id = request_id if isinstance(request_id, str) and len(request_id) <= 160 and request_id.isascii() and not any(c.isspace() for c in request_id) else None
                                    self.limited(retry_after, received_at=received_at,
                                                 retry_after_present="Retry-After" in response.headers,
                                                 evidence={"phase": "conversation_preflight", "model": model, "origin": "http_429", "upstream_request_id": safe_id})
                                return response
                            preflight(read_original)
                            # The metadata GET does not bypass the account request pace.
                            wait_for_send_edge("deadline elapsed after preflight")
                        if context is not None and is_turn:
                            started_guard = time.monotonic()
                            try:
                                commit_marker = getattr(context, "before_send_with_marker", None)
                                if callable(commit_marker):
                                    if prepared_message_id:
                                        marker_options = dict(defer_prepared_capacity=True,
                                                              prepared_message_id=prepared_message_id)
                                        if (context.kind == "text" and prepared_authority and prepared_cursor
                                                and kwargs.get("json") is None
                                                and isinstance(kwargs.get("data"), (str, bytes))):
                                            marker_options["prepared_authority"] = prepared_authority
                                            marker_options["prepared_cursor"] = prepared_cursor
                                            if authority_deadline is None:
                                                # Include the first settings lock and the receipt snapshot.
                                                # Capacity-only waits keep their own original deadline.
                                                context._prepared_authority_deadline = min(
                                                    limit for limit in (time.monotonic() + 30.0, original_deadline,
                                                                        capacity_deadline) if limit is not None)
                                        commit_marker(**marker_options)
                                    else:
                                        commit_marker()
                                    marker_persisted = True
                                else:
                                    context.before_send()
                            finally:
                                local_seconds["send_guard_secs"] += max(0.0, time.monotonic() - started_guard)
                            post_guard_started = time.monotonic()
                    except PreparedAuthorityDeferred:
                        now = time.monotonic()
                        if authority_deadline is None:
                            authority_deadline = context._prepared_authority_deadline
                        if authority_retries >= 2 or now >= authority_deadline:
                            context.expire_prepared_authority()
                        authority_retries += 1
                        deadline_at = authority_deadline
                        self.lock.release()
                        clock_held = False
                        release_pacing()
                        context.admission.wait_capacity(generation, min(5.0, authority_deadline - now))
                        try:
                            acquire_with_budget(self.turn_lock)
                            pacing_held = True
                            acquire_with_budget(self.lock)
                            clock_held = True
                        except AccountRequestDeadlineExceeded:
                            if (original_deadline is None or authority_deadline < original_deadline):
                                context.expire_prepared_authority()
                            raise
                        continue
                    except AccountRequestDeadlineExceeded:
                        if (authority_deadline is not None and time.monotonic() >= authority_deadline
                                and (original_deadline is None or authority_deadline < original_deadline)):
                            context.expire_prepared_authority()
                        raise
                    except PreparedCapacityDeferred:
                        if not prepared_message_id:
                            raise
                        now = time.monotonic()
                        if capacity_deadline is None:
                            capacity_deadline = now + 3.0
                            if deadline_at is not None:
                                capacity_deadline = min(capacity_deadline, deadline_at)
                        if now >= capacity_deadline:
                            context.expire_prepared_capacity()
                            raise AssertionError("capacity timeout did not reject")
                        self.lock.release()
                        clock_held = False
                        release_pacing()
                        # In-process releases signal a generation; the bounded
                        # timeout also covers releases from another process.
                        context.admission.wait_capacity(generation, min(.25, capacity_deadline - now))
                        acquire_with_budget(self.turn_lock)
                        pacing_held = True
                        acquire_with_budget(self.lock)
                        clock_held = True
                        continue
                    break
                deadline_at = original_deadline
                if preparing is None:
                    check_stopped()
                if callable(before_send):
                    before_send()
                if archive_guard is not None:
                    archive_guard()
                # Receipt persistence and final fences must not consume the
                # interval reserved for the following upstream request.
                now = time.monotonic()
                cap_timeout_before_send()
                factor = 2 ** min(self.rate_failures, 4)
                self.next_request = now + min(60.0, config.account_request_interval_secs * factor)
                read_correction_applied = False

                def persist_actual_start(sent_at):
                    nonlocal read_correction_applied
                    self.next_request = max(self.next_request, sent_at + min(60.0, config.account_request_interval_secs * factor))
                    if is_turn:
                        self.next_turn = max(self.next_turn, sent_at + min(300.0, config.account_message_interval_secs * factor))
                        self.last_turn_started = sent_at
                    if is_conversation_read and not read_correction_applied:
                        delay = max(0.0, sent_at - now)
                        self.conversation_read_bucket["at"] += delay
                        self.next_conversation_read += delay
                        read_correction_applied = True
                    self._save()

                if is_conversation_read:
                    self._consume_read(now)
                    self.last_read_was_archive = archive_guard is not None
                    if read_owner and self.archive_read_owner == read_owner:
                        self.archive_read_owner = None
                        self.archive_read_until = 0.0
                    if ordinary_owner:
                        self._complete_read_turn(ordinary_owner)
                        ordinary_owner = None
                if is_turn:
                    self.next_turn = now + min(300.0, config.account_message_interval_secs * factor)
                    logger.info({"event": "account_message_start", "account": self.account_key,
                                 "since_previous_secs": None if self.last_turn_started is None else round(now - self.last_turn_started, 3),
                                 "minimum_interval_secs": min(300.0, config.account_message_interval_secs * factor),
                                 "layer": "upstream_chatgpt", "phase": phase, "model": model,
                                 "request_ref": request_ref, **(context.log_fields() if context else {})})
                    self.last_turn_started = now
                # Reserve the interval before sending. Restarting after an
                # unknown response must not erase the account's wait period.
                self._save()
                # Saving pacing state and the submission receipt can consume
                # part of the declared budget; cap once more at the send edge.
                cap_timeout_before_send()
                if (context is not None and is_turn and not marker_persisted
                        and hasattr(context, "record_stage")):
                    started_marker = time.monotonic()
                    try:
                        context.record_stage("send_call_started")
                    finally:
                        local_seconds["send_marker_secs"] += max(0.0, time.monotonic() - started_marker)
                sent_at = time.monotonic()
                if post_guard_started is not None:
                    local_seconds["post_guard_to_http_secs"] += max(0.0, sent_at - post_guard_started)
                try:
                    if concurrent_io:
                        # Publish the actual transport start before another task
                        # can prepare or send on this account.
                        # The caller still joins this one timeout-limited request;
                        # no retry, detached task or new scheduling queue is added.
                        entered = threading.Event()
                        outcome = {}
                        def transport_started(at):
                            outcome["started_at"] = at
                            entered.set()
                        def run_transport():
                            try:
                                # Thread scheduling consumes the same pre-send
                                # budget; an expired caller must not send later.
                                cap_timeout_before_send()
                                outcome["response"] = observed_send(method, url, phase,
                                    read_started=transport_started, **kwargs)
                            except BaseException as exc:
                                outcome["error"] = exc
                            finally:
                                if callable(io_cleanup):
                                    try:
                                        io_cleanup()
                                    except Exception:
                                        logger.warning({"event": "account_read_transport_cleanup_failed",
                                                        "account": self.account_key})
                                entered.set()
                        worker_context = copy_context()
                        worker = threading.Thread(target=worker_context.run, args=(run_transport,),
                                                  name="account-http-io")
                        worker.start()
                        reservation_error = None
                        try:
                            entered.wait()
                            if "started_at" not in outcome:
                                raise outcome["error"]
                            sent_at = outcome["started_at"]
                            persist_actual_start(sent_at)
                            floor_durable = True
                        except BaseException as exc:
                            reservation_error = exc
                        # Reacquisition reloads the newest cross-process state.
                        # A late 200 cannot erase another read's newer 429/queue.
                        # On a failed correction retain the lock until the
                        # joined response/final save; the old floor is too early.
                        if floor_durable:
                            self.lock.release()
                            clock_held = False
                            if text_stream:
                                # The next turn may start at its persisted interval.
                                # The physical slot still belongs to this stream.
                                release_pacing()
                        try:
                            # Reap the transport even on caller interruption;
                            # never leave an unobserved send running after return.
                            while worker.is_alive():
                                try:
                                    worker.join()
                                except BaseException as exc:
                                    reservation_error = reservation_error or exc
                        finally:
                            # An interrupted entered.wait() may precede the worker's
                            # actual call. Repair the floor from its joined result.
                            sent_at = outcome.get("started_at", sent_at)
                            response = outcome.get("response")
                            clean_response = (floor_durable and (not kwargs.get("stream") or text_stream)
                                              and reservation_error is None and "error" not in outcome
                                              and getattr(response, "status_code", None) == 200)
                            # This is result/cooldown reconciliation, not a new
                            # send admission. It can outlast the send budget;
                            # discarding a received 429 would lose its cooldown.
                            # For these 200s the actual start is already durable.
                            # Text streams keep their turn slot through close and
                            # still record explicit SSE limits in paced_lines.
                            if not clock_held and not clean_response:
                                self.lock.acquire()
                                clock_held = True
                        if "error" in outcome:
                            if reservation_error is not None:
                                raise reservation_error from outcome["error"]
                            raise outcome["error"]
                    else:
                        response = observed_send(method, url, phase, **kwargs)
                finally:
                    # Keep the pre-send durable reservation for crash safety,
                    # then account for its I/O delay even if transport fails.
                    if clock_held and not floor_durable:
                        persist_actual_start(sent_at)
                release_pacing()
                response_headers = getattr(response, "headers", {}) or {}
                upstream_id = response_headers.get("x-request-id") or response_headers.get("openai-request-id")
                safe_id = upstream_id if isinstance(upstream_id, str) and len(upstream_id) <= 160 and upstream_id.isascii() and not any(c.isspace() for c in upstream_id) else None
                if response.status_code == 429:
                    self.limited(retry_after, received_at=received_at,
                                 retry_after_present="Retry-After" in response_headers,
                                 read_sent_at=sent_at if is_conversation_read else None,
                                 evidence={"phase": phase, "model": model, "origin": "http_429", "upstream_request_id": safe_id})
                if concurrent_io and reservation_error is not None:
                    response.close()
                    raise reservation_error
            finally:
                if not clock_held and response is not None and not clean_response:
                    response.close()
                if clock_held:
                    self.lock.release()
            # The send floor and any HTTP 429 cooldown are already durable.
            # Receipt I/O must finish before returning the response, but must
            # not keep unrelated preparation requests behind this account lock.
            if context is not None and is_turn and hasattr(context, "record_stage"):
                try:
                    context.record_stage("response_headers_received", status_code=response.status_code,
                                         upstream_request_id=safe_id)
                except BaseException:
                    response.close()
                    raise
            if is_turn and kwargs.get("stream") and 200 <= response.status_code < 300:
                close = response.close
                def close_turn():
                    try:
                        return close()
                    finally:
                        release_turn()
                response.close = close_turn
                # Some upstream limits arrive inside HTTP-200 SSE. Observe only
                # explicit error envelopes, never the assistant's text content.
                lines = response.iter_lines
                def paced_lines(*args, **line_kwargs):
                    limited = False
                    first_output = False
                    try:
                        for line in lines(*args, **line_kwargs):
                            is_limit = not limited and rate_limited_event(line)
                            if is_limit:
                                limit_received_at = time.monotonic()
                                limit_delay = rate_limit_retry_after(line)
                            if not first_output and line:
                                first_output = True
                                if context is not None and hasattr(context, "record_stage"):
                                    context.record_stage("first_output")
                            if is_limit:
                                with self.lock:
                                    self.limited(limit_delay, received_at=limit_received_at, evidence={"phase": "conversation_stream", "model": model, "origin": "sse_rate_limit", "upstream_request_id": safe_id})
                                limited = True
                            yield line
                    finally:
                        close_turn()
                response.iter_lines = paced_lines
            else:
                release_turn()
            if is_conversation_read and kwargs.get("stream"):
                # Header delivery does not end a streaming GET. Keep the
                # per-account slot until close or either iterator finishes.
                close_read = response.close

                def close_read_response():
                    try:
                        return close_read()
                    finally:
                        future = getattr(response, "stream_task", None)
                        add_done_callback = getattr(future, "add_done_callback", None)
                        if callable(add_done_callback):
                            # `_send_with_bounded_stream_close` only asks the
                            # native stream to stop. Its response close returns
                            # before perform exits, so keep capacity until the
                            # stream Future has actually completed.
                            add_done_callback(lambda _future: release_read_slot())
                        else:
                            release_read_slot()

                def finish_read_iterator(iterator):
                    def consume(*args, **options):
                        try:
                            yield from iterator(*args, **options)
                        finally:
                            close_read_response()
                    return consume

                response.close = close_read_response
                for name in ("iter_lines", "iter_content"):
                    iterator = getattr(response, name, None)
                    if callable(iterator):
                        setattr(response, name, finish_read_iterator(iterator))
                read_slot_transferred = True
            return response
        except BaseException as exc:
            if is_conversation_read:
                # Only typed timings and a transport-edge bit leave this layer.
                # In particular, neither the conversation URL nor exception
                # text is retained on the original request receipt.
                try:
                    waited = sum(local_seconds[key] for key in (
                        "clock_wait_secs", "pace_wait_secs", "turn_wait_secs"))
                    exc._account_read_diagnostic = {
                        "read_stage": ("transport_started" if transport_started_monotonic is not None
                                       else local_stage),
                        "local_wait_secs": round(max(0.0, waited), 3),
                        "transport_elapsed_secs": (round(max(0.0, transport_finished_monotonic - transport_started_monotonic), 3)
                                                   if transport_started_monotonic is not None
                                                   and transport_finished_monotonic is not None else None),
                        "elapsed_secs": round(max(0.0, time.monotonic() - local_started_monotonic), 3),
                    }
                except Exception:
                    pass  # Diagnostics must never alter recovery cleanup.
            release_pacing()
            release_turn()
            raise
        finally:
            if context is not None and is_turn:
                for name in ("_prepared_authority_fence", "_prepared_authority_deadline", "_prepared_authority_rejected"):
                    if hasattr(context, name):
                        delattr(context, name)
            if not read_slot_transferred:
                release_read_slot()
            if ordinary_owner and ordinary_registered:
                # Deadline/preflight/transport failure must not leave a live
                # caller's place blocking the following result reader.
                # Never wait indefinitely after the caller's deadline. Its
                # own FIFO reservation expires by that same deadline, so a
                # contended cleanup can safely leave it for the normal sweep.
                cleanup_held = False
                try:
                    remaining = remaining_budget()
                    if preparing is not None and (stop.is_set() or preparing._renewal_ended.is_set()):
                        # A peer can still be saving its response. Do not block
                        # shutdown on it. This owner's ticket also has a lease.
                        remaining = .2 if remaining is None else min(.2, remaining)
                    cleanup_held = (self.lock.acquire() if remaining is None else
                                    self.lock.acquire(timeout=remaining) if remaining > 0 else
                                    self.lock.acquire(blocking=False))
                    if cleanup_held:
                        self._release_ordinary_read(ordinary_owner)
                except Exception as exc:
                    logger.warning({"event": "result_read_reservation_cleanup_failed",
                                    "account": self.account_key, "error_type": type(exc).__name__})
                finally:
                    if cleanup_held:
                        self.lock.release()


def rate_limited_event(line) -> bool:
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    if not isinstance(line, str) or not line.startswith("data:"):
        return False
    try:
        event = json.loads(line[5:].strip())
    except (ValueError, TypeError):
        return False
    if not isinstance(event, dict):
        return False
    error = event.get("error")
    if not error and event.get("type") == "error":
        error = event
    if not isinstance(error, dict):
        return False
    code = str(error.get("code") or error.get("type") or "").lower()
    message = str(error.get("message") or "").lower()
    return code in {"rate_limit_exceeded", "rate_limit_error", "too_many_requests"} or "too many requests" in message


def _parse_retry_after(value) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        seconds = float(value)
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    except ValueError:
        try:
            target = parsedate_to_datetime(value)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def retry_after_seconds(value) -> float:
    return _parse_retry_after(value) or 0.0


def rate_limit_retry_after(line) -> float | None:
    if not rate_limited_event(line):
        return None
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    event = json.loads(line[5:].strip())
    error = event.get("error") or event
    value = error.get("retry_after_seconds", error.get("retry_after"))
    return _parse_retry_after(str(value)) if value is not None else None


def account_pacing_snapshot(account, now=None, *, include_turn=True, include_conversation_read=False):
    """Read the original clock without booking or advancing a send interval."""
    now = time.time() if now is None else now
    identity = str(account.get("account_id") or account.get("provider_account_identity") or account.get("access_token") or "")
    key = hashlib.sha256(identity.encode()).hexdigest()
    path = DATA_DIR / "account_request_clocks" / f"{key}.json"
    try:
        saved = json.loads(path.read_text())
    except FileNotFoundError:
        return {"next_at": now, "cooldown_until": None}
    except (OSError, ValueError):
        return {"next_at": None, "cooldown_until": None}
    fields = ("next_request", "next_turn", "cooldown_until") if include_turn else ("next_request", "cooldown_until")
    values = [saved.get(field) for field in fields]
    if include_conversation_read:
        values.append(saved.get("next_conversation_read", 0.0))
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        return {"next_at": None, "cooldown_until": None}
    cooldown = saved["cooldown_until"]
    if include_conversation_read:
        try:
            failures = max(0, int(saved.get("conversation_read_rate_failures", 0)))
            limited_at = float(saved.get("last_conversation_read_rate_limit", 0.0))
            if not math.isfinite(limited_at):
                raise ValueError("Invalid saved conversation read limit")
        except (TypeError, ValueError, OverflowError):
            return {"next_at": None, "cooldown_until": None}
        if failures:
            cooldown = max(cooldown, limited_at + _backoff_seconds(failures))
        try:
            last_global_limit = float(saved.get("last_rate_limit", 0.0))
            if not math.isfinite(last_global_limit):
                raise ValueError("Invalid saved account rate limit")
            interval, capacity = _read_policy(now, max(0, int(saved.get("rate_failures", 0))),
                                             last_global_limit, failures, limited_at)
            bucket = _checked_read_bucket(saved.get("conversation_read_bucket"))
            values.append(_read_credit(bucket, now, interval, capacity,
                                       saved.get("next_conversation_read", 0.0))[2])
        except (TypeError, ValueError, OverflowError, KeyError):
            return {"next_at": None, "cooldown_until": None}
    return {"next_at": max(now, cooldown, *values), "cooldown_until": cooldown}


_clocks: dict[str, AccountRequestClock] = {}
_clocks_lock = threading.Lock()

_ORIGINAL_READ_OWNER_PREFIX = "original-result:"


def _clock_for_account(identity):
    key = hashlib.sha256(identity.encode()).hexdigest()
    with _clocks_lock:
        clock = _clocks.get(key)
        if clock is None:
            clock = AccountRequestClock(key[:12], DATA_DIR / "account_request_clocks" / f"{key}.json")
            _clocks[key] = clock
    return key, clock


def reserve_account_original_read(account, owner, *, allow_new=True, diagnostic=None,
                                  max_ticket_wait_seconds=None, allow_wait_behind=False):
    """Book one due original read in the existing ordinary-read FIFO.

    The caller does not receive a worker slot until this ticket is first and
    the persisted account clock is due.  Ordinary recovery keeps one dormant
    ticket per account, so a recovery backlog cannot fill the ordinary queue.
    The bounded advanced preaccept caller may explicitly queue behind that
    head; it never creates an unbounded recovery backlog.
    A dispatcher that has already encountered shared FIFO contention in its
    current scan may set ``allow_new`` false: an existing ticket can still
    reach its send edge, but another lane cannot book a later ticket before
    the next scan re-applies scheduling priority.
    """
    def deferred(reason, **fields):
        # This optional projection is used only by the advanced successor's
        # preaccept caller. It observes this exact lock decision; it never
        # changes the durable FIFO, clock, or return value.
        if isinstance(diagnostic, dict):
            diagnostic.update(reason=reason, **fields)
        return False

    bounded_wait = None
    if (type(max_ticket_wait_seconds) in (int, float)
            and not isinstance(max_ticket_wait_seconds, bool)
            and math.isfinite(max_ticket_wait_seconds)
            and max_ticket_wait_seconds >= 0):
        bounded_wait = float(max_ticket_wait_seconds)
    identity = str(account.get("account_id") or account.get("provider_account_identity") or account.get("access_token") or "")
    if not identity or not isinstance(owner, str) or not owner.startswith(_ORIGINAL_READ_OWNER_PREFIX):
        return deferred("ticket_invalid")
    try:
        # Retain the dispatcher's strict, read-only validation.  A future clock
        # can reserve a FIFO position, but an unreadable clock cannot book one.
        if account_pacing_snapshot(account, include_turn=False,
                                   include_conversation_read=True)["next_at"] is None:
            return deferred("clock_invalid")
        key, clock = _clock_for_account(identity)
        if not clock.lock.acquire(blocking=False):
            return deferred("clock_lock_busy", account_clock_prefix=key[:12])
        try:
            now = time.monotonic()
            queue = [entry for entry in clock.ordinary_read_queue if entry["until"] > now]
            if len(queue) != len(clock.ordinary_read_queue):
                clock.ordinary_read_queue = queue
                clock.ordinary_read_wait_until = max((entry["until"] for entry in queue), default=0.0)
                clock._save()
            own = next((entry for entry in queue if entry["owner"] == owner), None)
            other = next((entry for entry in queue
                          if entry["owner"].startswith(_ORIGINAL_READ_OWNER_PREFIX)
                          and entry["owner"] != owner), None)
            # A later preaccept reader must not evict an existing reader
            # waiting behind a preflight. Only block new ordinary tickets.
            if own is None and other is not None and not allow_wait_behind:
                return deferred("fifo_other", account_clock_prefix=key[:12], ticket_state="other",
                                ticket_retained=False)
            if own is None and not allow_new:
                return deferred("scan_blocked", account_clock_prefix=key[:12], ticket_state="none",
                                ticket_retained=False)
            ready = max(clock.next_request, clock.cooldown_until, clock._read_ready(now))
            due_seconds = max(0.0, ready - now)
            # An explicit caller may wait for an already-reserved original
            # read edge.  Do not leave its private FIFO ticket parked behind
            # a longer account cooldown after that caller has returned.
            if bounded_wait is not None and due_seconds > bounded_wait:
                if own is not None:
                    clock._release_ordinary_read(owner)
                return deferred("clock_not_due", account_clock_prefix=key[:12],
                                ticket_state="none", ticket_retained=False,
                                read_due_in_ms=min(300000, int(round(due_seconds * 1000))))
            # Advanced preaccept renews this short lease while it waits.  A
            # process crash therefore cannot leave its private ticket parked
            # for the full request budget.
            ticket_deadline = (now + min(30.0, bounded_wait)
                               if bounded_wait is not None and allow_wait_behind else
                               (now + bounded_wait if bounded_wait is not None else None))
            first = clock._ordinary_read_turn(owner, now, due_seconds, deadline=ticket_deadline)
            if not first:
                position = next((index + 1 for index, entry in enumerate(clock.ordinary_read_queue)
                                 if entry["owner"] == owner), None)
                return deferred("fifo_not_head", account_clock_prefix=key[:12], ticket_state="own",
                                ticket_retained=True, fifo_position=position,
                                read_due_in_ms=min(300000, int(round(due_seconds * 1000))))
            if isinstance(ready, (int, float)) and math.isfinite(ready) and ready <= now:
                return True
            if isinstance(ready, (int, float)) and math.isfinite(ready):
                return deferred("clock_not_due", account_clock_prefix=key[:12], ticket_state="own",
                                ticket_retained=True, fifo_position=1,
                                read_due_in_ms=min(300000, int(round(due_seconds * 1000))))
            return deferred("clock_invalid", account_clock_prefix=key[:12], ticket_state="own",
                            ticket_retained=True, fifo_position=1)
        finally:
            clock.lock.release()
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return deferred("clock_unavailable")


def release_account_original_read(account, owner):
    """Drop an unconsumed original-read FIFO ticket; expiry remains the restart fallback."""
    identity = str(account.get("account_id") or account.get("provider_account_identity") or account.get("access_token") or "")
    if not identity or not isinstance(owner, str) or not owner.startswith(_ORIGINAL_READ_OWNER_PREFIX):
        return False
    try:
        _, clock = _clock_for_account(identity)
        if not clock.lock.acquire(blocking=False):
            return False
        try:
            before = len(clock.ordinary_read_queue)
            clock._release_ordinary_read(owner)
            return len(clock.ordinary_read_queue) != before
        finally:
            clock.lock.release()
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return False


def reserve_account_archive_read(account, owner):
    """Best-effort booking outside SQLite transactions; never wait on HTTP."""
    identity = str(account.get("account_id") or account.get("provider_account_identity") or account.get("access_token") or "")
    if not identity or not getattr(config, "account_conversation_read_interval_secs", 0.0):
        return False
    try:
        _, clock = _clock_for_account(identity)
        if not clock.lock.acquire(blocking=False):
            return False
        try:
            return clock._reserve_archive_read(owner, time.monotonic())
        finally:
            clock.lock.release()
    except (OSError, ValueError):
        return False


def _send_with_bounded_stream_close(session, send, method, url, **kwargs):
    """Bound native streaming I/O before perform; close without waiting for a tail.

    curl_cffi's synchronous close waits on its streaming Future. A confirmed
    result must not wait for a silent SSE connection, but its native handle
    must only be freed after perform exits. The stream clone gets a hard total
    timeout and the original finalizer runs from the completed Future.
    """
    from curl_cffi import CurlOpt
    from curl_cffi.requests import Session
    from curl_cffi.requests.models import STREAM_END

    timeout = kwargs.get("timeout")
    if (not kwargs.get("stream") or not isinstance(session, Session)
            or not getattr(session, "_use_thread_local_curl", False)
            or type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
            or any(option in session.curl_options for option in (CurlOpt.TIMEOUT, CurlOpt.TIMEOUT_MS))):
        return send(method, url, **kwargs)
    # Same sending thread, before the library duplicates this idle handle.
    # Do not mutate a live stream handle or shared session options.
    source = session.curl
    source.setopt(CurlOpt.TIMEOUT_MS, max(1, int(timeout * 1000)))
    try:
        response = send(method, url, **kwargs)
    finally:
        source.setopt(CurlOpt.TIMEOUT_MS, 0)
    future, quit_now, queue = response.stream_task, response.quit_now, response.queue
    finalize = response._finalize_stream
    lock, requested = threading.Lock(), False

    def cleanup(_future):
        try:
            finalize()
        except Exception as exc:
            logger.warning({"event": "stream_cleanup_failed", "error_type": type(exc).__name__})
        finally:
            # A failed Future can make the library finalizer raise before close.
            # perform has ended before this callback; releasing here is safe.
            response.curl.close()

    def request_close():
        nonlocal requested
        with lock:
            if requested:
                return
            requested = True
        quit_now.set()
        queue.put_nowait(STREAM_END)
        future.add_done_callback(cleanup)

    # iter_content calls _finalize_stream directly, not through close().
    response._finalize_stream = request_close
    return response


def pace_account_session(session, account: dict, access_token: str) -> None:
    if not access_token:
        return
    from curl_cffi.requests import Session
    if isinstance(session, Session):
        # Both supported curl_cffi versions snapshot these before reset, on
        # success and on exceptions. This does not issue additional requests.
        session.curl_infos = list(dict.fromkeys([*session.curl_infos, *_TRANSPORT_INFO_FIELDS]))
    # Account identity survives access-token refresh. No raw credential is
    # retained in the clock registry, logs or exceptions.
    identity = str(account.get("account_id") or account.get("provider_account_identity") or access_token)
    key = hashlib.sha256(identity.encode()).hexdigest()
    with _clocks_lock:
        clock = _clocks.get(key)
        if clock is None:
            clock = AccountRequestClock(key[:12], DATA_DIR / "account_request_clocks" / f"{key}.json")
            _clocks[key] = clock
    raw_send = session.request

    def close_read_transport():
        # Concurrent transport setup runs on a joined I/O thread. Session.close
        # on the caller cannot close this thread-local handle; retained errors
        # can otherwise keep it alive through a traceback cycle until GC.
        # Never close the Session or any other thread's stream/handle here.
        if isinstance(session, Session) and session._use_thread_local_curl:
            local = session._local
            curl = getattr(local, "curl", None)
            if curl is not None:
                try:
                    curl.close()
                finally:
                    del local.curl

    def send(method, url, **kwargs):
        connect = kwargs.pop("_account_request_connect_timeout_secs", None)
        timeout = kwargs.get("timeout")
        if (str(method).upper() == "GET" and not kwargs.get("stream")
                and type(connect) in (int, float) and math.isfinite(connect) and connect > 0
                and type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0):
            # Convert only AFTER the clock has capped the remaining budget.
            # curl_cffi sums this pair for TIMEOUT_MS; never add connect time
            # to the caller's existing deadline or mutate shared curl options.
            connect = min(connect, timeout)
            kwargs["timeout"] = (connect, timeout - connect)
        return _send_with_bounded_stream_close(session, raw_send, method, url, **kwargs)

    # Bind this short-lived retry authority to the session at construction;
    # never adopt a later mutation of the account object as this session's.
    prepared_authority = (account.get("provider_account_identity"), account.get("account_id"),
                          access_token, account.get("source_type"))

    def paced_request(method, url, **kwargs):
        # Object-storage downloads are not ChatGPT account API calls.
        if urlparse(str(url)).hostname != "chatgpt.com":
            # Image upload/download still has a caller deadline, but no
            # account-clock wait. Consume our private option before requests.
            deadline = kwargs.pop("_account_request_deadline_monotonic", None)
            kwargs.pop("_account_request_local_wait", None)
            kwargs.pop("_account_request_local_wait_credit_remaining", None)
            kwargs.pop("_account_request_local_wait_reservation_deadline", None)
            kwargs.pop("_account_request_model", None)
            if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AccountRequestDeadlineExceeded("image transfer deadline elapsed before send")
                timeout = kwargs.get("timeout")
                if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
                    kwargs["timeout"] = min(float(timeout), remaining)
            return send(method, url, **kwargs)
        return clock.request(send, method, url, _account_prepared_authority=prepared_authority,
                             _account_request_io_cleanup=close_read_transport, **kwargs)

    session.request = paced_request
