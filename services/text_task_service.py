"""Durable receipts for bound text requests, independent of HTTP lifetime.

Like image tasks, callers choose the request identity before sending. The
receipt stores results and cursors, never access tokens or uploaded image data.
An interrupted upstream operation is queried, never automatically resubmitted.
"""
from __future__ import annotations

import errno
import heapq
import itertools
import base64
import threading
import warnings
from copy import deepcopy
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from services.config import DATA_DIR
from services.conversation_binding_service import (
    ConversationBindingError,
    COMPLETED_SUCCESSOR_EVIDENCE_FIELD,
    NON_TEXT_RESULT_FIELD,
    OBSERVED_CONTENT_TYPES,
    RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD,
    RECOVERY_CONVERSATION_SCAN_FIELD,
    TextRecoveryReason,
    public_no_final_guard_diagnostic,
    safe_scan_failures,
    safe_no_final_guard_diagnostic,
    safe_recovery_read_error,
    TURN_END_EVIDENCE_FIELD,
    _VERIFIED_EXACT_INCOMPLETE,
    _VERIFIED_SENDER_READ,
    conversation_binding_service,
    finished_image_tool_leaf_stream,
    is_recovery_image_pointer,
)


from services.receipt_inputs import (text_request_hash, verified_terminal_empty, verified_retryable_empty,
                                     safe_empty_reply_evidence)
from services.task_store import (EXECUTION_TIMELINE_LIMIT, TaskStore, failed_before_send_timeline,
                                 incomplete_recovery_stopped, recovery_control,
                                 recovery_lease_available, scheduling_time, send_hold_control, sqlite_writer_busy)
from services.request_context import current_request, AdmissionLost, safe_account_ref
from services.account_service import account_service
from utils.log import logger
from utils.upstream_error import safe_upstream_response_ids


class TextTaskCapacityError(RuntimeError):
    pass


class OrdinaryInputReadUnavailable(RuntimeError):
    """The frozen input could not be checked. No withdrawal decision was made."""


class TextRecoveryLeaseBusy(RuntimeError):
    """The original-result read could not obtain its local write transaction."""


def bind_waiting_public_sessions(store, db, receipts):
    """Resolve accepted successor cursors only from a successful original turn."""
    owned = {(owner, request_id): receipt for kind, owner, request_id, receipt in receipts if kind == "text"}
    fields = ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id")
    for kind, owner, request_id, receipt in receipts:
        if kind != "text" or receipt.get("status") != "queued" or not receipt.get("_public_previous_waiting"):
            continue
        previous = owned.get((owner, receipt.get("_previous_request_id"))) or {}
        reason = "CHAT_PREVIOUS_REQUEST_PENDING"
        manual = TextTaskService._manual_result(previous)
        cursor = manual or previous
        if ((previous.get("status") == "succeeded" and previous.get("upstream_outcome") != "unknown")
                or manual is not None):
            if not all(isinstance(cursor.get(key), str) and cursor[key] for key in fields):
                reason = "CHAT_CONTINUATION_UNAVAILABLE"
            elif (receipt.get("_requested_account_identity")
                  and receipt["_requested_account_identity"] != previous["provider_account_identity"]):
                receipt.update(status="failed", error_code="CHAT_ACCOUNT_SELECTION_CONFLICT", upstream_outcome="not_sent")
                reason = "CHAT_ACCOUNT_SELECTION_CONFLICT"
            else:
                receipt.update({key: cursor[key] for key in fields})
                receipt["_submission_parent_message_id"] = cursor["parent_message_id"]
                receipt.pop("_public_previous_waiting", None)
                receipt.pop("_public_previous_waiting_reason", None)
                store.write_receipt(db, kind, owner, request_id, receipt)
                continue
        elif previous.get("status") in {"unknown", "failed"}:
            reason = "CHAT_PREVIOUS_REQUEST_UNKNOWN" if previous.get("status") == "unknown" or previous.get("upstream_outcome") == "unknown" else "CHAT_PREVIOUS_REQUEST_FAILED"
        if receipt.get("_public_previous_waiting_reason") != reason:
            receipt["_public_previous_waiting_reason"] = reason
            store.write_receipt(db, kind, owner, request_id, receipt)


def _retained_size(value, seen=None):
    """Estimate the Python heap retained by one scheduled request body."""
    seen = seen if seen is not None else set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(
            _retained_size(key, seen) + _retained_size(item, seen)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return size + sum(_retained_size(item, seen) for item in value)
    return size


class ContinuationExecutor:
    """Finish ready products before starting more first-turn gallery requests."""
    DEFAULT_MAX_OUTSTANDING = 32
    DEFAULT_MAX_RETAINED_BYTES = 256 * 1024 * 1024

    def __init__(
        self,
        max_workers=4,
        *,
        max_outstanding=DEFAULT_MAX_OUTSTANDING,
        max_retained_bytes=DEFAULT_MAX_RETAINED_BYTES,
    ):
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="bound-text")
        self.limit = max_workers
        self.max_outstanding = max(1, int(max_outstanding))
        self.max_retained_bytes = max(1, int(max_retained_bytes))
        self.lock = threading.Lock()
        self.queue = []
        self.sequence = itertools.count()
        self.active = 0
        self.outstanding = 0
        self.retained_bytes = 0
        self.closed = False

    def submit(self, function, *args):
        future = Future()
        body = args[-1] if args and isinstance(args[-1], dict) else {}
        priority = 0 if body.get("conversation_id") else 1
        retained_bytes = sum(_retained_size(item) for item in args)
        with self.lock:
            if self.closed:
                raise RuntimeError("executor shut down")
            if (
                self.outstanding >= self.max_outstanding
                or self.retained_bytes + retained_bytes > self.max_retained_bytes
            ):
                raise TextTaskCapacityError("text task capacity exceeded")
            self.outstanding += 1
            self.retained_bytes += retained_bytes
            entry = (
                priority, next(self.sequence), future, function, args, retained_bytes,
            )
            heapq.heappush(self.queue, entry)
            if self.active < self.limit:
                self.active += 1
                try:
                    self.pool.submit(self._drain)
                except BaseException:
                    self.active -= 1
                    self.queue.remove(entry)
                    heapq.heapify(self.queue)
                    self.outstanding -= 1
                    self.retained_bytes -= retained_bytes
                    raise
        return future

    def _drain(self):
        while True:
            with self.lock:
                if not self.queue:
                    self.active -= 1
                    return
                _, _, future, function, args, retained_bytes = heapq.heappop(self.queue)
            try:
                if future.set_running_or_notify_cancel():
                    future.set_result(function(*args))
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                with self.lock:
                    self.outstanding -= 1
                    self.retained_bytes -= retained_bytes

    def shutdown(self, wait=True):
        with self.lock:
            self.closed = True
        self.pool.shutdown(wait=wait)


class TextTaskService:
    RECOVERY_LEASE_SECONDS = 60.0
    RECOVERY_BASE_BACKOFF_SECONDS = 30.0
    RECOVERY_MAX_BACKOFF_SECONDS = 15.0 * 60.0
    UNRECOVERABLE_MIN_AGE_SECONDS = 15.0 * 60.0
    UNRECOVERABLE_QUALIFIED_READS = 3
    _INTERNAL_RECEIPT_FIELDS = frozenset({
        "boot", "recovery_claim_id", "recovery_claimed_at", "recovery_lease_until",
        RECOVERY_CONVERSATION_SCAN_FIELD, RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD,
        NON_TEXT_RESULT_FIELD,
        "manual_result",
    })
    _SAFE_RECOVERY_CODES = frozenset({
        "CONVERSATION_BINDING_UNAVAILABLE",
        "CONVERSATION_BINDING_UNSUPPORTED",
        "CONVERSATION_BINDING_CONTRACT_INVALID",
        "CONVERSATION_BINDING_MISMATCH",
        "CONVERSATION_OUTCOME_UNKNOWN",
        "RECOVERY_TRANSPORT_FAILED",
        "RECOVERY_RATE_LIMITED",
        "RECOVERY_AUTH_REQUIRED",
        "RECOVERY_READ_FAILED",
    })
    _SUCCESS_RECOVERY_FIELDS = frozenset({
        # Binding and conversation identity stay rooted in the original
        # receipt unless the original receipt never captured a conversation.
        # Only an exact-account request lookup may fill that missing anchor.
        "content", "conversation_id", "parent_message_id",
        "request_parent_message_id", "binding_status",
    })
    _SAFE_RECOVERY_REASONS = frozenset(reason.value for reason in TextRecoveryReason)
    _BOUNDED_RECOVERY_STOPS = {
        TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value: "ORIGINAL_RESULT_NO_FINAL",
        TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value: "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND",
        TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value: "ORIGINAL_RESULT_INCOMPLETE",
    }
    _UNRECOVERABLE_REASONS = frozenset({
        TextRecoveryReason.CONVERSATION_NOT_FOUND.value,
        TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value,
        TextRecoveryReason.REQUEST_BRANCH_SUPERSEDED.value,
        TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value,
        TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value,
        TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value,
    })
    # These are completed, redacted original-result reads which could not
    # inspect the original at all. They are deliberately separate from a
    # qualified no-result observation: an unavailable GET never proves that
    # the upstream turn stopped or that a successor may be sent.
    _BOUNDED_RESULT_READ_FAILURE_CODES = frozenset({
        "RECOVERY_TRANSPORT_FAILED", "RECOVERY_RATE_LIMITED",
        "RECOVERY_AUTH_REQUIRED", "RECOVERY_READ_FAILED",
    })

    @staticmethod
    def _manual_result(receipt):
        """Return the separately adopted cursor without changing original fact."""
        value = receipt.get("manual_result") if isinstance(receipt, dict) else None
        if not isinstance(value, dict) or set(value) != {
            "status", "source", "original_request_id", "provider_binding_id",
            "provider_account_identity", "client_conversation_id", "conversation_id",
            "source_request_message_id", "source_message_id", "parent_message_id",
            "content", "adopted_at",
        }:
            return None
        if value.get("status") != "succeeded" or value.get("source") != "manual_followup":
            return None
        if value.get("original_request_id") != receipt.get("request_id"):
            return None
        if any(not isinstance(value.get(key), str) or not value[key].strip() for key in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "source_request_message_id", "source_message_id",
                "parent_message_id", "content")):
            return None
        if value["parent_message_id"] != value["source_message_id"]:
            return None
        if any(value.get(key) != receipt.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")):
            return None
        adopted_at = value.get("adopted_at")
        if (type(adopted_at) not in {int, float} or not math.isfinite(adopted_at) or adopted_at <= 0):
            return None
        return value

    @classmethod
    def _manual_recovery_eligible(cls, receipt):
        """The manual cursor supplements one UNKNOWN original; it never replaces it."""
        return bool(
            receipt.get("status") in {"unknown", "failed"}
            and receipt.get("upstream_outcome") == "unknown"
            and receipt.get("status") != "succeeded"
            and (not isinstance(receipt.get("content"), str) or not receipt["content"].strip())
            and not any(receipt.get(key) for key in (
                "_executing", "_claim_id", "recovery_claim_id", "_recovery_claim_id",
            ))
            and all(isinstance(receipt.get(key), str) and receipt[key].strip() for key in (
                "request_id", "request_message_id", "provider_binding_id",
                "provider_account_identity", "client_conversation_id", "conversation_id"))
        )

    @staticmethod
    def _manual_original_status(receipt):
        """Keep the explicit adoption response aligned with task-result-v1."""
        if receipt.get("upstream_outcome") == "unknown" and receipt.get("status") in {"failed", "unknown"}:
            return "unknown"
        return receipt.get("status")

    @staticmethod
    def _manual_source_is_owned_elsewhere(store, db, owner, request_id, original, source):
        """A later Provider task cannot be relabelled as a manual follow-up."""
        for kind, other_owner, other_id, other in store.receipts(db):
            if kind not in {"text", "image"} or (kind == "text" and other_owner == owner and other_id == request_id):
                continue
            # Owner-scoped lookup prevents disclosure, but Provider source
            # ownership is global to its concrete account/conversation.
            if other_owner != owner and any(other.get(key) != original.get(key) for key in (
                    "provider_account_identity", "conversation_id")):
                continue
            if other.get("request_message_id") == source["source_request_message_id"]:
                return True
            if other.get("parent_message_id") == source["source_message_id"] or (
                    other.get("_submission_parent_message_id") == source["source_message_id"]):
                return True
            existing = TextTaskService._manual_result(other) if kind == "text" else None
            if existing and (
                existing["source_request_message_id"] == source["source_request_message_id"]
                or existing["source_message_id"] == source["source_message_id"]
            ):
                return True
        return False
    _RECONCILED_QUEUED_SUCCESSOR = "_reconciled_queued_successor"
    _RECONCILED_ATTEMPT_STEP = "_reconciled_attempt_step"
    _RECONCILE_LINK_FIELDS = (
        "_supersedes_request_id", "_previous_request_id", "_completion_of",
        "_same_session_retry_of", "_terminal_empty_correction_of",
        "_codex_fallback_of", "_codex_continue_of", "_codex_rejected_retry_of",
        "_codex_origin_request_id", "_codex_response_id", "_previous_response_id",
        "_missing_successor_resume", "continue_before_queued_image_id",
        "_derived_input", "_supersedes_no_final", "_supersedes_incomplete",
    )
    _VALID_CONVERSATION_REASONS = frozenset({
        TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value,
        TextRecoveryReason.REQUEST_PARENT_MISMATCH.value,
        TextRecoveryReason.REQUEST_BRANCH_AMBIGUOUS.value,
        TextRecoveryReason.REQUEST_BRANCH_SUPERSEDED.value,
        TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value,
        TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value,
        TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value,
        TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value,
    })

    def __init__(self, path: Path, runner=None, executor=None, *, clock=None, recovery_reader=None, admission=None):
        self.path = path
        self.store = TaskStore(path)
        self.admission = admission
        self.runner = runner or conversation_binding_service.complete_text
        self.executor = executor or ContinuationExecutor()
        self.clock = clock or time.time
        from services.text_eligibility_watch import TextEligibilityWatch
        self.eligibility_watch = TextEligibilityWatch(self.store, clock=self.clock)
        if admission is not None:
            admission.listing_text = self
        self.recovery_reader = recovery_reader or conversation_binding_service.read_text_request
        self.boot = uuid.uuid4().hex
        if self.store.path.exists():
            self._refresh_queued_forward_models()

    def _refresh_queued_forward_models(self):
        # Upgrade only the derived dispatch model of unclaimed waiting calls.
        # Read private inputs outside the DB transaction; a concurrent claim
        # invalidates the final compare-and-set. Original hashes/inputs stay put.
        from services.durable_forward import SEARCH_RECOVERY_PROTOCOLS, dispatch_model
        with self._db() as db:
            rows = db.execute("SELECT owner,id,request_hash,receipt FROM requests").fetchall()
        for owner, request_id, request_hash, raw in rows:
            receipt = json.loads(raw)
            if (receipt.get("status") != "queued" or receipt.get("_claim_id")
                    or receipt.get("_submission_started") or not receipt.get("_input_ref")
                    or receipt.get("_forward_protocol") not in SEARCH_RECOVERY_PROTOCOLS):
                continue
            try:
                body = self.store.load_input(receipt["_input_ref"])
                if not isinstance(body, dict):
                    continue
                if self._submission_identity(owner, body) != (request_id, request_hash):
                    continue  # Existing admission input validation owns this failure.
                model = dispatch_model(body)
            except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
                continue
            if model != receipt.get("model"):
                with self.store.transaction() as db:
                    self.store.update_text_result(db, owner, request_id, {**receipt, 'model': model}, expected=raw)

    def _now(self):
        return float(self.clock())

    @contextmanager
    def _db(self):
        with self.store.connect() as db:
            yield db

    @staticmethod
    def _queued_read_snapshot(receipt):
        """Whether a queued original can be projected without a write lease.

        Keep this deliberately narrower than the ordinary queued state. A
        caller may only skip ``BEGIN IMMEDIATE`` once the receipt proves that
        it has durable input but no send, execution, or recovery state which a
        read could correct or advance.
        """
        outcome = receipt.get("upstream_outcome")
        return bool(
            receipt.get("status") == "queued"
            and isinstance(receipt.get("_input_ref"), str) and bool(receipt["_input_ref"])
            and receipt.get("_submission_started") is False
            and receipt.get("_turn_reserved") is False
            and receipt.get("_executing") is not True
            and receipt.get("_claim_id") is None
            and receipt.get("recovery_claim_id") is None
            and receipt.get("_last_sent_sequence") is None
            and type(receipt.get("send_count", 0)) is int and receipt.get("send_count", 0) == 0
            and outcome in (None, "not_sent", "not_submitted")
            and receipt.get("error_code") is None
            and not receipt.get("upstream_unfinished")
            and not any(receipt.get(field) for field in (
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
            ))
            and all(receipt.get(field) is None for field in (
                "recovery_next_at", "_attempt_finished_at", "_execution_wait_ended_at",
            ))
        )

    @staticmethod
    def _retire_completed_recovery_claim(receipt, now):
        """Retire only a fully proved, expired original-read recovery lease."""
        finite = lambda value: type(value) in (int, float) and math.isfinite(value)
        claim_id = receipt.get("recovery_claim_id")
        claimed_at = receipt.get("recovery_claimed_at")
        lease_until = receipt.get("recovery_lease_until")
        execution_claim = receipt.get("_claim_id")
        finished_at = receipt.get("finished_at")
        if not finite(now):
            return False
        if not (
            receipt.get("status") == "succeeded"
            and receipt.get("upstream_outcome") == "completed"
            and not receipt.get("error_code")
            and isinstance(receipt.get("content"), str) and bool(receipt["content"])
            and finite(finished_at) and 0 < finished_at <= now
            and receipt.get("_executing") is False
            and receipt.get("_turn_reserved") is False
            and not receipt.get("_completion") and not receipt.get("_completion_of")
            and not receipt.get("_recovery_paused") and not receipt.get("_recovery_suppressed")
            and receipt.get("_recovery_claim_id") is None
            and receipt.get("_recovery_claim_until") is None
            and (receipt.get("upstream_unfinished") is None or receipt.get("upstream_unfinished") is False)
            and receipt.get("recovery_error_code") is None and receipt.get("recovery_reason") is None
            and receipt.get("_route") == "chat" and receipt.get("_operation") == "text"
            and receipt.get("_forward_protocol") is None and receipt.get("_forward") is None
            and not receipt.get("_image_recovery")
            and receipt.get("recovery_phase") == "read_text_request"
            and isinstance(claim_id, str) and bool(claim_id)
            and finite(claimed_at) and finite(lease_until)
            and claimed_at <= lease_until <= now
            and (not execution_claim or finite(receipt.get("_claim_until"))
                 and receipt["_claim_until"] <= now)
        ):
            return False
        receipt.update(
            recovery_claim_id=None,
            recovery_claimed_at=None,
            recovery_lease_until=None,
            updated_at=now,
        )
        return True

    @classmethod
    def _completed_reserved_original_recheck(cls, receipt, now=None, *, sender_exit=False):
        """Whether a legacy saved success needs one exact original GET.

        Earlier writers could durably save a recovered answer while retaining
        the original turn reservation but without retaining its terminal
        branch proof.  Content/status are not enough to repair that residue;
        an ordinary read may only proceed when no sender is live, or when
        an expired sender is durably bound to a saved exact final. A listing
        program can use that final locally if the full branch still verifies.
        """
        finite = lambda value: type(value) in (int, float) and math.isfinite(value)
        claim_id, claim_until = receipt.get("_claim_id"), receipt.get("_claim_until")
        if (receipt.get("_route", "chat") != "chat" or receipt.get("_operation", "text") != "text"
                or receipt.get("_submission_started") is not True
                or receipt.get("_forward_protocol") or receipt.get("_forward")
                or receipt.get("_supersedes_request_id") or receipt.get("_derived_input")
                or receipt.get("status") != "succeeded"
                or receipt.get("upstream_outcome") != "completed"
                or receipt.get("error_code") is not None
                # The original stream can already have released the turn
                # before the recovery reader saved the exact final. Only
                # the verified sender exit may consume that proof too.
                or (receipt.get("_turn_reserved") is not True
                    and not (sender_exit and receipt.get("_turn_reserved") is False))
                or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
                or receipt.get("_recovery_paused") is True or receipt.get("_recovery_suppressed") is True
                or receipt.get("_completion") or receipt.get("_completion_of")
                or receipt.get("_missing_successor_resume")
                or receipt.get("_recovery_claim_id") is not None
                or any(not isinstance(receipt.get(key), str) or not receipt[key].strip()
                       for key in ("request_message_id", "provider_binding_id", "provider_account_identity",
                                   "client_conversation_id", "conversation_id"))):
            return False
        recovery_claim = receipt.get("recovery_claim_id")
        recovery_claimed_at = receipt.get("recovery_claimed_at")
        recovery_lease_until = receipt.get("recovery_lease_until")
        if any(value is not None for value in (recovery_claim, recovery_claimed_at, recovery_lease_until)):
            # A crashed result reader may be fenced only after its durable
            # lease has expired. A current reader remains the sole owner.
            if (not finite(now)
                    or not isinstance(recovery_claim, str) or not recovery_claim
                    or not finite(recovery_claimed_at) or not finite(recovery_lease_until)
                    or recovery_claimed_at > recovery_lease_until
                    or recovery_lease_until > now
                    or receipt.get("recovery_phase") != "read_text_request"):
                return False
        executing = receipt.get("_executing")
        if executing is True:
            # A sender which died after the recovery reader saved its exact
            # final never ran its finally block. Check the original sender
            # and its lease before retiring it or reading the result again.
            marker = receipt.get("_recovered_final_sender")
            evidence = receipt.get(TURN_END_EVIDENCE_FIELD)
            if (not finite(now) or not isinstance(claim_id, str) or not claim_id
                    or not finite(claim_until) or claim_until > now
                    or not isinstance(marker, dict)
                    or set(marker) != {"claim_id", "content_sha256", "provider_binding_id",
                                       "provider_account_identity", "client_conversation_id", "conversation_id",
                                       "request_message_id", "final_message_id"}
                    or marker.get("claim_id") != claim_id
                    or any(marker.get(key) != receipt.get(key) for key in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id"))
                    or marker.get("conversation_id") != receipt.get("conversation_id")
                    or marker.get("request_message_id") != receipt.get("request_message_id")
                    or marker.get("final_message_id") != receipt.get("parent_message_id")
                    or marker.get("content_sha256") != hashlib.sha256(
                        receipt["content"].encode("utf-8")).hexdigest()
                    or not isinstance(evidence, dict)
                    or evidence.get("conversation_id") != marker["conversation_id"]
                    or evidence.get("request_message_id") != marker["request_message_id"]
                    or evidence.get("final_message_id") != marker["final_message_id"]):
                return False
        elif executing is not False:
            return False
        if claim_id is None:
            return claim_until is None
        return isinstance(claim_id, str) and bool(claim_id) and finite(claim_until)

    @staticmethod
    def _recovered_final_sender_marker(receipt, recovered, *, require_reader_identity=True):
        """Bind a fresh exact final to the sender that was still executing."""
        evidence = (recovered or {}).get(TURN_END_EVIDENCE_FIELD)
        content = receipt.get("content")
        claim = receipt.get("_claim_id")
        if (not isinstance(claim, str) or not claim
                or not isinstance(content, str) or not content.strip()
                or any(not isinstance(receipt.get(key), str) or not receipt[key].strip()
                       for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))
                or not isinstance(evidence, dict)
                or set(evidence) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
                or evidence.get("conversation_id") != receipt.get("conversation_id")
                or evidence.get("request_message_id") != receipt.get("request_message_id")
                or evidence.get("final_message_id") != receipt.get("parent_message_id")
                or require_reader_identity and any(
                    recovered.get(key) != receipt.get(key)
                    for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
            return None
        return {
            "claim_id": claim,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "provider_binding_id": receipt["provider_binding_id"],
            "provider_account_identity": receipt["provider_account_identity"],
            "client_conversation_id": receipt["client_conversation_id"],
            "conversation_id": evidence["conversation_id"],
            "request_message_id": evidence["request_message_id"],
            "final_message_id": evidence["final_message_id"],
        }

    @staticmethod
    def _release_verified_original_turn(receipt):
        """Called only after an exact terminal GET or a proven sender exit."""
        receipt["_turn_reserved"] = False
        receipt.pop("_recovered_final_sender", None)
        until = receipt.get("_claim_until")
        if (receipt.get("_executing") is False and not receipt.get("_send_hold")
                and isinstance(receipt.get("_claim_id"), str) and receipt["_claim_id"]
                and type(until) in (int, float) and math.isfinite(until)):
            receipt["_claim_until"] = 0

    @classmethod
    def _retire_expired_saved_listing_final(cls, receipt, now):
        # The exact original GET already committed a terminal branch and bound
        # it to this sender. Fence the expired sender in the existing writer;
        # do not issue another remote read merely to consume that same proof.
        if (receipt.get("_source") != "internal:listing" or not receipt.get("_listing_program")
                or receipt.get("_executing") is not True or "_upstream_terminal" in receipt
                or not cls._completed_reserved_original_recheck(receipt, now)):
            return False
        from services.listing_sequence import listing_text_ended
        # Require the original reader's branch proof, including its exact
        # request, terminal message and observation time. Never synthesize
        # a fresh observation here.
        probe = {**receipt, "_executing": False, "_turn_reserved": False,
                 "_claim_id": None, "_claim_until": None}
        if not listing_text_ended(probe):
            return False
        receipt.update(_executing=False, _claim_id=None, _claim_until=None)
        cls._release_verified_original_turn(receipt)
        return True

    @classmethod
    def retire_recovered_final_after_sender_exit(cls, receipt, claim):
        """Release a completed original only from that sender's real finally."""
        if (receipt.get("_recovered_final_sender") is None
                or receipt.get("_claim_id") != claim or receipt.get("_executing") is not False):
            return False
        marker = cls._recovered_final_sender_marker(receipt, {
            TURN_END_EVIDENCE_FIELD: receipt.get(TURN_END_EVIDENCE_FIELD),
        }, require_reader_identity=False)
        if (marker is None or marker != receipt.get("_recovered_final_sender")
                or receipt.get("_send_hold") or receipt.get("upstream_unfinished")
                or receipt.get("_upstream_terminal") is False
                or not cls._completed_reserved_original_recheck(receipt, sender_exit=True)):
            return False
        cls._release_verified_original_turn(receipt)
        return True

    @staticmethod
    def _public_not_submitted(receipt, *, gallery_read=False):
        """Whether this terminal receipt proves the upstream text turn was not sent.

        This is deliberately narrower than a false private flag: a claim can be
        queued or in flight before its send guard runs, and a previously sent
        request retains its send sequence. This projection grants no retry.
        """
        if receipt.get("error_code") == "CHAT_SUPERSEDE_CURSOR_CHANGED":
            from services.product_work import _no_saved_result
            from services.task_store import _has_send_evidence

            proof = receipt.get("_gallery_recognition")
            work = receipt.get("_product_work")
            if (not isinstance(proof, dict) or not isinstance(work, dict)
                    or set(proof) != {"accepted_request_id", "accepted_content_sha256", "original_request_id"}):
                return False
            ids = receipt.get("request_id"), proof["accepted_request_id"], proof["original_request_id"]
            digest = proof["accepted_content_sha256"]
            timeline = receipt.get("_execution_timeline")
            finished = receipt.get("finished_at")
            # Both rejection sites clear the claim and finish without crossing the send guard.
            return bool(
                receipt.get("_source") == receipt.get("_scheduling_owner") == "internal:listing"
                and receipt.get("_route") == "chat" and receipt.get("_operation") == "text"
                and all(isinstance(value, str) and value.strip() for value in (
                    *ids, work.get("product_ref"), receipt.get("_product_work_key"), receipt.get("_input_ref"),
                    receipt.get("request_message_id"), receipt.get("client_conversation_id"),
                    receipt.get("provider_binding_id"), receipt.get("provider_account_identity"),
                    receipt.get("conversation_id"), receipt.get("parent_message_id")))
                and len(set(ids)) == 3 and work.get("step_ref") == "direct-listing.gallery.review:" + ids[0]
                and isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
                and receipt.get("status") == "failed" and receipt.get("upstream_outcome") == "not_sent"
                and all(receipt.get(k) is False for k in ("_submission_started", "_executing", "_turn_reserved"))
                and all(type(receipt[k]) is bool for k in ("upstream_submission_started", "upstream_unfinished")
                        if receipt.get(k) is not None)
                and type(finished) in (int, float) and math.isfinite(finished) and finished > 0
                and _no_saved_result("text", receipt)
                and all(receipt.get(k) is None for k in (
                    "_claim_id", "_claim_until", "recovery_claim_id", "recovery_lease_until",
                    "_recovery_claim_id", "_recovery_claim_until", "original_http_status",
                    "original_upstream_response_ids", "response_id", "_attempt_finished_at", "_execution_wait_ended_at"))
                and not any(receipt.get(k) for k in ("_send_hold", "_recovery_paused", "_recovery_suppressed",
                    "_forward_protocol", "_forward", "_public_session_ref", "_same_session_retry_of",
                    "_supersedes_request_id", "_retry_unsent_of",
                    "_completion", "_completion_of", "_work_key", "_upstream_terminal", "recovery_retryable",
                    "_derived_input", "_text_account_handoff", "_retry_cursor"))
                and (gallery_read or not receipt.get("recovery_next_at") and "_original_result_observation" not in receipt
                     and "_gallery_read_interrupted_at" not in receipt)
                and isinstance(timeline, list) and len(timeline) >= 2
                and all(isinstance(item, dict) and item.get("stage") == ("execution_claimed" if i else "accepted")
                        for i, item in enumerate(timeline))
                and not _has_send_evidence(receipt)
            )
        if receipt.get("error_code") == "INVALID_IMAGE_INPUT":
            timeline = receipt.get("_execution_timeline", [])
            return (
                receipt.get("status") == "failed" and receipt.get("upstream_outcome") == "not_sent"
                and receipt.get("_submission_started") is False
                and receipt.get("_executing") is False and receipt.get("_turn_reserved") is False
                and receipt.get("upstream_unfinished") is False
                and receipt.get("recovery_retryable") is False
                and receipt.get("recovery_requires_new_conversation") is False
                and receipt.get("original_failure_phase") == "image_input_validation"
                and receipt.get("original_exception_category") == "invalid_image_input"
                and receipt.get("upstream_submission_started") in (None, False)
                and receipt.get("_last_sent_sequence") is None
                and type(receipt.get("send_count", 0)) is int and receipt.get("send_count", 0) == 0
                and not any(receipt.get(key) for key in ("content", "result", "data", "recovery_next_at"))
                and isinstance(timeline, list)
                and all(isinstance(event, dict) and event.get("stage") in {
                    "accepted", "execution_claimed", "pre_submit_failure", "task_finished",
                } for event in timeline)
                and all(isinstance(receipt.get(key), str) and receipt[key].strip() for key in (
                    "request_id", "request_message_id", "client_conversation_id",
                    "provider_binding_id", "provider_account_identity",
                ))
            )
        required_identity = (
            "request_id", "client_conversation_id", "provider_binding_id",
            "provider_account_identity", "conversation_id", "parent_message_id",
        )
        return (
            receipt.get("status") == "failed"
            and receipt.get("error_code") == "CONVERSATION_BINDING_MISMATCH"
            and receipt.get("_submission_started") is False
            and receipt.get("_executing") is False
            and "_last_sent_sequence" not in receipt
            and all(isinstance(receipt.get(field), str) and receipt[field].strip() for field in required_identity)
        )

    @staticmethod
    def _public(receipt):
        from services.public_chat_service import project_text_execution
        from utils.upstream_error import safe_upstream_error
        result = {k: v for k, v in receipt.items() if k not in TextTaskService._INTERNAL_RECEIPT_FIELDS and not k.startswith("_")}
        # Only the trusted snapshot endpoint may compute this live account
        # preflight. Never echo an old or forged persisted projection.
        result.pop("bound_model_eligibility", None)
        result.pop("recovery_deferred", None)  # This is only a current-call projection.
        # Only the validated acceptance read may attest the immutable input
        # parent. Never echo a persisted public-looking proof on ordinary GET.
        result.pop("workbench_derived_input_parent_message_id", None)
        if "recovery_next_at" in result:
            # The caller must see the same effective cadence as the dispatcher,
            # including legacy schedules. Preserve the original durable row.
            due = TextTaskService._recovery_due_at(receipt)
            result["recovery_next_at"] = due if scheduling_time(due) is not None else None
        # A cancellation proof is always recomputed from the request hash and
        # durable ProductWork parent below. Never echo a persisted projection.
        result.pop("cancelled_unsent", None)
        result.pop("cancel_unsent_context", None)
        result.pop("cancel_unsent", None)
        # Revalidate owner-scoped HTTP diagnostics on every read.  Receipts can
        # outlive code versions and must never turn arbitrary stored content
        # into a public error message.
        result.pop("original_upstream_error", None)
        detail = safe_upstream_error(receipt.get("original_upstream_error"))
        if detail:
            result["original_upstream_error"] = detail
        result.pop("original_upstream_response_ids", None)
        response_ids = safe_upstream_response_ids(receipt.get("original_upstream_response_ids"))
        if response_ids and receipt.get("status") != "succeeded":
            result["original_upstream_response_ids"] = response_ids
        if receipt.get("status") == "succeeded":
            # Older successful retries retained their previous active error.
            # Correct the read projection without rewriting original diagnostics.
            result.update(error_code=None, waiting=None, upstream_outcome="completed")
        # A persisted public-looking value is never trusted. The diagnostic is
        # emitted only for the matching active error code from a fixed private
        # enum record, so a later successful or unrelated receipt cannot leak
        # a stale failure explanation.
        result.pop("no_final_guard", None)
        no_final_guard = public_no_final_guard_diagnostic(
            receipt.get("_no_final_guard"), receipt.get("error_code"), receipt.get("status"),
        )
        if no_final_guard is not None:
            result["no_final_guard"] = no_final_guard
        result.pop("execution", None)
        result["recovery_control"] = recovery_control(receipt)
        result["send_hold"] = send_hold_control(receipt)
        if receipt.get("_product_work"):
            result["product_work"] = {"protocol": "product-work-v1", **receipt["_product_work"]}
        if receipt.get("_codex_origin_request_id"):
            fallback = {
                "protocol": str(receipt.get("_codex_fallback_protocol") or "codex-responses-v1"),
                "predecessor_request_id": receipt["_codex_origin_request_id"],
                "parent_request_id": (receipt.get("_codex_continue_of") or receipt.get("_codex_rejected_retry_of")
                                      or receipt.get("_codex_fallback_of")),
                "client_conversation_id": receipt.get("client_conversation_id"),
                "model": receipt.get("model"),
            }
            if receipt.get("_requested_account_ref"):
                fallback["account_ref"] = receipt["_requested_account_ref"]
            if receipt.get("_codex_reasoning_effort"):
                fallback["reasoning_effort"] = receipt["_codex_reasoning_effort"]
            if receipt.get("_codex_response_id"):
                fallback["response_id"] = receipt["_codex_response_id"]
            result["codex_fallback"] = fallback
        result.pop("recovery_automatic_stopped", None)
        result.pop("recovery_stop_reason", None)
        no_final_stop = (receipt.get("_attempt_finished_at")
                         and receipt.get("_attempt_reason") in {
                             "ORIGINAL_RESULT_NO_FINAL", "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND",
                         }
                         and receipt.get("status") == "failed"
                         and receipt.get("upstream_outcome") == "unknown"
                         and not receipt.get("_completion"))
        incomplete_stop = incomplete_recovery_stopped(receipt) and not receipt.get("_completion")
        parent_stop = (receipt.get("_attempt_reason") == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
                       and receipt.get("_attempt_finished_at") and receipt.get("status") == "unknown")
        from services.text_account_handoff import stopped_gallery_send
        if no_final_stop or incomplete_stop or parent_stop or stopped_gallery_send(receipt, time.time()):
            result.update(recovery_automatic_stopped=True, recovery_stop_reason=receipt["_attempt_reason"])
        if (receipt.get("_route", "chat") == "chat" and receipt.get("_operation", "text") == "text"
                and not receipt.get("_forward_protocol")):
            result["execution"] = project_text_execution(receipt)
        # Do not trust an arbitrary persisted public projection. This field is
        # emitted only from the exact internal terminal-state predicate above.
        result.pop("upstream_submission_started", None)
        result.pop("bound_successor_resume_retryable", None)
        result.pop("bound_successor_resume_exhausted", None)
        result.pop("handoff_unsent_failed_resume_at", None)
        result.pop("handoff_unsent_resume_eligible", None)
        if TextTaskService._public_not_submitted(receipt):
            result["upstream_submission_started"] = False
        # Derive diagnostics only from validated private records. Never trust a
        # stored projection or arbitrary exception content at the public edge.
        if receipt.get("_scheduling") is not None:
            result["scheduling"] = receipt["_scheduling"]
        result.pop("recovery_scan_progress", None)
        result.pop("recovery_last_read_error", None)
        read_error = safe_recovery_read_error(receipt.get("recovery_last_read_error"))
        if read_error is not None:
            result["recovery_last_read_error"] = read_error
        scan = TextTaskService._safe_recovery_scan(receipt.get(RECOVERY_CONVERSATION_SCAN_FIELD))
        if scan:
            failures = scan.get("failed_reads", {})
            result["recovery_scan_progress"] = {
                "list_complete": scan["coverage_complete"], "listed_total": scan["next_offset"],
                "window_candidates": len(scan["conversation_ids"]), "window_checked": scan["next_index"],
                "window_pending": len(scan["conversation_ids"]) - scan["next_index"],
                "matches": len(scan["matches"]),
                "failed_reads": [{**row["error"], "attempts": row["attempts"], "next_at": row["next_at"]}
                                 for row in failures.values()],
            }
        if receipt.get("_public_session_ref"):
            result["conversation"] = {"client_conversation_id": receipt["_public_session_ref"],
                                      "previous_request_id": receipt.get("_previous_request_id"),
                                      "protocol": "sequential-v1"}
        evidence = TextTaskService._verified_terminal_empty(receipt)
        if evidence:
            result["terminal_empty"] = {"verified": True, "original_request_id": receipt["request_id"],
                                        "observed_at": evidence["observed_at"],
                                        "same_conversation_continuation": True}
        if receipt.get("_terminal_empty_correction_of"):
            result["correction_of_request_id"] = receipt["_terminal_empty_correction_of"]
        if receipt.get("_supersedes_request_id"):
            result["supersedes_request_id"] = receipt["_supersedes_request_id"]
        if receipt.get("_retry_unsent_of"):
            result["retry_unsent_request_id"] = receipt["_retry_unsent_of"]
        if receipt.get("_supersedes_no_final"):
            result["continue_after_no_final"] = True
        if receipt.get("_supersedes_incomplete"):
            result["continue_after_incomplete"] = True
        if receipt.get("_derived_input"):
            result["derived_input"] = receipt["_derived_input"]
        workbench_audit = TextTaskService._public_workbench_derived_audit(
            receipt.get(TextTaskService._WORKBENCH_DERIVED_MARKER)
        )
        if workbench_audit is not None:
            result["workbench_derived_input"] = workbench_audit
        if receipt.get("_advanced_session"):
            from services.advanced_session_successor import public_proof
            result["advanced_session"] = public_proof(receipt)
        missing_attempt = TextTaskService._missing_successor_attempt(receipt)
        if missing_attempt:
            result["missing_successor_resume"] = {
                "attempt": missing_attempt["attempt"],
                "state": missing_attempt["state"],
                "request_message_id": missing_attempt["request_message_id"],
            }
        completion = receipt.get("_completion")
        if isinstance(completion, dict):
            result["completion"] = {key: completion[key] for key in (
                "state", "reason", "replacement_id", "selected_id", "max_extra_requests", "conversation_mode",
                "automatic_empty_retry") if key in completion}
        return result

    def _public_with_product_cancellation(self, db, owner, request_hash, receipt):
        result = self._public(receipt)
        try:
            from services.product_work import cancelled_unsent_public
            proof = cancelled_unsent_public(self.store, db, owner, request_hash, receipt)
        except (OSError, ValueError, TypeError, KeyError):
            proof = None
        if proof:
            result["cancelled_unsent"] = proof
        return result

    @staticmethod
    def _cancelled_completion_child(receipt, original):
        state = (original or {}).get("_completion") or {}
        return bool(original and original.get("status") == "succeeded"
                    and state.get("selected_id") == original.get("request_id")
                    and state.get("replacement_id") == receipt.get("request_id")
                    and receipt.get("_completion_of") == original.get("request_id")
                    and receipt.get("status") == "failed"
                    and receipt.get("error_code") == "COMPLETION_ORIGINAL_RECOVERED"
                    and receipt.get("upstream_outcome") == "not_sent"
                    and not receipt.get("_submission_started"))

    _verified_terminal_empty = staticmethod(verified_terminal_empty)
    _verified_retryable_empty = staticmethod(verified_retryable_empty)
    _safe_empty_reply_evidence = staticmethod(safe_empty_reply_evidence)

    @classmethod
    def _fresh_terminal_empty_continuation(cls, previous, correction, recovered):
        """Revalidate the original empty branch and the chosen retry head."""
        if any(item.get(flag) is True for item in (previous or {}, correction)
               for flag in ("_recovery_suppressed", "_recovery_paused")):
            return False
        saved = cls._verified_retryable_empty(previous or {})
        if not saved or not isinstance(recovered, dict):
            return False
        validated, error_code, _, reason = cls._safe_recovery_result(recovered, previous)
        fresh_base = {k: v for k, v in previous.items() if k not in {
            TURN_END_EVIDENCE_FIELD, "_empty_reply_evidence", "_upstream_terminal"}}
        fresh = cls._verified_retryable_empty({**fresh_base, **(validated or {}), "recovery_reason": reason})
        return bool(
            error_code == "UPSTREAM_OUTCOME_UNKNOWN"
            and reason in {TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value,
                           TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value,
                           TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value}
            and isinstance(fresh, dict)
            and all(fresh[key] == saved[key] for key in (
                "conversation_id", "request_message_id", "final_message_id", "retry_parent_message_id"))
            and fresh["observed_at"] >= saved["observed_at"]
            and correction.get("_terminal_empty_correction_of") == previous.get("request_id")
            and correction.get("_previous_request_id") == previous.get("request_id")
            and correction.get("route") == "chat"
            and correction.get("model") == previous.get("model")
            and correction.get("_public_session_ref") == previous.get("_public_session_ref")
            and correction.get("client_conversation_id") == previous.get("client_conversation_id")
            and correction.get("parent_message_id") == saved["retry_parent_message_id"]
            and correction.get("request_message_id") != previous.get("request_message_id")
            and all(previous.get(key) == correction.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id"))
        )

    @classmethod
    def _normal_sent_chat_result_recovery(cls, receipt):
        """Whether this is the original sent Chat-result read cadence."""
        return bool(
            receipt.get("_route", "chat") == "chat"
            and receipt.get("_operation", "text") == "text"
            and receipt.get("_submission_started") is True
            and receipt.get("_attempt_finished_at") is None
            and not receipt.get("_forward_protocol")
            and "_missing_successor_resume" not in receipt
            and receipt.get("status") == "unknown"
            and (receipt.get("upstream_outcome") == "unknown"
                 or (receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                     and ("upstream_outcome" not in receipt
                          or receipt.get("upstream_outcome") == "not_sent")))
        )

    @classmethod
    def _recovery_due_at(cls, receipt):
        next_at = receipt.get("recovery_next_at")
        if next_at is None:
            return None
        if type(next_at) not in (int, float) or scheduling_time(next_at) is None:
            return next_at
        # Old high-attempt receipts may already hold a +900 second schedule.
        # Their saved update time is the completed read outcome; reuse it to
        # cap only the same sent-Chat original-result cadence at five minutes.
        # Explicit upstream Retry-After and all non-normal recovery modes keep
        # their existing durable schedule.
        if (cls._normal_sent_chat_result_recovery(receipt)
                and receipt.get("recovery_retry_after_seconds") is None):
            updated = receipt.get("updated_at")
            if (type(updated) in (int, float) and scheduling_time(updated) is not None
                    and 0 < updated <= next_at):
                return min(next_at, updated + 300.0)
        return next_at

    @classmethod
    def _recovery_due(cls, receipt, now):
        if receipt.get("_forward_protocol"):
            from services.durable_forward import chat_recovery_supported
            if not chat_recovery_supported(receipt):
                return False
        next_at = scheduling_time(cls._recovery_due_at(receipt), missing=0.0)
        return next_at is not None and next_at <= now and recovery_lease_available(receipt, now)

    @classmethod
    def _recovery_backoff(cls, attempt):
        exponent = max(0, min(int(attempt) - 1, 5))
        return min(cls.RECOVERY_MAX_BACKOFF_SECONDS, cls.RECOVERY_BASE_BACKOFF_SECONDS * (2 ** exponent))

    @classmethod
    def _result_recovery_backoff(cls, receipt, attempt):
        delay = cls._recovery_backoff(attempt)
        return min(delay, 300.0) if (cls._normal_sent_chat_result_recovery(receipt)
                                     or cls._gallery_read_pending(receipt)) else delay

    @staticmethod
    def _provably_expired_execution_claim(receipt, now):
        claim, deadline = receipt.get("_claim_id"), receipt.get("_claim_until")
        return bool(
            isinstance(claim, str) and claim
            and type(deadline) in (int, float) and math.isfinite(deadline) and deadline <= now
        )

    @classmethod
    def _historical_model_not_found(cls, receipt, now):
        """Return true only for an inactive receipt with a proved model rejection."""
        from services.conversation_binding_service import is_model_not_found_rejection
        timeline = receipt.get("_execution_timeline")
        if (not is_model_not_found_rejection(receipt)
                or receipt.get("status") not in {"unknown", "failed"}
                or receipt.get("status") == "failed" and receipt.get("error_code") != "RESULT_UNRECOVERABLE"
                or "content" in receipt or "result" in receipt
                or receipt.get("_submission_started") is not True
                or receipt.get("_executing") is True
                or receipt.get("_claim_id") is not None and not cls._provably_expired_execution_claim(receipt, now)
                or receipt.get("recovery_claim_id") is not None
                or receipt.get("_recovery_paused") is True
                or receipt.get("_recovery_suppressed") is True
                or not isinstance(timeline, list)
                or not any(isinstance(item, dict) and item.get("stage") in {
                    "send_call_started", "response_headers_received"
                } for item in timeline)):
            return False
        return True

    @classmethod
    def _correct_historical_model_not_found(cls, receipt, now):
        if not cls._historical_model_not_found(receipt, now):
            return False
        return cls._record_rejected_turn(receipt, now, "MODEL_NOT_FOUND")

    @staticmethod
    def _record_rejected_turn(receipt, now, code):
        # Keep immutable input, cursor/identity, original diagnostics, timeline,
        # and prior recovery observations. Only the current local projection
        # changes. The caller has proved the original and retired any sender.
        receipt.update(
            status="failed",
            error_code=code,
            upstream_outcome="rejected",
            recovery_retryable=False,
            recovery_requires_new_conversation=False,
            recovery_next_at=None,
            waiting=None,
            _turn_reserved=False,
            _executing=False,
            finished_at=receipt.get("finished_at") or now,
            updated_at=now,
        )
        # Match the existing recovery fence: only a finite, expired executor
        # lease can be removed, so an old worker cannot finish over this repair.
        if receipt.get("_claim_id") is not None:
            receipt.update(_claim_id=None, _claim_until=None)
        return True

    def _historical_codex_request_rejection(self, receipt, now):
        """Recognize one inactive native-Codex 4xx receipt with no wire bytes."""
        wire_error = receipt.get("_wire_error_payload")
        error = wire_error.get("error") if isinstance(wire_error, dict) else None
        timeline = receipt.get("_execution_timeline")
        if (
            receipt.get("_route") != "codex"
            or receipt.get("_operation") != "text"
            or receipt.get("_forward_protocol") != "codex"
            or receipt.get("status") != "unknown"
            or receipt.get("error_code") != "codex_request_rejected"
            or receipt.get("upstream_outcome") != "unknown"
            or receipt.get("_submission_started") is not True
            or receipt.get("_upstream_terminal") is not True
            or receipt.get("_turn_reserved") is not True
            or receipt.get("_executing") is not False
            or not self._provably_expired_execution_claim(receipt, now)
            or receipt.get("recovery_claim_id") is not None
            or receipt.get("_recovery_claim_id") is not None
            or receipt.get("recovery_lease_until") is not None
            or receipt.get("_recovery_claim_until") is not None
            or receipt.get("_recovery_paused") is True
            or receipt.get("_recovery_suppressed") is True
            or receipt.get("_wire_head") is not None
            or type(receipt.get("_wire_size")) is not int
            or receipt["_wire_size"] != 0
            or not isinstance(receipt.get("_wire_output"), str)
            or receipt.get("_codex_response_id")
            or any(field in receipt for field in ("content", "result", "data", "result_file_ids", "result_sediment_ids"))
            or type(receipt.get("_wire_error_status")) is not int
            or not 400 <= receipt["_wire_error_status"] < 500
            or receipt["_wire_error_status"] in {408, 429}
            or not isinstance(error, dict)
            or error.get("code") != "codex_request_rejected"
            or error.get("type") != "invalid_request_error"
            or not isinstance(timeline, list)
            or not {"upstream_terminal", "task_finished"}.issubset(
                item.get("stage") for item in timeline if isinstance(item, dict)
            )
        ):
            return False
        try:
            with self.store.output_file(receipt["_wire_output"]) as handle:
                return handle.read(1) == b""
        except (OSError, TypeError, ValueError):
            # A missing, unsafe, or unreadable private file is not evidence of
            # an empty response, so leave the original outcome untouched.
            return False

    def _correct_historical_codex_request_rejection(self, receipt, now):
        if not self._historical_codex_request_rejection(receipt, now):
            return False
        # Keep the immutable input, upstream error, response identifiers, and
        # execution history. This only reconciles the stale local projection;
        # it never reads or resends upstream work.
        receipt.update(
            status="failed",
            upstream_outcome="rejected",
            recovery_retryable=False,
            recovery_requires_new_conversation=False,
            recovery_next_at=None,
            waiting=None,
            _turn_reserved=False,
            _executing=False,
            finished_at=receipt.get("finished_at") or now,
            updated_at=now,
        )
        receipt.update(_claim_id=None, _claim_until=None)
        return True

    @classmethod
    def _safe_recovery_code(cls, exc):
        code = str(getattr(exc, "code", "")).strip().upper()
        return code if code in cls._SAFE_RECOVERY_CODES else "RECOVERY_READ_FAILED"

    @classmethod
    def _recovery_failure(cls, exc):
        evidence = safe_recovery_read_error(getattr(exc, "recovery_read_error", None)) or {}
        status = getattr(exc, "status_code", None) or evidence.get("http_status")
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is None:
            retry_after = evidence.get("retry_after_seconds")
        safe_retry_after = (
            int(retry_after)
            if isinstance(retry_after, (int, float))
            and not isinstance(retry_after, bool)
            and math.isfinite(retry_after) and 0 <= retry_after <= 2147483647
            else None
        )
        if status == 429:
            return "RECOVERY_RATE_LIMITED", safe_retry_after
        if status in {401, 403}:
            return "RECOVERY_AUTH_REQUIRED", None
        exc_type = type(exc)
        type_name = f"{exc_type.__module__}.{exc_type.__name__}".lower()
        if (
            (isinstance(exc, (ConnectionError, OSError)) and not isinstance(exc, TimeoutError))
            or any(marker in type_name for marker in ("curl_cffi", "connection", "network"))
        ):
            return "RECOVERY_TRANSPORT_FAILED", None
        return cls._safe_recovery_code(exc), safe_retry_after if evidence else None

    @staticmethod
    def _generic_recovery_read_error(exc, *, exact_original_read=False):
        """Persist only typed evidence when a direct bound read raises.

        Direct known-conversation reads do not pass through the bounded scan,
        so they need the same redacted shape as scan failures.  Never retain
        ``str(exc)``: provider exceptions can contain credentials or prompts.
        """
        status = getattr(exc, "status_code", None)
        status = status if type(status) is int and 100 <= status <= 599 else None
        retry_after = getattr(exc, "retry_after", None)
        retry_after = (int(retry_after) if isinstance(retry_after, (int, float))
                       and not isinstance(retry_after, bool) and math.isfinite(retry_after)
                       and 0 <= retry_after <= 2147483647 else None)
        name = type(exc).__name__.lower()
        category = (
            "timeout" if isinstance(exc, TimeoutError) or "timeout" in name else
            "transport" if isinstance(exc, ConnectionError)
            or any(part in name for part in ("connection", "proxy", "dns", "ssl")) else
            "parse" if isinstance(exc, (ValueError, TypeError, KeyError)) else
            "http" if status is not None else "other"
        )
        evidence = {
            "phase": "conversation_detail", "category": category,
            "http_status": status, "retry_after_seconds": retry_after,
            "candidate_ref": None,
        }
        diagnostic = getattr(exc, "_account_read_diagnostic", None) if exact_original_read else None
        if isinstance(diagnostic, dict):
            for key in ("read_stage", "local_wait_secs", "transport_elapsed_secs", "elapsed_secs"):
                if key in diagnostic:
                    evidence[key] = diagnostic[key]
        elif exact_original_read and getattr(exc, "_original_result_get_attempted", False) is True:
            # JSON/status handling after a received GET lives above the pacer.
            evidence["read_stage"] = "transport_started"
        elif exact_original_read:
            # Token lookup and the per-conversation binding lock precede the
            # account pacer. Keep them distinct from a socket timeout.
            evidence["read_stage"] = "before_account_request"
        return safe_recovery_read_error(evidence) or {
            "phase": "conversation_detail", "category": category,
            "http_status": status, "retry_after_seconds": retry_after,
            "candidate_ref": None,
        }

    @classmethod
    def _safe_recovery_reason(cls, value):
        raw = value.value if isinstance(value, TextRecoveryReason) else str(value or "").strip().upper()
        return raw if raw in cls._SAFE_RECOVERY_REASONS else None

    @classmethod
    def _safe_recovery_result(cls, recovered, receipt=None):
        if not isinstance(recovered, dict):
            return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
        status = recovered.get("status")
        if status == "failed":
            evidence = recovered.get(NON_TEXT_RESULT_FIELD)
            receipt = receipt or {}
            terminal_mode = evidence.get("terminal_mode") if isinstance(evidence, dict) else None
            valid_terminal_tool_leaf = (terminal_mode == "finished_image_tool_leaf"
                                        and finished_image_tool_leaf_stream(receipt))
            if (recovered.get("error_code") != "CHAT_RESPONSE_NOT_TEXT"
                    or recovered.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_NON_TEXT.value
                    or recovered.get("binding_status") != "bound"
                    or not isinstance(evidence, dict)
                    or set(evidence) != ({"conversation_id", "request_message_id", "final_message_id", "artifacts",
                                         "terminal_mode"} if valid_terminal_tool_leaf else
                                        {"conversation_id", "request_message_id", "final_message_id", "artifacts"})
                    or any(not isinstance(evidence.get(key), str) or not evidence[key].strip()
                           for key in ("conversation_id", "request_message_id", "final_message_id"))
                    or evidence["request_message_id"] != receipt.get("request_message_id")
                    or evidence["final_message_id"] == evidence["request_message_id"]
                    or evidence["final_message_id"] != recovered.get("parent_message_id")
                    or evidence["conversation_id"] != recovered.get("conversation_id")
                    or (receipt.get("conversation_id") and evidence["conversation_id"] != receipt["conversation_id"])
                    or any(not receipt.get(key) or recovered.get(key) != receipt[key]
                           for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
                return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
            artifacts = evidence["artifacts"]
            if (not isinstance(artifacts, list) or not artifacts or any(
                not isinstance(artifact, dict) or set(artifact) != {"tool_message_id", "asset_pointer"}
                or not isinstance(artifact["tool_message_id"], str) or not artifact["tool_message_id"].strip()
                or artifact["tool_message_id"] == evidence["request_message_id"]
                or (artifact["tool_message_id"] == evidence["final_message_id"] and not valid_terminal_tool_leaf)
                or (valid_terminal_tool_leaf and artifact["tool_message_id"] != evidence["final_message_id"])
                or not is_recovery_image_pointer(artifact["asset_pointer"])
                for artifact in artifacts
            )):
                return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
            return {
                "status": "failed", "error_code": "CHAT_RESPONSE_NOT_TEXT", "binding_status": "bound",
                "conversation_id": evidence["conversation_id"], "parent_message_id": evidence["final_message_id"],
                NON_TEXT_RESULT_FIELD: evidence,
                "result": {"type": "non_text", "artifact_type": "image", "artifact_count": len(artifacts)},
            }, None, None, None
        if status == "succeeded":
            content = recovered.get("content")
            parent_message_id = recovered.get("parent_message_id")
            if (recovered.get("binding_status") != "bound"
                    or not isinstance(content, str) or not content.strip()
                    or not isinstance(parent_message_id, str) or not parent_message_id.strip()):
                return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
            result = {key: recovered[key] for key in cls._SUCCESS_RECOVERY_FIELDS if key in recovered}
            ended = recovered.get(TURN_END_EVIDENCE_FIELD)
            if ended is not None:
                receipt = receipt or {}
                if (not isinstance(ended, dict)
                        or set(ended) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
                        or any(not isinstance(ended.get(key), str) or not ended[key].strip()
                               for key in ("conversation_id", "request_message_id", "final_message_id"))
                        or ended["request_message_id"] != receipt.get("request_message_id")
                        or ended["final_message_id"] != parent_message_id
                        or ended["final_message_id"] == ended["request_message_id"]
                        or ended["conversation_id"] != recovered.get("conversation_id")
                        or receipt.get("conversation_id") and ended["conversation_id"] != receipt["conversation_id"]
                        or type(ended["observed_at"]) not in {int, float}
                        or not math.isfinite(ended["observed_at"]) or ended["observed_at"] <= 0
                        or any(not receipt.get(key) or recovered.get(key) != receipt[key]
                               for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
                    return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                result.update({key: recovered[key] for key in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                )})
                result[TURN_END_EVIDENCE_FIELD] = dict(ended)
            if ((receipt or {}).get("_chat_recovery") or {}).get("kind") == "search":
                search = recovered.get("_search_result")
                if (not isinstance(search, dict)
                        or set(search) != {"conversation_id", "status", "answer", "sources", "assistant_message_id", "create_time"}
                        or search["conversation_id"] != recovered.get("conversation_id")
                        or search["assistant_message_id"] != parent_message_id
                        or search["answer"] != content or search["status"] != "finished_successfully"
                        or type(search["create_time"]) not in {int, float} or not math.isfinite(search["create_time"])
                        or not isinstance(search["sources"], list)
                        or any(not isinstance(source, dict) or set(source) != {"title", "url", "snippet", "source_type"}
                               or any(not isinstance(value, str) for value in source.values())
                               for source in search["sources"])):
                    return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                result["_search_result"] = search
            scan = cls._safe_recovery_scan(recovered.get(RECOVERY_CONVERSATION_SCAN_FIELD))
            if scan is not None:
                result[RECOVERY_CONVERSATION_SCAN_FIELD] = scan
            return result, None, None, None
        if status in {"running", "unknown"}:
            anchor = {}
            for key in ("conversation_id", "parent_message_id", "request_parent_message_id"):
                value = recovered.get(key)
                if value is not None:
                    if not isinstance(value, str):
                        return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                    if key != "request_parent_message_id" and not value.strip():
                        return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                    anchor[key] = value
            empty = recovered.get("_empty_reply_evidence")
            from services.generation_completion import retry_evidence
            retry = retry_evidence({**(receipt or {}), "_retry_cursor": recovered.get("_retry_cursor")})
            anchor["_retry_cursor"] = retry
            if empty is not None:
                valid_empty = cls._safe_empty_reply_evidence(empty, receipt or {})
                if (not valid_empty or any(not (receipt or {}).get(k) or recovered.get(k) != receipt[k]
                        for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
                    return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                anchor["_empty_reply_evidence"] = valid_empty
            observation = cls._safe_result_observation(recovered.get("_original_result_observation"), receipt or {})
            if observation is not None and recovered.get("recovery_reason") == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value:
                anchor["_original_result_observation"] = observation
            successor_evidence = recovered.get(COMPLETED_SUCCESSOR_EVIDENCE_FIELD)
            if successor_evidence is not None:
                receipt = receipt or {}
                fields = {"conversation_id", "request_message_id", "successor_request_message_id",
                          "successor_final_message_id", "observed_at"}
                tail_steps = successor_evidence.get("tail_steps") if isinstance(successor_evidence, dict) else None
                parent_field = "successor_request_parent_message_id"
                evidence_fields = fields | ({"tail_steps"} if tail_steps is not None else set())
                if isinstance(successor_evidence, dict) and parent_field in successor_evidence:
                    evidence_fields.add(parent_field)
                valid_tail_steps = (
                    tail_steps is None
                    or isinstance(tail_steps, list) and 1 <= len(tail_steps) <= 32
                    and all(isinstance(step, dict) and set(step) == {"request_message_id", "final_message_id"}
                            and all(isinstance(step.get(key), str) and 1 <= len(step[key]) <= 200
                                    and step[key] == step[key].strip()
                                    for key in ("request_message_id", "final_message_id"))
                            and step["request_message_id"] != step["final_message_id"]
                            for step in tail_steps)
                    and len({value for step in tail_steps for value in step.values()}) == 2 * len(tail_steps)
                )
                if (status != "unknown"
                        or recovered.get("binding_status") != "unknown"
                        or recovered.get("recovery_reason") != TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value
                        or not isinstance(successor_evidence, dict) or set(successor_evidence) != evidence_fields
                        or not valid_tail_steps
                        or any(not isinstance(successor_evidence.get(k), str)
                               or not 1 <= len(successor_evidence[k]) <= 200
                               or successor_evidence[k] != successor_evidence[k].strip()
                               for k in evidence_fields - {"observed_at", "tail_steps"})
                        or len({successor_evidence[k] for k in fields - {"observed_at", "conversation_id"}}) != 3
                        or tail_steps is not None and any(
                            value in {successor_evidence["request_message_id"],
                                      successor_evidence["successor_request_message_id"],
                                      successor_evidence["successor_final_message_id"]}
                            for step in tail_steps for value in step.values())
                        or successor_evidence["request_message_id"] != receipt.get("request_message_id")
                        or successor_evidence["conversation_id"] != receipt.get("conversation_id")
                        or successor_evidence["conversation_id"] != recovered.get("conversation_id")
                        or type(successor_evidence["observed_at"]) not in {int, float}
                        or not math.isfinite(successor_evidence["observed_at"])
                        or successor_evidence["observed_at"] <= 0
                        or any(not receipt.get(k) or recovered.get(k) != receipt[k]
                               for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
                    return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                anchor[COMPLETED_SUCCESSOR_EVIDENCE_FIELD] = dict(successor_evidence)
            scan = cls._safe_recovery_scan(recovered.get(RECOVERY_CONVERSATION_SCAN_FIELD))
            if scan is not None:
                anchor[RECOVERY_CONVERSATION_SCAN_FIELD] = scan
            ended = recovered.get(TURN_END_EVIDENCE_FIELD)
            if ended is not None:
                receipt = receipt or {}
                if (status != "unknown"
                        or recovered.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
                        or not isinstance(ended, dict)
                        or set(ended) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
                        or any(not isinstance(ended.get(k), str) or not ended[k].strip()
                               for k in ("conversation_id", "request_message_id", "final_message_id"))
                        or ended["request_message_id"] != receipt.get("request_message_id")
                        or ended["final_message_id"] == ended["request_message_id"]
                        or ended["conversation_id"] != recovered.get("conversation_id")
                        or receipt.get("conversation_id") and ended["conversation_id"] != receipt["conversation_id"]
                        or type(ended["observed_at"]) not in {int, float} or not math.isfinite(ended["observed_at"])
                        or ended["observed_at"] <= 0
                        or any(not receipt.get(k) or recovered.get(k) != receipt[k]
                               for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))):
                    return None, "RECOVERY_INVALID_RESULT", "read_text_result", None
                anchor.update({TURN_END_EVIDENCE_FIELD: dict(ended), "_upstream_terminal": True, "_turn_reserved": False})
            return anchor or None, "UPSTREAM_OUTCOME_UNKNOWN", "read_text_result", cls._safe_recovery_reason(recovered.get("recovery_reason"))
        return None, "RECOVERY_INVALID_RESULT", "read_text_result", None

    @classmethod
    def _recovered_original_final_retires_turn(
        cls, current, updated, recovered, *, expired_execution,
    ):
        """Whether this current reader proved its original sent Chat turn ended.

        A saved success by itself remains compatible with older recovery
        readers, but it cannot retire the turn reservation.  That transition
        needs the exact request-branch evidence produced by the bound reader,
        and must not race a still-live sender or an operator pause.
        """
        # `updated` deliberately retains existing receipt fields.  The proof
        # which releases the reservation must nonetheless come from *this*
        # exact original-result GET: a historical proof cannot stand in for a
        # reader which did not prove a terminal result this time.
        recovered = recovered if isinstance(recovered, dict) else {}
        ended = recovered.get(TURN_END_EVIDENCE_FIELD)
        # A listing clarification can be accepted under its one replacement
        # user node. Verify this GET against that node, keeping the original
        # ID and the one-use marker intact in the stored receipt.
        if (current.get("_listing_program") and not current.get("_supersedes_request_id")
                and current.get("_missing_successor_resume")):
            target = cls._missing_successor_recovery_receipt(current)
            if target is not None:
                target.pop("_missing_successor_resume")
                current = target
        compatibility_recheck = cls._completed_reserved_original_recheck(
            {**current, "recovery_claim_id": None, "recovery_claimed_at": None,
             "recovery_lease_until": None}, now=updated.get("updated_at"),
        )
        if (not (cls._normal_sent_chat_result_recovery(current) or compatibility_recheck)
                or current.get("_turn_reserved") is not True
                or current.get("_recovery_paused") is True
                or current.get("_recovery_suppressed") is True
                or current.get("_completion") or current.get("_completion_of")
                or current.get("_missing_successor_resume")
                or current.get("_executing") is True and not expired_execution
                or current.get("status") == "succeeded" and current.get("content") != updated.get("content")
                or compatibility_recheck and current.get("parent_message_id") != recovered.get("parent_message_id")
                or updated.get("status") != "succeeded"
                or updated.get("upstream_outcome") != "completed"
                or not isinstance(updated.get("content"), str) or not updated["content"].strip()
                or not isinstance(ended, dict)
                or updated.get(TURN_END_EVIDENCE_FIELD) != ended
                or set(ended) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
                or ended.get("request_message_id") != current.get("request_message_id")
                or ended.get("conversation_id") != current.get("conversation_id")
                or ended.get("final_message_id") != updated.get("parent_message_id")
                or ended.get("final_message_id") == ended.get("request_message_id")
                or type(ended.get("observed_at")) not in {int, float}
                or not math.isfinite(ended["observed_at"]) or ended["observed_at"] <= 0):
            return False
        return True

    @staticmethod
    def _safe_result_observation(value, receipt):
        if (not isinstance(value, dict)
                or set(value) - {"phase"} != {"conversation_id", "request_message_id", "nodes", "upstream_updated_at"}
                or not value.get("conversation_id")
                or value["conversation_id"] != receipt.get("conversation_id")
                or not value.get("request_message_id")
                or value["request_message_id"] != receipt.get("request_message_id")):
            return None
        nodes = value["nodes"]
        if not isinstance(nodes, list) or not 1 <= len(nodes) <= 128:
            return None
        ids, normalized = set(), []
        legacy_fields = {"id", "role", "status", "end_turn", "text_chars"}
        for raw in nodes:
            if not isinstance(raw, dict):
                return None
            # The first candidate measured pure text only. Normalize it so a
            # reader upgrade does not manufacture progress or reset its clock.
            node = ({**raw, "content_type": "text", "content_items": 0, "finished_items": 0}
                    if set(raw) == legacy_fields else raw)
            if (set(node) != legacy_fields | {"content_type", "content_items", "finished_items"}
                    or not isinstance(node["id"], str) or not 1 <= len(node["id"]) <= 200
                    or node["id"] in ids or node["id"] == value["request_message_id"]
                    or node["role"] not in {"assistant", "tool"}
                    or node["status"] not in {"in_progress", "running", "pending", "queued", "finished_successfully", "finished_partial_completion"}
                    or type(node["end_turn"]) is not bool
                    or type(node["text_chars"]) is not int or not 0 <= node["text_chars"] <= 100_000_000
                    or not isinstance(node["content_type"], str) or node["content_type"] not in OBSERVED_CONTENT_TYPES
                    or type(node["content_items"]) is not int or not 0 <= node["content_items"] <= 65_664
                    or type(node["finished_items"]) is not int or not 0 <= node["finished_items"] <= 128):
                return None
            ids.add(node["id"])
            normalized.append(dict(node))
        updated = value["upstream_updated_at"]
        if updated is not None and (type(updated) not in (int, float) or not math.isfinite(updated) or updated <= 0):
            return None
        if "phase" in value:
            phase = value["phase"]
            if (not isinstance(phase, dict)
                    or set(phase) != {"current_node_relation", "current_node_id", "nodes"}
                    or phase["current_node_relation"] not in ("missing", "request", "observed", "other")
                    or not isinstance(phase["nodes"], list) or len(phase["nodes"]) != len(normalized)):
                return None
            relation, current = phase["current_node_relation"], phase["current_node_id"]
            if (relation == "request" and current != value["request_message_id"]
                    or relation == "observed" and (not isinstance(current, str) or current not in ids)
                    or relation in ("missing", "other") and current is not None):
                return None
            for diagnostic, node in zip(phase["nodes"], normalized):
                if (not isinstance(diagnostic, dict)
                        or set(diagnostic) != {"id", "channel", "metadata_channel", "recipient", "is_complete", "finish_type"}
                        or diagnostic["id"] != node["id"]
                        or any(diagnostic[key] not in (None, "analysis", "final", "commentary", "other")
                               for key in ("channel", "metadata_channel"))
                        or diagnostic["recipient"] not in (None, "all", "other")
                        or diagnostic["is_complete"] is not None and type(diagnostic["is_complete"]) is not bool
                        or diagnostic["finish_type"] not in (None, "stop", "max_tokens", "length", "interrupted", "other")):
                    return None
        partials = [node for node in normalized if node["status"] == "finished_partial_completion"]
        if partials:
            if (len(partials) != 1 or partials[0] is not normalized[-1]
                    or partials[0]["role"] != "assistant" or partials[0]["end_turn"] is not False
                    or partials[0]["content_type"] != "text" or partials[0]["text_chars"] <= 0
                    or "phase" not in value or value["phase"]["current_node_relation"] != "observed"
                    or value["phase"]["current_node_id"] != partials[0]["id"]):
                return None
            tail_phase = value["phase"]["nodes"][-1]
            if (tail_phase.get("channel") != "final" or tail_phase.get("recipient") != "all"
                    or tail_phase.get("metadata_channel") not in (None, "final")):
                return None
            final_text = [node for node, diagnostic in zip(normalized, value["phase"]["nodes"])
                          if node["role"] == "assistant" and node["content_type"] == "text"
                          and diagnostic["channel"] == "final" and diagnostic["recipient"] == "all"]
            if final_text != partials:
                return None
            if any(node["status"] != "finished_successfully" for node in normalized if node["role"] == "tool"):
                return None
        return {**value, "nodes": normalized}

    @staticmethod
    def _safe_recovery_scan(value):
        if value == {}:
            return {}
        if not isinstance(value, dict):
            return None
        identity = value.get("identity")
        conversation_ids = value.get("conversation_ids")
        next_offset = value.get("next_offset")
        coverage_complete = value.get("coverage_complete")
        time_order_valid = value.get("time_order_valid")
        last_update_time = value.get("last_update_time")
        next_index = value.get("next_index")
        matches = value.get("matches")
        anchor = value.get("page_anchor")
        restarting = value.get("restart_from_head", False)
        if (
            set(value) - {"failed_reads", "page_anchor", "restart_from_head"} != {
                "identity", "conversation_ids", "next_offset", "coverage_complete",
                "time_order_valid", "last_update_time", "next_index", "matches",
            }
            or not isinstance(identity, dict)
            or set(identity) != {
                "provider_binding_id", "provider_account_identity",
                "client_conversation_id", "request_message_id",
            }
            or any(
                not isinstance(item, str) or not item or len(item) > 300
                for item in identity.values()
            )
            or not isinstance(conversation_ids, list) or len(conversation_ids) > 100
            or any(not isinstance(item, str) or not item or len(item) > 200 for item in conversation_ids)
            or len(set(conversation_ids)) != len(conversation_ids)
            or not isinstance(next_offset, int) or isinstance(next_offset, bool)
            or next_offset < 0
            or (not restarting and next_offset < len(conversation_ids))
            or not isinstance(coverage_complete, bool)
            or not isinstance(time_order_valid, bool)
            or (last_update_time is not None and (
                isinstance(last_update_time, bool)
                or not isinstance(last_update_time, (int, float))
                or not math.isfinite(last_update_time)
                or last_update_time <= 0
            ))
            or (not time_order_valid and last_update_time is not None)
            or not isinstance(next_index, int) or isinstance(next_index, bool)
            or next_index < 0 or next_index > len(conversation_ids)
            or not isinstance(matches, list) or len(matches) > 2
            or not isinstance(restarting, bool)
        ):
            return None
        if anchor is not None and (
            not isinstance(anchor, dict)
            or set(anchor) != {"offset", "ids"}
            or not isinstance(anchor.get("offset"), int)
            or isinstance(anchor.get("offset"), bool)
            or anchor["offset"] < 0
            or not isinstance(anchor.get("ids"), list)
            or not anchor["ids"]
            or len(anchor["ids"]) > 20
            or any(not isinstance(item, str) or not item or len(item) > 200 for item in anchor["ids"])
            or anchor["offset"] + len(anchor["ids"]) != next_offset
        ):
            return None
        failures = safe_scan_failures(value.get("failed_reads", {}), conversation_ids[next_index:])
        if failures is None:
            return None
        for match in matches:
            if (
                not isinstance(match, dict)
                or set(match) != {"conversation_id", "request_parent_message_id"}
                or match.get("conversation_id") not in conversation_ids
                or not isinstance(match.get("request_parent_message_id"), str)
                or len(match["request_parent_message_id"]) > 200
            ):
                return None
        return {
            "identity": dict(identity),
            "conversation_ids": list(conversation_ids),
            "next_offset": next_offset,
            "coverage_complete": coverage_complete,
            "time_order_valid": time_order_valid,
            "last_update_time": last_update_time,
            "next_index": next_index,
            "matches": [dict(match) for match in matches],
            **({"page_anchor": {"offset": anchor["offset"], "ids": list(anchor["ids"])}
                } if anchor is not None else {}),
            **({"restart_from_head": True} if restarting else {}),
            **({"failed_reads": failures} if failures else {}),
        }

    @staticmethod
    def _bounded_chat_wait(receipt, *, allow_paused=False):
        return (receipt.get("_route", "chat") == "chat"
                and receipt.get("_operation", "text") == "text"
                and not receipt.get("_forward_protocol")
                and receipt.get("_recovery_suppressed") is not True
                and (allow_paused or receipt.get("_recovery_paused") is not True))

    @classmethod
    def _qualified_stalled_incomplete_capacity_boundary(cls, receipt, now):
        """Return whether an observed original ended its local capacity window.

        This is a read-only planner predicate. It does not establish an upstream
        terminal result, alter the receipt, release its physical conversation,
        or change recovery cadence. Later original observations continue result
        recovery without reopening the first observation's capacity window.
        Pausing further reads does not invalidate this independent capacity
        proof; the default wait/continuation paths still reject paused work.
        """
        if type(now) not in (int, float) or not math.isfinite(now) or now <= 0:
            return False
        # Interrupted Chat attempts can lack this field or retain not_sent
        # from an earlier attempt despite crossing the durable send boundary.
        # Only the exact sent-UNKNOWN shape is compatible; null and other
        # outcomes remain ineligible. All observation/lease/age checks below
        # still apply, without rewriting the receipt or ending its recovery.
        unresolved_outcome = (receipt.get("upstream_outcome") == "unknown"
                              or receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                              and ("upstream_outcome" not in receipt
                                   or receipt.get("upstream_outcome") == "not_sent"
                                   and receipt.get("_submission_started") is True))
        if (not cls._bounded_chat_wait(receipt, allow_paused=True)
                or receipt.get("status") != "unknown"
                or receipt.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                or not unresolved_outcome
                or receipt.get("_attempt_finished_at") is not None
                or receipt.get("_submission_started") is not True
                or type(receipt.get("_turn_reserved")) is not bool
                or receipt.get("_executing") is not False):
            return False
        if (receipt.get("_recovery_claim_id") is not None
                or receipt.get("_recovery_claim_until") is not None):
            return False
        if (receipt.get("_upstream_terminal") is not None and receipt.get("_upstream_terminal") is not False
                or any(receipt.get(field) is not None and receipt.get(field) is not False
                       for field in ("_recovery_suppressed", "_forward_protocol"))
                or receipt.get("_recovery_paused") is not None
                and type(receipt["_recovery_paused"]) is not bool):
            return False
        # Old durable Chat rows omitted route/operation; preserve that existing
        # Chat/text default while rejecting any explicit incompatible value.
        if receipt.get("_route", "chat") != "chat" or receipt.get("_operation", "text") != "text":
            return False
        if any(type(receipt.get(field)) is not str
               or not 1 <= len(receipt[field]) <= 300
               or receipt[field] != receipt[field].strip()
               for field in ("request_id", "request_message_id", "provider_binding_id",
                             "provider_account_identity", "client_conversation_id",
                             "conversation_id", "model")):
            return False
        claim_id, claim_until = receipt.get("_claim_id"), receipt.get("_claim_until")
        if claim_id is None:
            if claim_until is not None:
                return False
        elif (not isinstance(claim_id, str) or not claim_id
              or type(claim_until) not in (int, float) or not math.isfinite(claim_until)
              or claim_until > now):
            return False
        observation = cls._safe_result_observation(receipt.get("_original_result_observation"), receipt)
        wait_ended = receipt.get("_result_wait_ended_at")
        started = receipt.get("_result_observation_started_at")
        last_progress = receipt.get("_result_last_progress_at")
        last_checked = receipt.get("_result_last_checked_at")
        reads = receipt.get("_result_no_progress_reads")
        if (observation is None
                or type(wait_ended) not in (int, float) or not math.isfinite(wait_ended) or wait_ended <= 0
                or type(started) not in (int, float) or not math.isfinite(started) or started <= 0
                or last_progress is not None and (type(last_progress) not in (int, float)
                                                   or not math.isfinite(last_progress) or last_progress <= 0)
                or type(last_checked) not in (int, float) or not math.isfinite(last_checked) or last_checked <= 0
                or type(reads) is not int or reads < 0):
            return False
        if (not (started <= wait_ended <= now and started <= last_checked <= now)
                or last_progress is not None and not started <= last_progress <= last_checked):
            return False
        recovery_id = receipt.get("recovery_claim_id")
        recovery_at = receipt.get("recovery_claimed_at")
        recovery_until = receipt.get("recovery_lease_until")
        if any(value is not None for value in (recovery_id, recovery_at, recovery_until)):
            # Only an exact original-result reader can leave its lease on a
            # qualified original.  An expired reader has ceased consuming a
            # local worker slot; retaining its durable fields must not make
            # that already-observed original occupy capacity again.
            if (type(recovery_id) is not str or not recovery_id.strip()
                    or recovery_id != recovery_id.strip() or len(recovery_id) > 300
                    or receipt.get("recovery_phase") != "read_text_request"
                    or "_missing_successor_resume" in receipt
                    or type(recovery_at) not in (int, float) or not math.isfinite(recovery_at)
                    or type(recovery_until) not in (int, float) or not math.isfinite(recovery_until)
                    or recovery_at > recovery_until
                    or (recovery_until > now and not (last_checked <= recovery_at <= now))):
                return False
        # The first exact observation is the single, absolute local-capacity
        # window. Later reads can refresh the original result evidence, but
        # neither unchanged nor progressed observations can reclaim a slot
        # that this window has already released.
        if (wait_ended - started < cls.UNRECOVERABLE_MIN_AGE_SECONDS
                or now - started < cls.UNRECOVERABLE_MIN_AGE_SECONDS):
            return False
        return True

    @classmethod
    def _bounded_unreadable_result_capacity_boundary(cls, receipt, now):
        """Whether a completed exact-result read frees only local Chat capacity.

        The durable marker records one current recovery claim whose bound
        original-result GET actually failed. It is neither an upstream terminal
        state nor a continuation/successor proof. Subsequent exact-read leases
        consume only the recovery reader resource; they do not reclaim the
        generation slot that the completed failed read already released.
        A read pause preserves this proof, including its progress grace, but
        cannot substitute for a completed exact-result GET failure.
        """
        if type(now) not in (int, float) or not math.isfinite(now) or now <= 0:
            return False
        unresolved_outcome = (receipt.get("upstream_outcome") == "unknown"
                              or receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                              and ("upstream_outcome" not in receipt
                                   or receipt.get("upstream_outcome") == "not_sent"
                                   and receipt.get("_submission_started") is True))
        if (not cls._bounded_chat_wait(receipt, allow_paused=True)
                or receipt.get("status") != "unknown"
                or not unresolved_outcome
                or receipt.get("_attempt_finished_at") is not None
                or receipt.get("_submission_started") is not True
                or receipt.get("_turn_reserved") is not False
                or receipt.get("_executing") is not False
                or "_missing_successor_resume" in receipt):
            return False
        if (receipt.get("_recovery_claim_id") is not None
                or receipt.get("_recovery_claim_until") is not None):
            return False
        if (receipt.get("_upstream_terminal") is not None and receipt.get("_upstream_terminal") is not False
                or any(receipt.get(field) is not None and receipt.get(field) is not False
                       for field in ("_recovery_suppressed", "_forward_protocol"))
                or receipt.get("_recovery_paused") is not None
                and type(receipt["_recovery_paused"]) is not bool):
            return False
        if receipt.get("_route", "chat") != "chat" or receipt.get("_operation", "text") != "text":
            return False
        if any(type(receipt.get(field)) is not str
               or not 1 <= len(receipt[field]) <= 300
               or receipt[field] != receipt[field].strip()
               for field in ("request_id", "request_message_id", "provider_binding_id",
                             "provider_account_identity", "client_conversation_id",
                             "conversation_id", "model")):
            return False
        marker = receipt.get("_result_read_capacity_released_at")
        if type(marker) not in (int, float) or not math.isfinite(marker) or not 0 < marker <= now:
            return False
        claim_id, claim_until = receipt.get("_claim_id"), receipt.get("_claim_until")
        if claim_id is None:
            if claim_until is not None:
                return False
        elif (not isinstance(claim_id, str) or not claim_id
              or type(claim_until) not in (int, float) or not math.isfinite(claim_until)
              or claim_until > now):
            return False
        # A verified progress clock is evidence from the original branch. Its
        # existing 60-second recovery lease is the only freshness grace: old
        # observations count as old, and a later read error never restarts it.
        progress = receipt.get("_result_last_progress_at")
        if progress is None:
            progress = receipt.get("_result_observation_started_at")
        if progress is not None:
            if (type(progress) not in (int, float) or not math.isfinite(progress)
                    or not 0 < progress <= now):
                return False
            if now - progress < cls.RECOVERY_LEASE_SECONDS:
                return False
        recovery_id = receipt.get("recovery_claim_id")
        recovery_at = receipt.get("recovery_claimed_at")
        recovery_until = receipt.get("recovery_lease_until")
        if any(value is not None for value in (recovery_id, recovery_at, recovery_until)):
            # Only a later exact original-result reader may coexist with the
            # marker. A sender/foreign lease remains live-work evidence.
            if (type(recovery_id) is not str or not recovery_id.strip()
                    or recovery_id != recovery_id.strip() or len(recovery_id) > 300
                    or receipt.get("recovery_phase") != "read_text_request"
                    or type(recovery_at) not in (int, float) or not math.isfinite(recovery_at)
                    or type(recovery_until) not in (int, float) or not math.isfinite(recovery_until)
                    or not (marker <= recovery_at <= recovery_until)
                    or recovery_until > now and recovery_at > now):
                return False
        return True

    @classmethod
    def _end_execution_wait(cls, receipt, now, *, observed=False):
        """End local waiting, not the upstream turn or its original-ID recovery.

        The existing age and qualified-read policy ends foreground waiting.
        A timeout, failed GET or arbitrary failed receipt alone cannot do so.
        An incomplete-result marker is not proof of an ended upstream turn;
        local capacity is assessed separately from its persisted strict
        observation evidence. Persist this decision across later failed reads
        and restart.
        """
        if not cls._bounded_chat_wait(receipt) or receipt.get("_execution_wait_ended_at") is not None:
            return False
        if not (receipt.get("status") == "unknown"
                or receipt.get("status") == "failed" and receipt.get("error_code") == "RESULT_UNRECOVERABLE"
                and receipt.get("upstream_outcome") == "unknown"):
            return False
        if receipt.get("recovery_claim_id") or receipt.get("_upstream_terminal") is True:
            # Proven empty terminal results already release execution capacity
            # and retain their separate explicit continuation contract.
            return False
        if not all(receipt.get(key) for key in (
                "request_message_id", "provider_binding_id", "provider_account_identity",
                "client_conversation_id")):
            return False
        claim_until = receipt.get("_claim_until")
        if receipt.get("_claim_id") and (type(claim_until) not in (int, float)
                or not math.isfinite(claim_until) or claim_until > now):
            return False
        if receipt.get("_executing") is True and not receipt.get("_claim_id"):
            return False  # A legacy executor without a lease cannot be fenced.
        if receipt.get("recovery_reason") == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value:
            # A stale upstream label can end the foreground result wait, but
            # does not prove the upstream turn ended. The first exact branch
            # observation starts one absolute local-capacity window; later
            # observations continue recovery without reoccupying that slot.
            started = receipt.get("_result_observation_started_at")
            last_checked = receipt.get("_result_last_checked_at")
            last_progress = receipt.get("_result_last_progress_at")
            reads = receipt.get("_result_no_progress_reads")
            observation = cls._safe_result_observation(
                receipt.get("_original_result_observation"), receipt,
            )
            if (receipt.get("_result_wait_ended_at") is not None
                    or observation is None
                    or type(started) not in (int, float) or not math.isfinite(started)
                    or type(last_checked) not in (int, float) or not math.isfinite(last_checked)
                    or last_progress is not None and (type(last_progress) not in (int, float)
                                                      or not math.isfinite(last_progress))
                    or not (0 < started <= last_checked <= now)
                    or last_progress is not None and not started <= last_progress <= last_checked
                    or now - started < cls.UNRECOVERABLE_MIN_AGE_SECONDS
                    or type(reads) is not int or reads < 0):
                return False
            receipt.update(_result_wait_ended_at=now, updated_at=now)
            return True
        created = cls._recovery_started_at(receipt, now)
        reads = receipt.get("recovery_no_result_reads")
        if (type(created) not in (int, float) or not math.isfinite(created)
                or now - created < cls.UNRECOVERABLE_MIN_AGE_SECONDS
                or type(reads) is not int or reads < cls.UNRECOVERABLE_QUALIFIED_READS
                or receipt.get("recovery_reason") not in cls._UNRECOVERABLE_REASONS):
            return False
        receipt.update(status="failed", error_code="RESULT_UNRECOVERABLE", upstream_outcome="unknown",
                       recovery_retryable=True, finished_at=receipt.get("finished_at") or now,
                       _execution_wait_ended_at=now, _turn_reserved=False, updated_at=now,
                       _claim_id=None, _claim_until=None, _executing=False)
        return True

    @classmethod
    def _end_no_final_recovery(cls, receipt, now):
        """Bound original Chat reads without claiming that its upstream ended.

        A missing original node is distinct from a known empty result branch.
        Work ownership does not require querying an absent node forever; keep
        that work and conversation protected rather than closing or archiving
        them. Active completion investigators retain their existing contract.
        The existing explicit recovery endpoint may still make one fresh read.
        """
        reason = receipt.get("recovery_reason")
        stop_reason = (cls._BOUNDED_RECOVERY_STOPS.get(reason)
                       if reason != TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value else None)
        if (not cls._bounded_chat_wait(receipt)
                or not receipt.get("_execution_wait_ended_at")
                or receipt.get("_attempt_finished_at")
                or any(receipt.get(key) for key in (
                    "_completion", "_completion_of",
                    "_upstream_terminal", "recovery_claim_id", "_claim_id", "_executing"))
                or receipt.get("status") != "failed"
                or receipt.get("error_code") != "RESULT_UNRECOVERABLE"
                or receipt.get("upstream_outcome") != "unknown"
                or stop_reason is None
                # A generic work owner retains its original completion
                # contract. Product ownership has its own durable parent and
                # may stop polling the exact no-result original after the
                # qualified-read budget; that stop neither closes nor archives
                # the product work.
                or (reason == TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value
                    and receipt.get("_work_key"))
                or not all(isinstance(receipt.get(key), str) and receipt[key].strip() for key in (
                    "request_message_id", "provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id"))
                or type(receipt.get("recovery_no_result_reads")) is not int
                or receipt["recovery_no_result_reads"] < cls.UNRECOVERABLE_QUALIFIED_READS):
            return False
        # A saved branch cursor is evidence for an explicit later recheck,
        # not an active completion owner. Preserve it without polling forever.
        receipt.update(_attempt_finished_at=now, _attempt_reason=stop_reason,
                       recovery_next_at=None, updated_at=now)
        return True

    @classmethod
    def _record_result_observation(cls, current, recovery_view, observation, now, changes):
        previous = cls._safe_result_observation(
            current.get("_original_result_observation"), recovery_view,
        )
        started = current.get("_result_observation_started_at")
        progress = current.get("_result_last_progress_at")
        initial = previous is None or type(started) not in (int, float) or not math.isfinite(started)
        changed = previous is not None and previous["nodes"] != observation["nodes"]
        count = current.get("_result_no_progress_reads")
        meaningful_observation = initial or changed
        changes.update(_original_result_observation=observation, _result_last_checked_at=now,
                       _result_observation_started_at=now if initial else started,
                       _result_last_progress_at=now if changed else None if initial else progress,
                       _result_no_progress_reads=0 if initial or changed else (count if type(count) is int and count >= 0 else 0) + 1)
        return meaningful_observation

    @classmethod
    def _original_answer_grew(cls, current, observation):
        """Only compare output on the same live assistant node of this request."""
        previous = cls._safe_result_observation(current.get("_original_result_observation"), current)
        if not previous:
            return False
        before = {node["id"]: node for node in previous["nodes"]}
        for node in observation["nodes"]:
            old = before.get(node["id"])
            if (old and old["role"] == node["role"] == "assistant"
                    and old["content_type"] == node["content_type"]
                    and not old["end_turn"] and not node["end_turn"]
                    and node["status"] in {"in_progress", "running"}
                    and node["text_chars"] > old["text_chars"]):
                return True
        return False

    @classmethod
    def _observation_stalled(cls, receipt):
        progress = receipt.get("_result_last_progress_at") or receipt["_result_observation_started_at"]
        return (receipt["_result_no_progress_reads"] >= cls.UNRECOVERABLE_QUALIFIED_READS
                and receipt["_result_last_checked_at"] - progress >= cls.UNRECOVERABLE_MIN_AGE_SECONDS)

    @classmethod
    def _end_stalled_incomplete_recovery(cls, receipt, now):
        """Stop automatic reads only after a qualified unchanged incomplete result.

        This is a local observation budget, not an upstream terminal result:
        preserve the original UNKNOWN receipt, its physical conversation, and
        every work/result identity. An explicit ended recheck can still make
        one exact original-result read later.
        """
        # Old sent originals may lack the key. Reuse the strict original
        # context check without accepting explicit null or an unsent label.
        if receipt.get("upstream_outcome") != "unknown":
            if ("upstream_outcome" in receipt or not cls._incomplete_compact_successor_context(receipt)
                    or receipt.get("_send_hold") or receipt.get("manual_result")
                    or receipt.get("_superseded_by_request_id") or receipt.get(COMPLETED_SUCCESSOR_EVIDENCE_FIELD)):
                return False
        if (any(receipt.get(key) for key in (
                "_completion", "_completion_of", "_work_key", "_missing_successor_resume",
                "_recovery_paused", "_recovery_suppressed"))
                or "_missing_successor_resume" in receipt
                or not cls._qualified_stalled_incomplete_capacity_boundary(receipt, now)):
            return False
        recovery_id = receipt.get("recovery_claim_id")
        recovery_at = receipt.get("recovery_claimed_at")
        recovery_until = receipt.get("recovery_lease_until")
        if any(value is not None for value in (recovery_id, recovery_at, recovery_until)):
            if (not isinstance(recovery_id, str) or not recovery_id
                    or type(recovery_at) not in (int, float) or not math.isfinite(recovery_at)
                    or type(recovery_until) not in (int, float) or not math.isfinite(recovery_until)
                    or recovery_at > recovery_until or recovery_until > now):
                return False
        if not cls._observation_stalled(receipt):
            return False
        receipt.update(_attempt_finished_at=now,
                       _attempt_reason="ORIGINAL_RESULT_INCOMPLETE",
                       recovery_next_at=None,
                       updated_at=now)
        return True

    @staticmethod
    def _stale_copy_cursor(receipt):
        work = receipt.get("_product_work")
        submitted = receipt.get("_submission_parent_message_id") or receipt.get("request_parent_message_id")
        return bool(receipt.get("status") == "succeeded" and submitted
                    and receipt.get("parent_message_id") == submitted
                    and isinstance(work, dict) and work.get("step_ref") in {
                        f"direct-listing.content.{role}:{receipt.get('request_id')}"
                        for role in ("copy", "attributes")})

    def _stale_copy_scope(self, db, owner, request_id, receipt):
        """Check the original sent turn and the still-open last product step under the writer lock."""
        from services.product_work import _claims, _metadata, admission_control

        if (not self._stale_copy_cursor(receipt) or receipt.get("_source") != "internal:listing"
                or receipt.get("_submission_started") is not True
                or receipt.get("upstream_outcome") != "completed"
                or not isinstance(receipt.get("content"), str) or not receipt["content"].strip()
                or not receipt.get("request_message_id") or not receipt.get("_product_work_key")
                or receipt.get("request_message_id") == receipt.get("parent_message_id")
                or receipt.get("request_parent_message_id") not in (None, receipt.get("parent_message_id"))
                or receipt.get("_executing") is not False or receipt.get("_turn_reserved") is not False
                or _claims(receipt) or any(receipt.get(k) for k in (
                    "manual_result", "_completion", "_completion_of", "_missing_successor_resume",
                    "_send_hold", "_recovery_paused", "_recovery_suppressed", "_work_key",
                    "upstream_unfinished", "result", "data", TURN_END_EVIDENCE_FIELD))):
            return None
        parent = self.store.runtime(db, receipt["_product_work_key"])
        work = receipt["_product_work"]
        if (not parent or parent.get("owner") != owner or parent.get("source") != "internal:listing"
                or parent.get("state") != "active" or parent.get("results_saved") is not False
                or admission_control(parent)["state"] != "active"
                or not parent.get("members") or parent["members"][-1] != {
                    "kind": "text", "owner": owner, "request_id": request_id, "step_ref": work["step_ref"]}
                or work != _metadata(parent, work["step_ref"])):
            return None
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                            (owner, request_id)).fetchone()[0]
        try:
            body = self.store.load_input(receipt["_input_ref"])
            if (not self._bound_workbench_retained_input(owner, request_id, digest, receipt, body)
                    or body.get("product_work") != work or body.get("model") != receipt.get("model")):
                return None
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            return None
        return (digest, parent.get("version", 1), admission_control(parent)["version"],
                receipt["request_message_id"], receipt["content"], recovery_control(receipt)["version"])

    def _finish_recovery(
        self, owner, request_id, claim_id, recovered=None, error_code=None,
        phase=None, recovery_reason=None, retry_after_seconds=None, *, count_unrecoverable=False,
        read_error=None, original_result_get_attempted=False, original_result_get_waited=False,
        observed_read_status=None, stale_copy_scope=None, late_original_scope=None, checked_both=False,
        scheduled_recovery=False,
    ):
        now = self._now()
        with self.store.transaction() as db:
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if not row:
                return {"request_id": request_id, "status": "not_found"}
            current = json.loads(row[0])
            missing_attempt = self._missing_successor_attempt(current)
            # Validation before the GET used the reader's snapshot. Recheck
            # its retained identity under the write transaction so a late
            # result cannot restore an account/binding changed in the meantime.
            identity_fields = ("provider_binding_id", "provider_account_identity", "client_conversation_id")
            if (isinstance(recovered, dict)
                    and any(key in recovered for key in identity_fields)
                    and any(recovered.get(key) != current.get(key) for key in identity_fields)):
                recovered, error_code, phase = None, "RECOVERY_INVALID_RESULT", "read_text_result"
            if (stale_copy_scope is not None and current.get("recovery_claim_id") == claim_id
                    and original_result_get_attempted and (
                        not error_code and observed_read_status == "succeeded" and (recovered or {}).get(TURN_END_EVIDENCE_FIELD)
                        and recovered.get("parent_message_id") != current.get("parent_message_id")
                        or error_code == "UPSTREAM_OUTCOME_UNKNOWN" and observed_read_status == "unknown"
                        and recovery_reason == TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value
                        and (recovered or {}).get("conversation_id") == current.get("conversation_id"))
                    and self._stale_copy_scope(db, owner, request_id,
                        {**current, "recovery_claim_id": None}) == stale_copy_scope):
                # The stored text belongs to the submitted parent. Keep it as
                # history, never as the result of this user node. Use the same
                # exact-branch recovery and no-final stop as an ordinary sent turn.
                current["_stale_parent_result"] = {
                    "content": current.pop("content"), "product_version": stale_copy_scope[1],
                    "request_message_id": current["request_message_id"],
                }
                current.update(status="unknown", upstream_outcome="unknown",
                               error_code="CONVERSATION_OUTCOME_UNKNOWN", _upstream_terminal=False,
                               upstream_unfinished=True, _claim_id=None, _claim_until=None)
            if current.get("status") == "succeeded" or (
                current.get("status") == "failed" and current.get("error_code") == "CHAT_RESPONSE_NOT_TEXT"
            ):
                # A late read cannot roll back an authoritative terminal
                # result. Retire only this reader's still-current recovery
                # lease; a late reader must never clear a newer worker's.
                current_claim = current.get("recovery_claim_id")
                if current_claim and current_claim == claim_id:
                    updated = {
                        **current,
                        "recovery_claim_id": None,
                        "recovery_claimed_at": None,
                        "recovery_lease_until": None,
                        "updated_at": now,
                    }
                    old_claim_until = current.get("_claim_until")
                    expired_execution = (
                        current.get("_submission_started") is True
                        and current.get("_executing") is True
                        and isinstance(current.get("_claim_id"), str)
                        and bool(current["_claim_id"])
                        and type(old_claim_until) in (int, float)
                        and math.isfinite(old_claim_until)
                        and old_claim_until <= now
                    )
                    if (not error_code
                            and self._recovered_original_final_retires_turn(
                                current, {**updated, **(recovered or {})}, recovered,
                                expired_execution=expired_execution)):
                        updated[TURN_END_EVIDENCE_FIELD] = dict(recovered[TURN_END_EVIDENCE_FIELD])
                        self._release_verified_original_turn(updated)
                    elif (not error_code and current.get("_executing") is True
                          and not expired_execution):
                        marker = self._recovered_final_sender_marker(
                            {**updated, **(recovered or {})}, recovered)
                        if marker is not None:
                            updated["_recovered_final_sender"] = marker
                    if expired_execution:
                        updated.update(_claim_id=None, _claim_until=None, _executing=False)
                    current = updated
                    self.store.update_text_result(db, owner, request_id, current, expected=row[0])
                return self._public(current)
            if current.get("recovery_claim_id") != claim_id:
                return self._public(current)
            if late_original_scope is not None:
                from services import listing_program as program
                from services.work_lifecycle import WorkLifecycleError
                original, late_original_hash, late_original_program, late_original_parent = late_original_scope
                fields = ("request_id", "request_message_id", "_input_ref", "_product_work_key", "_listing_program",
                          "_product_work", "provider_account_identity", "provider_binding_id", "client_conversation_id",
                          "conversation_id", "parent_message_id", "request_parent_message_id", "_submission_parent_message_id", "_missing_successor_resume",
                          "original_http_status", "original_failure_phase", "original_exception_category",
                          "original_upstream_request_stage", "_execution_timeline", "_recovery_control_version")
                same = all(current.get(k) == original.get(k) for k in fields)
                try:
                    state = self.store.runtime(db, program._PROGRAM + current["_product_work_key"])
                    parent = self.store.runtime(db, current["_product_work_key"])
                    source = self._late_413_original_scope(
                        {**current, "recovery_reason": original["recovery_reason"]},
                        short_question=bool(missing_attempt and "question" in missing_attempt), lookup_only=True)
                    record = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
                    body = self.store.load_input(current["_input_ref"])
                    valid = (same and state == late_original_program and parent == late_original_parent
                             and current.get("recovery_reason") in (None, original["recovery_reason"])
                             and not error_code and observed_read_status == "succeeded"
                             and isinstance((recovered or {}).get(TURN_END_EVIDENCE_FIELD), dict)
                             and recovered[TURN_END_EVIDENCE_FIELD].get("request_message_id")
                                 in program._clarification_users(original)[:-1]
                             and source is not None and record and record[0] == late_original_hash and
                             self._submission_identity(owner, body) == (request_id, late_original_hash) and
                             program.current_waiting_text(self.store, db, owner, request_id, current) and
                             state and state["turns"][-1]["step"] == "source-facts:clarify")
                    if valid:
                        tail = state["turns"][-1]
                        step = self.store.load_input(tail["descriptor"])
                        valid = (program._digest(step) == tail["descriptor_digest"]
                                 and step.get("stage") == "diagnose" and step.get("stepId") == "source-facts:clarify"
                                 and step.get("images") == [] and body.get("messages") == [
                                     {"role": "user", "content": program._prompt_parts(step["prompt"], [])}]
                                 and body.get("product_work") == current.get("_product_work")
                                 and all(body.get(k) == current.get(k) for k in (*program._CURSOR, "client_conversation_id")))
                    if valid:
                        program._verify_chain(self.store, db, current["_product_work_key"],
                                              {**state, "turns": state["turns"][:-1]})
                except (KeyError, ValueError, TypeError, OSError, WorkLifecycleError):
                    valid = False
                if not valid:
                    lookup = current.get("_listing_original_read") or {}
                    if lookup.get("claim_id") == claim_id and lookup.get("pending") is True:
                        lookup.pop("pending")
                    if current.get("recovery_reason") is None and current.get("_attempt_reason") == original["_attempt_reason"]:
                        current["recovery_reason"] = original["recovery_reason"]
                    current.update(recovery_claim_id=None, recovery_claimed_at=None, recovery_lease_until=None)
                    self.store.update_text_result(db, owner, request_id, current)
                    return self._public(current)
            # Keep the exact outcome of this completed read separate from the
            # durable recovery reason below. A prior verified incomplete
            # observation is intentionally retained through later transport
            # failures, but it must not disguise whether this read itself was
            # an unavailable original-result GET.
            completed_read_reason = recovery_reason
            read_failure = safe_recovery_read_error(read_error)
            bounded_read_failure = bool(
                error_code in self._BOUNDED_RESULT_READ_FAILURE_CODES
                and completed_read_reason is None
                and original_result_get_attempted is True
                and read_failure is not None
                and read_failure["phase"] == "conversation_detail"
                and read_failure["candidate_ref"] is None
                and read_failure["category"] in {"http", "timeout", "transport", "parse"}
                and all(isinstance(current.get(field), str) and current[field].strip()
                        for field in ("conversation_id", "request_message_id"))
            )
            if error_code:
                # A transient recovery failure does not disprove a persisted,
                # validated incomplete original observation. Keep only that
                # narrow reason so the strict planner boundary can continue to
                # protect the original while releasing its idle local slot.
                if (recovery_reason is None
                        and current.get("recovery_reason") in {
                            TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value,
                            TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value,
                        }):
                    recovery_reason = current["recovery_reason"]
                attempt = max(1, int(current.get("recovery_attempt", 1)))
                qualified_reads = int(current.get("recovery_no_result_reads") or 0)
                coverage_version = (recovered or {}).get(
                    RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD
                )
                if coverage_version == 1 and current.get(
                        RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD) != 1:
                    qualified_reads = 0
                created_at = self._recovery_started_at(current, now)
                qualified_read_recorded = (
                    (count_unrecoverable or self._bounded_chat_wait(current))
                    and recovery_reason in self._UNRECOVERABLE_REASONS
                    and now - created_at >= self.UNRECOVERABLE_MIN_AGE_SECONDS
                )
                if qualified_read_recorded:
                    qualified_reads += 1
                if recovery_reason in {
                    TextRecoveryReason.CONVERSATION_NOT_FOUND.value,
                    TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value,
                }:
                    requires_new_conversation = True
                elif recovery_reason in self._VALID_CONVERSATION_REASONS:
                    requires_new_conversation = False
                else:
                    requires_new_conversation = bool(
                        current.get("recovery_requires_new_conversation")
                    )
                recovered_anchor = {
                    key: value for key, value in (recovered or {}).items()
                    if (
                        key in {RECOVERY_CONVERSATION_SCAN_FIELD, TURN_END_EVIDENCE_FIELD,
                                COMPLETED_SUCCESSOR_EVIDENCE_FIELD, "_upstream_terminal", "_turn_reserved"}
                        or key == "_retry_cursor" and not current.get("_completion", {}).get("replacement_id")
                        or key == "_empty_reply_evidence" and not current.get("_completion", {}).get("replacement_id")
                        or key == RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD
                        or key in {"conversation_id", "parent_message_id", "request_parent_message_id"}
                        and not current.get(key)
                    )
                }
                scan_incomplete = (
                    recovery_reason
                    == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
                )
                waited_before_get = bool(
                    error_code == "RECOVERY_READ_FAILED"
                    and completed_read_reason is None
                    and original_result_get_waited is True
                    and original_result_get_attempted is False
                    and read_failure is not None
                    and read_failure["phase"] == "conversation_detail"
                    and read_failure["candidate_ref"] is None
                    and read_failure["category"] == "timeout"
                    and self._normal_sent_chat_result_recovery(current)
                    and all(isinstance(current.get(field), str) and current[field].strip()
                            for field in ("conversation_id", "request_message_id"))
                )
                # A local lock/FIFO deadline did not inspect the original.
                # Retry on the existing first interval instead of penalizing
                # contention with a high-attempt five-minute read backoff.
                # Account pacing and explicit Retry-After remain authoritative;
                # this neither counts an observation nor releases capacity.
                backoff_attempt = (qualified_reads if qualified_read_recorded
                                   else 1 if scan_incomplete else attempt)
                if waited_before_get:
                    backoff_attempt = 1
                changes = {
                    **recovered_anchor,
                    "recovery_next_at": now + (
                        retry_after_seconds
                        if retry_after_seconds is not None
                        else self._result_recovery_backoff(
                            current, backoff_attempt
                        )
                    ),
                    "recovery_error_code": error_code,
                    "recovery_last_read_error": safe_recovery_read_error(read_error),
                    "recovery_phase": phase or current.get("recovery_phase") or "read_text_request",
                    "recovery_retry_after_seconds": retry_after_seconds,
                    "recovery_reason": recovery_reason,
                    "recovery_no_result_reads": qualified_reads,
                    # This marker describes the latest qualified read. A prior
                    # 404 must not force a new chat after the same chat becomes
                    # readable again.
                    "recovery_requires_new_conversation": requires_new_conversation,
                }
                if (current.get("status") == "unknown"
                        and current.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                        and current.get("upstream_outcome") is None
                        and recovery_reason == TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
                        and recovered_anchor.get("_upstream_terminal") is True
                        and isinstance(recovered_anchor.get(TURN_END_EVIDENCE_FIELD), dict)):
                    # Legacy sent receipts may omit this outcome. Normalize it
                    # only after validating this original turn's own end proof,
                    # so an exact saved successor can resolve product closure.
                    # The original stays UNKNOWN; no claim or result is erased.
                    changes["upstream_outcome"] = "unknown"
            elif (recovered or {}).get("status") == "queued":
                # Legacy multi-image recovery has saved every submitted slot.
                # Its unsent remainder competes in the original admission queue.
                changes = {**recovered, "error_code": None, "recovery_next_at": None,
                           "recovery_error_code": None, "recovery_phase": None, "finished_at": None}
            elif (recovered or {}).get("status") == "failed":
                changes = {
                    **recovered,
                    "finished_at": now,
                    "upstream_outcome": "completed",
                    "recovery_next_at": None,
                    "recovery_error_code": "CHAT_RESPONSE_NOT_TEXT",
                    "recovery_phase": "read_text_result",
                    "recovery_retry_after_seconds": None,
                    "recovery_reason": TextRecoveryReason.REQUEST_RESULT_NON_TEXT.value,
                    "recovery_retryable": False,
                    "recovery_requires_new_conversation": False,
                }
            else:
                changes = {
                    **(recovered or {}),
                    "status": "succeeded",
                    "upstream_outcome": "completed",
                    "recovery_retryable": False,
                    "finished_at": now,
                    "error_code": None,
                    "waiting": None,
                    "recovery_next_at": None,
                    "recovery_error_code": None,
                    "recovery_phase": None,
                    "recovery_retry_after_seconds": None,
                    "recovery_reason": None,
                    "recovery_requires_new_conversation": False,
                }
            if (current.get("_source") == "internal:listing" and current.get("_product_work_key")
                    and current.get("_route") == "chat" and current.get("_operation") == "text"
                    and current.get("_submission_started") is True
                    and "upstream_unfinished" not in current and "upstream_unfinished" not in changes
                    and ((changes.get("_upstream_terminal") is True
                          and changes.get("_turn_reserved") is False
                          and changes.get("recovery_reason") == TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
                          and isinstance(changes.get(TURN_END_EVIDENCE_FIELD), dict))
                         or (current.get("_confirmed_terminal_successor")
                             and changes.get("status") == "succeeded"
                             and changes.get("_upstream_terminal") is not False
                             and isinstance(changes.get("content"), str) and changes["content"].strip()))):
                # Both paths have passed the exact original-read validator.
                # Keep the terminal proof explicit for bounded continuation.
                changes["upstream_unfinished"] = False
            if (current.get("_stale_parent_result") and changes.get("status") == "succeeded"
                    and changes.get(TURN_END_EVIDENCE_FIELD)):
                changes.update(_upstream_terminal=True, upstream_unfinished=False)
            if missing_attempt:
                # The recovered branch belongs to the new private message ID.
                # Its request-parent cursor must not overwrite the original
                # submitted successor's historical cursor.
                changes.pop("request_parent_message_id", None)
                if not error_code or (recovered or {}).get("status") == "failed":
                    if late_original_scope is not None:
                        winner = recovered[TURN_END_EVIDENCE_FIELD]["request_message_id"]
                        source = "original" if winner == current["request_message_id"] else "previous"
                    else:
                        source = (missing_attempt.get("result_source")
                                  if missing_attempt.get("state") == "recovered" else "replacement")
                    changes["_missing_successor_resume"] = {
                        **missing_attempt, "state": "recovered", "recovered_at": now,
                        "result_source": source,
                    }
            if not error_code:
                changes["recovery_last_read_error"] = None
            recovery_view = self._missing_successor_recovery_receipt(current) or current
            observation = self._safe_result_observation(
                (recovered or {}).get("_original_result_observation"), recovery_view,
            )
            observed = bool(error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                            and recovery_reason == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                            and observation is not None)
            meaningful_observation = False
            if observed:
                meaningful_observation = self._record_result_observation(
                    current, recovery_view, observation, now, changes)
            if error_code == "UPSTREAM_OUTCOME_UNKNOWN" and recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value:
                # A completed external successor ends our foreground wait;
                # it does not authorize old-cursor continuation, archive,
                # capacity release, or adoption of that successor's result.
                changes.update(_result_last_checked_at=now,
                               _result_wait_ended_at=current.get("_result_wait_ended_at") or now)
            if error_code == "UPSTREAM_OUTCOME_UNKNOWN" and recovery_reason == TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value:
                # The original user turn was read successfully but has no
                # result yet. Keep this distinct from a failed/unavailable
                # read so the bounded same-session completion policy can
                # use its fresh cursor after the investigation window.
                changes["_result_last_checked_at"] = now
            # A later observation/failure must not leave an old branch proof
            # usable for archive. Deferred reads never reach this claim finish.
            successor_evidence = (
                (recovered or {}).get(COMPLETED_SUCCESSOR_EVIDENCE_FIELD)
                if error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                and recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value else None)
            if successor_evidence is not None:
                # `_safe_recovery_result` has just bound this evidence to the
                # original submitted turn and its immutable account/binding
                # identity.  The externally completed successor ends this
                # original foreground wait, but does not terminalize it or
                # authorize old-cursor continuation.  Persist that exact
                # boundary so a later advanced-session request can require an
                # explicit, verified False rather than treating legacy None
                # as safe.
                changes["upstream_unfinished"] = False
                changes[COMPLETED_SUCCESSOR_EVIDENCE_FIELD] = successor_evidence
            updated = {**current, **changes, "recovery_claim_id": None,
                       "recovery_claimed_at": None, "recovery_lease_until": None,
                       "updated_at": now}
            # Failing to fetch the document does not refute the previously
            # observed absence. Keep the failure and its own retry deadline.
            if (checked_both and error_code and completed_read_reason is None
                    and current.get("recovery_reason") == TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value):
                updated["recovery_reason"] = current["recovery_reason"]
            if (current.get("_attempt_reason") == "ORIGINAL_RESULT_INCOMPLETE"
                    and (successor_evidence is not None
                         or (recovered or {}).get("_upstream_terminal") is True
                         or not error_code and updated.get("status") in {"succeeded", "failed"})):
                # An explicit read has proved a different branch outcome.
                # The old incomplete budget must not bypass the existing
                # terminal/owned-successor capacity and closure predicates.
                # Unavailable reads and still-incomplete observations retain
                # the stop, including their ordinary retry-after evidence.
                updated.pop("_attempt_finished_at", None)
                updated.pop("_attempt_reason", None)
            incomplete_original = (observed and original_result_get_attempted is True
                                   and completed_read_reason == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                                   and observed_read_status == "running")
            resume_live_original = (
                incomplete_original and current.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
                and any(node["status"] in {"in_progress", "running", "pending", "queued"}
                        and node["end_turn"] is False for node in observation["nodes"])
            )
            if (current.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
                    and error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                    and original_result_get_attempted is True
                    and observed_read_status == "running"
                    and completed_read_reason == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value):
                # A later exact read sees the original turn still running.
                # Revoke the old local no-result qualification before a
                # registered child can reach its send edge. This read does not
                # reoccupy a foreground slot or rewrite the original outcome.
                updated.pop("_attempt_finished_at", None)
                updated.pop("_attempt_reason", None)
                updated["_result_last_checked_at"] = now
            if successor_evidence is None:
                updated.pop(COMPLETED_SUCCESSOR_EVIDENCE_FIELD, None)
            mismatch = completed_read_reason == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
            if ((current.get("_attempt_reason") == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
                 and (completed_read_reason or not error_code))
                    or (mismatch and current.get("status") == "unknown" and current.get("_attempt_reason")
                        in {"ORIGINAL_RESULT_NO_FINAL", "ORIGINAL_RESULT_INCOMPLETE"})):
                # An explicit recheck supplied a fresh observation. Never
                # carry an old mismatch into a live, advanced or saved turn.
                updated.pop("_attempt_reason", None)
                updated.pop("_attempt_finished_at", None)
            if (mismatch and error_code == "CONVERSATION_BINDING_MISMATCH"
                    and read_failure and read_failure.get("observed_parent_ref")
                    and self._bounded_chat_wait(updated) and updated.get("status") == "unknown"
                    and updated.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                    and updated.get("_submission_started") is True
                    and updated.get("upstream_outcome") in (None, "unknown")
                    and "_missing_successor_resume" not in updated and not updated.get("_attempt_finished_at")
                    and updated.get("_source") == "internal:listing" and updated.get("_product_work_key")
                    and updated.get("conversation_id") and not updated.get("_work_key")
                    and not any(updated.get(k) for k in (
                        "_upstream_terminal", "upstream_unfinished", "content", "result", "data"))):
                from services.advanced_session_successor import _idle
                if _idle(updated, now):
                    # The original user node was found under a different
                    # parent. Stop only this automatic read, never treat it
                    # as empty or relax the independent handoff predicate.
                    updated.update(_attempt_finished_at=now, _attempt_reason=completed_read_reason,
                                   _result_last_checked_at=now, recovery_next_at=None)
            if bounded_read_failure:
                # This claim completed an exact original-result GET and could
                # not read it. Preserve the first marker across later errors
                # and status-only running replies; neither is verified branch
                # progress and neither gets to restart a long wait.
                updated.setdefault("_result_read_capacity_released_at", now)
            elif (meaningful_observation
                  or updated.get("status") == "succeeded"
                  or updated.get("_upstream_terminal") is True
                  or (updated.get("status") == "failed"
                      and updated.get("error_code") == "CHAT_RESPONSE_NOT_TEXT")):
                # Only identity-safe original progress/first observation or an
                # authoritative terminal result takes the local slot back.
                updated.pop("_result_read_capacity_released_at", None)
            # A process can die after sending and persisting its cursor. Once
            # the original result is recovered, fence only its expired sending
            # lease; otherwise the stale execution flag prevents completion.
            # Keep a live or unverifiable lease and all original send evidence.
            old_claim_until = current.get("_claim_until")
            expired_execution = (
                current.get("_submission_started") is True
                and current.get("_executing") is True
                and isinstance(current.get("_claim_id"), str)
                and bool(current["_claim_id"])
                and type(old_claim_until) in (int, float)
                and math.isfinite(old_claim_until)
                and old_claim_until <= now
            )
            exact_no_final_read = bool(
                error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                and completed_read_reason == TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value
                and original_result_get_attempted is True
                and observed_read_status == "unknown"
                and updated.get("status") == "unknown"
                and updated.get("upstream_outcome") == "unknown"
                and updated.get("_submission_started") is True
                and updated.get("_source") == "internal:listing"
                and isinstance(updated.get("_product_work_key"), str)
                and bool(updated["_product_work_key"])
                and not updated.get("_work_key")
                and not any(updated.get(key) for key in (
                    "content", "result", "data", "_completion", "_completion_of",
                    "_recovery_paused", "_recovery_suppressed"))
            )
            if ((updated.get("status") == "succeeded" or observed or exact_no_final_read)
                    and expired_execution):
                # The current recovery claim completed a fresh, validated
                # original-result observation after the sender's lease expired.
                # Fence that stale local executor; retain UNKNOWN and every
                # original identity/result-recovery anchor.
                updated.update(_claim_id=None, _claim_until=None, _executing=False)
            if self._recovered_original_final_retires_turn(
                    current, updated, recovered, expired_execution=expired_execution):
                # The bound reader proved the exact submitted user branch
                # reached one terminal final.  Retire only this completed
                # original turn; a live sender, pause, successor recovery, or
                # non-final observation remains protected above.
                self._release_verified_original_turn(updated)
            elif (not error_code and current.get("_executing") is True
                  and not expired_execution):
                marker = self._recovered_final_sender_marker(updated, recovered)
                if marker is not None:
                    updated["_recovered_final_sender"] = marker
            if exact_no_final_read and updated.get("_executing") is False:
                claim_until = updated.get("_claim_until")
                claim_expired = (updated.get("_claim_id") is None and claim_until is None
                    or isinstance(updated.get("_claim_id"), str)
                    and type(claim_until) in (int, float) and math.isfinite(claim_until)
                    and claim_until <= now)
                if claim_expired:
                    # End only the local wait after one completed exact branch
                    # read. The old upstream outcome and original result stay
                    # UNKNOWN and independently readable. A new physical
                    # session still needs the listing handoff's PW/identity,
                    # account, unique child, and send-edge checks.
                    updated.update(_turn_reserved=False,
                                   _attempt_finished_at=now,
                                   _attempt_reason="ORIGINAL_RESULT_NO_FINAL",
                                   recovery_next_at=None)
                    updated.pop("_claim_id", None)
                    updated.pop("_claim_until", None)
            self._end_execution_wait(updated, now, observed=observed)
            self._end_no_final_recovery(updated, now)
            self._end_stalled_incomplete_recovery(updated, now)
            dependent = current.get("_dependent_original_read")
            dependent_read = isinstance(dependent, dict) and dependent.get("claim_id") == claim_id
            lookup = current.get("_listing_original_read")
            program_read = isinstance(lookup, dict) and lookup.get("claim_id") == claim_id
            if (error_code and updated.get("_attempt_reason") in self._BOUNDED_RECOVERY_STOPS.values()
                    and recovery_reason in self._BOUNDED_RECOVERY_STOPS
                    and not (program_read and lookup.get("pending") is True)
                    and (updated.get("_attempt_reason") != "ORIGINAL_RESULT_INCOMPLETE" or observed)):
                updated["recovery_next_at"] = None
            if program_read:
                # Charge only a completed, identity-bound observation. Local
                # failures retain the original interval and normal retry delay.
                valid_observation = (
                    original_result_get_attempted is True
                    and ((not error_code and observed_read_status in {"succeeded", "failed"})
                         or error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                         and completed_read_reason == TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value
                         and observed_read_status == "unknown"
                         and isinstance(recovered, dict)
                         and recovered.get("conversation_id") == current.get("conversation_id")
                         or incomplete_original)
                    or error_code == "CONVERSATION_BINDING_MISMATCH"
                    and completed_read_reason == TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value
                    and read_failure is None
                )
                updated["_listing_original_read"] = {
                    "checks": lookup["checks"] + int(bool(valid_observation)),
                    "at": now if valid_observation else lookup["at"], "claim_id": claim_id,
                }
                if lookup.get("checked_both") is True or (checked_both and valid_observation):
                    updated["_listing_original_read"]["checked_both"] = True
                if (incomplete_original and current.get("_attempt_reason") == "ORIGINAL_RESULT_INCOMPLETE"
                        and updated.get("status") == "unknown" and updated.get("upstream_outcome") == "unknown"
                        and self._original_answer_grew(current, observation)):
                    # The proof of a stalled answer is obsolete. Keep the same
                    # request, read budget and backoff, and let its reader finish.
                    updated.pop("_attempt_finished_at", None)
                    updated.pop("_attempt_reason", None)
                elif updated.get("upstream_outcome") == "unknown" and not resume_live_original:
                    # Preserve the stopped turn, but keep its retry-after.
                    updated.update(_attempt_finished_at=current["_attempt_finished_at"],
                                   _attempt_reason=current["_attempt_reason"])
            if dependent_read and updated.get("upstream_outcome") == "unknown":
                # This one dependent-triggered GET must not restart the old
                # automatic read loop even if it observed a running branch.
                updated.update(_attempt_finished_at=dependent["attempt_finished_at"],
                               _attempt_reason=dependent["attempt_reason"], recovery_next_at=None)
            # Empty-response recovery is part of the original logical task.
            # A dependent-triggered observational read never creates a child.
            if (not dependent_read and not program_read and getattr(self.admission, "generation_completion", None) is not None
                    and not updated.get("_completion_of")
                    and not updated.get("_completion") and self._verified_retryable_empty(updated)
                    and not updated.get("_recovery_suppressed")):
                updated["_completion"] = {"state": "checking_original", "started_at": now,
                    "allow_unconfirmed_retry": False, "max_extra_requests": 1, "next_at": now,
                    "automatic_empty_retry": True}
            if updated.get(RECOVERY_CONVERSATION_SCAN_FIELD) == {} or not error_code:
                updated.pop(RECOVERY_CONVERSATION_SCAN_FIELD, None)
            self.store.update_text_result(db, owner, request_id, updated, expected=row[0])
            if (scheduled_recovery and not dependent_read and not program_read
                    and original_result_get_attempted and observed_read_status == "unknown"
                    and error_code == "UPSTREAM_OUTCOME_UNKNOWN"
                    and recovery_reason == TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
                    and current.get("_source") == "internal:listing" and current.get("_product_work_key")
                    and not current.get("_public_session_ref") and isinstance(recovered, dict)):
                from services.confirmed_terminal_attempt import blocked_text_successor
                child = blocked_text_successor(self.store, db, owner, updated, recovered, now)
                if child:
                    self._requeue_known_unsent(db, owner, child["request_id"], child)
            return self._public(updated)

    def _update_recovery_claim(self, owner, receipt, **changes):
        with self.store.transaction() as db:
            request_id = receipt["request_id"]
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            current = json.loads(row[0]) if row else {}
            if not current.get("recovery_claim_id") or current["recovery_claim_id"] != receipt.get("recovery_claim_id"):
                raise AdmissionLost("original image recovery claim changed")
            current.update(changes, updated_at=self._now())
            self.store.update_text_result(db, owner, request_id, current)
            return current

    def set_public_session_archived(self, owner: str, request_id: str, archived: bool) -> dict[str, object]:
        """Change one completed owner session by its original final request ID."""
        with self._db() as db:
            receipt = self.store.read_receipt(db, "text", owner, request_id)
            if not receipt or receipt.get("route") != "chat" or not receipt.get("_public_session_ref"):
                raise ConversationBindingError("product session not found", code="CHAT_REQUEST_NOT_FOUND")
            if receipt.get("status") != "succeeded" or db.execute(
                "SELECT 1 FROM requests WHERE owner=? AND json_extract(receipt,'$._previous_request_id')=? LIMIT 1",
                (owner, request_id),
            ).fetchone():
                raise ConversationBindingError("product session is not complete", code="CHAT_SESSION_NOT_TERMINAL")
            required = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                        "conversation_id", "parent_message_id")
            if any(not isinstance(receipt.get(key), str) or not receipt[key] for key in required):
                raise ConversationBindingError("original conversation cursor unavailable", code="CHAT_SESSION_UNCONFIRMED")
        conversation_binding_service.set_archived(receipt, archived)
        return {"request_id": request_id, "archived": archived,
                "conversation": {"client_conversation_id": receipt["_public_session_ref"], "protocol": "sequential-v1"}}

    def archive_public_session(self, owner: str, request_id: str) -> dict[str, object]:
        return self.set_public_session_archived(owner, request_id, True)

    def archive_product_work(self, owner, request_id, archived):
        """Archive the original bound conversation under its durable parent guard."""
        from services.request_context import current_archive_guard
        from services.work_lifecycle import WorkLifecycleError
        guard = current_archive_guard.get()
        if guard is None or archived is not True:
            raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_GUARD_REQUIRED")
        guard()
        with self._db() as db:
            receipt = self.store.read_receipt(db, "text", owner, request_id)
            from services.text_account_handoff import stopped_gallery_send, exhausted_listing_handoff_failure
            stopped = False
            if receipt and stopped_gallery_send(receipt, self._now()):
                parent = self.store.runtime(db, receipt.get("_product_work_key"))
                if parent and parent.get("state") == "closing" and parent.get("outcome") == "failed":
                    chain = exhausted_listing_handoff_failure(self.store, db, parent, self._now())
                    stopped = bool(chain and chain[-1] == request_id)
                if not stopped or not archived:
                    raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_CURSOR_UNAVAILABLE")
        required = ("_product_work_key", "provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id", "request_message_id" if stopped else "parent_message_id")
        if not receipt or any(not receipt.get(k) for k in required):
            raise WorkLifecycleError("PRODUCT_WORK_ARCHIVE_CURSOR_UNAVAILABLE")
        manual = self._manual_result(receipt)
        # Do not rewrite the UNKNOWN original.  The durable manual adoption is
        # a separately fenced head; set_archived rechecks this exact cursor
        # before the irreversible archive PATCH.
        cursor_receipt = ({**receipt, "parent_message_id": manual["parent_message_id"]}
                          if manual is not None else receipt)
        conversation_binding_service.set_archived(cursor_receipt, archived, **({"gallery_chain": ()} if stopped else {}))
        return {"request_id": request_id, "conversation_id": receipt["conversation_id"], "archived": archived}

    def restore_public_session(self, owner: str, request_id: str) -> dict[str, object]:
        return self.set_public_session_archived(owner, request_id, False)

    def _ordinary_cancellation(self, db, owner, request_id, digest, receipt):
        """Derive the opt-in context or revalidate an already committed withdrawal."""
        from services.durable_forward import dispatch_model
        from services.product_work import _cancel_unsent_eligible
        from services.task_store import _send_hold_eligible

        if (receipt.get("_source") != "internal:listing"
                or receipt.get("_scheduling_owner", "internal:listing") != "internal:listing"
                or receipt.get("request_id") != request_id
                or not isinstance(receipt.get("request_message_id"), str) or not receipt["request_message_id"].strip()
                or receipt.get("_executing", False) is not False
                or receipt.get("upstream_submission_started", False) is not False
                or receipt.get("_upstream_terminal", False) is not False
                or any(receipt.get(k) for k in ("_send_hold", "_product_work", "_product_work_key",
                    "_product_unsent_cancelled", "_retry_unsent_of", "_derived_input",
                    "_text_account_handoff", "_text_account_successor", "_superseded_by_request_id",
                    "_account_resource", "_editable_task_id", "_public_route",
                    "manual_result", COMPLETED_SUCCESSOR_EVIDENCE_FIELD))):
            return {}
        cancelled = receipt.get("status") == "cancelled"
        proof = receipt.get("_ordinary_cancelled_unsent")
        original = receipt
        if cancelled:
            if (not isinstance(proof, dict) or receipt.get("error_code") != "TEXT_REQUEST_CANCELLED_UNSENT"
                    or receipt.get("upstream_outcome") != "not_sent" or receipt.get("upstream_unfinished") is not False):
                return {}
            original = {**receipt, "status": "queued", "error_code": None}
        elif "_ordinary_cancelled_unsent" in receipt:
            return {}
        try:
            if (not _send_hold_eligible(original) or not _cancel_unsent_eligible(original)
                    or len(original["_execution_timeline"]) != 1):
                return {}
            try:
                body = self.store.load_input(original["_input_ref"])
            except OSError as exc:
                # A bad reference, unsafe path or invalid contents cannot grant
                # permission. Only an interrupted read is temporarily undecided.
                if (isinstance(exc, (TimeoutError, InterruptedError, BlockingIOError))
                        or exc.errno in (errno.EIO, errno.EBUSY, errno.ESTALE, errno.EMFILE, errno.ENFILE)):
                    raise OrdinaryInputReadUnavailable from None
                return {}
            if (not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]
                    or any(body.get(k) for k in ("product_work", "supersedes_request_id", "derived_input",
                                                 "retry_unsent_request_id", "_work_key", "_previous_request_id"))
                    or not self._bound_workbench_retained_input(owner, request_id, digest, original, body)
                    or original.get("model") != dispatch_model(body)
                    or any(original.get(k) != body["parent_message_id"] for k in
                           ("parent_message_id", "request_parent_message_id"))):
                return {}
        except (OSError, ValueError, KeyError, TypeError, ConversationBindingError):
            return {}
        if self.store.has_text_dependent(db, owner, request_id):
            return {}
        binding = {key: body[key] for key in ("provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id", "parent_message_id")}
        common = {"request_hash": digest, "source": original["_source"], "reason": "independent_stage_replacement"}
        if not cancelled:
            return {"cancel_unsent_context": {**common, "expected_binding": binding}}
        at = proof.get("cancelled_at")
        if (type(at) not in (float, int) or not math.isfinite(at) or at <= 0
                or proof != {**common, "request_id": request_id, "binding": binding, "cancelled_at": at,
                             "code": "TEXT_REQUEST_CANCELLED_UNSENT", "upstream_outcome": "not_sent"}):
            return {}
        return {"cancelled_unsent": proof}

    def cancel_ordinary_unsent(self, owner, request_id, *, source, mode, expected_request_hash, expected_binding, reason):
        """Serialize with the original claim. A lost acknowledgement reuses the same receipt."""
        with (self.store.transaction() if mode == "apply" else self._db()) as db:
            if mode != "apply":
                db.execute("BEGIN")
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, request_id)).fetchone()
            if not row or source != "internal:listing":
                raise ConversationBindingError("request not found", code="TASK_NOT_FOUND")
            digest, raw = row
            receipt = json.loads(raw)
            if (digest != expected_request_hash or not isinstance(expected_binding, dict)
                    or any(receipt.get(key) != value for key, value in expected_binding.items())):
                raise ConversationBindingError("ordinary request changed or ineligible",
                                               code="TEXT_REQUEST_NOT_CANCELLABLE")
            state = self._ordinary_cancellation(db, owner, request_id, digest, receipt)
            proof = state.get("cancelled_unsent")
            context = proof or state.get("cancel_unsent_context")
            if (not context or mode not in ("dry-run", "apply") or context["reason"] != reason
                    or context["binding" if proof else "expected_binding"] != expected_binding):
                raise ConversationBindingError("ordinary request changed or ineligible",
                                               code="TEXT_REQUEST_NOT_CANCELLABLE")
            if not proof and mode == "dry-run":
                return {"request_id": request_id, "status": receipt["status"], "cancel_unsent": {
                    "mode": mode, "eligible": True, "expected_request_hash": digest,
                    "expected_binding": expected_binding, "reason": reason}}
            if not proof:
                now = self._now()
                if type(now) not in (int, float) or not math.isfinite(now) or now <= 0:
                    raise ConversationBindingError("invalid cancellation time", code="TEXT_REQUEST_NOT_CANCELLABLE")
                proof = {"request_id": request_id, "request_hash": digest, "source": source,
                         "binding": expected_binding, "reason": reason, "cancelled_at": now,
                         "code": "TEXT_REQUEST_CANCELLED_UNSENT", "upstream_outcome": "not_sent"}
                receipt.pop("waiting", None)
                receipt.update(status="cancelled", error_code=proof["code"], upstream_outcome="not_sent",
                               upstream_unfinished=False, updated_at=now, _ordinary_cancelled_unsent=proof)
                self.store.write_receipt(db, "text", owner, request_id, receipt)
            return {"request_id": request_id, "status": "cancelled", "cancelled_unsent": proof}

    def read_snapshot(self, owner: str, request_id: str, *, _deferred_original_read=False,
                      _deferred_diagnostic=None, include_manual_result=False, include_cancel_unsent_context=False):
        """Return the persisted original without joining its recovery work.

        PoolAdmission owns automatic original-result recovery independently of
        HTTP polling. In particular, UNKNOWN and failed snapshots must neither
        acquire the writer lock nor claim an upstream read or reopen a stopped
        attempt. Explicit recovery keeps using read/recover below.
        """
        with self._db() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, request_id)).fetchone()
            if row is None:
                return {"request_id": request_id, "status": "not_found"}
            receipt = json.loads(row[1])
            # Match ``read``'s strictly evidenced native-Codex rejection
            # projection without changing the stored original. Snapshot is an
            # observational GET: the predicate may read the retained empty
            # wire file, but it never claims recovery or writes this receipt.
            now = self._now()
            self._correct_historical_codex_request_rejection(receipt, now)
            result = self._local_read_projection(db, owner, row[0], receipt, now)
            if include_cancel_unsent_context and include_manual_result:
                result.update(self._ordinary_cancellation(db, owner, request_id, row[0], receipt))
            if include_manual_result:
                result["manual_result"] = self._manual_result(receipt)
            if (_deferred_original_read and self._normal_sent_chat_result_recovery(receipt)
                    and not receipt.get("_recovery_paused") and not receipt.get("_recovery_suppressed")
                    and self._recovery_due(receipt, now)):
                result["recovery_deferred"] = True
                # This describes only the admission decision for this GET.
                # Never persist it or infer an upstream outcome from it.
                observed = _deferred_diagnostic if isinstance(_deferred_diagnostic, dict) else {}
                reason = observed.get("reason")
                # The private admission caller supplies only fixed local reason
                # strings; a second list here would silently hide new reasons.
                if isinstance(reason, str) and reason:
                    result["recovery_deferred_reason"] = reason
                due_ms = observed.get("read_due_in_ms")
                if (type(due_ms) is int and due_ms >= 0
                        and reason in {"fifo_not_head", "clock_not_due"}):
                    result["recovery_read_due_in_ms"] = due_ms
            return result

    def recover_manual_followup(
        self, owner: str, request_id: str, *, provider_binding_id: str,
        provider_account_identity: str, client_conversation_id: str,
        source_request_message_id: str = "", source_message_id: str = "",
    ) -> dict[str, object]:
        """Persist one user-authorized later text result beside an UNKNOWN root.

        Network observation is deliberately outside the SQLite transaction;
        the final writer rechecks the immutable original identity and outcome.
        This keeps an original final (or another adopted source) authoritative.
        """
        supplied = tuple(str(value or "").strip() for value in (
            provider_binding_id, provider_account_identity, client_conversation_id,
        ))
        if not all(supplied):
            raise ConversationBindingError("complete conversation authority is required",
                                           code="CHAT_MANUAL_RECOVERY_AUTHORITY_REQUIRED")
        expected_user = str(source_request_message_id or "").strip()
        expected_final = str(source_message_id or "").strip()
        with self.store.transaction() as db:
            original = self.store.read_receipt(db, "text", owner, request_id)
            if original is None:
                raise ConversationBindingError("request not found", code="CHAT_REQUEST_NOT_FOUND")
            stored = tuple(str(original.get(key) or "").strip() for key in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
            ))
            existing = self._manual_result(original)
            if existing is not None:
                if ((not expected_user or expected_user == existing["source_request_message_id"])
                        and (not expected_final or expected_final == existing["source_message_id"])
                        and stored == supplied):
                    return {"request_id": request_id, "original_status": self._manual_original_status(original),
                            "manual_result": existing}
                raise ConversationBindingError("a different manual follow-up is already adopted",
                                               code="CHAT_MANUAL_RECOVERY_CONFLICT")
            if original.get("status") == "succeeded":
                return {"request_id": request_id, "original_status": "succeeded", "manual_result": None}
            if stored != supplied:
                raise ConversationBindingError("conversation authority does not match the original request",
                                               code="CONVERSATION_BINDING_MISMATCH")
            if not self._manual_recovery_eligible(original):
                raise ConversationBindingError("original request is not eligible for manual follow-up adoption",
                                               code="CHAT_MANUAL_RECOVERY_NOT_ELIGIBLE")
            expected = {key: original.get(key) for key in (
                "status", "upstream_outcome", "content", "request_message_id", "request_parent_message_id",
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id",
            )}

        source = conversation_binding_service.read_manual_text_followup(
            original,
            provider_binding_id=supplied[0], provider_account_identity=supplied[1],
            client_conversation_id=supplied[2], source_request_message_id=expected_user,
            source_message_id=expected_final,
        )
        with self.store.transaction() as db:
            current = self.store.read_receipt(db, "text", owner, request_id)
            if current is None:
                raise ConversationBindingError("request not found", code="CHAT_REQUEST_NOT_FOUND")
            existing = self._manual_result(current)
            if existing is not None:
                if (existing["source_request_message_id"] == source["source_request_message_id"]
                        and existing["source_message_id"] == source["source_message_id"]):
                    return {"request_id": request_id, "original_status": self._manual_original_status(current),
                            "manual_result": existing}
                raise ConversationBindingError("a different manual follow-up is already adopted",
                                               code="CHAT_MANUAL_RECOVERY_CONFLICT")
            if current.get("status") == "succeeded":
                return {"request_id": request_id, "original_status": "succeeded", "manual_result": None}
            if (not self._manual_recovery_eligible(current)
                    or any(current.get(key) != value for key, value in expected.items())):
                raise ConversationBindingError("original request changed during manual recovery",
                                               code="CHAT_MANUAL_RECOVERY_CHANGED")
            if self._manual_source_is_owned_elsewhere(self.store, db, owner, request_id, current, source):
                raise ConversationBindingError("manual follow-up belongs to another Provider request",
                                               code="CHAT_MANUAL_RECOVERY_OWNED_SOURCE")
            manual_result = {
                "status": "succeeded", "source": "manual_followup", "original_request_id": request_id,
                "provider_binding_id": supplied[0], "provider_account_identity": supplied[1],
                "client_conversation_id": supplied[2], "conversation_id": source["conversation_id"],
                "source_request_message_id": source["source_request_message_id"],
                "source_message_id": source["source_message_id"],
                "parent_message_id": source["parent_message_id"], "content": source["content"],
                "adopted_at": self._now(),
            }
            # One atomic receipt write: a disk failure leaves no adopted claim
            # and does not change the original UNKNOWN status/result.
            updated = dict(current)
            updated["manual_result"] = manual_result
            self.store.write_receipt(db, "text", owner, request_id, updated)
            return {"request_id": request_id, "original_status": self._manual_original_status(current),
                    "manual_result": manual_result}

    def _local_read_projection(self, db, owner, request_hash, receipt, now):
        result = self._public_with_product_cancellation(db, owner, request_hash, receipt)
        # Keep the existing known-unsent eligibility advertisement. Its local
        # input/predecessor proof is observational; the explicit resume endpoint
        # still revalidates it under a writer before admitting any work.
        if self.admission is not None and (
                self._known_unsent_category_successor(receipt, now)
                or self._known_unsent_no_final_successor(receipt, now)
                or self._known_unsent_incomplete_successor(receipt, now)):
            try:
                self._validated_unsent_successor_input(db, owner, request_hash, receipt, now)
                result.update(bound_successor_resume_retryable=True, upstream_outcome="not_submitted",
                              upstream_submission_started=False)
            except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
                pass
        if self.admission is not None and self._exhausted_unsent_no_final_successor(
                self.store, db, owner, request_hash, receipt, now):
            # Observation only. The original may still yield a late result;
            # this never permits another send or changes either receipt.
            result["bound_successor_resume_exhausted"] = True
        if receipt.get("error_code") == "CHAT_ACCOUNT_HANDOFF_INVALID":
            from services.text_account_handoff import (
                failed_review_resume_at, resumable_failed_handoff, review_handoff, validate)
            resumed_at = failed_review_resume_at(receipt, now)
            if resumed_at is not None:
                result["handoff_unsent_failed_resume_at"] = resumed_at
            elif (self.admission is not None and resumable_failed_handoff(receipt, now)
                  and review_handoff(receipt)):
                try:
                    validate(self.store, db, owner, receipt, now)
                except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
                    pass
                else:
                    result["handoff_unsent_resume_eligible"] = True
        return result

    @staticmethod
    def _exhausted_unsent_no_final_shape(receipt, now):
        """Prove the one-use, still-unsent failure without consulting its root."""
        timeline = receipt.get("_execution_timeline")
        failure = receipt.get("_bound_successor_resume_failure")
        prior_timeline = failure.get("_execution_timeline") if isinstance(failure, dict) else None
        if (type(receipt.get("_bound_successor_resume_count")) is not int
                or receipt["_bound_successor_resume_count"] != 1
                or not isinstance(prior_timeline, list) or not prior_timeline
                or not isinstance(timeline, list) or len(timeline) != len(prior_timeline) + 2
                or timeline[:len(prior_timeline)] != prior_timeline
                or not all(isinstance(item, dict) for item in timeline[-2:])
                or [item.get("stage") for item in timeline[-2:]] !=
                   ["known_unsent_successor_resumed", "execution_claimed"]
                or failure.get("status") != "failed"
                or failure.get("error_code") != "CHAT_SUPERSEDE_CURSOR_CHANGED"
                or failure.get("upstream_outcome") != "not_sent"
                or not TextTaskService._known_unsent_no_final_successor({
                    **receipt, "_execution_timeline": prior_timeline,
                    "_bound_successor_resume_count": 0,
                }, now)):
            return False
        return True

    @staticmethod
    def _exhausted_unsent_no_final_successor(store, db, owner, request_hash, receipt, now):
        """Project a proved one-use, still-unsent plain no-final child."""
        if not TextTaskService._exhausted_unsent_no_final_shape(receipt, now):
            return False
        original_id = receipt.get("_supersedes_request_id")
        if (not isinstance(original_id, str) or not original_id
                or not all(isinstance(receipt.get(k), str) and receipt[k]
                           for k in ("request_id", "request_message_id", "_input_ref"))):
            return False
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, original_id)).fetchone()
        if not row or receipt.get("_supersedes_input_hash") != row[0]:
            return False
        original = json.loads(row[1])
        from services.advanced_session_successor import _idle
        if (original.get("status") not in {"unknown", "failed"}
                or original.get("upstream_outcome") != "unknown"
                or not _idle(original, now)
                or not TextTaskService._no_final_successor_source(original, now)
                or not TextTaskService._strict_successor_sequence(original, receipt)
                or not TextTaskService._supersede_order_link(original, receipt)
                or original.get("_product_work_key") != receipt.get("_product_work_key")):
            return False
        try:
            body = store.load_input(receipt["_input_ref"])
            return TextTaskService._submission_identity(owner, body) == (receipt["request_id"], request_hash)
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            return False

    def _review_recheck_input(self, owner, request_id, request_hash, receipt):
        """Build a transient comparison for an explicitly re-read, already sent review."""
        work = receipt.get("_product_work")
        if (receipt.get("_attempt_reason") != TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
                or receipt.get("_source") != "internal:listing" or not isinstance(work, dict)
                or work.get("step_ref") != "direct-listing.content.main-image-review:" + request_id
                or receipt.get("_submission_started") is not True or receipt.get("status") != "unknown"
                or receipt.get("upstream_outcome") not in {None, "unknown"}
                or receipt.get("upstream_unfinished") or receipt.get("_executing")
                or receipt.get("content") or receipt.get("manual_result")):
            return None
        try:
            body = self.store.load_input(receipt["_input_ref"])
            if not self._bound_workbench_retained_input(owner, request_id, request_hash, receipt, body):
                return None
            return self._review_message_identity(body)
        except (ConversationBindingError, OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def _review_message_identity(self, body, *, gallery=False):
        from urllib.parse import urlsplit
        import re
        from services.protocol.conversation import message_text

        try:
            message, = body["messages"]
            content = message["content"]
            if gallery and message["role"] == "user" and isinstance(content, str) and content.strip():
                return content, []
            if message["role"] != "user" or not isinstance(content, list):
                return None
            text = message_text(content)
            images = []
            for part in content:
                if part["type"] == "text" and isinstance(part["text"], str):
                    continue
                if part["type"] != "image_url":
                    return None
                url = part["image_url"]
                url = url["url"] if isinstance(url, dict) else url
                if url.startswith("data:image/"):
                    images.append(hashlib.sha256(self._inline_image_bytes(part)[0]).hexdigest())
                else:
                    # Workbench names the generated main image after the encoded
                    # bytes' SHA-256. Never refetch a URL from retained input.
                    parsed = urlsplit(url)
                    match = re.fullmatch(
                        r"/ozon/fast-listing/generated-main-images/[^/]+/[^/]+/([a-f0-9]{64})[.](?:png|jpg|webp)",
                        parsed.path)
                    if images or not match or parsed.scheme != "https" or not parsed.netloc:
                        return None
                    images.append(match[1])
            return (text, images) if text.strip() and images else None
        except (ConversationBindingError, OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def read(self, owner: str, request_id: str, *, allow_unrecoverable_retry: bool = False,
             _explicit_ended_recheck: bool = False, _explicit_recovery: bool = False,
             _initial_snapshot=None, _scheduled_recovery=False, _dependent_waiting_id=None):
        from services.pool_admission import unknown_text_result
        recovery_claim = None
        recovery_target = None
        late_read_scope = None
        stale_copy_scope = None
        now = self._now()
        # Queued originals and saved answers that need no maintenance can be
        # projected without competing with admission for the SQLite writer
        # lock. Any recovery or completed-lease cleanup still rereads under
        # the existing write transaction before changing the receipt.
        snapshot = _initial_snapshot
        if snapshot is None:
            with self._db() as db:
                snapshot = db.execute(
                    "SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id),
                ).fetchone()
        if snapshot:
            receipt = json.loads(snapshot[1])
            if _scheduled_recovery and self._gallery_read_pending(receipt) and self._recovery_due(receipt, now):
                return self._recover_registered_gallery(owner, request_id, snapshot[0], receipt)
            if (_explicit_recovery and _explicit_ended_recheck and not allow_unrecoverable_retry
                    and receipt.get("error_code") == "CHAT_SUPERSEDE_CURSOR_CHANGED"
                    and (self._public_not_submitted(receipt) or self._gallery_read_pending(receipt, stopped=True))):
                return self._recover_registered_gallery(owner, request_id, snapshot[0], receipt)
            compatibility_recheck = self._completed_reserved_original_recheck(receipt, now)
            completed = (receipt.get("status") == "succeeded"
                         and isinstance(receipt.get("content"), str) and bool(receipt["content"].strip())
                         # Probe a copy: an eligible cleanup must be persisted
                         # transactionally below, never only in the response.
                         and not self._retire_completed_recovery_claim(dict(receipt), now))
            if self._queued_read_snapshot(receipt) or (completed and not compatibility_recheck
                    and not (_explicit_ended_recheck and self._stale_copy_cursor(receipt))):
                if receipt.get("_product_unsent_cancelled"):
                    return self.read_snapshot(owner, request_id)
                return self._public(receipt)
        with ExitStack() as writer:
            try:
                db = writer.enter_context(self.store.transaction())
            except sqlite3.OperationalError as exc:
                # Only a busy entry is a proven no-lease/no-read response.
                if _explicit_recovery and sqlite_writer_busy(exc):
                    raise TextRecoveryLeaseBusy() from exc
                raise
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if row:
                previous = json.loads(row[0])
                listing_check = None
                if _scheduled_recovery and previous.get("_listing_program") and previous.get("_attempt_finished_at"):
                    from services.listing_program import due_program_original
                    listing_check = due_program_original(self.store, db, owner, request_id, previous, now)
                if _dependent_waiting_id is not None:
                    from services.pool_admission import dependent_waiting_child
                    if dependent_waiting_child(self.store, db, owner, previous, now, _dependent_waiting_id) != _dependent_waiting_id:
                        return self._public(previous)
                corrected = self._correct_historical_model_not_found(previous, now)
                if not corrected:
                    corrected = self._correct_historical_codex_request_rejection(previous, now)
                ended_wait = False if corrected else self._end_execution_wait(previous, now)
                stopped_incomplete = self._end_stalled_incomplete_recovery(previous, now)
                if corrected or self._end_no_final_recovery(previous, now) or stopped_incomplete or ended_wait:
                    self.store.update_text_result(db, owner, request_id, previous)
                    row = (json.dumps(previous),)
                if self._retire_completed_recovery_claim(previous, now):
                    self.store.update_text_result(db, owner, request_id, previous, expected=row[0])
                    row = (json.dumps(previous),)
                if self._retire_expired_saved_listing_final(previous, now):
                    self.store.update_text_result(db, owner, request_id, previous, expected=row[0])
                    return self._public(previous)
                if previous.get("_recovery_suppressed") is True:
                    # An explicit operator stop preserves the original
                    # receipt and makes reads observational until the marker is
                    # removed. Never claim or reissue this UNKNOWN here.
                    row = (json.dumps(previous),)
                elif (previous["status"] == "failed"
                        and previous.get("error_code") == "CONVERSATION_BINDING_UNAVAILABLE"
                        and not previous.get("conversation_id") and not previous.get("parent_message_id")
                        and ((previous.get("provider_binding_id") and previous.get("provider_account_identity"))
                             or (not previous.get("provider_binding_id") and not previous.get("provider_account_identity")))):
                    # This legacy failure occurred after selecting an account
                    # but before obtaining its text token / sending a turn.
                    # A pre-binding failure has neither identity field; it is
                    # equally known-not-submitted and can reuse this receipt.
                    # Keep the same request hash and message id for recovery.
                    previous = {**previous, "status": "not_started", "updated_at": now}
                    self.store.update_text_result(db, owner, request_id, previous)
                    row = (json.dumps(previous),)
                if (previous.get("_recovery_suppressed") is not True
                        and previous["status"] == "queued" and previous["boot"] != self.boot and not previous.get("_input_ref")):
                    # The atomic running claim never happened. Preserve identity
                    # and wait for the caller to supply the exact original body.
                    previous = {**previous, "status": "not_started", "updated_at": now}
                    self.store.update_text_result(db, owner, request_id, previous)
                    row = (json.dumps(previous),)
                if (previous.get("_recovery_suppressed") is not True
                        and previous["status"] == "running" and previous["boot"] != self.boot and not previous.get("_claim_id")):
                    # Another process/restart cannot establish that the original
                    # write failed. Preserve its cursor and make the receipt
                    # eligible for the read-only recovery path.
                    previous = {**previous, "status": "unknown", "error_code": "CONVERSATION_OUTCOME_UNKNOWN", "updated_at": now}
                    self.store.update_text_result(db, owner, request_id, previous)
                    row = (json.dumps(previous),)
                completion = previous.get("_completion") or {}
                # A caller can recheck an original after repairing a failed
                # read. Keep the ended attempt and automatic query stop; this
                # grants one ordinary, paced read, never a generation retry.
                completion_recheck = bool(
                    _explicit_ended_recheck and previous.get("_attempt_finished_at")
                    and previous.get("_attempt_reason") == "COMPLETION_ORIGINAL_READ_UNAVAILABLE"
                    and isinstance(completion, dict) and completion.get("state") == "needs_attention"
                    and completion.get("reason") == "COMPLETION_ORIGINAL_READ_UNAVAILABLE"
                    and not completion.get("replacement_id") and not completion.get("selected_id")
                    and not previous.get("_completion_of")
                )
                compatibility_final_recheck = self._completed_reserved_original_recheck(previous, now)
                no_final_recheck = bool(
                    (_explicit_ended_recheck or _dependent_waiting_id is not None) and previous.get("_attempt_finished_at")
                    and (previous.get("_attempt_reason") in self._BOUNDED_RECOVERY_STOPS.values()
                         or previous.get("_attempt_reason") == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value)
                    and not previous.get("_completion") and not previous.get("_completion_of")
                )
                ended_recheck = completion_recheck or no_final_recheck or listing_check is not None
                if _explicit_ended_recheck and self._stale_copy_cursor(previous):
                    stale_copy_scope = self._stale_copy_scope(db, owner, request_id, previous)
                # A damaged resend marker cannot establish which user node to
                # read. Do not silently fall back to treating it as a first send.
                broken_resend = (listing_check is not None and previous.get("_missing_successor_resume") is not None
                                 and self._missing_successor_attempt(previous) is None)
                if (previous.get("_recovery_suppressed") is not True
                        and not broken_resend
                        and previous.get("_recovery_paused") is not True
                        and (not previous.get("_attempt_finished_at") or ended_recheck
                             or compatibility_final_recheck)
                        and (unknown_text_result(previous) or compatibility_final_recheck or stale_copy_scope)
                        and previous.get("request_message_id")
                        and previous.get("provider_binding_id")
                        and previous.get("provider_account_identity")
                        and self._recovery_due(previous, now)):
                    attempt = int(previous.get("recovery_attempt", 0)) + 1
                    claim_id = uuid.uuid4().hex
                    recovery_claim = claim_id, {
                        **previous,
                        "recovery_attempt": attempt,
                        "recovery_next_at": now + self.RECOVERY_LEASE_SECONDS,
                        "recovery_claim_id": claim_id,
                        "recovery_claimed_at": now,
                        "recovery_lease_until": now + self.RECOVERY_LEASE_SECONDS,
                        "recovery_error_code": None,
                        "recovery_phase": "read_text_request",
                        # Retain only a proven incomplete-result reason while
                        # this reader runs. A later transient read error has no
                        # contrary evidence about that original observation.
                        "recovery_reason": (
                            previous.get("recovery_reason")
                            if previous.get("recovery_reason")
                            == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value else None
                        ),
                        "updated_at": now,
                    }
                    if listing_check:
                        prior = previous.get("_listing_original_read") or {}
                        prior_at = prior.get("at", previous["_attempt_finished_at"])
                        # The former format charged a live claim before GET.
                        # Its last completed timestamp is unavailable.
                        if (prior.get("pending") is not True and prior.get("claim_id")
                                and prior.get("claim_id") == previous.get("recovery_claim_id")):
                            prior_at = previous["_attempt_finished_at"]
                        recovery_claim[1]["_listing_original_read"] = {
                            "checks": listing_check[0] - 1, "at": prior_at,
                            "claim_id": claim_id, "pending": True,
                        }
                        if prior.get("checked_both") is True:
                            recovery_claim[1]["_listing_original_read"]["checked_both"] = True
                    if _dependent_waiting_id is not None:
                        recovery_claim[1]["_dependent_original_read"] = {
                            "waiting_request_id": _dependent_waiting_id,
                            "attempt_finished_at": previous["_attempt_finished_at"],
                            "attempt_reason": previous["_attempt_reason"],
                            "claim_id": claim_id,
                        }
                    recovery_target = self._missing_successor_recovery_receipt(recovery_claim[1]) or recovery_claim[1]
                    # After an interrupted read or a restart, the same GET must
                    # still distinguish all physical IDs of the clarification.
                    marker = self._missing_successor_attempt(previous)
                    if (marker and previous.get("_listing_program")
                            and isinstance(previous.get("_product_work"), dict)
                            and previous["_product_work"].get("step_ref") == "source-facts:clarify"
                            and marker["prior"].get("original_http_status") == 413):
                        ids = [marker["original_request_message_id"], marker["request_message_id"]]
                        if "question" in marker:
                            prior = self._missing_successor_attempt(marker["prior"])
                            ids.append(prior["request_message_id"] if prior else None)
                        peers = [i for i in ids if i != recovery_target.get("request_message_id")]
                        recovery_target = {**recovery_target, "_clarification_peers": peers}
                    prior_original = (self._late_413_original_scope(
                                          previous, short_question=bool(marker and "question" in marker), lookup_only=True)
                                      if listing_check is not None or _explicit_ended_recheck else None)
                    if prior_original:
                        late_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                               (owner, request_id)).fetchone()
                        from services import listing_program as program
                        late_key = previous.get("_product_work_key")
                        late_state = self.store.runtime(db, program._PROGRAM + late_key) if late_key else None
                        late_parent = self.store.runtime(db, late_key) if late_key else None
                        if late_hash and late_state and late_parent and program.current_waiting_text(
                                self.store, db, owner, request_id, previous):
                            late_read_scope = (previous, late_hash[0], late_state, late_parent)
                            # Retain the proven lookup scope across a process
                            # exit between acquiring this lease and reading.
                            recovery_claim[1]["recovery_reason"] = previous["recovery_reason"]
                            # Ephemeral only. The successful replacement still
                            # wins; the same GET may also prove a late original.
                            recovery_target = {**recovery_target, "_late_original": prior_original}
                    self.store.update_text_result(db, owner, request_id, recovery_claim[1])
        if not row:
            return {"request_id": request_id, "status": "not_found"}
        if recovery_claim:
            # Account pacing and a slow original response can outlive the
            # initial lease. Keep that same claim alive so an ordinary client
            # read cannot start a duplicate GET while the background read runs.
            recovery_done = threading.Event()
            def keep_recovery_claim():
                while not recovery_done.wait(max(0.01, self.RECOVERY_LEASE_SECONDS / 3)):
                    try:
                        self._update_recovery_claim(owner, recovery_claim[1],
                                                    recovery_lease_until=self._now() + self.RECOVERY_LEASE_SECONDS)
                    except Exception:
                        return
            lease_thread = threading.Thread(target=keep_recovery_claim, name="original-read-lease", daemon=True)
            lease_started = False
            try:
                lease_thread.start()
                lease_started = True
                from services import durable_image_forward
                if durable_image_forward.supported(recovery_claim[1]):
                    recovered = durable_image_forward.recover(self, owner, recovery_claim[1])
                    result = self._finish_recovery(owner, request_id, recovery_claim[0], recovered)
                    if self.admission is not None:
                        self.admission.wake()
                    return result
                target = recovery_target or recovery_claim[1]
                if _explicit_ended_recheck and no_final_recheck and snapshot:
                    comparison = self._review_recheck_input(owner, request_id, snapshot[0], target)
                    if comparison:
                        target = {**target, "_review_recheck": comparison}
                recovered = self.recovery_reader(target)
                source = recovered.get("_missing_successor_result_source") if isinstance(recovered, dict) else None
                late_original_scope = late_read_scope if source in ("original", "previous") else None
                checked_target = target
                if source in ("original", "previous"):
                    prior = late_original_scope[0] if late_original_scope is not None else None
                    if prior and source == "previous":
                        prior = self._missing_successor_recovery_receipt(prior["_missing_successor_resume"]["prior"])
                    if prior:
                        checked_target = prior
                    else:
                        recovered = None
                        late_original_scope = None
                safe_result, error_code, phase, recovery_reason = self._safe_recovery_result(recovered, checked_target)
                if stale_copy_scope and (not isinstance(recovered, dict) or any(
                        recovered.get(k) != target.get(k) for k in ("provider_binding_id",
                            "provider_account_identity", "client_conversation_id", "conversation_id"))):
                    stale_copy_scope = None
                if not error_code and recovery_claim[1].get("_forward_protocol"):
                    from services.durable_forward import recovered_chat_wire
                    if recovered.get("status") == "succeeded":
                        safe_result.update(recovered_chat_wire(self, recovery_claim[1], {**safe_result, "status": "succeeded"}))
                    else:
                        # A non-text upstream result is not a completed text
                        # compatibility response. Preserve its authoritative
                        # result without replaying the original model call.
                        safe_result = {**(safe_result or {}), "_upstream_terminal": True, "_turn_reserved": False,
                                       "_wire_head": None, "_wire_error_status": 422,
                                       "_wire_error_payload": {"error": {"code": "CHAT_RESPONSE_NOT_TEXT"}}}
                result = self._finish_recovery(
                    owner, request_id, recovery_claim[0], safe_result, error_code, phase,
                    recovery_reason, count_unrecoverable=allow_unrecoverable_retry,
                    original_result_get_attempted=True,
                    observed_read_status=recovered.get("status") if isinstance(recovered, dict) else None, stale_copy_scope=stale_copy_scope,
                    late_original_scope=late_original_scope, checked_both=late_read_scope is not None,
                    scheduled_recovery=_scheduled_recovery,
                )
            except ConversationBindingError as exc:
                recovery_scan = self._safe_recovery_scan(getattr(exc, "recovery_scan", None))
                recovery_evidence = {}
                if recovery_scan is not None:
                    recovery_evidence[RECOVERY_CONVERSATION_SCAN_FIELD] = recovery_scan
                if getattr(exc, "recovery_coverage_version", None) == 1:
                    recovery_evidence[RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD] = 1
                recovery_error_code, retry_after_seconds = self._recovery_failure(exc)
                result = self._finish_recovery(
                    owner, request_id, recovery_claim[0],
                    recovery_evidence or None,
                    error_code=recovery_error_code,
                    checked_both=late_read_scope is not None,
                    phase=(safe_recovery_read_error(getattr(exc, "recovery_read_error", None)) or {}).get("phase"),
                    read_error=getattr(exc, "recovery_read_error", None),
                    recovery_reason=self._safe_recovery_reason(getattr(exc, "recovery_reason", "")),
                    retry_after_seconds=retry_after_seconds,
                    count_unrecoverable=allow_unrecoverable_retry,
                    original_result_get_attempted=(
                        getattr(exc, "_original_result_get_attempted", False) is True
                    ),
                )
            except Exception as exc:
                # Never persist exception text: it may contain a token, prompt,
                # or provider response. The next bounded recovery window is
                # enough to make the request retryable without hammering GET.
                from services.account_request_pacing import AccountRequestDeadlineExceeded
                recovery_error_code, retry_after_seconds = self._recovery_failure(exc)
                recovery_error = self._generic_recovery_read_error(exc, exact_original_read=True)
                result = self._finish_recovery(
                    owner, request_id, recovery_claim[0],
                    error_code=recovery_error_code,
                    phase=recovery_error["phase"], read_error=recovery_error,
                    checked_both=late_read_scope is not None,
                    retry_after_seconds=retry_after_seconds,
                    recovery_reason=None, count_unrecoverable=allow_unrecoverable_retry,
                    original_result_get_attempted=(
                        getattr(exc, "_original_result_get_attempted", False) is True
                    ),
                    original_result_get_waited=isinstance(exc, AccountRequestDeadlineExceeded),
                )
            finally:
                recovery_done.set()
                if lease_started:
                    lease_thread.join(timeout=1)
            return self._authorize_unrecoverable(owner, request_id, result) if allow_unrecoverable_retry else result
        observed = json.loads(row[0])
        result = self._public(observed)
        if observed.get("_product_unsent_cancelled"):
            result = self.read_snapshot(owner, request_id)
        # This advertisement is a local proof only, never an implicit retry or
        # upstream read. The explicit endpoint revalidates it transactionally.
        if self.admission is not None and (self._known_unsent_category_successor(observed, now)
                or self._known_unsent_incomplete_successor(observed, now)):
            try:
                with self._db() as db:
                    current = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
                    if current:
                        result = self._local_read_projection(db, owner, current[0], json.loads(current[1]), self._now())
            except (ConversationBindingError, OSError, ValueError, TypeError, KeyError):
                pass
        return self._authorize_unrecoverable(owner, request_id, result) if allow_unrecoverable_retry else result

    @staticmethod
    def _gallery_read_interruption(evidence):
        failure = safe_recovery_read_error(evidence)
        if (failure and failure["phase"] == "conversation_detail" and failure["candidate_ref"] is None
                and (failure["category"] in {"timeout", "transport"} and failure["http_status"] is None
                     or failure["category"] == "http" and failure["http_status"] in {429, 502, 503, 504})):
            return failure

    @classmethod
    def _gallery_read_pending(cls, receipt, *, stopped=False):
        due = receipt.get("recovery_next_at")
        if (receipt.get("error_code") != "CHAT_SUPERSEDE_CURSOR_CHANGED"
                or stopped and due is not None
                or not stopped and (type(due) not in (int, float) or not math.isfinite(due))
                or not cls._public_not_submitted(receipt, gallery_read=True)):
            return False
        if "_original_result_observation" not in receipt:
            start = receipt.get("_gallery_read_interrupted_at")
            return (type(start) in (int, float) and math.isfinite(start) and start > 0
                    and not receipt.get("recovery_reason")
                    and cls._gallery_read_interruption(receipt.get("recovery_last_read_error")) is not None)
        observed = cls._safe_result_observation(receipt.get("_original_result_observation"), receipt)
        if (receipt.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                or not observed or len(observed["nodes"]) != 1):
            return False
        node = observed["nodes"][0]
        return (node["role"] == "assistant" and node["status"] == "in_progress" and not node["end_turn"]
                and node["content_type"] == "text" and observed.get("phase", {}).get("current_node_id") == node["id"])

    def _recover_registered_gallery(self, owner, request_id, digest, receipt):
        """Explicit recovery can arm bounded reads of the same verified assistant, never a send."""
        from services.text_account_handoff import source, UNAVAILABLE_SESSION_MODE

        def scope(db):
            chain = []
            _, _, parent = source(self.store, db, owner, request_id, self._now(),
                                  mode=UNAVAILABLE_SESSION_MODE, input_hash=digest, gallery_preview=chain,
                                  gallery_read=True)
            if (not chain or receipt.get("_submission_parent_message_id") is not None
                    or receipt.get("request_parent_message_id") != chain[0]["parent_message_id"]
                    or self.store.read_receipt(db, "text", owner, request_id) != receipt):
                raise ConversationBindingError("gallery changed", code="CONVERSATION_BINDING_MISMATCH")
            return chain, parent

        try:
            with self._db() as db:
                db.execute("BEGIN DEFERRED")
                chain, parent = scope(db)
                comparison = self._review_message_identity(self.store.load_input(receipt["_input_ref"]), gallery=True)
            if not comparison:
                raise ConversationBindingError("missing gallery input", code="CONVERSATION_BINDING_MISMATCH")
            failure = None
            try:
                read = self.recovery_reader({**receipt, "_gallery_recheck": (chain[0], comparison)})
            except ConversationBindingError as exc:
                failure = self._gallery_read_interruption(exc.recovery_read_error)
                if exc.code != "RECOVERY_READ_FAILED" or not failure:
                    raise
                read = None
            verified, error, _, reason = self._safe_recovery_result(read, receipt)
            now = self._now()
            previous = receipt.get("_original_result_observation")
            answer = previous["nodes"][0]["id"] if previous else None
            updated = dict(receipt)
            updated.pop("recovery_last_read_error", None)
            updated.pop("_gallery_read_interrupted_at", None)
            if (not error and verified and read.get("status") == "succeeded"
                    and verified.get("request_parent_message_id") == receipt.get("request_parent_message_id")
                    and (not answer or verified["parent_message_id"] == answer)
                    and verified.get(TURN_END_EVIDENCE_FIELD)):
                updated.update(verified, status="succeeded", upstream_outcome="completed",
                               _upstream_terminal=True, updated_at=now)
                for key in ("error_code", "recovery_next_at", "recovery_reason", "_original_result_observation"):
                    updated.pop(key, None)
            elif self._gallery_read_pending(receipt, stopped=True):
                # An explicit recheck after stopping may recover a final, not reset the budget.
                return self.read_snapshot(owner, request_id)
            else:
                attempt = int(receipt.get("recovery_attempt") or 0) + 1
                delay = self._result_recovery_backoff(receipt, attempt)
                if failure:
                    # Never count an unavailable GET as progress or a qualified empty read.
                    # Before the first observation the original may be months old, so
                    # time this interruption from its own first read, not task creation.
                    if previous:
                        start = receipt.get("_result_last_progress_at") or receipt["_result_observation_started_at"]
                    else:
                        start = updated["_gallery_read_interrupted_at"] = receipt.get("_gallery_read_interrupted_at", now)
                    updated["recovery_last_read_error"] = failure
                    delay = max(delay, failure["retry_after_seconds"] or 0)
                    stop = now - start >= self.UNRECOVERABLE_MIN_AGE_SECONDS
                elif (error == "UPSTREAM_OUTCOME_UNKNOWN" and read.get("status") == "running"
                      and reason == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                      and verified and (observation := verified.get("_original_result_observation"))
                      and (not answer or observation["nodes"][0]["id"] == answer)):
                    self._record_result_observation(receipt, receipt, observation, now, updated)
                    updated["recovery_reason"] = reason
                    stop = self._observation_stalled(updated)
                else:
                    raise ConversationBindingError("unverified gallery result", code="CONVERSATION_BINDING_MISMATCH")
                updated.update(recovery_attempt=attempt, updated_at=now, recovery_next_at=now + delay)
                if not self._gallery_read_pending(updated):
                    raise ConversationBindingError("invalid gallery observation", code="CONVERSATION_BINDING_MISMATCH")
                if stop:
                    updated["recovery_next_at"] = None
            with self.store.transaction() as db:
                # A child registered during the read wins. Conversely, a
                # saved answer invalidates any still-pending registration.
                if scope(db) == (chain, parent):
                    self.store.write_receipt(db, "text", owner, request_id, updated)
        except (ConversationBindingError, OSError, ValueError, KeyError, TypeError, AttributeError):
            # A changed or unprovable branch is not another observation of generation.
            if self._gallery_read_pending(receipt):
                from services.product_work import admission_control
                with self.store.transaction() as db:
                    parent = self.store.runtime(db, receipt["_product_work_key"])
                    if (parent and admission_control(parent)["state"] == "active"
                            and self.store.read_receipt(db, "text", owner, request_id) == receipt):
                        self.store.write_receipt(db, "text", owner, request_id, {**receipt, "recovery_next_at": None})
        return self.read_snapshot(owner, request_id)

    def recover(self, owner: str, request_id: str, allow_unrecoverable_retry: bool = False,
                *, explicit_ended_recheck: bool = False):
        initial_snapshot = None
        def read(original_owner, original_id):
            # Admission is only a scheduling hint. The original transaction
            # still rechecks status, pause, due time and recovery-claim owner.
            return self.read(
                original_owner, original_id,
                allow_unrecoverable_retry=bool(allow_unrecoverable_retry),
                _explicit_ended_recheck=explicit_ended_recheck,
                _explicit_recovery=True,
                _initial_snapshot=initial_snapshot,
            )

        admit = getattr(self.admission, "read_original_if_ready", None)
        if callable(admit) and not allow_unrecoverable_retry:
            with self._db() as db:
                initial_snapshot = db.execute(
                    "SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id),
                ).fetchone()
            receipt = json.loads(initial_snapshot[1]) if initial_snapshot else None
            if (receipt and (self._normal_sent_chat_result_recovery(receipt)
                             or explicit_ended_recheck and self._stale_copy_cursor(receipt))
                    and not receipt.get("_recovery_paused") and not receipt.get("_recovery_suppressed")
                    and self._recovery_due(receipt, self._now())
                    and all(isinstance(receipt.get(field), str) and receipt[field].strip()
                            for field in ("provider_binding_id", "provider_account_identity",
                                          "client_conversation_id", "conversation_id", "request_message_id"))):
                diagnostic = {}
                result = admit(owner, request_id, read, receipt, diagnostic=diagnostic)
                if result is False:
                    return self.read_snapshot(owner, request_id, _deferred_original_read=True,
                                              _deferred_diagnostic=diagnostic)
                if result is not NotImplemented:
                    return result
        return read(owner, request_id)

    def _authorize_unrecoverable(self, owner, request_id, observed):
        if observed.get("recovery_control", {}).get("state") in {"paused", "pausing"}:
            return observed
        if observed.get("error_code") == "RESULT_UNRECOVERABLE":
            return observed
        if observed.get("status") != "unknown":
            return observed
        now = self._now()
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id),
            ).fetchone()
            if not row:
                return {"request_id": request_id, "status": "not_found"}
            current = json.loads(row[0])
            if (current.get("status") == "succeeded" or current.get("error_code") == "RESULT_UNRECOVERABLE"
                    or current.get("recovery_reason") == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
                    or current.get("_attempt_reason") == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
                    or current.get("recovery_claim_id") or current.get("_executing") is True
                    or current.get("_recovery_paused") is True):
                return self._public(current)
            created_at = self._recovery_started_at(current, now)
            if (
                current.get("status") != "unknown"
                or now - created_at < self.UNRECOVERABLE_MIN_AGE_SECONDS
                or int(current.get("recovery_no_result_reads") or 0) < self.UNRECOVERABLE_QUALIFIED_READS
            ):
                return self._public(current)
            updated = {
                **current,
                "status": "failed",
                "error_code": "RESULT_UNRECOVERABLE",
                "upstream_outcome": "unknown",
                "recovery_retryable": True,
                "recovery_requires_new_conversation": bool(
                    current.get("recovery_requires_new_conversation")
                ),
                "recovery_next_at": current.get("recovery_next_at") or now + self.RECOVERY_BASE_BACKOFF_SECONDS,
                "recovery_claim_id": None,
                "recovery_claimed_at": None,
                "recovery_lease_until": None,
                "updated_at": now,
                "finished_at": now,
            }
            self._end_execution_wait(updated, now)
            self.store.update_text_result(db, owner, request_id, updated, expected=row[0])
            return self._public(updated)

    def _update(self, owner, request_id, *, classify_before_send=False,
                sender_verified_incomplete=None, **changes):
        flushed = False
        with self.store.final_receipt_write() as remember, self.store.transaction() as db:
            row = db.execute("SELECT receipt,request_hash FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            receipt = json.loads(row[0])
            original = dict(receipt) if changes.get("status") == "succeeded" else None
            context = current_request.get()
            # Even a wrapped preflight error must go through the original
            # admission fence instead of recording an upstream failure.
            if (context is not None and (context.kind, context.owner, context.request_id) == ("text", owner, request_id)
                    and (receipt.get("_claim_id") != context.claim or getattr(context, "preparation_lost", False) is True)):
                raise AdmissionLost("original text claim changed")
            if receipt.get("status") == "succeeded" or (
                receipt.get("status") == "failed" and receipt.get("error_code") == "CHAT_RESPONSE_NOT_TEXT"
            ):
                # A late runner callback must not reopen a recovered terminal
                # result or replace its original result/cursor evidence.
                return
            if receipt.get("_execution_wait_ended_at") is not None:
                # A late runner cannot reopen local execution or overwrite the
                # original evidence. Only the exact-ID recovery path may adopt
                # its subsequently verified upstream result.
                return
            if receipt.get("_advanced_session") is not None:
                from services.advanced_session_successor import child_failure_cursor, validate_child_allocation_update
                if sender_verified_incomplete is not None:
                    # Check against the latest allocation in this transaction,
                    # including progress callbacks after _run's entry snapshot.
                    changes.update(child_failure_cursor(receipt, sender_verified_incomplete))
                    if (sender_verified_incomplete.code == "CHAT_ADVANCED_SESSION_INVALID"
                            and receipt.get("_submission_started") is True):
                        changes.update(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                                       upstream_outcome="unknown")
                validate_child_allocation_update(receipt, changes)
            if sender_verified_incomplete is not None:
                exc = sender_verified_incomplete
                first_observation = (
                    receipt.get("status") == "running"
                    and receipt.get("_submission_started") is True
                    and receipt.get("recovery_reason") is None
                    and receipt.get("recovery_next_at") is None
                    and receipt.get("recovery_attempt") in (None, 0)
                    and all(receipt.get(field) is None for field in (
                        "_original_result_observation", "_result_observation_started_at",
                        "_result_last_checked_at", "_result_last_progress_at",
                        "_result_no_progress_reads",
                    ))
                )
                sender_read = getattr(exc, "_verified_sender_read", None)
                if (first_observation
                        and exc.code == "CONVERSATION_OUTCOME_UNKNOWN"
                        and exc.original_failure_phase == "cursor_read"
                        and isinstance(sender_read, tuple) and len(sender_read) == 5
                        and sender_read[0] is _VERIFIED_SENDER_READ
                        and sender_read[1] == receipt.get("request_message_id")
                        and sender_read[2] == receipt.get("request_parent_message_id", "")
                        and exc.provider_binding_id == receipt.get("provider_binding_id")
                        and exc.provider_account_identity == receipt.get("provider_account_identity")
                        and exc.conversation_id == receipt.get("conversation_id")):
                    # Reuse the actual sender's first exact GET.  A diagnostic
                    # must not require a second upstream read to become visible.
                    # The marker is process-local; API dictionaries cannot mint it.
                    recovered, read_error = sender_read[3:]
                    anchor, code, phase, reason = {}, None, "read_text_request", None
                    retry_after = None
                    error_evidence = None
                    if isinstance(read_error, Exception):
                        code, retry_after = self._recovery_failure(read_error)
                        if code == "UPSTREAM_OUTCOME_UNKNOWN":
                            code = "RECOVERY_READ_FAILED"
                        product_read = (receipt.get("_source") == "internal:listing"
                                        and bool(receipt.get("_product_work_key")))
                        error_evidence = (
                            safe_recovery_read_error(getattr(read_error, "recovery_read_error", None))
                            or self._generic_recovery_read_error(read_error, exact_original_read=product_read)
                        )
                    elif isinstance(recovered, dict) and recovered.get("status") in {"running", "unknown"}:
                        anchor, code, phase, reason = self._safe_recovery_result(recovered, receipt)
                    if code is not None:
                        now = self._now()
                        changes.update(
                            **(anchor or {}), recovery_attempt=1,
                            # Classification alone must not add a new waiting
                            # period. Keep an actual upstream Retry-After; the
                            # existing incomplete-result path handles thinking.
                            recovery_next_at=now + retry_after if retry_after is not None else None,
                            recovery_error_code=code, recovery_phase=phase,
                            recovery_reason=reason, recovery_last_read_error=error_evidence,
                            recovery_retry_after_seconds=retry_after,
                        )
                verified_incomplete = (
                    exc.code == "CONVERSATION_OUTCOME_UNKNOWN"
                    and getattr(exc, "_verified_exact_incomplete", None) is _VERIFIED_EXACT_INCOMPLETE
                    and exc.original_failure_phase == "cursor_read"
                    and exc.original_exception_category == "empty_result"
                    and exc.recovery_reason == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                    and exc.provider_binding_id == receipt.get("provider_binding_id")
                    and exc.provider_account_identity == receipt.get("provider_account_identity")
                    and exc.conversation_id == receipt.get("conversation_id")
                )
                observation = (self._safe_result_observation(getattr(exc, "recovery_observation", None), receipt)
                               if verified_incomplete and first_observation else None)
                if observation is not None:
                    now = self._now()
                    attempt = 1
                    changes.update(
                        recovery_attempt=attempt,
                        recovery_next_at=now + self._result_recovery_backoff(receipt, attempt),
                        recovery_error_code="UPSTREAM_OUTCOME_UNKNOWN",
                        recovery_phase="read_text_request",
                        recovery_reason=TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value,
                        recovery_no_result_reads=0,
                        _original_result_observation=observation,
                        _result_observation_started_at=now,
                        _result_last_checked_at=now,
                        _result_last_progress_at=None,
                        _result_no_progress_reads=0,
                    )
            if classify_before_send and receipt.get("_submission_started") is False:
                changes.update(upstream_outcome="not_sent", _turn_reserved=False)
            if changes.get("status") == "succeeded":
                # Success ends the active failure; original_failure_* and the
                # execution timeline remain available as historical evidence.
                changes.update(error_code=None, waiting=None, upstream_outcome="completed", _no_final_guard=None)
            if "original_upstream_response_ids" in changes:
                original_ids = safe_upstream_response_ids(receipt.get("original_upstream_response_ids"))
                incoming_ids = safe_upstream_response_ids(changes["original_upstream_response_ids"])
                # A response trace belongs to the original failed HTTP
                # response. Recovery/read failures are separate observations
                # and cannot replace it; malformed input is discarded.
                if original_ids or not incoming_ids:
                    changes.pop("original_upstream_response_ids")
                else:
                    changes["original_upstream_response_ids"] = incoming_ids
            if (changes.get("status") in {"succeeded", "failed", "unknown", "cancelled"}
                    and context is not None and getattr(context, "_stream_events", None)
                    and (context.kind, context.owner, context.request_id) == ("text", owner, request_id)):
                flushed = context.append_stream_events(receipt)
            receipt = {**receipt, **changes, "updated_at": self._now()}
            if (changes.get("status") == "unknown"
                    and receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                    and receipt.get("_submission_started") is True
                    and receipt.get("_route", "chat") == "chat"
                    and receipt.get("_operation", "text") == "text" and not receipt.get("_forward_protocol")
                    and receipt.get("upstream_outcome") == "not_sent"):
                # Preserve the uncertain original, not an earlier unsent
                # attempt's label. Terminal and claim guards already passed.
                receipt["upstream_outcome"] = "unknown"
            if (original and context is not None
                    and (context.kind, context.owner, context.request_id) == ("text", owner, request_id)
                    and isinstance(receipt.get("content"), str) and receipt["content"].strip()):
                remember(context, original, receipt, row[1])
            self.store.update_text_result(db, owner, request_id, receipt)
            if (changes.get("error_code") == "CHAT_SUPERSEDE_ORIGINAL_FOUND"
                    and getattr(context, "late_clarification", None)):
                from services.listing_program import use_late_clarification
                use_late_clarification(self.store, db, owner, receipt, context.gallery_handoff_original,
                                       context.late_clarification, self._now())
        if flushed:
            context._stream_events.clear()

    @staticmethod
    def _submission_identity(owner: str, body: dict) -> tuple[str, str]:
        request_id = str(body.get("client_request_id") or "").strip()
        if not owner or not request_id or len(request_id) > 200:
            raise ConversationBindingError(
                "request identity is required",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )
        return request_id, text_request_hash(body)

    SUPERSEDE_FIELDS = frozenset({"supersedes_request_id", "client_request_id", "provider_binding_id",
        "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id"})
    RETRY_UNSENT_FIELDS = frozenset({"retry_unsent_request_id", "client_request_id", "provider_binding_id",
        "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id"})
    REJECTED_SUPERSEDE_FIELDS = frozenset({"supersedes_request_id", "client_request_id", "client_conversation_id"})
    MISSING_NODE_RETRY_FIELD = "continue_before_queued_image_id"
    MISSING_NODE_RETRY_FIELDS = REJECTED_SUPERSEDE_FIELDS | frozenset({MISSING_NODE_RETRY_FIELD})
    _WORKBENCH_DERIVED_PROTOCOL = "workbench-derived-input-v1"
    _WORKBENCH_DERIVED_MARKER = "_workbench_derived_input"
    _WORKBENCH_DERIVED_MODES = frozenset({"413_request_missing", "no_final", "incomplete", "advanced_new_session", "invalid_image_input"})
    _WORKBENCH_DERIVED_SOURCE = "internal:listing"

    @classmethod
    def _workbench_derived_error(cls, code="CHAT_WORKBENCH_DERIVED_INPUT_INVALID"):
        raise ConversationBindingError("workbench-derived input is invalid", code=code)

    @classmethod
    def _require_workbench_derived_source(cls, source):
        if source != cls._WORKBENCH_DERIVED_SOURCE:
            cls._workbench_derived_error("CHAT_WORKBENCH_DERIVED_SOURCE_REQUIRED")

    @staticmethod
    def _same_nontext_message_parts(original, candidate):
        """Allow Workbench to replace text only; preserve every media part/order."""
        if type(original) is not type(candidate):
            return False
        if isinstance(original, list):
            return len(original) == len(candidate) and all(
                TextTaskService._same_nontext_message_parts(left, right)
                for left, right in zip(original, candidate)
            )
        if isinstance(original, dict):
            if set(original) != set(candidate):
                return False
            if original.get("type") == "text":
                try:
                    label = json.loads(original.get("text", ""))
                except (TypeError, ValueError):
                    label = None
                # These labels bind the following media item to its evidence;
                # they are not business prose that Workbench may rewrite.
                if isinstance(label, dict) and set(label) == {"image_ref"} and isinstance(label.get("image_ref"), str):
                    return original == candidate
                return isinstance(original.get("text"), str) and isinstance(candidate.get("text"), str) and all(
                    key == "text" or TextTaskService._same_nontext_message_parts(original[key], candidate[key])
                    for key in original
                )
            if (isinstance(original.get("role"), str) and isinstance(original.get("content"), str)
                    and isinstance(candidate.get("content"), str)):
                return all(key == "content" or TextTaskService._same_nontext_message_parts(
                    original[key], candidate[key]
                ) for key in original)
            return all(TextTaskService._same_nontext_message_parts(original[key], candidate[key]) for key in original)
        return original == candidate

    @staticmethod
    def _json_exportable(value):
        """Bound text normally contains data URLs; never invent a bytes export."""
        if value is None or type(value) in (bool, int, str):
            return True
        if type(value) is float:
            return math.isfinite(value)
        if isinstance(value, list):
            return all(TextTaskService._json_exportable(item) for item in value)
        if isinstance(value, dict):
            return all(isinstance(key, str) and TextTaskService._json_exportable(item)
                       for key, item in value.items())
        return False

    @classmethod
    def _bound_workbench_retained_input(cls, owner, request_id, request_hash, receipt, body):
        """Accept only a durable private chat input still bound to its receipt.

        A completed receipt's ``parent_message_id`` may be the returned final
        cursor.  The input is tied to the submitted cursor instead, so never
        use that mutable field as the retained-input proof.
        """
        submitted_parent = receipt.get("_submission_parent_message_id")
        if submitted_parent is None:
            submitted_parent = receipt.get("request_parent_message_id")
        return cls._workbench_input_at_parent(owner, request_id, request_hash, receipt, body, submitted_parent)

    @classmethod
    def _workbench_input_at_parent(cls, owner, request_id, request_hash, receipt, body, submitted_parent):
        fields = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                  "conversation_id")
        return bool(
            isinstance(receipt, dict) and receipt.get("request_id") == request_id
            and cls._submission_identity(owner, body) == (request_id, request_hash)
            and cls._json_exportable(body)
            and receipt.get("_route", "chat") == "chat"
            and receipt.get("_operation", "text") == "text"
            and not any(receipt.get(field) for field in (
                "_forward_protocol", "_forward", "_public_session_ref", "_public_route", "_editable",
                "_codex_origin_request_id", "_codex_fallback_of", "_codex_continue_of",
                "_codex_rejected_retry_of",
            ))
            and not any(body.get(field) for field in (
                "_forward", "_forward_protocol", "_public_session_ref", "_public_route", "_editable",
            ))
            and not any(str(field).startswith("_codex") for field in body)
            and body.get("_route", "chat") == "chat" and body.get("_operation", "text") == "text"
            and all(isinstance(body.get(field), str) and body[field]
                    and receipt.get(field) == body[field] for field in fields)
            and isinstance(body.get("parent_message_id"), str) and body["parent_message_id"]
            and submitted_parent == body["parent_message_id"]
        )

    @classmethod
    def _first_turn_terminal_retained_input(cls, owner, request_id, request_hash, receipt, body, now):
        """Export an originally unbound first turn only after its exact empty final.

        The later physical binding lives in the receipt.  It must never be
        copied into the frozen input or used to recompute its original hash.
        """
        from services.confirmed_terminal_attempt import saved_text_terminal_kind
        from services.product_work import _key

        if not isinstance(body, dict) or not isinstance(receipt, dict):
            return False
        work = receipt.get("_product_work")
        physical = ("provider_binding_id", "provider_account_identity",
                    "conversation_id", "parent_message_id")
        return bool(
            receipt.get("request_id") == request_id
            and receipt.get("_source") == cls._WORKBENCH_DERIVED_SOURCE
            and receipt.get("_route", "chat") == body.get("_route", "chat") == "chat"
            and receipt.get("_operation", "text") == body.get("_operation", "text") == "text"
            and not any(key in body for key in physical)
            and not any(receipt.get(key) for key in (
                "_forward", "_forward_protocol", "_public_session_ref", "_public_route",
                "_editable", "_codex_origin_request_id", "_codex_fallback_of",
                "_codex_continue_of", "_codex_rejected_retry_of", "_completion_of",
                "_supersedes_request_id"))
            and not any(body.get(key) for key in (
                "_forward", "_forward_protocol", "_public_session_ref", "_public_route",
                "_editable", "supersedes_request_id", "retry_unsent_request_id"))
            and not any(str(key).startswith("_codex") for key in body)
            and isinstance(work, dict)
            and all(isinstance(work.get(key), str) and work[key]
                    for key in ("product_ref", "step_ref"))
            and receipt.get("_product_work_key") == _key(
                cls._WORKBENCH_DERIVED_SOURCE, owner, work["product_ref"])
            and body.get("product_work") == work
            and body.get("client_request_id") == request_id
            and isinstance(request_id, str) and 0 < len(request_id) <= 200
            and isinstance(body.get("client_conversation_id"), str)
            and bool(body["client_conversation_id"])
            and receipt.get("client_conversation_id") == body["client_conversation_id"]
            and isinstance(body.get("model"), str) and bool(body["model"])
            and receipt.get("model") == body["model"]
            and isinstance(body.get("messages"), list) and bool(body["messages"])
            and all(isinstance(receipt.get(key), str) and receipt[key]
                    for key in ("provider_binding_id", "provider_account_identity",
                                "conversation_id", "request_message_id"))
            and (not receipt.get("_requested_account_identity")
                 or receipt["_requested_account_identity"] == receipt["provider_account_identity"])
            and isinstance(receipt.get("_input_ref"), str) and bool(receipt["_input_ref"])
            and cls._json_exportable(body)
            and cls._submission_identity(owner, body) == (request_id, request_hash)
            and saved_text_terminal_kind(receipt, now) == "terminal_empty"
        )

    @classmethod
    def _first_turn_unavailable_retained_input(cls, store, db, owner, request_id,
                                                request_hash, receipt, body, now):
        """Expose a frozen first-turn input only for the bounded session switch.

        The submitted input had no physical cursor. Keep the later receipt's
        binding separate, and recheck the exact original/PW/read exhaustion.
        """
        from services.text_account_handoff import source as handoff_source, UNAVAILABLE_SESSION_MODE

        if (not isinstance(body, dict) or not isinstance(receipt, dict)
                # Historical first turns may freeze explicit JSON nulls for
                # the four physical fields. Null is still unbound; preserve
                # that exact body/hash instead of inventing a cursor for it.
                or any(body.get(key) is not None for key in (
                    "conversation_id", "parent_message_id"))
                or any(key in body and body[key] is not None
                       and body[key] != receipt.get(key) for key in (
                    "provider_binding_id", "provider_account_identity"))
                or any(body.get(key) for key in ("supersedes_request_id", "retry_unsent_request_id",
                                                 "_forward", "_forward_protocol", "_public_session_ref"))
                or any(receipt.get(key) for key in ("_supersedes_request_id", "_completion_of",
                                                    "_forward_protocol", "_public_session_ref"))
                or body.get("client_request_id") != request_id
                or body.get("client_conversation_id") != receipt.get("client_conversation_id")
                or body.get("product_work") != receipt.get("_product_work")
                or body.get("model") != receipt.get("model")
                or not isinstance(body.get("messages"), list) or not body["messages"]
                or not cls._json_exportable(body)
                or cls._submission_identity(owner, body) != (request_id, request_hash)):
            return False
        try:
            handoff_source(store, db, owner, request_id, now,
                           input_hash=request_hash, mode=UNAVAILABLE_SESSION_MODE)
        except ConversationBindingError:
            return False
        return True

    @classmethod
    def _unavailable_child_retained_input(cls, store, db, owner, request_id,
                                           request_hash, receipt, body, now):
        """Read an exhausted registered handoff child for its one next session."""
        from services.text_account_handoff import (
            FIELD, UNAVAILABLE_SESSION_MODE, _unavailable_session, validate)

        marker = receipt.get(FIELD) if isinstance(receipt, dict) else None
        if (not isinstance(body, dict) or not isinstance(marker, dict)
                or marker.get("mode") != UNAVAILABLE_SESSION_MODE
                or body.get(FIELD) != marker
                or body.get("client_request_id") != request_id
                or body.get("client_conversation_id") != receipt.get("client_conversation_id")
                or body.get("product_work") != receipt.get("_product_work")
                or body.get("model") != receipt.get("model")
                or body.get("supersedes_request_id") != marker.get("original_request_id")
                or not isinstance(body.get("messages"), list) or not body["messages"]
                or not _unavailable_session(receipt, now)
                or not cls._json_exportable(body)
                or cls._submission_identity(owner, body) != (request_id, request_hash)):
            return False
        try:
            validate(store, db, owner, receipt, now, require_target_current=False)
        except ConversationBindingError:
            return False
        return True

    @classmethod
    def _workbench_derived_mode_eligible(cls, original, mode, now):
        # A paused/suppressed recovery branch is not an authority to derive or
        # send a child, including the otherwise terminal 413 path.
        if any(original.get(field) for field in ("_recovery_paused", "_recovery_suppressed")):
            return False
        if mode == "advanced_new_session":
            from services.advanced_session_successor import source_eligible
            return source_eligible(original, now)
        if mode == "no_final":
            return cls._no_final_successor_source(original, now)
        if mode == "incomplete":
            return cls._incomplete_compact_successor_source(original, now)
        if mode == "invalid_image_input":
            return cls._invalid_image_input_successor_source(original)
        return bool(
            original.get("original_http_status") == 413
            and original.get("original_failure_phase") == "stream_open"
            and original.get("original_upstream_request_stage") == "conversation"
            and original.get("original_exception_category") == "http"
            and original.get("_submission_started") is True
        )

    @classmethod
    def _workbench_derived_marker(cls, *, original_input_hash, child_input_hash, mode, derivation_kind,
                                  omit_image_parts=None):
        marker = {
            "protocol": cls._WORKBENCH_DERIVED_PROTOCOL,
            "original_input_hash": original_input_hash,
            "child_input_hash": child_input_hash,
            "mode": mode,
            "derivation_kind": derivation_kind,
        }
        if mode == "invalid_image_input":
            marker["omit_image_parts"] = deepcopy(omit_image_parts)
        return marker

    @staticmethod
    def _invalid_image_input_successor_source(receipt):
        """One locally terminal, never-sent bad-image attempt may be corrected."""
        if not TextTaskService._public_not_submitted(receipt):
            return False
        timeline = receipt.get("_execution_timeline")
        return bool(
            receipt.get("error_code") == "INVALID_IMAGE_INPUT"
            and receipt.get("_route", "chat") == "chat" and receipt.get("_operation", "text") == "text"
            and not receipt.get("_upstream_terminal")
            and not receipt.get("_recovery_paused") and not receipt.get("_recovery_suppressed")
            and not any(receipt.get(field) for field in (
                "_work_key", "_completion", "_completion_of", "recovery_claim_id", "_recovery_claim_id",
                "recovery_lease_until", "_recovery_claim_until", "_turn_reserved", "_executing",
            ))
            and isinstance(timeline, list)
            and all(isinstance(event, dict) and event.get("stage") in {
                "accepted", "execution_claimed", "pre_submit_failure", "task_finished",
            } for event in timeline)
        )

    @staticmethod
    def _inline_image_shape(part):
        """Validate the frozen inline representation without decoding its payload."""
        if not isinstance(part, dict) or part.get("type") not in {"image", "image_url", "input_image"}:
            raise ValueError
        if part.get("type") == "image":
            if set(part) != {"type", "data", "mime"}:
                raise ValueError
            value, mime = part.get("data"), part.get("mime")
            if not isinstance(value, (bytes, bytearray)) or not isinstance(mime, str):
                raise ValueError
            return "bytes", value, mime
        if set(part) != {"type", "image_url"}:
            raise ValueError
        source = part.get("image_url")
        if isinstance(source, dict):
            if set(source) != {"url"}:
                raise ValueError
            source = source.get("url")
        if not isinstance(source, str) or not source.startswith("data:image/"):
            raise ValueError
        header, comma, encoded = source.partition(",")
        if not comma or ";base64" not in header.lower():
            raise ValueError
        return "base64", encoded, header[5:].split(";", 1)[0].lower()

    @classmethod
    def _inline_image_bytes(cls, part):
        """Decode one already shape-validated retained inline image."""
        kind, value, mime = cls._inline_image_shape(part)
        return (bytes(value) if kind == "bytes" else base64.b64decode(value, validate=True)), mime

    @classmethod
    def _valid_inline_raster(cls, part):
        """Match the ingress raster verifier: only known decode failures are invalid."""
        try:
            from PIL import Image
            data, _mime = cls._inline_image_bytes(part)
            from io import BytesIO
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(data)) as image:
                    image.verify()
                with Image.open(BytesIO(data)) as image:
                    image.load()
                    return image.width > 0 and image.height > 0
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError,
                Image.DecompressionBombWarning):
            return False

    @classmethod
    def _public_workbench_derived_audit(cls, marker):
        """Project only the fixed Workbench provenance record from a receipt."""
        fields = {"protocol", "original_input_hash", "child_input_hash", "mode", "derivation_kind"}
        if isinstance(marker, dict) and marker.get("mode") == "invalid_image_input":
            fields.add("omit_image_parts")
        if (not isinstance(marker, dict) or set(marker) != fields
                or marker.get("protocol") != cls._WORKBENCH_DERIVED_PROTOCOL
                or marker.get("mode") not in cls._WORKBENCH_DERIVED_MODES
                or not all(isinstance(marker.get(field), str) and marker[field].strip()
                           for field in ("original_input_hash", "child_input_hash", "derivation_kind"))):
            return None
        return {field: marker[field] for field in fields}

    @classmethod
    def _workbench_derived_body(cls, original, original_id, original_hash, payload, *, verify_invalid_images=True):
        if isinstance(payload, dict) and payload.get("mode") == "advanced_new_session":
            # The isolated mode requires its context and transaction-scoped proof.
            cls._workbench_derived_error()
        invalid_image = isinstance(payload, dict) and payload.get("mode") == "invalid_image_input"
        if invalid_image:
            return cls._invalid_image_input_body(
                original, original_id, original_hash, payload, verify_rasters=verify_invalid_images)
        required = {"client_request_id", "original_input_hash", "messages", "model", "thinking_effort",
                    "mode", "derivation_kind"}
        if (not isinstance(payload, dict) or set(payload) != required
                or not isinstance(payload.get("client_request_id"), str) or not payload["client_request_id"].strip()
                or len(payload["client_request_id"]) > 200 or payload["client_request_id"] != payload["client_request_id"].strip()
                or payload["client_request_id"] == original_id
                or payload.get("original_input_hash") != original_hash
                or not isinstance(payload.get("messages"), list)
                or not isinstance(payload.get("model"), str) or not payload["model"].strip()
                or not isinstance(payload.get("thinking_effort"), str) or not payload["thinking_effort"].strip()
                or payload.get("mode") not in cls._WORKBENCH_DERIVED_MODES
                or not isinstance(payload.get("derivation_kind"), str) or not payload["derivation_kind"].strip()
                or len(payload["derivation_kind"]) > 128
                or any(original.get(field) is not None for field in (
                    "supersedes_request_id", "retry_unsent_request_id", "derived_input",
                    "continue_after_no_final", "continue_after_incomplete", cls._WORKBENCH_DERIVED_MARKER,
                ))):
            cls._workbench_derived_error()
        if not all(isinstance(original.get(field), str) and original[field] for field in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "parent_message_id")):
            cls._workbench_derived_error()
        if not isinstance(original.get("messages"), list) or not cls._same_nontext_message_parts(
                original["messages"], payload["messages"]):
            cls._workbench_derived_error()
        body = deepcopy(original)
        body.update(
            client_request_id=payload["client_request_id"],
            supersedes_request_id=original_id,
            messages=deepcopy(payload["messages"]),
            model=payload["model"],
            thinking_effort=payload["thinking_effort"],
            **{cls._WORKBENCH_DERIVED_MARKER: {
                "protocol": cls._WORKBENCH_DERIVED_PROTOCOL,
                "original_input_hash": original_hash,
                "mode": payload["mode"],
                "derivation_kind": payload["derivation_kind"],
            }},
        )
        if payload["mode"] == "no_final":
            body["continue_after_no_final"] = True
        elif payload["mode"] == "incomplete":
            body["continue_after_incomplete"] = True
        return body

    @classmethod
    def _invalid_image_input_body(cls, original, original_id, original_hash, payload, *, verify_rasters=True):
        required = {"client_request_id", "original_input_hash", "mode", "derivation_kind", "omit_image_parts"}
        selectors = payload.get("omit_image_parts") if isinstance(payload, dict) else None
        if (not isinstance(payload, dict) or set(payload) != required
                or not isinstance(payload.get("client_request_id"), str) or not payload["client_request_id"].strip()
                or len(payload["client_request_id"]) > 200 or payload["client_request_id"] != payload["client_request_id"].strip()
                or payload["client_request_id"] == original_id or payload.get("original_input_hash") != original_hash
                or payload.get("mode") != "invalid_image_input"
                or payload.get("derivation_kind") != "omit_invalid_inline_image_v1"
                or not isinstance(selectors, list) or len(selectors) != 1 or not isinstance(selectors[0], dict)
                or set(selectors[0]) != {"message_index", "part_index"}
                or any(type(selectors[0].get(field)) is not int or selectors[0][field] < 0
                       for field in ("message_index", "part_index"))
                or any(original.get(field) is not None for field in (
                    "supersedes_request_id", "retry_unsent_request_id", "derived_input",
                    "continue_after_no_final", "continue_after_incomplete", cls._WORKBENCH_DERIVED_MARKER,
                ))):
            cls._workbench_derived_error()
        if not all(isinstance(original.get(field), str) and original[field] for field in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "parent_message_id")) or not isinstance(original.get("messages"), list):
            cls._workbench_derived_error()
        selector = selectors[0]
        try:
            content = original["messages"][selector["message_index"]]["content"]
            target = content[selector["part_index"]]
        except (IndexError, KeyError, TypeError):
            cls._workbench_derived_error()
        images = [part for message in original["messages"] if isinstance(message, dict)
                  and isinstance(message.get("content"), list) for part in message["content"]
                  if isinstance(part, dict) and part.get("type") in {"image", "image_url", "input_image"}]
        try:
            cls._inline_image_shape(target)
        except (TypeError, ValueError, UnicodeError):
            cls._workbench_derived_error()
        invalid_target = not cls._valid_inline_raster(target) if verify_rasters else True
        retained_raster = any(part is not target and cls._valid_inline_raster(part) for part in images) if verify_rasters else True
        if (not isinstance(content, list) or target not in images or target is images[0]
                or not invalid_target or not retained_raster):
            cls._workbench_derived_error()
        body = deepcopy(original)
        body["messages"][selector["message_index"]]["content"].pop(selector["part_index"])
        product = body.get("product_work")
        if isinstance(product, dict) and product.get("step_ref") == "direct-listing.content.copy:" + original_id:
            body["product_work"] = {**product, "step_ref": "direct-listing.content.copy:" + payload["client_request_id"]}
        body.update(client_request_id=payload["client_request_id"], supersedes_request_id=original_id,
                    **{cls._WORKBENCH_DERIVED_MARKER: {
                        "protocol": cls._WORKBENCH_DERIVED_PROTOCOL,
                        "original_input_hash": original_hash,
                        "mode": "invalid_image_input",
                        "derivation_kind": "omit_invalid_inline_image_v1",
                        "omit_image_parts": deepcopy(selectors),
                    }})
        return body

    @classmethod
    def _workbench_derived_body_from_stored(cls, original, original_id, original_hash, stored, *, verify_invalid_images=True):
        marker = stored.get(cls._WORKBENCH_DERIVED_MARKER) if isinstance(stored, dict) else None
        if not isinstance(marker, dict):
            cls._workbench_derived_error()
        if marker.get("mode") == "invalid_image_input":
            payload = {
                "client_request_id": stored.get("client_request_id"),
                "original_input_hash": marker.get("original_input_hash"),
                "mode": marker.get("mode"),
                "derivation_kind": marker.get("derivation_kind"),
                "omit_image_parts": marker.get("omit_image_parts"),
            }
        else:
            payload = {
                "client_request_id": stored.get("client_request_id"),
                "original_input_hash": marker.get("original_input_hash"),
                "messages": stored.get("messages"),
                "model": stored.get("model"),
                "thinking_effort": stored.get("thinking_effort"),
                "mode": marker.get("mode"),
                "derivation_kind": marker.get("derivation_kind"),
            }
        expected = cls._workbench_derived_body(
            original, original_id, original_hash, payload, verify_invalid_images=verify_invalid_images)
        if stored != expected:
            cls._workbench_derived_error()
        return expected

    def read_retained_input(self, owner, request_id, *, source):
        """Return one exact owner-scoped durable input for trusted Workbench use."""
        self._require_workbench_derived_source(source)
        with self._db() as db:
            db.execute("BEGIN")  # Keep the review and its recognition receipts in one read snapshot.
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, request_id)).fetchone()
            if not row:
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND")
            try:
                receipt = json.loads(row[1])
                body = self.store.load_input(receipt["_input_ref"])
                from services.advanced_session_successor import retained_context_input
                if receipt.get("error_code") == "CHAT_SUPERSEDE_CURSOR_CHANGED" and "_gallery_recognition" in receipt:
                    from services.product_work import _gallery_evidence
                    if not _gallery_evidence(self.store, db, owner, receipt, self._now(),
                                             retained=(request_id, row[0], body)):
                        raise ValueError
                elif (not self._bound_workbench_retained_input(owner, request_id, row[0], receipt, body)
                        and not retained_context_input(owner, request_id, row[0], receipt, body)
                        and not self._first_turn_terminal_retained_input(
                            owner, request_id, row[0], receipt, body, self._now())
                        and not self._first_turn_unavailable_retained_input(
                            self.store, db, owner, request_id, row[0], receipt, body, self._now())
                        and not self._unavailable_child_retained_input(
                            self.store, db, owner, request_id, row[0], receipt, body, self._now())):
                    raise ValueError
            except (OSError, ValueError, TypeError, KeyError):
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE")
        return {"protocol": "task-input-v1", "kind": "text", "request_id": request_id,
                "input_hash": row[0], "input": body}

    def prepare_workbench_derived_input(self, owner, request_id, payload, *, source):
        """Freeze a Workbench-built child without accepting caller bindings/cursors."""
        self._require_workbench_derived_source(source)
        with self._db() as db:
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, request_id)).fetchone()
            if not row:
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_NOT_FOUND")
            try:
                original = json.loads(row[1])
                retained = self.store.load_input(original["_input_ref"])
                if not self._bound_workbench_retained_input(owner, request_id, row[0], original, retained):
                    raise ValueError
                if payload.get("mode") == "advanced_new_session":
                    from services.advanced_session_successor import build_body, FIELD
                    prior = self.store.read_receipt(db, "text", owner, payload.get("client_request_id"))
                    body = build_body(self.store, db, owner, request_id, payload, self._now(),
                                      frozen_proof=prior.get(FIELD) if prior else None)
                else:
                    body = self._workbench_derived_body(retained, request_id, row[0], payload)
                child_id, child_hash = self._submission_identity(owner, body)
                existing = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                      (owner, child_id)).fetchone()
                if existing:
                    saved = json.loads(existing[1])
                    stored = self.store.load_input(saved["_input_ref"])
                    if existing[0] != child_hash or stored != body:
                        raise ConversationBindingError("request identity already has different input",
                                                       code="CONVERSATION_REQUEST_CONFLICT")
                    expected_marker = self._workbench_derived_marker(
                        original_input_hash=row[0], child_input_hash=child_hash,
                        mode=payload["mode"], derivation_kind=payload["derivation_kind"],
                        omit_image_parts=body.get(self._WORKBENCH_DERIVED_MARKER, {}).get("omit_image_parts"),
                    )
                    if saved.get(self._WORKBENCH_DERIVED_MARKER) != expected_marker:
                        self._workbench_derived_error()
            except ConversationBindingError:
                raise
            except (OSError, ValueError, TypeError, KeyError):
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE")
        return body

    def validate_workbench_derived_input(self, owner, request_id, payload, *, source,
                                       _include_input_parent=False):
        """Pure local idempotency check for the API before content review/send."""
        body = self.prepare_workbench_derived_input(owner, request_id, payload, source=source)
        child_id, child_hash = self._submission_identity(owner, body)
        with self._db() as db:
            existing = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, child_id)).fetchone()
            if not existing:
                # This is intentionally only a read-side transaction.  It
                # builds the same ephemeral receipt used by submit so an
                # ineligible new child never reaches an external content
                # review, while an exact existing child above stays idempotent.
                candidate = {
                    "request_id": child_id,
                    "client_conversation_id": body["client_conversation_id"],
                    "_route": body.get("_route", "chat"),
                    "_operation": body.get("_operation", "text"),
                }
                self._prepare_supersede(db, owner, body, candidate)
                return None
            try:
                receipt = json.loads(existing[1])
                stored = self.store.load_input(receipt["_input_ref"])
                if existing[0] != child_hash or stored != body:
                    raise ValueError
            except (OSError, ValueError, TypeError, KeyError):
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE")
            if _include_input_parent:
                return self._public_derived_acceptance(receipt, stored, child_hash)
            return self._public(receipt)

    def _public_derived_acceptance(self, receipt, stored, child_hash):
        """Project provenance only after owner/hash/full durable-body validation."""
        result = self._public(receipt)
        marker = stored.get(self._WORKBENCH_DERIVED_MARKER) or {}
        if (marker.get("mode") == "incomplete"
                and marker.get("derivation_kind") == "split_attributes_v1"):
            expected = self._workbench_derived_marker(
                original_input_hash=marker["original_input_hash"], child_input_hash=child_hash,
                mode=marker["mode"], derivation_kind=marker["derivation_kind"],
            )
            parent = stored.get("parent_message_id")
            if (receipt.get(self._WORKBENCH_DERIVED_MARKER) != expected
                    or not isinstance(parent, str) or not parent or parent != parent.strip()):
                self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE")
            # Actual request_parent and successful continuation cursor retain
            # their existing meanings; neither is the frozen source parent.
            result["workbench_derived_input_parent_message_id"] = parent
        return result

    def observe_workbench_derived_acceptance(self, owner, request_id, payload, *, source):
        """Read whether one frozen advanced/incomplete successor was accepted at this instant.

        This deliberately has no submit, admission, content-review, or wake path.
        A final second local observation prevents an absent answer from masking an
        exact child registered concurrently, while still making no claim about a
        child that may be accepted after this call returns.
        """
        from services.advanced_session_successor import MODE

        # This endpoint is a local reconciliation surface, not a second
        # derivation policy. The image branch has no caller content and uses
        # the same frozen-input reconstruction as submission.
        if payload.get("mode") not in {MODE, "incomplete", "invalid_image_input"}:
            raise ConversationBindingError(
                "advanced successor acceptance requires advanced_new_session",
                code="CHAT_ADVANCED_SESSION_INVALID",
            )
        existing = self.validate_workbench_derived_input(
            owner, request_id, payload, source=source, _include_input_parent=True)
        if existing is not None:
            return existing

        # Rebuild from durable inputs after the first read.  This keeps the
        # absent proof tied to the same immutable request/body identity without
        # allocating a candidate receipt or reaching any upstream service.
        body = self.prepare_workbench_derived_input(owner, request_id, payload, source=source)
        child_id, child_hash = self._submission_identity(owner, body)
        with self._db() as db:
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, child_id)).fetchone()
            if row:
                try:
                    receipt = json.loads(row[1])
                    stored = self.store.load_input(receipt["_input_ref"])
                    if row[0] != child_hash or stored != body:
                        raise ValueError
                except (OSError, ValueError, TypeError, KeyError):
                    self._workbench_derived_error("CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE")
                return self._public_derived_acceptance(receipt, stored, child_hash)
        return {
            "state": "absent_at_observation",
            "original_request_id": request_id,
            "client_request_id": body["client_request_id"],
            "original_input_hash": payload["original_input_hash"],
            "child_input_hash": child_hash,
        }

    def submit_workbench_derived_input(self, owner, request_id, payload, *, source):
        body = self.prepare_workbench_derived_input(owner, request_id, payload, source=source)
        if body.get("_advanced_session"):
            from services.advanced_session_successor import check_fresh_read
            with self._db() as db:
                existing = self.store.read_receipt(db, "text", owner, body["client_request_id"])
                original = self.store.read_receipt(db, "text", owner, request_id)
            if existing is not None:
                # A same-ID row may have appeared after prepare's snapshot.
                # Revalidate its ID/hash/body/audit marker before returning it;
                # a deferred FIFO read never proves a child is globally absent.
                existing = self.validate_workbench_derived_input(
                    owner, request_id, payload, source=source)
                if existing is not None:
                    return existing
            if existing is None:
                # Exact-original network read is outside the write transaction;
                # use the established original-result FIFO rather than joining
                # the ordinary account-read queue.  A deferred FIFO read means
                # only this call has not created a child row or started an
                # upstream child send; another same-ID caller may accept it.
                from services.account_request_pacing import AccountRequestDeadlineExceeded
                from services.work_lifecycle import WorkLifecycleError

                # Keep the public 503 contract intentionally opaque. This
                # bounded stdout projection is for the one advanced preaccept
                # read only; it carries no account identity, ticket owner,
                # request body, URL, or credential.
                def log_preaccept_deferred(reason, diagnostic=None):
                    allowed = {
                        "admission_unavailable", "stopped", "account_unavailable", "configured_pacing",
                        "physical_read_inflight", "ticket_invalid", "clock_invalid", "clock_unavailable", "account_authority_busy",
                        "clock_lock_busy", "fifo_other", "scan_blocked", "fifo_not_head", "clock_not_due",
                        "local_slot_busy", "preaccept_read_deadline",
                    }
                    fields = {"event": "advanced_preaccept_read_admission", "reason": reason if reason in allowed
                              else "admission_unavailable", "root_ref": safe_account_ref(owner + "\0" + request_id)}
                    observed = diagnostic if isinstance(diagnostic, dict) else {}
                    prefix = observed.get("account_clock_prefix")
                    if isinstance(prefix, str) and len(prefix) == 12 and all(char in "0123456789abcdef" for char in prefix):
                        fields["account_clock_prefix"] = prefix
                    if observed.get("ticket_state") in {"none", "own", "other"}:
                        fields["ticket_state"] = observed["ticket_state"]
                    if isinstance(observed.get("ticket_retained"), bool):
                        fields["ticket_retained"] = observed["ticket_retained"]
                    position = observed.get("fifo_position")
                    if isinstance(position, int) and not isinstance(position, bool) and 0 < position <= 8:
                        fields["fifo_position"] = position
                    due = observed.get("read_due_in_ms")
                    if isinstance(due, int) and not isinstance(due, bool) and 0 <= due <= 300000:
                        fields["read_due_in_ms"] = due
                    logger.info(fields)

                admit = getattr(self.admission, "read_original_if_ready", None)
                if not callable(admit):
                    log_preaccept_deferred("admission_unavailable")
                    raise WorkLifecycleError("CHAT_ADVANCED_SESSION_PREACCEPT_READ_DEFERRED", 503)

                def read_fresh_original(_owner, _request_id):
                    # The admission arguments authorize only this durable root;
                    # keep the already-loaded original receipt as the immutable
                    # proof subject rather than accepting a replacement object.
                    if _owner != owner or _request_id != request_id:
                        raise RuntimeError("advanced original read admission changed")
                    return self.recovery_reader(original)

                diagnostic = {}
                try:
                    fresh = admit(
                        owner, request_id, read_fresh_original, original, diagnostic=diagnostic,
                        # This request has a 900-second caller budget.  The
                        # admission wait leaves the existing 60-second fresh
                        # read and response time outside its own budget.
                        reservation_scope="advanced-preaccept", wait_for_ready_seconds=720.0,
                    )
                except AccountRequestDeadlineExceeded:
                    # This occurred before this invocation reaches
                    # _submit_prepared.  It is not evidence about a concurrent
                    # same-ID invocation's durable child or upstream send.
                    log_preaccept_deferred("preaccept_read_deadline", diagnostic)
                    raise WorkLifecycleError("CHAT_ADVANCED_SESSION_PREACCEPT_READ_DEFERRED", 503) from None
                if fresh is False or fresh is NotImplemented:
                    log_preaccept_deferred(diagnostic.get("reason", "admission_unavailable"), diagnostic)
                    raise WorkLifecycleError("CHAT_ADVANCED_SESSION_PREACCEPT_READ_DEFERRED", 503)
                # Acceptance revalidates the unchanged durable proof afterwards.
                check_fresh_read(fresh, original, body["_advanced_session"])
        from services.product_work import locking_product_conversations
        with locking_product_conversations([body] if body.get("product_work") else []):
            return self._submit_prepared(owner, body, source=source)

    @staticmethod
    def _rejected_chat_successor_source(receipt, *, allow_no_final_successor=False):
        """Only a proved pre-conversation model rejection can start this path."""
        from services.conversation_binding_service import is_model_not_found_rejection
        return bool(
            receipt.get("status") == "failed"
            and receipt.get("error_code") == "MODEL_NOT_FOUND"
            and receipt.get("upstream_outcome") == "rejected"
            and receipt.get("_submission_started") is True
            and receipt.get("_route", "chat") == "chat"
            and receipt.get("_operation", "text") == "text"
            and not receipt.get("_forward_protocol")
            and receipt.get("_executing") is False
            and receipt.get("_turn_reserved") is False
            and not any(receipt.get(key) for key in (
                "recovery_claim_id", "_recovery_claim_id", "_recovery_paused", "_recovery_suppressed",
                "upstream_unfinished", "_codex_fallback_of",
            ))
            and (allow_no_final_successor or not receipt.get("_supersedes_request_id"))
            and not any(key in receipt for key in ("content", "result", "data"))
            and not receipt.get("result_file_ids") and not receipt.get("result_sediment_ids")
            and is_model_not_found_rejection(receipt)
        )

    @classmethod
    def _rejected_no_final_successor_source(cls, store, db, owner, receipt, now):
        """Recognize one typed rejection of one proved no-final successor.

        The model retry is deliberately not a general successor-of-successor
        feature.  Its rejected parent must be the sole, server-registered,
        explicit no-final child of an original UNKNOWN receipt, with both
        retained inputs and hashes still proving that exact relationship.
        """
        if (not cls._rejected_chat_successor_source(receipt, allow_no_final_successor=True)
                or receipt.get("_supersedes_no_final") is not True):
            return False
        parent_id = receipt.get("request_id")
        original_id = receipt.get("_supersedes_request_id")
        if (not isinstance(parent_id, str) or not parent_id
                or not isinstance(original_id, str) or not original_id or parent_id == original_id):
            return False
        original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, original_id)).fetchone()
        parent_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                (owner, parent_id)).fetchone()
        if not original_row or not parent_row or receipt.get("_supersedes_input_hash") != original_row[0]:
            return False
        try:
            original = json.loads(original_row[1])
            original_body = store.load_input(original["_input_ref"])
            parent_body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        if (original.get("request_id") != original_id
                or original.get("status") != "failed"
                or original.get("error_code") != "RESULT_UNRECOVERABLE"
                or original.get("upstream_outcome") != "unknown"
                or original.get("_supersedes_request_id")
                or original.get("_derived_input")
                or original.get("_upstream_terminal")
                or original.get("_executing") is not False
                or original.get("_turn_reserved") is not False
                or original.get("upstream_unfinished")
                or any(key in original for key in ("content", "result", "data"))
                or original.get("result_file_ids") or original.get("result_sediment_ids")
                or not cls._no_final_successor_source(original, now)
                or cls._submission_identity(owner, original_body) != (original_id, original_row[0])):
            return False
        for claim_key, until_key in (("_claim_id", "_claim_until"),
                                     ("recovery_claim_id", "recovery_lease_until"),
                                     ("_recovery_claim_id", "_recovery_claim_until")):
            until = original.get(until_key)
            if (original.get(claim_key) and (type(until) not in (int, float)
                                             or not math.isfinite(until) or until > now)):
                return False
            if until is not None and (type(until) not in (int, float) or not math.isfinite(until)):
                return False
        if (original_body.get("supersedes_request_id") or original_body.get("continue_after_no_final") is not None
                or original_body.get("derived_input") is not None):
            return False
        expected_parent = {**original_body, "client_request_id": parent_id,
                           "supersedes_request_id": original_id, "continue_after_no_final": True}
        if (parent_body != expected_parent
                or cls._submission_identity(owner, parent_body) != (parent_id, parent_row[0])
                or not cls._supersede_order_link(original, receipt)):
            return False
        children = TaskStore.text_successors(db, owner, original_id, include_fallback=True).fetchall()
        return len(children) == 1 and children[0][0] == parent_id

    @classmethod
    def _rejected_missing_node_successor_source(cls, store, db, owner, receipt, now):
        """Recognize the one rejected child of one stopped missing-node root.

        This is deliberately separate from ``_rejected_no_final_successor_source``:
        a missing original user node is not evidence of a no-final result
        branch.  It can only support one typed-rejection retry when every
        durable identity in R -> P still proves the exact original branch.
        """
        if (not cls._rejected_chat_successor_source(receipt, allow_no_final_successor=True)
                or receipt.get("_supersedes_no_final") is True
                or receipt.get(cls.MISSING_NODE_RETRY_FIELD) is not None):
            return False
        parent_id = receipt.get("request_id")
        original_id = receipt.get("_supersedes_request_id")
        if (not isinstance(parent_id, str) or not parent_id
                or not isinstance(original_id, str) or not original_id or parent_id == original_id):
            return False
        original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, original_id)).fetchone()
        parent_row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                                (owner, parent_id)).fetchone()
        if not original_row or not parent_row or receipt.get("_supersedes_input_hash") != original_row[0]:
            return False
        try:
            original = json.loads(original_row[1])
            original_body = store.load_input(original["_input_ref"])
            parent_body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        if (original.get("request_id") != original_id
                or original.get("status") != "failed"
                or original.get("error_code") != "RESULT_UNRECOVERABLE"
                or original.get("upstream_outcome") != "unknown"
                or original.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
                or original.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
                or original.get("_supersedes_request_id")
                or original.get("_supersedes_no_final") is True
                or original.get("_derived_input")
                or original.get("_upstream_terminal")
                or original.get("_executing") is not False
                or original.get("_turn_reserved") is not False
                or original.get("upstream_unfinished")
                or any(original.get(key) for key in (
                    "_recovery_paused", "_recovery_suppressed", "_work_key", "_completion", "_completion_of",
                ))
                or any(key in original for key in ("content", "result", "data"))
                or original.get("result_file_ids") or original.get("result_sediment_ids")
                or type(original.get("_attempt_finished_at")) not in (int, float)
                or not math.isfinite(original["_attempt_finished_at"])
                or original["_attempt_finished_at"] > now
                or type(original.get("_execution_wait_ended_at")) not in (int, float)
                or not math.isfinite(original["_execution_wait_ended_at"])
                or original["_execution_wait_ended_at"] > now
                or type(original.get("recovery_no_result_reads")) is not int
                or original["recovery_no_result_reads"] < cls.UNRECOVERABLE_QUALIFIED_READS
                or cls._submission_identity(owner, original_body) != (original_id, original_row[0])):
            return False
        for claim_key, until_key in (("_claim_id", "_claim_until"),
                                     ("recovery_claim_id", "recovery_lease_until"),
                                     ("_recovery_claim_id", "_recovery_claim_until")):
            until = original.get(until_key)
            if (original.get(claim_key) and (type(until) not in (int, float)
                                             or not math.isfinite(until) or until > now)):
                return False
            if until is not None and (type(until) not in (int, float) or not math.isfinite(until)):
                return False
        if (original_body.get("supersedes_request_id") or original_body.get("continue_after_no_final") is not None
                or original_body.get("derived_input") is not None
                or original_body.get(cls.MISSING_NODE_RETRY_FIELD) is not None):
            return False
        expected_parent = {**original_body, "client_request_id": parent_id,
                           "supersedes_request_id": original_id}
        if (parent_body != expected_parent
                or cls._submission_identity(owner, parent_body) != (parent_id, parent_row[0])
                or not cls._supersede_order_link(original, receipt)):
            return False
        children = TaskStore.text_successors(db, owner, original_id, include_fallback=True).fetchall()
        return len(children) == 1 and children[0][0] == parent_id

    @classmethod
    def _queued_image_for_missing_node_retry(
            cls, store, db, owner, original, successor, now, *, unfinished_by_conversation=None):
        """Return the one unchanged queued image explicitly bound to C, if safe.

        Queue projections may supply their existing transaction snapshot as an
        index.  The send edge deliberately omits it and reads current receipts
        again before an external write.
        """
        image_id = successor.get(cls.MISSING_NODE_RETRY_FIELD)
        if not isinstance(image_id, str) or not image_id or len(image_id) > 200:
            return None
        image = store.read_receipt(db, "image", owner, image_id)
        if not image:
            return None
        exact = ("_product_work_key", "provider_binding_id", "provider_account_identity",
                 "client_conversation_id", "conversation_id")
        if (any(not isinstance(original.get(key), str) or not original[key]
                or image.get(key) != original[key] for key in exact)
                or type(original.get("_sequence")) is not int
                or type(image.get("_sequence")) is not int
                or image["_sequence"] <= original["_sequence"]
                or image.get("status") != "queued"
                or image.get("upstream_outcome") not in (None, "not_sent", "not_submitted")
                or image.get("_submission_started") is not False
                or image.get("upstream_submission_started") not in (None, False)
                or image.get("_turn_reserved") is not False
                or image.get("_executing") is True
                or image.get("_claim_id") is not None
                or image.get("recovery_claim_id") is not None
                or image.get("_last_sent_sequence") is not None
                or type(image.get("send_count", 0)) is not int or image.get("send_count", 0) != 0
                or image.get("request_message_id")
                or image.get("result_file_ids") or image.get("result_sediment_ids") or image.get("data")
                or image.get("upstream_unfinished")
                or image.get("error_code") is not None
                or any(image.get(key) for key in ("_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of"))
                or not isinstance(image.get("_input_ref"), str) or not image["_input_ref"]):
            return None
        try:
            from services.image_task_service import _request_hash
            frozen = store.load_input(image["_input_ref"])
            payload = frozen["payload"]
            image_identity = frozen["identity"]
        except (ImportError, OSError, ValueError, TypeError, KeyError):
            return None
        if (not isinstance(payload, dict) or not isinstance(image_identity, dict)
                or frozen.get("mode") != image.get("mode")
                or image_identity.get("role") != "admin"
                or image_identity.get("_trusted_source") != image.get("_source")
                or image.get("request_hash") != _request_hash(image["mode"], payload)
                or any(payload.get(key) != image.get(key) for key in exact[1:])):
            return None
        excluded = {
            ("text", original.get("request_id")),
            ("text", successor.get("request_id")),
            ("image", image_id),
        }
        conversation = (owner, *(original[key] for key in exact[1:]))
        if unfinished_by_conversation is not None:
            if any(candidate not in excluded
                   for candidate in unfinished_by_conversation.get(conversation, ())):
                return None
        else:
            from services.pool_admission import unfinished
            for kind, other_owner, other_id, other in store.receipts(db):
                if (other_owner != owner
                        or (kind, other_id) in excluded):
                    continue
                same_conversation = all(other.get(key) == original.get(key) for key in exact[1:])
                if same_conversation and unfinished(kind, other):
                    return None
        return image

    @classmethod
    def _missing_node_model_rejection_retry(cls, store, db, owner, receipt, now, *, unfinished_by_conversation=None):
        """Validate C as the sole queued retry of typed rejected P after missing R."""
        parent_id = receipt.get("_supersedes_request_id")
        request_id = receipt.get("request_id")
        image_id = receipt.get(cls.MISSING_NODE_RETRY_FIELD)
        # This runs while the pool builds every queue view.  Keep ordinary
        # rejected/no-final rows on the constant-time path; only C can carry
        # the marker that warrants receipt/input traversal.
        if (not isinstance(image_id, str) or not image_id
                or not isinstance(parent_id, str) or not parent_id
                or not isinstance(request_id, str) or not request_id):
            return False
        parent_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                (owner, parent_id)).fetchone()
        if not parent_row or receipt.get("_supersedes_input_hash") != parent_row[0]:
            return False
        try:
            parent = json.loads(parent_row[1])
            parent_body = store.load_input(parent["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        if not cls._rejected_missing_node_successor_source(store, db, owner, parent, now):
            return False
        original_id = parent.get("_supersedes_request_id")
        original = store.read_receipt(db, "text", owner, original_id) if isinstance(original_id, str) else None
        if not original or cls._queued_image_for_missing_node_retry(
                store, db, owner, original, receipt, now,
                unfinished_by_conversation=unfinished_by_conversation) is None:
            return False
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
        expected = cls._rejected_successor_body(
            parent, parent_body, parent_id, request_id, receipt.get("client_conversation_id"),
            missing_node_retry=True, queued_image_id=receipt.get(cls.MISSING_NODE_RETRY_FIELD),
        )
        if not expected:
            return False
        if isinstance(receipt.get("_input_ref"), str):
            try:
                body = store.load_input(receipt["_input_ref"])
            except (OSError, ValueError, TypeError, KeyError):
                return False
            if body != expected:
                return False
        elif any(receipt.get(key) != expected.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id",
                "client_conversation_id", cls.MISSING_NODE_RETRY_FIELD)):
            return False
        children = TaskStore.text_successors(db, owner, parent_id, include_fallback=True).fetchall()
        return bool((row is None or cls._submission_identity(owner, expected) == (request_id, row[0]))
                    and ((row is None and not children) or (len(children) == 1 and children[0][0] == request_id))
                    and cls._supersede_order_link(parent, receipt))

    @classmethod
    def _missing_node_model_rejection_retry_consumed(cls, store, db, owner, receipt):
        """Recognize a registered R -> P -> C missing-node retry structurally.

        This deliberately ignores live status, claims, recovery fields, and
        cursor movement.  Once the immutable inputs and submission roots show
        that C was registered, later observations of R/P cannot turn C into a
        new rejected request eligible for another successor or Codex fallback.
        """
        parent_id = receipt.get("_supersedes_request_id")
        request_id = receipt.get("request_id")
        image_id = receipt.get(cls.MISSING_NODE_RETRY_FIELD)
        if (not isinstance(parent_id, str) or not parent_id
                or not isinstance(request_id, str) or not request_id
                or not isinstance(image_id, str) or not image_id):
            return False
        parent_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                (owner, parent_id)).fetchone()
        if not parent_row or receipt.get("_supersedes_input_hash") != parent_row[0]:
            return False
        try:
            parent = json.loads(parent_row[1])
        except (TypeError, ValueError):
            return False
        original_id = parent.get("_supersedes_request_id")
        if (parent.get("_supersedes_no_final") is True
                or not isinstance(original_id, str) or not original_id):
            return False
        original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, original_id)).fetchone()
        if not original_row or parent.get("_supersedes_input_hash") != original_row[0]:
            return False
        try:
            original = json.loads(original_row[1])
            original_body = store.load_input(original["_input_ref"])
            parent_body = store.load_input(parent["_input_ref"])
            body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        image = store.read_receipt(db, "image", owner, image_id)
        if not image:
            return False
        try:
            from services.image_task_service import _request_hash
            image_body = store.load_input(image["_input_ref"])
            image_payload = image_body["payload"]
            image_identity = image_body["identity"]
        except (ImportError, OSError, ValueError, TypeError, KeyError):
            return False
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
        root_children = TaskStore.text_successors(db, owner, original_id, include_fallback=True).fetchall()
        parent_children = TaskStore.text_successors(db, owner, parent_id, include_fallback=True).fetchall()
        expected_parent = {**original_body, "client_request_id": parent_id,
                           "supersedes_request_id": original_id}
        expected = {**deepcopy(parent_body), "client_request_id": request_id,
                    "supersedes_request_id": parent_id,
                    cls.MISSING_NODE_RETRY_FIELD: image_id}
        return bool(
            row
            and original.get("request_id") == original_id
            and original.get("_supersedes_request_id") is None
            and original.get("_supersedes_no_final") is not True
            and original.get("_derived_input") is None
            and cls._submission_identity(owner, original_body) == (original_id, original_row[0])
            and parent.get("request_id") == parent_id
            and parent_body == expected_parent
            and cls._submission_identity(owner, parent_body) == (parent_id, parent_row[0])
            and receipt.get("_supersedes_input_hash") == parent_row[0]
            and body == expected
            and cls._submission_identity(owner, body) == (request_id, row[0])
            and parent.get("_supersedes_request_message_id") == original.get("request_message_id")
            and parent.get("_submission_parent_message_id") == original_body.get("parent_message_id")
            and receipt.get("_supersedes_request_message_id") == parent.get("request_message_id")
            and receipt.get("_submission_parent_message_id") == parent_body.get("parent_message_id")
            and all(parent.get(key) == receipt.get(key) == original_body.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id"))
            and len(root_children) == 1 and root_children[0][0] == parent_id
            and len(parent_children) == 1 and parent_children[0][0] == request_id
            # A4 is identified by its owner-local receipt and immutable input,
            # never by a later queued/running/terminal status.  This lets the
            # lifecycle retain the relation after A4 has been claimed while
            # still refusing a changed task or a same-id task from another owner.
            and image.get("id") == image_id and image.get("owner_id") == owner
            and isinstance(image_payload, dict) and isinstance(image_identity, dict)
            and image_body.get("mode") == image.get("mode")
            and image_identity.get("role") == "admin"
            and image_identity.get("_trusted_source") == image.get("_source")
            and image.get("request_hash") == _request_hash(image["mode"], image_payload)
            and image.get("_product_work_key") == original.get("_product_work_key") == parent.get("_product_work_key") == receipt.get("_product_work_key")
            and all(image.get(key) == original_body.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
            and all(image_payload.get(key) == image.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
            and all(type(item.get("_sequence")) is int for item in (original, parent, image, receipt))
            and original["_sequence"] < parent["_sequence"] < image["_sequence"] < receipt["_sequence"]
        )

    @classmethod
    def _no_final_model_rejection_retry(cls, store, db, owner, receipt, now):
        """Recognize an already-registered no-final model-retry lineage.

        This is intentionally structural rather than live eligibility.  Once C
        exists, a later result or claim on R/P must stop further fallbacks and
        missing-node resends; it must never make the consumed C look like a
        fresh standalone model rejection.
        """
        parent_id = receipt.get("_supersedes_request_id")
        request_id = receipt.get("request_id")
        if not isinstance(parent_id, str) or not parent_id or not isinstance(request_id, str) or not request_id:
            return False
        parent_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                (owner, parent_id)).fetchone()
        if not parent_row or receipt.get("_supersedes_input_hash") != parent_row[0]:
            return False
        try:
            parent = json.loads(parent_row[1])
        except (TypeError, ValueError):
            return False
        original_id = parent.get("_supersedes_request_id")
        if (parent.get("_supersedes_no_final") is not True
                or not isinstance(original_id, str) or not original_id):
            return False
        original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, original_id)).fetchone()
        if not original_row or parent.get("_supersedes_input_hash") != original_row[0]:
            return False
        try:
            original = json.loads(original_row[1])
            original_body = store.load_input(original["_input_ref"])
            parent_body = store.load_input(parent["_input_ref"])
            body = store.load_input(receipt["_input_ref"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
        expected_parent = {**original_body, "client_request_id": parent_id,
                           "supersedes_request_id": original_id, "continue_after_no_final": True}
        expected = {**deepcopy(parent_body), "client_request_id": request_id,
                    "supersedes_request_id": parent_id}
        expected.pop("continue_after_no_final", None)
        return bool(
            row
            and original.get("request_id") == original_id
            and original.get("_supersedes_request_id") is None
            and original.get("_derived_input") is None
            and cls._submission_identity(owner, original_body) == (original_id, original_row[0])
            and parent.get("request_id") == parent_id
            and parent_body == expected_parent
            and cls._submission_identity(owner, parent_body) == (parent_id, parent_row[0])
            and receipt.get("_supersedes_input_hash") == parent_row[0]
            and body == expected
            and cls._submission_identity(owner, body) == (request_id, row[0])
            # Do not use live cursor fields here. A late upstream result may
            # advance R/P after C was registered; these links are instead the
            # durable frozen inputs and their receipt-time submission roots.
            and parent.get("_supersedes_input_hash") == original_row[0]
            and parent.get("_supersedes_request_message_id") == original.get("request_message_id")
            and parent.get("_submission_parent_message_id") == original_body.get("parent_message_id")
            and receipt.get("_supersedes_request_message_id") == parent.get("request_message_id")
            and receipt.get("_submission_parent_message_id") == parent_body.get("parent_message_id")
            and all(parent.get(key) == receipt.get(key) == original_body.get(key) for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id"))
        )

    @classmethod
    def _native_no_final_successor_source(cls, store, db, owner, receipt, now, *, successor_id, successor_sequence):
        """Return the proved R -> P -> N chain eligible for one native N -> C continuation.

        ``N`` is already a submitted model-retry whose user node exists but
        has no final answer.  This is deliberately narrower than the
        structural lineage recognizer: registration and execution must still
        reject a late R result, a live N claim, or a second direct child.
        """
        if (not isinstance(successor_id, str) or not successor_id
                or receipt.get("_supersedes_no_final") is True
                or not cls._no_final_model_rejection_retry(store, db, owner, receipt, now)):
            return None
        parent_id = receipt.get("_supersedes_request_id")
        parent_row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, parent_id)).fetchone()
        if not parent_row:
            return None
        try:
            parent = json.loads(parent_row[0])
        except (TypeError, ValueError):
            return None
        if (not cls._rejected_no_final_successor_source(store, db, owner, parent, now)
                or any(parent.get(key) for key in ("_claim_id", "recovery_claim_id", "_recovery_claim_id",
                                                   "_work_key", "_completion", "_completion_of",
                                                   "_recovery_paused", "_recovery_suppressed"))
                or any(parent.get(key) is not None for key in ("_claim_until", "recovery_lease_until",
                                                               "_recovery_claim_until"))):
            return None
        parent_children = TaskStore.text_successors(db, owner, parent_id, include_fallback=True).fetchall()
        if len(parent_children) != 1 or parent_children[0][0] != receipt.get("request_id"):
            return None
        original_id = parent.get("_supersedes_request_id")
        original = store.read_receipt(db, "text", owner, original_id) if isinstance(original_id, str) else None
        if not original:
            return None
        if (receipt.get("status") != "failed"
                or receipt.get("error_code") != "RESULT_UNRECOVERABLE"
                or receipt.get("upstream_outcome") != "unknown"
                or receipt.get("recovery_reason") != "REQUEST_RESULT_NOT_FOUND"
                or not cls._no_final_successor_source(receipt, now)
                or receipt.get("_submission_started") is not True
                or receipt.get("_upstream_terminal")
                or receipt.get("_derived_input")
                or receipt.get("_public_session_ref") or receipt.get("_public_route")
                or receipt.get("_forward") or receipt.get("_forward_protocol")
                or receipt.get("_executing") is not False or receipt.get("_turn_reserved") is not False
                or any(key in receipt for key in ("content", "result", "data"))
                or receipt.get("result_file_ids") or receipt.get("result_sediment_ids")
                or any(receipt.get(key) for key in ("_work_key", "_completion", "_completion_of",
                                                    "_recovery_paused", "_recovery_suppressed"))):
            return None
        for claim_key, until_key in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until"),
                                     ("_recovery_claim_id", "_recovery_claim_until")):
            if receipt.get(claim_key) or receipt.get(until_key) is not None:
                return None
        root_parent = original.get("request_parent_message_id") or original.get("_submission_parent_message_id")
        native_parent = receipt.get("request_parent_message_id")
        if not all(isinstance(value, str) and value for value in (
                original.get("request_message_id"), root_parent, parent.get("request_message_id"),
                receipt.get("request_message_id"), native_parent)):
            return None
        children = TaskStore.text_successors(db, owner, receipt["request_id"], include_fallback=True).fetchall()
        if children and (len(children) != 1 or children[0][0] != successor_id):
            return None
        sequence = (original.get("_sequence"), parent.get("_sequence"), receipt.get("_sequence"), successor_sequence)
        if (any(type(value) is not int or value <= 0 for value in sequence)
                or not (sequence[0] < sequence[1] < sequence[2] < sequence[3])):
            return None
        return {"original": original, "parent": parent}

    @classmethod
    def _rejected_successor_body(cls, original, retained, previous_id, request_id, client_conversation_id,
                                 *, model_rejection_retry=False, missing_node_retry=False,
                                 queued_image_id=None):
        """Freeze a Chat retry to the rejected original's exact identity/input."""
        if (not cls._rejected_chat_successor_source(
                    original, allow_no_final_successor=model_rejection_retry or missing_node_retry)
                or (not model_rejection_retry and not missing_node_retry and (retained.get("supersedes_request_id")
                                                    or retained.get("derived_input") is not None
                                                    or retained.get("continue_after_no_final") is not None))
                or (model_rejection_retry and retained.get("continue_after_no_final") is not True)
                or (missing_node_retry and (retained.get("derived_input") is not None
                                             or retained.get("continue_after_no_final") is not None
                                             or retained.get(cls.MISSING_NODE_RETRY_FIELD) is not None))
                or (missing_node_retry and not isinstance(queued_image_id, str))
                or retained.get("client_conversation_id") != client_conversation_id
                or original.get("client_conversation_id") != client_conversation_id):
            return None
        bound = {}
        for field in ("provider_binding_id", "provider_account_identity"):
            value = original.get(field)
            retained_value = retained.get(field)
            if not isinstance(value, str) or not value or retained_value not in (None, "", value):
                return None
            bound[field] = value
        conversation, parent = original.get("conversation_id"), original.get("parent_message_id")
        if conversation or parent:
            if (not isinstance(conversation, str) or not conversation or not isinstance(parent, str) or not parent
                    or retained.get("conversation_id") != conversation or retained.get("parent_message_id") != parent):
                return None
            bound.update(conversation_id=conversation, parent_message_id=parent)
        elif retained.get("conversation_id") not in {None, ""} or retained.get("parent_message_id") not in {None, ""}:
            return None
        frozen = deepcopy(retained)
        if model_rejection_retry:
            frozen.pop("continue_after_no_final", None)
        result = {**frozen, **bound, "client_request_id": request_id,
                  "supersedes_request_id": previous_id,
                  "client_conversation_id": client_conversation_id}
        if missing_node_retry:
            result[cls.MISSING_NODE_RETRY_FIELD] = queued_image_id
        return result

    def submission_input(self, owner, body):
        """Resolve an explicit internal reference; callers cannot replace original content."""
        if "retry_unsent_request_id" in body:
            return self._unsent_retry_input(owner, body)
        if "supersedes_request_id" not in body:
            if "continue_after_no_final" in body:
                raise ConversationBindingError("no-final continuation requires an original request", code="CHAT_SUPERSEDE_INVALID")
            if "continue_after_incomplete" in body:
                raise ConversationBindingError("incomplete continuation requires an original request", code="CHAT_SUPERSEDE_INVALID")
            if "derived_input" in body:
                raise ConversationBindingError("derived input requires original request", code="CHAT_DERIVED_INPUT_INVALID")
            return body
        request_id = body.get("client_request_id")
        with self._db() as db:
            existing = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            conflict = "CONVERSATION_REQUEST_CONFLICT" if existing else "CHAT_SUPERSEDE_INVALID"
            def reject():
                raise ConversationBindingError("original successor input cannot be changed", code=conflict)
            missing_node_retry = set(body) == self.MISSING_NODE_RETRY_FIELDS
            rejected_minimal = set(body) == self.REJECTED_SUPERSEDE_FIELDS or missing_node_retry
            if rejected_minimal:
                if (not owner or any(not isinstance(body.get(key), str) or not body[key].strip()
                                     or body[key] != body[key].strip() for key in self.REJECTED_SUPERSEDE_FIELDS)
                        or len(request_id) > 200 or len(body["supersedes_request_id"]) > 200
                        or request_id == body["supersedes_request_id"]):
                    reject()
                original_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                          (owner, body["supersedes_request_id"])).fetchone()
                if not original_row:
                    reject()
                try:
                    if existing:
                        saved_receipt = json.loads(existing[1])
                        saved = self.store.load_input(saved_receipt["_input_ref"])
                        if (saved_receipt.get("_supersedes_request_id") != body["supersedes_request_id"]
                                or self._submission_identity(owner, saved) != (request_id, existing[0])
                                or saved.get("client_conversation_id") != body["client_conversation_id"]
                                # The image is part of C's immutable four-field
                                # identity.  A same ID is a read only when it
                                # names this exact frozen image continuation.
                                or bool(saved.get(self.MISSING_NODE_RETRY_FIELD)) != missing_node_retry
                                or (missing_node_retry and saved.get(self.MISSING_NODE_RETRY_FIELD)
                                    != body.get(self.MISSING_NODE_RETRY_FIELD))):
                            reject()
                        # A same-ID retry is a read of its frozen child. Its
                        # parent can legitimately become terminal after submit.
                        return saved
                    original = json.loads(original_row[1])
                    retained = self.store.load_input(original["_input_ref"])
                    if self._submission_identity(owner, retained) != (body["supersedes_request_id"], original_row[0]):
                        reject()
                    missing_node_parent = self._rejected_missing_node_successor_source(
                        self.store, db, owner, original, self._now())
                    # A typed rejection P after a missing R has exactly one
                    # continuation shape: C must bind its own queued image.
                    # Do not let that P re-enter the historic direct-rejection
                    # envelope with the fourth field silently omitted.
                    if missing_node_parent and not missing_node_retry:
                        reject()
                    direct_rejection = (not missing_node_retry
                                        and self._rejected_chat_successor_source(original)
                                        and not missing_node_parent)
                    model_rejection_retry = (not direct_rejection and self._rejected_no_final_successor_source(
                        self.store, db, owner, original, self._now()))
                    missing_node_model_retry = (not direct_rejection and not model_rejection_retry and missing_node_retry
                        and missing_node_parent)
                    if not (direct_rejection or model_rejection_retry or missing_node_model_retry):
                        reject()
                    # Conversely, an explicit image marker cannot be attached
                    # to an ordinary direct/no-final rejection: it has no A4
                    # ordering contract and must never be silently dropped.
                    if missing_node_retry and not missing_node_model_retry:
                        reject()
                    expected = self._rejected_successor_body(
                        original, retained, body["supersedes_request_id"], request_id, body["client_conversation_id"],
                        model_rejection_retry=model_rejection_retry,
                        missing_node_retry=missing_node_model_retry,
                        queued_image_id=body.get(self.MISSING_NODE_RETRY_FIELD),
                    )
                    if expected is None:
                        reject()
                except (OSError, ValueError, TypeError, KeyError):
                    reject()
                return expected
            derived = "derived_input" in body
            no_final = "continue_after_no_final" in body
            incomplete = "continue_after_incomplete" in body
            no_final_derived = body.get("derived_input") in ({"kind": "attributes_required_only_v4"}, {"kind": "combined_copy_compact_v1"})
            incomplete_derived = body.get("derived_input") == {"kind": "combined_copy_compact_v1"}
            if (set(body) != self.SUPERSEDE_FIELDS | ({"derived_input"} if derived else set()) | ({"continue_after_no_final"} if no_final else set()) | ({"continue_after_incomplete"} if incomplete else set()) or not owner
                    or no_final and (body["continue_after_no_final"] is not True or derived and not no_final_derived)
                    or incomplete and (body["continue_after_incomplete"] is not True or not incomplete_derived)
                    or no_final and incomplete
                    or no_final_derived and not (no_final or incomplete)
                    or any(not isinstance(body.get(k), str) or not body[k].strip() or body[k] != body[k].strip() for k in self.SUPERSEDE_FIELDS)
                    or len(request_id) > 200 or len(body["supersedes_request_id"]) > 200
                    or request_id == body["supersedes_request_id"]):
                reject()
            row = existing or db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                         (owner, body["supersedes_request_id"])).fetchone()
            if not row:
                reject()
            receipt = json.loads(row[1])
            # A typed pre-conversation model rejection has exactly one narrow
            # envelope: clients cannot restate even matching bound identity.
            if self._rejected_chat_successor_source(receipt):
                reject()
            try:
                retained = self.store.load_input(receipt["_input_ref"])
                if self._submission_identity(owner, retained) != (receipt["request_id"], row[0]):
                    reject()
            except (OSError, ValueError, TypeError, KeyError):
                reject()
            expected = {**retained, "client_request_id": request_id, "supersedes_request_id": body["supersedes_request_id"]}
            if no_final and not existing:
                expected["continue_after_no_final"] = True
            if incomplete and not existing:
                expected["continue_after_incomplete"] = True
            if derived and not existing:
                from services.category_directory_derivation import derive_retained_input
                expected, _ = derive_retained_input(retained, request_id, body["supersedes_request_id"], body["derived_input"],
                                                    no_final=no_final, incomplete=incomplete)
            if existing and retained.get("supersedes_request_id") != body["supersedes_request_id"]:
                reject()
            if existing and ("derived_input" in retained) != derived:
                reject()
            if existing and ("continue_after_no_final" in retained) != no_final:
                reject()
            if existing and ("continue_after_incomplete" in retained) != incomplete:
                reject()
            if any(expected.get(k) != v for k, v in body.items()):
                reject()
            return expected

    @classmethod
    def _known_unsent_binding_retry_source(cls, receipt, now):
        """The only original which may donate retained input to a new retry ID.

        This is deliberately a binding failure before the first send, not a
        recovery path for a possibly sent or UNKNOWN request.  An expired
        claim is historical evidence; a live/malformed claim remains a hard
        stop.  Timeline stages are limited to local acceptance/claiming and
        must contain no send edge.
        """
        timeline = receipt.get("_execution_timeline")
        if (receipt.get("status") != "failed"
                or receipt.get("error_code") != "CONVERSATION_BINDING_MISMATCH"
                or receipt.get("upstream_outcome") != "not_sent"
                or receipt.get("_route", "chat") != "chat"
                or receipt.get("_operation", "text") != "text"
                or receipt.get("_forward_protocol")
                or receipt.get("_submission_started") is not False
                or receipt.get("_executing") is not False
                or receipt.get("_turn_reserved") is not False
                or receipt.get("upstream_unfinished")
                or receipt.get("_upstream_terminal")
                or receipt.get("_supersedes_request_id")
                or receipt.get("_retry_unsent_of")
                or any(receipt.get(key) for key in (
                    "_recovery_paused", "_recovery_suppressed", "_work_key",
                    "_completion", "_completion_of", "_retry_cursor",
                ))
                or any(key in receipt for key in ("content", "result", "data"))
                or receipt.get("result_file_ids") or receipt.get("result_sediment_ids")
                or (receipt.get("send_count") is not None
                    and (type(receipt.get("send_count")) is not int or receipt.get("send_count") != 0))
                or receipt.get("_last_sent_sequence") is not None
                or receipt.get("_send_sequence") is not None
                or receipt.get("upstream_submission_started") not in (None, False)
                or not isinstance(receipt.get("_input_ref"), str)
                or not receipt["_input_ref"]
                or not isinstance(timeline, list)
                or any(not isinstance(item, dict) for item in timeline)
                or not (
                    [item.get("stage") for item in timeline]
                    in (["accepted"], ["accepted", "execution_claimed"])
                    or ([item.get("stage") for item in timeline]
                        == ["accepted", "execution_claimed", "task_finished"]
                        and timeline[-1].get("task_status") == "failed")
                )):
            return False
        for claim_key, until_key in (("_claim_id", "_claim_until"),
                                     ("recovery_claim_id", "recovery_lease_until"),
                                     ("_recovery_claim_id", "_recovery_claim_until")):
            claim, until = receipt.get(claim_key), receipt.get(until_key)
            if claim is not None and (type(until) not in (int, float) or not math.isfinite(until) or until > now):
                return False
            if until is not None and (type(until) not in (int, float) or not math.isfinite(until)):
                return False
        return True

    @classmethod
    def _unsent_retry_body_at(cls, owner, original_id, original_hash, original, retained, envelope, request_id, *, now):
        """Derive the sole permitted child input without exposing P's messages."""
        def invalid():
            raise ConversationBindingError("unsent retry envelope is invalid", code="CHAT_UNSENT_RETRY_INVALID")
        if (set(envelope) != cls.RETRY_UNSENT_FIELDS or not owner
                or any(not isinstance(envelope.get(key), str) or not envelope[key].strip()
                      or envelope[key] != envelope[key].strip() for key in cls.RETRY_UNSENT_FIELDS)
                or request_id != envelope.get("client_request_id")
                or original_id != envelope.get("retry_unsent_request_id")
                or request_id == original_id
                or cls._submission_identity(owner, retained) != (original_id, original_hash)
                or not cls._known_unsent_binding_retry_source(original, now)):
            invalid()
        # Four durable binding identities cannot be rebound.  B is a fresh
        # parent cursor and is validated by the normal binding runner outside
        # this SQLite transaction before it reaches an upstream send.
        for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"):
            if original.get(key) != envelope[key] or retained.get(key) != envelope[key]:
                invalid()
        if (retained.get("client_request_id") != original_id
                or retained.get("supersedes_request_id") is not None
                or retained.get("retry_unsent_request_id") is not None
                or retained.get("derived_input") is not None
                or retained.get("continue_after_no_final") is not None
                or retained.get("continue_after_incomplete") is not None):
            invalid()
        try:
            from services.product_work import normalize_product_work
            original_product = normalize_product_work(retained.get("product_work"))
        except Exception:
            invalid()
        if original_product is None or original.get("_product_work") != original_product:
            invalid()
        old_step = original_product["step_ref"]
        prefix = "direct-listing.content.copy:"
        # Keep the established copy-attempt address for existing consumers.
        # Other ProductWork callers retain their opaque logical step: a retry
        # replaces an attempt, not the caller's business operation.
        if old_step.startswith(prefix):
            if old_step != prefix + original_id:
                invalid()
            new_product = {**original_product, "step_ref": prefix + request_id}
        else:
            new_product = dict(original_product)
        try:
            from services.product_work import normalize_product_work
            new_product = normalize_product_work(new_product)
        except Exception:
            invalid()
        return {**retained,
                "client_request_id": request_id,
                "retry_unsent_request_id": original_id,
                "provider_binding_id": envelope["provider_binding_id"],
                "provider_account_identity": envelope["provider_account_identity"],
                "client_conversation_id": envelope["client_conversation_id"],
                "conversation_id": envelope["conversation_id"],
                "parent_message_id": envelope["parent_message_id"],
                "product_work": new_product}

    def _unsent_retry_body(self, owner, original_id, original_hash, original, retained, envelope, request_id):
        return self._unsent_retry_body_at(owner, original_id, original_hash, original, retained, envelope,
                                          request_id, now=self._now())

    def _unsent_retry_input(self, owner, envelope):
        request_id = envelope.get("client_request_id")
        original_id = envelope.get("retry_unsent_request_id")
        with self._db() as db:
            existing = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                  (owner, request_id)).fetchone()
            if existing:
                try:
                    receipt = json.loads(existing[1])
                    saved = self.store.load_input(receipt["_input_ref"])
                    if (receipt.get("_retry_unsent_of") != original_id
                            or self._submission_identity(owner, saved) != (request_id, existing[0])
                            or any(saved.get(key) != value for key, value in envelope.items())):
                        raise ValueError
                    return saved
                except (OSError, ValueError, TypeError, KeyError):
                    raise ConversationBindingError("request identity already has different input",
                                                   code="CONVERSATION_REQUEST_CONFLICT") from None
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, original_id)).fetchone()
            if not row:
                raise ConversationBindingError("unsent retry envelope is invalid", code="CHAT_UNSENT_RETRY_INVALID")
            try:
                original = json.loads(row[1])
                retained = self.store.load_input(original["_input_ref"])
                return self._unsent_retry_body(owner, original_id, row[0], original, retained, envelope, request_id)
            except (OSError, ValueError, TypeError, KeyError, ConversationBindingError) as exc:
                if isinstance(exc, ConversationBindingError):
                    raise
                raise ConversationBindingError("unsent retry envelope is invalid", code="CHAT_UNSENT_RETRY_INVALID") from None

    @classmethod
    def _reconciled_queued_inputs_match(cls, store, db, owner, successor, previous, body, original_body):
        """Keep attempt-addressed listing steps distinct without changing either input.

        The trusted listing caller explicitly confirms the same logical write.
        Node's accessory step address is writeName:writeAttemptId, and its
        client_request_id is that same attempt UUID. No other step grammar is
        accepted by this compatibility path.
        """
        mode = successor.get(cls._RECONCILED_ATTEMPT_STEP)
        if mode is None:
            return body == {**original_body, "client_request_id": successor.get("request_id")}
        if mode is not True or successor.get("_supersedes_no_final") is not True:
            return False
        return cls._same_recognition_inputs(store, db, owner, successor, previous, body, original_body)

    @staticmethod
    def _same_recognition_inputs(store, db, owner, successor, previous, body, original_body):
        from services.product_work import _key, normalize_product_work
        from services.work_lifecycle import WorkLifecycleError
        try:
            metadata = [normalize_product_work(value.get("product_work")) for value in (original_body, body)]
            if not all(isinstance(value, dict) for value in metadata):
                return False
            for receipt, value in zip((previous, successor), metadata):
                rid = receipt.get("request_id")
                if (not isinstance(rid, str) or str(uuid.UUID(rid)) != rid
                        or value["step_ref"] != "direct-listing.accessory.recognition:" + rid
                        or receipt.get("_product_work") != value
                        or receipt.get("_source") != "internal:listing"
                        or receipt.get("_scheduling_owner") != "internal:listing"):
                    return False
            original_meta, child_meta = metadata
            if (original_meta["step_ref"] == child_meta["step_ref"]
                    or child_meta != {**original_meta, "step_ref": child_meta["step_ref"]}
                    or body != {**original_body, "client_request_id": successor["request_id"],
                                "product_work": child_meta}):
                return False
            key = _key("internal:listing", owner, original_meta["product_ref"])
            parent = store.runtime(db, key)
            if (not isinstance(parent, dict) or parent.get("key") != key or parent.get("owner") != owner
                    or parent.get("source") != "internal:listing"
                    or parent.get("product_ref") != original_meta["product_ref"]
                    or parent.get("fairness") != original_meta.get("fairness")
                    or not isinstance(parent.get("members"), list)):
                return False
            for receipt, value in zip((previous, successor), metadata):
                member = {"kind": "text", "owner": owner, "request_id": receipt["request_id"],
                          "step_ref": value["step_ref"]}
                matches = [m for m in parent["members"] if isinstance(m, dict)
                           and m.get("request_id") == receipt["request_id"]]
                if receipt.get("_product_work_key") != key or matches != [member]:
                    return False
            return True
        except (ValueError, TypeError, KeyError, AttributeError, WorkLifecycleError):
            return False

    @classmethod
    def _validate_reconciled_queued_inputs(cls, store, db, owner, successor, previous, previous_hash, original_body,
                                           *, propagate_input_io=False):
        """Check the frozen pair independently of the predecessor's current outcome."""
        def reject():
            raise ConversationBindingError("queued successor reconciliation is no longer valid",
                                           code="CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE")
        request_id = successor.get("request_id")
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, request_id)).fetchone()
        if not row:
            reject()
        try:
            stored = json.loads(row[1])
            body = store.load_input(successor.get("_input_ref"))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if propagate_input_io and isinstance(exc, OSError):
                raise
            reject()
        if not isinstance(body, dict) or not isinstance(original_body, dict):
            reject()
        if ((successor.get("_supersedes_no_final") is not None
             and successor.get("_supersedes_no_final") is not True)
                or stored.get("request_id") != request_id
                or cls._submission_identity(owner, body) != (request_id, row[0])
                or cls._submission_identity(owner, original_body) != (previous.get("request_id"), previous_hash)
                or not cls._reconciled_queued_inputs_match(store, db, owner, successor, previous, body, original_body)
                or "supersedes_request_id" in body):
            reject()
        required = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id", "_source", "_scheduling_owner", "model")
        if any(not previous.get(key) or successor.get(key) != previous.get(key) for key in required):
            reject()
        if previous.get("_source") != "internal:listing" or previous.get("_scheduling_owner") != "internal:listing":
            reject()
        sequence = (previous.get("_sequence"), successor.get("_sequence"))
        if (any(type(value) is not int or value <= 0 for value in sequence)
                or not sequence[0] < sequence[1]):
            reject()

    @classmethod
    def _validate_reconciled_queued_successor(cls, store, db, owner, successor, previous, previous_hash, original_body, now,
                                              *, propagate_input_io=False):
        """Revalidate the frozen, pre-accepted queued child at both send guards."""
        def reject():
            raise ConversationBindingError("queued successor reconciliation is no longer valid",
                                           code="CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE")
        cls._validate_reconciled_queued_inputs(store, db, owner, successor, previous, previous_hash, original_body,
                                               propagate_input_io=propagate_input_io)
        no_final = successor.get("_supersedes_no_final") is True
        common_invalid = (previous.get("_route", "chat") != "chat" or previous.get("_operation", "text") != "text"
                or previous.get("_forward_protocol") or previous.get("_public_session_ref")
                or previous.get("_expected_sends") != 1
                or previous.get("status") != "failed" or previous.get("error_code") != "RESULT_UNRECOVERABLE"
                or previous.get("upstream_outcome") != "unknown"
                or previous.get("_submission_started") is not True
                or type(previous.get("_attempt_finished_at")) not in (int, float)
                or not math.isfinite(previous["_attempt_finished_at"])
                or type(previous.get("_execution_wait_ended_at")) not in (int, float)
                or not math.isfinite(previous["_execution_wait_ended_at"])
                or previous.get("_executing") or previous.get("_turn_reserved")
                or previous.get("_upstream_terminal") or previous.get("_recovery_paused")
                or previous.get("_recovery_suppressed") or previous.get("_work_key")
                or previous.get("_completion") or previous.get("_completion_of")
                or previous.get("_supersedes_request_id")
                or any(previous.get(key) is not None for key in ("content", "result", "data")))
        if common_invalid:
            reject()
        if no_final:
            if not cls._no_final_successor_source(previous, now):
                reject()
        elif (previous.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
              or previous.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"):
            reject()
        for claim, until in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until"),
                             ("_recovery_claim_id", "_recovery_claim_until")):
            if previous.get(claim) or previous.get(until) is not None:
                reject()

    @staticmethod
    def _supersede_order_link(previous, successor, *, rejected_model=None):
        """A server-registered successor releases only its own predecessor's order head."""
        if not isinstance(previous, dict) or not isinstance(successor, dict):
            return False
        if successor.get("_confirmed_terminal_successor") is not None:
            from services.confirmed_terminal_attempt import FIELD, saved_text_terminal_kind
            marker = successor[FIELD]
            proof = saved_text_terminal_kind(previous or {}, time.time(), saved_successor=(
                successor.get("status") == "succeeded" and successor.get("upstream_outcome") == "completed"
                and successor.get("_submission_started") is True and successor.get("upstream_unfinished") is False))
            evidence = (previous or {}).get("_turn_end_evidence") or {}
            return bool(isinstance(marker, dict) and proof
                and marker.get("previous_request_id") == previous.get("request_id")
                and successor.get("_supersedes_request_id") == previous.get("request_id")
                and successor.get("_submission_parent_message_id") == evidence.get("final_message_id")
                and all(successor.get(k) == previous.get(k) and previous.get(k) for k in (
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id", "model")))
        if successor.get("_text_account_successor") is not None:
            from services.text_account_successor import order_link
            return order_link(previous, successor)
        if successor.get("_text_account_handoff") is not None:
            from services.text_account_handoff import order_link
            return order_link(previous, successor)
        if rejected_model is None:
            rejected_model = (TextTaskService._rejected_chat_successor_source(previous)
                              or previous.get("_supersedes_no_final") is True
                              and TextTaskService._rejected_chat_successor_source(
                                  previous, allow_no_final_successor=True))
        audit = successor.get("_derived_input") or {}
        attributes_upgrade = isinstance(audit, dict) and audit.get("kind") == "attributes_required_only_v4"
        compact_upgrade = isinstance(audit, dict) and audit.get("kind") == "combined_copy_compact_v1"
        model_upgrade = bool(attributes_upgrade
            and successor.get("_supersedes_no_final") is True
            and previous and previous.get("model") == audit.get("original_model") == "gpt-5-6-instant"
            and audit.get("original_thinking_effort") == "standard"
            and successor.get("model") == audit.get("model") == "gpt-5-6-thinking"
            and audit.get("thinking_effort") == "high")
        workbench_upgrade = isinstance(successor.get(TextTaskService._WORKBENCH_DERIVED_MARKER), dict)
        shared = bool(previous and successor.get("_supersedes_request_id") == previous.get("request_id")
            and successor.get("request_id") != previous.get("request_id")
            and successor.get("_supersedes_input_hash") and successor.get("_input_ref")
            and not previous.get("_public_session_ref") and not successor.get("_public_session_ref")
            and successor.get("_route", "chat") == previous.get("_route", "chat") == "chat"
            and successor.get("_operation", "text") == previous.get("_operation", "text") == "text"
            and not successor.get("_forward_protocol") and not previous.get("_forward_protocol")
            and (model_upgrade if attributes_upgrade else workbench_upgrade or successor.get("model") == previous.get("model"))
            and (not compact_upgrade or successor.get("_supersedes_no_final") is True
                 or successor.get("_supersedes_incomplete") is True))
        if not shared:
            return False
        if rejected_model:
            shared_binding = all(successor.get(k) == previous.get(k) and previous.get(k) for k in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id"))
            if not shared_binding:
                return False
            if not previous.get("conversation_id") and not previous.get("parent_message_id"):
                return bool(not successor.get("conversation_id") and not successor.get("parent_message_id")
                            and not successor.get("_supersedes_request_message_id")
                            and not successor.get("_submission_parent_message_id"))
            return bool(successor.get("_supersedes_request_message_id") == previous.get("request_message_id")
                        and all(successor.get(k) == previous.get(k) and previous.get(k) for k in (
                            "conversation_id",))
                        and successor.get("_submission_parent_message_id") == previous.get("parent_message_id"))
        return bool(successor.get("_supersedes_request_message_id") == previous.get("request_message_id")
                    and all(successor.get(k) == previous.get(k) and previous.get(k) for k in (
                        "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id"))
                    and successor.get("_submission_parent_message_id") == (
                        previous.get("_submission_parent_message_id") or previous.get("parent_message_id")))

    @staticmethod
    def _validate_supersede(store, db, owner, successor, now, *, read_handoff=None):
        """Recheck the immutable original and live claims in the existing transaction."""
        if successor.get("_confirmed_terminal_successor") is not None:
            from services.confirmed_terminal_attempt import validate_text_receipt
            return validate_text_receipt(store, db, owner, successor, now)
        if successor.get("_text_account_successor") is not None:
            from services import text_account_successor as account_change
        elif successor.get("_text_account_handoff") is not None:
            from services import text_account_handoff as account_change
        else:
            account_change = None
        if account_change is not None:
            body_key = account_change.FIELD + "_body"
            if read_handoff is not None and body_key not in successor:
                return read_handoff(account_change, owner, successor, now)
            return account_change.validate(store, db, owner, successor, now,
                                           body=successor.get(body_key), registering=body_key in successor)
        if successor.get("_advanced_session") is not None:
            from services.advanced_session_successor import validate_successor
            return validate_successor(store, db, owner, successor, now)
        def reject(code):
            raise ConversationBindingError("explicit original-request successor cannot advance", code=code)
        previous_id = successor.get("_supersedes_request_id")
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, previous_id)).fetchone()
        if not row:
            reject("CHAT_SUPERSEDE_INVALID")
        previous = json.loads(row[1])
        audit = successor.get(TextTaskService._WORKBENCH_DERIVED_MARKER)
        invalid_image_successor = isinstance(audit, dict) and audit.get("mode") == "invalid_image_input"
        if (previous.get("status") == "succeeded"
                or previous.get("_upstream_terminal") and not invalid_image_successor):
            reject("CHAT_SUPERSEDE_ORIGINAL_FOUND")
        direct_rejected_model = TextTaskService._rejected_chat_successor_source(previous)
        model_rejection_retry = (not direct_rejected_model
                                  and TextTaskService._rejected_no_final_successor_source(
                                      store, db, owner, previous, now))
        missing_node_model_retry = (not direct_rejected_model and not model_rejection_retry
            and successor.get(TextTaskService.MISSING_NODE_RETRY_FIELD) is not None
            and TextTaskService._rejected_missing_node_successor_source(store, db, owner, previous, now))
        native_no_final_retry = (successor.get("_supersedes_no_final") is True
            and TextTaskService._native_no_final_successor_source(
                store, db, owner, previous, now, successor_id=successor.get("request_id"),
                successor_sequence=successor.get("_sequence")))
        incomplete_retry = (successor.get("_supersedes_incomplete") is True
                            and TextTaskService._incomplete_compact_successor_source(previous, now))
        rejected_model = direct_rejected_model or model_rejection_retry or missing_node_model_retry
        if (not rejected_model and (not isinstance(previous.get("request_message_id"), str)
                                    or not previous["request_message_id"])
                or not TextTaskService._supersede_order_link(previous, successor, rejected_model=rejected_model)):
            reject("CHAT_SUPERSEDE_INVALID")
        for claim_key, until_key in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until")):
            until = previous.get(until_key)
            # A terminal typed rejection retains the scheduler claim audit
            # fields until admission cleanup. It is retired once neither
            # execution nor a turn is reserved; recovery leases remain live.
            retired_terminal_claim = ((rejected_model or invalid_image_successor) and claim_key == "_claim_id"
                                      and previous.get("status") == "failed"
                                      and previous.get("_executing") is False
                                      and previous.get("_turn_reserved") is False)
            if (not retired_terminal_claim and previous.get(claim_key)
                    and (type(until) not in (int, float) or not math.isfinite(until) or until > now)):
                reject("CHAT_SUPERSEDE_PREDECESSOR_BUSY")
        if previous.get("_executing") or previous.get("_turn_reserved"):
            reject("CHAT_SUPERSEDE_PREDECESSOR_BUSY")
        if (not incomplete_retry and isinstance(audit, dict) and audit.get("mode") == "incomplete"
                and audit.get("original_input_hash") == row[0]
                and successor.get("_supersedes_input_hash") == row[0]
                and TextTaskService._workbench_derived_ineligibility_code(previous, "incomplete", now)
                    == "CHAT_SUPERSEDE_PREDECESSOR_BUSY"):
            reject("CHAT_SUPERSEDE_PREDECESSOR_BUSY")
        if (not rejected_model and not native_no_final_retry and not incomplete_retry and not invalid_image_successor and (previous.get("status") != "failed" or previous.get("error_code") != "RESULT_UNRECOVERABLE"
                or previous.get("upstream_outcome") != "unknown"
                or (not TextTaskService._no_final_successor_source(previous, now)
                    if successor.get("_supersedes_no_final") else previous.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND")
                or previous.get("_recovery_suppressed") or previous.get("_supersedes_request_id")
                or type(previous.get("_execution_wait_ended_at")) not in (int, float)
                or not math.isfinite(previous["_execution_wait_ended_at"]))):
            reject("CHAT_SUPERSEDE_INVALID")
        if ((rejected_model or successor.get("_supersedes_no_final") is True
             or successor.get("_supersedes_incomplete") is True)
                and account_service.bound_text_recovery_auth_unavailable(
                    previous.get("provider_binding_id", ""))):
            # This is a local, read-only account-state check.  A stopped
            # original branch is not authority to reuse an invalidated bound
            # account or create a successor that cannot pass token admission.
            reject("CHAT_SUPERSEDE_AUTH_REQUIRED")
        if row[0] != successor.get("_supersedes_input_hash"):
            reject("CHAT_SUPERSEDE_INVALID")
        if (successor.get(TextTaskService.MISSING_NODE_RETRY_FIELD) is not None
                and not TextTaskService._missing_node_model_rejection_retry(store, db, owner, successor, now)):
            reject("CHAT_SUPERSEDE_INVALID")
        try:
            original_body = store.load_input(previous["_input_ref"])
            identity = TextTaskService._submission_identity(owner, original_body)
        except (OSError, ValueError, TypeError, KeyError):
            reject("CHAT_SUPERSEDE_INVALID")
        if identity != (previous_id, row[0]):
            reject("CHAT_SUPERSEDE_INVALID")
        if successor.get(TextTaskService._RECONCILED_QUEUED_SUCCESSOR) is True:
            TextTaskService._validate_reconciled_queued_successor(
                store, db, owner, successor, previous, row[0], original_body, now,
            )
        elif TextTaskService._RECONCILED_QUEUED_SUCCESSOR in successor:
            reject("CHAT_SUPERSEDE_INVALID")
        if successor.get(TextTaskService._WORKBENCH_DERIVED_MARKER):
            audit = successor[TextTaskService._WORKBENCH_DERIVED_MARKER]
            fields = {"protocol", "original_input_hash", "child_input_hash", "mode", "derivation_kind"}
            if isinstance(audit, dict) and audit.get("mode") == "invalid_image_input":
                fields.add("omit_image_parts")
            if (not isinstance(audit, dict) or set(audit) != fields
                    or audit.get("protocol") != TextTaskService._WORKBENCH_DERIVED_PROTOCOL
                    or audit.get("original_input_hash") != row[0]
                    or audit.get("mode") not in TextTaskService._WORKBENCH_DERIVED_MODES
                    or not isinstance(audit.get("derivation_kind"), str) or not audit["derivation_kind"].strip()
                    or not isinstance(audit.get("child_input_hash"), str)):
                reject("CHAT_WORKBENCH_DERIVED_INPUT_INVALID")
            if not TextTaskService._workbench_derived_mode_eligible(previous, audit["mode"], now):
                reject(TextTaskService._workbench_derived_ineligibility_code(previous, audit["mode"], now))
            try:
                stored = successor.get("_workbench_derived_body")
                if stored is None:
                    stored = store.load_input(successor["_input_ref"])
                expected = TextTaskService._workbench_derived_body_from_stored(
                    original_body, previous_id, row[0], stored, verify_invalid_images=False,
                )
                child_id, child_hash = TextTaskService._submission_identity(owner, expected)
                if (child_id != successor.get("request_id") or child_hash != audit["child_input_hash"]
                        or expected.get("_workbench_derived_input", {}).get("mode") != audit["mode"]
                        or expected.get("_workbench_derived_input", {}).get("derivation_kind")
                        != audit["derivation_kind"]):
                    raise ValueError
                saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, child_id)).fetchone()
                if saved and saved[0] != child_hash:
                    raise ValueError
            except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
                reject("CHAT_WORKBENCH_DERIVED_INPUT_INVALID")
        elif successor.get("_derived_input"):
            kind = successor["_derived_input"].get("kind")
            no_final_derived = kind in {"attributes_required_only_v4", "combined_copy_compact_v1"}
            incomplete_derived = kind == "combined_copy_compact_v1" and successor.get("_supersedes_incomplete") is True
            if no_final_derived or incomplete_derived:
                if (successor.get("_supersedes_no_final") is True
                        and TextTaskService._no_final_successor_source(previous, now)):
                    pass
                elif incomplete_derived and TextTaskService._incomplete_compact_successor_source(previous, now):
                    pass
                else:
                    reject("CHAT_DERIVED_INPUT_INVALID")
            elif (previous.get("original_http_status") != 413
                    or previous.get("original_failure_phase") != "stream_open"
                    or previous.get("original_upstream_request_stage") != "conversation"
                    or previous.get("original_exception_category") != "http"
                    or previous.get("_submission_started") is not True):
                reject("CHAT_DERIVED_INPUT_INVALID")
            from services.category_directory_derivation import derive_retained_input
            derived_body, audit = derive_retained_input(original_body, successor["request_id"], previous_id,
                                                       {"kind": successor["_derived_input"].get("kind")},
                                                       no_final=successor.get("_supersedes_no_final") is True,
                                                       incomplete=successor.get("_supersedes_incomplete") is True)
            if successor["_derived_input"] != {**audit, "original_input_hash": row[0]}:
                reject("CHAT_DERIVED_INPUT_INVALID")
            saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, successor["request_id"])).fetchone()
            if saved and TextTaskService._submission_identity(owner, derived_body)[1] != saved[0]:
                reject("CHAT_DERIVED_INPUT_INVALID")
        if rejected_model:
            expected = TextTaskService._rejected_successor_body(previous, original_body, previous_id,
                                                                 successor.get("request_id"), successor.get("client_conversation_id"),
                                                                 model_rejection_retry=model_rejection_retry,
                                                                 missing_node_retry=missing_node_model_retry,
                                                                 queued_image_id=successor.get(TextTaskService.MISSING_NODE_RETRY_FIELD))
            if expected is None:
                reject("CHAT_SUPERSEDE_INVALID")
            if isinstance(successor.get("_input_ref"), str):
                try:
                    successor_body = store.load_input(successor["_input_ref"])
                except (OSError, ValueError, TypeError, KeyError):
                    reject("CHAT_SUPERSEDE_INVALID")
                if successor_body != expected:
                    reject("CHAT_SUPERSEDE_INVALID")
            elif any(successor.get(key) != expected.get(key) for key in (
                    "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id",
                    "client_conversation_id")):
                reject("CHAT_SUPERSEDE_INVALID")
        else:
            # The submission root is stable even when a result advances the live cursor.
            if any(original_body.get(k) != successor.get(k) for k in (
                    "provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id")):
                reject("CHAT_SUPERSEDE_INVALID")
            if original_body.get("parent_message_id") != successor.get("_submission_parent_message_id"):
                reject("CHAT_SUPERSEDE_INVALID")
        other = TaskStore.text_successors(db, owner, previous_id, include_fallback=True,
                                          exclude_id=successor["request_id"]).fetchone()
        if other:
            reject("CHAT_SUPERSEDE_CONFLICT")
        return previous

    def reconcile_queued_successor(self, owner, request_id, original_request_id, cursor, *, source, dry_run=True,
                                   continue_after_no_final=False, reconcile_attempt_step=False,
                                   accepted_request_id=None, accepted_content_sha256=None):
        """Attach one proven, accepted-but-unsent listing receipt to its original.

        The retained child input is never rebuilt.  This narrow repair exists for
        an internal listing grant that was accepted before its Provider lineage
        metadata was recorded; normal callers must use ``submit`` instead.
        """
        def reject(code="CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"):
            raise ConversationBindingError("queued successor cannot be reconciled", code=code)
        if (source != "internal:listing" or type(dry_run) is not bool
                or type(continue_after_no_final) is not bool or type(reconcile_attempt_step) is not bool
                or reconcile_attempt_step and not continue_after_no_final):
            reject()
        fields = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                  "conversation_id", "parent_message_id")
        if (not isinstance(original_request_id, str) or not original_request_id
                or original_request_id == request_id or set(cursor) != set(fields)
                or any(not isinstance(cursor.get(key), str) or not cursor[key].strip() for key in fields)):
            reject()
        if accepted_request_id is not None or accepted_content_sha256 is not None:
            # This is a distinct, already accepted review. Never give it a
            # recognition supersession edge or alter the frozen input.
            from services.product_work import gallery_recognition_chain, _cancel_unsent_eligible
            from services.task_store import _send_hold_eligible
            if not accepted_request_id or not accepted_content_sha256 or continue_after_no_final or reconcile_attempt_step:
                reject()
            proof = {"accepted_request_id": accepted_request_id, "accepted_content_sha256": accepted_content_sha256,
                     "original_request_id": original_request_id}
            with (self._db() if dry_run else self.store.transaction()) as db:
                if dry_run:
                    db.execute("BEGIN")
                child = self.store.read_receipt(db, "text", owner, request_id) or {}
                existing = "_gallery_recognition" in child
                if child.get("request_id") != request_id:
                    reject()
                if existing:
                    if child["_gallery_recognition"] != proof:
                        reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                elif (not _cancel_unsent_eligible(child) or not _send_hold_eligible(child)
                      or [item["stage"] for item in child.get("_execution_timeline") or []] != ["accepted"]):
                    reject()
                candidate = {**child, "_gallery_recognition": proof}
                chain = gallery_recognition_chain(self.store, db, owner, candidate, self._now(),
                                                  acknowledge=existing, registration=True)
                if not chain or any(chain[0].get(k) != cursor[k] for k in fields):
                    reject()
                if not dry_run and not existing:
                    candidate["updated_at"] = self._now()
                    self.store.write_receipt(db, "text", owner, request_id, candidate)
            if not dry_run and not existing and self.admission is not None:
                self.admission.wake()
            return {"request_id": request_id, "original_request_id": original_request_id,
                    "type": "queued_successor_reconciliation", "eligible": True,
                    "reconciled": existing or not dry_run, "dry_run": dry_run}
        with (self._db() if dry_run else self.store.transaction()) as db:
            if dry_run:
                db.execute("BEGIN")
            try:
                child_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                       (owner, request_id)).fetchone()
                parent_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                        (owner, original_request_id)).fetchone()
                if not child_row or not parent_row:
                    reject()
                child = json.loads(child_row[1])
                parent = json.loads(parent_row[1])
                if "_gallery_recognition" in child:
                    reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                existing = child.get(self._RECONCILED_QUEUED_SUCCESSOR)
                if existing is True:
                    # A lost HTTP acknowledgement may be retried after this
                    # queued child has sent and its live receipt cursor has
                    # advanced.  Verify the retained immutable inputs and
                    # the relation that was already committed, rather than
                    # treating the acknowledgement as a new reconciliation.
                    try:
                        parent_body = self.store.load_input(parent.get("_input_ref"))
                        child_body = self.store.load_input(child.get("_input_ref"))
                    except (OSError, ValueError, TypeError, KeyError):
                        reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                    mode = child.get("_supersedes_no_final")
                    if ((mode is not None and mode is not True)
                            or child.get("request_id") != request_id or parent.get("request_id") != original_request_id
                            or self._submission_identity(owner, parent_body) != (original_request_id, parent_row[0])
                            or self._submission_identity(owner, child_body) != (request_id, child_row[0])
                            or not self._reconciled_queued_inputs_match(
                                self.store, db, owner, child, parent, child_body, parent_body)
                            or "supersedes_request_id" in child_body
                            or any(parent_body.get(key) != cursor[key] or child_body.get(key) != cursor[key]
                                   for key in fields)
                            or child.get("_supersedes_request_id") != original_request_id
                            or child.get("_supersedes_input_hash") != parent_row[0]
                            or child.get("_supersedes_request_message_id") != parent.get("request_message_id")
                            or child.get("_submission_parent_message_id") != parent_body.get("parent_message_id")
                            or (child.get("_supersedes_no_final") is True) != continue_after_no_final
                            or (child.get(self._RECONCILED_ATTEMPT_STEP) is True) != reconcile_attempt_step):
                        reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                    result = {"request_id": request_id, "original_request_id": original_request_id,
                              "type": "queued_successor_reconciliation", "eligible": True,
                              "reconciled": True, "dry_run": dry_run}
                    db.execute("ROLLBACK")
                    return result
                if (existing is not None or self._RECONCILED_ATTEMPT_STEP in child
                        or any(child.get(key) for key in self._RECONCILE_LINK_FIELDS)):
                    reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                if any(child.get(key) != cursor[key] or parent.get(key) != cursor[key] for key in fields):
                    reject()
                if (child.get("request_id") != request_id or parent.get("request_id") != original_request_id
                        or child.get("status") != "queued" or child.get("_submission_started") is not False
                        or child.get("_executing") not in (None, False) or child.get("_turn_reserved") is not False
                        or child.get("_last_sent_sequence") is not None
                        or child.get("send_count") is not None and (
                            type(child.get("send_count")) is not int or child["send_count"] != 0)
                        or child.get("error_code") is not None or child.get("upstream_outcome") not in (None, "")
                        or child.get("upstream_unfinished") not in (None, False)
                        or any(child.get(key) is not None for key in ("content", "result", "data"))
                        or any(child.get(key) for key in ("_upstream_terminal", "_recovery_paused", "_recovery_suppressed"))):
                    reject()
                timeline = child.get("_execution_timeline")
                sent_stages = {"send_guard_passed", "send_call_started", "response_headers_received", "first_output", "task_finished"}
                if (not isinstance(timeline, list) or len(timeline) != 1
                        or not isinstance(timeline[0], dict) or timeline[0].get("stage") != "accepted"
                        or any(not isinstance(item, dict) or item.get("stage") in sent_stages for item in timeline)):
                    reject()
                if any(child.get(key) is not None for key in (
                    "_attempt_finished_at", "_execution_wait_ended_at", "recovery_next_at", "recovery_lease_until",
                    "recovery_reason", "recovery_phase", "recovery_error_code", "recovery_last_read_error",
                    "recovery_retry_after_seconds",
                )):
                    reject()
                for claim, until in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until"),
                                     ("_recovery_claim_id", "_recovery_claim_until")):
                    if child.get(claim) or child.get(until) is not None:
                        reject()
                if (any(not parent.get(key) or child.get(key) != parent.get(key) for key in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id",
                        "conversation_id", "_source", "_scheduling_owner", "model"))):
                    reject()
                if parent.get("_source") != source or parent.get("_scheduling_owner") != source:
                    reject()
                sequence = (parent.get("_sequence"), child.get("_sequence"))
                if (any(type(value) is not int or value <= 0 for value in sequence)
                        or not sequence[0] < sequence[1]):
                    reject()
                children = TaskStore.text_successors(db, owner, original_request_id, include_fallback=True).fetchone()
                child_children = TaskStore.text_successors(db, owner, request_id, include_fallback=True).fetchone()
                if children or child_children:
                    reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                from services.pool_admission import physical_conversation_key, unfinished
                physical = physical_conversation_key(parent)
                if not physical:
                    reject()
                for kind, other_owner, other_id, other in self.store.receipts(db):
                    if (other_owner == owner and other_id not in {request_id, original_request_id}
                            and physical_conversation_key(other) == physical and unfinished(kind, other)):
                        reject("CHAT_QUEUED_SUCCESSOR_CONFLICT")
                candidate = {
                    **child,
                    "_supersedes_request_id": original_request_id,
                    "_supersedes_input_hash": parent_row[0],
                    "_supersedes_request_message_id": parent.get("request_message_id"),
                    "_submission_parent_message_id": parent.get("_submission_parent_message_id") or parent.get("parent_message_id"),
                    self._RECONCILED_QUEUED_SUCCESSOR: True,
                }
                if continue_after_no_final:
                    candidate["_supersedes_no_final"] = True
                if reconcile_attempt_step:
                    candidate[self._RECONCILED_ATTEMPT_STEP] = True
                self._validate_supersede(self.store, db, owner, candidate, self._now())
                result = {"request_id": request_id, "original_request_id": original_request_id,
                          "type": "queued_successor_reconciliation", "eligible": True,
                          "reconciled": not dry_run, "dry_run": dry_run}
                if dry_run:
                    db.execute("ROLLBACK")
                    return result
                candidate["updated_at"] = self._now()
                self.store.write_receipt(db, "text", owner, request_id, candidate)
            except Exception:
                db.execute("ROLLBACK")
                raise
        if self.admission is not None:
            self.admission.wake()
        return result

    @staticmethod
    def _no_final_successor_source(previous, now):
        """Local eligibility only; the original branch is checked again before send."""
        ended, reads = previous.get("_attempt_finished_at"), previous.get("recovery_no_result_reads")
        cursor = previous.get("_retry_cursor")
        if cursor is not None:
            # The bounded original-read path keeps an exact empty-branch cursor
            # as evidence for a later explicit recheck. It has no active
            # completion owner, but only the text proof for this exact receipt
            # can coexist with an explicit no-final successor.
            from services.generation_completion import retry_evidence
            proof = retry_evidence(previous)
            if proof is None or "source" in proof:
                return False
        reason = previous.get("recovery_reason")
        read_error = safe_recovery_read_error(previous.get("recovery_last_read_error"))
        error_code = previous.get("recovery_error_code")
        latest_read_failure = (
            reason is None
            and error_code in {"RECOVERY_TRANSPORT_FAILED", "RECOVERY_RATE_LIMITED",
                               "RECOVERY_AUTH_REQUIRED", "RECOVERY_READ_FAILED"}
            and (read_error is not None or error_code == "RECOVERY_READ_FAILED")
        )
        # A stopped no-final proof survives an unavailable explicit recheck.
        # Old receipts recorded generic read failures before the typed detail
        # field existed; their exact stopped proof remains usable. New generic
        # failures always persist that detail above. A fresh, validated branch
        # reason still wins either form, and the binding service rechecks the
        # original branch again before any send.
        # A fresh, validated recovery reason is evidence about the branch and
        # must still supersede that historical local qualification.
        return bool(previous.get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"
            and (reason == "REQUEST_RESULT_NOT_FOUND" or latest_read_failure)
            and type(ended) in (int, float) and math.isfinite(ended) and 0 < ended <= now
            and type(reads) is int and reads >= 3
            and not any(previous.get(k) for k in ("_work_key", "_completion", "_completion_of",
                "_recovery_paused", "_recovery_suppressed")))

    @classmethod
    def _incomplete_compact_successor_source(cls, previous, now):
        """Strict explicit-risk eligibility; it never represents an upstream terminal state.

        The unchanged observation opens one compact child only.  The binding
        runner still reads the original branch before and at the send edge.
        """
        candidate = cls._stopped_incomplete_compact_candidate(previous, now) or previous
        if not cls._qualified_stalled_incomplete_capacity_boundary(candidate, now):
            return False
        # Ending local generation occupancy is not permission to send a child.
        # Explicit continuation still requires three unchanged exact reads and
        # a full stagnant window proved by the latest read. The capacity marker
        # can now predate later progress, so it cannot supply that separate proof.
        progress = candidate.get("_result_last_progress_at") or candidate["_result_observation_started_at"]
        if (candidate["_result_no_progress_reads"] < cls.UNRECOVERABLE_QUALIFIED_READS
                or candidate["_result_last_checked_at"] - progress < cls.UNRECOVERABLE_MIN_AGE_SECONDS):
            return False
        if not cls._incomplete_compact_successor_context(candidate):
            return False
        # The capacity predicate has already proved a historical sender claim
        # is paired, finite, and expired.  Preserve that audit record instead
        # of clearing it; recovery and internal claims remain active-work
        # evidence and are never a continuation permission.
        return not any(candidate.get(key) is not None for key in (
            "recovery_claim_id", "recovery_claimed_at",
            "recovery_lease_until", "_recovery_claim_id", "_recovery_claim_until",
        ))

    @classmethod
    def _stopped_incomplete_compact_candidate(cls, receipt, now):
        """Recover the exact pre-stop proof for an already eligible compact child.

        The planner continues to reject ended attempts. This narrow copy is
        only for the explicit compact-successor validator, and removes no
        state other than the verified automatic incomplete marker.
        """
        ended = receipt.get("_attempt_finished_at")
        if (receipt.get("_attempt_reason") != "ORIGINAL_RESULT_INCOMPLETE"
                or type(ended) not in (int, float) or not math.isfinite(ended)
                or not 0 < ended <= now or receipt.get("recovery_next_at") is not None):
            return None
        candidate = dict(receipt)
        candidate.pop("_attempt_finished_at", None)
        candidate.pop("_attempt_reason", None)
        return candidate

    @classmethod
    def _incomplete_compact_successor_context(cls, previous):
        # Legacy sent Chat receipts can omit the outcome or retain an earlier
        # not_sent label. Reuse the original-result recovery proof for those
        # exact shapes; do not rewrite the original or accept an explicit null.
        if (previous.get("status") != "unknown"
                or previous.get("error_code") != "CONVERSATION_OUTCOME_UNKNOWN"
                or not cls._normal_sent_chat_result_recovery(previous)
                or previous.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                or previous.get("_submission_started") is not True
                or previous.get("_upstream_terminal") not in (None, False)
                or previous.get("_supersedes_request_id")
                or previous.get("_derived_input")
                or "_missing_successor_resume" in previous
                or previous.get("_public_session_ref") or previous.get("_public_route")
                or previous.get("_forward") or previous.get("_forward_protocol")
                or previous.get("_executing") is not False
                or previous.get("_turn_reserved") is not False
                or any(key in previous for key in ("content", "result", "data"))
                or previous.get("result_file_ids") or previous.get("result_sediment_ids")
                or any(previous.get(key) for key in ("_completion", "_completion_of",
                                                     "_recovery_paused", "_recovery_suppressed"))):
            return False
        return True

    @classmethod
    def _workbench_derived_ineligibility_code(cls, original, mode, now):
        """Distinguish a valid original still being observed from invalid input.

        This classification never grants eligibility or changes saved evidence.
        The same strict eligibility predicate remains the only send authority.
        """
        invalid = "CHAT_WORKBENCH_DERIVED_INPUT_INVALID"
        candidate = cls._stopped_incomplete_compact_candidate(original, now) or original
        if mode != "incomplete" or not cls._incomplete_compact_successor_context(candidate):
            return invalid
        observation = candidate.get("_original_result_observation")
        if observation is not None and cls._safe_result_observation(observation, candidate) is None:
            return invalid
        times = [candidate.get(key) for key in (
            "_result_observation_started_at", "_result_last_progress_at",
            "_result_last_checked_at", "_result_wait_ended_at")]
        if any(value is not None and (type(value) not in (int, float)
                or not math.isfinite(value) or not 0 < value <= now) for value in times):
            return invalid
        reads = candidate.get("_result_no_progress_reads")
        if reads is not None and (type(reads) is not int or reads < 0):
            return invalid
        started, progress, checked, ended = times
        if (started is not None and any(value is not None and value < started
                                       for value in (progress, checked, ended))
                or progress is not None and checked is not None and progress > checked):
            return invalid
        return "CHAT_SUPERSEDE_PREDECESSOR_BUSY"

    def _prepare_supersede(self, db, owner, body, receipt, *, retired_sources=None):
        if "supersedes_request_id" not in body:
            return
        if body.get("_confirmed_terminal_successor") is not None:
            from services.confirmed_terminal_attempt import FIELD, text_body, validate_text_receipt
            marker = body[FIELD]
            if not isinstance(marker, dict):
                raise ConversationBindingError("confirmed terminal marker invalid",
                                               code="CHAT_CONFIRMED_TERMINAL_INVALID")
            expected = text_body(self.store, db, owner, marker.get("root_request_id"),
                                 marker.get("root_input_hash"), marker.get("ordinal"), self._now(),
                                 max_extra_requests=marker.get("max_extra_requests"))
            if body != expected:
                raise ConversationBindingError("confirmed terminal input changed",
                                               code="CHAT_CONFIRMED_TERMINAL_INVALID")
            receipt.update({"_supersedes_request_id": marker["previous_request_id"],
                            "_supersedes_input_hash": marker["previous_input_hash"],
                            "_submission_parent_message_id": body["parent_message_id"],
                            FIELD: marker})
            receipt.update({key: body[key] for key in (
                "provider_binding_id", "provider_account_identity", "conversation_id",
                "parent_message_id")})
            validate_text_receipt(self.store, db, owner,
                                  {**receipt, "_confirmed_terminal_body": body}, self._now())
            return
        if body.get("_text_account_handoff") is not None:
            from services.text_account_handoff import FIELD, validate
            original_id = body["supersedes_request_id"]
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, original_id)).fetchone()
            if not row:
                raise ConversationBindingError("account handoff original missing",
                                               code="CHAT_ACCOUNT_HANDOFF_INVALID")
            old = json.loads(row[1])
            receipt.update({"_supersedes_request_id": original_id,
                            "_supersedes_input_hash": row[0],
                            FIELD: body[FIELD],
                            "provider_binding_id": body["provider_binding_id"],
                            "provider_account_identity": body["provider_account_identity"],
                            "_requested_account_ref": body["_requested_account_ref"],
                            "_requested_account_identity": body["provider_account_identity"],
                            "_source": old.get("_source"),
                            "_product_work": body["product_work"],
                            "_product_work_key": old.get("_product_work_key")})
            validated = validate(self.store, db, owner, receipt, self._now(), body=body, registering=True)
            if retired_sources is not None and validated.get("_archived_account_exit") is True:
                retired_sources.append(validated)
            return
        if body.get("_text_account_successor") is not None:
            from services.text_account_successor import FIELD, validate
            original_id = body["supersedes_request_id"]
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, original_id)).fetchone()
            if not row:
                raise ConversationBindingError("account successor original missing",
                                               code="CHAT_ACCOUNT_SUCCESSOR_INVALID")
            old = json.loads(row[1])
            receipt.update({"_supersedes_request_id": original_id,
                            "_supersedes_input_hash": row[0],
                            FIELD: body[FIELD],
                            "provider_binding_id": body["provider_binding_id"],
                            "provider_account_identity": body["provider_account_identity"],
                            "_source": old.get("_source"),
                            "_product_work": old.get("_product_work"),
                            "_product_work_key": old.get("_product_work_key")})
            validate(self.store, db, owner, receipt, self._now(), body=body, registering=True)
            return
        if body.get("_advanced_session") is not None:
            from services.advanced_session_successor import prepare_receipt
            prepare_receipt(self.store, db, owner, body, receipt, self._now())
            return
        previous_id = body["supersedes_request_id"]
        def reject(code):
            raise ConversationBindingError("explicit original-request successor cannot advance", code=code)
        if (not isinstance(previous_id, str) or not previous_id.strip() or len(previous_id) > 200
                or previous_id != previous_id.strip() or previous_id == body.get("client_request_id")
                or body.get("_public_session_ref") or body.get("_public_route") or body.get("_forward")
                or body.get("_editable") or body.get("_route", "chat") != "chat"
                or body.get("_operation", "text") != "text"):
            reject("CHAT_SUPERSEDE_INVALID")
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, previous_id)).fetchone()
        if not row:
            reject("CHAT_SUPERSEDE_INVALID")
        original = json.loads(row[1])
        if original.get("_stale_parent_result") and original.get("status") == "unknown":
            # This correction may only leave the old parent through the
            # product-bound, same-account handoff checked above.
            reject("CHAT_SUPERSEDE_INVALID")
        direct_rejected_model = self._rejected_chat_successor_source(original)
        model_rejection_retry = (not direct_rejected_model and self._rejected_no_final_successor_source(
            self.store, db, owner, original, self._now()))
        missing_node_model_retry = (not direct_rejected_model and not model_rejection_retry
            and self.MISSING_NODE_RETRY_FIELD in body
            and self._rejected_missing_node_successor_source(self.store, db, owner, original, self._now()))
        workbench_marker = body.get(self._WORKBENCH_DERIVED_MARKER)
        if workbench_marker is not None and not isinstance(workbench_marker, dict):
            reject("CHAT_WORKBENCH_DERIVED_INPUT_INVALID")
        workbench_derived = workbench_marker is not None
        native_sequence = None
        native_no_final_source = None
        if not workbench_derived and body.get("continue_after_no_final") is True:
            acceptance_sequence = self.store.runtime(db, "acceptance_sequence", 0)
            native_sequence = (acceptance_sequence + 1
                               if type(acceptance_sequence) is int and acceptance_sequence >= 0 else None)
            native_no_final_source = self._native_no_final_successor_source(
                self.store, db, owner, original, self._now(), successor_id=body.get("client_request_id"),
                successor_sequence=native_sequence)
        native_no_final_retry = bool(native_no_final_source)
        if native_no_final_retry:
            # The transaction owns the next sequence; retain this exact value
            # for the candidate revalidation and final insert below.
            receipt["_sequence"] = native_sequence
        rejected_model = direct_rejected_model or model_rejection_retry or missing_node_model_retry
        if workbench_derived:
            try:
                retained = self.store.load_input(original["_input_ref"])
                expected = self._workbench_derived_body_from_stored(
                    retained, previous_id, row[0], body, verify_invalid_images=False)
                child_id, child_hash = self._submission_identity(owner, expected)
                marker = expected[self._WORKBENCH_DERIVED_MARKER]
                if expected != body or child_id != body.get("client_request_id"):
                    raise ValueError
            except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
                reject("CHAT_WORKBENCH_DERIVED_INPUT_INVALID")
            if not self._workbench_derived_mode_eligible(original, marker["mode"], self._now()):
                reject(self._workbench_derived_ineligibility_code(original, marker["mode"], self._now()))
            if marker["mode"] == "invalid_image_input":
                children = TaskStore.text_successors(db, owner, previous_id).fetchall()
                if children:
                    reject("CHAT_SUPERSEDE_CONFLICT")
            receipt[self._WORKBENCH_DERIVED_MARKER] = self._workbench_derived_marker(
                original_input_hash=row[0], child_input_hash=child_hash,
                mode=marker["mode"], derivation_kind=marker["derivation_kind"],
                omit_image_parts=marker.get("omit_image_parts"),
            )
        elif rejected_model:
            try:
                retained = self.store.load_input(original["_input_ref"])
            except (OSError, ValueError, TypeError, KeyError):
                reject("CHAT_SUPERSEDE_INVALID")
            expected = self._rejected_successor_body(
                original, retained, previous_id, body["client_request_id"], body["client_conversation_id"],
                model_rejection_retry=model_rejection_retry,
                missing_node_retry=missing_node_model_retry,
                queued_image_id=body.get(self.MISSING_NODE_RETRY_FIELD),
            )
            if expected is None or body != expected:
                reject("CHAT_SUPERSEDE_INVALID")
        elif native_no_final_retry:
            try:
                retained = self.store.load_input(original["_input_ref"])
            except (OSError, ValueError, TypeError, KeyError):
                reject("CHAT_SUPERSEDE_INVALID")
            expected = {**retained, "client_request_id": body["client_request_id"],
                        "supersedes_request_id": previous_id, "continue_after_no_final": True}
            if body != expected:
                reject("CHAT_SUPERSEDE_INVALID")
        elif "derived_input" in body:
            from services.category_directory_derivation import derive_retained_input
            try:
                retained = self.store.load_input(original["_input_ref"])
                expected, audit = derive_retained_input(retained, body["client_request_id"], previous_id, body["derived_input"],
                                                       no_final=body.get("continue_after_no_final") is True,
                                                       incomplete=body.get("continue_after_incomplete") is True)
            except (OSError, ValueError, TypeError, KeyError):
                reject("CHAT_DERIVED_INPUT_INVALID")
            if self._submission_identity(owner, expected) != self._submission_identity(owner, body):
                reject("CHAT_DERIVED_INPUT_INVALID")
            receipt["_derived_input"] = {**audit, "original_input_hash": row[0]}
        else:
            comparison = {k: v for k, v in body.items()
                          if k not in {"supersedes_request_id", "continue_after_no_final", "continue_after_incomplete"}}
            comparison["client_request_id"] = previous_id
            if self._submission_identity(owner, comparison) != (previous_id, row[0]):
                reject("CHAT_SUPERSEDE_INVALID")
        receipt.update({k: body.get(k) for k in ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id")})
        receipt.update(_supersedes_request_id=previous_id, _supersedes_input_hash=row[0])
        if missing_node_model_retry:
            receipt[self.MISSING_NODE_RETRY_FIELD] = body[self.MISSING_NODE_RETRY_FIELD]
        if rejected_model:
            if original.get("conversation_id"):
                receipt.update(_supersedes_request_message_id=original.get("request_message_id"),
                               _submission_parent_message_id=body.get("parent_message_id"))
        else:
            receipt.update(_supersedes_request_message_id=original.get("request_message_id"),
                           _submission_parent_message_id=body.get("parent_message_id"))
        if body.get("continue_after_no_final") is True:
            receipt["_supersedes_no_final"] = True
        if body.get("continue_after_incomplete") is True:
            receipt["_supersedes_incomplete"] = True
        # This placeholder is used only for validation, never saved or exposed.
        candidate = {**receipt, "_input_ref": True}
        if workbench_derived:
            candidate["_workbench_derived_body"] = body
        self._validate_supersede(self.store, db, owner, candidate, self._now())
        advanced_predecessor = None
        if (workbench_derived and marker["mode"] == "invalid_image_input"
                and original.get("status") == "failed"
                and original.get("upstream_outcome") == "not_sent"
                and original.get("_submission_started") is False):
            from services.product_work import advanced_continuation_chain
            chain = advanced_continuation_chain(self.store, db, {**original, "status": "queued"}, self._now())
            if chain and chain["advanced_by_own_successor"]:
                advanced_predecessor = chain["original"]["request_id"]
        from services.pool_admission import unfinished
        # Do not move an intervening queued/unknown turn ahead of this explicit successor.
        for kind, other_owner, other_id, other in self.store.receipts(db):
            if other_owner != owner or (kind == "text" and other_id == previous_id):
                continue
            same_chat = (other.get("provider_account_identity") == receipt.get("provider_account_identity")
                         and other.get("conversation_id") == receipt.get("conversation_id"))
            if unfinished(kind, other) and (same_chat or other.get("client_conversation_id") == body.get("client_conversation_id")):
                # The rejected parent is the only registered no-final child
                # of this exact original.  Its model retry cannot bypass an
                # unrelated unfinished turn, but the retired original itself
                # remains an UNKNOWN audit record and must not block this one
                # bounded retry.
                if ((model_rejection_retry or missing_node_model_retry) and kind == "text"
                        and other_id == original.get("_supersedes_request_id")):
                    continue
                if (native_no_final_retry and kind == "text" and other_id in {
                        original.get("_supersedes_request_id"),
                        native_no_final_source["parent"].get("_supersedes_request_id"),
                }):
                    continue
                if (missing_node_model_retry and kind == "image"
                        and other_id == receipt.get(self.MISSING_NODE_RETRY_FIELD)):
                    continue
                if kind == "text" and self._completed_historical_successor(db, owner, other_id, other, original, self._now()):
                    continue
                if kind == "text" and other_id == advanced_predecessor:
                    continue
                reject("CHAT_SUPERSEDE_CONFLICT")
        return native_sequence if native_no_final_retry else None

    def _prepare_unsent_retry(self, db, owner, body, receipt, *, source):
        """Atomically reserve P's one fresh-ID retry without touching P itself."""
        original_id = body.get("retry_unsent_request_id")
        if original_id is None:
            return
        def reject(code="CHAT_UNSENT_RETRY_INVALID"):
            raise ConversationBindingError("unsent retry cannot advance", code=code)
        row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                         (owner, original_id)).fetchone()
        if not row:
            reject()
        try:
            original = json.loads(row[1])
            retained = self.store.load_input(original["_input_ref"])
            envelope = {key: body.get(key) for key in self.RETRY_UNSENT_FIELDS}
            expected = self._unsent_retry_body(owner, original_id, row[0], original, retained,
                                                envelope, body.get("client_request_id"))
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            reject()
        if body != expected:
            reject()
        if source != original.get("_source"):
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT", 403)
        other = db.execute(
            "SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._retry_unsent_of')=? LIMIT 1",
            (owner, original_id),
        ).fetchone()
        if other:
            reject("CHAT_UNSENT_RETRY_CONFLICT")
        receipt.update(_retry_unsent_of=original_id, _retry_unsent_input_hash=row[0])

    @staticmethod
    def _unsent_retry_completed_turns_at(store, db, owner, original):
        """Read completed members that predate this unsent request, never foreign turns."""
        from services.product_work import admission_control, _claims, _key, normalize_product_work
        try:
            metadata = normalize_product_work(original.get("_product_work"))
        except Exception:
            return []
        if metadata is None:
            return []
        key = original.get("_product_work_key")
        parent = store.runtime(db, key) if key else None
        cutoff = original.get("created_at")
        if (key != _key(original.get("_source"), owner, metadata["product_ref"])
                or not isinstance(parent, dict) or parent.get("key") != key or parent.get("owner") != owner
                or parent.get("source") != original.get("_source")
                or metadata["product_ref"] != parent.get("product_ref")
                or metadata.get("fairness") != parent.get("fairness")
                or parent.get("state") != "active" or parent.get("outcome") or parent.get("paused")
                or admission_control(parent)["state"] != "active"
                or type(cutoff) not in (int, float) or not math.isfinite(cutoff)):
            return []
        control = parent.get("admission_control")
        if "admission_control" in parent and control != admission_control(parent):
            return []
        members = parent.get("members")
        if (not isinstance(members, list)
                or [m for m in members if isinstance(m, dict) and m.get("request_id") == original.get("request_id")]
                != [{"kind": "text", "owner": owner, "request_id": original.get("request_id"),
                     "step_ref": metadata["step_ref"]}]):
            return []
        result = []
        for member in members:
            if (not isinstance(member, dict) or member.get("kind") != "text"
                    or member.get("owner") != owner or member.get("request_id") == original.get("request_id")):
                continue
            receipt = store.read_receipt(db, "text", owner, member.get("request_id")) or {}
            try:
                donor_metadata = normalize_product_work(receipt.get("_product_work"))
            except Exception:
                continue
            if donor_metadata is None:
                continue
            finished = receipt.get("finished_at")
            if (receipt.get("request_id") != member.get("request_id")
                    or [m for m in members if isinstance(m, dict) and m.get("request_id") == member.get("request_id")]
                       != [member]
                    or receipt.get("status") != "succeeded" or receipt.get("_submission_started") is not True
                    or receipt.get("_executing") is not False or receipt.get("_turn_reserved") is not False
                    or _claims(receipt)
                    or receipt.get("upstream_unfinished") or receipt.get("_recovery_paused")
                    or receipt.get("_recovery_suppressed") or receipt.get("_forward_protocol")
                    or receipt.get("_route", "chat") != "chat" or receipt.get("_operation", "text") != "text"
                    or receipt.get("_product_work_key") != key or receipt.get("_source") != parent.get("source")
                    or (receipt.get("_product_work") or {}).get("product_ref") != parent.get("product_ref")
                    or (receipt.get("_product_work") or {}).get("fairness") != parent.get("fairness")
                    or (receipt.get("_product_work") or {}).get("step_ref") != member.get("step_ref")
                    or any(receipt.get(k) != original.get(k) for k in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
                    or type(finished) not in (int, float) or not math.isfinite(finished) or finished > cutoff
                    or any(not isinstance(receipt.get(k), str) or not receipt[k].strip() for k in (
                        "request_id", "request_message_id", "request_parent_message_id", "parent_message_id", "content"))):
                continue
            result.append({k: receipt[k] for k in (
                "request_id", "request_message_id", "request_parent_message_id", "parent_message_id", "content")})
        return result

    def _unsent_retry_completed_turns(self, owner, original):
        with self.store.connect() as db:
            return self._unsent_retry_completed_turns_at(self.store, db, owner, original)

    def retry_bound_attempt(self, owner, request_id):
        """Resolve the original or its sole child, or authorize one strict retry."""
        def ready(receipt):
            return bool(receipt.get("status") == "succeeded"
                        and isinstance(receipt.get("content"), str) and receipt["content"].strip())

        def snapshot():
            # Selection/cancellation shares the final send transaction. Never
            # decide to cancel from an earlier read-only snapshot.
            with self.store.transaction() as db:
                row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                 (owner, request_id)).fetchone()
                if not row:
                    raise ConversationBindingError("request not found", code="CHAT_REQUEST_NOT_FOUND")
                original = json.loads(row[1])
                children = db.execute(
                    "SELECT receipt FROM requests WHERE owner=? AND "
                    "(json_extract(receipt,'$._retry_unsent_of')=? OR "
                    "json_extract(receipt,'$._supersedes_request_id')=?) LIMIT 2",
                    (owner, request_id, request_id),
                ).fetchall()
                if len(children) > 1:
                    raise ConversationBindingError("bound retry has conflicting children", code="CHAT_SUPERSEDE_CONFLICT")
                if children:
                    child = json.loads(children[0][0])
                    timeline = child.get("_execution_timeline")
                    unsent = (
                        child.get("_submission_started") is False
                        and child.get("upstream_submission_started") in (None, False)
                        and type(child.get("send_count", 0)) is int and child.get("send_count", 0) == 0
                        and child.get("_last_sent_sequence") is None
                        and child.get("upstream_outcome") in (None, "not_sent", "not_submitted")
                        and not child.get("upstream_unfinished")
                        and isinstance(timeline, list)
                        and all(isinstance(event, dict) and event.get("stage") in {
                            "accepted", "execution_claimed", "task_finished"} for event in timeline)
                        and (child.get("status") in {"queued", "running"}
                             or child.get("status") == "failed" and child.get("upstream_outcome") == "not_sent")
                    )
                    if ready(original) and unsent:
                        from services.generation_completion import cancel_unsubmitted_replacement
                        cancel_unsubmitted_replacement(self.store, db, "text", owner, request_id,
                                                       original, child["request_id"], child)
                        return row[0], original, {"attempt": self._public(original), "existing": True,
                                                  "result_ready": True}
                    # Sent or ambiguous children keep their identity. An old
                    # answer cannot silently replace an in-flight attempt.
                    return row[0], original, {"attempt": self._public(child), "existing": True,
                                              "result_ready": ready(child)}
                if ready(original):
                    return row[0], original, {"attempt": self._public(original), "existing": True,
                                              "result_ready": True}
                return row[0], original, None

        request_hash, original, selected = snapshot()
        if selected:
            return selected
        now = self._now()
        if self._known_unsent_binding_retry_source(original, now):
            # Network reads stay outside SQLite's write transaction. Acceptance
            # and before_send revalidate this original/input after the read.
            cursor = conversation_binding_service.bound_unsent_retry_cursor(
                original, completed_turns=lambda: self._unsent_retry_completed_turns(owner, original),
                request_ref=hashlib.sha256((owner + ":" + request_id).encode()).hexdigest()[:24],
            )
            retained = self.store.load_input(original["_input_ref"])
            child_id = "bound-retry-" + uuid.uuid4().hex
            envelope = {"retry_unsent_request_id": request_id, "client_request_id": child_id, **cursor}
            body = self._unsent_retry_body(owner, request_id, request_hash, original, retained, envelope, child_id)
        elif self._no_final_successor_source(original, now):
            retained = self.store.load_input(original["_input_ref"])
            if self._submission_identity(owner, retained) != (request_id, request_hash):
                raise ConversationBindingError("original input changed", code="CHAT_BOUND_RETRY_NOT_ELIGIBLE")
            body = {**retained, "client_request_id": "bound-retry-" + uuid.uuid4().hex,
                    "supersedes_request_id": request_id, "continue_after_no_final": True}
        else:
            raise ConversationBindingError("bound retry is not eligible", code="CHAT_BOUND_RETRY_NOT_ELIGIBLE")
        try:
            attempt = self._submit_prepared(owner, body, source=original.get("_source"))
            return {"attempt": attempt, "existing": False, "result_ready": ready(attempt)}
        except ConversationBindingError as exc:
            if exc.code not in {"CHAT_SUPERSEDE_ORIGINAL_FOUND", "CHAT_UNSENT_RETRY_CONFLICT", "CHAT_SUPERSEDE_CONFLICT"}:
                raise
            # A concurrent submit or late original may have won. Re-resolve
            # under the same send fence instead of changing a sent child's ID.
            _, _, selected = snapshot()
            if selected:
                return selected
            raise

    @classmethod
    def _completed_historical_successor(cls, db, owner, previous_id, previous, original, now):
        """A completed registered child already released this historical head.

        Keep the old UNKNOWN unchanged, just as the admission planner does;
        accepting a later explicit successor must not revive the old barrier.
        Here require a terminal child and older ordering, not merely a claim.
        """
        if (previous.get("request_id") != previous_id
                or previous.get("status") != "failed" or previous.get("error_code") != "RESULT_UNRECOVERABLE"
                or previous.get("upstream_outcome") != "unknown"
                or previous.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"):
            return False
        rows = TaskStore.text_successors(db, owner, previous_id, with_receipts=True).fetchmany(2)
        if len(rows) != 1:
            return False
        child = json.loads(rows[0][2])
        if (child.get("request_id") != rows[0][0]
                or child.get("status") != "succeeded" or child.get("upstream_outcome") != "completed"
                or child.get("_upstream_terminal") is not True or not cls._supersede_order_link(previous, child)):
            return False
        sequence = [r.get("_sequence") for r in (previous, child, original)]
        if not all(type(v) is int and v > 0 for v in sequence) or not sequence[0] < sequence[1] < sequence[2]:
            return False
        if any(not original.get(k) or original[k] != child.get(k) for k in
               ("provider_binding_id", "provider_account_identity", "conversation_id", "client_conversation_id")):
            return False
        for item in (previous, child):
            if any(item.get(k) for k in ("_executing", "_turn_reserved", "upstream_unfinished",
                    "_recovery_paused", "_recovery_suppressed", "_work_key", "_completion", "_completion_of", "_retry_cursor")):
                return False
            for claim, until in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until"),
                                 ("_recovery_claim_id", "_recovery_claim_until")):
                expiry = item.get(until)
                if (expiry is not None and (type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry > now)
                        or item.get(claim) and expiry is None):
                    return False
        old = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                         (owner, previous_id)).fetchone()
        return bool(old and child.get("_supersedes_input_hash") == old[0])

    def validate_submission(self, owner: str, body: dict, *, source=None):
        """Read-only conflict check before any optional external review call."""
        from services.durable_forward import dispatch_model
        body = self.submission_input(owner, body)
        request_id, request_hash = self._submission_identity(owner, body)
        with self._db() as db:
            previous = db.execute(
                "SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                (owner, request_id),
            ).fetchone()
            if not previous and "supersedes_request_id" in body:
                self._prepare_supersede(db, owner, body, {"request_id": request_id,
                    "client_conversation_id": body["client_conversation_id"], "model": dispatch_model(body)})
            if not previous and "retry_unsent_request_id" in body:
                self._prepare_unsent_retry(db, owner, body, {"request_id": request_id,
                    "client_conversation_id": body["client_conversation_id"], "model": dispatch_model(body)}, source=source)
        if previous and previous[0] != request_hash:
            raise ConversationBindingError(
                "request identity already has different input",
                code="CONVERSATION_REQUEST_CONFLICT",
            )
        if previous:
            saved = json.loads(previous[1])
            if saved.get("_product_work_key") and source is not None and saved.get("_source") != source:
                from services.work_lifecycle import WorkLifecycleError
                raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT", 403)
            return self._public(saved)
        return None

    def _continue_public_session(self, db, owner, body, receipt):
        """Validate the predecessor and bind this turn atomically, without a second queue.

        Same-ID retries are handled before here. One predecessor has one successor,
        across processes and restarts. A completed legacy receipt may be explicitly
        continued by its owner; no old receipt or input hash is rewritten.
        """
        if not body.get("_public_session_ref"):
            return
        group = body["client_conversation_id"]
        previous_id = body.get("_previous_request_id")
        members = {request_id: json.loads(raw) for request_id, raw in db.execute(
            "SELECT id,receipt FROM requests WHERE owner=? AND json_extract(receipt,'$.client_conversation_id')=?",
            (owner, group),
        )}
        def reject(code):
            raise ConversationBindingError("sequential Chat request cannot advance", code=code)
        if not previous_id:
            if members:
                reject("CHAT_PREVIOUS_REQUEST_REQUIRED")
        else:
            previous = self.store.read_receipt(db, "text", owner, previous_id)
            if previous is None or previous.get("route") != "chat":
                reject("CHAT_PREVIOUS_REQUEST_NOT_FOUND")
            # A new session cannot steal an existing sequential session. A legacy
            # successful request has no session reference and is an explicit anchor.
            if ((previous.get("_public_session_ref") and previous.get("client_conversation_id") != group)
                    or (members and previous_id not in members)):
                reject("CHAT_CONVERSATION_CONFLICT")
            successors = [json.loads(raw) for raw, in db.execute(
                "SELECT receipt FROM requests WHERE owner=? AND json_extract(receipt,'$._previous_request_id')=?",
                (owner, previous_id))]
            if any(not self._cancelled_completion_child(candidate, previous) for candidate in successors):
                reject("CHAT_CONVERSATION_CONFLICT")
            terminal_empty = bool(body.get("_continue_after_terminal_empty"))
            evidence = self._verified_retryable_empty(previous) if terminal_empty else None
            retry_attempt = bool(body.get("_continue_after_failed_attempt"))
            if retry_attempt:
                from services.generation_completion import retry_evidence
                state = previous.get("_completion") or {}
                evidence = retry_evidence(previous)
                if (not evidence or state.get("replacement_id") != receipt["request_id"]
                        or body.get("_completion_of") != previous_id or state.get("selected_id")
                        or previous.get("model") != receipt.get("model")):
                    reject("COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
            if terminal_empty and (not evidence or previous.get("model") != receipt.get("model")):
                reject("CHAT_TERMINAL_EMPTY_UNVERIFIED")
            manual = self._manual_result(previous)
            if previous.get("status") != "succeeded" and not evidence and manual is None:
                if (self.admission is not None and previous.get("status") in {"queued", "running"}
                        and previous.get("_public_session_ref") and not terminal_empty
                        and previous.get("upstream_outcome") != "unknown"):
                    receipt.update(_public_session_ref=body["_public_session_ref"],
                                   _previous_request_id=previous_id, _public_previous_waiting=True,
                                   _public_previous_waiting_reason="CHAT_PREVIOUS_REQUEST_PENDING")
                    return
                reject("CHAT_PREVIOUS_REQUEST_PENDING")
            anchors = ("provider_binding_id", "provider_account_identity", "conversation_id")
            cursor = manual or previous
            if not all(isinstance(cursor.get(key), str) and cursor[key] for key in anchors):
                reject("CHAT_CONTINUATION_UNAVAILABLE")
            if (receipt.get("_requested_account_identity")
                    and receipt["_requested_account_identity"] != cursor["provider_account_identity"]):
                reject("CHAT_ACCOUNT_SELECTION_CONFLICT")
            receipt.update({key: cursor[key] for key in anchors})
            parent = evidence["retry_parent_message_id"] if evidence else cursor.get("parent_message_id")
            if not isinstance(parent, str) or not parent:
                reject("CHAT_CONTINUATION_UNAVAILABLE")
            receipt["parent_message_id"] = parent
            # The actual last-user parent is filled by the final upstream payload;
            # it differs from the submission parent for multi-message input.
            receipt["_previous_request_id"] = previous_id
            if not previous.get("_public_session_ref"):
                receipt["_legacy_session_anchor"] = previous_id
            receipt["_submission_parent_message_id"] = parent
            if evidence and not retry_attempt:
                receipt["_terminal_empty_correction_of"] = previous_id
        receipt["_public_session_ref"] = body["_public_session_ref"]

    def submit(self, owner: str, body: dict, *, source: str | None = None, _resume_absent_successor: bool = False):
        from services.product_work import locking_product_conversations
        body = self.submission_input(owner, body)
        with locking_product_conversations([body] if body.get("product_work") else []):
            return self._submit_prepared(owner, body, source=source,
                                         _resume_absent_successor=_resume_absent_successor)

    def submit_procurement_series(self, owner, turns, *, source):
        from services.listing_sequence import submit
        return submit(self, owner, turns, source)

    def read_account_successor(self, owner, original_id, *, source):
        """Read the original hash and its one child without recovery or sending."""
        from services.text_account_successor import source as eligible_source, FIELD, validate
        from services.account_service import account_service
        if source != "internal:listing":
            raise ConversationBindingError("listing owner required", code="CHAT_ACCOUNT_SUCCESSOR_INVALID")
        with self._db() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                digest, original, _retained = eligible_source(self.store, db, owner, original_id)
                rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
                if len(rows) > 1:
                    raise ConversationBindingError("account successor fork", code="CHAT_ACCOUNT_SUCCESSOR_CONFLICT")
                child = json.loads(rows[0][2]) if rows else None
                if child and not isinstance(child.get(FIELD), dict):
                    raise ConversationBindingError("another successor exists", code="CHAT_ACCOUNT_SUCCESSOR_CONFLICT")
                if child:
                    validate(self.store, db, owner, child, self._now(), require_target_current=False)
            finally:
                if db.in_transaction:
                    db.rollback()
        return {"protocol": "text-account-successor-v1", "original_request_id": original_id,
                "original_input_hash": digest, "original_status": original["status"],
                "model": original["model"],
                "eligibility_watch": self.eligibility_watch.read(owner, original_id, source=source),
                "existing": {"request_id": child["request_id"], "status": child["status"],
                             "client_conversation_id": child["client_conversation_id"],
                             "target_account_ref": child[FIELD]["target_account_ref"],
                             "account_binding": {"provider_binding_id": child["provider_binding_id"],
                                                 "provider_account_identity": child["provider_account_identity"]}}
                             if child else None,
                "targets": [] if child else account_service.text_successor_targets(
                    original["model"], original["provider_account_identity"])}

    def read_account_handoff(self, owner, original_id, *, source, for_submission=False):
        """Read a known old turn and its one fresh-account next-step child."""
        from services.text_account_handoff import (source as handoff_source, FIELD, validate,
            original_bound_model_eligibility, _non_text_recognition, original_account_target,
            migration_allowed, UNAVAILABLE_SESSION_MODE, late_child_observed,
            exhausted_prior_child, registered_new_session, saved_copy_redo_budget)
        from services.account_service import account_service
        if source != "internal:listing":
            raise ConversationBindingError("listing owner required", code="CHAT_ACCOUNT_HANDOFF_INVALID")
        gallery = []
        with self._db() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            try:
                rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
                children = [json.loads(raw) for _, _, raw in rows]
                child = next((item for item in children if isinstance(item.get(FIELD), dict)), None)
                historical = bool(child and registered_new_session(
                    self.store, db, owner, original_id, child, self._now()))
                exhausted = exhausted_prior_child(self.store, db, owner, original_id,
                                                  self._now(), historical=historical)
                if len(rows) > (2 if exhausted else 1):
                    raise ConversationBindingError("account handoff fork", code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
                if len(children) != bool(exhausted) + bool(child):
                    raise ConversationBindingError("another successor exists", code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
                child_mode = (child or {}).get(FIELD, {}).get("mode")
                if child_mode == UNAVAILABLE_SESSION_MODE:
                    digest, original, _parent = handoff_source(self.store, db, owner, original_id,
                        self._now(), mode=UNAVAILABLE_SESSION_MODE,
                        gallery_child_id=child["request_id"], failed_copy_result=child[FIELD].get("failed_copy_result"),
                        allow_late_original=late_child_observed(child) or historical)
                    unavailable = True
                else:
                    try:
                        digest, original, _parent = handoff_source(self.store, db, owner, original_id, self._now(),
                            prepare_copy=child is None, allow_queued=True,
                            registered_child=child and child["request_id"], completed_read=not for_submission)
                        unavailable = bool(original.get("_missing_copy_result"))
                    except ConversationBindingError as exc:
                        # Only GET may report the short preview window.
                        # POST's preflight keeps the original conflict path.
                        if exc.code == "CHAT_SUPERSEDE_READ_UNAVAILABLE" and not for_submission:
                            raise
                        digest, original, _parent = handoff_source(self.store, db, owner, original_id,
                            self._now(), mode=UNAVAILABLE_SESSION_MODE, gallery_preview=gallery if not children else None)
                        unavailable = True
                redo_budget = {}
                if child:
                    validate(self.store, db, owner, child, self._now(), require_target_current=False,
                             completed_read=not for_submission)
                    if unavailable and not exhausted:
                        redo_budget = saved_copy_redo_budget(self.store, db, _parent, child, self._now())
                        from services.text_account_handoff import stopped_gallery_send, exhausted_listing_handoff_failure
                        if stopped_gallery_send(child, self._now()):
                            if original.get("_verified_gallery"):
                                redo_budget = {"redo_sends_upper_bound": 1}
                            elif original.get("_gallery_continuation") and exhausted_listing_handoff_failure(
                                    self.store, db, _parent, self._now()):
                                redo_budget = {"redo_sends_upper_bound": 2}
            finally:
                if db.in_transaction:
                    db.rollback()
        eligibility = original_bound_model_eligibility(original)
        same_ref = original_account_target(original) if (_non_text_recognition(original) or unavailable) and eligibility["state"] == "eligible" else None
        if gallery:
            if not same_ref:
                raise ConversationBindingError("original target unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
            # Never hold the SQLite snapshot over the physical read. Recheck
            # the complete source afterwards, including pauses and new children.
            conversation_binding_service.check_gallery_handoff(original)
            current = []
            with self._db() as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN DEFERRED")
                fresh = handoff_source(self.store, db, owner, original_id, self._now(),
                    mode=UNAVAILABLE_SESSION_MODE, input_hash=digest, gallery_preview=current)
                if fresh != (digest, original, _parent) or current != gallery:
                    raise ConversationBindingError("gallery changed", code="CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
        queued = bool(original.get("_queued_transfer"))
        blocked = queued and not migration_allowed(eligibility, non_text=False)
        # When the local executor owns a retired turn, observers can still
        # follow the recorded child, but need not pick an account or POST.
        if (queued and not child and not for_submission and self.admission.listing_executor is not None
                and (eligibility.get("reason") == "model_quota_exhausted" if original.get("_legacy_retired_review")
                     else original.get("_archived_account_exit"))
                and (not _parent.get("_listing_series") or _parent["_listing_series"] == original.get("_listing_first"))
                and (not original.get("_listing_first") or original.get("_listing_index", 0) > 0)
                and (original.get("_listing_program") or ((not _parent.get("active_session") or original.get("_legacy_retired_review"))
                     and "bound_account_unavailable" in ((original.get("waiting") or {}).get("reasons") or ())
                     and "earlier_group_request_unfinished" not in ((original.get("waiting") or {}).get("reasons") or ())))):
            blocked = True
        targets = []
        if not child and not blocked:
            if same_ref:
                targets = [{"target_account_ref": same_ref, "eligibility": "eligible",
                            "observed_at": eligibility["observed_at"]}]
            elif not unavailable and (not _non_text_recognition(original)
                                      or migration_allowed(eligibility, non_text=True)):
                targets = account_service.text_successor_targets(original["model"],
                                                                  original["provider_account_identity"])
                if queued and len(targets) > 1:
                    # Both the pool and an older observer take the first offer.
                    # Spread a retired batch using each request's existing digest.
                    # No new state, and no change to a previously chosen target.
                    start = int(digest[:8], 16) % len(targets)
                    targets = targets[start:] + targets[:start]
        return {"protocol": "text-account-handoff-v1", "original_request_id": original_id,
                **({"mode": "queued_unsent", "expected_product_work_version": _parent.get("version", 1)}
                   if queued else {}),
                "original_input_hash": digest, "original_status": original["status"],
                **({"reason": "missing_attributes_context"} if original.get("_missing_copy_result") else {}),
                **({"reason": "stale_result_after_recovery"}
                   if unavailable and original.get("_stale_parent_result") else {}),
                "model": original["model"], "product_work": original["_product_work"],
                "original_bound_model_eligibility": eligibility,
                "eligibility_watch": self.eligibility_watch.read(owner, original_id, source=source),
                **({"restart_mode": "terminal_non_text_recognition"} if _non_text_recognition(original) else {}),
                **({"mode": UNAVAILABLE_SESSION_MODE,
                    "expected_product_work_version": _parent.get("version", 1),
                    "active_session": _parent.get("active_session")}
                   if unavailable else {}),
                "existing": {"request_id": child["request_id"], "status": child["status"],
                             **redo_budget,
                             "client_conversation_id": child["client_conversation_id"],
                             "target_account_ref": child[FIELD]["target_account_ref"],
                             "account_binding": {"provider_binding_id": child["provider_binding_id"],
                                                 "provider_account_identity": child["provider_account_identity"]}}
                             if child else None,
                "targets": targets}

    def queued_handoff_messages(self, owner, original_id, payload, *, source):
        """The API must filter the actual frozen text, not the empty wire placeholder."""
        from services.text_account_handoff import source as handoff_source, reject
        if source != "internal:listing":
            reject()
        with self._db() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            _, old, _ = handoff_source(self.store, db, owner, original_id, self._now(),
                input_hash=payload["original_input_hash"], allow_queued=True,
                registered_child=payload["client_request_id"] if db.execute(
                    "SELECT 1 FROM requests WHERE owner=? AND id=? AND json_extract(receipt,"
                    "'$._supersedes_request_id')=?", (owner, payload["client_request_id"], original_id)
                ).fetchone() else None)
            if not old.get("_queued_transfer"):
                reject()
            return old["model"], old["_queued_transfer"]["messages"]

    def _requeue_verified_handoff(self, db, owner, current):
        """Retain the same verified, never-sent request and its original binding."""
        from services.text_account_handoff import review_handoff
        now = self._now()
        current.update(status="queued", error_code=None, upstream_outcome="not_sent",
                       waiting=None, _ready_at=now, _claim_id=None, _claim_until=None)
        if review_handoff(current):
            current["_bound_successor_resume_count"] = 1
        current.pop("finished_at", None)
        current["_execution_timeline"] = [*current["_execution_timeline"],
            {"stage": "known_unsent_successor_resumed", "at": now}][-EXECUTION_TIMELINE_LIMIT:]
        self.store.write_receipt(db, "text", owner, current["request_id"], current)

    def submit_account_handoff(self, owner, original_id, payload, *, source, filtered_messages=None):
        """Register one new physical session for the next workbench message."""
        from services.text_account_handoff import (source as handoff_source, _context, _image_context,
            body_from_source, FIELD, validate, _non_text_recognition, original_bound_model_eligibility,
            original_account_target, migration_allowed, UNAVAILABLE_SESSION_MODE, QUEUED_MODE,
            exhausted_prior_child, registered_new_session, resumable_failed_handoff)
        from services.account_service import account_service
        from services.product_work import locking_product_conversations
        required = {"client_request_id", "original_input_hash", "target_account_ref",
                    "messages", "context_refs", "product_work"}
        if (source != "internal:listing" or not isinstance(payload, dict)
                or not required <= set(payload)
                or set(payload) - required - {"thinking_effort", "image_task_ids", "mode",
                                            "expected_product_work_version", "failed_copy_result"}
                or (payload.get("mode") in {UNAVAILABLE_SESSION_MODE, QUEUED_MODE}) !=
                    (type(payload.get("expected_product_work_version")) is int)
                or payload.get("mode") not in {None, UNAVAILABLE_SESSION_MODE, QUEUED_MODE}):
            raise ConversationBindingError("listing handoff input invalid", code="CHAT_ACCOUNT_HANDOFF_INVALID")
        with self._db() as db:
            unavailable = payload.get("mode") == UNAVAILABLE_SESSION_MODE
            queued = payload.get("mode") == QUEUED_MODE
            existing_rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
            existing_child = next((item for _, _, raw in existing_rows
                if isinstance((item := json.loads(raw)).get(FIELD), dict)
                and item.get("request_id") == payload["client_request_id"]), None)
            historical = bool(unavailable and existing_child and registered_new_session(
                self.store, db, owner, original_id, existing_child, self._now()))
            digest, old, parent = handoff_source(self.store, db, owner, original_id, self._now(),
                input_hash=payload["original_input_hash"], mode=None if queued else payload.get("mode"),
                gallery_child_id=payload["client_request_id"],
                failed_copy_result=payload.get("failed_copy_result"), allow_late_original=historical,
                allow_queued=queued, registered_child=existing_child and existing_child["request_id"])
            if queued:
                prepared = old.get("_queued_transfer")
                expected_refs = prepared.get("context_refs") if prepared and old.get("_legacy_retired_review") is True else []
                if (not prepared or payload["messages"] != [] or payload["context_refs"] != expected_refs
                        or payload.get("image_task_ids", []) != [] or "thinking_effort" in payload
                        or filtered_messages is not None and filtered_messages != prepared["messages"]):
                    raise ConversationBindingError("invalid queued transfer", code="CHAT_ACCOUNT_HANDOFF_INVALID")
                payload = {**payload, **prepared}
            if (unavailable or queued) and parent.get("version", 1) != payload["expected_product_work_version"]:
                raise ConversationBindingError("product version changed",
                    code="CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT")
            if not queued and not old.get("_length_transfer"):
                if payload["context_refs"] or not (_non_text_recognition(old) or unavailable):
                    _context(self.store, db, owner, parent, payload["context_refs"],
                             allow_codex_fallback=unavailable)
                _image_context(self.store, db, owner, parent, payload.get("image_task_ids", []))
            rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
            exhausted = (exhausted_prior_child(self.store, db, owner, original_id, self._now(),
                                               historical=historical)
                         if unavailable else None)
            children = [json.loads(raw) for _, _, raw in rows]
            if len(children) > bool(exhausted) + 1:
                raise ConversationBindingError("account handoff already exists",
                                               code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
            handoffs = [item for item in children if isinstance(item.get(FIELD), dict)]
            if len(children) != bool(exhausted) + len(handoffs) or len(handoffs) > 1:
                raise ConversationBindingError("account handoff already exists",
                                               code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
            if handoffs:
                child = handoffs[0]
                if (child.get("request_id") == payload["client_request_id"]
                        and child.get(FIELD, {}).get("target_account_ref") == payload["target_account_ref"]):
                    validate(self.store, db, owner, child, self._now(), require_target_current=False)
                    expected = body_from_source(original_id, digest, old, parent, payload,
                        child["provider_account_identity"], child["provider_binding_id"])
                    retained = self.store.load_input(child["_input_ref"])
                    if expected != retained:
                        raise ConversationBindingError("account handoff input changed",
                                                       code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
                    if (not old.get("_verified_gallery") and not old.get("_gallery_continuation")
                            and resumable_failed_handoff(child, self._now())):
                        # Replay the same frozen request only after its old
                        # result read has settled. The original, child ID,
                        # binding and input hash remain unchanged.
                        with locking_product_conversations([expected]), self.store.transaction() as writer:
                            current = self.store.read_receipt(writer, "text", owner, child["request_id"])
                            if not current:
                                raise ConversationBindingError("account handoff input changed",
                                                               code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
                            if resumable_failed_handoff(current, self._now()):
                                validate(self.store, writer, owner, current, self._now())
                                self._requeue_verified_handoff(writer, owner, current)
                        self.admission.wake()
                        child = current
                    return {"protocol": "text-account-handoff-v1", "existing": True,
                            "request_id": child["request_id"], "status": child["status"],
                            "client_conversation_id": child["client_conversation_id"],
                            "account_binding": {"provider_binding_id": child["provider_binding_id"],
                                                "provider_account_identity": child["provider_account_identity"]},
                            "result": self._public(child)}
                raise ConversationBindingError("account handoff already exists",
                                               code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
            if (old.get("_verified_gallery") or old.get("_gallery_continuation")) and db.execute(
                    "SELECT 1 FROM requests WHERE owner=? AND id=?", (owner, payload["client_request_id"])).fetchone():
                raise ConversationBindingError("gallery request already exists", code="CHAT_ACCOUNT_HANDOFF_CONFLICT")
        target_ref = payload["target_account_ref"]
        eligibility = original_bound_model_eligibility(old)
        same_ref = original_account_target(old) if (_non_text_recognition(old) or unavailable) and eligibility["state"] == "eligible" else None
        if old.get("_queued_transfer") and not migration_allowed(eligibility, non_text=False):
            raise ConversationBindingError("original model loss unconfirmed",
                                           code="CHAT_ACCOUNT_HANDOFF_ORIGINAL_NOT_BLOCKED")
        targets = ([{"target_account_ref": same_ref}] if same_ref else
            account_service.text_successor_targets(old["model"], old["provider_account_identity"])
            if (not unavailable and (not _non_text_recognition(old)
                    or migration_allowed(eligibility, non_text=True))) else [])
        if target_ref not in {row["target_account_ref"] for row in targets}:
            raise ConversationBindingError("target account unavailable",
                                           code="CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        try:
            target_identity = account_service.resolve_public_chat_account(target_ref)
        except (RuntimeError, ValueError):
            raise ConversationBindingError("target account unavailable",
                                           code="CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE") from None
        # Check the exact step lineage before creating even a new binding.
        # The final prepared body is rebuilt with the real binding below.
        body_from_source(original_id, digest, old, parent, payload,
                         target_identity, "prebinding-validation")
        if old.get("_verified_gallery"):
            conversation_binding_service.check_gallery_handoff(old)
        try:
            binding_id, bound_identity = account_service.create_text_conversation_binding(
                text_model=old["model"], requested_account_identity=target_identity)
        except (RuntimeError, ValueError):
            raise ConversationBindingError("target account unavailable",
                                           code="CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE") from None
        if bound_identity != target_identity:
            raise ConversationBindingError("target account changed",
                                           code="CHAT_ACCOUNT_HANDOFF_TARGET_UNAVAILABLE")
        body = body_from_source(original_id, digest, old, parent, payload, target_identity, binding_id)
        with locking_product_conversations([body]):
            result = self._submit_prepared(owner, body, source=source)
        return {"protocol": "text-account-handoff-v1", "existing": False,
                "request_id": body["client_request_id"], "status": result.get("status"),
                "client_conversation_id": body["client_conversation_id"],
                "account_binding": {"provider_binding_id": binding_id,
                                    "provider_account_identity": bound_identity}, "result": result}

    def submit_account_successor(self, owner, original_id, payload, *, source):
        """Register exactly one fresh-account child; never re-send an old ID."""
        from services.text_account_successor import source as eligible_source, body_from_source, FIELD, validate
        from services.account_service import account_service
        from services.model_service import model_catalog_service
        from services.product_work import locking_product_conversations
        if source != "internal:listing" or set(payload) != {
                "client_request_id", "original_input_hash", "target_account_ref"}:
            raise ConversationBindingError("listing successor input invalid", code="CHAT_ACCOUNT_SUCCESSOR_INVALID")
        with self._db() as db:
            digest, old, retained = eligible_source(self.store, db, owner, original_id,
                                                      input_hash=payload["original_input_hash"])
            rows = TaskStore.text_successors(db, owner, original_id, with_receipts=True).fetchall()
            if rows:
                child = json.loads(rows[0][2]) if len(rows) == 1 else {}
                if (child.get("request_id") == payload["client_request_id"]
                        and child.get(FIELD, {}).get("target_account_ref") == payload["target_account_ref"]):
                    validate(self.store, db, owner, child, self._now(), require_target_current=False)
                    return {"protocol": "text-account-successor-v1", "existing": True,
                            "request_id": child["request_id"], "status": child["status"],
                            "client_conversation_id": child["client_conversation_id"],
                            "account_binding": {"provider_binding_id": child["provider_binding_id"],
                                                "provider_account_identity": child["provider_account_identity"]},
                            "result": self._public(child)}
                raise ConversationBindingError("account successor already exists",
                                               code="CHAT_ACCOUNT_SUCCESSOR_CONFLICT")
        target_ref = payload["target_account_ref"]
        targets = account_service.text_successor_targets(old["model"], old["provider_account_identity"])
        if target_ref not in {row["target_account_ref"] for row in targets}:
            raise ConversationBindingError("target account unavailable",
                                           code="CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE")
        try:
            target_identity = account_service.resolve_public_chat_account(target_ref)
            binding_id, bound_identity = account_service.create_text_conversation_binding(
                text_model=old["model"], requested_account_identity=target_identity)
        except (RuntimeError, ValueError):
            raise ConversationBindingError("target account unavailable",
                                           code="CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE") from None
        if bound_identity != target_identity:
            raise ConversationBindingError("target account changed",
                                           code="CHAT_ACCOUNT_SUCCESSOR_TARGET_UNAVAILABLE")
        body = body_from_source(original_id, digest, old, retained, payload["client_request_id"],
                                target_ref, target_identity, binding_id)
        with locking_product_conversations([body]):
            result = self._submit_prepared(owner, body, source=source)
        return {"protocol": "text-account-successor-v1", "existing": False,
                "request_id": body["client_request_id"], "status": result.get("status"),
                "client_conversation_id": body["client_conversation_id"],
                "account_binding": {"provider_binding_id": binding_id,
                                    "provider_account_identity": bound_identity}, "result": result}

    def submit_codex_fallback(self, owner, original_id, client_request_id, model, account_ref, reasoning_effort=None, *, source=None):
        """Create one native Responses successor from an immutable rejected Chat input."""
        if self.admission is None:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("CODEX_FALLBACK_ADMISSION_REQUIRED", 503)
        from services.codex_text_fallback import build_body
        with self._db() as db:
            body = build_body(self.store, db, owner, original_id, client_request_id, model, account_ref, reasoning_effort)
        return self._submit_prepared(owner, body, source=source)

    def codex_fallback_options(self, owner, original_id):
        """Read validated fallback eligibility and the already-cached Codex catalog."""
        if self.admission is None:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("CODEX_FALLBACK_ADMISSION_REQUIRED", 503)
        from services.codex_text_fallback import fallback_options_context
        with self._db() as db:
            existing = fallback_options_context(self.store, db, owner, original_id)
        if existing:
            return {"original_request_id": original_id, "eligible": False,
                    "reason": "CODEX_FALLBACK_ALREADY_CREATED", "existing_request_id": existing, "items": []}
        catalog = self.admission.codex.management_models()
        items = []
        for item in catalog.get("items", []):
            if not isinstance(item, dict) or item.get("route") != "codex":
                continue
            accounts = []
            for account in item.get("accounts", []):
                if not isinstance(account, dict) or not isinstance(account.get("account_ref"), str):
                    continue
                projected = {key: account[key] for key in ("account_ref", "state", "reason", "quota_bucket") if key in account}
                if "dispatchable_now" in account:
                    projected["dispatchable_now"] = account["dispatchable_now"]
                accounts.append(projected)
            items.append({key: item[key] for key in ("id", "route", "capabilities", "state", "reasoning_efforts") if key in item}
                         | {"accounts": accounts})
        return {"original_request_id": original_id, "eligible": True, "items": items}

    def submit_codex_continue(self, owner, parent_id, client_request_id, messages, step_ref=None, *, source=None):
        if self.admission is None:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("CODEX_FALLBACK_ADMISSION_REQUIRED", 503)
        from services.codex_text_fallback import build_continue_body
        with self._db() as db:
            body = build_continue_body(self.store, db, owner, parent_id, client_request_id, messages, step_ref)
        return self._submit_prepared(owner, body, source=source)

    def submit_codex_rejected_retry(self, owner, parent_id, client_request_id, *, source=None):
        """Durably register the one explicit retry of an empty-wire Codex rejection."""
        if self.admission is None:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("CODEX_FALLBACK_ADMISSION_REQUIRED", 503)
        from services.codex_text_fallback import build_rejected_retry_body
        with self._db() as db:
            body = build_rejected_retry_body(self.store, db, owner, parent_id, client_request_id)
        return self._submit_prepared(owner, body, source=source)

    def read_original_procurement(self, owner, request_id):
        from services.original_procurement import original_scope
        with self._db() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN DEFERRED")
            if self.store.read_receipt(db, "text", owner, request_id):
                return None
            permit = original_scope(self.store, db, owner, request_id)
            if permit:
                return {k: permit[k] for k in ("state", "request_id", "previous_id", "prepared_at_ms")}
        return None

    def admit_original_procurement(self, owner, body, *, source, previous_id, prepared_at_ms):
        from services.product_work import locking_product_conversations
        from services.original_procurement import IntakeSnapshotChanged, preparation, validate_original
        validate_original(body, body["client_request_id"], previous_id, source)
        for _ in range(3):
            with self._db() as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN DEFERRED")
                proof = preparation(self.store, db, owner, body, previous_id, prepared_at_ms)
            # Another product may have entered the queue during the alias
            # scan. Repeat only a local proof that failed before any insert.
            try:
                with locking_product_conversations([body]):
                    return self._submit_prepared(owner, body, source=source,
                                                 _original_procurement=(previous_id, prepared_at_ms, proof))
            except IntakeSnapshotChanged:
                continue
        from services.work_lifecycle import WorkLifecycleError
        raise WorkLifecycleError("PROCUREMENT_ORIGINAL_UNPROVEN")

    def _submit_prepared(self, owner, body, *, source=None, _resume_absent_successor=False,
                         _original_procurement=None, _series=None, _series_next=None, _activation=None,
                         _program_turn=False):
        from services.durable_forward import dispatch_model
        from services.workflow_scheduling import normalize_scheduling
        if "_scheduling" in body:
            body = {**body, "_scheduling": normalize_scheduling(body["_scheduling"])}
        if body.get("_scheduling") is not None and self.admission is None:
            raise ValueError("SCHEDULING_UNAVAILABLE")
        codex_markers = (
            body.get("_codex_fallback_of"), body.get("_codex_continue_of"), body.get("_codex_rejected_retry_of"),
        )
        if any(codex_markers) and self.admission is None:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError("CODEX_FALLBACK_ADMISSION_REQUIRED", 503)
        codex_product_bridge = (
            body.get("_route") == "codex"
            and ((body.get("_forward") or {}).get("protocol") == "codex")
            and bool(body.get("_codex_origin_request_id"))
            and sum(bool(marker) for marker in codex_markers) == 1
        )
        if "product_work" in body:
            from services.product_work import normalize_product_work, require_product_source
            from services.work_lifecycle import WorkLifecycleError
            body = {**body, "product_work": normalize_product_work(body["product_work"])}
            if body["product_work"] is None:
                raise WorkLifecycleError("PRODUCT_WORK_INVALID", 400)
            if source is None and body.get("supersedes_request_id"):
                # Dedicated original-successor resume has no new caller lane;
                # inherit only the owner-scoped, validated original relationship.
                with self._db() as db:
                    original = self.store.read_receipt(db, "text", owner, body["supersedes_request_id"])
                if original and original.get("_product_work") == body["product_work"]:
                    source = original.get("_source")
            # source is set by the authenticated API, never a body field.
            require_product_source({"role": "admin", "_trusted_source": source})
            if self.admission is None:
                raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
            if (body.get("_route", "chat") != "chat" or body.get("_public_session_ref")
                    or body.get("_scheduling") or body.get("_forward") or body.get("_editable")):
                if not codex_product_bridge:
                    raise WorkLifecycleError("PRODUCT_WORK_LEGACY_REQUIRED", 400)

        request_id, request_hash = self._submission_identity(owner, body)
        write_turn = self.store.listing_turn_writer(body) if _program_turn else None
        receipt = {"request_id": request_id, "client_conversation_id": body["client_conversation_id"],
                   "_route": body.get("_route", "chat"), "_operation": body.get("_operation", "text"),
                   "_forward_protocol": "editable_file" if body.get("_editable") else (body.get("_forward") or {}).get("protocol"),
                   "_editable_task_id": (body.get("_editable") or {}).get("task_id"),
                   "_editable_kind": (body.get("_editable") or {}).get("kind"),
                   "_expected_sends": int(body.get("_expected_sends") or 1),
                   "_previous_response_id": ((body.get("_forward") or {}).get("payload") or {}).get("previous_response_id"),
                   "route": str(body.get("_public_route") or ""),
                   "model": dispatch_model(body),
                   "request_message_id": str(uuid.uuid4()),
                   "request_parent_message_id": str(body.get("parent_message_id") or "").strip(),
                   "status": "queued", "boot": self.boot, "created_at": self._now(), "updated_at": self._now(),
                   "_execution_timeline": [{"stage": "accepted", "at": self._now()}]}
        with ExitStack() as registration, self.store.transaction() as db:
            previous = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if previous and previous[0] != request_hash:
                raise ConversationBindingError("request identity already has different input", code="CONVERSATION_REQUEST_CONFLICT")
            if _original_procurement is not None:
                if previous:
                    stored = json.loads(previous[1])
                    if (stored.get("_source") != source or stored.get("_product_work") != body["product_work"]
                            or stored.get("request_id") != request_id):
                        raise WorkLifecycleError("PROCUREMENT_ORIGINAL_UNPROVEN")
                    return self._public(stored)
                from services.original_procurement import verify_original
                verify_original(self.store, db, owner, body, source, *_original_procurement)
            if previous and _resume_absent_successor:
                # The dedicated missing-row recovery can accept exactly once.
                # A concurrent insert or a lost reply is read back, never reset.
                return self._public(json.loads(previous[1]))
            schedule = not previous
            previous_receipt = json.loads(previous[1]) if previous else None
            if not previous and _activation is None and _series_next is None:
                # All text routes share (owner, id). An unrelated plain request
                # cannot take a frozen turn while its product is being admitted.
                from services.listing_sequence import require_unreserved_text
                require_unreserved_text(self.store, db, owner, request_id)
            if source == "internal:listing" and body.get("product_work"):
                from services.listing_sequence import attach
                attach(self, db, owner, receipt, body, previous_receipt, _series, _series_next, _activation)
                if _series is not None and previous_receipt:
                    return self._public(previous_receipt)
            if (previous_receipt and previous_receipt.get("_product_work_key")
                    and source is not None and previous_receipt.get("_source") != source):
                from services.work_lifecycle import WorkLifecycleError
                raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT", 403)
            public_chat_submission = str(body.get("_public_route") or "") == "chat"
            safe_capacity_retry = bool(
                previous_receipt
                and public_chat_submission
                and previous_receipt.get("route") == "chat"
                and previous_receipt.get("status") == "failed"
                and previous_receipt.get("error_code") == "TEXT_TASK_CAPACITY_EXCEEDED"
                and previous_receipt.get("upstream_outcome") == "not_sent"
            )
            if previous and (
                (previous_receipt["status"] == "not_started" and not public_chat_submission)
                or safe_capacity_retry
            ):
                receipt = {
                    **previous_receipt,
                    "status": "queued",
                    "model": dispatch_model(body),
                    "boot": self.boot,
                    "updated_at": self._now(),
                }
                if safe_capacity_retry:
                    for field in ("error_code", "upstream_outcome", "finished_at"):
                        receipt.pop(field, None)
                if not receipt.get("_input_ref"):
                    # Original ID/hash already matched. Retain the actual input
                    # of a legacy explicitly-unsent retry before accepting it.
                    receipt.update(_input_ref=self.store.save_input(body, listing_turn=source == "internal:listing"),
                                   _sequence=self.store.next_sequence(db),
                                   _source=source or "key:" + owner,
                                   _input_bytes=_retained_size(body),
                                   _turn_reserved=False, _submission_started=False)
                receipt.setdefault("_execution_timeline", [{"stage": "accepted", "at": self._now()}])
                self.store.update_text_result(db, owner, request_id, receipt)
                schedule = True
            elif not previous:
                if body.get("_codex_fallback_of"):
                    from services.codex_text_fallback import validate_prepared
                    validate_prepared(self.store, db, owner, body)
                    receipt.update(
                        _codex_fallback_of=body["_codex_fallback_of"],
                        _codex_origin_request_id=body["_codex_origin_request_id"],
                        _codex_fallback_input_hash=body["_codex_fallback_input_hash"],
                        _codex_fallback_protocol=body["_codex_fallback_protocol"],
                    )
                if body.get("_codex_continue_of"):
                    from services.codex_text_fallback import validate_prepared_continue
                    validate_prepared_continue(self.store, db, owner, body)
                    receipt.update(
                        _codex_continue_of=body["_codex_continue_of"],
                        _codex_origin_request_id=body["_codex_origin_request_id"],
                        _codex_fallback_input_hash=body["_codex_fallback_input_hash"],
                        _codex_fallback_protocol=body["_codex_fallback_protocol"],
                    )
                if body.get("_codex_rejected_retry_of"):
                    from services.codex_text_fallback import validate_prepared_rejected_retry
                    validate_prepared_rejected_retry(self.store, db, owner, body)
                    receipt.update(
                        _codex_rejected_retry_of=body["_codex_rejected_retry_of"],
                        _codex_origin_request_id=body["_codex_origin_request_id"],
                        _codex_fallback_input_hash=body["_codex_fallback_input_hash"],
                        _codex_fallback_protocol=body["_codex_fallback_protocol"],
                    )
                if any(codex_markers):
                    effort = (((body.get("_forward") or {}).get("payload") or {}).get("reasoning") or {}).get("effort")
                    if isinstance(effort, str):
                        receipt["_codex_reasoning_effort"] = effort
                if body.get("_requested_account_ref") is not None:
                    from services.account_service import account_service
                    accounts = self.admission.accounts if self.admission is not None else account_service
                    receipt["_requested_account_ref"] = body["_requested_account_ref"]
                    receipt["_requested_account_identity"] = (accounts.resolve_image_account(body["_requested_account_ref"])
                        if body.get("_operation") == "image" else accounts.resolve_public_chat_account(body["_requested_account_ref"]))
                    if (body.get("provider_account_identity")
                            and body["provider_account_identity"] != receipt["_requested_account_identity"]):
                        raise ConversationBindingError("account selection conflicts with binding",
                                                       code="CHAT_ACCOUNT_SELECTION_CONFLICT")
                retired_sources = []
                expected_native_sequence = self._prepare_supersede(db, owner, body, receipt, retired_sources=retired_sources)
                self._prepare_unsent_retry(db, owner, body, receipt, source=source)
                self._continue_public_session(db, owner, body, receipt)
                from services.generation_completion import attach_replacement
                attach_replacement(self.store, db, "text", owner, request_id, body, receipt)
                assigned_sequence = self.store.next_sequence(db)
                if expected_native_sequence is not None and assigned_sequence != expected_native_sequence:
                    raise ConversationBindingError("native no-final acceptance order changed", code="CHAT_SUPERSEDE_INVALID")
                if write_turn is None:
                    receipt["_input_ref"] = (_activation["inputs"][0] if _activation is not None
                                             else self.store.save_input(body, listing_turn=source == "internal:listing"))
                receipt.update({"_sequence": assigned_sequence,
                                "_source": source or "key:" + owner,
                                "_input_bytes": _retained_size(body),
                                "_turn_reserved": False,
                                "_submission_started": False})
                if (receipt.get("_public_session_ref") and not receipt.get("_completion_of")
                        and receipt.get("_route") == "chat" and receipt.get("_operation") == "text"
                        and not receipt.get("_forward_protocol")):
                    receipt["_automatic_generation_recovery"] = True
                for field in ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id"):
                    if body.get(field):
                        receipt[field] = body[field]
                from services.workflow_scheduling import prepare_receipt
                from services.work_lifecycle import ensure_work
                prepare_receipt(receipt, body.get("_scheduling"), receipt["_source"])
                from services.product_work import ensure_product_work
                product = body.get("product_work")
                previous_id = (receipt.get("_supersedes_request_id") or receipt.get("_retry_unsent_of")
                               or receipt.get("_previous_request_id")
                               or receipt.get("_completion_of") or receipt.get("_codex_fallback_of")
                               or receipt.get("_codex_continue_of") or receipt.get("_codex_rejected_retry_of"))
                original = self.store.read_receipt(db, "text", owner, previous_id) if previous_id else None
                if original and original.get("_product_work"):
                    from services.work_lifecycle import WorkLifecycleError
                    if product is not None and product != original["_product_work"]:
                        invalid_image_product = bool(
                            receipt.get(self._WORKBENCH_DERIVED_MARKER, {}).get("mode") == "invalid_image_input"
                            and product.get("product_ref") == original["_product_work"].get("product_ref")
                            and (product.get("step_ref") == original["_product_work"].get("step_ref")
                                 or product.get("step_ref") == "direct-listing.content.copy:" + request_id)
                        )
                        unsent_retry_product = bool(
                            receipt.get("_retry_unsent_of")
                            and product.get("product_ref") == original["_product_work"].get("product_ref")
                            and product.get("step_ref")
                            == "direct-listing.content.copy:" + request_id
                        )
                        account_handoff_product = bool(
                            receipt.get("_text_account_handoff")
                            and product.get("product_ref") == original["_product_work"].get("product_ref")
                            and product == receipt["_text_account_handoff"].get("product_work")
                        )
                        if (not account_handoff_product and not unsent_retry_product and not invalid_image_product and (not codex_product_bridge
                                or product.get("product_ref") != original["_product_work"].get("product_ref"))):
                            raise WorkLifecycleError("PRODUCT_WORK_BINDING_CONFLICT")
                    else:
                        product = original["_product_work"]
                    if not codex_product_bridge and receipt.get("_route") == "codex":
                        raise WorkLifecycleError("PRODUCT_WORK_LEGACY_REQUIRED", 400)
                    if source is not None and source != original.get("_source"):
                        raise WorkLifecycleError("PRODUCT_WORK_SOURCE_CONFLICT")
                    receipt["_source"] = original["_source"]
                    prepare_receipt(receipt, body.get("_scheduling"), receipt["_source"])
                    if self.admission is None:
                        raise WorkLifecycleError("PRODUCT_WORK_UNAVAILABLE", 503)
                # Adopted procurement turns retain their original series proof.
                # Only the live product program can register their successor.
                if (retired_sources and retired_sources[0].get("_listing_first")
                        and not retired_sources[0].get("_listing_program")):
                    from services.listing_sequence import attach_archived_successor
                    attach_archived_successor(self.store, db, owner, retired_sources[0], receipt, product)
                parent = ensure_product_work(self.store, db, "text", owner, request_id, receipt,
                                             product, source=receipt["_source"])
                if (receipt.get("_text_account_handoff") or {}).get("mode") == "queued_unsent":
                    from services.product_work import record_unsent_cancellation
                    record_unsent_cancellation(self.store, db, parent, original,
                                               receipt["_supersedes_input_hash"], self._now())
                if parent is None:
                    ensure_work(self.store, db, "text", owner, request_id, receipt,
                                source=receipt["_source"], scheduling=receipt.get("_scheduling"))
                # A pause or a newer answer may have won while encoding.
                # Only publish this private input after the existing member checks.
                if write_turn is not None:
                    receipt["_input_ref"] = write_turn()
                    write_turn = None
                self.store.insert_text_request(db, owner, request_id, request_hash, receipt)
                if _original_procurement is not None or _activation is not None:
                    from services.original_procurement import spend_scope
                    spend_scope(self.store, db, _activation if _activation is not None else _original_procurement[2][0])
                # A separate process may have restored the account or an alias
                # while preparing the child. Lock only for the final check and
                # commit, so rollback always preserves the unsent original.
                if retired_sources:
                    from services.account_exit import archived_exit
                    from services.account_state_lock import AccountStateBusy
                    try:
                        if not archived_exit(self.store, db, retired_sources[0], commit=registration,
                                             queued_owner=owner):
                            raise AccountStateBusy("withdrawn account returned")
                    except AccountStateBusy as exc:
                        raise ConversationBindingError("account changed during handoff",
                            code="CHAT_ACCOUNT_HANDOFF_PRODUCT_CONFLICT") from exc
        if schedule and self.admission is not None:
            self.admission.wake()
        elif schedule:
            try:
                self.executor.submit(self._run, owner, request_id, {**body, "_request_message_id": receipt["request_message_id"]})
            except TextTaskCapacityError:
                # The receipt already exists, so overload is a durable known
                # rejection that can be queried safely without another submit.
                self._update(
                    owner,
                    request_id,
                    status="failed",
                    error_code="TEXT_TASK_CAPACITY_EXCEEDED",
                    upstream_outcome="not_sent",
                    finished_at=self._now(),
                )
            except Exception:
                # No upstream call was scheduled, so this is a known rejection.
                self._update(owner, request_id, status="failed", error_code="CONVERSATION_SCHEDULING_FAILED")
        return self.read(owner, request_id)

    @staticmethod
    def _never_sent_bound_successor(receipt, now):
        """Shared receipt, lease and identity checks for stopped cursor-change children."""
        timeline = receipt.get("_execution_timeline")
        if (not failed_before_send_timeline(timeline)
                or receipt.get("_last_sent_sequence") is not None
                or receipt.get("upstream_submission_started") is True or receipt.get("upstream_unfinished")
                or any(receipt.get(key) is not None for key in ("content", "result", "data"))
                or type(receipt.get("send_count", 0)) is not int or receipt.get("send_count", 0) != 0
                or type(receipt.get("_bound_successor_resume_count", 0)) is not int
                or receipt.get("_bound_successor_resume_count", 0) != 0):
            return False
        for claim, until in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until")):
            expires = receipt.get(until)
            if (expires is not None and (type(expires) not in (int, float) or not math.isfinite(expires) or expires > now)
                    or receipt.get(claim) and expires is None):
                return False
        return bool(receipt.get("_route", "chat") == "chat" and receipt.get("_operation", "text") == "text"
            and not receipt.get("_public_session_ref") and not receipt.get("_forward_protocol")
            and receipt.get("status") == "failed" and receipt.get("error_code") == "CHAT_SUPERSEDE_CURSOR_CHANGED"
            and receipt.get("upstream_outcome") == "not_sent"
            and all(receipt.get(key) is False for key in ("_submission_started", "_turn_reserved", "_executing"))
            and not any(receipt.get(key) for key in ("_recovery_paused", "_recovery_suppressed", "_execution_wait_ended_at", "_attempt_finished_at"))
            and all(isinstance(receipt.get(key), str) and receipt[key] for key in
                ("_input_ref", "_supersedes_request_id", "request_id", "request_message_id")))

    @staticmethod
    def _known_unsent_category_successor(receipt, now):
        return (TextTaskService._never_sent_bound_successor(receipt, now)
            and isinstance(receipt.get("_derived_input"), dict)
            and receipt["_derived_input"].get("kind") == "category_directory_parent_v1")

    @staticmethod
    def _known_unsent_no_final_successor(receipt, now):
        """Recognize one stopped plain no-final child that never sent.

        This remains separate from the category-derived predicate: an absent
        derivation is not evidence that an arbitrary cursor-changed row is
        safe to resume.  The original is revalidated transactionally below,
        then the normal runner repeats its live no-final tail check before
        any upstream send.
        """
        return (TextTaskService._never_sent_bound_successor(receipt, now)
            and receipt.get("_derived_input") is None and receipt.get("_supersedes_no_final") is True)

    @staticmethod
    def _known_unsent_incomplete_successor(receipt, now):
        """Permit only a stopped, never-sent compact incomplete child, once."""
        return (TextTaskService._never_sent_bound_successor(receipt, now)
            and receipt.get("_supersedes_incomplete") is True
            and not receipt.get("_supersedes_no_final")
            and not any(key in receipt for key in ("content", "result", "data", "_missing_successor_resume"))
            and isinstance(receipt.get("_derived_input"), dict)
            and receipt["_derived_input"].get("kind") == "combined_copy_compact_v1")

    @staticmethod
    def _strict_successor_sequence(previous, successor):
        """Keep a resumed child on its original, ordered lineage."""
        parent_sequence = previous.get("_sequence")
        child_sequence = successor.get("_sequence")
        return (type(parent_sequence) is int and parent_sequence > 0
                and type(child_sequence) is int and child_sequence > 0
                and parent_sequence < child_sequence)

    def _validated_unsent_successor_input(self, db, owner, request_hash, receipt, now):
        plain_no_final = self._known_unsent_no_final_successor(receipt, now)
        incomplete = self._known_unsent_incomplete_successor(receipt, now)
        if not (plain_no_final or incomplete or self._known_unsent_category_successor(receipt, now)):
            raise ConversationBindingError("successor is not known unsent", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        body = self.store.load_input(receipt["_input_ref"])
        if self._submission_identity(owner, body) != (receipt["request_id"], request_hash):
            raise ConversationBindingError("retained successor input changed", code="CONVERSATION_REQUEST_CONFLICT")
        previous = self._validate_supersede(self.store, db, owner, receipt, now)
        if plain_no_final and (not self._strict_successor_sequence(previous, receipt)
                               or not self._no_final_successor_source(previous, now)):
            raise ConversationBindingError("original no-final proof is unavailable", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        if incomplete and (not self._strict_successor_sequence(previous, receipt)
                           or not self._incomplete_compact_successor_source(previous, now)):
            raise ConversationBindingError("original incomplete proof is unavailable", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        if previous.get("_recovery_paused") or previous.get("_recovery_suppressed"):
            raise ConversationBindingError("original recovery is paused", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        return body

    def resume_unsent_successor(self, owner, request_id, envelope):
        """Resume a proved-unsent supported child, or a still-absent no-final v4 ID.

        No original outcome or identity is rewritten. The normal runner repeats
        its original-node checks at both the read and final send boundaries.
        """
        if self.admission is None:
            raise ConversationBindingError("durable admission is unavailable", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        if (set(envelope) == self.SUPERSEDE_FIELDS | {"derived_input", "continue_after_no_final"}
                and envelope.get("client_request_id") == request_id
                and envelope.get("continue_after_no_final") is True
                and envelope.get("derived_input") in ({"kind": "attributes_required_only_v4"}, {"kind": "combined_copy_compact_v1"})):
            # A rejected initial submit has no durable row and cannot have sent:
            # submission always commits its row before admission is awakened.
            # Reuse that transaction, immutable derivation and fresh send guard.
            # Existing rows are only returned, including UNKNOWN/failed rows.
            return self.submit(owner, envelope, _resume_absent_successor=True)
        category_envelope = (set(envelope) == self.SUPERSEDE_FIELDS | {"derived_input"}
            and envelope.get("derived_input") == {"kind": "category_directory_parent_v1"})
        plain_no_final_envelope = (set(envelope) == self.SUPERSEDE_FIELDS | {"continue_after_no_final"}
            and envelope.get("continue_after_no_final") is True)
        incomplete_envelope = (set(envelope) == self.SUPERSEDE_FIELDS | {"derived_input", "continue_after_incomplete"}
            and envelope.get("derived_input") == {"kind": "combined_copy_compact_v1"}
            and envelope.get("continue_after_incomplete") is True)
        if (envelope.get("client_request_id") != request_id
                or not (category_envelope or plain_no_final_envelope or incomplete_envelope)):
            raise ConversationBindingError("original successor envelope required", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE")
        expanded = self.submission_input(owner, envelope)
        identity = self._submission_identity(owner, expanded)
        with self.store.transaction() as db:
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if not row:
                raise ConversationBindingError("successor not found", code="CHAT_REQUEST_NOT_FOUND")
            if identity != (request_id, row[0]):
                raise ConversationBindingError("retained successor input changed", code="CONVERSATION_REQUEST_CONFLICT")
            receipt = json.loads(row[1])
            if receipt.get("_bound_successor_resume_count") == 1:
                return self._public(receipt)  # Concurrent/restart duplicates consume no second resume.
            try:
                self._validated_unsent_successor_input(db, owner, row[0], receipt, self._now())
            except (OSError, ValueError, TypeError, KeyError):
                raise ConversationBindingError("retained successor input unavailable", code="CHAT_UNSENT_SUCCESSOR_NOT_RESUMABLE") from None
            updated = dict(receipt)
            failure = {key: receipt[key] for key in (
                "status", "error_code", "upstream_outcome", "finished_at", "updated_at", "_execution_timeline") if key in receipt}
            guard = safe_no_final_guard_diagnostic(receipt.get("_no_final_guard"))
            if guard is not None:
                failure["_no_final_guard"] = guard
            updated["_bound_successor_resume_failure"] = failure
            updated.pop("_no_final_guard", None)
            for key in ("error_code", "upstream_outcome", "finished_at", "waiting", "_ready_at", "_claim_id", "_claim_until"):
                updated.pop(key, None)
            updated.update(status="queued", boot=self.boot, updated_at=self._now(),
                _bound_successor_resume_count=1, _executing=False, _turn_reserved=False, _submission_started=False)
            updated["_execution_timeline"] = [*receipt["_execution_timeline"], {"stage": "known_unsent_successor_resumed", "at": self._now()}][-EXECUTION_TIMELINE_LIMIT:]
            self.store.write_receipt(db, "text", owner, request_id, updated)
        self.admission.wake()
        return self._public(updated)

    @staticmethod
    def _missing_successor_attempt(receipt):
        """Return the private one-use resend record, if it is well formed.

        ``request_message_id`` remains the ID of the original submitted
        successor.  The retry needs its own upstream user-node ID, otherwise a
        late appearance of the original node is indistinguishable from a new
        send.  This marker is deliberately part of the existing receipt: it is
        committed before a transport can start and survives a process crash.
        """
        value = receipt.get("_missing_successor_resume")
        if not isinstance(value, dict) or set(value) - {
            "version", "attempt", "state", "request_message_id",
            "original_request_message_id", "submission_parent_message_id",
            "attempt_submission_parent_message_id",
            "request_parent_message_id", "accepted_at", "submitted_at",
            "recovered_at", "result_source", "prior", "question",
        }:
            return None
        if (value.get("version") != 1 or value.get("attempt") != 1
                or value.get("state") not in {"reserved", "submitted", "recovered"}
                or any(not isinstance(value.get(key), str) or not value[key].strip()
                       for key in ("request_message_id", "original_request_message_id",
                                   "submission_parent_message_id"))
                or value["original_request_message_id"] != receipt.get("request_message_id")
                or value["request_message_id"] == value["original_request_message_id"]
                or not isinstance(value.get("prior"), dict)):
            return None
        for key in ("accepted_at", "submitted_at", "recovered_at"):
            if key in value and (type(value[key]) not in (int, float) or not math.isfinite(value[key])):
                return None
        parent = value.get("request_parent_message_id")
        if parent is not None and (not isinstance(parent, str) or not parent.strip()):
            return None
        attempt_parent = value.get("attempt_submission_parent_message_id")
        if attempt_parent is not None and (not isinstance(attempt_parent, str) or not attempt_parent.strip()):
            return None
        if ("question" in value) != ("_missing_successor_resume" in value["prior"]) or (
                "question" in value and (not isinstance(value["question"], str) or not value["question"].strip())):
            return None
        if value.get("result_source") not in (None, "original", "replacement"):
            if not (value["result_source"] == "previous" and value["state"] == "recovered"
                    and "question" in value and receipt.get("_listing_program")
                    and (receipt.get("_product_work") or {}).get("step_ref") == "source-facts:clarify"):
                return None
        return value

    @classmethod
    def _recovery_started_at(cls, receipt, now):
        """Return the current recovery window's durable start time.

        A missing-successor resend retains the original receipt verbatim in
        ``prior``.  Its own finite original-result reads must begin at the
        reservation, rather than inheriting the old stopped receipt's age.
        """
        marker = cls._missing_successor_attempt(receipt)
        started = marker.get("accepted_at") if marker else receipt.get("created_at")
        return float(started) if type(started) in (int, float) and math.isfinite(started) else now

    @classmethod
    def _late_413_original_scope(cls, receipt, *, short_question=False, full_chat_replay=False, lookup_only=False):
        """Verify the preceding refusal. A third POST is only an existing shorter question."""
        marker = cls._missing_successor_attempt(receipt)
        if (not marker or marker["state"] != "submitted" or marker.get("result_source") is not None
                or "accepted_at" not in marker or not isinstance(receipt.get("_product_work"), dict)):
            return None
        prior = marker["prior"]
        timeline = receipt.get("_execution_timeline")
        boundary = {"stage": "missing_successor_resume_reserved", "at": marker["accepted_at"]}
        # The short question can lose its response after sending. In that
        # case the stored 413 belongs to its predecessor. Its two siblings
        # are still useful for reading one late answer from the same GET.
        interrupted = (lookup_only and short_question and receipt.get("upstream_outcome") == "unknown"
                       and receipt.get("original_failure_phase") == "runner"
                       and receipt.get("original_exception_category") == "other")
        if (("_missing_successor_resume" in prior) != short_question
                or short_question and (not cls._rejected_question_pair(prior)
                    or marker["request_message_id"] == prior["_missing_successor_resume"]["request_message_id"])
                or not cls._stopped_missing_successor(prior)
                or not cls._workbench_derived_mode_eligible(prior, "413_request_missing", 0)
                or type(prior.get("recovery_no_result_reads")) is not int
                or prior["recovery_no_result_reads"] < cls.UNRECOVERABLE_QUALIFIED_READS
                or marker["submission_parent_message_id"] != (prior.get("_submission_parent_message_id") or prior.get("parent_message_id"))
                or any(marker.get(k) not in (None, marker["submission_parent_message_id"]) for k in
                       ("request_parent_message_id", "attempt_submission_parent_message_id"))
                or receipt.get("_source") != "internal:listing"
                or not receipt.get("_listing_program")
                or (receipt.get("_product_work") or {}).get("step_ref") != "source-facts:clarify"
                or receipt.get("status") != "failed" or receipt.get("error_code") != "RESULT_UNRECOVERABLE"
                # A running current node suppresses branch selection for that
                # document only. On the next read, check both IDs afresh.
                or receipt.get("recovery_reason") not in ("REQUEST_MESSAGE_NOT_FOUND", "REQUEST_RESULT_INCOMPLETE")
                or receipt.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
                or receipt.get("original_http_status") != 413
                or (not interrupted and receipt.get("original_failure_phase") != "stream_open")
                or (not interrupted and receipt.get("original_exception_category") != "http"
                    and not ((short_question or full_chat_replay) and receipt.get("original_exception_category") == "other"
                             and receipt.get("original_upstream_error") in (None, {})))
                or receipt.get("original_upstream_request_stage") != "conversation"
                or receipt.get("_submission_started") is not True or receipt.get("_executing") is not False
                or receipt.get("_turn_reserved") is not False or receipt.get("_recovery_paused")
                or receipt.get("_recovery_suppressed") or receipt.get("_send_hold")
                or any(receipt.get(k) for k in ("content", "result", "data", "upstream_unfinished", "_upstream_terminal",
                    "_claim_id", "_recovery_claim_id", "_work_key", "_completion", "_completion_of", "_supersedes_request_id",
                    "_text_account_handoff", "_archived_account_exit", "manual_result", "result_file_ids", "result_sediment_ids"))
                or not isinstance(timeline, list) or timeline.count(boundary) != 1):
            return None
        index = timeline.index(boundary)
        prior_timeline = prior.get("_execution_timeline")
        if not isinstance(prior_timeline, list) or timeline[:index] != (prior_timeline + [boundary])[-(index + 1):-1]:
            return None
        before, after = timeline[:index], timeline[index + 1:]
        def rejected_once(events):
            if any(not isinstance(x, dict) or x.get("stage") in ("first_output", "artifact_saved") for x in events):
                return False
            sent = [i for i, x in enumerate(events) if x.get("stage") == "send_call_started"]
            headers = [i for i, x in enumerate(events) if x.get("stage") == "response_headers_received"]
            return len(sent) == len(headers) == 1 and sent[0] < headers[0] and events[headers[0]].get("status_code") == 413
        # The nested pair is checked above against its own complete timeline.
        if interrupted:
            if any(not isinstance(event, dict) for event in after):
                return None
            observed = [event["stage"] for event in after if event.get("stage") in (
                "send_call_started", "response_headers_received", "first_output", "stream_finished", "artifact_saved")]
            if observed != ["send_call_started"]:
                return None
        elif (not short_question and not rejected_once(before)) or not rejected_once(after):
            return None
        for key in ("request_id", "request_message_id", "_input_ref", "_product_work_key", "_listing_program",
                    "_product_work", "provider_account_identity", "provider_binding_id", "client_conversation_id",
                    "conversation_id", "parent_message_id", "_submission_parent_message_id"):
            if receipt.get(key) != prior.get(key):
                return None
        return prior

    @classmethod
    def _rejected_question_pair(cls, receipt):
        """Two refused POSTs on one original clarification. Never extend this pair."""
        seen = receipt.get("_listing_original_read")
        return (isinstance(seen, dict) and seen.get("checked_both") is True
                and type(seen.get("checks")) is int and seen["checks"] > 0
                and "pending" not in seen and not receipt.get("recovery_claim_id")
                and cls._stopped_missing_successor(receipt)
                and cls._late_413_original_scope(receipt) is not None)

    @classmethod
    def _missing_successor_recovery_receipt(cls, receipt, *, saved_result=False):
        marker = cls._missing_successor_attempt(receipt)
        if saved_result and marker and marker.get("result_source") == "previous":
            # The middle user node answered after the shorter question had
            # already been refused. Keep the latter's submitted proof intact.
            marker = cls._missing_successor_attempt(marker["prior"])
        if not marker or (marker["state"] != "submitted" and not (
                saved_result and marker["state"] == "recovered" and marker.get("result_source") == "replacement")):
            return None
        # First look for the replacement. Its own cursor is distinct from
        # that of the original even when both used the same parent.
        return {
            **receipt,
            "request_message_id": marker["request_message_id"],
            "request_parent_message_id": marker.get("request_parent_message_id")
                or marker["submission_parent_message_id"],
            "_submission_parent_message_id": marker.get("attempt_submission_parent_message_id")
                or marker["submission_parent_message_id"],
        }

    def _update_missing_successor_cursor(self, owner, request_id, marker_id, cursor):
        """Keep new-attempt cursor evidence private to its one-use marker."""
        with self.store.transaction() as db:
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            current = json.loads(row[0]) if row else None
            marker = self._missing_successor_attempt(current or {})
            if (not marker or marker["request_message_id"] != marker_id
                    or marker["state"] not in {"reserved", "submitted"}):
                return
            actual_parent = cursor.get("request_parent_message_id")
            actual_submission_parent = cursor.get("_submission_parent_message_id")
            if ((isinstance(actual_parent, str) and actual_parent.strip())
                    or (isinstance(actual_submission_parent, str) and actual_submission_parent.strip())):
                marker = {
                    **marker,
                    **({"request_parent_message_id": actual_parent}
                       if isinstance(actual_parent, str) and actual_parent.strip() else {}),
                    **({"attempt_submission_parent_message_id": actual_submission_parent}
                       if isinstance(actual_submission_parent, str) and actual_submission_parent.strip() else {}),
                }
                current["_missing_successor_resume"] = marker
                current["updated_at"] = self._now()
                self.store.update_text_result(db, owner, request_id, current)

    def _mark_missing_successor_recovered(self, owner, request_id, source="replacement"):
        with self.store.transaction() as db:
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            current = json.loads(row[0]) if row else None
            marker = self._missing_successor_attempt(current or {})
            if marker and marker["state"] in {"reserved", "submitted"}:
                current["_missing_successor_resume"] = {**marker, "state": "recovered", "recovered_at": self._now(),
                                                          "result_source": source}
                current["updated_at"] = self._now()
                self.store.update_text_result(db, owner, request_id, current)

    @staticmethod
    def _stopped_missing_successor(receipt):
        timeline = receipt.get("_execution_timeline")
        return not (receipt.get("_route", "chat") != "chat" or receipt.get("_operation", "text") != "text"
                or receipt.get("_forward_protocol") or receipt.get("_public_session_ref")
                or receipt.get("_expected_sends") != 1
                or receipt.get("_derived_input")
                or receipt.get("_submission_started") is not True
                or receipt.get("status") != "failed" or receipt.get("error_code") != "RESULT_UNRECOVERABLE"
                or receipt.get("upstream_outcome") != "unknown"
                or receipt.get("recovery_reason") != "REQUEST_MESSAGE_NOT_FOUND"
                or receipt.get("_attempt_reason") != "ORIGINAL_REQUEST_MESSAGE_NOT_FOUND"
                or not isinstance(receipt.get("_attempt_finished_at"), (int, float))
                or receipt.get("_execution_wait_ended_at") is None
                or receipt.get("_executing") or receipt.get("_turn_reserved")
                or receipt.get("_work_key") or receipt.get("_completion") or receipt.get("_completion_of")
                or receipt.get("_recovery_paused") or receipt.get("_recovery_suppressed")
                or not isinstance(timeline, list)
                or not isinstance(receipt.get("request_message_id"), str) or not receipt["request_message_id"])

    @classmethod
    def _unsent_missing_successor(cls, receipt):
        """A previously authorized private message is distinct from its stopped predecessor."""
        from services.listing_screen import rejected
        marker = cls._missing_successor_attempt(receipt)
        if (not marker or marker["state"] != "reserved" or receipt.get("_submission_started") is not False
                or any(key in marker for key in ("submitted_at", "recovered_at", "result_source"))
                or not marker.get("accepted_at") or not (cls._stopped_missing_successor(marker["prior"])
                    or rejected(marker["prior"], marker["accepted_at"]))):
            return False
        prior = marker["prior"]
        if "_missing_successor_resume" in prior and (
                not cls._rejected_question_pair(prior)
                or marker["request_message_id"] == prior["_missing_successor_resume"]["request_message_id"]
                or any(receipt.get(k) != prior.get(k) for k in
                       ("_listing_program", "_product_work", "_product_work_key", "_source"))):
            return False
        if (marker["submission_parent_message_id"] != (
                prior.get("_submission_parent_message_id") or prior.get("parent_message_id"))
                or any(receipt.get(key) != prior.get(key) for key in (
                    "request_id", "request_message_id", "_input_ref", "client_conversation_id",
                    "provider_account_identity", "provider_binding_id", "conversation_id",
                    "_last_sent_sequence", "send_count", "_send_sequence", "_expected_sends",
                    "_route", "_operation", "_forward_protocol", "_supersedes_request_id"))
                or any(receipt.get(key) is not None for key in ("content", "result", "data"))
                or receipt.get("_upstream_terminal") or receipt.get("upstream_unfinished")):
            return False
        # Only evidence strictly before this exact durable reservation is historical.
        history = receipt.get("_execution_timeline") or []
        boundary = {"stage": "missing_successor_resume_reserved", "at": marker["accepted_at"]}
        if not isinstance(history, list) or history.count(boundary) != 1:
            return False
        index = history.index(boundary)
        if history[:index] != (prior["_execution_timeline"] + [boundary])[-(index + 1):-1]:
            return False
        from services.task_store import _SEND_EVIDENCE_STAGES
        return all(isinstance(item, dict) and isinstance(item.get("stage"), str)
                   and item["stage"] not in _SEND_EVIDENCE_STAGES for item in history[index + 1:])

    def _validated_missing_successor_input(self, db, owner, request_id, request_hash, receipt, envelope, now):
        if (set(envelope) != self.SUPERSEDE_FIELDS
                or envelope.get("client_request_id") != request_id
                or any(not isinstance(envelope.get(key), str) or not envelope[key].strip()
                       or envelope[key] != envelope[key].strip() for key in self.SUPERSEDE_FIELDS)):
            raise ConversationBindingError("missing-successor envelope is invalid", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        body = self.store.load_input(receipt.get("_input_ref"))
        if (not isinstance(body, dict) or self._submission_identity(owner, body) != (request_id, request_hash)
                or any(body.get(key) != envelope[key] for key in self.SUPERSEDE_FIELDS)
                or "derived_input" in body or self.MISSING_NODE_RETRY_FIELD in body):
            raise ConversationBindingError("retained successor input changed", code="CHAT_MISSING_SUCCESSOR_INPUT_UNAVAILABLE")
        if (self._no_final_model_rejection_retry(self.store, db, owner, receipt, now)
                or receipt.get(self.MISSING_NODE_RETRY_FIELD)):
            raise ConversationBindingError("model-rejection retry has no missing-successor resend",
                                           code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        parent = receipt.get("_submission_parent_message_id")
        if not isinstance(parent, str) or not parent:
            # Old receipts can use the public parent only when there is no
            # distinct actual request parent to confuse the retry cursor.
            parent = receipt.get("parent_message_id")
            if (not isinstance(parent, str) or not parent
                    or receipt.get("request_parent_message_id") not in (None, "", parent)):
                raise ConversationBindingError("successor parent is ambiguous", code="CHAT_MISSING_SUCCESSOR_CURSOR_CHANGED")
        if body.get("parent_message_id") != parent:
            raise ConversationBindingError("retained successor parent changed", code="CHAT_MISSING_SUCCESSOR_CURSOR_CHANGED")
        marker = self._missing_successor_attempt(receipt)
        if "_missing_successor_resume" in receipt and marker is None:
            raise ConversationBindingError("missing-successor marker is invalid", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        if marker:
            return body, marker
        if not self._stopped_missing_successor(receipt):
            raise ConversationBindingError("successor is not an ended missing-node attempt", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        for claim, until in (("_claim_id", "_claim_until"), ("recovery_claim_id", "recovery_lease_until")):
            value = receipt.get(claim)
            expiry = receipt.get(until)
            if value and (type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry > now):
                raise ConversationBindingError("successor is busy", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        # An expired original-result read cannot be allowed to finish over the
        # newly reserved attempt.  Clear only a provably expired lease.
        if receipt.get("recovery_claim_id"):
            receipt.pop("recovery_claim_id", None)
            receipt.pop("recovery_claimed_at", None)
            receipt.pop("recovery_lease_until", None)
        previous = self._validate_supersede(self.store, db, owner, receipt, now)
        if previous.get("status") == "succeeded" or previous.get("_upstream_terminal"):
            raise ConversationBindingError("original predecessor recovered", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        child = TaskStore.text_successors(db, owner, request_id).fetchone()
        if child:
            raise ConversationBindingError("successor already has a child", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        return body, None

    def resume_missing_successor(self, owner, request_id, envelope):
        """Reserve one new upstream user node for a stopped missing successor.

        This is intentionally separate from ordinary same-ID submission.  The
        frozen input and Provider request ID stay unchanged; only a new private
        upstream message UUID may be sent, and it is never regenerated.
        """
        if self.admission is None:
            raise ConversationBindingError("durable admission is unavailable", code="CHAT_MISSING_SUCCESSOR_NOT_RESUMABLE")
        with self.store.transaction() as db:
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if not row:
                raise ConversationBindingError("successor not found", code="CHAT_REQUEST_NOT_FOUND")
            receipt = json.loads(row[1])
            try:
                _, marker = self._validated_missing_successor_input(
                    db, owner, request_id, row[0], receipt, envelope, self._now())
            except (OSError, ValueError, TypeError, KeyError):
                raise ConversationBindingError("retained successor input unavailable", code="CHAT_MISSING_SUCCESSOR_INPUT_UNAVAILABLE") from None
            if marker:
                return self._public(receipt)
            updated = self._reserve_missing_message(db, owner, request_id, receipt)
        self.admission.wake()
        return self._public(updated)

    def _reserve_missing_message(self, db, owner, request_id, receipt, *, guided_screen=False, question=None):
        """Keep the frozen request and its previous evidence under the same ID."""
        now = self._now()
        parent = receipt.get("_submission_parent_message_id") or receipt.get("parent_message_id")
        marker = {
            "version": 1, "attempt": 1, "state": "reserved",
            "request_message_id": str(uuid.uuid4()),
            "original_request_message_id": receipt["request_message_id"],
            "submission_parent_message_id": parent,
            "accepted_at": now,
            "prior": deepcopy(receipt),
        }
        updated = {**receipt, "status": "queued", "boot": self.boot, "updated_at": now,
                   "_submission_started": False, "_turn_reserved": False, "_executing": False,
                   "_claim_id": None, "_claim_until": None,
                   "_execution_wait_ended_at": None, "_attempt_finished_at": None,
                   "_attempt_reason": None, "recovery_no_result_reads": 0,
                   "recovery_attempt": 0, "recovery_next_at": None,
                   "recovery_error_code": None, "recovery_phase": None,
                   "recovery_retry_after_seconds": None, "recovery_reason": None,
                   "recovery_last_read_error": None,
                   "recovery_requires_new_conversation": False,
                   "_missing_successor_resume": marker}
        if "_missing_successor_resume" in receipt or question is not None:
            if not self._rejected_question_pair(receipt) or not isinstance(question, str) or not question.strip():
                raise ConversationBindingError("invalid original clarification", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
            marker["question"] = question
            updated.pop("_listing_original_read", None)
        if guided_screen:
            updated["_listing_screen_layout"] = 2
        updated["_execution_timeline"] = [*(receipt.get("_execution_timeline") or []),
                                            {"stage": "missing_successor_resume_reserved", "at": now}][-EXECUTION_TIMELINE_LIMIT:]
        self.store.write_receipt(db, "text", owner, request_id, updated)
        return updated

    @staticmethod
    def _known_unsent_terminal_empty_correction(receipt, now):
        timeline = receipt.get("_execution_timeline") or []
        claim_until = receipt.get("_claim_until")
        sent_stages = {"send_guard_passed", "send_call_started", "response_headers_received", "first_output"}
        if (not isinstance(timeline, list)
                or any(not isinstance(item, dict) for item in timeline)
                or (claim_until is not None and (type(claim_until) not in {int, float}
                                                 or not math.isfinite(claim_until)))):
            return False
        return bool(
            receipt.get("route") == "chat"
            and receipt.get("_route", "chat") == "chat"
            and receipt.get("_operation", "text") == "text"
            and receipt.get("status") == "failed"
            and receipt.get("error_code") == "CHAT_TERMINAL_EMPTY_UNVERIFIED"
            and receipt.get("upstream_outcome") == "not_sent"
            and receipt.get("_submission_started") is False
            and receipt.get("_turn_reserved") is False
            and receipt.get("_executing") is False
            and not any(item.get("stage") in sent_stages for item in timeline)
            and bool(receipt.get("_input_ref"))
            and bool(receipt.get("_terminal_empty_correction_of"))
            and (claim_until or 0) <= now
        )

    def _requeue_known_unsent(self, db, owner, request_id, current):
        updated = dict(current)
        for key in ("error_code", "upstream_outcome", "finished_at", "waiting", "_ready_at",
                    "_claim_id", "_claim_until"):
            updated.pop(key, None)
        updated.update(status="queued", boot=self.boot, updated_at=self._now(),
                       _executing=False, _turn_reserved=False, _submission_started=False)
        timeline = list(updated.get("_execution_timeline") or [])
        event = {"stage": "known_unsent_resumed", "at": self._now()}
        if current.get("_confirmed_terminal_successor"):
            event["prior_error"] = current["error_code"]
        timeline.append(event)
        updated["_execution_timeline"] = timeline[-EXECUTION_TIMELINE_LIMIT:]
        self.store.write_receipt(db, "text", owner, request_id, updated)
        return updated

    def resume_unsent_terminal_empty(self, owner: str, request_id: str):
        """Explicitly requeue one proved-unsent correction using only its saved input.

        This is never called on startup or by ordinary result reads. A fresh
        original-result GET precedes the atomic state transition; execution
        repeats that GET before any model send.
        """
        now = self._now()
        with self._db() as db:
            row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                             (owner, request_id)).fetchone()
            if not row:
                raise ConversationBindingError("request not found", code="CHAT_REQUEST_NOT_FOUND")
            request_hash, raw = row
            receipt = json.loads(raw)
            if receipt.get("_terminal_empty_correction_of") and receipt.get("status") in {
                "queued", "running", "succeeded", "unknown",
            }:
                return self._public(receipt)
            if not self._known_unsent_terminal_empty_correction(receipt, now):
                raise ConversationBindingError("correction is not known unsent", code="CHAT_UNSENT_CORRECTION_NOT_RESUMABLE")
            previous = self.store.read_receipt(db, "text", owner, receipt["_terminal_empty_correction_of"])
        if (receipt.get("_recovery_paused") is True or (previous or {}).get("_recovery_paused") is True
                or (previous or {}).get("_recovery_suppressed") is True or not self._verified_retryable_empty(previous or {})):
            raise ConversationBindingError("original terminal proof changed", code="CHAT_TERMINAL_EMPTY_UNVERIFIED")
        try:
            body = self.store.load_input(receipt["_input_ref"])
            if self._submission_identity(owner, body) != (request_id, request_hash):
                raise ValueError("original input identity changed")
        except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
            raise ConversationBindingError("original input unavailable", code="CHAT_ORIGINAL_INPUT_UNAVAILABLE") from None
        try:
            proven = self.recovery_reader(previous)
        except Exception:
            raise ConversationBindingError("original result read unavailable", code="CHAT_TERMINAL_EMPTY_READ_UNAVAILABLE") from None
        if not self._fresh_terminal_empty_continuation(previous, receipt, proven):
            raise ConversationBindingError("original terminal proof changed", code="CHAT_TERMINAL_EMPTY_UNVERIFIED")
        with self.store.transaction() as db:
            current_row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                     (owner, request_id)).fetchone()
            if not current_row or current_row[0] != request_hash:
                raise ConversationBindingError("original request changed", code="CHAT_REQUEST_CONFLICT")
            current = json.loads(current_row[1])
            if current.get("_terminal_empty_correction_of") == receipt["_terminal_empty_correction_of"] and current.get("status") in {
                "queued", "running", "succeeded", "unknown",
            }:
                return self._public(current)
            latest_previous = self.store.read_receipt(db, "text", owner, receipt["_terminal_empty_correction_of"])
            if (current_row[1] != raw
                    or not self._known_unsent_terminal_empty_correction(current, self._now())
                    or not self._fresh_terminal_empty_continuation(latest_previous, current, proven)):
                raise ConversationBindingError("original terminal proof changed", code="CHAT_TERMINAL_EMPTY_UNVERIFIED")
            updated = self._requeue_known_unsent(db, owner, request_id, current)
        if self.admission is not None:
            self.admission.wake()
        else:
            self.executor.submit(self._run, owner, request_id,
                                 {**body, "_request_message_id": updated["request_message_id"]})
        return self._public(updated)

    def _run(self, owner, request_id, body):
        if "_rejected_screen_original" in body or "_rejected_question_parent" in body:
            body = {k: v for k, v in body.items() if k not in ("_rejected_screen_original", "_rejected_question_parent")}
        # A model-rejection recovery keeps the rejected predecessor's frozen
        # root in its durable receipt, even though this one upstream attempt
        # is sent from that predecessor's verified no-final tail.
        preserve_submission_parent = False
        claim = body.get("_admission_claim")
        # Admission already committed running and its start time. Re-read
        # after input preparation to see a hold or a superseded claim.
        with (self.store.connect() if claim else self.store.transaction()) as db:
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            receipt = json.loads(row[0])
            if receipt.get("_send_hold") is True:
                return
            if claim:
                if receipt.get("_claim_id") != claim or receipt["status"] != "running":
                    return
            else:
                if receipt["status"] != "queued" or receipt["boot"] != self.boot:
                    return
                receipt = {**receipt, "status": "running", "started_at": self._now()}
                self.store.update_text_result(db, owner, request_id, receipt)
            if receipt.get("_requested_account_identity"):
                body = {**body, "_requested_account_identity": receipt["_requested_account_identity"]}
            if receipt.get("_public_session_ref"):
                # Keep the immutable submitted envelope unchanged in storage.
                # Only the execution copy receives server-owned account/cursors.
                body = {**body, **{key: receipt[key] for key in (
                    "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id",
                ) if receipt.get(key)}}
            missing_attempt = self._missing_successor_attempt(receipt)
            if missing_attempt:
                if missing_attempt["state"] not in {"reserved", "submitted"}:
                    return
                # Never rewrite the frozen body.  These are execution-only
                # pointers for the one reserved upstream attempt.
                body = {**body, "_request_message_id": missing_attempt["request_message_id"],
                        "parent_message_id": missing_attempt["submission_parent_message_id"],
                        "_missing_successor_original_receipt": missing_attempt["prior"],
                        "_missing_successor_attempt_message_id": missing_attempt["request_message_id"]}
        saved_conversation = receipt.get("conversation_id")
        first_progress = True
        def progress(cursor):
            nonlocal saved_conversation, first_progress
            initial = first_progress
            first_progress = False
            # A bound continuation echoes the exact identity and parent we
            # already read from this claim before opening the conversation.
            # The actual send still uses the ordinary durable claim fence.
            bound_fields = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                            "conversation_id", "parent_message_id")
            context = current_request.get()
            if (initial and claim and not missing_attempt and not preserve_submission_parent
                    and receipt.get("_source") == "internal:listing" and receipt.get("_listing_program")
                    and receipt.get("_advanced_session") is None
                    and not any(receipt.get(k) for k in ("_supersedes_request_id",
                        "_supersedes_no_final", "_supersedes_incomplete", "_public_session_ref"))
                    and context is not None and (context.kind, context.owner, context.request_id, context.claim)
                    == ("text", owner, request_id, claim)
                    and isinstance(cursor, dict) and set(cursor) == set(bound_fields)
                    and all(isinstance(receipt.get(k), str) and receipt[k]
                            and cursor[k] == receipt[k] for k in bound_fields)):
                return
            # The first stream event echoes the existing chat id on every
            # continuation. Do not wait for a writer to store it again.
            if (claim and not missing_attempt and receipt.get("_listing_program")
                    and saved_conversation and cursor == {"conversation_id": saved_conversation}):
                return
            if missing_attempt:
                self._update_missing_successor_cursor(owner, request_id,
                                                      missing_attempt["request_message_id"], cursor)
                cursor = {k: v for k, v in cursor.items()
                          if k not in {"request_parent_message_id", "_submission_parent_message_id"}}
            if (receipt.get("_supersedes_no_final") or receipt.get("_supersedes_incomplete")
                    or preserve_submission_parent) and not missing_attempt:
                # The immutable predecessor link keeps its submitted root;
                # request_parent_message_id records the actual fresh tool tail.
                ctx = current_request.get()
                if (claim and ctx is not None and ctx.claim == claim and ctx.request_id == request_id
                        and ctx.owner == owner and cursor.get("_submission_parent_message_id")
                        and cursor.get("request_parent_message_id")):
                    # Only this in-memory call may use its freshly verified tail.
                    # Never replace the predecessor's original submission root.
                    ctx._prepared_preserved_cursor = (
                        claim, receipt.get("request_message_id"), receipt.get("conversation_id"),
                        receipt.get("_submission_parent_message_id"), cursor["request_parent_message_id"],
                        cursor["_submission_parent_message_id"])
                cursor = {k: v for k, v in cursor.items() if k != "_submission_parent_message_id"}
            self._update(owner, request_id, **cursor)
            if "conversation_id" in cursor:
                # A new chat has no server ID at claim time. After saving the
                # stream's first ID, its sender can finish the same exact read
                # as later turns. The clock still checks the live claim and slot.
                if (not saved_conversation and claim and receipt.get("_listing_program")
                        and receipt.get("_source") == "internal:listing"
                        and isinstance(cursor["conversation_id"], str) and cursor["conversation_id"].strip()
                        and receipt.get("_account_resource") and context is not None
                        and (context.kind, context.owner, context.request_id, context.claim)
                        == ("text", owner, request_id, claim) and context._send_committed
                        and context.held_listing_conversation is None):
                    context.held_listing_conversation = (receipt["_account_resource"][:12], cursor["conversation_id"])
                saved_conversation = cursor["conversation_id"]
        if body.get("_forward"):
            from services.durable_forward import run
            return run(self, owner, request_id, body)
        try:
            if missing_attempt and "question" in missing_attempt:
                from services.listing_program import prepared_short_question
                from services.work_lifecycle import WorkLifecycleError
                from http.client import HTTPException
                try:
                    prepared = prepared_short_question(self, owner, request_id, receipt, body)
                except (ConnectionError, TimeoutError, HTTPException, sqlite3.OperationalError) as exc:
                    raise ConversationBindingError("clarification temporarily unavailable",
                                                   code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                except WorkLifecycleError as exc:
                    if exc.code != "LISTING_CALCULATOR_UNAVAILABLE":
                        raise
                    raise ConversationBindingError("clarification calculator unavailable",
                                                   code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                if not prepared:
                    raise ConversationBindingError("original clarification changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                body = prepared
            elif (missing_attempt and not receipt.get("_supersedes_request_id")
                    and missing_attempt["prior"].get("_attempt_reason") == "ORIGINAL_RESULT_NO_FINAL"):
                from services import listing_screen
                from services.listing_program import _PROGRAM, _digest, current_waiting_text
                old = missing_attempt["prior"]
                with self._db() as db:
                    db.execute("BEGIN")
                    state = self.store.runtime(db, _PROGRAM + receipt["_product_work_key"])
                    if (not listing_screen.rejected(old, self._now())
                            or not current_waiting_text(self.store, db, owner, request_id, receipt)
                            or len(state["turns"]) != 1):
                        raise ConversationBindingError("original screen changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                turn = state["turns"][0]
                step = self.store.load_input(turn["descriptor"])
                if _digest(step) != turn["descriptor_digest"]:
                    raise ConversationBindingError("screen input changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                body = {**body, **{k: old[k] for k in (
                    "provider_binding_id", "provider_account_identity", "conversation_id")},
                    "messages": listing_screen.project(body["messages"], step["prompt"], 0, len(state["procurement_turns"]),
                                                       guide=listing_screen.guided(receipt)),
                    "_rejected_screen_original": old}
            elif (receipt.get("_listing_program") and receipt.get("_product_work_key")
                  and (receipt.get("_product_work") or {}).get("step_ref", "").startswith("direct-listing.procurement.source-facts:")):
                from services.listing_screen import continuation
                body = continuation(self.store, owner, receipt, body)
            if "_gallery_recognition" in receipt:
                from services.product_work import gallery_recognition_chain
                with self._db() as db:
                    chain = gallery_recognition_chain(self.store, db, owner, receipt, self._now())
                context = current_request.get()
                if not chain or not claim or context is None or context.claim != claim:
                    raise ConversationBindingError("recognition chain changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                context.gallery_recognition_chain = chain
            if receipt.get("_advanced_session"):
                from services.advanced_session_successor import reuse_allocated_child_binding
                # Validate after the initial receipt check so a rejected
                # execution copy follows the normal durable failure path.
                body = reuse_allocated_child_binding(body, receipt)
            if receipt.get("_same_session_retry_of"):
                from services.generation_completion import retry_evidence, same_session_retry
                with self.store.connect() as db:
                    original = self.store.read_receipt(db, "text", owner, receipt["_same_session_retry_of"])
                try:
                    fresh = self.recovery_reader(original) if same_session_retry(original, receipt) else None
                    validated, error, _, _ = self._safe_recovery_result(fresh, original)
                    if validated and not error:
                        # This is a verified original read, not a late runner
                        # callback. It may finish a locally retired attempt.
                        with self.store.transaction() as db:
                            recovered = self.store.read_receipt(db, "text", owner, original["request_id"])
                            if (same_session_retry(recovered, receipt) and recovered.get("status") != "succeeded"
                                    and recovered.get("request_message_id") == original.get("request_message_id")):
                                recovered.update(validated)
                                recovered.update(status="succeeded", upstream_outcome="completed",
                                                 error_code=None, waiting=None, _turn_reserved=False)
                                self.store.write_receipt(db, "text", owner, original["request_id"], recovered)
                    saved = retry_evidence(original or {})
                    current = retry_evidence({**(original or {}), "_retry_cursor": (validated or {}).get("_retry_cursor")})
                    if not saved or not current or any(current[k] != saved[k] for k in (
                            "conversation_id", "request_message_id", "retry_parent_message_id")):
                        raise ValueError("original branch changed")
                except Exception:
                    self._update(owner, request_id, status="failed", error_code="COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED",
                                 upstream_outcome="not_sent", _turn_reserved=False, finished_at=self._now())
                    return
                body = {**body, "_failed_retry_original": original}
            if receipt.get("_retry_unsent_of"):
                # The original P remains immutable.  Re-read its receipt and
                # retained input immediately before the normal binding runner
                # can inspect B or reach an upstream send.
                with self.store.connect() as db:
                    db.execute("PRAGMA query_only=ON")
                    db.execute("BEGIN DEFERRED")
                    original_id = receipt["_retry_unsent_of"]
                    row = db.execute("SELECT request_hash,receipt FROM requests WHERE owner=? AND id=?",
                                     (owner, original_id)).fetchone()
                    try:
                        if not row or receipt.get("_retry_unsent_input_hash") != row[0]:
                            raise ValueError
                        original = json.loads(row[1])
                        retained = self.store.load_input(original["_input_ref"])
                        envelope = {key: body.get(key) for key in self.RETRY_UNSENT_FIELDS}
                        expected = self._unsent_retry_body(owner, original_id, row[0], original, retained,
                                                            envelope, request_id)
                        stored = self.store.load_input(receipt["_input_ref"])
                        # Admission supplies execution-only fields (including
                        # its claim) to the runner.  The durable input is the
                        # authoritative frozen envelope to compare here.
                        if stored != expected:
                            raise ValueError
                    except (OSError, ValueError, TypeError, KeyError, ConversationBindingError):
                        raise ConversationBindingError("unsent retry original changed",
                                                       code="CHAT_UNSENT_RETRY_ORIGINAL_CHANGED") from None
                # The runner uses this execution-only original at both its
                # initial bound-session read and the backend's pre-send read.
                # It is never added to the immutable child input.
                body = {**body, "_bound_unsent_retry_original": original,
                        "_bound_unsent_retry_completed_turns":
                            lambda original=original: self._unsent_retry_completed_turns(owner, original)}
            if missing_attempt and not receipt.get("_supersedes_request_id"):
                # A program clarification has no predecessor request to
                # supersede. Check its *own* original node both on opening
                # the bound chat and immediately before the one allowed POST.
                body = {**body, "_supersedes_request_message_id": receipt["request_message_id"]}
            if receipt.get("_supersedes_request_id"):
                # The send transaction repeats the proof. Keep just a read
                # snapshot while checking the retained inputs here.
                from services.text_account_handoff import handoff_read
                with handoff_read(self.store) as (db, check):
                    previous = self._validate_supersede(self.store, db, owner, receipt, self._now(),
                                                        read_handoff=check)
                    no_final_original = None
                    missing_node_original = None
                    native_no_final_chain = self._native_no_final_successor_source(
                        self.store, db, owner, previous, self._now(), successor_id=receipt["request_id"],
                        successor_sequence=receipt.get("_sequence"))
                    if (previous.get("_supersedes_no_final") is True
                            and self._rejected_chat_successor_source(previous, allow_no_final_successor=True)):
                        no_final_original = self.store.read_receipt(
                            db, "text", owner, previous.get("_supersedes_request_id"))
                    if self._missing_node_model_rejection_retry(self.store, db, owner, receipt, self._now()):
                        missing_node_original = self.store.read_receipt(
                            db, "text", owner, previous.get("_supersedes_request_id"))
                if (previous.get("_verified_gallery") or previous.get("_gallery_continuation")
                        or previous.get("_length_transfer")):
                    context = current_request.get()
                    if not context:
                        raise ConversationBindingError("gallery admission missing", code="CHAT_ACCOUNT_HANDOFF_INVALID")
                    context.gallery_handoff_original = previous
                if receipt.get("_advanced_session"):
                    body = {**body, "_advanced_session_original": previous}
                # A validated account handoff starts its own conversation.
                # The previous message belongs to the old conversation. Asking
                # the new account to read it would issue a GET with an empty ID.
                # Same-conversation supersession still checks the original at send.
                fresh_handoff = (receipt.get("_text_account_handoff") is not None
                                 and not body.get("conversation_id") and not body.get("parent_message_id")
                                 and body.get("client_conversation_id") != previous.get("client_conversation_id"))
                if (previous.get("conversation_id") and not fresh_handoff and not receipt.get("_advanced_session")
                        and not previous.get("_verified_gallery") and not previous.get("_gallery_continuation")):
                    # A missing-node resume must guard the current submitted
                    # successor, not its historical predecessor.
                    guard_message_id = (receipt["request_message_id"] if missing_attempt
                                        else previous["request_message_id"])
                    body = {**body, "_supersedes_request_message_id": guard_message_id}
                    if receipt.get("_confirmed_terminal_successor") and not missing_attempt:
                        # Only the stored, revalidated predecessor may select
                        # this branch. Never take it from a submitted body.
                        context = current_request.get()
                        if not context:
                            raise ConversationBindingError("confirmed terminal admission missing",
                                                           code="CHAT_CONFIRMED_TERMINAL_INVALID")
                        context.confirmed_terminal_original = previous
                if (previous.get("_supersedes_no_final") is True
                        and self._rejected_chat_successor_source(previous, allow_no_final_successor=True)):
                    actual_parent = previous.get("request_parent_message_id")
                    if not isinstance(actual_parent, str) or not actual_parent:
                        raise ConversationBindingError("model-rejection retry cursor is unavailable",
                                                       code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                    # The durable retry body remains the rejected parent's
                    # frozen input.  A no-final predecessor may have sent from
                    # a later verified tail, so use that cursor only in this
                    # execution copy after the full chain revalidation above.
                    body = {**body, "parent_message_id": actual_parent}
                    preserve_submission_parent = True
                    if not no_final_original:
                        raise ConversationBindingError("model-rejection ancestor is unavailable",
                                                       code="CHAT_SUPERSEDE_INVALID")
                    # Reuse the binding layer's no-final resend guard.  It
                    # checks R's full user/tool tail, P's absence, and C's
                    # absence both at the initial GET and the pre-send GET;
                    # this is execution-only state and never changes C's
                    # frozen retained input.
                    body.update(_missing_successor_no_final_predecessor=no_final_original,
                                _missing_successor_expected_tail=actual_parent)
                if native_no_final_chain:
                    root, rejected = native_no_final_chain["original"], native_no_final_chain["parent"]
                    body["_native_no_final_prefix"] = {
                        "root_request_message_id": root["request_message_id"],
                        "root_parent_message_id": root.get("request_parent_message_id") or root.get("_submission_parent_message_id"),
                        "rejected_request_message_id": rejected["request_message_id"],
                        "native_request_message_id": previous["request_message_id"],
                        "native_parent_message_id": previous["request_parent_message_id"],
                    }
                if missing_node_original:
                    root_user = missing_node_original.get("request_message_id")
                    if not isinstance(root_user, str) or not root_user:
                        raise ConversationBindingError("missing-node retry root is unavailable",
                                                       code="CHAT_SUPERSEDE_INVALID")
                    body["_missing_node_retry_root_request_message_id"] = root_user
                if missing_attempt and receipt.get("_supersedes_no_final"):
                    expected_tail = receipt.get("request_parent_message_id")
                    if not isinstance(expected_tail, str) or not expected_tail:
                        raise ConversationBindingError("missing-successor no-final tail is unavailable",
                                                       code="CHAT_MISSING_SUCCESSOR_CURSOR_CHANGED")
                    body.update(_missing_successor_no_final_predecessor=previous,
                                _missing_successor_expected_tail=expected_tail)
                if receipt.get("_supersedes_no_final") and not missing_attempt:
                    body["_supersedes_no_final_original"] = previous
                if receipt.get("_supersedes_incomplete") and not missing_attempt:
                    body["_supersedes_incomplete_original"] = previous
            if receipt.get("_terminal_empty_correction_of"):
                with self._db() as db:
                    previous = self.store.read_receipt(db, "text", owner, receipt["_terminal_empty_correction_of"])
                original_evidence = self._verified_retryable_empty(previous or {})
                try:
                    proven = self.recovery_reader(previous) if original_evidence else None
                except Exception:
                    # A failed exact-account read proves nothing about the
                    # original result. Keep the new turn unsent and retry its
                    # existing durable queue entry when the reader returns.
                    changes = {"error_code": "CHAT_TERMINAL_EMPTY_READ_UNAVAILABLE", "upstream_outcome": "not_sent",
                               "_turn_reserved": False, "_executing": False,
                               "waiting": {"reason": "previous_result_unverified"}}
                    if self.admission is not None:
                        changes.update(status="queued", _ready_at=self._now() + self.RECOVERY_BASE_BACKOFF_SECONDS,
                                       _claim_id=None, _claim_until=None)
                    else:
                        changes.update(status="failed", finished_at=self._now())
                    self._update(owner, request_id, **changes)
                    return
                if not self._fresh_terminal_empty_continuation(previous, receipt, proven):
                    self._update(owner, request_id, status="failed", error_code="CHAT_TERMINAL_EMPTY_UNVERIFIED",
                                 upstream_outcome="not_sent", _turn_reserved=False, finished_at=self._now())
                    return
                # Repeat the exact cursor check inside the binding lock, at
                # the final upstream send boundary (manual browser turns may
                # have advanced the original conversation since admission).
                body = {**body, "_empty_retry_original": previous, "_empty_retry_receipt": receipt}
            if receipt.get("_legacy_session_anchor"):
                with self._db() as db:
                    previous = self.store.read_receipt(db, "text", owner, receipt["_legacy_session_anchor"])
                try:
                    proven = self.recovery_reader(previous)
                except Exception:
                    proven = None
                if not proven or proven.get("status") != "succeeded":
                    changes = {"error_code": "CHAT_LEGACY_ANCHOR_UNVERIFIED", "upstream_outcome": "not_sent",
                               "_turn_reserved": False, "_executing": False}
                    if self.admission is not None:
                        changes.update(status="queued", _ready_at=self._now() + self.RECOVERY_BASE_BACKOFF_SECONDS,
                                       _claim_id=None, _claim_until=None,
                                       waiting={"reason": "previous_result_unverified"})
                    else:
                        changes.update(status="failed")
                    self._update(owner, request_id, **changes)
                    return
                if any(proven.get(key) != receipt.get(key) for key in (
                    "provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id",
                )):
                    self._update(owner, request_id, status="failed", error_code="CHAT_LEGACY_ANCHOR_CHANGED",
                                 upstream_outcome="not_sent", _turn_reserved=False)
                    return
            if body.get("_editable"):
                from services.editable_file_task_service import editable_file_task_service
                result = editable_file_task_service.run_admitted(body)
            else:
                result = self.runner(body, on_cursor=progress)
            if receipt.get("_supersedes_request_id") or missing_attempt:
                result = {**result, "upstream_outcome": "completed", "error_code": None, "waiting": None}
            missing_result_source = (result.pop("_missing_successor_result_source", "replacement")
                                     if missing_attempt else None)
            # A returned runner result is the terminal local proof for this
            # turn.  Persist that before the admission wrapper's bookkeeping:
            # callers completing the associated work in this small interval
            # must not be told that this already-saved turn is still executing.
            if missing_attempt:
                # The runner/read result belongs to the private replacement
                # node.  Its current cursor and submission root stay in the
                # marker, leaving the canonical successor's history intact.
                result.pop("request_parent_message_id", None)
                result.pop("_submission_parent_message_id", None)
                if missing_result_source in ("original", "previous") and "question" in missing_attempt:
                    # No compact POST occurred. Retain the exact submitted pair
                    # and bind the answer to the one user node we actually read.
                    inner = missing_attempt["prior"]["_missing_successor_resume"]
                    result["_missing_successor_resume"] = {
                        **inner, "state": "recovered", "recovered_at": self._now(),
                        "result_source": "replacement" if missing_result_source == "previous" else "original"}
                    result["_submission_started"] = True
                elif missing_result_source == "original" and receipt.get("_listing_program"):
                    # Reservation clears this flag for the replacement. A
                    # verified late original belongs to the earlier POST.
                    result["_submission_started"] = missing_attempt["prior"]["_submission_started"]
            context = current_request.get()
            if (claim and context is not None
                    and (context.kind, context.owner, context.request_id, context.claim)
                    == ("text", owner, request_id, claim)
                    and not missing_attempt and not body.get("_editable")
                    and receipt.get("_route", "chat") == "chat" and receipt.get("_operation", "text") == "text"
                    and not receipt.get("_forward_protocol")
                    and not result.get("upstream_unfinished") and result.get("_upstream_terminal") is not False
                    and isinstance(result.get("content"), str) and result["content"].strip()):
                # _update rechecks this claim under the same writer as the
                # saved result. End only its execution deadline so the next
                # handoff can observe idle without losing the sender identity
                # used by outcome logging and late-result guards.
                result = {**result, "_claim_until": 0}
                if (receipt.get("_source") == "internal:listing" and receipt.get("_confirmed_terminal_successor")
                        and "upstream_unfinished" not in receipt and "upstream_unfinished" not in result):
                    result["upstream_unfinished"] = False
            self._update(owner, request_id, **{**result, "status": "succeeded", "finished_at": self._now(),
                                              "_executing": False, "_turn_reserved": False})
            if missing_attempt and "_missing_successor_resume" not in result:
                self._mark_missing_successor_recovered(owner, request_id, missing_result_source)
            if context is not None and hasattr(context, "record_stage"):
                context.record_stage("artifact_saved")
        except ConversationBindingError as exc:
            cursor = {k: getattr(exc, k) for k in ("provider_binding_id", "provider_account_identity", "conversation_id", "parent_message_id") if getattr(exc, k, "")}
            if receipt.get("_advanced_session"):
                # _update validates the exception tuple atomically against the
                # current allocation; never merge an unverified cursor here.
                cursor = {}
            if missing_attempt and (exc.code == "CHAT_SUPERSEDE_ORIGINAL_FOUND" or (
                    "question" in missing_attempt and exc.code == "CHAT_SUPERSEDE_REPLACEMENT_FOUND")):
                # The original, already-submitted user node appeared during
                # the final binding-locked check.  A replacement has not been
                # sent, so consume this reservation and return to exact
                # original-ID recovery rather than labelling the historic
                # UNKNOWN as an unsent failure or queuing another dispatch.
                if "question" in missing_attempt:
                    # The short attempt was never sent. Resume the exact node
                    # seen in progress, retaining the other ID for audit.
                    inner = missing_attempt["prior"]["_missing_successor_resume"]
                    cursor["_missing_successor_resume"] = (
                        {**inner, "state": "recovered", "recovered_at": self._now(), "result_source": "original"}
                        if exc.code == "CHAT_SUPERSEDE_ORIGINAL_FOUND" else inner)
                else:
                    # Commit the marker and cursor in the same claim-checked
                    # update. A late preparer cannot consume a reissued claim.
                    cursor["_missing_successor_resume"] = {
                        **missing_attempt, "state": "recovered", "recovered_at": self._now(),
                        "result_source": "original"}
                if receipt.get("_listing_program"):
                    cursor["_submission_started"] = missing_attempt["prior"]["_submission_started"]
                self._update(owner, request_id, status="unknown",
                             error_code="CONVERSATION_OUTCOME_UNKNOWN", upstream_outcome="unknown",
                             _turn_reserved=False, _executing=False,
                             _claim_id=None, _claim_until=None, finished_at=None,
                             recovery_next_at=self._now(), **cursor)
                return
            if exc.code.startswith("CHAT_SUPERSEDE_"):
                transient = exc.code in {"CHAT_SUPERSEDE_READ_UNAVAILABLE", "CHAT_SUPERSEDE_PREDECESSOR_BUSY"}
                changes = {"error_code": exc.code, "upstream_outcome": "not_sent", "_turn_reserved": False,
                           "_executing": False, "_claim_id": None, "_claim_until": None}
                guard = safe_no_final_guard_diagnostic(getattr(exc, "no_final_guard", None))
                changes["_no_final_guard"] = guard
                if transient and self.admission is not None:
                    changes.update(status="queued", _ready_at=self._now()+self.RECOVERY_BASE_BACKOFF_SECONDS,
                                   waiting={"reason": "superseded_original_unverified"})
                else:
                    changes.update(status="failed", finished_at=self._now())
                self._update(owner, request_id, **changes)
                return
            if exc.code.startswith("CHAT_UNSENT_RETRY_"):
                self._update(owner, request_id, error_code=exc.code, upstream_outcome="not_sent",
                             status="failed", _turn_reserved=False, _executing=False,
                             _claim_id=None, _claim_until=None, finished_at=self._now())
                return
            if exc.code == "CHAT_ARCHIVE_RESTORE_UNCONFIRMED":
                changes = {"error_code": exc.code, "upstream_outcome": "not_sent", "_turn_reserved": False,
                           "_executing": False, "waiting": {"reason": "archive_restore"}}
                if self.admission is not None:
                    changes.update(status="queued", _ready_at=self._now()+self.RECOVERY_BASE_BACKOFF_SECONDS,
                                   _claim_id=None, _claim_until=None)
                else:
                    changes.update(status="failed", finished_at=self._now())
                self._update(owner, request_id, **cursor, **changes)
                return
            diagnostic = {
                key: value for key in (
                    "original_failure_phase", "original_http_status", "original_exception_category",
                    "original_upstream_request_stage",
                    "original_upstream_error_form", "original_upstream_rejected_field",
                    "original_upstream_error",
                    "original_upstream_response_ids",
                )
                if (value := getattr(exc, key, None)) is not None and value != ""
            }
            model_not_found = exc.code == "MODEL_NOT_FOUND"
            invalid_image_input = exc.code == "INVALID_IMAGE_INPUT"
            self._update(
                owner, request_id, **cursor, **diagnostic,
                sender_verified_incomplete=exc,
                classify_before_send=exc.code not in {"CONVERSATION_OUTCOME_UNKNOWN", "MODEL_NOT_FOUND"},
                status="unknown" if exc.code == "CONVERSATION_OUTCOME_UNKNOWN" else "failed",
                error_code=exc.code,
                finished_at=self._now(),
                **({
                    # The typed upstream HTTP response proves a send even if a
                    # legacy caller did not record its send boundary.
                    "_submission_started": True,
                    "upstream_outcome": "rejected",
                    "recovery_retryable": False,
                    "recovery_requires_new_conversation": False,
                    "recovery_next_at": None,
                    "waiting": None,
                    "_turn_reserved": False,
                    "_executing": False,
                } if model_not_found else {
                    "upstream_unfinished": False,
                    "recovery_retryable": False,
                    "recovery_requires_new_conversation": False,
                    "recovery_next_at": None,
                    "waiting": None,
                    "_turn_reserved": False,
                    "_executing": False,
                } if invalid_image_input else {}),
            )
        except Exception:
            self._update(owner, request_id, status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                         original_failure_phase="runner", original_exception_category="other", finished_at=self._now())


text_task_service = TextTaskService(DATA_DIR / "text_tasks.sqlite3")
