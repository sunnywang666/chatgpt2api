"""Storage helpers for the existing text and image receipts.

Both receipt types participate in the text-task SQLite transaction. Private
inputs are fsynced before acceptance and are never part of a public receipt.
This module does not select accounts, execute work, or retry upstream requests.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import fcntl
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys
import threading
import time
from time import monotonic as handoff_time
import uuid
import weakref
import zlib


def _task_caller():
    frame = sys._getframe(3)
    module = frame.f_globals.get("__name__", "")
    function = frame.f_code.co_name
    del frame
    return (module + "." + function if isinstance(module, str)
            and module.startswith(("services.", "api."))
            and all(part.isidentifier() for part in module.split("."))
            and function.isidentifier() else "other")


class LocalWriterBusy(sqlite3.OperationalError):
    """A same-process receipt writer did not get its turn within the SQLite wait budget."""


def sqlite_writer_busy(error):
    """Recognize only actual local or SQLite contention, never an I/O error."""
    if isinstance(error, LocalWriterBusy):
        return True
    code = getattr(error, "sqlite_errorcode", None)
    return (isinstance(error, sqlite3.OperationalError) and type(code) is int
            and (code & 0xff) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


def sqlite_diagnostics(error):
    """Expose only SQLite's numeric code and its matching built-in symbolic name."""
    if not isinstance(error, sqlite3.Error):
        return {}
    code = getattr(error, "sqlite_errorcode", None)
    if type(code) is not int or not 0 <= code <= 2147483647:
        return {}
    result = {"sqlite_errorcode": code}
    name = getattr(error, "sqlite_errorname", None)
    if isinstance(name, str) and name.startswith("SQLITE_") and getattr(sqlite3, name, None) == code:
        result["sqlite_errorname"] = name
    return result


def scheduling_time(value, *, missing=None):
    """Parse legacy numeric clocks. Only a truly absent time may use the caller's default."""
    if value is None:
        return missing
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def lease_may_be_live(value, now):
    """An invalid deadline cannot prove that a prior executor has finished."""
    deadline = scheduling_time(value)
    return deadline is None or deadline > now


def recovery_lease_available(receipt, now):
    """A retained read claim needs an actual expired deadline before another reader can start."""
    until = receipt.get("recovery_lease_until")
    if until is None:
        return not receipt.get("recovery_claim_id")
    return not lease_may_be_live(until, now)


def image_poll_window(receipt, now):
    """Earliest original image poll, deadline status and first-deadline exception."""
    due = scheduling_time(receipt.get("next_poll_at"), missing=0.0)
    deadline = receipt.get("active_attempt_deadline_at")
    expired = type(deadline) in (int, float) and 0 < deadline <= now
    retry = receipt.get("recovery_retry_after_seconds")
    # The first post-deadline read can bypass only a local delay, never a
    # provider's Retry-After or an unreadable schedule.
    cooldown = (str(receipt.get("recovery_error_code") or "").strip() == "RECOVERY_RATE_LIMITED"
                and type(retry) in (int, float) and retry >= 0 and due is not None and now < due)
    first = bool(expired and not receipt.get("deadline_recovery_started") and not cooldown and due is not None)
    return (0.0 if first else due), expired, first


def original_lookup_gap(receipt, kind):
    """A missing image conversation has no safe lookup. Text can scan by exact message."""
    state = receipt.get("_completion")
    if (receipt.get("_route", "chat") != "chat" or receipt.get("_forward_protocol")
            or isinstance(state, dict) and state.get("state") in {"completed", "result_ready"}
            or receipt.get("_recovery_suppressed") or receipt.get("_recovery_paused")):
        return None
    status = receipt.get("status")
    unknown = receipt.get("upstream_outcome") == "unknown"
    if kind == "image":
        saved = receipt.get("result_file_ids") or receipt.get("result_sediment_ids") or pending_image_result_ids(receipt)
        if (status != "error" or receipt.get("_attempt_finished_at") and not saved
                or not (unknown or receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                        or saved and receipt.get("error_code") == "RESULT_UNRECOVERABLE")):
            return None
    elif receipt.get("_attempt_finished_at") or not (
            status == "unknown" or status == "failed" and unknown and receipt.get("error_code") == "RESULT_UNRECOVERABLE"):
        return None
    fields = ("request_message_id", "provider_binding_id", "provider_account_identity", "client_conversation_id")
    if kind == "image":
        fields = ("conversation_id", *fields)
    return next((key for key in fields if not isinstance(receipt.get(key), str) or not receipt[key].strip()), None)


def _unreadable_recovery_clock(receipt, kind):
    completion = receipt.get("_completion")
    completing = (isinstance(completion, dict)
                  and completion.get("state") not in (None, "completed", "result_ready")
                  and completion.get("next_at") is not None)
    if completing and scheduling_time(completion["next_at"]) is None:
        return "completion.next_at"
    if receipt.get("status") not in ("unknown", "failed", "error") and not completing:
        return None
    if kind == "text" and (receipt.get("recovery_claim_id") or receipt.get("recovery_lease_until") is not None):
        if scheduling_time(receipt.get("recovery_lease_until")) is None:
            return "recovery_lease_until"
    key = "next_poll_at" if kind == "image" else "recovery_next_at"
    if receipt.get(key) is not None and scheduling_time(receipt[key]) is None:
        return key
    return None


def pending_image_result_ids(receipt):
    """Request-scoped observations that still require an authoritative settle read."""
    value = receipt.get("_pending_image_result_ids")
    if not isinstance(value, dict):
        return {}
    result = {field: list(dict.fromkeys(item.strip() for item in value.get(field, [])
              if isinstance(item, str) and item.strip())) if isinstance(value.get(field), list) else []
              for field in ("file_ids", "sediment_ids")}
    return result if any(result.values()) else {}


def incomplete_recovery_stopped(receipt):
    """Project a persisted local read stop without inventing a transport outcome."""
    ended = receipt.get("_attempt_finished_at")
    return (receipt.get("_attempt_reason") == "ORIGINAL_RESULT_INCOMPLETE"
            and type(ended) in (int, float) and math.isfinite(ended)
            and receipt.get("status") == "unknown"
            and (receipt.get("upstream_outcome") == "unknown"
                 or "upstream_outcome" not in receipt
                 and receipt.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
                 and receipt.get("_submission_started") is True))


def recovery_control(receipt, kind="text"):
    """A read pause never certifies that an already claimed operation stopped."""
    paused = receipt.get("_recovery_paused") is True
    in_flight = bool(receipt.get("recovery_claim_id") or receipt.get("_executing")
                     or receipt.get("status") == "running")
    stopped = receipt.get("_recovery_suppressed") is True
    automatic_stop = incomplete_recovery_stopped(receipt)
    version = receipt.get("_recovery_control_version", 0)
    invalid = _unreadable_recovery_clock(receipt, kind)
    missing = original_lookup_gap(receipt, kind)
    blocked = "invalid_scheduling_time" if invalid else "original_receipt_incomplete"
    return {**({"blocked_by": blocked, "field": invalid or missing,
                "action": "check_original_receipt"} if invalid or missing else {}),
            "state": "pausing" if paused and in_flight else "paused" if paused else "stopped" if stopped or automatic_stop else "active",
            "in_flight": in_flight,
            "operator_stopped": stopped,
            "version": version if type(version) is int and version >= 0 else None}


EXECUTION_TIMELINE_LIMIT = 32
_SEND_EVIDENCE_STAGES = frozenset({
    "send_guard_passed", "send_call_started", "response_headers_received", "first_output", "task_finished",
    "stream_finished", "stream_handoff", "artifact_saved", "upstream_terminal",
})



def retire_unsent_image_failure(receipt, now, *, exiting_claim=None):
    """Retire only a proven pre-send failure; keep its original receipt/claim.

    Live retirement belongs to the exiting sender. Startup reconciliation also
    requires an expired lease, explicit preparation failure and no send/output
    evidence. Neither UNKNOWN nor a mere not_submitted label is sufficient.
    """
    if receipt.get("_turn_reserved") is not True or not proven_unsent_image_failure(
            receipt, now, exiting_claim=exiting_claim):
        return False
    receipt["_turn_reserved"] = False
    return True


def _image_executor_exited(receipt, now, exiting_claim):
    claim = receipt.get("_claim_id")
    if (receipt.get("status") != "error" or receipt.get("upstream_unfinished") is not False
            or receipt.get("_executing") is not False
            or not isinstance(claim, str) or not claim.strip()
            or any(receipt.get(key) for key in ("recovery_claim_id", "_recovery_claim_id", "_send_hold",
                "_recovery_paused", "_recovery_suppressed", "_completion", "_completion_of",
                "result_file_ids", "result_sediment_ids", "_pending_image_result_ids", "_pending_image_output"))):
        return False
    if exiting_claim is not None and exiting_claim != claim:
        return False
    for key in ("_claim_until", "recovery_lease_until", "_recovery_claim_until"):
        lease = receipt.get(key)
        if key == "_claim_until" and exiting_claim == claim:
            continue
        if ((key == "_claim_until" or lease is not None)
                and (type(lease) not in {int, float} or not math.isfinite(lease) or not 0 <= lease <= now)):
            return False
    return True


def proven_unsent_image_failure(receipt, now, *, exiting_claim=None):
    """Read the durable pre-send evidence, also after its reservation was released."""
    failure = receipt.get("last_recovery_failure")
    if (receipt.get("error_code") != "RESULT_UNRECOVERABLE"
            or receipt.get("upstream_outcome") != "not_submitted"
            or receipt.get("_submission_started") is not False
            or receipt.get("upstream_submission_started") is not False
            or receipt.get("recovery_retryable") is not True
            or not isinstance(failure, dict) or failure.get("type") != "ImageGenerationError"
            # Uploading the reference precedes the image generation call. It
            # still needs the same expired claim and no-send proof as bootstrap.
            or failure.get("phase") not in {"upload_image_reference", "bootstrap", "chat_requirements", "prepare_conversation"}
            or not _image_executor_exited(receipt, now, exiting_claim)):
        return False
    return image_failure_has_no_send_evidence(receipt)


def retire_finished_image_turn(receipt, now, *, exiting_claim=None):
    """Give back only the local turn. A sent failure still needs a fresh cursor read."""
    if receipt.get("_turn_reserved") is not True:
        return False
    if retire_unsent_image_failure(receipt, now, exiting_claim=exiting_claim):
        return True
    # A terminal original read can retain the send's historical UNKNOWN. Never
    # turn that into "unsent", retire a live request, or discard a captured asset.
    failure = receipt.get("last_recovery_failure")
    if (receipt.get("_source") != "internal:listing" or not receipt.get("_product_work_key")
            or receipt.get("_route", "chat") != "chat" or receipt.get("_expected_sends", 1) != 1
            or receipt.get("_submission_started") is not True or receipt.get("upstream_submission_started") is not True
            or receipt.get("binding_status") != "bound" or receipt.get("recovery_retryable") is not False
            or not isinstance(failure, dict) or failure.get("phase") != "read_image_request"
            or not _image_executor_exited(receipt, now, exiting_claim)):
        return False
    code = receipt.get("error_code")
    if not ((code == "content_policy_violation" and failure.get("type") == "ImageContentPolicyError"
             and receipt.get("upstream_outcome") == "unknown")
            or (code in ("content_policy_violation", "NO_IMAGE_GENERATED")
                and failure.get("type") == "AuthoritativeImageTaskFailure" and receipt.get("upstream_outcome") == "failed")):
        return False
    if (any(not isinstance(receipt.get(field), str) or not receipt[field].strip() for field in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id",
            "conversation_id", "request_message_id", "parent_message_id"))
            or any(receipt.get(key) for key in ("waiting", "adopted_source_request_message_id",
                "adopted_source_image_message_id", "data"))):
        return False
    receipt["_turn_reserved"] = False
    return True


def image_failure_has_no_send_evidence(receipt):
    """Check for contradictory send/output evidence before clearing a failed image turn."""
    timeline = receipt.get("_execution_timeline", [])
    if not isinstance(timeline, list):
        return False
    # An account-bound preparation has a claim even before it reserves a
    # model turn. Missing claim evidence must never authorize a second send.
    claim = receipt.get("_claim_id")
    if (receipt.get("_turn_reserved") or receipt.get("provider_binding_id")
            or receipt.get("_account_resource") or claim is not None):
        if (not isinstance(claim, str) or not claim.strip() or receipt.get("_executing") is not False
                or not any(isinstance(item, dict) and item.get("stage") == "execution_claimed"
                           for item in timeline)):
            return False
    # Reuse the existing send-evidence guard, excluding only this terminal
    # failure's empty data and local failure observation (neither is a send).
    probe = dict(receipt)
    if probe.get("data") == []:
        probe.pop("data")
    stages = []
    for item in timeline:
        if not isinstance(item, dict):
            return False
        if (item.get("stage") == "task_finished" and item.get("task_status") in {"failed", "error"}
                and (item.get("image_count") is None or type(item["image_count"]) is int and item["image_count"] == 0)):
            continue
        stages.append(item)
    probe["_execution_timeline"] = stages
    return not _has_send_evidence(probe)


def send_hold_control(receipt):
    """Public projection of a narrow, pre-send-only operator hold."""
    version = receipt.get("_send_hold_version", 0)
    expired = receipt.get("error_code") == "WAIT_DEADLINE_EXCEEDED"
    return {
        "state": "expired" if expired else "held" if receipt.get("_send_hold") is True else "active",
        "version": version if type(version) is int and version >= 0 else None,
    }


class SendHoldConflict(Exception):
    def __init__(self, control):
        super().__init__("Send hold changed; no update was applied")
        self.control = control


class SendHoldRejected(Exception):
    def __init__(self, code, control):
        super().__init__(code)
        self.code = code
        self.control = control


class ReceiptProjection(dict):
    """Detached receipt state that loads a large result only if it is used."""

    _OMITTED = frozenset(("content", "data"))

    def __init__(self, value, omitted_types, loader):
        super().__init__(value)
        # Keep only actual omitted members.  The overwhelmingly common
        # metadata lookup now needs one cheap dict lookup, not two helper
        # predicates and a set membership check.
        self._omitted_types = {
            key: value_type for key, value_type in omitted_types.items()
            if value_type is not None
        }
        self._loader = loader
        self._hydrated = False

    def _hydrate(self):
        if self._hydrated:
            return
        full = self._loader()
        if not isinstance(full, dict):
            raise ValueError("canonical receipt is missing during projection hydration")
        # Every compact field is already a detached exact value.  Do not
        # replace it: callers can mutate nested scheduling/timeline state
        # before a later payload access or write.  Hydration contributes only
        # the two intentionally omitted result fields.
        for key in self._OMITTED:
            if key in full:
                dict.__setitem__(self, key, full[key])
            else:
                dict.pop(self, key, None)
        self._hydrated = True
        self._omitted_types.clear()

    def __contains__(self, key):
        if self._omitted_types.get(key) is not None and not dict.__contains__(self, key):
            return True
        return dict.__contains__(self, key)

    def __getitem__(self, key):
        value_type = self._omitted_types.get(key)
        if value_type == "null":
            return None
        if value_type is not None:
            self._hydrate()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        value_type = self._omitted_types.get(key)
        if value_type == "null":
            return None
        if value_type is not None:
            self._hydrate()
        return dict.get(self, key, default)

    def __setitem__(self, key, value):
        self._hydrate()
        return dict.__setitem__(self, key, value)

    def update(self, *args, **kwargs):
        self._hydrate()
        return dict.update(self, *args, **kwargs)

    def pop(self, key, *args):
        self._hydrate()
        return dict.pop(self, key, *args)

    def popitem(self):
        self._hydrate()
        return dict.popitem(self)

    def clear(self):
        self._hydrate()
        return dict.clear(self)

    def setdefault(self, key, default=None):
        self._hydrate()
        return dict.setdefault(self, key, default)

    def __delitem__(self, key):
        self._hydrate()
        return dict.__delitem__(self, key)

    def __iter__(self):
        self._hydrate()
        return dict.__iter__(self)

    def __len__(self):
        # Presence is indexed separately, so truth testing a receipt never
        # needs to pull a result body into the claim transaction.
        return dict.__len__(self) + sum(
            1 for key in self._omitted_types
            if not dict.__contains__(self, key))

    def keys(self):
        self._hydrate()
        return dict.keys(self)

    def items(self):
        self._hydrate()
        return dict.items(self)

    def values(self):
        self._hydrate()
        return dict.values(self)

    def copy(self):
        self._hydrate()
        return dict.copy(self)

    def __eq__(self, other):
        self._hydrate()
        if isinstance(other, ReceiptProjection):
            other._hydrate()
        return dict.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    def __or__(self, other):
        self._hydrate()
        return dict.__or__(self, other)

    def __ror__(self, other):
        self._hydrate()
        return dict.__ror__(self, other)

    def __ior__(self, other):
        self._hydrate()
        return dict.__ior__(self, other)

    def __repr__(self):
        self._hydrate()
        return dict.__repr__(self)


# SQLite 3.45 does not substitute an indexed JSON-subtyped function result;
# it rereads the canonical receipt to recompute json_remove.  These consumers
# decode ordinary JSON text, so index and select the explicit TEXT expression.
_CLAIM_METADATA = "CAST(json_remove(receipt,'$.content','$.data') AS TEXT)"
# Keep small scheduling keys before the large metadata in the existing
# covering index. SQLite maintains these expressions in the receipt write,
# even for legacy SQL writers. No cross-transaction occupancy cache.
# On SQLite 3.46.1, COALESCE(json_extract(...), NULL) in an OR scan
# reopens the full receipt and decodes saved images for every status check.
# The CASE expression is read from the index even on that runtime. Avoid a
# TEXT cast: a numeric lookalike must never match a real conversation ID.
_CLAIM_STATUS = "CASE WHEN 1 THEN json_extract(receipt,'$.status') END"
_CONVERSATION = "CASE WHEN 1 THEN json_extract(receipt,'$.conversation_id') END"
# Reverse references must include every owner, status, and legacy spelling.
# Keep predicates shared between the row-authorization check and its indexes.
_WORK_INPUTS = {
    'input': "json_extract(receipt,'$._input_ref')",
    '_completion': "json_extract(receipt,'$._completion.prepared_input')",
    '_retired_image_reservation': "json_extract(receipt,'$._retired_image_reservation.prepared_input')",
}
_OPEN_PRODUCT = ("name GLOB 'product_work:*' AND (json_extract(value,'$.state') IS NOT 'completed' "
                 "OR json_extract(value,'$.slot_held') IS 1 OR json_extract(value,'$.admission_control.slot_held') IS 1 "
                 "OR json_extract(value,'$.admission_control.state')='pausing')")
# Match the old SQLite LIKE prefix including legacy mixed-case row names.
_PENDING_ARCHIVE = ("lower(substr(name,1,5))='work:' AND "
                    "json_extract(value,'$.archive.status') IN ('pending','unknown','running')")
_REVIEWED_TICKET = "name GLOB 'original_procurement:*' AND json_extract(value,'$.state')='reviewed'"
_SUCCESSOR_PARENT = "CASE WHEN 1 THEN json_extract(receipt,'$._supersedes_request_id') END"
_SUCCESSOR_FALLBACK = "CASE WHEN 1 THEN json_extract(receipt,'$._codex_fallback_of') END"
_PENDING_COMPLETION = ("CASE WHEN json_type(receipt,'$._completion')='object' AND "
                       "coalesce(json_extract(receipt,'$._completion.state'),'') "
                       "NOT IN ('completed','result_ready') THEN 1 ELSE 0 END")
_UNFINISHED = "CASE WHEN json_extract(receipt,'$.upstream_unfinished')=1 THEN 1 ELSE 0 END"
_TURN_CORRECTION = ("CASE WHEN json_extract(receipt,'$.status')='succeeded' AND "
                    "(json_type(receipt,'$._same_session_retry_of') IS NOT NULL OR "
                    "json_type(receipt,'$._terminal_empty_correction_of') IS NOT NULL) THEN 1 ELSE 0 END")
_CAPACITY_TRANSFER = ("CASE WHEN json_type(receipt,'$._advanced_session')='object' OR "
                      "(json_type(receipt,'$._supersedes_incomplete')='true' AND "
                      "json_extract(receipt,'$.status')='succeeded') THEN 1 ELSE 0 END")
# An independent, unbound text send only consumes a Chat turn. Keep every
# running/possibly unresolved row, including unowned originals and numeric
# lookalikes. Never pick a retry by dropping its competing correction. Other
# releases (e.g. an unsent continuation) are rechecked in the full view if
# the conservative count cannot grant the turn.
_TURN_EVIDENCE = ("CASE WHEN json_extract(receipt,'$.status')='running' OR "
                  "(json_extract(receipt,'$.status') IN ('unknown','failed','error') AND "
                  "json_type(receipt,'$._upstream_terminal') IS NOT 'true') OR "
                  "json_type(receipt,'$._terminal_empty_correction_of') IS NOT NULL OR "
                  "json_type(receipt,'$._same_session_retry_of') IS NOT NULL OR "
                  "json_type(receipt,'$._confirmed_terminal_successor') IS NOT NULL OR "
                  "json_type(receipt,'$._completed_successor_evidence') IS NOT NULL OR "
                  "json_type(receipt,'$._advanced_session') IS NOT NULL THEN 1 ELSE 0 END")
# A saved success can still own a turn, be a retry or invalidate another
# successor. The referenced parent keys are added in recovery_text_snapshot.
_RECOVERY_TEXT = ("CASE WHEN json_extract(receipt,'$.status')='succeeded' AND "
                  "json_type(receipt,'$._turn_reserved') IS NOT 'true' AND "
                  "json_type(receipt,'$._completion') IS NULL AND "
                  "json_type(receipt,'$._same_session_retry_of') IS NULL AND "
                  "json_type(receipt,'$._terminal_empty_correction_of') IS NULL AND "
                  "json_type(receipt,'$._supersedes_request_id') IS NULL AND "
                  "json_type(receipt,'$._codex_fallback_of') IS NULL THEN 0 ELSE 1 END")
# Derive only immutable, single-row facts at receipt write time. Live parents,
# queued predecessors, owner scope and cross-session checks remain in the
# planner's transaction. SQLite maintains this projection for raw writers too.
_ADMISSION_COMMON = (
    f"{_UNFINISHED}=1 OR {_PENDING_COMPLETION}=1 OR {_TURN_EVIDENCE}=1 OR {_CAPACITY_TRANSFER}=1 "
    "OR json_extract(receipt,'$.upstream_outcome')='unknown' "
    "OR json_type(receipt,'$._scheduling')='object' "
    "OR json_type(receipt,'$._turn_reserved') NOT IN ('false','null') "
    "OR json_type(receipt,'$._executing') NOT IN ('false','null') "
    "OR json_type(receipt,'$._work_key')='text' "
    "OR json_extract(receipt,'$.recovery_claim_id') IS NOT NULL "
    "OR json_extract(receipt,'$._recovery_claim_id') IS NOT NULL "
    "OR (json_extract(receipt,'$._claim_id') IS NOT NULL AND ("
    "json_type(receipt,'$._executing') IS NOT 'false' OR json_type(receipt,'$._turn_reserved') IS NOT 'false'))")
_ADMISSION_TEXT = (f"CASE WHEN {_RECOVERY_TEXT}=1 OR {_ADMISSION_COMMON} "
                   "OR json_type(receipt,'$.continue_before_queued_image_id')='text' "
                   "OR json_type(receipt,'$._gallery_recognition') IS NOT NULL THEN 1 ELSE 0 END")
_ADMISSION_IMAGE = (f"CASE WHEN {_CLAIM_STATUS} IS NOT 'success' OR {_ADMISSION_COMMON} "
                    "OR json_type(receipt,'$._image_thread')='object' "
                    "OR json_type(receipt,'$._completion')='object' THEN 1 ELSE 0 END")
_PRODUCT_KEY = "CASE WHEN 1 THEN json_extract(receipt,'$._product_work_key') END"
_CONTENT_TYPE = "json_type(receipt,'$.content')"
_DATA_TYPE = "json_type(receipt,'$.data')"


def failed_before_send_timeline(timeline):
    """An accepted preparation can have one terminal local failure before its guarded resume."""
    if not isinstance(timeline, list) or not timeline or any(not isinstance(e, dict) for e in timeline):
        return False
    last = timeline[-1]
    if last.get("stage") == "task_finished":
        if (last.get("task_status") != "failed" or last.get("image_count") not in (None, 0)
                or not any(e.get("stage") == "execution_claimed" for e in timeline[:-1])):
            return False
        timeline = timeline[:-1]
    return all(e.get("stage") in ("accepted", "execution_claimed") for e in timeline)


def _prior_unsent_finish(kind, receipt, timeline):
    """Ignore a local failed finish only before an existing validated same-request resumption."""
    if receipt.get("_submission_started") is not False or not receipt.get("_input_ref"):
        return None
    completion = receipt.get("_completion")
    handoff = receipt.get("_text_account_handoff")
    handoff_retry = (kind == "text" and isinstance(handoff, dict)
                     and handoff.get("mode") == "unavailable_new_session"
                     and receipt.get("upstream_outcome") == "not_sent")
    allowed = set()
    # AdmissionLost releases an unsent claim as not_sent. The earlier
    # upload failure is still before the recorded same-request retry.
    resumed_upload = (kind == "image" and receipt.get("_source") == "internal:listing"
                      and isinstance(receipt.get("_retired_image_handoff"), dict))
    if ((resumed_upload or isinstance(completion, dict) and completion.get("same_request_retry") is True)
            and receipt.get("upstream_submission_started") is False
            and receipt.get("upstream_outcome") in ("not_sent", "not_submitted")):
        allowed.add("not_submitted_retry_queued")
    failure = receipt.get("_bound_successor_resume_failure")
    if (kind == "text" and isinstance(failure, dict) and receipt.get("_bound_successor_resume_count") == 1
            and receipt.get("_supersedes_request_id") and receipt.get("_supersedes_input_hash")
            and failure.get("status") == "failed" and failure.get("upstream_outcome") == "not_sent"
            and failure.get("error_code") == "CHAT_SUPERSEDE_CURSOR_CHANGED"
            and failed_before_send_timeline(failure.get("_execution_timeline"))):
        prior = failure["_execution_timeline"]
        if (timeline[:len(prior)] == prior and len(timeline) > len(prior)
                and timeline[len(prior)]["stage"] == "known_unsent_successor_resumed"):
            allowed.add("known_unsent_successor_resumed")
    if handoff_retry:
        allowed.add("known_unsent_successor_resumed")
    if kind == "text" and receipt.get("_terminal_empty_correction_of"):
        allowed.add("known_unsent_resumed")
    if not allowed:
        return None
    # A non-review handoff may be validated again after another local rejection.
    # Any actual send, output or failure after the latest resumption still fences it.
    marker = next((i for i in reversed(range(len(timeline)))
                   if timeline[i]["stage"] in allowed and scheduling_time(timeline[i].get("at")) is not None), None)
    if marker is None or not any(event["stage"] == "execution_claimed" for event in timeline[:marker]):
        return None
    for i, event in enumerate(timeline):
        if event["stage"] != "task_finished":
            continue
        # A registered listing clarification may finish locally as unknown
        # before its first POST. Only its immediately following, independently
        # verified resumption retires that observation. All send events remain.
        local_finish = (handoff_retry and receipt.get("_listing_program")
                        and isinstance(receipt.get("_product_work"), dict)
                        and receipt["_product_work"].get("step_ref") == "source-facts:clarify"
                        and event.get("task_status") == "unknown" and i < marker
                        and timeline[i + 1]["stage"] == "known_unsent_successor_resumed")
        if (i >= marker or event.get("image_count") not in (None, 0)
                or event.get("task_status") != "failed" and not local_finish
                and not (handoff_retry and "task_status" not in event)):
            return None
    return [event for event in timeline if event["stage"] != "task_finished"]


def original_send_uncertain(kind, receipt):
    """Use every durable send/result marker before treating queued or expired work as unsent.

    An image's first claim sets upstream_unfinished locally, before a model
    call. It is not itself a send. Empty image data is also a preparation
    placeholder. Any conflicting send sequence, timeline or output still wins.
    """
    timeline = receipt.get("_execution_timeline", [])
    if not isinstance(timeline, list) or any(
            not isinstance(e, dict) or not isinstance(e.get("stage"), str) for e in timeline):
        return True
    claimed = receipt.get("status") == "running" or receipt.get("_claim_id") is not None
    claim_seen = any(e["stage"] == "execution_claimed" for e in timeline)
    if (claimed and not claim_seen) or receipt.get("_upstream_terminal") is True:
        return True
    if (receipt.get("_submission_started") is not False
            and (claimed or receipt.get("_submission_started") is not None or claim_seen)):
        return True
    if (receipt.get("upstream_submission_started") is not None
            and receipt.get("upstream_submission_started") is not False):
        return True
    if any(receipt.get(key) for key in ("result_file_ids", "result_sediment_ids",
                                        "_pending_image_result_ids", "_pending_image_output",
                                        "_first_qualified_image_assets_observed_at")):
        return True
    if kind == "text" and "_missing_successor_resume" in receipt:
        from services.text_task_service import TextTaskService
        return not TextTaskService._unsent_missing_successor(receipt)
    if any(e["stage"] == "task_finished" for e in timeline):
        history = _prior_unsent_finish(kind, receipt, timeline)
        if history is not None:
            receipt = {**receipt, "_execution_timeline": history}
    return _has_send_evidence(receipt, image_preparation=kind == "image")


def has_prior_image_slot(receipt):
    # A later slot can fail before its own send. It cannot clear an earlier
    # generation's evidence, even in a legacy row missing its send timeline.
    sequence = receipt.get("_send_sequence")
    return receipt.get("_completed_slot") is not None or (
        sequence is not None and (type(sequence) is not int or sequence != 0))


def _has_send_evidence(receipt, *, image_preparation=False):
    timeline = receipt.get("_execution_timeline")
    nonzero_or_invalid = lambda value: value is not None and (type(value) is not int or value != 0)
    return bool(
        receipt.get("_submission_started") is True
        or receipt.get("_last_sent_sequence") is not None
        or has_prior_image_slot(receipt)
        or nonzero_or_invalid(receipt.get("send_count"))
        or receipt.get("upstream_submission_started") is True
        or receipt.get("upstream_outcome") not in (None, "not_sent", "not_submitted")
        or not image_preparation and receipt.get("upstream_unfinished") is True
        or receipt.get("content") is not None or receipt.get("result") is not None
        or receipt.get("data") is not None and not (image_preparation and receipt["data"] == [])
        or isinstance(timeline, list) and any(
            isinstance(item, dict) and item.get("stage") in _SEND_EVIDENCE_STAGES for item in timeline
        )
    )


def _send_hold_eligible(receipt):
    """A deliberately strict proof that this original has not crossed send."""
    timeline = receipt.get("_execution_timeline")
    return bool(
        receipt.get("_route", "chat") == "chat"
        and receipt.get("_operation", "text") == "text"
        and not receipt.get("_forward_protocol") and not receipt.get("_forward")
        and receipt.get("status") in {"queued", "not_started"}
        and isinstance(receipt.get("_input_ref"), str) and bool(receipt["_input_ref"])
        and receipt.get("_submission_started") is False
        and receipt.get("_turn_reserved") is False
        and receipt.get("_executing") is not True
        and receipt.get("_claim_id") is None and receipt.get("_claim_until") in (None, 0)
        and receipt.get("recovery_claim_id") is None and receipt.get("_recovery_claim_id") is None
        and receipt.get("recovery_lease_until") is None and receipt.get("_recovery_claim_until") is None
        and receipt.get("error_code") is None
        and isinstance(timeline, list) and all(isinstance(item, dict) for item in timeline)
        and not _has_send_evidence(receipt)
    )


class RecoveryControlConflict(Exception):
    def __init__(self, control):
        super().__init__("Recovery control changed; no update was applied")
        self.control = control


def _pack(value):
    if isinstance(value, (bytes, bytearray)):
        return ["bytes", base64.b64encode(value).decode("ascii")]
    if isinstance(value, dict):
        return ["dict", [[key, _pack(item)] for key, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return ["tuple" if isinstance(value, tuple) else "list", [_pack(item) for item in value]]
    if value is None or type(value) in (bool, int, float, str):
        return ["scalar", value]
    raise ValueError("unsupported durable input type")


def _unpack(value):
    tag, data = value
    if tag == "bytes":
        return base64.b64decode(data, validate=True)
    if tag == "dict":
        return {key: _unpack(item) for key, item in data}
    if tag in {"tuple", "list"}:
        items = [_unpack(item) for item in data]
        return tuple(items) if tag == "tuple" else items
    if tag == "scalar" and (data is None or type(data) in (bool, int, float, str)):
        return data
    raise ValueError("invalid durable input")


# Same upper bound as the listing upload, including every occurrence of
# an image. The private file can be much smaller than the original request.
LISTING_STREAM_LIMIT = 256 * 1024 * 1024
_TURN_BUFFER_LIMIT = 16 * 1024 * 1024


def _pack_listing(body):
    # Both entry points have already validated the complete envelope.
    # Retain every original label, URL and digest, sharing only identical
    # data URLs inside this file. No other request or file is needed.
    seen = {}
    media = []
    for index, image in enumerate(body["media"]):
        payload = image["data"]
        if not isinstance(payload, str):
            raise ValueError("invalid listing picture data")
        first = seen.setdefault((image["sha256"], payload), index)
        media.append(image if first == index else {**image, "data": first})
    if len(seen) == len(media):
        return _pack(body)
    return ["listing_media", _pack({**body, "media": media})]


def _picture_chars(value):
    if isinstance(value, str):
        return len(value) if value.startswith("data:image/") else 0
    if isinstance(value, dict):
        return sum(_picture_chars(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_picture_chars(item) for item in value)
    return 0


def _dump_input(handle, packed, *, ascii_only, compact, buffer_limit=None):
    options = dict(ensure_ascii=ascii_only, separators=(",", ":"), allow_nan=False)
    if compact:
        # Base64 carries only six bits per character. Huffman coding removes
        # this overhead without searching JPEGs for long repeated sequences.
        encoder = json.JSONEncoder(**options)
        compressor = zlib.compressobj(1, zlib.DEFLATED, 31, 8, zlib.Z_HUFFMAN_ONLY)
        size = 0
        for chunk in encoder.iterencode(packed):
            part = chunk.encode()
            size += len(part)
            if buffer_limit is not None and size > buffer_limit:
                return False
            if size > LISTING_STREAM_LIMIT:
                # The previous reader caps expanded gzip, but plain JSON
                # always retains its existing limits and semantics.
                handle.seek(0)
                handle.truncate()
                break
            handle.buffer.write(compressor.compress(part))
        else:
            handle.buffer.write(compressor.flush())
            return True
    json.dump(packed, handle, **options)


def _read_private_input(handle, read_json):
    # Leave the existing plain JSON path and the operator's binary JSON
    # reader intact. Check the complete gzip member before either reader
    # sees it, including length, checksum, and any trailing bytes.
    if handle.buffer.peek(2)[:2] != b"\x1f\x8b":
        return read_json(handle)
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with io.BytesIO() as plain:
        try:
            while block := handle.buffer.read(64 * 1024):
                plain.write(inflater.decompress(block, LISTING_STREAM_LIMIT + 1 - plain.tell()))
                if plain.tell() > LISTING_STREAM_LIMIT or inflater.unused_data:
                    raise ValueError("invalid compressed private input")
        except zlib.error as exc:
            raise ValueError("invalid compressed private input") from exc
        if not inflater.eof:
            raise ValueError("incomplete compressed private input")
        plain.seek(0)
        with io.TextIOWrapper(plain, encoding="utf-8") as decoded:
            return read_json(decoded)


def _unpack_input(value):
    tag, data = value
    if tag != "listing_media":
        return _unpack(value)
    # A reference can only name an earlier literal in this one file. Keep
    # each item's own URL, reference and position. The original program
    # digest and decoded picture hashes are still checked by the caller.
    body = _unpack(data)
    if (not isinstance(body, dict) or not body.get("program_id")
            or not isinstance(body.get("media"), list) or not body["media"]):
        raise ValueError("invalid listing input")
    literals = {}
    expanded = 0
    for index, item in enumerate(body["media"]):
        if not isinstance(item, dict) or not isinstance(item.get("sha256"), str):
            raise ValueError("invalid listing picture")
        payload = item.get("data")
        if type(payload) is int:
            origin = literals.get(payload)
            if origin is None or origin["sha256"] != item["sha256"]:
                raise ValueError("invalid local picture reference")
            item["data"] = origin["data"]
        elif isinstance(payload, str) and payload.startswith("data:image/"):
            literals[index] = item
        else:
            raise ValueError("invalid listing picture data")
        expanded += len(item["data"])
        if expanded > LISTING_STREAM_LIMIT:
            raise ValueError("listing pictures exceed the input limit")
    return body


class _ReceiptConnection(sqlite3.Connection):
    """Only opaque wakeups travel between a transaction and local subscribers."""
    product_keys = None
    listing_ready = False
    listing_probe_keys = None
    listing_answers = None


def _product_changed(db, kind, owner, request_id, receipt):
    if (not isinstance(db, _ReceiptConnection) or not receipt.get("_product_work_key")
            or receipt.get("status") not in ("succeeded", "success", "error", "failed", "unknown", "queued", "running")):
        return
    source = receipt.get("_scheduling_owner") or receipt.get("_source")
    if not isinstance(source, str) or not isinstance(request_id, str):
        return
    if db.product_keys is None:
        db.product_keys = {}
    account = receipt.get("provider_account_identity")
    can_continue = (receipt.get("status") in ("succeeded", "success")
                    and isinstance(account, str) and account and not receipt.get("_recovery_paused")
                    and not receipt.get("_send_hold") and receipt.get("_route") != "codex"
                    and (receipt.get("content") if kind == "text" else receipt.get("data")))
    if (source == "internal:listing" and can_continue and receipt.get("_input_ref")
            and receipt.get("_submission_started") is True and not receipt.get("_executing")
            and not receipt.get("_turn_reserved")):
        if db.listing_answers is None:
            db.listing_answers = {}
        db.listing_answers[kind, owner, request_id] = receipt["_product_work_key"]
    if source == "internal:listing" and receipt.get("_listing_program"):
        if db.in_transaction and can_continue:
            from services.listing_program import on_saved
            on_saved(db, kind, owner, request_id, receipt)
        can_continue = False
    if kind == "text" and source == "internal:listing" and can_continue and receipt.get("_listing_more"):
        if db.in_transaction:
            from services.listing_sequence import record_answer
            record_answer(db, owner, request_id, receipt)
        # This successor belongs to the pool even without any live subscribers.
        can_continue = False
    db.product_keys.setdefault((str(owner), source), {})[(kind, request_id)] = (
        receipt["_product_work_key"], account if can_continue else None)


class _LocalWriteOrder:
    def __init__(self):
        self.condition = threading.Condition()
        self.turns = []
        self.product_listeners = {}
        self.listing_signal = threading.Event()
        self.listing_result_keys = set()
        self.listing_answers = None
        # Only bridge the live response-to-next-turn gap. No reservation
        # survives a restart, a listener disconnect or an abandoned tail.
        self.turn_handoffs = {}

    def committed(self, changes):
        for caller, keys in changes.items():
            with self.condition:
                listeners = tuple(self.product_listeners.get(caller, {}).values())
                if listeners:
                    for turn, (key, account) in keys.items():
                        if turn[0] in {"archive:text", "archive:image"}:
                            self.turn_handoffs.pop(key, None)
                            continue
                        if not isinstance(key, str) or not account:
                            continue
                        held = self.turn_handoffs.get(key)
                        if held is None or held[:2] != (caller, turn):
                            self.turn_handoffs[key] = (caller, turn, account, handoff_time() + 10.0)
            for listener in listeners:
                try:
                    listener(frozenset(keys))
                except Exception:
                    # The write has committed. A failed listener can only
                    # reconnect and catch up from the authoritative receipts.
                    from utils.log import logger
                    logger.warning({"event": "product_result_subscriber_lost"})


class TaskStore:
    _creation_lock = threading.Lock()
    _write_orders = weakref.WeakValueDictionary()

    def set_recovery_paused(self, kind, owner, request_id, paused, expected_version=None):
        # Serialize with both original-result claim paths. Never touch leases,
        # outcome, retry times, original input, or conversation/slot protection.
        with self.transaction() as db:
            receipt = self.read_receipt(db, kind, owner, request_id)
            if receipt is None:
                return None
            control = recovery_control(receipt, kind)
            version = control["version"]
            if version is None or (expected_version is not None and (
                    type(expected_version) is not int or expected_version != version)):
                raise RecoveryControlConflict(control)
            if (receipt.get("_recovery_paused") is True) != paused:
                receipt["_recovery_paused"] = paused
                receipt["_recovery_control_updated_at"] = time.time()
            # Even a repeated pause is a new operator decision: a previous
            # conditional restore must not undo it. Other receipt writes do
            # not advance this control-only version.
            receipt["_recovery_control_version"] = version + 1
            self.write_receipt(db, kind, owner, request_id, receipt)
            return recovery_control(receipt, kind)

    def set_text_send_hold(self, owner, request_id, held, expected_version):
        """Atomically hold/release one exact original before its first send."""
        with self.transaction() as db:
            receipt = self.read_receipt(db, "text", owner, request_id)
            if receipt is None:
                return None
            control = send_hold_control(receipt)
            version = control["version"]
            if (version is None or type(expected_version) is not int
                    or expected_version != version):
                raise SendHoldConflict(control)
            if control["state"] == "expired":
                raise SendHoldRejected("SEND_HOLD_WAIT_DEADLINE_EXCEEDED", control)
            if not _send_hold_eligible(receipt):
                if (receipt.get("status") == "running" or receipt.get("_claim_id") is not None
                        or receipt.get("_executing") is True or receipt.get("_turn_reserved") is True):
                    code = "SEND_HOLD_IN_FLIGHT"
                elif _has_send_evidence(receipt) or receipt.get("status") in {"unknown", "succeeded"}:
                    code = "SEND_HOLD_ALREADY_SUBMITTED"
                else:
                    code = "SEND_HOLD_NOT_ELIGIBLE"
                raise SendHoldRejected(code, control)
            deadline = (receipt.get("_scheduling") or {}).get("wait_deadline")
            if deadline:
                from services.workflow_scheduling import timestamp
                if time.time() >= timestamp(deadline):
                    raise SendHoldRejected("SEND_HOLD_WAIT_DEADLINE_EXCEEDED", {**control, "state": "expired"})
            if receipt.get("_send_hold") is not held:
                receipt["_send_hold"] = held
                receipt["_send_hold_updated_at"] = time.time()
            receipt["_send_hold_version"] = version + 1
            self.write_receipt(db, "text", owner, request_id, receipt)
            return send_hold_control(receipt)

    def __init__(self, path: Path):
        self.path = Path(path)
        self.input_dir = self.path.parent / (self.path.stem + "_inputs")
        self._schema_lock = threading.Lock()
        # Text, image and admission services may open distinct handles to
        # the same database. Share only their local writer order, never a
        # SQLite connection or the lifetime of an unrelated store.
        key = (os.getpid(), self.path.resolve())
        with self._creation_lock:
            order = self._write_orders.get(key)
            if order is None:
                self._write_orders[key] = order = _LocalWriteOrder()
        self._local_order = order
        self._ready = False

    def _connect(self, *, busy_timeout_secs=30.0):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if (not isinstance(busy_timeout_secs, (int, float)) or isinstance(busy_timeout_secs, bool)
                or busy_timeout_secs <= 0):
            raise ValueError("busy timeout must be a positive number")
        # Closing *any* raw descriptor for this inode can release this process's
        # SQLite locks, even when another thread owns the active transaction.
        # Only open a new file exclusively. Serialize the short create/close
        # window across stores so no local connection can use it before close.
        with self._creation_lock:
            if not self._ready:
                try:
                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                except FileExistsError:
                    pass
                else:
                    os.close(fd)
            original = self.path.lstat()
            mode = original.st_mode
            if not stat.S_ISREG(mode):
                raise OSError("task database must be a regular file")
            if stat.S_IMODE(mode) != 0o600:
                os.chmod(self.path, 0o600, follow_symlinks=False)
        # If the private file disappears, SQLite must not create a replacement.
        db = sqlite3.connect(self.path.absolute().as_uri() + "?mode=rw", uri=True, timeout=float(busy_timeout_secs),
                             factory=_ReceiptConnection)
        try:
            if not os.path.samestat(original, self.path.lstat()):
                raise OSError("task database changed during connection")
            db.execute(f"PRAGMA busy_timeout={max(1, int(float(busy_timeout_secs) * 1000))}")
            return db
        except BaseException:
            db.close()
            raise

    def initialize(self):
        with self._schema_lock:
            if self._ready:
                return
            db = self._connect()
            try:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("CREATE TABLE IF NOT EXISTS requests (owner TEXT, id TEXT, request_hash TEXT, receipt TEXT, PRIMARY KEY(owner,id))")
                    db.execute("CREATE TABLE IF NOT EXISTS image_requests (task_key TEXT PRIMARY KEY, receipt TEXT NOT NULL)")
                    db.execute("CREATE TABLE IF NOT EXISTS task_runtime (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
                    # The send guard must find existing ProductWork owners,
                    # including terminal/paused ones. Index its exact candidate
                    # predicate so each send need not parse unrelated saved
                    # image payloads while holding SQLite's writer lock.
                    for table in ("requests", "image_requests"):
                        db.execute(
                            f"CREATE INDEX IF NOT EXISTS {table}_product_conversation "
                            f"ON {table}(json_extract(receipt,'$.conversation_id')) "
                            "WHERE json_type(receipt,'$._product_work_key') IS NOT NULL "
                            "AND json_type(receipt,'$._product_work_key') != 'null'")
                    # Successors are addressed by (owner, parent), not by
                    # status. Keep ordinary receipts out of these two indexes.
                    for suffix, field in (("parent", _SUCCESSOR_PARENT), ("fallback", _SUCCESSOR_FALLBACK)):
                        db.execute(f"CREATE INDEX IF NOT EXISTS requests_successor_{suffix} "
                                   f"ON requests(owner,{field},id) WHERE {field} IS NOT NULL")
                    # Keep completed work out of the claim path. The input check
                    # runs again inside the writer to catch new, concurrent references.
                    db.execute(f"CREATE INDEX IF NOT EXISTS task_runtime_pending_archive "
                               f"ON task_runtime(name) WHERE {_PENDING_ARCHIVE}")
                    db.execute(f"CREATE INDEX IF NOT EXISTS task_runtime_open_product "
                               f"ON task_runtime(name) WHERE {_OPEN_PRODUCT}")
                    db.execute(f"CREATE INDEX IF NOT EXISTS task_runtime_reviewed_anchor "
                               f"ON task_runtime(json_extract(value,'$.anchor_input')) WHERE {_REVIEWED_TICKET}")
                    for table in ("requests", "image_requests"):
                        for field, expr in _WORK_INPUTS.items():
                            db.execute(f"CREATE INDEX IF NOT EXISTS {table}_by_{field.lstrip('_')} "
                                       f"ON {table}({expr}) WHERE {expr} IS NOT NULL")
                    # An all-receipt covering expression index stores the
                    # scheduling projection of every canonical receipt.  Raw
                    # SQL writers stay lossless: SQLite updates this index as
                    # part of their normal canonical-receipt write, with no
                    # side table, status filter, or legacy-row backfill.
                    for table, identity in (("requests", "owner,id"), ("image_requests", "task_key")):
                        index = f"{table}_claim_receipt_projection"
                        fields = [_CLAIM_STATUS, identity, _PENDING_COMPLETION, _UNFINISHED,
                                  _CAPACITY_TRANSFER, _CONVERSATION]
                        if table == "requests":
                            fields.extend((_TURN_CORRECTION, _SUCCESSOR_PARENT, _SUCCESSOR_FALLBACK, _RECOVERY_TEXT))
                        admission = _ADMISSION_TEXT if table == "requests" else _ADMISSION_IMAGE
                        fields.extend((_TURN_EVIDENCE, admission, _PRODUCT_KEY, _CONTENT_TYPE, _DATA_TYPE, _CLAIM_METADATA))
                        definition = f"CREATE INDEX {index} ON {table}({','.join(fields)})"
                        existing = db.execute("SELECT sql FROM sqlite_master WHERE name=?", (index,)).fetchone()
                        if existing is not None and existing[0] != definition:
                            # Upgrade both legacy expressions in this existing
                            # schema transaction. Canonical rows stay untouched;
                            # rollback restores the old indexes if either fails.
                            db.execute(f"DROP INDEX {index}")
                        if existing is None or existing[0] != definition:
                            db.execute(definition)
            finally:
                db.close()
            self._ready = True

    @contextmanager
    def product_changes(self, owner, source, listener):
        """Share wakeups across services on this DB. Never share result payloads."""
        order, caller, token = self._local_order, (str(owner), source), object()
        with order.condition:
            order.product_listeners.setdefault(caller, {})[token] = listener
        try:
            yield
        finally:
            with order.condition:
                listeners = order.product_listeners[caller]
                del listeners[token]
                if not listeners:
                    del order.product_listeners[caller]
                    order.turn_handoffs = {key: value for key, value in order.turn_handoffs.items()
                                           if value[0] != caller}

    def signal_archive_complete(self, db, parent):
        # Queue a wakeup only, on the archive transaction itself. Do not
        # acquire a new chat turn for an already released product.
        if (not isinstance(db, _ReceiptConnection) or parent.get("state") != "completed"
                or not parent.get("members") or parent.get("source") != "internal:listing"):
            return
        member = parent["members"][-1]
        if db.product_keys is None:
            db.product_keys = {}
        db.product_keys.setdefault((parent["owner"], parent["source"]), {})[
            ("archive:" + member["kind"], member["request_id"])] = (parent["key"], None)
        self.retire_completed_inputs(db, parent)

    @staticmethod
    def retire_completed_inputs(db, parent):
        if (not isinstance(db, _ReceiptConnection) or parent.get("state") != "completed"
                or not parent.get("members") or parent.get("source") != "internal:listing"):
            return
        # Reuse the post-commit media worker. Its only inputs are opaque
        # receipt identities. Neither a rollback nor a failed turn queues a purge.
        if db.listing_answers is None:
            db.listing_answers = {}
        db.listing_answers["completed", parent["owner"], parent["key"], parent.get("version", 1)] = parent["key"]

    @staticmethod
    def invalidate_product_tail(db, parent):
        """Re-evaluate a prior subscription hint only after this transaction commits."""
        if (not isinstance(db, _ReceiptConnection) or not parent.get("members")
                or parent.get("source") != "internal:listing"):
            return
        tail = parent["members"][-1]
        if db.product_keys is None:
            db.product_keys = {}
        db.product_keys.setdefault((parent["owner"], parent["source"]), {})[
            (tail["kind"], tail["request_id"])] = (parent["key"], None)

    def signal_product_tail(self, db, parent):
        if not parent.get("members"):
            return
        member = parent["members"][-1]
        kind, owner, rid = member["kind"], parent["owner"], member["request_id"]
        row = self.read_receipt(db, kind, owner, rid)
        if row and row.get("_product_work_key") == parent["key"]:
            _product_changed(db, kind, owner, rid, row)

    def product_handoffs(self, parents, now):
        """Return live handoff deadlines by physical account. A new member
        already has regular continuation priority and needs no reservation."""
        order = self._local_order
        deadlines = {}
        tick = handoff_time()
        with order.condition:
            for key, (caller, turn, account, expires) in tuple(order.turn_handoffs.items()):
                parent = parents.get(key) or {}
                control = parent.get("admission_control") or {}
                tail = (parent.get("members") or [{}])[-1]
                if (parent.get("state") != "active" or control.get("state") != "active"
                        or not control.get("slot_held") or parent.get("slot_held") is not True
                        or (parent.get("owner"), parent.get("source")) != caller
                        or (tail.get("kind"), tail.get("request_id")) != turn):
                    del order.turn_handoffs[key]
                elif expires > tick:
                    deadlines.setdefault(account, []).append(now + expires - tick)
        return deadlines

    @contextmanager
    def connect(self, *, busy_timeout_secs=30.0):
        self.initialize()
        db = self._connect(busy_timeout_secs=busy_timeout_secs)
        opened = time.perf_counter()
        try:
            with db:
                yield db
        finally:
            db.close()
            # A long connection can overlap a writer's COMMIT. This elapsed
            # time includes callers' work, not necessarily time holding a lock.
            elapsed = time.perf_counter() - opened
            if elapsed >= 1.0:
                try:
                    caller = _task_caller()
                    if caller != __name__ + ".transaction":
                        from utils.log import logger
                        logger.info({"event": "task_connection_slow", "caller": caller,
                                     "total_ms": round(elapsed * 1000, 1)})
                except Exception:
                    pass
        # Exceptions (including a commit failure) never reach this point.
        if getattr(db, "listing_ready", False):
            self._local_order.listing_signal.set()
        if pending := getattr(db, "listing_probe_keys", None):
            with self._local_order.condition:
                self._local_order.listing_result_keys.update(pending)
            self._local_order.listing_signal.set()
        if changes := getattr(db, "product_keys", None):
            self._local_order.committed(changes)
        if answers := getattr(db, "listing_answers", None):
            with self._local_order.condition:
                if self._local_order.listing_answers is not None:
                    self._local_order.listing_answers.update(answers)
                    self._local_order.listing_signal.set()

    @contextmanager
    def transaction(self, *, busy_timeout_secs=30.0, writer_deadline=None, cancelled=None, writer_role="ordinary"):
        # SQLite retries a busy writer at increasing intervals. Repeated
        # planning can otherwise overtake an earlier heartbeat or result
        # between polls. Order only this database's local writers. Readers and
        # other processes still use SQLite directly. Never hold the condition
        # across a database call, and charge queue time to the original wait.
        order = self._local_order
        turn = None
        started = time.perf_counter()
        queued_at = queue_done = begin_at = began = body_done = None
        queue_depth = 0
        error_category = None
        try:
            with self.connect(busy_timeout_secs=busy_timeout_secs) as db:
                remaining = None
                with order.condition:
                    turn = (writer_role, object())
                    queued_at = time.perf_counter()
                    queue_depth = len(order.turns)
                    # Lease updates may pass only an unstarted tail of planning
                    # scans. Never pass the current writer, a result, a control
                    # change, a send guard or another renewal. Once a renewal
                    # starts, new arrivals join behind the waiting plans.
                    pos = queue_depth
                    if (writer_role == "renew" and writer_deadline is not None
                            and pos > 1 and order.turns[0][0] != "renew"):
                        while pos > 1 and order.turns[pos - 1][0] == "plan":
                            pos -= 1
                    order.turns.insert(pos, turn)
                    if writer_deadline is not None:
                        # A heartbeat has one lease budget. Preserve its queue
                        # position across short cancellation checks, but keep
                        # the short SQLite timeout for a different process.
                        while True:
                            left = writer_deadline - time.monotonic()
                            if left <= 0 or (cancelled is not None and cancelled.is_set()):
                                raise LocalWriterBusy("local task writer wait ended")
                            if order.turns[0] is turn:
                                remaining = int(min(left, busy_timeout_secs) * 1000)
                                break
                            order.condition.wait(timeout=min(left, busy_timeout_secs))
                    elif order.turns[0] is not turn:
                        deadline = time.monotonic() + busy_timeout_secs
                        if not order.condition.wait_for(lambda: order.turns[0] is turn, timeout=busy_timeout_secs):
                            raise LocalWriterBusy("local task writer wait expired")
                        remaining = max(0, int((deadline - time.monotonic()) * 1000))
                queue_done = time.perf_counter()
                if remaining is not None:
                    db.execute(f"PRAGMA busy_timeout={remaining}")
                begin_at = time.perf_counter()
                db.execute("BEGIN IMMEDIATE")
                began = time.perf_counter()
                if writer_deadline is not None and (time.monotonic() >= writer_deadline
                                                    or (cancelled is not None and cancelled.is_set())):
                    raise LocalWriterBusy("task writer wait ended")
                try:
                    yield db
                finally:
                    body_done = time.perf_counter()
        except sqlite3.Error as exc:
            if isinstance(exc, LocalWriterBusy):
                error_category = "local_writer_busy"
            elif sqlite_writer_busy(exc):
                error_category = "sqlite_busy_or_locked"
            else:
                error_category = "other"
            raise
        finally:
            finished = time.perf_counter()
            if turn is not None:
                with order.condition:
                    order.turns.remove(turn)
                    order.condition.notify_all()
            # Log only elapsed times and a static code location; never render
            # exception messages, arguments, database names or receipt data.
            if (finished - started >= 1.0 or error_category in
                    {"local_writer_busy", "sqlite_busy_or_locked"}):
                try:
                    from utils.log import logger
                    # Only inspect the caller on a slow transaction. The
                    # context manager has already released the local writer.
                    caller = _task_caller()

                    def ms(start, end):
                        return round(max(0.0, end - start) * 1000, 1) if start is not None else None
                    logger.info({
                        "event": "task_writer_slow", "caller": caller,
                        "total_ms": ms(started, finished),
                        "connect_ms": ms(started, queued_at) if queued_at is not None else None,
                        "queue_ms": ms(queued_at, queue_done or finished),
                        "begin_ms": ms(begin_at, began or finished),
                        "body_ms": ms(began, body_done) if body_done is not None else None,
                        "writer_ms": ms(began, finished),
                        "exit_ms": ms(body_done, finished),
                        "queue_depth": queue_depth, "error": error_category,
                    })
                except Exception:
                    pass  # Diagnostics must never alter transaction semantics.

    @contextmanager
    def final_receipt_write(self):
        """Resolve one local commit ambiguity without running the producer again.

        Arm only for the single-row write of validated output on a live sender.
        The ordinary writer already checked the claim and business rules. After
        an error its connection must be closed before opening a fresh transaction.
        """
        pending = None

        def remember(context, before, after, request_hash=None):
            nonlocal pending
            if (not context or not before or before.get("status") != "running"
                    or before.get("_submission_started") is not True
                    or not context.claim or context.claim != before.get("_claim_id")
                    or after.get("_claim_id") != context.claim
                    or before.get("_execution_wait_ended_at") is not None):
                return
            pending = (context.kind, context.owner, context.request_id, before, dict(after), request_hash)

        try:
            yield remember
        except sqlite3.OperationalError as exc:
            details = sqlite_diagnostics(exc)
            if not pending or details.get("sqlite_errorcode") not in (
                    sqlite3.SQLITE_IOERR, sqlite3.SQLITE_IOERR_WRITE, sqlite3.SQLITE_IOERR_FSYNC,
                    sqlite3.SQLITE_IOERR_DIR_FSYNC, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            from utils.log import logger
            kind, owner, rid, before, after, digest = pending
            logger.warning({"event": "task_result_commit_unconfirmed", "kind": kind, **details})
            # No new claim, receipt, slot, upstream send or automatic loop.
            # A committed write needs no repair. A changed row stays authoritative.
            with self.transaction(busy_timeout_secs=1.0) as db:
                current = self.read_receipt(db, kind, owner, rid)
                if kind == "text" and db.execute(
                        "SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, rid)
                ).fetchone() != (digest,):
                    raise
                if current == after:
                    # The first connection may have committed without ever
                    # delivering its wakeup. Re-announce the exact verified
                    # result after this read transaction closes. No rewrite.
                    _product_changed(db, kind, owner, rid, current)
                    return
                if current != before:
                    raise
                self.write_receipt(db, kind, owner, rid, after)

    @staticmethod
    def runtime(db, name, default=None):
        row = db.execute("SELECT value FROM task_runtime WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    @staticmethod
    def set_runtime(db, name, value):
        db.execute("INSERT INTO task_runtime VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                   (name, json.dumps(value)))

    @classmethod
    def next_sequence(cls, db):
        value = cls.runtime(db, "acceptance_sequence", 0) + 1
        cls.set_runtime(db, "acceptance_sequence", value)
        return value

    @contextmanager
    def input_directory(self, *, review=False):
        # Several writers create a file before acquiring their receipt
        # transaction. Only an original-intake review needs exclusive access
        # to this directory. It never waits for a writer holding a file.
        directory = os.open(self.input_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(directory, (fcntl.LOCK_EX | fcntl.LOCK_NB) if review else fcntl.LOCK_SH)
            yield directory
        finally:
            os.close(directory)

    def save_input(self, body, *, ensure_ascii=False, listing_media=False, listing_turn=False):
        packed = _pack_listing(body) if listing_media else _pack(body)
        compact = (listing_media or listing_turn) and _picture_chars(body) >= 256 * 1024
        return self._write_input_file(lambda handle: _dump_input(
            handle, packed, ascii_only=ensure_ascii or listing_media, compact=compact))

    def listing_turn_writer(self, body):
        """Encode in memory before joining the receipt writer queue. Publish only on insert."""
        limit = _TURN_BUFFER_LIMIT
        if 256 * 1024 <= _picture_chars(body) <= limit:
            with io.TextIOWrapper(io.BytesIO(), encoding="utf-8") as handle:
                if _dump_input(handle, _pack(body), ascii_only=False, compact=True, buffer_limit=limit):
                    data = handle.buffer.getvalue()
                    return lambda: self._write_input_file(lambda dest: dest.buffer.write(data))
        # Oversized inputs keep the original streaming path and limits.
        return lambda: self.save_input(body, listing_turn=True)

    def _write_input_file(self, write):
        if self.input_dir.is_symlink():
            raise ValueError("private input directory is not a real directory")
        self.input_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.input_dir, 0o700)
        name = uuid.uuid4().hex + ".json"
        with self.input_directory() as directory:
            fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            created = None
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    created = os.fstat(fd)
                    write(handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.fsync(directory)
            except BaseException:
                # No caller has received this private file yet. If the write
                # failed, discard only the file just created, never a replacement.
                try:
                    if created and os.path.samestat(created, os.stat(name, dir_fd=directory, follow_symlinks=False)):
                        os.unlink(name, dir_fd=directory)
                except OSError:
                    pass  # Preserve the original write error.
                raise
        return name

    def _packed_input(self, name, read_json, snapshot=None):
        if (not isinstance(name, str) or len(name) != 37 or not name.endswith(".json")
                or any(c not in "0123456789abcdef" for c in name[:-5]) or self.input_dir.is_symlink()):
            raise ValueError("invalid private input reference")
        fd = os.open(self.input_dir / name, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
                raise ValueError("private input permissions are invalid")
            packed = _read_private_input(handle, read_json)
            if snapshot is not None:
                # The live path may have been atomically repacked after the
                # open. Copy bytes from that exact descriptor for the archive.
                handle.seek(0)
                snapshot(name, handle.buffer)
            return packed

    def load_input(self, name, *, read_json=json.load, snapshot=None, verified_plan=None):
        packed = self._packed_input(name, read_json, snapshot)
        if isinstance(packed, list) and packed[:1] == ["listing_step"]:
            from services.receipt_inputs import restore_listing_step
            # Read exactly one original. A step cannot point to another
            # reference, itself, or a partially compacted chain.
            def source(ref):
                return _unpack_input(self._packed_input(ref, read_json, snapshot))

            if len(packed) != 2:
                raise ValueError("invalid listing step")
            # A backup still needs the source's actual file, even if its
            # pictures have already been verified by the current reader.
            return restore_listing_step(packed[1], source, _unpack, LISTING_STREAM_LIMIT,
                                        verified_plan=verified_plan if snapshot is None else None)
        return _unpack_input(packed)

    def create_output(self):
        # Same private directory and durability boundary as accepted inputs.
        self.input_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        name = uuid.uuid4().hex + ".bin"
        with self.output_file(name, create=True) as handle:
            handle.flush()
            os.fsync(handle.fileno())
        fd = os.open(self.input_dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return name

    @contextmanager
    def output_file(self, name, *, create=False, append=False):
        if (not isinstance(name, str) or len(name) != 36 or not name.endswith(".bin")
                or any(c not in "0123456789abcdef" for c in name[:-4]) or self.input_dir.is_symlink()):
            raise ValueError("invalid private output reference")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL if create else os.O_WRONLY | os.O_APPEND if append else os.O_RDONLY
        fd = os.open(self.input_dir / name, flags | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "ab" if append or create else "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
                raise ValueError("private output permissions are invalid")
            yield handle

    @staticmethod
    def receipts(db, *, statuses=None, include_pending_completion=False, include_upstream_unfinished=False):
        # A scheduler may prefilter candidates before decoding saved image
        # payloads. Keep full receipts and the caller's authoritative predicates;
        # public reads, lineage and admission still use the unfiltered default.
        conditions, values = [], []
        if statuses is not None:
            values = list(statuses)
            if values:
                conditions.append("json_extract(receipt,'$.status') IN (" + ",".join("?" for _ in values) + ")")
        if include_pending_completion:
            conditions.append("(json_type(receipt,'$._completion')='object' AND "
                              "coalesce(json_extract(receipt,'$._completion.state'),'') NOT IN ('completed','result_ready'))")
        if include_upstream_unfinished:
            # Legacy terminal-looking receipts can still reserve a physical
            # turn. A status prefilter must not hide their unfinished marker.
            conditions.append("json_extract(receipt,'$.upstream_unfinished')=1")
        where = " WHERE (" + " OR ".join(conditions) + ")" if conditions else " WHERE 0" if statuses is not None else ""
        for owner, request_id, raw in db.execute("SELECT owner,id,receipt FROM requests" + where, values):
            yield "text", owner, request_id, json.loads(raw)
        for key, raw in db.execute("SELECT task_key,receipt FROM image_requests" + where, values):
            receipt = json.loads(raw)
            yield "image", receipt["owner_id"], receipt["id"], receipt

    @staticmethod
    def unfinished_image_turns(db, conversations):
        # Match unfinished("image", ...) on the existing covering index. Pass
        # all candidate conversations in one parameter, even for a large pool.
        rows = db.execute(
            f"SELECT {_CLAIM_METADATA} FROM image_requests INDEXED BY image_requests_claim_receipt_projection "
            f"WHERE json_extract({_CLAIM_METADATA},'$.conversation_id') IN (SELECT value FROM json_each(?)) "
            f"AND (json_extract({_CLAIM_METADATA},'$.upstream_unfinished')=1 "
            f"OR json_extract({_CLAIM_METADATA},'$.status') IN ('queued','running'))",
            (json.dumps(sorted(conversations)),))
        for raw, in rows:
            row = json.loads(raw)
            yield "image", row["owner_id"], row["id"], row

    def claim_receipts(self, db, *, statuses=None, include_pending_completion=False,
                       include_upstream_unfinished=False, dashboard=False, include_turn_corrections=False,
                       turn_only=False):
        """Return every receipt from its covering scheduling projection.

        ``content`` and ``data`` retain their ordinary mapping behavior, but
        their canonical values are loaded only when a caller actually reads or
        mutates either field.  Other fields are exact compact copies, including
        result IDs and recovery state.
        """
        values = () if statuses is None else tuple(statuses)
        conditions = []
        if values:
            conditions.append(_CLAIM_STATUS + " IN (" + ",".join("?" for _ in values) + ")")
        if include_pending_completion:
            conditions.append(f"{_PENDING_COMPLETION}=1")
        if include_upstream_unfinished:
            conditions.append(f"{_UNFINISHED}=1")
        where = (" WHERE (" + " OR ".join(conditions) + ")" if conditions
                 else " WHERE 0" if statuses is not None else "")
        if turn_only:
            # A bound program can own the interval between materializing its
            # successor and claiming it. Keep those queued rows in the narrow
            # send guard too, using the existing covering projection.
            where += ((" AND " if where else " WHERE ") + f"({_TURN_EVIDENCE}=1 OR "
                      f"({_CLAIM_STATUS}='queued' AND instr({_CLAIM_METADATA}, '\"_listing_program\"')>0))")
        # The send guard also needs a few successful text corrections. Never
        # apply this text-only predicate to historical image metadata.
        text_where = where
        if include_turn_corrections and where:
            text_where += f" OR {_TURN_CORRECTION}=1"
        return self._projected_receipts(db, where, values, dashboard=dashboard, text_where=text_where)

    @staticmethod
    def _dashboard_rows(db, sql, values, columns):
        # sqlite3 releases the GIL at every step. With busy workers, crossing
        # that boundary once per historical request can stall both management
        # reads for longer than the API deadline. Return at most 128 rows per
        # step, without filtering out any terminal or conflicting evidence.
        # LIMIT -1 keeps SQLite from flattening the covering-index projection
        # into the aggregate and reading the underlying text/image payloads.
        query = (f"WITH src({columns}) AS ({sql} LIMIT -1) "
                 f"SELECT json_group_array(json_array({columns})) FROM src GROUP BY rid >> 7")
        for batch, in db.execute(query, values):
            yield from json.loads(batch)

    @classmethod
    def dashboard_runtime(cls, db, pattern, *, keys=None):
        sql = "SELECT rowid,name,value FROM task_runtime WHERE name LIKE ?"
        values = [pattern]
        if keys is not None:
            if not keys:
                return {}
            sql += " AND name IN (" + ",".join("?" for _ in keys) + ")"
            values.extend(keys)
        return {key: json.loads(value) for _, key, value in
                cls._dashboard_rows(db, sql, values, "rid,name,value")}

    @staticmethod
    def has_text_dependent(db, owner, original_id):
        # Even multiple conflicting children must block a withdrawal.
        links = ("_supersedes_request_id", "_retry_unsent_of", "_previous_request_id",
                 "_codex_fallback_of", "_completion_of", "_same_session_retry_of")
        refs = ",".join(f"json_extract({_CLAIM_METADATA},'$.{field}')" for field in links)
        return db.execute("SELECT 1 FROM requests INDEXED BY requests_claim_receipt_projection "
                          f"WHERE owner=? AND ? IN ({refs}) LIMIT 1", (owner, original_id)).fetchone() is not None

    @staticmethod
    def text_successors(db, owner, original_id, *, include_fallback=False, with_receipts=False, exclude_id=None):
        # SQLite may choose the owner prefix of the primary key for an OR.
        # Give both lookups a point seek and deduplicate a child with both pointers.
        fields = (_SUCCESSOR_PARENT, _SUCCESSOR_FALLBACK) if include_fallback else (_SUCCESSOR_PARENT,)
        args, lookups = [], []
        for field in fields:
            lookup = f"SELECT rowid FROM requests WHERE owner=? AND {field}=?"
            args.extend((owner, original_id))
            if exclude_id is not None:
                lookup += " AND id<>?"
                args.append(exclude_id)
            lookups.append(lookup)
        names = "id,request_hash,receipt" if with_receipts else "id"
        return db.execute(f"SELECT {names} FROM requests WHERE rowid IN ({' UNION '.join(lookups)})", args)

    @staticmethod
    def queued_image_continuations(db, owner, image_id):
        return db.execute(
            "SELECT receipt FROM requests WHERE rowid IN ("
            "SELECT rowid FROM requests INDEXED BY requests_claim_receipt_projection WHERE owner=? AND "
            f"json_extract({_CLAIM_METADATA},'$.continue_before_queued_image_id')=?)",
            (owner, image_id),
        )

    @staticmethod
    def sole_text_successor(db, owner, original_id):
        rows = TaskStore.text_successors(db, owner, original_id, include_fallback=True).fetchmany(2)
        if len(rows) == 1:
            return db.execute("SELECT id,request_hash,receipt FROM requests WHERE owner=? AND id=?",
                              (owner, rows[0][0])).fetchone()

    def successor_conflict_receipts(self, db, owner, original_id, original, external_request_ids):
        """Prefilter all conflict classes, including completed and foreign-owner rows.

        validate_successor remains authoritative. No status filter is safe:
        a completed duplicate child or registered external message still fences
        a successor. Only unrelated metadata is excluded here.
        """
        external_request_ids = tuple(external_request_ids)
        field = lambda name: f"json_extract({_CLAIM_METADATA},'$.{name}')"
        where = (f" WHERE (({{owner}}=? AND ({field('_supersedes_request_id')}=? OR "
                 f"{field('_codex_fallback_of')}=?)) OR {field('_product_work_key')}=? OR "
                 f"({field('provider_account_identity')}=? AND "
                 f"({field('conversation_id')}=? OR {field('request_message_id')} IN (" +
                 ",".join("?" for _ in external_request_ids) + "))))")
        values = (owner, original_id, original_id,
                  original['_product_work_key'], original['provider_account_identity'],
                  original['conversation_id'], *external_request_ids)
        return self._projected_receipts(db, where, values)

    @staticmethod
    def recovery_images(db):
        # Seek by status in the existing projection before touching image data.
        # Rowid keeps the original tie-break for identical polling times. Sort
        # only keys, never the potentially large canonical image payloads.
        rows = db.execute(
            "SELECT receipt FROM image_requests WHERE rowid IN ("
            "SELECT rowid FROM image_requests INDEXED BY image_requests_claim_receipt_projection "
            f"WHERE {_CLAIM_STATUS} IN ('unknown','failed','error')) ORDER BY rowid")
        for raw, in rows:
            receipt = json.loads(raw)
            yield "image", receipt["owner_id"], receipt["id"], receipt

    @classmethod
    def admission_products(cls, db):
        """Retain controls and every open parent, even with no runnable member."""
        # A formerly completed parent can still own a place or have a pending
        # pause. Neither condition can be inferred from the queue alone.
        sql = f"SELECT rowid,name,value FROM task_runtime WHERE {_OPEN_PRODUCT}"
        return {key: json.loads(value) for _, key, value in
                cls._dashboard_rows(db, sql, (), "rid,name,value")}

    def admission_receipts(self, db, parents, *, sessions=()):
        """Current work and its evidence, in the same writer and row order as claim_receipts.

        Only completed, independent answers can be left behind. A saved answer
        may still be the cursor for a queued request, own a turn, contradict a
        successor or fence a whole-product decision. Keep those relationships
        across owners and both kinds. Never use this view for customer history.
        """
        values = []
        meta = _CLAIM_METADATA
        # These expressions already have covering indexes. Do not read the
        # original input or image to test a status, parent or handoff.
        # A verified unsent preparation may be reassigned only if no other
        # work, including another owner's saved answer, uses its client session.
        # Keep *all* siblings when a turn can run, be recovered, hand off
        # quota or release a place. A completed step can give a continuation
        # priority even if it isn't the direct predecessor. Pausing and legacy
        # products retain their complete view, including unregistered members.
        # Only passive listing history can use the narrower evidence below.
        if parents:
            parents = {key for key, parent in parents.items()
                       if (parent.get("source") != "internal:listing"
                           or not isinstance(parent.get("admission_control"), dict)
                           or parent["admission_control"].get("state") not in ("active", "paused"))}
            # Keep the status lookup below the recovery predicate. Combining
            # both with OR lets SQLite seek by status but reopen raw receipts
            # for every matching row, even when metadata is in the index.
            live = "'queued','not_started','running'"
            recoverable = (f"WHERE state IN ({live}) OR json_type(info,'$._submission_started')='false' "
                           "OR json_extract(info,'$.error_code')='MODEL_NOT_FOUND'")
            for table, states, check in (("requests", live + ",'unknown','failed'", recoverable),
                                         ("image_requests", live, "")):
                sql = (f"WITH scope(state,info) AS (SELECT {_CLAIM_STATUS},{meta} FROM {table} "
                       f"INDEXED BY {table}_claim_receipt_projection WHERE {_CLAIM_STATUS} IN ({states}) LIMIT -1) "
                       f"SELECT json_group_array(json_extract(info,'$._product_work_key')) FROM scope {check}")
                parents.update(key for key in json.loads(db.execute(sql).fetchone()[0]) if isinstance(key, str))
        common = ""
        for field, selected in ((_PRODUCT_KEY, parents), (f"json_extract({meta},'$.client_conversation_id')", sessions)):
            if selected:
                common += f"OR {field} IN (SELECT value FROM json_each(?)) "
                values.append(json.dumps(list(selected)))
        # Original public and completion references are exact owner/id pairs.
        # Include predecessors even when they finished after the discovery read.
        text = (f" WHERE {_ADMISSION_TEXT}=1 {common}"
                f"OR (owner,id) IN (SELECT owner,{_SUCCESSOR_PARENT} FROM requests "
                f"INDEXED BY requests_successor_parent WHERE {_SUCCESSOR_PARENT} IS NOT NULL) ")
        for field in ("_previous_request_id", "_completion_of"):
            text += (f"OR (owner,id) IN (SELECT owner,json_extract({meta},'$.{field}') FROM requests "
                     f"INDEXED BY requests_claim_receipt_projection WHERE {_CLAIM_STATUS}='queued') ")
        image = f" WHERE {_ADMISSION_IMAGE}=1 {common}"
        for field in ("_completion_of", "_image_thread.previous_task_id", "_image_thread.edit_source_task_id"):
            image += (f"OR task_key IN (SELECT json_extract({meta},'$.owner_id')||':'||"
                      f"json_extract({meta},'$.{field}') FROM image_requests "
                      f"INDEXED BY image_requests_claim_receipt_projection WHERE {_CLAIM_STATUS}='queued') ")
        return self._projected_receipts(db, image, values, dashboard=True, text_where=text)

    def recovery_text_snapshot(self, db):
        """Keep every possible lineage conflict, without scanning saved answers.

        Only a compact successor's parent needs its canonical input hash. Fetch
        those keys together using the owner/id primary key in this read snapshot.
        Never infer a missing hash from a receipt.
        """
        where = (f" WHERE {_RECOVERY_TEXT}=1 OR (owner,id) IN "
                 f"(SELECT owner,{_SUCCESSOR_PARENT} FROM requests INDEXED BY requests_successor_parent "
                 f"WHERE {_SUCCESSOR_PARENT} IS NOT NULL)")
        rows = self._projected_receipts(db, where, (), text_only=True, dashboard=True)
        parents = {(owner, parent) for _, owner, _, row in rows
                   if row.get("_supersedes_incomplete") is True
                   and isinstance(parent := row.get("_supersedes_request_id"), str) and parent}
        hashes = {}
        if parents:
            hashes = {(owner, rid): digest for owner, rid, digest in db.execute(
                "SELECT r.owner,r.id,r.request_hash FROM json_each(?) AS link CROSS JOIN requests AS r "
                "WHERE r.owner=json_extract(link.value,'$[0]') AND r.id=json_extract(link.value,'$[1]')",
                (json.dumps(list(parents)),))}
        return rows, hashes

    @staticmethod
    def _receipt_batches(db, sql, values, identity):
        """Read identity and its compact receipt together, without encoding JSON twice."""
        # Only meta is already JSON (the covering json_remove expression).
        # Escape all scalar fields, including user-provided keys, in json_array.
        # LIMIT -1 keeps the indexed projection below the aggregate. Grouping
        # by 512 rowids bounds each step while reducing GIL handoffs on a busy
        # writer. Each header travels with its body, regardless of index order.
        query = (f"WITH src(rid,{identity},meta,ct,dt) AS ({sql} LIMIT -1) "
                 f"SELECT '[' || group_concat('[' || json_array(rid,{identity},ct,dt) || ',' "
                 "|| coalesce(meta,'null') || ']') || ']' FROM src GROUP BY rid >> 9")
        for batch, in db.execute(query, values):
            for header, receipt in json.loads(batch):
                if not isinstance(receipt, dict):
                    raise ValueError("invalid scheduling receipt")
                yield (*header[:-2], receipt, *header[-2:])

    def _projected_receipts(self, db, where, values, *, dashboard=False, text_only=False, text_where=None):
        # Large claim indexes are scanned repeatedly by short-lived connections.
        # Let SQLite share clean pages for these reads, without changing its
        # journal, sync mode or write path. Builds without mmap ignore the hint.
        if isinstance(db, _ReceiptConnection) and not getattr(db, "_projection_reads", False):
            db.execute("PRAGMA mmap_size=268435456")
            db._projection_reads = True
        rows = []

        def load_canonical(kind, owner, request_id):
            # Claim-time access stays on the current transaction.  A caller
            # may also keep a detached projection after its read connection
            # closes; reopen only in that case, never while the writer is live.
            try:
                return self.read_receipt(db, kind, owner, request_id)
            except sqlite3.ProgrammingError:
                with self.connect() as read_db:
                    return self.read_receipt(read_db, kind, owner, request_id)

        def projected(kind, owner, request_id, compact_receipt, content, data):
            if content in (None, "null") and data in (None, "null"):
                if content == "null":
                    compact_receipt["content"] = None
                if data == "null":
                    compact_receipt["data"] = None
                return kind, owner, request_id, compact_receipt
            return (kind, owner, request_id, ReceiptProjection(
                compact_receipt, {"content": content, "data": data},
                lambda kind=kind, owner=owner, request_id=request_id:
                load_canonical(kind, owner, request_id)))

        # The former table scans were rowid ordered.  Asking SQLite to restore
        # that order after an expression-index read makes it sort large compact
        # JSON values.  Read rowid from the covering index and restore the same
        # order in Python using only small scalar references.
        text_sql = (f"SELECT rowid,owner,id,{_CLAIM_METADATA},{_CONTENT_TYPE},{_DATA_TYPE}" +
                    " FROM requests INDEXED BY requests_claim_receipt_projection" +
                    (text_where if text_where is not None else where).format(owner="owner"))
        text_rows = list(self._receipt_batches(db, text_sql, values, "owner,id")
                         if dashboard else db.execute(text_sql, values))
        text_rows.sort(key=lambda row: row[0])
        for _rowid, owner, request_id, raw, content, data in text_rows:
            rows.append(projected("text", owner, request_id, raw if dashboard else json.loads(raw), content, data))
        del text_rows
        if text_only:
            return rows
        image_sql = (f"SELECT rowid,task_key,{_CLAIM_METADATA},{_CONTENT_TYPE},{_DATA_TYPE}" +
                     " FROM image_requests INDEXED BY image_requests_claim_receipt_projection" +
                     where.format(owner=f"json_extract({_CLAIM_METADATA},'$.owner_id')"))
        image_rows = list(self._receipt_batches(db, image_sql, values, "task_key")
                          if dashboard else db.execute(image_sql, values))
        image_rows.sort(key=lambda row: row[0])
        for _rowid, _task_key, raw, content, data in image_rows:
            compact_receipt = raw if dashboard else json.loads(raw)
            rows.append(projected("image", compact_receipt["owner_id"], compact_receipt["id"], compact_receipt, content, data))
        return rows

    def send_guard_receipts(self, db, statuses, *, turn_only=False):
        """Keep the old active order, then append corrections absent from it."""
        rows = self.claim_receipts(db, statuses=statuses, dashboard=True, include_pending_completion=True,
                                   include_upstream_unfinished=True, include_turn_corrections=True,
                                   turn_only=turn_only)
        active, corrections = [], []
        for record in rows:
            kind, _, _, row = record
            if kind == "text" and row.get("status") == "succeeded" and "succeeded" not in statuses:
                completion = row.get("_completion")
                pending = (isinstance(completion, dict)
                           and completion.get("state") not in ("completed", "result_ready"))
                if not pending and row.get("upstream_unfinished") != 1:
                    corrections.append(record)
                    continue
            active.append(record)
        return active, corrections

    def capacity_transfer_candidates(self, db):
        # The send guard's occupancy rows omit successful children. Find
        # possible transfers on both indexes, never from their status alone.
        where = f" WHERE {_CAPACITY_TRANSFER}=1"
        return self._projected_receipts(db, where, ())

    @staticmethod
    def text_successor_links(db, *, keys=None):
        # Same owner/parent predicates as the single-chain proof, including
        # terminal, wrong-conversation and fallback children. One row matching
        # both sides of the OR still counts only once.
        links = {}
        parent, fallback = _SUCCESSOR_PARENT, _SUCCESSOR_FALLBACK
        if keys is not None:
            keys = {(owner, rid) for owner, rid in keys if isinstance(owner, str) and isinstance(rid, str)}
            if not keys:
                return links
            # Each exact original uses the existing partial index. Do not load
            # successors for unrelated products or filter any child's status.
            values = (json.dumps(sorted(keys)),)
            for field, index in ((parent, "requests_successor_parent"),
                                 (fallback, "requests_successor_fallback")):
                sql = (f"SELECT json_extract(k.value,'$[0]'),json_extract(k.value,'$[1]'),r.id "
                       f"FROM json_each(?) AS k CROSS JOIN requests AS r INDEXED BY {index} "
                       f"WHERE r.owner=json_extract(k.value,'$[0]') AND {field}=json_extract(k.value,'$[1]')")
                for owner, source, rid in db.execute(sql, values):
                    links.setdefault((owner, source), set()).add(rid)
            return links
        for owner, rid, primary, alternate in db.execute(
                f"SELECT owner,id,{parent},{fallback} FROM requests INDEXED BY requests_claim_receipt_projection "
                f"WHERE {parent} IS NOT NULL OR {fallback} IS NOT NULL"):
            for source in (primary, alternate):
                if isinstance(source, str):
                    links.setdefault((owner, source), set()).add(rid)
        return links

    def conversation_receipts(self, db, receipts):
        """All owners and statuses in the named conversations. Compare identity in Python."""
        conversations = set()
        for receipt in receipts:
            value = receipt.get("conversation_id")
            if not value:
                continue
            if not isinstance(value, str) or "\x00" in value:
                return self.claim_receipts(db)
            conversations.add(value)
        if not conversations:
            return []
        where = f" WHERE {_CONVERSATION} IN (SELECT value FROM json_each(?))"
        return self._projected_receipts(db, where, (json.dumps(sorted(conversations)),))

    def work_binding_candidates(self, db, conversation, *, product):
        """Keep all owners, statuses and both kinds. Identity matching stays in Python."""
        if not isinstance(conversation, str) or "\x00" in conversation:
            return self.claim_receipts(db)
        if product:
            return self.product_work_conversation_receipts(db, {"conversation_id": conversation})
        # Legacy work has no product index. Filter the existing covering
        # projection instead of decoding every saved answer and image.
        where = f" WHERE json_extract({_CLAIM_METADATA},'$.conversation_id')=?"
        return self._projected_receipts(db, where, (conversation,))

    @staticmethod
    def product_work_conversation_receipts(db, receipt):
        """Yield only ProductWork candidates that can share ``receipt``'s conversation.

        The caller remains responsible for the authoritative
        ``_same_conversation`` check.  SQL deliberately keeps malformed
        identity values as candidates, so its prefilter cannot turn an
        identity/binding edge case into a missed ProductWork fence.
        """
        conversation = receipt.get("conversation_id")
        if not conversation:
            return
        conditions = [
            "json_type(receipt,'$._product_work_key') IS NOT NULL",
            "json_type(receipt,'$._product_work_key') != 'null'",
            "json_extract(receipt,'$.conversation_id')=?",
        ]
        values = [conversation]
        identity = receipt.get("provider_account_identity")
        binding = receipt.get("provider_binding_id")
        if isinstance(identity, str) and identity:
            identity_filter = ["json_extract(receipt,'$.provider_account_identity')=?",
                               "json_type(receipt,'$.provider_account_identity') IS NOT 'text'"]
            identity_values = [identity]
            if isinstance(binding, str) and binding:
                identity_filter.append("(json_extract(receipt,'$.provider_account_identity')='' "
                                       "AND json_extract(receipt,'$.provider_binding_id')=?)")
                identity_values.append(binding)
            conditions.append("(" + " OR ".join(identity_filter) + ")")
            values.extend(identity_values)
        elif not identity and isinstance(binding, str) and binding:
            # With no usable identity on this receipt, _same_conversation
            # falls back to the exact binding even if the candidate has one.
            conditions.append("json_extract(receipt,'$.provider_binding_id')=?")
            values.append(binding)
        where = " WHERE " + " AND ".join(conditions)
        for owner, request_id, raw in db.execute("SELECT owner,id,receipt FROM requests" + where, values):
            yield "text", owner, request_id, json.loads(raw)
        for _key, raw in db.execute("SELECT task_key,receipt FROM image_requests" + where, values):
            candidate = json.loads(raw)
            yield "image", candidate["owner_id"], candidate["id"], candidate

    @staticmethod
    def read_receipt(db, kind, owner, request_id):
        if kind == "text":
            row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
        elif kind == "image":
            row = db.execute("SELECT receipt FROM image_requests WHERE task_key=?", (owner + ":" + request_id,)).fetchone()
        else:
            raise ValueError("unsupported receipt kind")
        return json.loads(row[0]) if row else None

    @staticmethod
    def insert_text_request(db, owner, request_id, request_hash, receipt):
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, request_id, request_hash, json.dumps(receipt)))
        _product_changed(db, "text", owner, request_id, receipt)

    @staticmethod
    def update_text_result(db, owner, request_id, receipt, *, expected=None):
        # Preserve the exact legacy serialization and the recovery CAS.
        if expected is None:
            cursor = db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?",
                                (json.dumps(receipt), owner, request_id))
        else:
            cursor = db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=? AND receipt=?",
                                (json.dumps(receipt), owner, request_id, expected))
        if cursor.rowcount:
            _product_changed(db, "text", owner, request_id, receipt)

    def update_waiting(self, db, changes):
        """Only queued identities selected by this same writer, in scheduler order."""
        for offset in range(0, len(changes), 64):
            page = changes[offset:offset + 64]
            if len({(k, o, rid) for k, o, rid, _ in page}) != len(page):
                # Preserve sequential updates if a caller repeats a target.
                for kind, owner, rid, waiting in page:
                    row = self.read_receipt(db, kind, owner, rid)
                    row["waiting"] = waiting
                    self.write_receipt(db, kind, owner, rid, row)
                continue
            saved = {}
            for kind, table, match in (
                ("text", "requests", "r.owner=w.who AND r.id=w.rid"),
                ("image", "image_requests", "r.task_key=w.who||':'||w.rid"),
            ):
                keys = [(o, rid) for k, o, rid, _ in page if k == kind]
                if not keys:
                    continue
                # Cap the raw input per page at 4 MiB. Read an unusually large
                # receipt individually rather than aggregating its whole body.
                values = ",".join("(?,?)" for _ in keys)
                raw, = db.execute(
                    f"WITH w(who,rid) AS (VALUES {values}) "
                    "SELECT json_group_array(json_array(w.who,w.rid,"
                    "CASE WHEN length(CAST(r.receipt AS BLOB))<=65536 THEN r.receipt END)) "
                    f"FROM w CROSS JOIN {table} r WHERE {match}",
                    [v for key in keys for v in key]).fetchone()
                originals = {(o, rid): body for o, rid, body in json.loads(raw)}
                args = []
                for k, owner, rid, waiting in page:
                    if k != kind:
                        continue
                    body = originals[owner, rid]
                    if body is None:
                        continue
                    row = json.loads(body)
                    row["waiting"] = waiting
                    args.extend((owner, rid, json.dumps(row, ensure_ascii=False, separators=(",", ":"))))
                    saved[k, owner, rid] = row
                if args:
                    values = ",".join("(?,?,?)" for _ in range(len(args) // 3))
                    db.execute(f"WITH w(who,rid,body) AS (VALUES {values}) "
                               f"UPDATE {table} AS r SET receipt=w.body FROM w WHERE {match}", args)
            for kind, owner, rid, waiting in page:
                if (kind, owner, rid) in saved:
                    _product_changed(db, kind, owner, rid, saved[kind, owner, rid])
                else:
                    row = self.read_receipt(db, kind, owner, rid)
                    row["waiting"] = waiting
                    self.write_receipt(db, kind, owner, rid, row)

    @staticmethod
    def write_receipt(db, kind, owner, request_id, receipt, *, lease_only=False):
        if isinstance(receipt, ReceiptProjection):
            receipt._hydrate()
        raw = json.dumps(receipt, ensure_ascii=False, separators=(",", ":"))
        if kind == "text":
            if not db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?", (raw, owner, request_id)).rowcount:
                return
        elif kind == "image":
            db.execute("INSERT INTO image_requests VALUES(?,?) ON CONFLICT(task_key) DO UPDATE SET receipt=excluded.receipt",
                       (owner + ":" + request_id, raw))
        else:
            raise ValueError("unsupported receipt kind")
        if not lease_only:
            _product_changed(db, kind, owner, request_id, receipt)
