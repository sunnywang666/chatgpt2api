"""Work completion in the existing receipt database, distinct from one model turn.

The work row holds a workflow slot and a recoverable archive/restore intent.
It never generates, owns credentials, or replaces an original receipt.
"""
from __future__ import annotations

from services.request_context import ARCHIVE_OPERATION_BUDGET_SECONDS, operation_budget
from services.task_store import _PENDING_ARCHIVE, scheduling_time

import hashlib
import json
import re
import threading
import time
import uuid
from contextlib import nullcontext


class WorkLifecycleError(ValueError):
    def __init__(self, code, status=409):
        super().__init__(code)
        self.code, self.status = code, status


def _reference(kind, owner, receipt):
    if kind == "image" and receipt.get("_image_thread"):
        return str(receipt["_image_thread"]["id"])
    return str(receipt.get("_public_session_ref") or receipt.get("client_conversation_id")
               or receipt.get("request_id") or receipt.get("id") or "")


def _same_conversation(left, right):
    if not left.get("conversation_id") or left.get("conversation_id") != right.get("conversation_id"):
        return False
    if left.get("provider_account_identity") and right.get("provider_account_identity"):
        return left["provider_account_identity"] == right["provider_account_identity"]
    return bool(left.get("provider_binding_id") and left.get("provider_binding_id") == right.get("provider_binding_id"))


def work_key(kind, owner, receipt):
    if receipt.get("_work_key"):
        return receipt["_work_key"]
    ref = _reference(kind, owner, receipt)
    if not ref:
        return None
    # The stable caller scopes workflow capacity, while receipt ownership still
    # scopes application session references. Only a proven predecessor inherits
    # a work row; equal client strings across keys do not grant result access.
    binding = receipt.get("provider_binding_id")
    conversation = receipt.get("conversation_id")
    account = receipt.get("provider_account_identity") or binding
    canonical = ("upstream", account, conversation) if account and conversation else ("client", owner, ref)
    source = receipt.get("_scheduling_owner") or receipt.get("_source") or "key:" + owner
    raw = json.dumps([kind, source, canonical], separators=(",", ":"))
    return "work:" + hashlib.sha256(raw.encode()).hexdigest()


def read_work(store, db, kind, owner, receipt):
    key = work_key(kind, owner, receipt)
    return store.runtime(db, key) if key else None


def save_work(store, db, work):
    store.set_runtime(db, work["key"], work)


def ensure_work(store, db, kind, owner, request_id, receipt, *, source=None, scheduling=None):
    public = bool(receipt.get("_public_session_ref") or receipt.get("_image_thread"))
    scheduling = scheduling if scheduling is not None else receipt.get("_scheduling")
    previous_id = receipt.get("_previous_request_id") or (receipt.get("_image_thread") or {}).get("previous_task_id")
    if previous_id:
        previous = store.read_receipt(db, kind, owner, previous_id)
        if previous and previous.get("_work_key"):
            receipt["_work_key"] = previous["_work_key"]
    if (receipt.get("provider_binding_id") or receipt.get("provider_account_identity")) and receipt.get("conversation_id"):
        candidates = store.work_binding_candidates(db, receipt["conversation_id"], product=False)
        known = {r["_work_key"] for _, _, _, r in candidates
                 if r.get("_work_key") and _same_conversation(r, receipt)}
        if len(known) > 1:
            raise WorkLifecycleError("WORK_BINDING_CONFLICT")
        if known:
            canonical = known.pop()
            if receipt.get("_work_key") not in {None, canonical}:
                raise WorkLifecycleError("WORK_BINDING_CONFLICT")
            receipt["_work_key"] = canonical
    key = work_key(kind, owner, receipt)
    row = store.runtime(db, key)
    if not row and not public and not scheduling and not receipt.get("_work_key"):
        return None
    if row:
        if row["owner"] != owner or row["kind"] != kind:
            raise WorkLifecycleError("WORK_OWNER_CONFLICT")
        if row["last_request_id"] != request_id and row["state"] != "active":
            raise WorkLifecycleError("WORK_NOT_ACTIVE")
        inherited = dict(row.get("scheduling") or {})
        scheduling = {**inherited, **(scheduling or {})}
        if scheduling and (row.get("workflow_id"), row.get("workflow_concurrency")) != (
                scheduling.get("workflow_id"), scheduling.get("workflow_concurrency")):
            raise WorkLifecycleError("WORK_SCHEDULING_CONFLICT")
        row["last_request_id"] = request_id
    else:
        row = {"key": key, "kind": kind, "owner": owner, "work_ref": _reference(kind, owner, receipt),
               "last_request_id": request_id, "source": receipt.get("_scheduling_owner") or source or receipt.get("_source") or "key:" + owner,
               "workflow_id": (scheduling or {}).get("workflow_id"),
               "workflow_concurrency": (scheduling or {}).get("workflow_concurrency"),
               "state": "active", "slot_held": False, "version": 0,
               "created_at": receipt.get("created_at") or time.time(), "archive": None}
    row["scheduling"] = {key: value for key, value in (scheduling or {}).items()
                         if key in {"workflow_id", "workflow_concurrency", "min_send_interval_seconds"}}
    if scheduling:
        receipt["_scheduling"] = scheduling
    row["updated_at"] = time.time()
    receipt["_work_key"], receipt["_work_ref"] = key, row["work_ref"]
    save_work(store, db, row)
    return row


def record_slot(store, db, kind, owner, receipt, held=True):
    row = read_work(store, db, kind, owner, receipt)
    if row:
        row["slot_held"] = bool(held)
        save_work(store, db, row)
    return row


def _blocked(receipt, *, allow_queued=False, members=()):
    # Operator suppression or local worker release never proves remote end.
    if receipt.get("_executing") or receipt.get("recovery_claim_id"):
        return True
    if (receipt.get("status") == "unknown" or receipt.get("upstream_outcome") == "unknown"
            or receipt.get("upstream_unfinished") is True):
        from services.generation_completion import same_session_retry, successful
        restored = [r for r in members if same_session_retry(receipt, r)
                    and successful("image" if r.get("id") else "text", r)
                    and (receipt.get("_completion") or {}).get("selected_id") == (r.get("id") or r.get("request_id"))]
        if len(restored) == 1:
            return False
        from services.text_task_service import TextTaskService
        evidence = TextTaskService._verified_retryable_empty(receipt)
        corrections = [r for r in members if evidence and r.get("status") == "succeeded"
                       and r.get("_terminal_empty_correction_of") == receipt.get("request_id")
                       and r.get("_previous_request_id") == receipt.get("request_id")
                       and r.get("_submission_parent_message_id") == evidence["retry_parent_message_id"]
                       and r.get("_work_key") == receipt.get("_work_key")
                       and r.get("provider_binding_id") == receipt.get("provider_binding_id")
                       and _same_conversation(r, receipt)]
        # Only the completed, proven correction can close the original work.
        # An empty terminal by itself is still not a completed business result.
        if len(corrections) != 1 or (receipt.get("_completion") and
                receipt["_completion"].get("selected_id") != corrections[0].get("request_id")):
            return True
    if receipt.get("status") in {"running", "not_started"}:
        return True
    if receipt.get("status") == "queued":
        return not allow_queued or bool(receipt.get("_submission_started"))
    return False


def _archive_schedule(work):
    """An invalid timer or an unbounded running claim cannot authorize another archive."""
    archive = work["archive"]
    requested = scheduling_time(archive.get("requested_at", work.get("updated_at", 0)))
    due = scheduling_time(archive.get("next_at"), missing=0.0)
    claimed = archive.get("status") == "running" or archive.get("claim")
    until = scheduling_time(archive.get("claim_until"), missing=None if claimed else 0.0)
    if requested is not None and due is not None and until is not None:
        return requested, max(due, until)
    return None


def _projection(work):
    archive = work.get("archive") or {"status": "not_requested", "desired": None}
    safe_archive = {key: archive[key] for key in (
        "status", "desired", "archived", "next_at", "error_code", "attempts", "scope",
        "requested_at", "attempt_started_at", "confirmed_at") if key in archive}
    if archive.get("status") in {"pending", "unknown", "running"} and _archive_schedule(work) is None:
        safe_archive.update(blocked_by="invalid_scheduling_time", action="check_original_receipt")
        for field in ("requested_at", "next_at"):
            if scheduling_time(safe_archive.get(field)) is None:
                safe_archive.pop(field, None)
    return {"protocol": "work-v1", "kind": work["kind"], "work_ref": work["work_ref"],
            "request_id": work["last_request_id"], "state": work["state"],
            "slot_held": work["slot_held"], "version": work["version"],
            "results_saved": bool(work.get("results_saved")), "archive": safe_archive,
            **({"results_saved_at": work["results_saved_at"]} if work.get("results_saved_at") is not None else {}),
            **({"completion_result_id": work["completion_result_id"],
                "cleanup_pending": bool(work.get("cleanup_pending"))} if work.get("completion_result_id") else {})}


def direct_archive_read_owner(payload):
    # Keep the physical read owner used by synchronous archives. A different
    # client alias must not buy a second read of the same upstream turn.
    return "direct-archive:" + hashlib.sha256(json.dumps({
        "provider_account_identity": payload["provider_account_identity"],
        "provider_binding_id": payload["provider_binding_id"],
        "conversation_id": payload["conversation_id"],
        "parent_message_id": payload["parent_message_id"],
        "archived": True,
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_direct_conversation(store, db, payload):
    if any(receipt.get("_product_work_key") and _same_conversation(receipt, payload)
           for _, _, _, receipt in store.product_work_conversation_receipts(db, payload)):
        raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")


def _require_idle_direct_conversation(store, db, payload):
    # This check is for the asynchronous consumer. Accepted material must
    # stay available even if another ordinary turn is still finishing.
    members = [r for _, _, _, r in store.conversation_receipts(db, [payload]) if _same_conversation(r, payload)]
    if any(r.get("_product_work_key") for r in members):
        raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")
    if any(_blocked(r, members=members) for r in members):
        raise WorkLifecycleError("WORK_TURN_UNFINISHED")


def queue_direct_archive(text, owner, payload):
    """Persist only the cursor of a completed legacy conversation. No AI slot."""
    from services.account_service import account_service
    if text.admission is None:
        raise WorkLifecycleError("WORK_REQUIRES_DURABLE_ADMISSION", 503)
    if account_service.get_bound_account_identity(payload["provider_binding_id"]) != payload["provider_account_identity"]:
        raise WorkLifecycleError("CONVERSATION_BINDING_MISMATCH")
    request_id = direct_archive_read_owner(payload)
    key = "work:" + request_id
    with text.store.transaction() as db:
        require_direct_conversation(text.store, db, payload)
        current = text.store.runtime(db, key)
        if current is not None:
            if current.get("_direct_archive") != payload or current.get("owner") != owner:
                raise WorkLifecycleError("CONVERSATION_BINDING_MISMATCH")
            return
        now = time.time()
        save_work(text.store, db, {
            "key": key, "owner": owner, "kind": "text", "work_ref": payload["client_conversation_id"],
            "last_request_id": request_id, "_direct_archive": payload,
            "state": "completed", "slot_held": False, "updated_at": now, "version": 1,
            "archive": {"status": "pending", "desired": True, "request_id": request_id,
                        "requested_at": now, "next_at": now, "version": 1, "attempts": 0},
        })
    text.admission.wake()


def _archive_read_owner(work):
    if work.get("_direct_archive"):
        return direct_archive_read_owner(work["_direct_archive"])
    return hashlib.sha256(f"{work['key']}:{work['archive']['version']}".encode()).hexdigest()


class WorkLifecycleService:
    def __init__(self, text_service, image_service, *, clock=time.time):
        self.text, self.images, self.store = text_service, image_service, text_service.store
        self.clock = clock
        self._operation_lock = threading.Lock()
        self._operation_slots = threading.BoundedSemaphore(4)
        self._active_accounts = set()

    def _product_service(self):
        from services.product_work import ProductWorkService
        return ProductWorkService(self.text, self.images, clock=self.clock)

    def _load(self, db, kind, identity, request_id):
        owner = str(identity["id"])
        receipt = self.store.read_receipt(db, kind, owner, request_id)
        if not receipt:
            raise WorkLifecycleError("WORK_REQUEST_NOT_FOUND", 404)
        if receipt.get("_product_work_key"):
            raise WorkLifecycleError("PRODUCT_WORK_REQUIRED")
        work = read_work(self.store, db, kind, owner, receipt)
        if not work:
            work = ensure_work(self.store, db, kind, owner, request_id, receipt)
            if work:
                self.store.write_receipt(db, kind, owner, request_id, receipt)
        if not work:
            raise WorkLifecycleError("WORK_SESSION_REQUIRED", 400)
        if work["last_request_id"] != request_id:
            raise WorkLifecycleError("WORK_SUPERSEDED")
        # Legacy sessions did not have work rows. Include their proven native
        # session members so a prior UNKNOWN is never lost during adoption.
        rows = self.store.claim_receipts(db, dashboard=True)
        members = [r for k, o, _, r in rows if _same_conversation(r, receipt) or (k == kind and o == owner and (
            r.get("_work_key") == work["key"] or (
                not r.get("_work_key") and _reference(k, o, r) == work["work_ref"]))) ]
        own_members = [r for k, o, _, r in rows if k == kind and o == owner and r.get("_work_key") == work["key"]]
        from services.text_task_service import TextTaskService
        if any(int(r.get("_sequence") or 0) > int(receipt.get("_sequence") or 0)
               and not TextTaskService._cancelled_completion_child(r, receipt) for r in own_members):
            raise WorkLifecycleError("WORK_SUPERSEDED")
        return receipt, work, members

    def get(self, kind, identity, request_id):
        with self.store.transaction() as db:
            _, work, _ = self._load(db, kind, identity, request_id)
            return _projection(work)

    def update(self, kind, identity, request_id, state, results_saved=False):
        if state not in {"active", "paused", "completed"}:
            raise WorkLifecycleError("WORK_STATE_INVALID", 400)
        with self.store.transaction() as db:
            receipt, work, members = self._load(db, kind, identity, request_id)
            if state == "completed" and results_saved is not True:
                raise WorkLifecycleError("WORK_RESULTS_SAVE_REQUIRED", 400)
            allow_queued = state == "paused" or state == "active" and work["state"] == "paused"
            from services.text_task_service import TextTaskService
            pause_empty = lambda r: (state == "paused" and kind == "text"
                                    and r.get("_work_key") == work["key"]
                                    and TextTaskService._verified_retryable_empty(r))
            if any(_blocked(r, allow_queued=allow_queued, members=members) and not pause_empty(r) for r in members):
                raise WorkLifecycleError("WORK_TURN_UNFINISHED")
            for member in members:
                if pause_empty(member):
                    member["_turn_reserved"] = False
                    self.store.write_receipt(db, kind, str(identity["id"]), member["request_id"], member)
            legacy_restore = state == work["state"] == "active" and not work.get("archive")
            if state == work["state"] and not legacy_restore:
                return _projection(work)
            if work["state"] == "restoring":
                raise WorkLifecycleError("WORK_RESTORE_PENDING")
            if work["state"] == "completed" and state == "paused":
                raise WorkLifecycleError("WORK_COMPLETED_REQUIRES_RESTORE")
            archive = work.get("archive") or {}
            if work["state"] == "completed" and archive.get("status") not in {"confirmed", "not_applicable"}:
                raise WorkLifecycleError("WORK_ARCHIVE_PENDING")
            now = float(self.clock())
            work.update(version=work["version"] + 1, updated_at=now)
            if state == "completed":
                # The immutable target and archive intent are committed in the
                # same transaction as releasing this work's workflow slot.
                # This is the caller's saved-result attestation, not a timestamp
                # claiming that we observed the caller's filesystem write.
                work.update(state="completed", slot_held=False, results_saved=True, results_saved_at=now)
                never_sent = all(r.get("upstream_outcome") == "not_sent"
                                 and not r.get("_submission_started") and not r.get("conversation_id")
                                 for r in members)
                self._intent(work, receipt, desired=True, now=now, never_sent=never_sent)
            elif state == "paused":
                work.update(state="paused", slot_held=False)
            elif work["state"] == "completed" or legacy_restore:
                work.update(state="restoring", slot_held=False)
                self._intent(work, receipt, desired=False, now=now,
                             never_sent=archive.get("error_code") == "UPSTREAM_CONVERSATION_NOT_CREATED")
                if work["archive"]["status"] == "not_applicable":
                    work["state"] = "active"
            else:
                work["state"] = "active"
            save_work(self.store, db, work)
            result = _projection(work)
        admission = getattr(self.text, "admission", None)
        if admission:
            admission.wake()
        return result

    @staticmethod
    def _intent(work, receipt, *, desired, now, never_sent=False):
        supported = bool(receipt.get("_public_session_ref") if work["kind"] == "text" else receipt.get("_image_thread"))
        supported = supported and not never_sent
        work["archive"] = {"status": "pending" if supported else "not_applicable", "desired": desired,
                           "scope": "upstream_conversation" if supported else "provider_work",
                           "next_at": now if supported else None, "requested_at": now, "attempts": 0,
                           "request_id": work["last_request_id"], "version": work["version"]}
        if not supported:
            # Native Codex / legacy single-request protocols expose no verified
            # upstream archive operation. Close the local work, saying so.
            work["archive"]["error_code"] = ("UPSTREAM_CONVERSATION_NOT_CREATED" if never_sent
                                              else "UPSTREAM_ARCHIVE_UNSUPPORTED")

    def set_archived(self, kind, identity, request_id, archived):
        """Preserve the legacy synchronous shape, using the same durable intent."""
        self.update(kind, identity, request_id, "completed" if archived else "active", results_saved=archived)
        with self.store.transaction() as db:
            _, work, _ = self._load(db, kind, identity, request_id)
            key = work["key"]
        self.process_one(target_key=key)
        result = self.get(kind, identity, request_id)
        if result["archive"].get("status") != "confirmed" or result["archive"].get("archived") is not archived:
            raise WorkLifecycleError("WORK_ARCHIVE_UNCONFIRMED", 503)
        if kind == "text":
            return {"request_id": request_id, "archived": archived,
                    "conversation": {"protocol": "sequential-v1", "client_conversation_id": result["work_ref"]}}
        with self.store.connect() as db:
            receipt = self.store.read_receipt(db, kind, str(identity["id"]), request_id)
        from services.image_thread import public_thread
        return {"task_id": request_id, "archived": archived, "image_thread": public_thread(receipt)}

    def process_one(self, *, target_key=None, background=False):
        # Claim under a short local guard and the durable transaction. A paced
        # archive must not occupy the original-result recovery worker or block
        # another account. One in-flight archive per account also prevents a
        # single read clock from occupying all four local workers.
        admission = getattr(self.text, "admission", None)
        launch = getattr(admission, "_start_worker", None) if background else None
        if launch is not None and admission._stop.is_set():
            return False
        if not self._operation_slots.acquire(blocking=False):
            return False
        if not self._operation_lock.acquire(blocking=False):
            self._operation_slots.release()
            return False
        work = None
        account_key = None
        try:
            now = float(self.clock())
            # Read account identities before the receipt transaction, following
            # admission's account -> store lock order. Never hold the recovery
            # worker waiting on a known account cooldown or HTTP pacing slot.
            accounts = getattr(admission, "accounts", None)
            account_rows = {}
            if accounts is not None:
                if background and hasattr(admission, "_read_account_authority"):
                    # Contention is local. Yield before touching the archive
                    # intent so the same loop can still check original results.
                    from services.pool_admission import AccountAuthorityBusy
                    try:
                        rows = admission._read_account_authority()
                    except AccountAuthorityBusy:
                        self._operation_slots.release()
                        return False
                else:
                    with getattr(accounts, "admission_transaction", nullcontext)():
                        read = getattr(accounts, "admission_accounts", None) or accounts.list_accounts
                        rows = read()
                account_rows = {a["provider_account_identity"]: a for a in rows if a.get("provider_account_identity")}
            with self.store.transaction() as db:
                work = None
                reservations = {}
                sql = f"SELECT value FROM task_runtime WHERE {_PENDING_ARCHIVE}"
                if target_key is not None:
                    sql += " AND name=?"
                candidates = [json.loads(raw) for (raw,) in db.execute(
                    sql, (target_key,) if target_key is not None else ())]
                scheduled = [(times, w) for w in candidates if (times := _archive_schedule(w)) is not None]
                scheduled.sort(key=lambda pair: (pair[0][0], pair[1]["key"]))
                for (_, due), candidate in scheduled:
                    if target_key is not None and candidate["key"] != target_key:
                        continue
                    a = candidate.get("archive") or {}
                    if a.get("status") in {"pending", "unknown", "running"} and due <= now:
                        try:
                            if candidate.get("_direct_archive"):
                                receipt = candidate["_direct_archive"]
                                _require_idle_direct_conversation(self.store, db, receipt)
                                current, blocked = candidate, False
                            elif candidate.get("_product_archive_parent"):
                                product = self._product_service()
                                # load_archive_target checks every member and archive turn
                                # in this transaction. The later send guard rechecks it.
                                receipt, current, _ = product.load_archive_target(db, candidate)
                                blocked = False
                            else:
                                receipt, current, members = self._load(db, candidate["kind"], {"id": candidate["owner"]}, a["request_id"])
                                blocked = any(_blocked(r, members=members) for r in members)
                            if current["version"] != a["version"] or blocked:
                                raise WorkLifecycleError("WORK_TURN_UNFINISHED")
                        except WorkLifecycleError as exc:
                            a.update(status="unknown", error_code=exc.code, next_at=now + 60)
                            save_work(self.store, db, candidate)
                            continue
                        candidate_account = receipt.get("provider_account_identity") or receipt.get("provider_binding_id") or candidate["key"]
                        if candidate_account in self._active_accounts:
                            continue
                        account = account_rows.get(receipt.get("provider_account_identity"))
                        if account is not None:
                            refresh_error = str(account.get("last_token_refresh_error") or "").lower()
                            if (account.get("status") == "异常" and (
                                    str(account.get("last_refresh_error") or "").lower().startswith("token invalidated")
                                    or "refresh_token_invalidated" in refresh_error
                                    or "app_session_terminated" in refresh_error)):
                                # The original account needs reauthorization;
                                # retrying archive cannot repair its credentials.
                                # Keep the intent and allow other accounts to run.
                                a.update(status="unknown", error_code="RECOVERY_AUTH_REQUIRED", next_at=now + 60)
                                save_work(self.store, db, candidate)
                                continue
                            from services.account_request_pacing import account_pacing_snapshot
                            ready_at = account_pacing_snapshot(account, now, include_turn=False, include_conversation_read=True)["next_at"]
                            if ready_at is None or ready_at > now:
                                a["next_at"] = now + 60 if ready_at is None else ready_at
                                if ready_at is None:
                                    a.update(status="unknown", error_code="ACCOUNT_PACING_UNAVAILABLE")
                                elif float(account_pacing_snapshot(account, now, include_turn=False).get("cooldown_until") or 0) <= now:
                                    # Book after committing: HTTP guards acquire
                                    # SQLite while holding the clock, never invert it.
                                    reservations.setdefault(receipt["provider_account_identity"],
                                                            (account, _archive_read_owner(candidate)))
                                save_work(self.store, db, candidate)
                                continue
                        work = candidate
                        account_key = candidate_account
                        break
                if work is not None:
                    archive = work["archive"]
                    request_id = archive["request_id"]
                    claim = uuid.uuid4().hex
                    archive.update(status="running", claim=claim, claim_until=now + 300,
                                   attempts=int(archive.get("attempts") or 0) + 1, attempt_started_at=now)
                    save_work(self.store, db, work)
            if work is not None:
                self._active_accounts.add(account_key)
        except Exception:
            self._operation_slots.release()
            raise
        finally:
            self._operation_lock.release()
        if work is None:
            self._operation_slots.release()
            from services.account_request_pacing import reserve_account_archive_read
            for account, owner in reservations.values():
                reserve_account_archive_read(account, owner)
            return False
        # The claim is durable before dispatch. A failed thread start must not
        # strand that original intent for the full 300-second lease.
        if background:
            try:
                args = (work, claim, account_key, reservations)
                if launch is None:
                    threading.Thread(target=self._run_claim, args=args, name="original-work-archive", daemon=True).start()
                elif launch("original-work-archive", self._run_claim, *args) is None:
                    # Use the same fenced release as a failed thread start.
                    raise WorkLifecycleError("WORK_ARCHIVE_DISPATCH_STOPPED")
            except Exception:
                try:
                    with self.store.transaction() as db:
                        current = self.store.runtime(db, work["key"])
                        active = (current or {}).get("archive") or {}
                        if current and current["version"] == work["version"] and active.get("claim") == claim:
                            active.update(status="pending", claim=None, claim_until=None,
                                          error_code=active.get("error_code") or "WORK_ARCHIVE_DISPATCH_FAILED",
                                          next_at=float(self.clock()) + 1)
                            save_work(self.store, db, current)
                finally:
                    self._release_operation(account_key)
                raise
            return True
        return self._run_claim(work, claim, account_key, reservations)

    def _release_operation(self, account_key):
        with self._operation_lock:
            self._active_accounts.discard(account_key)
        self._operation_slots.release()
        admission = getattr(self.text, "admission", None)
        if admission is not None:
            admission.wake()

    @operation_budget(ARCHIVE_OPERATION_BUDGET_SECONDS)
    def _run_claim(self, work, claim, account_key, reservations):
        archive = work["archive"]
        request_id = archive["request_id"]
        try:
            error_code = None
            def check_and_renew_archive():
                with self.store.transaction() as db:
                    current = self.store.runtime(db, work["key"])
                    active = (current or {}).get("archive") or {}
                    now = float(self.clock())
                    if (not current or current["version"] != work["version"]
                            or active.get("claim") != claim or active.get("desired") is not archive["desired"]
                            or (deadline := scheduling_time(active.get("claim_until"))) is None or deadline <= now):
                        raise WorkLifecycleError("WORK_ARCHIVE_CLAIM_LOST")
                    if work.get("_direct_archive"):
                        if current.get("_direct_archive") != work["_direct_archive"]:
                            raise WorkLifecycleError("WORK_ARCHIVE_CLAIM_LOST")
                        _require_idle_direct_conversation(self.store, db, work["_direct_archive"])
                    elif current.get("_product_archive_parent"):
                        self._product_service().load_archive_target(db, current)
                    active["claim_until"] = now + 300
                    save_work(self.store, db, current)
            try:
                from services.account_request_pacing import reserve_account_archive_read
                for account, owner in reservations.values():
                    reserve_account_archive_read(account, owner)
                from services.request_context import guarding_archive
                with guarding_archive(check_and_renew_archive, read_owner=_archive_read_owner(work),
                                      request_key=work["owner"] + ":" + request_id, work_key=work["key"]):
                    if work.get("_direct_archive"):
                        from services.conversation_binding_service import conversation_binding_service
                        from services.product_work import locking_product_conversations
                        payload = work["_direct_archive"]
                        with locking_product_conversations([payload], budget_seconds=ARCHIVE_OPERATION_BUDGET_SECONDS):
                            check_and_renew_archive()
                            result = conversation_binding_service.archive(payload)
                        valid = all(result.get(k) == v for k, v in payload.items())
                    elif work.get("_product_archive_parent"):
                        service = self.text if work["kind"] == "text" else self.images
                        from services.product_work import locking_product_conversations
                        with locking_product_conversations(
                                [work["target"]], budget_seconds=ARCHIVE_OPERATION_BUDGET_SECONDS):
                            check_and_renew_archive()
                            result = service.archive_product_work(work["owner"], request_id, archive["desired"])
                        valid = (result.get("request_id") == request_id
                                 and result.get("conversation_id") == work["target"]["conversation_id"])
                    elif work["kind"] == "text":
                        result = self.text.set_public_session_archived(work["owner"], request_id, archive["desired"])
                        valid = (result.get("request_id") == request_id
                                 and result.get("conversation", {}).get("client_conversation_id") == work["work_ref"])
                    else:
                        result = self.images.set_thread_archived({"id": work["owner"], "role": "user"}, request_id, archive["desired"])
                        valid = (result.get("task_id") == request_id
                                 and result.get("image_thread", {}).get("id") == work["work_ref"])
                if not valid or result.get("archived") is not archive["desired"]:
                    raise WorkLifecycleError("WORK_ARCHIVE_UNCONFIRMED")
            except Exception as exc:
                code = str(getattr(exc, "code", "WORK_ARCHIVE_UNCONFIRMED"))
                error_code = code if re.fullmatch(r"[A-Za-z0-9_]{1,80}", code) else "WORK_ARCHIVE_UNCONFIRMED"
            with self.store.transaction() as db:
                current = self.store.runtime(db, work["key"])
                if (not current or current["version"] != work["version"]
                        or (current.get("archive") or {}).get("claim") != claim):
                    return True
                if not error_code and current.get("_product_archive_parent"):
                    # The upstream archive may already have succeeded.  If the
                    # exact historical chain changed while that I/O was in
                    # flight, retain an unknown intent and the product slot;
                    # never claim confirmation or replay a write from here.
                    try:
                        self._product_service().load_archive_target(db, current)
                    except WorkLifecycleError as exc:
                        error_code = exc.code
                updated = current["archive"]
                updated.update(claim=None, claim_until=None, error_code=error_code)
                if error_code:
                    updated.update(status="unknown", next_at=float(self.clock()) + min(300, 2 ** min(updated["attempts"], 8)))
                else:
                    updated.update(status="confirmed", archived=updated["desired"], next_at=None,
                                   confirmed_at=float(self.clock()))
                    if current.get("cleanup_pending") and updated["desired"]:
                        current.update(cleanup_pending=False, slot_held=False)
                    if current["state"] == "restoring":
                        current["state"] = "active"
                        current["results_saved"] = False
                        current.pop("results_saved_at", None)
                save_work(self.store, db, current)
                if current.get("_product_archive_parent"):
                    self._product_service().archive_confirmed(db, current)
            return True
        finally:
            self._release_operation(account_key)


def get_work_lifecycle_service():
    from services.text_task_service import text_task_service
    from services.image_task_service import image_task_service
    admission = text_task_service.admission
    if admission is None:
        raise WorkLifecycleError("WORK_REQUIRES_DURABLE_ADMISSION", 503)
    service = getattr(admission, "work_lifecycle", None)
    if service is None:
        service = WorkLifecycleService(text_task_service, image_task_service)
        admission.work_lifecycle = service
    return service
