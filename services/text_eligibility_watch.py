"""Bounded, no-send observation of one registered listing account/model.

The original request and its retained input remain authoritative.  A watch
only exposes a new eligibility revision; the workbench decides whether its
original job may run another CHECK.  Neither registration nor the watcher
creates a child request or sends a product message.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from datetime import datetime, timezone

from services.account_state_lock import BackgroundReadStopped, background_read
from services.conversation_binding_service import ConversationBindingError
from services.product_work import admission_control
from services.task_store import TaskStore

PREFIX = "eligibility_watch:request:"
GROUP = "eligibility_watch:group:"
LEASE_SECONDS = 300.0
TECHNICAL_BACKOFF_SECONDS = 300.0
MAX_MARKERS_PER_PAGE = 8
MAX_PAGES_PER_TICK = 32
APPLY_LEASE_SECONDS = 30.0
_OWNER_REASONS = frozenset({"operator_disabled", "account_disabled", "reauthorization_required",
                            "binding_unavailable", "account_identity_changed"})
_MIGRATION_REASONS = frozenset({"paid_account_required", "model_not_listed",
                                "model_quota_exhausted"})


def _key(owner: str, request_id: str) -> str:
    return PREFIX + hashlib.sha256(f"{owner}\0{request_id}".encode()).hexdigest()


def _group(identity: str, model: str) -> str:
    return GROUP + hashlib.sha256(f"{identity}\0{model}".encode()).hexdigest()


def _projection(marker: dict | None) -> dict | None:
    if not isinstance(marker, dict):
        return None
    return {key: marker.get(key) for key in (
        "request_id", "state", "version", "ready_version", "reason", "next_observe_at")}


def _same_observed_account(snapshot: dict, proof: dict) -> bool:
    # A change of account type invalidates a directory observation, even
    # when both types are eligible. Re-read it under the current type.
    return (snapshot["revision"] == proof["credential_revision"]
            and (proof["state"] not in {"listed", "model_not_listed"}
                 or (proof.get("account_type") is not None
                     and proof["account_type"] == snapshot.get("account_type"))))


def _eligibility_from_proof(account_reason: str, proof: dict) -> tuple[str, str]:
    """Apply one fresh persisted model result to current local account facts.

    The in-memory model catalog can disappear between pages after a process
    restart. The send edge still independently checks the current catalog;
    this only advances the no-send watch revision.
    """
    model_state = proof.get("state")
    if account_reason not in {"ready", "paid_account_required", "model_quota_exhausted"}:
        return "blocked", account_reason
    if account_reason == "model_quota_exhausted":
        return "blocked", account_reason
    if model_state == "model_not_listed":
        return "blocked", "model_not_listed"
    if model_state != "listed":
        return "unknown", str(proof.get("reason") or "catalog_unavailable")
    if account_reason != "ready":
        return "blocked", account_reason
    return "eligible", "listed"


def _source(store, db, owner, request_id, digest, now):
    """Use the existing strict frozen-source checks, including retained input."""
    from services.advanced_session_successor import _idle
    from services.text_account_handoff import source as handoff_source
    from services.text_account_successor import source as successor_source
    row = db.execute("SELECT receipt FROM requests WHERE owner=? AND id=?",
                     (owner, request_id)).fetchone()
    if not row:
        raise ConversationBindingError("original request missing", code="CHAT_ELIGIBILITY_WATCH_NOT_FOUND")
    original = json.loads(row[0])
    if original.get("error_code") == "MODEL_NOT_FOUND" and not original.get("conversation_id"):
        _, original, _retained = successor_source(store, db, owner, request_id, input_hash=digest)
        parent = store.runtime(db, original["_product_work_key"])
    else:
        _, original, parent = handoff_source(store, db, owner, request_id, now, input_hash=digest)
    if not _idle(original, now):
        raise ConversationBindingError("original request still occupied",
                                       code="CHAT_ELIGIBILITY_WATCH_CONFLICT")
    if (not isinstance(parent, dict) or parent.get("state") not in {"queued", "active"}
            or admission_control(parent)["state"] != "active"):
        raise ConversationBindingError("product work unavailable", code="CHAT_ELIGIBILITY_WATCH_PRODUCT_CONFLICT")
    child = db.execute("SELECT 1 FROM requests WHERE owner=? AND "
                       "json_extract(receipt,'$._supersedes_request_id')=? LIMIT 1",
                       (owner, request_id)).fetchone()
    if child:
        raise ConversationBindingError("successor already exists", code="CHAT_ELIGIBILITY_WATCH_CONFLICT")
    return original, parent


class TextEligibilityWatch:
    def __init__(self, store: TaskStore, *, clock=time.time):
        self.store = store
        self.clock = clock

    def _registration_sequence(self, db, group_key):
        group = self.store.runtime(db, group_key, {})
        group["registration_seq"] = int(group.get("registration_seq") or 0) + 1
        self.store.set_runtime(db, group_key, group)
        return group["registration_seq"]

    def read(self, owner: str, request_id: str, *, source: str):
        if source != "internal:listing":
            raise ConversationBindingError("listing owner required", code="CHAT_ELIGIBILITY_WATCH_INVALID")
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            row = db.execute("SELECT 1 FROM requests WHERE owner=? AND id=?", (owner, request_id)).fetchone()
            if not row:
                raise ConversationBindingError("original request missing", code="CHAT_ELIGIBILITY_WATCH_NOT_FOUND")
            return _projection(self.store.runtime(db, _key(owner, request_id)))

    def register(self, owner: str, request_id: str, payload: dict, *, source: str):
        if (source != "internal:listing" or not isinstance(payload, dict)
                or set(payload) != {"original_input_hash", "product_work"}
                or not isinstance(payload["original_input_hash"], str)
                or not isinstance(payload["product_work"], dict)
                or set(payload["product_work"]) != {"product_ref", "step_ref"}):
            raise ConversationBindingError("watch input invalid", code="CHAT_ELIGIBILITY_WATCH_INVALID")
        now = float(self.clock())
        with self.store.transaction() as db:
            original, parent = _source(self.store, db, owner, request_id,
                                       payload["original_input_hash"], now)
            if original.get("_product_work") != payload["product_work"]:
                raise ConversationBindingError("product work changed",
                                               code="CHAT_ELIGIBILITY_WATCH_PRODUCT_CONFLICT")
            key = _key(owner, request_id)
            identity = (owner, request_id, payload["original_input_hash"], parent["key"],
                        original["provider_binding_id"], original["provider_account_identity"],
                        original["model"])
            current = self.store.runtime(db, key)
            if current:
                actual = tuple(current.get(field) for field in (
                    "owner", "request_id", "request_hash", "product_work_key", "binding_id",
                    "account_identity", "model"))
                if actual != identity:
                    raise ConversationBindingError("watch identity changed",
                                                   code="CHAT_ELIGIBILITY_WATCH_CONFLICT")
                from services.text_account_handoff import original_bound_model_eligibility
                current_eligibility = original_bound_model_eligibility(original)
                desired = ("ready" if current_eligibility["state"] == "eligible" else
                           "owner_required" if current_eligibility["reason"] in _OWNER_REASONS else
                           "stopped" if current_eligibility["reason"] in _MIGRATION_REASONS else "watching")
                if current["state"] in {"suspended", "ready", "stopped", "owner_required"} and (
                        current["state"] != desired or current["reason"] != current_eligibility["reason"]):
                    if desired == "ready" and current["state"] != "ready":
                        current["ready_version"] += 1
                    current.update(state=desired, reason=current_eligibility["reason"],
                                   next_observe_at=now if desired == "watching" else None,
                                   registration_seq=self._registration_sequence(db, current["group_key"]),
                                   control_version=admission_control(parent)["version"],
                                   version=current["version"] + 1)
                    self.store.set_runtime(db, key, current)
                return _projection(current)
            from services.text_account_handoff import original_bound_model_eligibility
            eligibility = original_bound_model_eligibility(original)
            state = "ready" if eligibility["state"] == "eligible" else (
                "owner_required" if eligibility["reason"] in _OWNER_REASONS else
                "stopped" if eligibility["reason"] in _MIGRATION_REASONS else "watching")
            marker = dict(zip(("owner", "request_id", "request_hash", "product_work_key",
                               "binding_id", "account_identity", "model"), identity))
            marker.update(group_key=_group(original["provider_account_identity"], original["model"]),
                          state=state, version=1, ready_version=0,
                          reason=eligibility["reason"], next_observe_at=now if state == "watching" else None,
                          last_eligibility_state=eligibility["state"], lease_nonce=None,
                          lease_deadline=None,
                          control_version=admission_control(parent)["version"],
                          observed_at=eligibility.get("observed_at"))
            marker["registration_seq"] = self._registration_sequence(db, marker["group_key"])
            self.store.set_runtime(db, key, marker)
            return _projection(marker)

    def _claim_one(self):
        now = float(self.clock())
        with self.store.transaction() as db:
            rows = db.execute("SELECT r.name,r.value FROM task_runtime r "
                              "LEFT JOIN task_runtime g ON g.name=json_extract(r.value,'$.group_key') "
                              "WHERE r.name GLOB ? AND json_extract(r.value,'$.next_observe_at')<=? "
                              "AND COALESCE(json_extract(g.value,'$.lease_deadline'),0)<=? "
                              "AND COALESCE(json_extract(g.value,'$.not_before'),0)<=? "
                              "ORDER BY json_extract(r.value,'$.next_observe_at') LIMIT ?",
                              (PREFIX + "*", now, now, now, MAX_MARKERS_PER_PAGE)).fetchall()
            for name, raw in rows:
                marker = json.loads(raw)
                before = (marker["state"], marker.get("reason"))
                parent = self.store.runtime(db, marker["product_work_key"])
                if not isinstance(parent, dict) or parent.get("state") not in {"queued", "active"}:
                    marker.update(state="stopped", reason="product_work_closed", next_observe_at=None)
                elif admission_control(parent)["state"] != "active":
                    marker.update(state="suspended", reason="product_work_paused",
                                  next_observe_at=now + TECHNICAL_BACKOFF_SECONDS)
                else:
                    try:
                        original, _ = _source(self.store, db, marker["owner"], marker["request_id"],
                                              marker["request_hash"], now)
                        if (original["provider_binding_id"] != marker["binding_id"]
                                or original["provider_account_identity"] != marker["account_identity"]
                                or original["model"] != marker["model"]):
                            raise ValueError("binding changed")
                    except (ConversationBindingError, KeyError, ValueError):
                        marker.update(state="stopped", reason="original_changed", next_observe_at=None)
                    else:
                        group = self.store.runtime(db, marker["group_key"], {})
                        if group.get("lease_deadline", 0) > now or group.get("not_before", 0) > now:
                            continue
                        nonce = uuid.uuid4().hex
                        group.update(lease_nonce=nonce, lease_deadline=now + LEASE_SECONDS,
                                     account_identity=marker["account_identity"], model=marker["model"],
                                     claim_seq=int(group.get("registration_seq") or 0))
                        self.store.set_runtime(db, marker["group_key"], group)
                        marker.update(lease_nonce=nonce, lease_deadline=now + LEASE_SECONDS,
                                      claimed_at=now,
                                      control_version=admission_control(parent)["version"],
                                      next_observe_at=now + LEASE_SECONDS)
                        self.store.set_runtime(db, name, marker)
                        return marker
                if (marker["state"], marker.get("reason")) != before:
                    marker["version"] += 1
                self.store.set_runtime(db, name, marker)
        return None

    def _observe(self, marker, stop_event=None):
        from services.account_service import account_service
        from services.model_service import model_catalog_service
        snapshot = account_service.inspect_bound_chat_for_watch(
            marker["binding_id"], marker["account_identity"], marker["model"])
        reason = snapshot["reason"]
        if reason == "account_refresh_required":
            if stop_event is not None and stop_event.is_set():
                raise BackgroundReadStopped("watch stopped")
            # Once started, the account update must settle. Only the later
            # read-only catalog probe may be interrupted in its clock wait.
            refresh = account_service.refresh_bound_chat_for_watch(
                marker["binding_id"], marker["account_identity"], snapshot["revision"])
            if refresh["state"] != "observed":
                return {**refresh, "credential_revision": snapshot["revision"],
                        "account_reason": reason}
            snapshot = account_service.inspect_bound_chat_for_watch(
                marker["binding_id"], marker["account_identity"], marker["model"])
            reason = snapshot["reason"]
        if reason == "rate_limited":
            restore = snapshot.get("restore_at")
            try:
                parsed = datetime.fromisoformat(str(restore).replace("Z", "+00:00"))
                deadline = parsed.replace(tzinfo=timezone.utc).timestamp() if parsed.tzinfo is None else parsed.timestamp()
                retry = deadline - float(self.clock()) if deadline > float(self.clock()) else None
            except (TypeError, ValueError, OverflowError):
                retry = None
            # No restore_at means only a technical local-state recheck is
            # due; it is never a fabricated quota restoration time.
            return {"state": "unknown", "reason": reason, "retry_after": retry,
                    "credential_revision": snapshot["revision"], "account_reason": reason}
        if reason in _OWNER_REASONS:
            return {"state": "owner_required", "reason": reason,
                    "credential_revision": snapshot["revision"], "account_reason": reason}
        if reason in _MIGRATION_REASONS:
            return {"state": "blocked", "reason": reason,
                    "credential_revision": snapshot["revision"], "account_reason": reason}
        if reason != "ready":
            return {"state": "unknown", "reason": reason,
                    "credential_revision": snapshot["revision"], "account_reason": reason}
        token = account_service._bound_chat_token_for_watch(
            marker["binding_id"], marker["account_identity"], snapshot["revision"])
        if not token:
            return {"state": "unknown", "reason": "account_identity_changed",
                    "credential_revision": snapshot["revision"], "account_reason": reason}
        result = background_read(model_catalog_service.observe_bound_model_for_watch, stop_event)(
            token, marker["account_identity"], marker["model"])
        return {**result, "credential_revision": snapshot["revision"],
                "account_type": snapshot.get("account_type"),
                "account_reason": reason}

    def _finish(self, marker, observation):
        """Persist a non-secret proof before any bounded database page."""
        from services.account_service import account_service
        from services.model_service import model_catalog_service
        now = float(self.clock())
        with self.store.transaction() as db:
            group = self.store.runtime(db, marker["group_key"], {})
            if group.get("lease_nonce") != marker["lease_nonce"]:
                return 0
            snapshot = account_service.inspect_bound_chat_for_watch(
                marker["binding_id"], marker["account_identity"], marker["model"])
            proof = {key: observation.get(key) for key in
                     ("state", "reason", "retry_after", "observed_at",
                      "credential_revision", "account_reason", "account_type")}
            if proof["reason"] == "observation_failed":
                proof.update(credential_revision=snapshot["revision"],
                             account_reason=snapshot["reason"])
            if (not _same_observed_account(snapshot, proof)
                    or proof["account_reason"] != snapshot["reason"]):
                group["seed_key"] = _key(marker["owner"], marker["request_id"])
                self._end_proof(db, marker["group_key"], group, retry_seed=True)
                return 0
            ttl = model_catalog_service._cache_ttl_seconds
            valid_until = now + min(LEASE_SECONDS, ttl)
            observed_at = proof.get("observed_at")
            if type(observed_at) in {int, float} and math.isfinite(observed_at):
                valid_until = min(valid_until, float(observed_at) + ttl)
            group.update(phase="applying", observation=proof, due_cutoff=marker["claimed_at"],
                         seed_key=_key(marker["owner"], marker["request_id"]),
                         binding_id=marker["binding_id"], proof_valid_until=valid_until,
                         lease_deadline=now + APPLY_LEASE_SECONDS)
            retry = observation.get("retry_after")
            if (observation.get("reason") in {"catalog_rate_limited", "rate_limited"}
                    and type(retry) in {int, float} and math.isfinite(retry) and retry >= 0):
                group["not_before"] = max(float(group.get("not_before") or 0),
                                          now + max(1.0, float(retry)))
            self.store.set_runtime(db, marker["group_key"], group)
        return self._drain(marker["group_key"], marker["lease_nonce"])

    def _apply_page(self, group_key, nonce):
        from services.account_service import account_service
        now = float(self.clock())
        with self.store.transaction() as db:
            group = self.store.runtime(db, group_key, {})
            if group.get("phase") != "applying" or group.get("lease_nonce") != nonce:
                return 0, False
            if group.get("proof_valid_until", 0) <= now:
                self._end_proof(db, group_key, group, retry_seed=True)
                return 0, False
            observation = group["observation"]
            snapshot = account_service.inspect_bound_chat_for_watch(
                group["binding_id"], group["account_identity"], group["model"])
            if (not _same_observed_account(snapshot, observation)
                    or snapshot["reason"] != observation["account_reason"]):
                self._end_proof(db, group_key, group, retry_seed=True)
                return 0, False
            seed_key = group["seed_key"]
            rows = db.execute("SELECT name,value FROM task_runtime WHERE name GLOB ? AND "
                              "json_extract(value,'$.group_key')=? AND "
                              "COALESCE(json_extract(value,'$.registration_seq'),0)<=? AND "
                              "json_extract(value,'$.state') IN ('watching','suspended') AND "
                              "((name=? AND json_extract(value,'$.lease_nonce')=?) OR "
                              "json_extract(value,'$.next_observe_at')<=?) "
                              "ORDER BY CASE WHEN name=? THEN 0 ELSE 1 END, "
                              "json_extract(value,'$.next_observe_at') LIMIT ?",
                              (PREFIX + "*", group_key, group["claim_seq"], seed_key, nonce,
                               group["due_cutoff"], seed_key,
                               MAX_MARKERS_PER_PAGE)).fetchall()
            if not rows:
                self._end_proof(db, group_key, group)
                return 0, False
            count = 0
            for name, raw in rows:
                current = json.loads(raw)
                if current["state"] not in {"watching", "suspended"}:
                    continue
                parent = self.store.runtime(db, current["product_work_key"])
                if not isinstance(parent, dict) or parent.get("state") not in {"queued", "active"}:
                    state, reason, due = "stopped", "product_work_closed", None
                elif admission_control(parent)["state"] != "active":
                    state, reason, due = "suspended", "product_work_paused", now + TECHNICAL_BACKOFF_SECONDS
                elif current.get("control_version") != admission_control(parent)["version"]:
                    # A pause/resume during network invalidates this proof.
                    state, reason, due = "watching", "product_work_resumed", now + TECHNICAL_BACKOFF_SECONDS
                    current["control_version"] = admission_control(parent)["version"]
                else:
                    try:
                        original, _ = _source(self.store, db, current["owner"], current["request_id"],
                                              current["request_hash"], now)
                        if (original["provider_binding_id"] != current["binding_id"]
                                or original["provider_account_identity"] != current["account_identity"]
                                or original["model"] != current["model"]):
                            raise ValueError("binding changed")
                        snapshot = account_service.inspect_bound_chat_for_watch(
                            current["binding_id"], current["account_identity"], current["model"])
                        if snapshot["reason"] in _OWNER_REASONS:
                            state, reason, due = "owner_required", snapshot["reason"], None
                        elif not _same_observed_account(snapshot, observation):
                            state, reason, due = "watching", "credential_changed", now + TECHNICAL_BACKOFF_SECONDS
                        elif (name != seed_key and observation["reason"] in
                              {"binding_unavailable", "account_identity_changed"}):
                            state, reason, due = "watching", "group_identity_unverified", now + TECHNICAL_BACKOFF_SECONDS
                        elif observation["state"] in {"unknown", "owner_required"}:
                            state = "owner_required" if observation["state"] == "owner_required" else "watching"
                            reason = observation["reason"]
                            due = None if state == "owner_required" else now + TECHNICAL_BACKOFF_SECONDS
                            retry = observation.get("retry_after")
                            if type(retry) in {int, float} and math.isfinite(retry) and retry >= 0:
                                # An explicit upstream Retry-After controls
                                # this read; do not replace 7 seconds by our
                                # unrelated five-minute transport backoff.
                                due = now + max(1.0, float(retry))
                        else:
                            eligibility, reason = _eligibility_from_proof(snapshot["reason"], observation)
                            state = ("ready" if eligibility == "eligible" else
                                     "owner_required" if reason in _OWNER_REASONS else
                                     "stopped" if reason in _MIGRATION_REASONS else "watching")
                            due = now + TECHNICAL_BACKOFF_SECONDS if state == "watching" else None
                    except (ConversationBindingError, KeyError, ValueError):
                        state, reason, due = "stopped", "original_changed", None
                if current["state"] != state or current.get("reason") != reason:
                    current["version"] += 1
                if state == "ready" and current["state"] != "ready":
                    current["ready_version"] += 1
                current.update(state=state, reason=reason, next_observe_at=due,
                               lease_nonce=None, lease_deadline=None, observed_at=now)
                self.store.set_runtime(db, name, current)
                count += 1
            group["lease_deadline"] = now + APPLY_LEASE_SECONDS
            self.store.set_runtime(db, group_key, group)
            return count, True

    def _end_proof(self, db, group_key, group, *, retry_seed=False):
        if retry_seed:
            seed = self.store.runtime(db, group.get("seed_key"))
            if (isinstance(seed, dict) and seed.get("state") == "watching"
                    and seed.get("lease_nonce") == group.get("lease_nonce")):
                seed.update(lease_nonce=None, lease_deadline=None,
                            next_observe_at=float(self.clock()))
                self.store.set_runtime(db, group["seed_key"], seed)
        group.update(phase=None, observation=None, due_cutoff=None, seed_key=None,
                     claim_seq=None,
                     binding_id=None, proof_valid_until=None,
                     lease_nonce=None, lease_deadline=0)
        self.store.set_runtime(db, group_key, group)

    def _resume_pending(self):
        """Resume a still-fresh persisted proof after interruption or yield."""
        now = float(self.clock())
        with self.store.transaction() as db:
            row = db.execute("SELECT name,value FROM task_runtime WHERE name GLOB ? AND "
                             "json_extract(value,'$.phase')='applying' AND "
                             "json_extract(value,'$.lease_deadline')<=? "
                             "ORDER BY name LIMIT 1", (GROUP + "*", now)).fetchone()
            if row is None:
                return None
            group_key, raw = row
            group = json.loads(raw)
            if not group.get("observation") or group.get("proof_valid_until", 0) <= now:
                self._end_proof(db, group_key, group, retry_seed=True)
                return None
            nonce = uuid.uuid4().hex
            seed = self.store.runtime(db, group.get("seed_key"))
            if (isinstance(seed, dict) and seed.get("state") == "watching"
                    and seed.get("lease_nonce") == group["lease_nonce"]):
                seed.update(lease_nonce=nonce, lease_deadline=now + APPLY_LEASE_SECONDS)
                self.store.set_runtime(db, group["seed_key"], seed)
            group.update(lease_nonce=nonce, lease_deadline=now + APPLY_LEASE_SECONDS)
            self.store.set_runtime(db, group_key, group)
            return group_key, nonce

    def _drain(self, group_key, nonce):
        processed = 0
        for _ in range(MAX_PAGES_PER_TICK):
            count, more = self._apply_page(group_key, nonce)
            processed += count
            if not more:
                return processed
        # Yield local work; the next watcher tick resumes this proof without
        # another upstream directory read. Every individual transaction stays
        # bounded while small groups finish in the same watcher call.
        with self.store.transaction() as db:
            group = self.store.runtime(db, group_key, {})
            if group.get("phase") == "applying" and group.get("lease_nonce") == nonce:
                group["lease_deadline"] = 0
                self.store.set_runtime(db, group_key, group)
        return processed

    def observe_due(self, *, max_groups: int = 2, stop_event=None) -> int:
        """Called from the existing watcher tick; no new timer or queue."""
        processed = 0
        for _ in range(max(0, min(int(max_groups), 4))):
            if stop_event is not None and stop_event.is_set():
                break
            pending = self._resume_pending()
            if pending is not None:
                processed += self._drain(*pending)
                continue
            marker = self._claim_one()
            if marker is None:
                break
            try:
                observation = self._observe(marker, stop_event)
            except BackgroundReadStopped:
                # No observation occurred. Release only this lease, without
                # recording a provider error or delaying the next startup.
                with self.store.transaction() as db:
                    group = self.store.runtime(db, marker["group_key"], {})
                    if group.get("lease_nonce") == marker["lease_nonce"]:
                        group["seed_key"] = _key(marker["owner"], marker["request_id"])
                        self._end_proof(db, marker["group_key"], group, retry_seed=True)
                break
            except Exception:
                observation = {"state": "unknown", "reason": "observation_failed"}
            processed += self._finish(marker, observation)
        return processed

    def next_due_at(self) -> float | None:
        """Pure local wake hint for the existing watcher, not an action."""
        with self.store.connect() as db:
            db.execute("PRAGMA query_only=ON")
            row = db.execute("SELECT MIN(CASE WHEN "
                             "COALESCE(json_extract(g.value,'$.not_before'),0)>"
                             "json_extract(r.value,'$.next_observe_at') THEN "
                             "json_extract(g.value,'$.not_before') ELSE "
                             "json_extract(r.value,'$.next_observe_at') END) "
                             "FROM task_runtime r LEFT JOIN task_runtime g "
                             "ON g.name=json_extract(r.value,'$.group_key') "
                             "WHERE r.name GLOB ? AND "
                             "COALESCE(json_extract(g.value,'$.lease_deadline'),0)<=?",
                             (PREFIX + "*", float(self.clock()))).fetchone()
            pending = db.execute("SELECT MIN(json_extract(value,'$.lease_deadline')) "
                                 "FROM task_runtime WHERE name GLOB ? AND "
                                 "json_extract(value,'$.phase')='applying'",
                                 (GROUP + "*",)).fetchone()
        due = [float(value) for value in (row[0] if row else None,
                                           pending[0] if pending else None)
               if type(value) in {int, float}]
        return min(due) if due else None
