"""Bounded, no-send observation of one registered listing account/model.

The original request and its retained input remain authoritative.  A watch
only exposes a new eligibility revision; the workbench decides whether its
original job may run another CHECK.  Neither registration nor the watcher
creates a child request or sends a product message.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone

from services.conversation_binding_service import ConversationBindingError
from services.product_work import admission_control
from services.task_store import TaskStore

PREFIX = "eligibility_watch:request:"
GROUP = "eligibility_watch:group:"
LEASE_SECONDS = 300.0
TECHNICAL_BACKOFF_SECONDS = 300.0
MAX_DUE_PER_TICK = 8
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
                              (PREFIX + "*", now, now, now, MAX_DUE_PER_TICK)).fetchall()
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
                                     account_identity=marker["account_identity"], model=marker["model"])
                        self.store.set_runtime(db, marker["group_key"], group)
                        marker.update(lease_nonce=nonce, lease_deadline=now + LEASE_SECONDS,
                                      control_version=admission_control(parent)["version"],
                                      next_observe_at=now + LEASE_SECONDS)
                        self.store.set_runtime(db, name, marker)
                        return marker
                if (marker["state"], marker.get("reason")) != before:
                    marker["version"] += 1
                self.store.set_runtime(db, name, marker)
        return None

    def _observe(self, marker):
        from services.account_service import account_service
        from services.model_service import model_catalog_service
        snapshot = account_service.inspect_bound_chat_for_watch(
            marker["binding_id"], marker["account_identity"], marker["model"])
        reason = snapshot["reason"]
        if reason == "account_refresh_required":
            refresh = account_service.refresh_bound_chat_for_watch(
                marker["binding_id"], marker["account_identity"], snapshot["revision"])
            if refresh["state"] != "observed":
                return refresh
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
            return {"state": "unknown", "reason": reason, "retry_after": retry}
        if reason in _OWNER_REASONS:
            return {"state": "owner_required", "reason": reason}
        if reason in _MIGRATION_REASONS:
            return {"state": "blocked", "reason": reason}
        if reason != "ready":
            return {"state": "unknown", "reason": reason}
        token = account_service._bound_chat_token_for_watch(
            marker["binding_id"], marker["account_identity"], snapshot["revision"])
        if not token:
            return {"state": "unknown", "reason": "account_identity_changed"}
        result = model_catalog_service.observe_bound_model_for_watch(
            token, marker["account_identity"], marker["model"])
        return {**result, "credential_revision": snapshot["revision"]}

    def _finish(self, marker, observation):
        from services.account_service import account_service
        from services.text_account_handoff import original_bound_model_eligibility
        now = float(self.clock())
        with self.store.transaction() as db:
            group = self.store.runtime(db, marker["group_key"], {})
            if group.get("lease_nonce") != marker["lease_nonce"]:
                return 0
            # One verified physical-account/model observation is shared with
            # all due originals; each original is fenced independently below.
            rows = db.execute("SELECT name,value FROM task_runtime WHERE name GLOB ? AND "
                              "json_extract(value,'$.group_key')=? AND "
                              "(name=? OR json_extract(value,'$.next_observe_at')<=?) "
                              "ORDER BY CASE WHEN name=? THEN 0 ELSE 1 END, "
                              "json_extract(value,'$.next_observe_at') LIMIT ?",
                              (PREFIX + "*", marker["group_key"],
                               _key(marker["owner"], marker["request_id"]), now,
                               _key(marker["owner"], marker["request_id"]),
                               MAX_DUE_PER_TICK)).fetchall()
            count = 0
            for name, raw in rows:
                current = json.loads(raw)
                if current["state"] not in {"watching", "suspended"}:
                    continue
                if (name != _key(marker["owner"], marker["request_id"])
                        and observation.get("reason") in {"binding_unavailable", "account_identity_changed"}):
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
                        elif (observation.get("credential_revision")
                                and snapshot["revision"] != observation["credential_revision"]):
                            state, reason, due = "watching", "credential_changed", now + TECHNICAL_BACKOFF_SECONDS
                        elif observation["state"] in {"unknown", "owner_required"}:
                            state = "owner_required" if observation["state"] == "owner_required" else "watching"
                            reason = observation["reason"]
                            due = None if state == "owner_required" else now + TECHNICAL_BACKOFF_SECONDS
                            retry = observation.get("retry_after")
                            if isinstance(retry, (float, int)) and not isinstance(retry, bool) and retry >= 0:
                                # An explicit upstream Retry-After controls
                                # this read; do not replace 7 seconds by our
                                # unrelated five-minute transport backoff.
                                due = now + max(1.0, float(retry))
                        else:
                            eligibility = original_bound_model_eligibility(original)
                            reason = eligibility["reason"]
                            state = ("ready" if eligibility["state"] == "eligible" else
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
            # A real upstream 429 applies to the physical account/model, not
            # only to the first product that happened to claim the observation.
            # Keep the deadline even if another marker is registered later.
            retry = observation.get("retry_after")
            if (observation.get("reason") in {"catalog_rate_limited", "rate_limited"}
                    and isinstance(retry, (int, float)) and not isinstance(retry, bool)
                    and retry >= 0):
                group["not_before"] = max(float(group.get("not_before") or 0),
                                          now + max(1.0, float(retry)))
            group.update(lease_nonce=None, lease_deadline=0,
                         account_identity=marker["account_identity"], model=marker["model"])
            self.store.set_runtime(db, marker["group_key"], group)
            return count

    def observe_due(self, *, max_groups: int = 2) -> int:
        """Called from the existing watcher tick; no new timer or queue."""
        processed = 0
        for _ in range(max(0, min(int(max_groups), 4))):
            marker = self._claim_one()
            if marker is None:
                break
            try:
                observation = self._observe(marker)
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
        return float(row[0]) if row and isinstance(row[0], (int, float)) else None
