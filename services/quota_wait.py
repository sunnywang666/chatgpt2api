"""One metadata check per depleted Chat account, independent of queue length."""

from hashlib import sha256
import json
import math

from services.owned_accounts import _parse_observed_at

RECHECK_SECONDS = 30 * 60


def _zero(row, feature, *, allow_read_failure=False):
    counters = [item.get("remaining") for item in row.get("limits_progress") or ()
                if isinstance(item, dict) and item.get("feature_name") == feature]
    return (len(counters) == 1 and type(counters[0]) in (int, float) and counters[0] == 0
            and (allow_read_failure or not row.get("capacity_read_failed_at"))
            and not row.get("capacity_used_since_observation"))


def only_depleted_limits(row, *, allow_read_failure=False):
    limits = row.get("limits_progress") or ()
    return _zero(row, "image_gen", allow_read_failure=allow_read_failure) and all(
        isinstance(item, dict) and item.get("feature_name")
        and _zero(row, item["feature_name"], allow_read_failure=allow_read_failure) for item in limits)


def previous_round_index(prior_rounds):
    """Index active round provenance once, not once per account or request."""
    previous = {}
    for key, value in (prior_rounds or {}).get("groups", {}).items():
        try:
            model, operation, bound, identities = json.loads(key)
            if not isinstance(identities, list) or not isinstance(value, dict):
                continue
            group = previous.setdefault((model, operation, bound), {})
            attempts = value.get("attempts") or {}
            if not isinstance(attempts, dict):
                continue
            for identity in identities:
                if isinstance(identity, str):
                    group.setdefault(identity, []).append(attempts.get(identity))
        except (TypeError, ValueError):
            continue
    return previous


def _attempt_time(value):
    if isinstance(value, dict):
        value = value.get("started_at")
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else -1


def round_unknown(prior_rounds, group, identity, row, *, index=None):
    """A claimed read without a newer capacity receipt stays unknown."""
    index = previous_round_index(prior_rounds) if index is None else index
    for attempt in index.get(group, {}).get(identity, ()):
        if not isinstance(attempt, dict) or attempt.get("outcome") != "unknown":
            continue
        observed = _parse_observed_at(row.get("capacity_observed_at"))
        if (row.get("capacity_read_failed_at") or observed is None
                or observed.timestamp() <= _attempt_time(attempt)):
            return True
    return False


def depleted_checks(snapshot, rows, now, *, groups_out=None, prior_rounds=None):
    """Use the planner's own model, binding and eligibility decisions.
    An unknown balance, a busy account and a disabled account are not zero.
    No new request clock: restart derives the deadline from the observation.
    """
    accounts = {row.get("provider_account_identity"): row for row in rows}
    groups, by_account, by_request = {}, {}, {}
    handled, unknown_groups = set(), set()
    prior_index = previous_round_index(prior_rounds)
    previous = {group: set(members) for group, members in prior_index.items()}
    for request in snapshot.requests:
        if (request.route != "chat" or request.state != "queued" or request.ready_at is None
                or request.ready_at > now or not request.payload_saved or not request.send_count_valid
                or any(need.resource.startswith("product_admission_paused:") for need in request.needs)):
            continue
        group = request.model, request.operation, request.bound_account
        if group not in groups:
            deadlines = {}
            for offer in snapshot.offers:
                if ((offer.route, offer.model, offer.operation) != ("chat", request.model, request.operation)
                        or (request.bound_account and request.bound_account != offer.account)):
                    continue
                row = accounts.get(offer.account)
                if not row or row.get("managed_disabled") or row.get("status") in {"禁用", "异常"}:
                    continue
                blocked = set(offer.ineligible_reasons) - {"model_limit_zero"}
                if row.get("status") == "限流":
                    blocked.discard("account_disabled")
                if blocked & {"catalog_unavailable", "identity_not_unique"}:
                    # Lack of a recent model directory is different from an
                    # explicit "not listed". The ordinary watcher must still run.
                    deadlines.clear()
                    break
                if blocked:
                    continue
                image = request.operation == "image" or request.operation.startswith("image-quota-failover:")
                if request.operation == "image-quota-failover:" + sha256(offer.account.encode()).hexdigest():
                    continue
                feature = "image_gen" if image else request.model
                stamp = _parse_observed_at(row.get("capacity_observed_at"))
                if image and offer.quota_refused_at is not None:
                    # A typed upstream refusal supersedes an older positive
                    # balance. Count once per account, not once per product.
                    base = offer.quota_refused_at
                    if _zero(row, feature) and stamp and stamp.timestamp() <= now:
                        base = max(base, stamp.timestamp())
                    deadlines[offer.account] = base + RECHECK_SECONDS
                    continue
                failed_retry = (bool(row.get("capacity_read_failed_at"))
                                and offer.account in previous.get(group, set())
                                and _zero(row, feature, allow_read_failure=True))
                if (offer.enabled or (not _zero(row, feature) and not failed_retry)
                        or stamp is None or stamp.timestamp() > now):
                    deadlines.clear()
                    break
                if failed_retry or round_unknown(prior_rounds, group, offer.account, row, index=prior_index):
                    unknown_groups.add(group)
                deadlines[offer.account] = stamp.timestamp() + RECHECK_SECONDS
            groups[group] = deadlines
            for account, due in deadlines.items():
                by_account[account] = min(by_account.get(account, due), due)
        if groups[group]:
            handled.add(request.ref)
            if group not in unknown_groups:
                by_request[request.ref] = min(groups[group].values())
            if groups_out is not None:
                entry = groups_out.setdefault(group, {"deadlines": dict(groups[group]), "refs": [], "handled": []})
                entry.setdefault("handled", []).append(request.ref)
                if group not in unknown_groups:
                    entry["refs"].append(request.ref)
    # A missing limit is not a zero. An account eligible for additional
    # work must keep its ordinary health watcher. The dedicated per-model
    # half-hour check remains independent of this decision.
    watch_only = set(by_account)
    for request in snapshot.requests:
        if request.route == "chat" and request.ref not in handled:
            if not request.bound_account:
                watch_only.clear()
                break
            watch_only.discard(request.bound_account)
    return by_account, by_request, frozenset(watch_only)


def round_exclusive(snapshot, groups):
    """Suppress only the ordinary all-features watcher for handled cohorts."""
    watch = {identity for group in groups.values() for identity in group["deadlines"]}
    handled = {ref for group in groups.values() for ref in group.get("handled", group.get("refs", ()))}
    for request in snapshot.requests:
        if request.route == "chat" and request.ref not in handled:
            if not request.bound_account:
                watch.clear()
                break
            watch.discard(request.bound_account)
    return frozenset(watch)


_ROUNDS = "quota_recheck_rounds"


def _group_signature(key):
    try:
        model, operation, bound, identities = json.loads(key)
        if (isinstance(model, str) and isinstance(operation, str)
                and (bound is None or isinstance(bound, str)) and isinstance(identities, list)
                and all(isinstance(value, str) for value in identities)):
            return (model, operation, bound), set(identities)
    except (TypeError, ValueError):
        pass
    return None, set()


def schedule_rounds(store, db, groups, checks, waits, now):
    """Pin each depleted capability and authorization cohort to one round.

    Only the existing task_runtime and writer transaction arbitrate progress.
    A different capability or account pool keeps its own independent round.
    """
    before = store.runtime(db, _ROUNDS, {})
    old_groups = before.get("groups", {})
    old_by_signature = {}
    for old_key, old in old_groups.items():
        signature, members = _group_signature(old_key)
        if signature is not None and isinstance(old, dict):
            old_by_signature.setdefault(signature, []).append((old_key, old, members))
    current, adjusted, refs_due = {}, {}, {}
    work = list(groups.items())
    covered = {identity for _, item in work for identity in item["deadlines"]}
    for identity, due in checks.items():
        if identity not in covered:
            work.append((("additional", identity, None), {"deadlines": {identity: due}, "refs": []}))
    for group, item in work:
        deadlines = item["deadlines"]
        identities = sorted(deadlines)
        if not identities:
            continue
        key = json.dumps([*group, identities], ensure_ascii=True, separators=(",", ":"))
        matching = [(old_key, old) for old_key, old, members in old_by_signature.get(group, ())
                    if members.intersection(identities)]
        candidates = [old.get("due") for _, old in matching if isinstance(old.get("due"), (int, float))]
        due = min(candidates) if candidates else min(deadlines.values())
        attempts = {}
        for _, old in matching:
            for identity, value in (old.get("attempts") or {}).items():
                current_attempt = attempts.get(identity)
                newer = _attempt_time(value) > _attempt_time(current_attempt)
                confirmed_tie = (_attempt_time(value) == _attempt_time(current_attempt)
                                 and isinstance(value, dict) and value.get("outcome") == "confirmed"
                                 and isinstance(current_attempt, dict) and current_attempt.get("outcome") != "confirmed")
                if identity in identities and (newer or confirmed_tie):
                    attempts[identity] = value
        if all(_attempt_time(attempts.get(identity)) >= due for identity in identities):
            due = max(_attempt_time(attempts[identity]) for identity in identities) + RECHECK_SECONDS
        current[key] = {"due": due, "accounts": identities, "attempts": attempts, "active": True}
        group_due = []
        for identity in identities:
            last = _attempt_time(attempts.get(identity))
            when = max(due, last + RECHECK_SECONDS if last >= 0 else due)
            adjusted[identity] = min(adjusted.get(identity, when), when)
            group_due.append(when)
        for ref in item["refs"]:
            refs_due[ref] = min(refs_due.get(ref, min(group_due)), min(group_due))
    changed_waits = {**waits, **refs_due}
    # Keep at most one former superset per live cohort while an account is
    # temporarily absent. Its original due time and attempts let it rejoin
    # without either postponing the round or repeating an account read.
    live_by_signature = {}
    for key in current:
        signature, members = _group_signature(key)
        live_by_signature.setdefault(signature, []).append(members)
    dormant = {}
    for signature, old_entries in old_by_signature.items():
        for old_key, old, members in old_entries:
            if old_key in current:
                continue
            if not any(members.intersection(active_members) and len(members) > len(active_members)
                       for active_members in live_by_signature.get(signature, ())):
                continue
            due = old.get("due")
            if not isinstance(due, (int, float)):
                continue
            prior = dormant.get(signature)
            if prior is None or (due, -len(members)) < (prior[0], -prior[1]):
                dormant[signature] = (due, len(members), old_key, old)
    for _, _, old_key, old in dormant.values():
        current[old_key] = {**old, "active": False}
    after = {"groups": current}
    if before != after and (current or before):
        store.set_runtime(db, _ROUNDS, after)
    return adjusted, changed_waits


def claim_round(store, identity, now):
    """Claim one due account in one cohort; an interrupted attempt stays unknown."""
    with store.transaction() as db:
        state = store.runtime(db, _ROUNDS, {})
        due = []
        for key, group in state.get("groups", {}).items():
            deadline, accounts = group.get("due"), group.get("accounts", ())
            previous = _attempt_time((group.get("attempts") or {}).get(identity))
            if (group.get("active", True) and identity in accounts and isinstance(deadline, (int, float)) and deadline <= now
                    and previous < deadline and (previous < 0 or previous + RECHECK_SECONDS <= now)):
                due.append((deadline, key))
        if not due:
            return False
        _, key = min(due)
        group = state["groups"][key]
        attempts = group.setdefault("attempts", {})
        attempts[identity] = {"started_at": now, "outcome": "unknown"}
        signature, _ = _group_signature(key)
        for other_key, other in state["groups"].items():
            other_signature, _ = _group_signature(other_key)
            if (other_key != key and not other.get("active", True) and other_signature == signature
                    and identity in other.get("accounts", ())):
                other.setdefault("attempts", {})[identity] = {"started_at": now, "outcome": "unknown"}
        if all(_attempt_time(attempts.get(account)) >= group["due"] for account in group["accounts"]):
            group["due"] = max(_attempt_time(attempts[account]) for account in group["accounts"]) + RECHECK_SECONDS
        store.set_runtime(db, _ROUNDS, state)
        return key


def record_round_observation(store, identity, claimed_key, account, now):
    """Reuse a confirmed refresh only for due cohorts of the same pool."""
    if account.get("capacity_read_failed_at") or account.get("capacity_used_since_observation"):
        return
    observed = _parse_observed_at(account.get("capacity_observed_at"))
    if observed is None or observed.timestamp() > now:
        return
    stamp = observed.timestamp()
    with store.transaction() as db:
        state = store.runtime(db, _ROUNDS, {})
        selected = state.get("groups", {}).get(claimed_key)
        if not selected:
            return
        try:
            _model, _operation, selected_bound, _accounts = json.loads(claimed_key)
        except (TypeError, ValueError):
            return
        changed = False
        selected_attempt = (selected.get("attempts") or {}).get(identity)
        selected_feature = ("image_gen" if _operation == "image" or _operation.startswith("image-quota-failover:")
                            else _model)
        counters = [item.get("remaining") for item in account.get("limits_progress") or ()
                    if isinstance(item, dict) and item.get("feature_name") == selected_feature]
        known = (len(counters) == 1 and type(counters[0]) in (int, float)
                 and math.isfinite(counters[0]) and counters[0] >= 0)
        if (known and isinstance(selected_attempt, dict) and selected_attempt.get("outcome") == "unknown"
                and stamp >= _attempt_time(selected_attempt)):
            selected_attempt["outcome"] = "confirmed"
            selected_signature, _ = _group_signature(claimed_key)
            for old_key, old in state.get("groups", {}).items():
                old_signature, _ = _group_signature(old_key)
                old_attempt = (old.get("attempts") or {}).get(identity)
                if (not old.get("active", True) and old_signature == selected_signature
                        and isinstance(old_attempt, dict)
                        and _attempt_time(old_attempt) == _attempt_time(selected_attempt)):
                    old_attempt["outcome"] = "confirmed"
            changed = True
        for key, group in state.get("groups", {}).items():
            if key == claimed_key or group.get("accounts") != selected.get("accounts"):
                continue
            due = group.get("due")
            if not isinstance(due, (int, float)) or not due <= stamp:
                continue
            try:
                model, operation, bound, _accounts = json.loads(key)
            except (TypeError, ValueError):
                continue
            if bound != selected_bound:
                continue
            feature = "image_gen" if operation == "image" or operation.startswith("image-quota-failover:") else model
            if not _zero(account, feature):
                continue
            attempts = group.setdefault("attempts", {})
            if _attempt_time(attempts.get(identity)) >= due:
                continue
            attempts[identity] = {"started_at": stamp, "outcome": "confirmed"}
            if all(_attempt_time(attempts.get(member)) >= due for member in group["accounts"]):
                group["due"] = max(_attempt_time(attempts[member]) for member in group["accounts"]) + RECHECK_SECONDS
            changed = True
        if changed:
            store.set_runtime(db, _ROUNDS, state)
