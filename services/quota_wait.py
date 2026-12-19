"""One metadata check per depleted Chat account, independent of queue length."""

from hashlib import sha256

from services.owned_accounts import _parse_observed_at

RECHECK_SECONDS = 30 * 60


def _zero(row, feature):
    counters = [item.get("remaining") for item in row.get("limits_progress") or ()
                if isinstance(item, dict) and item.get("feature_name") == feature]
    return (len(counters) == 1 and type(counters[0]) in (int, float) and counters[0] == 0
            and not row.get("capacity_read_failed_at") and not row.get("capacity_used_since_observation"))


def only_depleted_limits(row):
    limits = row.get("limits_progress") or ()
    return _zero(row, "image_gen") and all(isinstance(item, dict) and item.get("feature_name")
                                and _zero(row, item["feature_name"]) for item in limits)


def depleted_checks(snapshot, rows, now):
    """Use the planner's own model, binding and eligibility decisions.
    An unknown balance, a busy account and a disabled account are not zero.
    No new request clock: restart derives the deadline from the observation.
    """
    accounts = {row.get("provider_account_identity"): row for row in rows}
    groups, by_account, by_request = {}, {}, {}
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
                if (offer.enabled or not _zero(row, feature) or stamp is None or stamp.timestamp() > now):
                    deadlines.clear()
                    break
                deadlines[offer.account] = stamp.timestamp() + RECHECK_SECONDS
            groups[group] = deadlines
            for account, due in deadlines.items():
                by_account[account] = min(by_account.get(account, due), due)
        if groups[group]:
            by_request[request.ref] = min(groups[group].values())
    # A missing limit is not a zero. An account eligible for additional
    # work must keep its ordinary health watcher. The dedicated per-model
    # half-hour check remains independent of this decision.
    watch_only = set(by_account)
    for request in snapshot.requests:
        if request.route == "chat" and request.ref not in by_request:
            if not request.bound_account:
                watch_only.clear()
                break
            watch_only.discard(request.bound_account)
    return by_account, by_request, frozenset(watch_only)
