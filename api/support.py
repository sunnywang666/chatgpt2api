from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
import time

from fastapi import HTTPException, Request

from services.account_service import account_service
from services.account_state_lock import AccountStateBusy, background_read, bounded_maintenance_waits
from services.auth_service import auth_service
from services.config import config

BASE_DIR = Path(__file__).resolve().parents[1]
WEB_DIST_DIR = BASE_DIR / "web_dist"


def extract_bearer_token(authorization: str | None) -> str:
    scheme, _, value = str(authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return ""
    return value.strip()


def _legacy_admin_identity(token: str) -> dict[str, object] | None:
    auth_key = str(config.auth_key or "").strip()
    if auth_key and token == auth_key:
        return {"id": "admin", "name": "管理员", "role": "admin"}
    return None


def require_identity(authorization: str | None, *, request: Request | None = None) -> dict[str, object]:
    # Only the authenticated, allowlisted company ingress sets this state. It
    # is never populated from public client headers or ordinary-key requests.
    if request is not None:
        company_identity = getattr(request.state, "company_identity", None)
        if company_identity is not None:
            return company_identity
    token = extract_bearer_token(authorization)
    try:
        identity = _legacy_admin_identity(token) or auth_service.authenticate(token)
    except Exception:
        raise HTTPException(status_code=503, detail={"code": "KEY_STORAGE_UNAVAILABLE"}) from None
    if identity is None:
        raise HTTPException(status_code=401, detail={"error": "密钥无效或已失效，请重新登录"})
    return identity


def require_auth_key(authorization: str | None) -> None:
    require_identity(authorization)


def require_admin(authorization: str | None) -> dict[str, object]:
    identity = require_identity(authorization)
    if identity.get("role") != "admin":
        raise HTTPException(status_code=403, detail={"error": "需要管理员权限才能执行这个操作"})
    return identity


def pool_observation(read, *args):
    from services.account_request_pacing import AccountRequestDeadlineExceeded
    from services.pool_admission import AccountAuthorityBusy
    try:
        return read(*args)
    except (AccountAuthorityBusy, AccountRequestDeadlineExceeded):
        # A busy account store has no authoritative count. Never advertise zero
        # or a cached number as currently runnable.
        raise HTTPException(503, detail={"code": "ACCOUNT_AUTHORITY_BUSY"}) from None


def read_account_view(read, *args):
    from services.request_context import account_read_window
    with account_read_window():
        return pool_observation(read, *args)


def resolve_image_base_url(request: Request) -> str:
    return config.base_url or f"{request.url.scheme}://{request.headers.get('host', request.url.netloc)}"


def raise_image_quota_error(exc: Exception) -> None:
    message = str(exc)
    if "no available image quota" in message.lower():
        raise HTTPException(status_code=429, detail={"error": "no available image quota"}) from exc
    raise HTTPException(status_code=502, detail={"error": message}) from exc


def sanitize_cpa_pool(pool: dict | None) -> dict | None:
    if not isinstance(pool, dict):
        return None
    return {key: value for key, value in pool.items() if key != "secret_key"}


def sanitize_cpa_pools(pools: list[dict]) -> list[dict]:
    return [sanitized for pool in pools if (sanitized := sanitize_cpa_pool(pool)) is not None]


def sanitize_sub2api_server(server: dict | None) -> dict | None:
    if not isinstance(server, dict):
        return None
    sanitized = {key: value for key, value in server.items() if key not in {"password", "api_key"}}
    sanitized["has_api_key"] = bool(str(server.get("api_key") or "").strip())
    return sanitized


def sanitize_sub2api_servers(servers: list[dict]) -> list[dict]:
    return [sanitized for server in servers if (sanitized := sanitize_sub2api_server(server)) is not None]


def start_limited_account_watcher(stop_event: Event) -> Thread:
    interval_seconds = config.refresh_account_interval_minute * 60

    def refresh_due_accounts() -> None:
        if stop_event.is_set():
            return
        try:
            with bounded_maintenance_waits():
                limited_tokens = account_service.list_limited_tokens()
                normal_tokens = account_service.list_normal_tokens()
                expiring_tokens = account_service.list_expiring_access_tokens()
                keepalive_tokens = account_service.list_refresh_token_keepalive_tokens()
                routine = account_service.automatic_refresh_candidates([*limited_tokens, *normal_tokens])
                tokens = list(dict.fromkeys([*routine, *expiring_tokens]))
                expiring_token_set = set(expiring_tokens)
                keepalive_tokens = [token for token in keepalive_tokens if token not in expiring_token_set]
                if tokens and not stop_event.is_set():
                    print(
                        "[account-watcher] checking "
                        f"{len(limited_tokens)} limited accounts, "
                        f"{len(normal_tokens)} normal accounts, "
                        f"{len(expiring_tokens)} expiring access tokens"
                    )
                    background_read(account_service.refresh_accounts, stop_event)(tokens)
                if keepalive_tokens and not stop_event.is_set():
                    print(f"[account-watcher] keepalive {len(keepalive_tokens)} refresh tokens")
                    result = account_service.keepalive_refresh_tokens(keepalive_tokens, stop_event=stop_event)
                    if result.get("errors"):
                        print(f"[account-watcher] keepalive errors: {result['errors']}")
        except AccountStateBusy:
            if not stop_event.is_set():
                print("[account-watcher] account state busy")
        except Exception as exc:
            print(f"[account-watcher] account refresh failed {exc}")

    def worker() -> None:
        # The original observation clock must run even during a slow refresh
        # or a late receipt commit. Never queue a second refresh behind one.
        next_account_refresh_at = 0.0
        refreshing = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="account-refresh") as executor:
            while not stop_event.is_set():
                next_watch_due = None
                now = time.time()
                if now >= next_account_refresh_at and (refreshing is None or refreshing.done()):
                    next_account_refresh_at = now + interval_seconds
                    refreshing = executor.submit(refresh_due_accounts)
                try:
                    # Only explicitly registered original listing requests enter
                    # this bounded, leased, no-send observation lane. It never
                    # invokes refresh_accounts or the owner account-management API.
                    from services.text_task_service import text_task_service
                    text_task_service.eligibility_watch.observe_due(max_groups=2, stop_event=stop_event)
                    if stop_event.is_set():
                        break
                    next_watch_due = text_task_service.eligibility_watch.next_due_at()
                except Exception as exc:
                    print(f"[account-watcher] fail {exc}")
                now = time.time()
                # At most a ten-second local metadata wake discovers a newly
                # registered request in another worker process. A real upstream
                # Retry-After can therefore be honored without refreshing every
                # account or sending any product message.
                wait = (10.0 if refreshing is not None and not refreshing.done() else
                        min(10.0, max(1.0, next_account_refresh_at - now)))
                if next_watch_due is not None:
                    wait = min(wait, max(1.0, next_watch_due - now))
                stop_event.wait(wait)

    thread = Thread(target=worker, name="account-watcher", daemon=True)
    thread.start()
    return thread


def resolve_web_asset(requested_path: str) -> Path | None:
    if not WEB_DIST_DIR.exists():
        return None
    clean_path = requested_path.strip("/")
    base_dir = WEB_DIST_DIR.resolve()
    candidates = [base_dir / "index.html"] if not clean_path else [
        base_dir / Path(clean_path),
        base_dir / clean_path / "index.html",
        base_dir / f"{clean_path}.html",
    ]
    for candidate in candidates:
        try:
            candidate.resolve().relative_to(base_dir)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None
