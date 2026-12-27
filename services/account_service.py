from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from typing import Any
from urllib.parse import urlencode

from services.config import config
from services.request_context import bounded_lock, operation_remaining
from services.account_state_lock import (
    AccountStateBusy, AccountStateLock, background_read, bounded_maintenance_waits, maintenance_entry,
)
from services.log_service import (
    LOG_TYPE_ACCOUNT,
    log_service,
)
from services.storage.base import AccountCommitUncertain, StorageBackend
from utils.helper import anonymize_token, is_codex_image_model, split_image_model


def read_account_snapshot(accounts):
    # Only the account read has this budget. Catalog refresh, model projection
    # and database queries must not consume the next lock attempt's allowance.
    from services.request_context import account_read_window
    with account_read_window():
        return accounts.list_accounts()


class CodexAuthorizationAttachError(ValueError):
    """Safe, caller-facing classification for rejected Codex attachments."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class AccountService:
    """账号池服务，使用 token -> account 的 dict 保存账号。"""

    _NEW_ACCOUNT_INVALID_GRACE_SECONDS = 10 * 60
    _INVALID_CONFIRM_SECONDS = 30
    _ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 24 * 60 * 60
    _REFRESH_TOKEN_KEEPALIVE_SECONDS = 3 * 24 * 60 * 60
    _REFRESH_TOKEN_KEEPALIVE_ERROR_BACKOFF_SECONDS = 6 * 60 * 60
    _REFRESH_TOKEN_KEEPALIVE_BATCH_SIZE = 3
    _TOKEN_REFRESH_ERROR_BACKOFF_SECONDS = 5 * 60
    _OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
    _OAUTH_CLIENT_ID = "app_2SKx67EdpoN0G6j64rFvigXD"
    _CODEX_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
    _OAUTH_USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/145.0.0.0 Safari/537.36"
    )

    # 刷新进度追踪
    _refresh_progress: dict[str, dict] = {}
    _refresh_progress_lock = Lock()
    # 重新登录进度追踪
    _relogin_progress: dict[str, dict] = {}
    _relogin_progress_lock = Lock()

    def __init__(self, storage_backend: StorageBackend):
        self.storage = storage_backend
        file_path = getattr(storage_backend, "file_path", None)
        self._lock = AccountStateLock(self, file_path.with_suffix(file_path.suffix + ".pool-lock") if isinstance(file_path, Path) else None)
        self._token_refresh_lock = Lock()
        self._image_slot_condition = Condition(self._lock)
        self._index = 0
        self._accounts = self._load_accounts()
        self._image_inflight: dict[str, int] = {}
        self._conversation_binding_locks: dict[str, Lock] = {}
        self._token_aliases: dict[str, str] = {}
        self._pool_refresh_lock = Lock()
        self._capacity_wake = None
        self._quota_watch_held = None
        self._pool_refreshes: dict[str, tuple[tuple[tuple[str, ...], bool], Future]] = {}
        self._cumulative_total = self._load_cumulative_total()

    def bind_capacity_watcher(self, wake, held):
        self._capacity_wake, self._quota_watch_held = wake, held

    def automatic_refresh_candidates(self, tokens):
        # Only the general background poll yields to the dedicated depleted
        # account clock. Expiring credentials and explicit reads remain live.
        if self._quota_watch_held is None:
            return tokens
        from services.quota_wait import only_depleted_limits
        with maintenance_entry(self._lock):
            return [token for token in tokens if (row := self._accounts.get(token)) and not (
                self._quota_watch_held(self._stable_account_identity(row))
                and only_depleted_limits(row, allow_read_failure=True))]

    def admission_transaction(self):
        return self._lock

    def admission_accounts(self) -> list[dict]:
        """Read-only internal view; old Codex-only rows need no image binding."""
        return [{**account, "provider_account_identity": self._stable_account_identity(account)}
                for account in self._accounts.values()]

    @classmethod
    def _stable_account_identity(cls, account: dict) -> str:
        # Keep all issued identities. Until the first ordinary binding save,
        # derive the same opaque identity from the existing, rotation-stable
        # pool ref. Reading resources must not mutate the account authority.
        return str(account.get("provider_account_identity") or "").strip() or "account_" + cls.pool_account_ref(account)[4:]

    def resolve_public_chat_account(self, account_ref: str) -> str:
        """Resolve only the canonical pool ref, without probing or selecting a fallback."""
        from services.conversation_binding_service import ConversationBindingError
        if not isinstance(account_ref, str) or not re.fullmatch(r"car_[A-Za-z0-9_-]{43}", account_ref):
            raise ConversationBindingError("invalid account reference", code="CHAT_ACCOUNT_REF_INVALID")
        with self._lock:
            matches = [account for account in self._accounts.values()
                       if self.pool_account_ref(account) == account_ref]
            if not matches:
                raise ConversationBindingError("account reference not found", code="CHAT_ACCOUNT_NOT_FOUND")
            identity = self._stable_account_identity(matches[0])
            if len(matches) != 1 or sum(self._stable_account_identity(a) == identity
                                        for a in self._accounts.values()) != 1:
                raise ConversationBindingError("account reference is ambiguous", code="CHAT_ACCOUNT_AMBIGUOUS")
            return identity

    def resolve_image_account(self, account_ref: str) -> str:
        from services.conversation_binding_service import ConversationBindingError
        from services.image_thread import ImageThreadError
        try:
            return self.resolve_public_chat_account(account_ref)
        except ConversationBindingError as exc:
            codes = {"CHAT_ACCOUNT_REF_INVALID": ("IMAGE_ACCOUNT_REF_INVALID", 400),
                     "CHAT_ACCOUNT_NOT_FOUND": ("IMAGE_ACCOUNT_NOT_FOUND", 404),
                     "CHAT_ACCOUNT_AMBIGUOUS": ("IMAGE_ACCOUNT_AMBIGUOUS", 409)}
            code, status = codes[exc.code]
            raise ImageThreadError(code, status=status) from None

    @staticmethod
    def image_account_capacity(account: dict, model: str = "gpt-image-2") -> int:
        from services.owned_accounts import image_dispatch_capacity
        return image_dispatch_capacity(account, model)

    def require_image_account(self, access_token: str, model: str, *, expected_identity: str | None = None) -> dict:
        """Recheck the exact account before execution; never select another one."""
        with self._lock:
            token = self._resolve_access_token_locked(access_token)
            account = self._accounts.get(token) or {}
            identity = self._stable_account_identity(account)
            if (expected_identity and identity != expected_identity
                    or sum(self._stable_account_identity(a) == identity for a in self._accounts.values()) != 1
                    or self.image_account_capacity(account, model) <= 0):
                raise RuntimeError("selected image account capability is unavailable")
            return dict(account)

    def refresh_image_capability(self, account_ref: str, *, deadline=None, before_read=None) -> None:
        # Existing protected metadata readers; no model execution is a probe.
        with self._lock:
            _, account = self._pool_account_locked(account_ref)
            source = account.get("source_type")
        if source in {None, "web", "oauth_login", "password"}:
            self._refresh_pool_chat(account_ref, deadline=deadline, before_read=before_read)
        elif source == "codex":
            self.refresh_pool_account(account_ref, routes=["codex"], stale_only=True)

    def admission_binding(self, account_identity: str) -> str:
        """Bind the selected original account without selecting/probing again."""
        with self._lock:
            matches = [token for token, account in self._accounts.items()
                       if self._stable_account_identity(account) == account_identity]
            if len(matches) != 1:
                raise RuntimeError("admission account identity is ambiguous")
            account = self._accounts[matches[0]]
            bindings = list(account.get("conversation_binding_ids") or [])
            legacy = str(account.get("conversation_binding_id") or "")
            return legacy or (bindings[0] if bindings else self._conversation_binding_for_token_locked(matches[0]))

    def conversation_binding_lock(self, binding_id: str, client_conversation_id: str = "") -> Lock:
        expected = str(binding_id or "").strip()
        if not expected:
            raise RuntimeError("conversation binding unavailable: binding id is required")
        conversation_key = str(client_conversation_id or "").strip()
        lock_key = f"{expected}:{conversation_key}" if conversation_key else expected
        with bounded_lock(self._lock, stop_preparation=True):
            return self._conversation_binding_locks.setdefault(lock_key, Lock())

    def _get_cumulative_file(self) -> Path:
        from services.config import DATA_DIR
        return DATA_DIR / ".cumulative_total"

    def _load_cumulative_total(self) -> int:
        try:
            f = self._get_cumulative_file()
            if f.exists():
                return int(f.read_text().strip())
        except Exception:
            pass
        return len(self._accounts)

    def _save_cumulative_total(self) -> None:
        try:
            self._get_cumulative_file().write_text(str(self._cumulative_total))
        except Exception:
            pass

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _decode_jwt_payload(token: str) -> dict:
        try:
            payload = str(token or "").split(".")[1]
            payload += "=" * ((4 - len(payload) % 4) % 4)
            import base64
            import json
            data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _parse_time(value: object) -> datetime | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            try:
                parsed = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
            except Exception:
                return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _timestamp_to_iso(value: object) -> str:
        try:
            ts = int(value)
        except (TypeError, ValueError):
            return ""
        tz = timezone(timedelta(hours=8))
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(tz).isoformat()

    def _load_accounts(self) -> dict[str, dict]:
        accounts = self.storage.load_accounts()
        return {
            normalized["access_token"]: normalized
            for item in accounts
            if (normalized := self._normalize_account(item)) is not None
        }

    def _save_accounts(self) -> None:
        if getattr(self, "_account_commit_uncertain", False):
            raise AccountCommitUncertain("account commit outcome requires readback")
        intended = list(self._accounts.values())
        try:
            self.storage.save_accounts(intended)
        except AccountCommitUncertain:
            self._account_commit_uncertain = True
            try:
                observed = self.storage.confirm_accounts_commit()
            except Exception:
                raise AccountCommitUncertain("account commit outcome requires readback") from None
            if observed != intended:
                raise AccountCommitUncertain("account commit outcome requires readback") from None
            # Equality alone is insufficient: confirm_accounts_commit also
            # settles filesystem durability before returning this snapshot.
            self._account_commit_uncertain = False
        self._lock.account_file_saved()

    @staticmethod
    def _is_image_account_available(account: dict) -> bool:
        return isinstance(account, dict) and AccountService.image_account_capacity(account) > 0

    @classmethod
    def _account_matches_plan_type(cls, account: dict, plan_type: str | None = None) -> bool:
        if not plan_type:
            return True
        normalized_plan = cls._normalize_account_type(plan_type)
        normalized_account = cls._normalize_account_type(account.get("type"))
        if not normalized_plan or not normalized_account:
            return False
        return normalized_plan.lower() == normalized_account.lower()

    @classmethod
    def _account_matches_source_type(cls, account: dict, source_type: str | None = None) -> bool:
        if not source_type:
            return True
        return cls._normalize_source_type(account.get("source_type")) == cls._normalize_source_type(source_type)

    @classmethod
    def _account_matches_any_plan_type(cls, account: dict, plan_types: set[str] | tuple[str, ...] | None = None) -> bool:
        if not plan_types:
            return True
        normalized_account = cls._normalize_account_type(account.get("type"))
        normalized_plans = {
            normalized
            for plan_type in plan_types
            if (normalized := cls._normalize_account_type(plan_type))
        }
        return bool(normalized_account and normalized_account in normalized_plans)

    @staticmethod
    def _normalize_source_type(value: object) -> str:
        return str(value or "web").strip().lower() or "web"

    @staticmethod
    def _normalize_account_type(value: object) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        key = raw.lower().replace("-", "_").replace(" ", "_")
        compact = key.replace("_", "")
        aliases = {
            "free": "free",
            "plus": "Plus",
            "pro": "Pro",
            "prolite": "ProLite",
            "team": "Team",
            "business": "Team",
            "enterprise": "Enterprise",
        }
        return aliases.get(compact) or aliases.get(key) or raw

    def _search_account_type(self, payload: object) -> str | None:
        if isinstance(payload, dict):
            for key in ("plan_type", "account_plan", "account_type", "subscription_type", "type"):
                plan = self._normalize_account_type(payload.get(key))
                if plan:
                    return plan
            for value in payload.values():
                plan = self._search_account_type(value)
                if plan:
                    return plan
        elif isinstance(payload, list):
            for value in payload:
                plan = self._search_account_type(value)
                if plan:
                    return plan
        return None

    def _normalize_account(self, item: dict) -> dict | None:
        if not isinstance(item, dict):
            return None
        access_token = item.get("access_token") or item.get("accessToken") or ""
        if not access_token:
            return None
        normalized = dict(item)
        normalized.pop("accessToken", None)
        normalized["access_token"] = access_token
        if str(normalized.get("type") or "").strip().lower() == "codex":
            normalized["export_type"] = "codex"
            normalized.pop("type", None)
        normalized["type"] = normalized.get("type") or "free"
        normalized["status"] = "禁用" if normalized.get("managed_disabled") else normalized.get("status") or "正常"
        quota = normalized.get("quota")
        normalized["quota"] = max(0, int(quota)) if quota is not None else None
        normalized["email"] = normalized.get("email") or None
        normalized["user_id"] = normalized.get("user_id") or None
        normalized["proxy"] = str(normalized.get("proxy") or "").strip()
        source_type = normalized.get("source_type")
        if not source_type and str(normalized.get("export_type") or "").strip().lower() == "codex":
            source_type = "codex"
        normalized["source_type"] = self._normalize_source_type(source_type)
        limits_progress = normalized.get("limits_progress")
        normalized["limits_progress"] = limits_progress if isinstance(limits_progress, list) else []
        normalized["default_model_slug"] = normalized.get("default_model_slug") or None
        normalized["restore_at"] = normalized.get("restore_at") or None
        normalized["success"] = int(normalized.get("success") or 0)
        normalized["fail"] = int(normalized.get("fail") or 0)
        normalized["invalid_count"] = int(normalized.get("invalid_count") or 0)
        normalized["last_used_at"] = normalized.get("last_used_at")
        normalized["last_invalid_at"] = normalized.get("last_invalid_at") or None
        normalized["last_refresh_error"] = normalized.get("last_refresh_error") or None
        normalized["last_refresh_error_at"] = normalized.get("last_refresh_error_at") or None
        normalized["last_token_refresh_at"] = normalized.get("last_token_refresh_at") or None
        normalized["last_token_refresh_error"] = normalized.get("last_token_refresh_error") or None
        normalized["last_token_refresh_error_at"] = normalized.get("last_token_refresh_error_at") or None
        raw_codex_credentials = normalized.get("codex_credentials")
        if isinstance(raw_codex_credentials, dict):
            normalized["codex_credentials"] = {
                key: str(raw_codex_credentials.get(key) or "").strip()
                for key in ("access_token", "refresh_token", "id_token", "account_id")
            }
        elif "codex_credentials" in normalized:
            # Presence is meaningful: an invalid persisted attachment must not
            # silently fall back to the primary Chat authorization.
            normalized["codex_credentials"] = {}
        normalized["last_codex_token_refresh_at"] = normalized.get("last_codex_token_refresh_at") or None
        normalized["last_codex_token_refresh_error"] = normalized.get("last_codex_token_refresh_error") or None
        normalized["last_codex_token_refresh_error_at"] = normalized.get("last_codex_token_refresh_error_at") or None
        normalized["managed_pool_account_ref"] = self.pool_account_ref(normalized)
        normalized["created_at"] = normalized.get("created_at") or AccountService._now()
        return normalized

    @staticmethod
    def _validated_workspace_id(value: object) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        try:
            return str(uuid.UUID(raw))
        except (ValueError, TypeError, AttributeError):
            return None

    @classmethod
    def _jwt_subject(cls, token: object) -> str:
        return str(cls._decode_jwt_payload(str(token or "")).get("sub") or "").strip()

    @classmethod
    def _jwt_workspace_ids(cls, *tokens: object) -> set[str]:
        result: set[str] = set()
        for token in tokens:
            payload = cls._decode_jwt_payload(str(token or ""))
            claim = payload.get("https://api.openai.com/auth")
            if not isinstance(claim, dict):
                continue
            raw = str(claim.get("chatgpt_account_id") or "").strip()
            if raw:
                parsed = cls._validated_workspace_id(raw)
                if parsed is None:
                    raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
                result.add(parsed)
        return result

    @classmethod
    def _jwt_chat_user_ids(cls, *tokens: object) -> set[str]:
        result: set[str] = set()
        for token in tokens:
            claim = cls._decode_jwt_payload(str(token or "")).get("https://api.openai.com/auth")
            if isinstance(claim, dict):
                for key in ("chatgpt_user_id", "user_id"):
                    value = str(claim.get(key) or "").strip()
                    if value:
                        result.add(value)
        return result

    @classmethod
    def _validated_codex_credentials(cls, payload: object) -> dict[str, str]:
        if not isinstance(payload, dict):
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        credentials = {
            key: str(payload.get(key) or "").strip()
            for key in ("access_token", "refresh_token", "id_token", "account_id")
        }
        if not all(credentials.values()):
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        access_sub = cls._jwt_subject(credentials["access_token"])
        id_sub = cls._jwt_subject(credentials["id_token"])
        if not access_sub or not id_sub or access_sub != id_sub:
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        account_id = cls._validated_workspace_id(credentials["account_id"])
        if account_id is None:
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        claimed_ids = cls._jwt_workspace_ids(credentials["access_token"], credentials["id_token"])
        if claimed_ids and claimed_ids != {account_id}:
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        credentials["account_id"] = account_id
        return credentials

    @classmethod
    def _codex_identity(cls, credentials: dict[str, str]) -> tuple[str, str]:
        return cls._jwt_subject(credentials.get("access_token")), str(credentials.get("account_id") or "")

    @classmethod
    def _account_identity(cls, account: dict) -> tuple[str, str] | None:
        subject = cls._jwt_subject(account.get("access_token"))
        id_subject = cls._jwt_subject(account.get("id_token"))
        account_id = cls._validated_workspace_id(account.get("account_id"))
        if not subject or not account_id or (id_subject and id_subject != subject):
            return None
        try:
            claimed_ids = cls._jwt_workspace_ids(account.get("access_token"), account.get("id_token"))
        except CodexAuthorizationAttachError:
            return None
        if claimed_ids and claimed_ids != {account_id}:
            return None
        return subject, account_id

    @classmethod
    def _verified_chat_info(cls, access_token: str, *, deadline=None, before_read=None) -> tuple[tuple[str, str], dict]:
        """Read the real Chat principal without trusting submitted JWT claims."""
        from services.openai_backend_api import OpenAIBackendAPI
        from services.request_context import AdmissionLost

        backend = None
        try:
            backend = OpenAIBackendAPI(access_token)
            backend.metadata_deadline = deadline
            backend.metadata_before_send = before_read
            info = backend.get_user_info()
        except AdmissionLost:
            raise
        except Exception:
            raise CodexAuthorizationAttachError("chat_authorization_upstream_unverified") from None
        finally:
            if backend is not None:
                backend.close()
        subject = str(info.get("user_id") or "").strip() if isinstance(info, dict) else ""
        workspace = cls._validated_workspace_id(info.get("account_id")) if isinstance(info, dict) else None
        if not subject or workspace is None:
            raise CodexAuthorizationAttachError("chat_authorization_upstream_unverified")
        return (subject, workspace), info

    def _verified_chat_import_material(
        self, payload: dict, source_type: str, previous: dict | None,
        identity_hint: tuple[str, str] | None, *, verified_oauth: bool = False,
        observation: tuple[str, tuple[str, str], dict] | None = None,
    ) -> tuple[dict[str, str], tuple[str, str], dict]:
        """Authenticate new Chat material before it can create or rekey a row."""
        submitted_token = str(payload.get("access_token") or "").strip()
        replacement = {"access_token": submitted_token}
        if payload.get("refresh_token"):
            replacement["refresh_token"] = str(payload["refresh_token"]).strip()
        submitted_id = str(payload.get("id_token") or "").strip()
        claimed_subjects = {
            value for value in (
                self._jwt_subject(submitted_token), self._jwt_subject(submitted_id)
            ) if value
        }
        claimed_workspaces = self._jwt_workspace_ids(submitted_token, submitted_id)
        supplied_workspace = str(payload.get("account_id") or "").strip()
        if supplied_workspace:
            parsed_workspace = self._validated_workspace_id(supplied_workspace)
            if parsed_workspace is None:
                raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
            claimed_workspaces.add(parsed_workspace)
        if len(claimed_subjects) > 1 or len(claimed_workspaces) > 1:
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")

        stored_refresh = str(previous.get("refresh_token") or "").strip() if previous else ""
        attached = previous.get("codex_credentials") if previous else None
        attached_refresh = str(attached.get("refresh_token") or "").strip() if isinstance(attached, dict) else ""
        submitted_refresh = replacement.get("refresh_token", "")
        if submitted_refresh and attached_refresh == submitted_refresh and stored_refresh != submitted_refresh:
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        if verified_oauth and submitted_id:
            replacement["id_token"] = submitted_id
        if submitted_refresh and stored_refresh != submitted_refresh and not verified_oauth:
            try:
                refreshed = self._request_access_token_refresh(
                    submitted_refresh, {"source_type": source_type}, timeout=20,
                )
            except Exception:
                raise CodexAuthorizationAttachError("chat_authorization_refresh_unverified") from None
            replacement["access_token"] = str(refreshed.get("access_token") or "").strip()
            replacement["refresh_token"] = str(refreshed.get("refresh_token") or "").strip()
            if refreshed.get("id_token"):
                replacement["id_token"] = str(refreshed["id_token"]).strip()
        # Submitted ID claims constrain identity matching but never authorize
        # persistence. Only an official exchange can supply a new ID token;
        # _apply_refreshed_tokens retains an existing trusted ID if absent.

        access_subject = self._jwt_subject(replacement["access_token"])
        id_subject = self._jwt_subject(replacement.get("id_token") or (previous or {}).get("id_token"))
        effective_workspaces = self._jwt_workspace_ids(
            replacement["access_token"], replacement.get("id_token") or (previous or {}).get("id_token")
        )
        if (access_subject and id_subject and access_subject != id_subject) or len(effective_workspaces) > 1:
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        if observation is not None and observation[0] == replacement["access_token"]:
            chat_identity, info = observation[1:]
        else:
            chat_identity, info = self._verified_chat_info(replacement["access_token"])
        # OAuth sub and /backend-api/me.id belong to different namespaces.
        # The protected read authenticates the bearer; compare its Chat claims
        # to me.id and its OAuth subject only to other OAuth subjects.
        chat_claims = self._jwt_chat_user_ids(
            submitted_token, submitted_id, replacement["access_token"], replacement.get("id_token"),
        )
        if (chat_claims and chat_claims != {chat_identity[0]}
                or info.get("user_id") and str(info["user_id"]).strip() != chat_identity[0]
                or info.get("account_id") and self._validated_workspace_id(info["account_id"]) != chat_identity[1]):
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        authenticated_subject = access_subject or self._jwt_subject(replacement.get("id_token"))
        verified_identity = (authenticated_subject or chat_identity[0], chat_identity[1])
        if (identity_hint is not None and verified_identity != identity_hint
                or claimed_subjects and claimed_subjects != {verified_identity[0]}
                or claimed_workspaces and claimed_workspaces != {verified_identity[1]}
                or access_subject and access_subject != verified_identity[0]
                or authenticated_subject and id_subject and id_subject != authenticated_subject
                or effective_workspaces and effective_workspaces != {verified_identity[1]}):
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        if (previous and self._chat_authorization_saved(previous)
                and previous.get("capacity_observed_at")
                and previous.get("user_id") and str(previous["user_id"]).strip() != chat_identity[0]):
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        return replacement, verified_identity, info

    @staticmethod
    def _authorization_ref(subject: str, account_id: str) -> str:
        material = f"codex-authorization:v1\0{subject}\0{account_id}".encode("utf-8")
        return "car_" + base64.urlsafe_b64encode(hashlib.sha256(material).digest()).decode("ascii").rstrip("=")

    @classmethod
    def codex_authorization_ref(cls, account: dict) -> str | None:
        identity = cls._account_identity(account)
        return cls._authorization_ref(*identity) if identity else None

    @classmethod
    def pool_account_ref(cls, account: dict) -> str:
        persisted = str(account.get("managed_pool_account_ref") or "").strip()
        if persisted.startswith("car_") and len(persisted) == 47:
            return persisted
        identity = cls._account_identity(account)
        if identity is None:
            subject = str(account.get("user_id") or "").strip()
            workspace = cls._validated_workspace_id(account.get("account_id"))
            identity = (subject, workspace) if subject and workspace else None
        if identity is not None:
            return cls._authorization_ref(*identity)
        # Legacy rows can lack trustworthy identity material. Persist this
        # opaque ref on their next ordinary save; token rotation copies it.
        token = str(account.get("access_token") or "")
        material = f"pool-account-ref:v1\0{token}".encode("utf-8")
        return "car_" + base64.urlsafe_b64encode(hashlib.sha256(material).digest()).decode("ascii").rstrip("=")

    @classmethod
    def _authorization_revision(cls, account: dict) -> str:
        fields = [
            str(account.get(key) or "")
            for key in ("access_token", "refresh_token", "id_token", "account_id")
        ]
        fields.extend(cls._codex_credential_fields(account))
        material = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    @staticmethod
    def codex_authorization_fields(account: dict) -> tuple[str, str]:
        raw = account.get("codex_credentials")
        if isinstance(raw, dict):
            return str(raw.get("access_token") or ""), str(raw.get("account_id") or "")
        return str(account.get("access_token") or ""), str(account.get("account_id") or "")

    @staticmethod
    def _codex_credential_fields(account: dict) -> tuple[str, str, str, str]:
        raw = account.get("codex_credentials")
        if not isinstance(raw, dict):
            return "", "", "", ""
        return tuple(str(raw.get(key) or "") for key in (
            "access_token", "refresh_token", "id_token", "account_id"
        ))

    @staticmethod
    def _copy_account(account: dict) -> dict:
        result = dict(account)
        if isinstance(result.get("codex_credentials"), dict):
            result["codex_credentials"] = dict(result["codex_credentials"])
        return result

    @staticmethod
    def _jwt_exp(access_token: str) -> int:
        try:
            return int(AccountService._decode_jwt_payload(access_token).get("exp") or 0)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _token_expires_in(cls, access_token: str) -> int | None:
        exp = cls._jwt_exp(access_token)
        if exp <= 0:
            return None
        return exp - int(time.time())

    @classmethod
    def _token_needs_refresh(cls, access_token: str, *, force: bool = False) -> bool:
        if force:
            return True
        remaining = cls._token_expires_in(access_token)
        return remaining is not None and remaining <= cls._ACCESS_TOKEN_REFRESH_SKEW_SECONDS

    @classmethod
    def _token_issued_at(cls, access_token: str) -> datetime | None:
        try:
            iat = int(cls._decode_jwt_payload(access_token).get("iat") or 0)
        except (TypeError, ValueError):
            return None
        if iat <= 0:
            return None
        return datetime.fromtimestamp(iat, tz=timezone.utc)

    @staticmethod
    def _safe_response_text(response: object, limit: int = 300) -> str:
        try:
            return str(getattr(response, "text", "") or "")[:limit]
        except Exception:
            return ""

    def _resolve_access_token_locked(self, access_token: str) -> str:
        token = str(access_token or "").strip()
        seen: set[str] = set()
        while token and token not in self._accounts and token in self._token_aliases and token not in seen:
            seen.add(token)
            token = self._token_aliases.get(token, token)
        return token

    def resolve_access_token(self, access_token: str) -> str:
        if not access_token:
            return ""
        with maintenance_entry(self._lock):
            return self._resolve_access_token_locked(access_token)

    def _get_account_for_token(self, access_token: str) -> tuple[str, dict | None]:
        with maintenance_entry(self._lock, bounded=True):
            resolved = self._resolve_access_token_locked(access_token)
            account = self._accounts.get(resolved)
            return resolved, self._copy_account(account) if account else None

    def _record_token_refresh_error(self, access_token: str, event: str, error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with bounded_lock(self._lock):
            resolved = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(resolved)
            if current is None:
                return
            next_item = dict(current)
            next_item["last_token_refresh_error"] = str(error or "refresh token failed")
            next_item["last_token_refresh_error_at"] = now
            account = self._normalize_account(next_item)
            if account is not None:
                self._accounts[resolved] = account
                self._save_accounts()
        log_service.add(
            LOG_TYPE_ACCOUNT,
            "refresh_token 刷新 access_token 失败",
            {"source": event, "token": anonymize_token(access_token), "error": str(error or "")},
        )

    def _recent_token_refresh_error(self, account: dict) -> bool:
        last_error_at = self._parse_time(account.get("last_token_refresh_error_at"))
        if last_error_at is None:
            return False
        return (datetime.now(timezone.utc) - last_error_at).total_seconds() < self._TOKEN_REFRESH_ERROR_BACKOFF_SECONDS

    def _recent_codex_token_refresh_error(self, account: dict) -> bool:
        last_error_at = self._parse_time(account.get("last_codex_token_refresh_error_at"))
        if last_error_at is None:
            return False
        return (datetime.now(timezone.utc) - last_error_at).total_seconds() < self._TOKEN_REFRESH_ERROR_BACKOFF_SECONDS

    def _recent_refresh_token_keepalive_error(self, account: dict, now: datetime) -> bool:
        last_error_at = self._parse_time(account.get("last_token_refresh_error_at"))
        if last_error_at is None:
            return False
        return (now - last_error_at).total_seconds() < self._REFRESH_TOKEN_KEEPALIVE_ERROR_BACKOFF_SECONDS

    def _refresh_token_keepalive_anchor(self, account: dict) -> datetime | None:
        return (
            self._parse_time(account.get("last_token_refresh_at"))
            or self._token_issued_at(str(account.get("access_token") or ""))
            or self._parse_time(account.get("created_at"))
        )

    def _refresh_token_keepalive_due_at(self, account: dict, now: datetime) -> datetime | None:
        if not str(account.get("refresh_token") or "").strip():
            return None
        if account.get("managed_disabled") or account.get("status") == "禁用":
            return None
        if self._recent_refresh_token_keepalive_error(account, now):
            return None
        anchor = self._refresh_token_keepalive_anchor(account)
        if anchor is None:
            return now
        due_at = anchor + timedelta(seconds=self._REFRESH_TOKEN_KEEPALIVE_SECONDS)
        return due_at if due_at <= now else None

    def _request_access_token_refresh(
        self, refresh_token: str, account: dict | None = None, *, timeout: int = 60,
    ) -> dict[str, str]:
        from curl_cffi import requests
        from services.proxy_service import proxy_settings

        session = requests.Session(**proxy_settings.build_session_kwargs(account=account, impersonate="chrome110", verify=True))
        try:
            response = session.post(
                self._OAUTH_TOKEN_URL,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "User-Agent": self._OAUTH_USER_AGENT,
                },
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": (self._CODEX_OAUTH_CLIENT_ID if (account or {}).get("source_type") == "codex" else self._OAUTH_CLIENT_ID),
                },
                timeout=operation_remaining(timeout),
                allow_redirects=False,
            )
            data = response.json() if response.text else {}
            if response.status_code != 200 or not isinstance(data, dict) or not data.get("access_token"):
                if (account or {}).get("source_type") == "codex":
                    raise RuntimeError(f"codex_oauth_refresh_http_{response.status_code}")
                detail = ""
                if isinstance(data, dict):
                    detail = str(data.get("error_description") or data.get("error") or data.get("message") or "")
                detail = detail or self._safe_response_text(response)
                raise RuntimeError(f"oauth_refresh_http_{response.status_code}{': ' + detail if detail else ''}")
            return {
                "access_token": str(data.get("access_token") or "").strip(),
                "refresh_token": str(data.get("refresh_token") or refresh_token).strip(),
                "id_token": str(data.get("id_token") or "").strip(),
            }
        finally:
            session.close()

    def _apply_refreshed_tokens(
        self, old_access_token: str, token_data: dict, event: str, *,
        expected_revision: str | None = None, chat_info: dict | None = None,
        expected_capacity_observation: tuple[int, int, str] | None = None,
        capacity_observed_at: str | None = None,
        watch_identity: str | None = None,
        watch_binding_id: str | None = None,
        watch_source_type: str | None = None,
    ) -> str:
        now = datetime.now(timezone.utc).isoformat()
        # OAuth may already have rotated the refresh token. Finish installing
        # that successful response even if the original-read budget has expired.
        with self._image_slot_condition:
            old_token = self._resolve_access_token_locked(old_access_token)
            current = self._accounts.get(old_token)
            if current is None:
                return old_token
            if expected_revision is not None and (
                old_token != old_access_token or self._authorization_revision(current) != expected_revision
            ):
                raise CodexAuthorizationAttachError("chat_authorization_stale_target")
            if watch_identity is not None and (
                self._stable_account_identity(current) != watch_identity
                or sum(self._stable_account_identity(a) == watch_identity
                       for a in self._accounts.values()) != 1
                or current.get("managed_disabled") or current.get("status") == "禁用"
                or current.get("refresh_token_invalidated") is True
            ):
                raise CodexAuthorizationAttachError("chat_authorization_stale_target")
            if watch_binding_id is not None:
                try:
                    current_binding_token = self._bound_token_locked(watch_binding_id)
                except RuntimeError:
                    raise CodexAuthorizationAttachError("chat_authorization_stale_target") from None
                if (current_binding_token != old_token
                        or current.get("source_type") != watch_source_type
                        or not self._chat_authorization_saved(current)):
                    raise CodexAuthorizationAttachError("chat_authorization_stale_target")
            new_token = str(token_data.get("access_token") or old_token).strip()
            if not new_token:
                return old_token
            if new_token != old_token and new_token in self._accounts:
                raise CodexAuthorizationAttachError("chat_authorization_account_conflict")

            next_item = dict(current)
            next_item["access_token"] = new_token
            if token_data.get("refresh_token"):
                next_item["refresh_token"] = str(token_data.get("refresh_token") or "").strip()
            if token_data.get("id_token"):
                next_item["id_token"] = str(token_data.get("id_token") or "").strip()
            next_item["last_token_refresh_at"] = now
            next_item["last_token_refresh_error"] = None
            next_item["last_token_refresh_error_at"] = None
            next_item["invalid_count"] = 0
            next_item["last_invalid_at"] = None
            next_item["last_refresh_error"] = None
            next_item["last_refresh_error_at"] = None
            if chat_info is not None:
                if self._capacity_observation_can_apply(
                        current, expected_capacity_observation, capacity_observed_at):
                    limits = chat_info.get("limits_progress")
                    quota = chat_info.get("quota")
                    next_item["limits_progress"] = limits if isinstance(limits, list) else []
                    next_item["quota"] = quota if type(quota) is int and quota >= 0 else None
                    # A verified replacement for the same Chat principal resolves
                    # a retained invalid-authorization state. A token refresh
                    # without a protected Chat read must not do so.
                    if (next_item.get("status") == "异常" and not next_item.get("managed_disabled")
                            and chat_info.get("status") in {"正常", "限流"}):
                        next_item["status"] = chat_info["status"]
                    next_item["capacity_observed_at"] = capacity_observed_at or now
                    next_item["capacity_used_since_observation"] = False
                    next_item["capacity_read_failed_at"] = None
                verified_user = str(chat_info.get("user_id") or "").strip()
                verified_workspace = self._validated_workspace_id(chat_info.get("account_id"))
                if verified_user:
                    next_item["user_id"] = verified_user
                if verified_workspace:
                    next_item["account_id"] = verified_workspace
                source_type = self._normalize_source_type(token_data.get("source_type"))
                if source_type in {"web", "oauth_login", "password"}:
                    next_item["source_type"] = source_type

            account = self._normalize_account(next_item)
            if account is None:
                return old_token

            rotated = new_token != old_token
            before_accounts = dict(self._accounts)
            before_aliases = dict(self._token_aliases)
            before_inflight = dict(self._image_inflight)
            if rotated:
                self._accounts.pop(old_token, None)
                self._token_aliases[old_token] = new_token
                old_inflight = int(self._image_inflight.pop(old_token, 0))
                if old_inflight:
                    self._image_inflight[new_token] = int(self._image_inflight.get(new_token, 0)) + old_inflight
            self._accounts[new_token] = account
            try:
                self._save_accounts()
            except Exception:
                self._accounts = before_accounts
                self._token_aliases = before_aliases
                self._image_inflight = before_inflight
                raise
            self._image_slot_condition.notify_all()

        log_service.add(
            LOG_TYPE_ACCOUNT,
            "refresh_token 已刷新 access_token",
            {"source": event, "token": anonymize_token(new_token), "rotated": rotated},
        )
        return new_token

    def refresh_access_token(self, access_token: str, *, force: bool = False, event: str = "refresh_access_token") -> str:
        if not access_token:
            return ""
        with maintenance_entry(self._token_refresh_lock, bounded=True):
            resolved_token, account = self._get_account_for_token(access_token)
            if not account:
                return access_token
            active_token = str(account.get("access_token") or resolved_token or access_token)
            return self._refresh_active_token_locked(active_token, account, force=force, event=event)

    def _refresh_active_token_locked(
        self, active_token: str, account: dict, *, force: bool, event: str,
    ) -> str:
        """Caller owns the exchange lock from account lookup through commit."""
        if not self._token_needs_refresh(active_token, force=force):
            return active_token
        refresh_token = str(account.get("refresh_token") or "").strip()
        if not refresh_token:
            return active_token
        if not force and self._recent_token_refresh_error(account):
            return active_token
        try:
            token_data = self._request_access_token_refresh(refresh_token, account)
        except Exception as exc:
            # A caller budget expiry is not a new credential failure.
            operation_remaining(float("inf"))
            error_str = str(exc or "")
            self._record_token_refresh_error(active_token, event, error_str)
            # 如果是 app_session_terminated 错误，尝试密码重新登录
            if "app_session_terminated" in error_str.lower():
                # 获取账号信息（email, password）
                email = str(account.get("email") or "").strip()
                password = str(account.get("password") or "").strip()
                if email and password:
                    # 创建新线程执行密码重新登录
                    t = Thread(
                        target=self._password_re_login_thread,
                        args=(active_token, email, password, event),
                        daemon=True,
                    )
                    t.start()
            return active_token
        return self._apply_refreshed_tokens(active_token, token_data, event)

    def refresh_bound_chat_for_watch(self, binding_id: str, account_identity: str,
                                     expected_revision: str) -> dict[str, str]:
        """Refresh one saved Chat authorization without password login or enabling it.

        This is only for a preclaimed maintenance observation.  A changed
        credential, principal, disabled state or ambiguous binding fails closed.
        The caller never receives token material.
        """
        # A periodic refresh and a due observation may now overlap. Acquire
        # the existing exchange lock BEFORE reading the binding and revision,
        # and retain it until any accepted result has been installed.
        try:
            with bounded_maintenance_waits(), maintenance_entry(self._token_refresh_lock):
                return self._refresh_watched_binding(binding_id, account_identity, expected_revision)
        except AccountStateBusy:
            return {"state": "unknown", "reason": "authorization_refresh_unavailable"}

    def _refresh_watched_binding(self, binding_id: str, account_identity: str,
                                 expected_revision: str) -> dict[str, str]:
        identity = str(account_identity or "").strip()
        with maintenance_entry(self._lock):
            try:
                token = self._bound_token_locked(binding_id)
            except RuntimeError:
                return {"state": "owner_required", "reason": "binding_unavailable"}
            account = self._accounts.get(token) or {}
            if (not identity or self._stable_account_identity(account) != identity
                    or sum(self._stable_account_identity(a) == identity for a in self._accounts.values()) != 1):
                return {"state": "owner_required", "reason": "account_identity_changed"}
            if self._authorization_revision(account) != expected_revision:
                return {"state": "unknown", "reason": "credential_changed"}
            if account.get("managed_disabled") or account.get("status") == "禁用":
                return {"state": "owner_required", "reason": "operator_disabled" if account.get("managed_disabled") else "account_disabled"}
            if account.get("refresh_token_invalidated") is True:
                return {"state": "owner_required", "reason": "reauthorization_required"}
            refresh_token = str(account.get("refresh_token") or "").strip()
            if not self._chat_authorization_saved(account) or not refresh_token:
                return {"state": "owner_required", "reason": "reauthorization_required"}
            expected_user = str(account.get("user_id") or "").strip()
            expected_workspace = self._validated_workspace_id(account.get("account_id"))
            if not expected_user or not expected_workspace:
                return {"state": "owner_required", "reason": "account_identity_changed"}
            expected_source = str(account.get("source_type") or "")
            account_snapshot = dict(account)
        exchanged = False
        try:
            # Deliberately bypass refresh_access_token: that method can start
            # a password-login thread on app_session_terminated.
            token_data = self._request_access_token_refresh(refresh_token, account_snapshot)
            exchanged = True
            new_token = str(token_data.get("access_token") or "").strip()
            observed_identity, info = self._verified_chat_info(new_token)
            if (observed_identity[0] != expected_user
                    or str(observed_identity[1] or "") != str(expected_workspace or "")):
                return {"state": "owner_required", "reason": "account_identity_changed"}
            self._apply_refreshed_tokens(token, token_data, "eligibility_watch",
                                         expected_revision=expected_revision,
                                         chat_info=info, watch_identity=identity,
                                         watch_binding_id=binding_id,
                                         watch_source_type=expected_source)
        except CodexAuthorizationAttachError as exc:
            current_reason = self.inspect_bound_text_model_account(binding_id, identity, "")
            if current_reason in {"operator_disabled", "account_disabled",
                                  "reauthorization_required", "binding_unavailable",
                                  "account_identity_changed"}:
                return {"state": "owner_required", "reason": current_reason}
            return ({"state": "unknown", "reason": "credential_changed"}
                    if exc.code == "chat_authorization_stale_target" else
                    {"state": "owner_required", "reason": "account_identity_changed"})
        except AccountCommitUncertain:
            # The rotated refresh token may already have been persisted. A
            # blind second exchange could consume another one-time token.
            return {"state": "owner_required", "reason": "authorization_write_uncertain"}
        except Exception as exc:
            # A failed exchange/read never starts password login and never
            # changes the stored authorization. If the exchange succeeded,
            # however, its refresh token may have rotated even if the later
            # Chat verification failed; require a same-account owner repair.
            if any(code in str(exc).lower() for code in (
                    "app_session_terminated", "invalid_grant", "oauth_refresh_http_401")):
                return {"state": "owner_required", "reason": "reauthorization_required"}
            return ({"state": "owner_required", "reason": "authorization_refresh_unverified"}
                    if exchanged else {"state": "unknown", "reason": "authorization_refresh_unavailable"})
        return {"state": "observed", "reason": "same_account_authorization_refreshed"}

    def inspect_bound_chat_for_watch(self, binding_id: str, account_identity: str,
                                     model: str) -> dict[str, object]:
        """Return only local, non-secret evidence for one original binding."""
        with bounded_maintenance_waits(), maintenance_entry(self._lock):
            try:
                token = self._bound_token_locked(binding_id)
            except RuntimeError:
                return {"reason": "binding_unavailable", "revision": None, "restore_at": None}
            account = self._accounts.get(token) or {}
            if (self._stable_account_identity(account) != account_identity
                    or sum(self._stable_account_identity(a) == account_identity
                           for a in self._accounts.values()) != 1):
                return {"reason": "account_identity_changed", "revision": None, "restore_at": None}
            reason = self.inspect_bound_text_model_account(binding_id, account_identity, model)
            return {"reason": reason, "revision": self._authorization_revision(account),
                    "account_type": self._normalize_account_type(account.get("type")),
                    "restore_at": account.get("restore_at")}

    def _bound_chat_token_for_watch(self, binding_id: str, account_identity: str,
                                    expected_revision: str) -> str | None:
        """Internal token lookup fenced by the original binding and revision."""
        with self._lock:
            try:
                token = self._bound_token_locked(binding_id)
            except RuntimeError:
                return None
            account = self._accounts.get(token) or {}
            if (self._stable_account_identity(account) != account_identity
                    or sum(self._stable_account_identity(a) == account_identity
                           for a in self._accounts.values()) != 1
                    or self._authorization_revision(account) != expected_revision
                    or account.get("managed_disabled") or account.get("status") != "正常"
                    or account.get("refresh_token_invalidated") is True):
                return None
            return token

    def _record_codex_token_refresh_error(
        self,
        access_token: str,
        event: str,
        error: object,
        *,
        expected_credentials: tuple[str, str, str, str] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        raw = str(error or "")
        safe_error = raw if raw.startswith("codex_oauth_refresh_http_") else "codex_oauth_refresh_failed"
        with self._lock:
            resolved = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(resolved)
            if current is None or not isinstance(current.get("codex_credentials"), dict):
                return
            if (expected_credentials is not None
                    and self._codex_credential_fields(current) != expected_credentials):
                return
            next_item = self._normalize_account({
                **current,
                "last_codex_token_refresh_error": safe_error,
                "last_codex_token_refresh_error_at": now,
            })
            if next_item is not None:
                self._accounts[resolved] = next_item
                self._save_accounts()
        log_service.add(
            LOG_TYPE_ACCOUNT,
            "Codex refresh_token 刷新 access_token 失败",
            {"source": event, "error": safe_error},
        )

    def refresh_codex_access_token(
        self,
        access_token: str,
        *,
        force: bool = False,
        event: str = "refresh_codex_access_token",
    ) -> str:
        """Refresh the attached Codex authorization without rotating the pool key."""
        if not access_token:
            return ""
        fallback = False
        with maintenance_entry(self._token_refresh_lock):
            resolved_token, account = self._get_account_for_token(access_token)
            if not account:
                return access_token
            if "codex_credentials" not in account:
                fallback = True
            else:
                credentials = account.get("codex_credentials")
                credentials = dict(credentials) if isinstance(credentials, dict) else {}
                active_token = str(credentials.get("access_token") or "").strip()
                if not active_token or not self._token_needs_refresh(active_token, force=force):
                    return resolved_token
                refresh_token = str(credentials.get("refresh_token") or "").strip()
                if not refresh_token or (not force and self._recent_codex_token_refresh_error(account)):
                    return resolved_token
                expected = self._codex_credential_fields(account)
                try:
                    token_data = self._request_access_token_refresh(
                        refresh_token,
                        {**account, "source_type": "codex"},
                    )
                except Exception as exc:
                    self._record_codex_token_refresh_error(
                        resolved_token, event, exc, expected_credentials=expected
                    )
                    return resolved_token

                candidate = {
                    "access_token": str(token_data.get("access_token") or active_token).strip(),
                    "refresh_token": str(token_data.get("refresh_token") or refresh_token).strip(),
                    "id_token": str(token_data.get("id_token") or credentials.get("id_token") or "").strip(),
                    "account_id": str(credentials.get("account_id") or "").strip(),
                }
                try:
                    candidate = self._validated_codex_credentials(candidate)
                except CodexAuthorizationAttachError as exc:
                    self._record_codex_token_refresh_error(
                        resolved_token, event, exc, expected_credentials=expected
                    )
                    return resolved_token

                now = datetime.now(timezone.utc).isoformat()
                invalid_current = False
                with self._lock:
                    resolved_token = self._resolve_access_token_locked(resolved_token)
                    current = self._accounts.get(resolved_token)
                    if current is None or self._codex_credential_fields(current) != expected:
                        return resolved_token
                    primary_sub = self._jwt_subject(current.get("access_token"))
                    primary_account_id = self._validated_workspace_id(current.get("account_id"))
                    invalid_current = (
                        not primary_sub
                        or self._jwt_subject(candidate["access_token"]) != primary_sub
                        or primary_account_id != candidate["account_id"]
                    )
                    if not invalid_current:
                        submissions = current.get("codex_import_submissions")
                        submissions = dict(submissions) if isinstance(submissions, dict) else {}
                        old_digest = self.codex_credential_digest(credentials)
                        new_digest = self.codex_credential_digest(candidate)
                        for submitter, submission in submissions.items():
                            if isinstance(submission, dict) and submission.get("digest") == old_digest:
                                submissions[submitter] = {**submission, "digest": new_digest}
                        next_item = self._normalize_account({
                            **current,
                            "codex_credentials": candidate,
                            "codex_import_submissions": submissions,
                            "last_codex_token_refresh_at": now,
                            "last_codex_token_refresh_error": None,
                            "last_codex_token_refresh_error_at": None,
                        })
                        if next_item is not None:
                            self._accounts[resolved_token] = next_item
                            self._save_accounts()
                if invalid_current:
                    self._record_codex_token_refresh_error(
                        resolved_token,
                        event,
                        "codex_authorization_invalid_material",
                        expected_credentials=expected,
                    )
                    return resolved_token
                log_service.add(
                    LOG_TYPE_ACCOUNT,
                    "Codex refresh_token 已刷新 access_token",
                    {"source": event},
                )
                return resolved_token
        if fallback:
            return self.refresh_access_token(access_token, force=force, event=event)
        return access_token

    def _password_re_login_thread(self, access_token: str, email: str, password: str, event: str, progress_id: str | None = None) -> None:
        """密码重新登录线程入口"""
        try:
            result = self._login_with_password(email, password)
            if result.get("ok"):
                # 登录成功，更新账号
                new_access_token = result.get("access_token", "")
                new_refresh_token = result.get("refresh_token", "")
                new_id_token = result.get("id_token", "")
                new_expires_at = result.get("expires_at")

                # 构建 token_data 供 _apply_refreshed_tokens 使用
                token_data = {
                    "access_token": new_access_token,
                    "refresh_token": new_refresh_token,
                    "id_token": new_id_token,
                }

                # 使用 _apply_refreshed_tokens 更新账号（处理 token 别名）
                new_token = self._apply_refreshed_tokens(access_token, token_data, f"{event}:password_relogin")

                # 额外更新 source_type 和 status（静默，避免重复日志）
                self.update_account(new_token, {
                    "source_type": result.get("source_type", "password"),
                    "status": "正常",
                }, quiet=True)

                log_service.add(
                    LOG_TYPE_ACCOUNT,
                    "更新账号",
                    {
                        "source": event,
                        "old_token": anonymize_token(access_token),
                        "new_token": anonymize_token(new_access_token),
                        "email": email,
                        "status": "成功",
                    },
                )
                if progress_id:
                    self.update_relogin_progress(progress_id, access_token, "成功")
            else:
                # 登录失败
                error_type = result.get("error", "")
                if error_type == "password_verify_failed_403" and isinstance(result.get("detail"), dict):
                    log_service.add(
                        LOG_TYPE_ACCOUNT,
                        "更新账号",
                        {
                            "source": event,
                            "token": anonymize_token(access_token),
                            "email": email,
                            "status": "失败",
                            "error": error_type,
                            "detail": result.get("detail", {}),
                        },
                    )
                    detail_error = result["detail"].get("error", {})
                    if isinstance(detail_error, dict) and detail_error.get("code") == "account_deactivated":
                        # 账号已删除/停用 → 标记为禁用
                        self.update_account(access_token, {"status": "禁用", "quota": 0}, quiet=True)
                        account = self.get_account(access_token) or {}
                        log_service.add(
                            LOG_TYPE_ACCOUNT,
                            "账号已停用-标记禁用",
                            {
                                "source": event,
                                "token": anonymize_token(access_token),
                                "email": email,
                                "detail": result.get("detail", {}),
                            },
                        )
                        if progress_id:
                            self.update_relogin_progress(progress_id, access_token, "禁用")
                    else:
                        # 永久故障：将账号标记为异常（或自动移除）
                        self.remove_invalid_token(access_token, f"{event}:password_relogin_failed", quiet=True)
                        if progress_id:
                            self.update_relogin_progress(progress_id, access_token, "异常", error_type)
                else:
                    log_service.add(
                        LOG_TYPE_ACCOUNT,
                        "更新账号",
                        {
                            "source": event,
                            "token": anonymize_token(access_token),
                            "email": email,
                            "status": "失败",
                            "error": error_type,
                            "detail": result.get("detail", {}),
                        },
                    )
                    # 永久故障：将账号标记为异常（或自动移除）
                    self.remove_invalid_token(access_token, f"{event}:password_relogin_failed", quiet=True)
                    if progress_id:
                        self.update_relogin_progress(progress_id, access_token, "异常", error_type)
        except Exception as exc:
            log_service.add(
                LOG_TYPE_ACCOUNT,
                "更新账号",
                {
                    "source": event,
                    "token": anonymize_token(access_token),
                    "email": email,
                    "status": "异常",
                    "error": str(exc),
                },
            )
            # 将账号标记为异常（或自动移除）
            self.remove_invalid_token(access_token, f"{event}:password_relogin_exception", quiet=True)
            if progress_id:
                self.update_relogin_progress(progress_id, access_token, "异常", str(exc))

    def _login_with_password(self, email: str, password: str) -> dict:
        """通过邮箱+密码登录，返回 {access_token, refresh_token, id_token, ...}"""
        from curl_cffi import requests
        
        # 常量
        auth_base = "https://auth.openai.com"
        platform_oauth_audience = "https://api.openai.com/v1"
        platform_auth0_client = "eyJuYW1lIjoiYXV0aDAtc3BhLWpzIiwidmVyc2lvbiI6IjEuMjEuMCJ9"
        platform_oauth_client_id = self._OAUTH_CLIENT_ID
        platform_oauth_redirect_uri = "https://platform.openai.com/auth/callback"
        user_agent = self._OAUTH_USER_AGENT
        
        # 创建 session
        session_kwargs = {"impersonate": "chrome110", "verify": True}
        proxy = config.get_proxy_settings()
        if proxy:
            session_kwargs["proxy"] = proxy
        session = requests.Session(**session_kwargs)
        
        try:
            device_id = str(uuid.uuid4())
            
            # ─── 方式2: OAuth authorize 流程 ──────────────────────────
            # 使用 Platform Client + PKCE
            
            from utils.pkce import generate_pkce
            code_verifier, code_challenge = generate_pkce()
            
            # ② 发起 OAuth authorize 请求 (使用 Platform Client + PKCE)
            session.cookies.set("oai-did", device_id, domain=".auth.openai.com")
            session.cookies.set("oai-did", device_id, domain="auth.openai.com")
            params = {
                "issuer": auth_base,
                "client_id": platform_oauth_client_id,
                "audience": platform_oauth_audience,
                "redirect_uri": platform_oauth_redirect_uri,
                "device_id": device_id,
                "screen_hint": "login_or_signup",
                "max_age": "0",
                "login_hint": email,
                "scope": "openid profile email offline_access",
                "response_type": "code",
                "response_mode": "query",
                "state": secrets.token_urlsafe(32),
                "nonce": secrets.token_urlsafe(32),
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "auth0Client": platform_auth0_client,
            }
            authorize_url = f"{auth_base}/api/accounts/authorize?{urlencode(params)}"
            resp = session.get(
                authorize_url,
                headers={
                    "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                    "accept-language": "zh-CN,zh;q=0.9,en;q=0.8",
                    "user-agent": user_agent,
                    "sec-ch-ua": '"Chromium";v="145", "Google Chrome";v="145", "Not/A)Brand";v="99"',
                    "sec-ch-ua-mobile": "?0",
                    "sec-ch-ua-platform": '"Windows"',
                    "sec-fetch-dest": "document",
                    "sec-fetch-mode": "navigate",
                    "sec-fetch-site": "cross-site",
                    "sec-fetch-user": "?1",
                    "upgrade-insecure-requests": "1",
                    "referer": "https://platform.openai.com/",
                },
                allow_redirects=True,
                timeout=30,
            )
            
            if resp.status_code not in (200, 302):
                return {"ok": False, "error": f"authorize_failed_{resp.status_code}", "detail": {"url": resp.url, "text": resp.text[:500]}}
            
            # 检测最终 URL 是否指向错误页面
            final_url = str(resp.url)
            if "/error" in final_url and "payload=" in final_url:
                from urllib.parse import parse_qs, urlparse
                try:
                    parsed_query = parse_qs(urlparse(final_url).query)
                    error_payload_b64 = parsed_query.get("payload", [""])[0]
                    error_payload_b64 += "=" * ((4 - len(error_payload_b64) % 4) % 4)
                    error_payload = json.loads(base64.b64decode(error_payload_b64))
                    error_code = error_payload.get("errorCode", "")
                    if error_code == "rate_limit_exceeded":
                        return {"ok": False, "error": "rate_limit_exceeded", "detail": error_payload}
                    else:
                        return {"ok": False, "error": f"authorize_error_{error_code}", "detail": error_payload}
                except Exception as e:
                    return {"ok": False, "error": "authorize_redirect_error", "detail": {"url": final_url, "parse_error": str(e)}}
            
            # ③ 提交密码验证
            login_headers = {
                "accept": "application/json",
                "accept-language": "zh-CN,zh;q=0.9",
                "content-type": "application/json",
                "origin": auth_base,
                "priority": "u=1, i",
                "user-agent": user_agent,
                "sec-ch-ua": '"Chromium";v="145", "Google Chrome";v="145", "Not/A)Brand";v="99"',
                "sec-ch-ua-mobile": "?0",
                "sec-ch-ua-platform": '"Windows"',
                "sec-fetch-dest": "empty",
                "sec-fetch-mode": "cors",
                "sec-fetch-site": "same-origin",
                "referer": f"{auth_base}/email-verification",
                "oai-device-id": device_id,
            }
            
            # 添加 sentinel token
            try:
                from utils.sentinel import build_sentinel_token
                sentinel_val, oai_sc_val = build_sentinel_token(session, device_id, "password_verify")
                login_headers["openai-sentinel-token"] = sentinel_val
                if oai_sc_val:
                    session.cookies.set("oai-sc", oai_sc_val, domain=".openai.com")
            except Exception:
                pass
            
            login_resp = session.post(
                f"{auth_base}/api/accounts/password/verify",
                headers=login_headers,
                json={"password": password},
                timeout=30,
            )
            
            login_data = {}
            try:
                login_data = login_resp.json() if login_resp.text else {}
            except Exception:
                pass
            
            if login_resp.status_code != 200:
                error_code = login_data.get("error", {}).get("code", "")
                error_msg = login_data.get("error", {}).get("message", "")
                if error_code == "unsupported_country_region_territory":
                    return {"ok": False, "error": "unsupported_country_region_territory", "detail": login_data}
                elif error_code == "invalid_state":
                    return {"ok": False, "error": "invalid_state", "detail": login_data}
                elif "Invalid credentials" in error_msg or "wrong password" in error_msg.lower():
                    return {"ok": False, "error": "invalid_password", "detail": login_data}
                return {"ok": False, "error": f"password_verify_failed_{login_resp.status_code}", "detail": login_data}
            
            # 获取 authorization code
            continue_url = str(login_data.get("continue_url") or "").strip()
            auth_code = ""
            if continue_url:
                from urllib.parse import parse_qs, urlparse
                parsed_params = parse_qs(urlparse(continue_url).query)
                auth_code = str((parsed_params.get("code") or [""])[0]).strip()
            
            # ─── 处理邮箱 OTP 验证 ──────────────────────────
            if not auth_code:
                page_type = ""
                page_info = login_data.get("page")
                if isinstance(page_info, dict):
                    page_type = str(page_info.get("type") or "")
                
                if page_type == "email_otp_verification":
                    # 需要验证码才能登录，直接标记为账号异常
                    return {"ok": False, "error": "need_verification_code", "detail": login_data}
                else:
                    return {"ok": False, "error": "no_auth_code", "detail": login_data}
            
            # ④ 用 code 换 token (使用 Platform Client + code_verifier)
            platform_base = "https://platform.openai.com"
            token_resp = session.post(
                f"{auth_base}/api/accounts/oauth/token",
                headers={
                    "accept": "*/*",
                    "accept-language": "zh-CN,zh;q=0.9",
                    "auth0-client": platform_auth0_client,
                    "cache-control": "no-cache",
                    "content-type": "application/json",
                    "origin": platform_base,
                    "pragma": "no-cache",
                    "priority": "u=1, i",
                    "referer": f"{platform_base}/",
                    "sec-ch-ua": '"Chromium";v="145", "Google Chrome";v="145", "Not/A)Brand";v="99"',
                    "sec-ch-ua-mobile": "?0",
                    "sec-ch-ua-platform": '"Windows"',
                    "sec-fetch-dest": "empty",
                    "sec-fetch-mode": "cors",
                    "sec-fetch-site": "same-site",
                    "user-agent": user_agent,
                },
                json={
                    "client_id": platform_oauth_client_id,
                    "code_verifier": code_verifier,
                    "grant_type": "authorization_code",
                    "code": auth_code,
                    "redirect_uri": platform_oauth_redirect_uri,
                },
                verify=True,
                timeout=60,
            )
            
            token_data = {}
            try:
                token_data = token_resp.json() if token_resp.text else {}
            except Exception:
                pass
            
            if token_resp.status_code != 200 or not token_data.get("access_token"):
                return {"ok": False, "error": "token_exchange_failed", "detail": token_data}
            
            access_token = str(token_data.get("access_token") or "").strip()
            refresh_token = str(token_data.get("refresh_token") or "").strip()
            id_token = str(token_data.get("id_token") or "").strip()
            
            # ⑤ 用 access_token 获取用户信息
            user_info = {}
            try:
                me_resp = session.get(
                    "https://chatgpt.com/backend-api/me",
                    headers={
                        "accept": "application/json",
                        "authorization": f"Bearer {access_token}",
                        "user-agent": user_agent,
                    },
                    timeout=30,
                )
                if me_resp.status_code == 200:
                    user_info = me_resp.json() if me_resp.text else {}
            except Exception:
                pass
            
            # 解析 JWT payload
            jwt_payload = self._decode_jwt_payload(access_token)
            
            email_from_jwt = str(jwt_payload.get("https://api.openai.com/profile", {}).get("email") or "").strip()
            account_id_from_jwt = str(
                jwt_payload.get("https://api.openai.com/auth", {}).get("chatgpt_account_id") or ""
            ).strip()
            
            account_info = user_info.get("account") if isinstance(user_info.get("account"), dict) else {}
            result = {
                "ok": True,
                "email": email_from_jwt or email,
                "account_id": account_id_from_jwt or account_info.get("account_id", ""),
                "access_token": access_token,
                "refresh_token": refresh_token,
                "id_token": id_token,
                "expires_at": jwt_payload.get("exp"),
                "source_type": "password",
            }
            
            return result
        
        finally:
            session.close()

    def list_expiring_access_tokens(self) -> list[str]:
        with maintenance_entry(self._lock):
            return [
                token
                for account in self._accounts.values()
                if not account.get("managed_disabled")
                and account.get("status") != "禁用"
                and str(account.get("refresh_token") or "").strip()
                and (token := str(account.get("access_token") or "").strip())
                and self._token_needs_refresh(token)
            ]

    def list_refresh_token_keepalive_tokens(self) -> list[str]:
        now = datetime.now(timezone.utc)
        due_items: list[tuple[datetime, str]] = []
        with maintenance_entry(self._lock):
            for account in self._accounts.values():
                due_at = self._refresh_token_keepalive_due_at(account, now)
                token = str(account.get("access_token") or "").strip()
                if due_at is not None and token:
                    due_items.append((due_at, token))
        due_items.sort(key=lambda item: item[0])
        return [token for _, token in due_items[: self._REFRESH_TOKEN_KEEPALIVE_BATCH_SIZE]]

    def keepalive_refresh_tokens(self, access_tokens: list[str], *, stop_event: Event | None = None) -> dict[str, Any]:
        access_tokens = list(dict.fromkeys(token for token in access_tokens if token))
        if not access_tokens:
            return {"refreshed": 0, "errors": [], "items": self.list_accounts()}

        refreshed = 0
        errors = []
        for access_token in access_tokens:
            if stop_event is not None and stop_event.is_set():
                break
            # The scheduled list is only a snapshot. A due observation can
            # save a result before this turn, even without changing the key.
            with maintenance_entry(self._token_refresh_lock, bounded=True):
                before, current = self._get_account_for_token(access_token)
                if (not current or before != access_token or
                        self._refresh_token_keepalive_due_at(current, datetime.now(timezone.utc)) is None):
                    continue
                # Stop between accounts, never discard a result from an
                # update already in progress.
                if stop_event is not None and stop_event.is_set():
                    break
                after = self._refresh_active_token_locked(
                    before, current, force=True, event="refresh_token_keepalive",
                )
            account = self.get_account(after)
            if account and str(account.get("last_token_refresh_error") or "").strip():
                errors.append({
                    "token": anonymize_token(before),
                    "error": str(account.get("last_token_refresh_error") or "refresh token failed"),
                })
                continue
            if account:
                refreshed += 1

        return {
            "refreshed": refreshed,
            "errors": errors,
            "items": self.list_accounts(),
            "relogined": 0,
        }

    def list_tokens(self) -> list[str]:
        with bounded_lock(self._lock):
            return list(self._accounts)

    def _list_ready_candidate_tokens(
            self,
            excluded_tokens: set[str] | None = None,
            plan_type: str | None = None,
            source_type: str | None = None,
            plan_types: set[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        excluded = set(excluded_tokens or set())
        return [
            token
            for item in self._accounts.values()
            if self._is_image_account_available(item)
               and self._account_matches_plan_type(item, plan_type)
               and self._account_matches_any_plan_type(item, plan_types)
               and self._account_matches_source_type(item, source_type)
               and (token := item.get("access_token") or "")
               and token not in excluded
        ]

    def _list_available_candidate_tokens(
            self,
            excluded_tokens: set[str] | None = None,
            plan_type: str | None = None,
            source_type: str | None = None,
            plan_types: set[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        max_concurrency = max(1, int(config.image_account_concurrency or 1))
        return [
            token
            for token in self._list_ready_candidate_tokens(excluded_tokens, plan_type, source_type, plan_types)
            if int(self._image_inflight.get(token, 0)) < min(max_concurrency, self.image_account_capacity(self._accounts[token]))
        ]

    def _acquire_next_candidate_token(
            self,
            excluded_tokens: set[str] | None = None,
            plan_type: str | None = None,
            source_type: str | None = None,
            plan_types: set[str] | tuple[str, ...] | None = None,
    ) -> str:
        with self._image_slot_condition:
            while True:
                if not self._list_ready_candidate_tokens(excluded_tokens, plan_type, source_type, plan_types):
                    raise RuntimeError(
                        f"no available {plan_type or source_type or ''} image quota".replace("  ", " ").strip()
                        if plan_type or source_type else "no available image quota"
                    )
                tokens = self._list_available_candidate_tokens(excluded_tokens, plan_type, source_type, plan_types)
                if tokens:
                    access_token = tokens[self._index % len(tokens)]
                    self._index += 1
                    self._image_inflight[access_token] = int(self._image_inflight.get(access_token, 0)) + 1
                    return access_token
                self._image_slot_condition.wait(timeout=1.0)

    def release_image_slot(self, access_token: str) -> None:
        if not access_token:
            return
        with self._image_slot_condition:
            access_token = self._resolve_access_token_locked(access_token)
            current_inflight = int(self._image_inflight.get(access_token, 0))
            if current_inflight <= 1:
                self._image_inflight.pop(access_token, None)
            else:
                self._image_inflight[access_token] = current_inflight - 1
            self._image_slot_condition.notify_all()

    def get_available_access_token(
            self,
            plan_type: str | None = None,
            source_type: str | None = None,
            plan_types: set[str] | tuple[str, ...] | None = None,
            excluded_tokens: set[str] | None = None,
    ) -> str:
        """从候选池中获取一个可用的图片生图 token。

        基于本地缓存做初筛，然后通过 fetch_remote_info 做远程验证（token 有效性、配额等）。
        限制最大尝试次数防止 token rotation 导致无限循环。
        """
        from services.request_context import current_request, AdmissionLost
        context = current_request.get()
        if context is not None:
            selected = context.selected_account()
            if not selected or selected.get("access_token") in (excluded_tokens or ()):
                raise AdmissionLost("original image account cannot be replaced")
            image_model = str(context.receipt().get("model") or "gpt-image-2")
            self.require_image_account(str(selected["access_token"]), image_model,
                                       expected_identity=context.receipt().get("provider_account_identity"))
            if (not self._account_matches_plan_type(selected, plan_type)
                    or not self._account_matches_any_plan_type(selected, plan_types)
                    or not self._account_matches_source_type(selected, source_type)):
                raise AdmissionLost("original image account route changed")
            return str(selected["access_token"])
        max_attempts = 20  # 防止无限循环
        attempted_tokens: set[str] = set(excluded_tokens or ())
        for _attempt in range(max_attempts):
            access_token = self._acquire_next_candidate_token(
                excluded_tokens=attempted_tokens,
                plan_type=plan_type,
                source_type=source_type,
                plan_types=plan_types,
            )
            attempted_tokens.add(access_token)
            try:
                account = self.fetch_remote_info(access_token, "get_available_access_token")
            except Exception:
                self.release_image_slot(access_token)
                continue
            # fetch_remote_info 内部可能因 token rotation 导致 access_token 变化，
            # 把新 token 也加入排除列表，防止重复尝试
            resolved = str((account or {}).get("access_token") or "")
            if resolved and resolved != access_token:
                attempted_tokens.add(resolved)
            if (
                    self._is_image_account_available(account or {})
                    and self._account_matches_plan_type(account or {}, plan_type)
                    and self._account_matches_any_plan_type(account or {}, plan_types)
                    and self._account_matches_source_type(account or {}, source_type)
            ):
                return str((account or {}).get("access_token") or access_token)
            self.release_image_slot(access_token)
        raise RuntimeError(
            f"no available {plan_type or source_type or ''} image quota (tried {len(attempted_tokens)} tokens)".replace("  ", " ").strip()
            if plan_type or source_type else f"no available image quota (tried {len(attempted_tokens)} tokens)"
        )

    def _conversation_binding_for_token_locked(self, access_token: str) -> str:
        resolved = self._resolve_access_token_locked(access_token)
        account = self._accounts.get(resolved)
        if account is None:
            raise RuntimeError("conversation binding unavailable: account missing")
        binding_id = f"cb_{uuid.uuid4().hex}"
        account = dict(account)
        bindings = {
            str(item).strip()
            for item in account.get("conversation_binding_ids") or []
            if str(item).strip()
        }
        legacy = str(account.get("conversation_binding_id") or "").strip()
        if legacy:
            bindings.add(legacy)
        bindings.add(binding_id)
        account["conversation_binding_ids"] = sorted(bindings)
        account.pop("conversation_binding_id", None)
        self._accounts[resolved] = account
        self._save_accounts()
        return binding_id

    def _provider_account_identity_for_token_locked(self, access_token: str) -> str:
        resolved = self._resolve_access_token_locked(access_token)
        account = self._accounts.get(resolved)
        if account is None:
            raise RuntimeError("conversation binding unavailable: account missing")
        identity = str(account.get("provider_account_identity") or "").strip()
        if identity:
            return identity
        identity = self._stable_account_identity(account)
        account = dict(account)
        account["provider_account_identity"] = identity
        self._accounts[resolved] = account
        self._save_accounts()
        return identity

    def _bound_token_locked(self, binding_id: str) -> str:
        expected = str(binding_id or "").strip()
        if not expected:
            raise RuntimeError("conversation binding unavailable: binding id is required")
        matches = [
            token
            for token, account in self._accounts.items()
            if (
                str(account.get("conversation_binding_id") or "").strip() == expected
                or expected
                in {
                    str(item).strip()
                    for item in account.get("conversation_binding_ids") or []
                }
            )
        ]
        if len(matches) != 1:
            raise RuntimeError("conversation binding unavailable: bound account missing")
        return matches[0]

    @staticmethod
    def _image_route(model: str) -> tuple[str | None, str | None, tuple[str, ...] | None]:
        plan_type, _ = split_image_model(model)
        codex_model = is_codex_image_model(model)
        return (
            plan_type,
            "codex" if codex_model else None,
            ("plus", "team", "pro") if codex_model and not plan_type else None,
        )

    def create_conversation_binding(self, *, image_model: str, text_model: str = "auto", excluded_account_identities: set[str] | None = None, requested_account_identity: str | None = None) -> tuple[str, str, str]:
        plan_type, source_type, plan_types = self._image_route(image_model)
        text_identities = None
        if text_model and text_model != "auto":
            from services.model_service import model_catalog_service
            text_route = model_catalog_service.route_for_model(text_model)
            supported = text_route.account_types
            text_identities = getattr(text_route, "account_identities", None)
            allowed = {self._normalize_account_type(value) for value in supported}
            if plan_types:
                allowed &= {self._normalize_account_type(value) for value in plan_types}
            if not allowed or (plan_type and self._normalize_account_type(plan_type) not in allowed):
                raise RuntimeError("conversation binding unavailable: no account supports both text and images")
            plan_types = allowed
        selection = dict(plan_type=plan_type, source_type=source_type, plan_types=plan_types)
        if excluded_account_identities or text_identities is not None:
            with self._lock:
                selection["excluded_tokens"] = {token for token, item in self._accounts.items()
                    if (self._stable_account_identity(item) in (excluded_account_identities or ())
                        or (text_identities is not None and self._stable_account_identity(item) not in text_identities))}
        binding_id = ""
        if requested_account_identity:
            with self._lock:
                matches = [token for token, account in self._accounts.items()
                           if self._stable_account_identity(account) == requested_account_identity]
                if len(matches) != 1 or requested_account_identity in (excluded_account_identities or ()):
                    raise RuntimeError("selected image account is unavailable")
                access_token = matches[0]
            selected = self.require_image_account(access_token, image_model, expected_identity=requested_account_identity)
            if ((plan_types and self._normalize_account_type(selected.get("type")) not in plan_types)
                    or (text_identities is not None and requested_account_identity not in text_identities)):
                raise RuntimeError("selected image account model is unavailable")
            with self._lock:
                binding_id = self._conversation_binding_for_token_locked(access_token)
            access_token = self.acquire_bound_image_access_token(binding_id, image_model=image_model)
        else:
            access_token = self.get_available_access_token(**selection)
        with self._lock:
            binding_id = binding_id or self._conversation_binding_for_token_locked(access_token)
            account_identity = self._provider_account_identity_for_token_locked(access_token)
        return binding_id, account_identity, access_token

    def create_text_conversation_binding(self, *, text_model: str, requested_account_identity: str | None = None) -> tuple[str, str]:
        """Bind an ordinary text conversation to the existing Chat account pool.

        Text-only callers must not consume or depend on image quota. Model
        support still comes from the same observed catalog used by all other
        text paths, and the resulting binding uses the existing persisted
        account/conversation authority.
        """
        requested_model = str(text_model or "").strip()
        if not requested_model or requested_model == "auto":
            raise RuntimeError("conversation binding unavailable: explicit text model required")
        from services.model_service import model_catalog_service

        route = model_catalog_service.route_for_model(requested_model)
        allowed_types = {
            self._normalize_account_type(value)
            for value in route.account_types
        }
        if not allowed_types:
            raise RuntimeError("conversation binding unavailable: no account supports text model")

        with self._lock:
            candidates = [
                str(account.get("access_token") or "")
                for account in self._accounts.values()
                if (not requested_account_identity or self._stable_account_identity(account) == requested_account_identity)
                and account.get("status") not in {"禁用", "异常", "限流"}
                and not account.get("managed_disabled")
                and self._normalize_account_type(account.get("type")) in allowed_types
                and (getattr(route, "account_identities", None) is None
                     or self._stable_account_identity(account) in route.account_identities)
                and self._chat_authorization_saved(account)
                and not any(
                    isinstance(limit, dict) and limit.get("feature_name") == requested_model and limit.get("remaining") == 0
                    for limit in account.get("limits_progress") or [])
            ]
            if not candidates:
                raise RuntimeError("conversation binding unavailable: no account supports text model")
            if requested_account_identity and len(candidates) != 1:
                raise RuntimeError("conversation binding unavailable: no unique account supports text model")
            access_token = candidates[self._index % len(candidates)]
            self._index += 1

        refreshed = self.refresh_access_token(access_token, event="create_text_conversation_binding")
        if not refreshed:
            raise RuntimeError("conversation binding unavailable: account token refresh failed")
        with self._lock:
            resolved = self._resolve_access_token_locked(refreshed)
            account = self._accounts.get(resolved) or {}
            if (
                (requested_account_identity and self._stable_account_identity(account) != requested_account_identity)
                or account.get("status") in {"禁用", "异常", "限流"}
                or account.get("managed_disabled")
                or not self._chat_authorization_saved(account)
                or self._normalize_account_type(account.get("type")) not in allowed_types
                or any(isinstance(limit, dict) and limit.get("feature_name") == requested_model
                       and limit.get("remaining") == 0 for limit in account.get("limits_progress") or [])
                or (getattr(route, "account_identities", None) is not None
                    and self._stable_account_identity(account) not in route.account_identities)
            ):
                raise RuntimeError("conversation binding unavailable: selected account changed")
            binding_id = self._conversation_binding_for_token_locked(resolved)
            account_identity = self._provider_account_identity_for_token_locked(resolved)
        return binding_id, account_identity

    def get_bound_account_identity(self, binding_id: str) -> str:
        with bounded_lock(self._lock, stop_preparation=True):
            access_token = self._bound_token_locked(binding_id)
            return self._provider_account_identity_for_token_locked(access_token)

    def inspect_bound_text_model_account(self, binding_id: str, account_identity: str, model: str) -> str:
        """Read the original physical account's current text-send prerequisites.

        This is a local preflight, never a reservation or credential refresh.
        Preserve distinct recovery causes for the caller. In particular, an
        operator hold, expired authorization, and temporary rate limit do not
        all authorize moving this conversation to another account. The send
        edge still repeats these checks after any intervening change.
        """
        with bounded_lock(self._lock):
            try:
                token = self._bound_token_locked(binding_id)
            except RuntimeError:
                return "binding_unavailable"
            account = self._accounts.get(token) or {}
            identity = str(account_identity or "").strip()
            if (not identity or self._stable_account_identity(account) != identity
                    or sum(self._stable_account_identity(item) == identity
                           for item in self._accounts.values()) != 1):
                return "account_identity_changed"
            if account.get("managed_disabled"):
                return "operator_disabled"
            if account.get("status") == "禁用":
                return "account_disabled"
            if account.get("refresh_token_invalidated") is True:
                return "reauthorization_required"
            if account.get("status") == "限流":
                return "rate_limited"
            if account.get("status") != "正常":
                return "account_refresh_required"
            if not self._chat_authorization_saved(account):
                return "account_refresh_required"
            if any(isinstance(limit, dict) and limit.get("feature_name") == model
                   and limit.get("remaining") == 0 for limit in account.get("limits_progress") or []):
                return "model_quota_exhausted"
            return "ready"

    def text_successor_targets(self, model: str, excluded_identity: str) -> list[dict]:
        """Local, secret-free choices for a fresh Chat binding.

        This is only an observation. Binding creation and the send edge repeat
        the account and model checks after any intervening change.
        """
        from services.model_service import model_catalog_service
        with bounded_lock(self._lock):
            identities = [self._stable_account_identity(account) for account in self._accounts.values()]
            candidates = [
                (self.pool_account_ref(account), self._stable_account_identity(account))
                for account in self._accounts.values()
                if self._stable_account_identity(account) != excluded_identity
                and identities.count(self._stable_account_identity(account)) == 1
                and self._chat_authorization_saved(account)
                and account.get("status") == "正常"
                and not account.get("managed_disabled")
                and not account.get("refresh_token_invalidated")
                and not any(isinstance(limit, dict) and limit.get("feature_name") == model
                            and limit.get("remaining") == 0 for limit in account.get("limits_progress") or [])
            ]
        result = []
        for ref, identity in candidates:
            state, observed_at, _route = model_catalog_service.inspect_prepared_bound_model(identity, model)
            if state == "listed":
                result.append({"target_account_ref": ref, "eligibility": "eligible",
                               "observed_at": observed_at})
        return sorted(result, key=lambda item: item["target_account_ref"])

    def acquire_bound_image_access_token(
            self,
            binding_id: str,
            *,
            image_model: str,
            reserve_slot: bool = True,
    ) -> str:
        plan_type, source_type, plan_types = self._image_route(image_model)
        max_concurrency = max(1, int(config.image_account_concurrency or 1))
        with bounded_lock(self._image_slot_condition):
            while True:
                access_token = self._bound_token_locked(binding_id)
                account = self._accounts.get(access_token) or {}
                if (
                        self.image_account_capacity(account, image_model) <= 0
                        or not self._account_matches_plan_type(account, plan_type)
                        or not self._account_matches_any_plan_type(account, plan_types)
                        or not self._account_matches_source_type(account, source_type)
                ):
                    from services.owned_accounts import image_capability_projection
                    reason = image_capability_projection(account).get("reason")
                    error = RuntimeError("conversation binding unavailable: bound account cannot generate images")
                    error.binding_reason = (
                        "image_capacity_" + reason
                        if reason in {"disabled", "auth_required", "limited", "read_failed", "stale"}
                        else "bound_image_capability_unavailable"
                    )
                    raise error
                # Pool admission already owns a durable generation reservation.
                # Its result collection can outlive that reservation; counting
                # the whole handler again here would block unrelated turns.
                if not reserve_slot:
                    return access_token
                if int(self._image_inflight.get(access_token, 0)) < min(max_concurrency, self.image_account_capacity(account, image_model)):
                    self._image_inflight[access_token] = int(self._image_inflight.get(access_token, 0)) + 1
                    return access_token
                self._image_slot_condition.wait(timeout=1.0)

    def get_bound_text_access_token(self, binding_id: str, *, model: str, for_message: bool = False, requested_account_identity: str | None = None) -> str:
        # Model lookup reads this account pool and may refresh its catalog in
        # other threads. Never hold the pool lock across that lookup.
        route = None
        if model and model != "auto":
            from services.model_service import model_catalog_service

            route = model_catalog_service.route_for_model(model)
        with bounded_lock(self._lock, stop_preparation=for_message):
            access_token = self._bound_token_locked(binding_id)
            account = self._accounts.get(access_token) or {}
            if for_message and not self._chat_authorization_saved(account):
                raise RuntimeError("conversation binding unavailable: Chat authorization required")
            if account.get("managed_disabled") or account.get("status") in {"禁用", "异常"}:
                raise RuntimeError("conversation binding unavailable: bound account cannot serve text")
            if for_message and account.get("status") == "限流":
                raise RuntimeError("conversation binding unavailable: bound account cannot serve text")
            if requested_account_identity and (self._stable_account_identity(account) != requested_account_identity
                    or sum(self._stable_account_identity(a) == requested_account_identity for a in self._accounts.values()) != 1):
                raise RuntimeError("conversation binding unavailable: selected account changed")
            if (for_message or requested_account_identity) and any(isinstance(limit, dict) and limit.get("feature_name") == model
                                   and limit.get("remaining") == 0 for limit in account.get("limits_progress") or []):
                raise RuntimeError("conversation binding unavailable: bound model quota exhausted")
            if route is not None:
                if (
                    self._normalize_account_type(account.get("type")) not in route.account_types
                    or (getattr(route, "account_identities", None) is not None
                        and self._stable_account_identity(account) not in route.account_identities)
                ):
                    raise RuntimeError("conversation binding unavailable: bound account cannot serve model")
        refreshed = self.refresh_access_token(access_token, event="conversation_binding_text")
        if not refreshed:
            raise RuntimeError("conversation binding unavailable: bound account token refresh failed")
        if requested_account_identity:
            with bounded_lock(self._lock):
                selected = self._accounts.get(self._resolve_access_token_locked(refreshed)) or {}
                if (self._stable_account_identity(selected) != requested_account_identity
                        or sum(self._stable_account_identity(a) == requested_account_identity for a in self._accounts.values()) != 1
                        or selected.get("managed_disabled") or selected.get("status") in {"禁用", "异常", "限流"}
                        or not self._chat_authorization_saved(selected)
                        or (route is not None and (self._normalize_account_type(selected.get("type")) not in route.account_types
                            or (getattr(route, "account_identities", None) is not None
                                and requested_account_identity not in route.account_identities)))
                        or any(isinstance(limit, dict) and limit.get("feature_name") == model and limit.get("remaining") == 0
                               for limit in selected.get("limits_progress") or [])):
                    raise RuntimeError("conversation binding unavailable: selected account changed during refresh")
        return refreshed

    def bound_text_recovery_auth_unavailable(self, binding_id: str) -> bool:
        """Whether a bound original-result read is locally auth-blocked.

        This is deliberately observational: it neither refreshes credentials
        nor changes account state.  It lets durable recovery distinguish a
        known disabled/invalidated bound account from an opaque reader error.
        """
        with bounded_lock(self._lock):
            try:
                access_token = self._bound_token_locked(binding_id)
            except RuntimeError:
                return False
            account = self._accounts.get(access_token) or {}
            return bool(
                account.get("managed_disabled")
                or account.get("status") in {"禁用", "异常"}
                or account.get("refresh_token_invalidated") is True
            )

    def get_text_access_token(
            self,
            excluded_tokens: set[str] | None = None,
            model: str = "auto",
    ) -> str:
        from services.request_context import current_request, AdmissionLost
        requested_model = str(model or "auto").strip() or "auto"
        route = None
        if requested_model != "auto":
            from services.model_service import model_catalog_service

            route = model_catalog_service.route_for_model(requested_model)
        context = current_request.get()
        if context is not None:
            selected = context.selected_account()
            if not selected or selected.get("access_token") in (excluded_tokens or ()):
                raise AdmissionLost("original text account cannot be replaced")
            token = str(selected["access_token"])
            with self._lock:
                resolved = self._resolve_access_token_locked(token)
                account = self._accounts.get(resolved) or {}
                if account.get("managed_disabled") or account.get("status") in {"禁用", "异常", "限流"}:
                    raise AdmissionLost("original text account is unavailable")
                if route is not None and (
                    self._normalize_account_type(account.get("type")) not in route.account_types
                    or (getattr(route, "account_identities", None) is not None
                        and self._stable_account_identity(account) not in route.account_identities)
                ):
                    raise AdmissionLost("original text account cannot serve model")
            return self.refresh_access_token(token, event="admitted_text_request") or token
        excluded = set(excluded_tokens or set())
        with self._lock:
            candidates = [
                token
                for account in self._accounts.values()
                if not account.get("managed_disabled")
                   and account.get("status") not in {"禁用", "异常", "限流"}
                   and (
                       route is None
                       or (
                           self._normalize_account_type(account.get("type")) in route.account_types
                           and (getattr(route, "account_identities", None) is None
                                or self._stable_account_identity(account) in route.account_identities)
                       )
                   )
                   and (token := account.get("access_token") or "")
                   and token not in excluded
            ]
            if not candidates:
                if route is None or route.allow_anonymous:
                    return ""
                from services.model_service import ModelUnavailableError

                raise ModelUnavailableError(
                    f"model {requested_model!r} is not available to any active account"
                )
            access_token = candidates[self._index % len(candidates)]
            self._index += 1
        return self.refresh_access_token(access_token, event="get_text_access_token") or access_token

    def mark_text_used(self, access_token: str) -> None:
        if not access_token:
            return
        with self._lock:
            access_token = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(access_token)
            if current is None:
                return
            next_item = dict(current)
            next_item["last_used_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            account = self._normalize_account(next_item)
            if account is None:
                return
            self._accounts[access_token] = account
            self._save_accounts()

    def remove_invalid_token(self, access_token: str, event: str, quiet: bool = False) -> bool:
        managed = bool((self.get_account(access_token) or {}).get("managed_owner"))
        if managed or not config.auto_remove_invalid_accounts:
            self.update_account(access_token, {"status": "异常", "quota": 0}, quiet=quiet)
            return False
        removed = bool(self.delete_accounts([access_token])["removed"])
        if removed:
            log_service.add(LOG_TYPE_ACCOUNT, "自动移除异常账号",
                            {"source": event, "token": anonymize_token(access_token)})
        elif access_token:
            self.update_account(access_token, {"status": "异常", "quota": 0}, quiet=quiet)
        return removed

    def get_account(self, access_token: str) -> dict | None:
        if not access_token:
            return None
        with maintenance_entry(self._lock):
            access_token = self._resolve_access_token_locked(access_token)
            account = self._accounts.get(access_token)
            return self._copy_account(account) if account else None

    def list_accounts(self) -> list[dict]:
        """返回所有账号的副本，并为每个账号附加当前图片在途数 image_inflight。

        image_inflight 为内存态并发计数(账号正在生成、尚未结束的图片数)。号池空闲时
        若某账号该值持续 > 0，说明其并发槽位泄漏、已被静默排除出调度，可借此在 UI 上诊断。
        """
        with maintenance_entry(self._lock, bounded=True):
            result = []
            for item in self._accounts.values():
                account = self._copy_account(item)
                token = account.get("access_token") or ""
                account["image_inflight"] = int(self._image_inflight.get(token, 0))
                result.append(account)
            return result

    def list_pool_accounts(self) -> list[dict]:
        """Read-only, secret-free snapshot. Does not adopt legacy accounts."""
        from services.owned_accounts import public_pool_account
        from services.request_context import account_read_window
        with account_read_window(), bounded_lock(self._lock):
            return [public_pool_account(account) for account in self._accounts.values()]

    def list_owned_accounts(self, owner: str) -> list[dict]:
        from services.owned_accounts import public_owned_account
        with self._lock:
            return [public_owned_account(a) for a in self._accounts.values()
                    if a.get("managed_owner") == owner and a.get("managed_account_id")]

    def _identity_matches_locked(self, identity: tuple[str, str]) -> list[tuple[str, dict]]:
        return [
            (token, account)
            for token, account in self._accounts.items()
            if self._account_identity(account) == identity
        ]

    def _chat_identity_matches_locked(
        self, identity: tuple[str, str], chat_identity: tuple[str, str] | None = None,
    ) -> list[tuple[str, dict]]:
        matches = self._identity_matches_locked(identity)
        known = {token for token, _account in matches}
        for token, account in self._accounts.items():
            if (token not in known and account.get("source_type") in {"web", "oauth_login", "password"}
                    and (not self._jwt_subject(token) or identity == chat_identity)
                    and account.get("capacity_observed_at")
                    and str(account.get("user_id") or "").strip() == (chat_identity or identity)[0]
                    and self._validated_workspace_id(account.get("account_id")) == (chat_identity or identity)[1]):
                matches.append((token, account))
        return matches

    def _has_invalid_exact_identity_locked(self, identity: tuple[str, str]) -> bool:
        subject, account_id = identity
        return any(
            self._jwt_subject(account.get("access_token")) == subject
            and self._validated_workspace_id(account.get("account_id")) == account_id
            and self._account_identity(account) != identity
            for account in self._accounts.values()
        )

    def _account_ref_matches_locked(self, account_ref: str) -> list[tuple[str, dict]]:
        expected = str(account_ref or "").strip()
        if not expected:
            return []
        return [
            (token, account)
            for token, account in self._accounts.items()
            if self.pool_account_ref(account) == expected or self.codex_authorization_ref(account) == expected
        ]

    def _pool_account_locked(self, account_ref: str) -> tuple[str, dict]:
        matches = self._account_ref_matches_locked(account_ref)
        if len(matches) > 1:
            raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
        if not matches:
            raise KeyError("account not found")
        return matches[0]

    def set_pool_account_enabled(self, account_ref: str, enabled: bool) -> dict:
        from services.owned_accounts import public_pool_account, utc_now
        with self._image_slot_condition:
            token, current = self._pool_account_locked(account_ref)
            requested_disabled = not enabled
            if bool(current.get("managed_disabled")) == requested_disabled:
                return public_pool_account(current)
            item = dict(current)
            item["managed_disabled"] = requested_disabled
            item["managed_updated_at"] = utc_now()
            # Re-enabled rows require a successful route refresh before either
            # execution selector can use them again. Preserve the last real
            # quota observation; disabling is a selector state, not a quota
            # observation.
            item["status"] = "禁用"
            account = self._normalize_account(item)
            before = self._accounts[token]
            self._accounts[token] = account
            try:
                self._save_accounts()
            except Exception:
                self._accounts[token] = before
                raise
            self._image_slot_condition.notify_all()
            return public_pool_account(account)

    def set_pool_account_label(self, account_ref: str, label: str) -> dict:
        from services.owned_accounts import public_pool_account, utc_now
        normalized_label = str(label or "").strip()
        if len(normalized_label) > 80:
            raise ValueError("label is too long")
        with self._lock:
            token, current = self._pool_account_locked(account_ref)
            item = self._normalize_account({
                **current,
                "managed_label": normalized_label or None,
                "managed_updated_at": utc_now(),
            })
            before = self._accounts[token]
            self._accounts[token] = item
            try:
                self._save_accounts()
            except Exception:
                self._accounts[token] = before
                raise
            return public_pool_account(item)

    @staticmethod
    def _chat_authorization_saved(account: dict) -> bool:
        return (
            str(account.get("source_type") or "").strip().lower()
            in {"web", "oauth_login", "password"}
            and bool(str(account.get("access_token") or "").strip())
        )

    def _refresh_pool_chat(self, account_ref: str, *, deadline=None, before_read=None) -> None:
        from services.owned_accounts import utc_now
        with self._lock:
            token, account = self._pool_account_locked(account_ref)
            if not self._chat_authorization_saved(account):
                return
        # The bounded send-edge read uses the already selected authorization.
        # Credential recovery remains the existing queue/account refresh path.
        if deadline is None:
            token = self.refresh_access_token(token, event="workbench_pool_chat_refresh") or token
        with self._lock:
            token, account = self._pool_account_locked(account_ref)
            if not self._chat_authorization_saved(account):
                return
            expected = (token, str(account.get("account_id") or ""))
            expected_capacity = self._capacity_observation_revision(account)
            observed_at = utc_now()
            # /backend-api/me.id is a Chat user ID, not the OAuth JWT sub.
            # Compare each upstream identity to its own persisted namespace.
            # The credential CAS below still fences rotations of this row.
            expected_user = str(account.get("user_id") or "").strip()
            expected_workspace = self._validated_workspace_id(account.get("account_id"))
        try:
            observed_identity, info = (self._verified_chat_info(token) if deadline is None and before_read is None
                else self._verified_chat_info(token, deadline=deadline, before_read=before_read))
            if ((expected_user and observed_identity[0] != expected_user)
                    or (expected_workspace and observed_identity[1] != expected_workspace)):
                raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        except Exception as exc:
            from services.request_context import AdmissionLost
            if isinstance(exc, AdmissionLost):
                raise
            self.update_account(
                token,
                {"capacity_read_failed_at": utc_now(), "managed_updated_at": utc_now()},
                quiet=True,
                expected_credentials=expected,
                expected_capacity_observation=expected_capacity,
            )
            return
        updates = {
            "user_id": observed_identity[0],
            "account_id": observed_identity[1],
            "limits_progress": info.get("limits_progress") if isinstance(info.get("limits_progress"), list) else [],
            "quota": info.get("quota") if type(info.get("quota")) is int and info["quota"] >= 0 else None,
            # This is the limits request's actual paced send time, not the
            # refresh start or its possibly much later completion time.
            "capacity_observed_at": info.get("capacity_observed_at") or observed_at,
            "capacity_used_since_observation": False,
            "capacity_read_failed_at": None,
            "managed_updated_at": utc_now(),
        }
        if (account.get("status") in {"异常", "限流"} and not account.get("managed_disabled")
                and info.get("status") in {"正常", "限流"}
                and (account.get("status") != "限流" or (
                    info.get("status") == "正常"
                    and self.image_account_capacity({**account, **updates, "status": "正常"}) > 0))):
            updates.update(
                status=info["status"], invalid_count=0, last_invalid_at=None,
                last_refresh_error=None, last_refresh_error_at=None,
            )
        if isinstance(info.get("email"), str):
            updates["email"] = info["email"]
        self.update_account(token, updates, quiet=True, expected_credentials=expected,
                            expected_capacity_observation=expected_capacity)

    def _refresh_pool_account_once(
        self, account_ref: str, routes: tuple[str, ...], stale_only: bool,
    ) -> dict:
        from services.codex_service import codex_service
        from services.owned_accounts import observation_is_fresh, public_pool_account, chat_projection

        with self._lock:
            token, account = self._pool_account_locked(account_ref)
            snapshot = self._copy_account(account)
        if "chat" in routes and self._chat_authorization_saved(snapshot):
            chat = chat_projection(snapshot)
            if (not stale_only or snapshot.get("status") == "异常"
                    or not observation_is_fresh(chat.get("observed_at"))):
                self._refresh_pool_chat(account_ref)
        with self._lock:
            token, account = self._pool_account_locked(account_ref)
            snapshot = self._copy_account(account)
        if "codex" in routes and codex_service.account_projection(snapshot)["authorization_status"] == "saved":
            projection = codex_service.account_projection(snapshot)
            if not stale_only or not codex_service._observation_fresh(projection):
                codex_service.refresh_account(token)
        with self._lock:
            token, account = self._pool_account_locked(account_ref)
            chat = chat_projection(account)
            codex = codex_service.account_projection(account)
            route_observed = (
                chat["state"] == "observed" and observation_is_fresh(chat.get("observed_at"))
            ) or (
                codex["state"] in {"observed", "limited"}
                and codex_service._observation_fresh(codex)
            )
            if (not account.get("managed_disabled") and account.get("status") == "禁用"
                    and route_observed):
                updated = self._normalize_account({**account, "status": "正常"})
                before = self._accounts[token]
                self._accounts[token] = updated
                try:
                    self._save_accounts()
                except Exception:
                    self._accounts[token] = before
                    raise
                account = updated
            return public_pool_account(account)

    def refresh_pool_account(
        self, account_ref: str, routes: list[str] | tuple[str, ...], stale_only: bool,
    ) -> dict:
        normalized_routes = tuple(dict.fromkeys(str(route) for route in routes))
        signature = (normalized_routes, bool(stale_only))
        while True:
            with self._pool_refresh_lock:
                existing = self._pool_refreshes.get(account_ref)
                if existing is None:
                    future: Future = Future()
                    self._pool_refreshes[account_ref] = (signature, future)
                    owner = True
                else:
                    existing_signature, future = existing
                    owner = False
            if owner:
                break
            result = future.result()
            if existing_signature == signature:
                return result
        try:
            result = self._refresh_pool_account_once(account_ref, normalized_routes, bool(stale_only))
        except BaseException as exc:
            future.set_exception(exc)
            raise
        else:
            future.set_result(result)
            return result
        finally:
            with self._pool_refresh_lock:
                if self._pool_refreshes.get(account_ref) == (signature, future):
                    self._pool_refreshes.pop(account_ref, None)

    def _attach_codex_locked(
        self,
        token: str,
        current: dict,
        credentials: dict[str, str],
        *,
        expected_revision: str | None = None,
        submitted_by: str | None = None,
        observation: dict | None = None,
    ) -> bool:
        incoming = tuple(
            credentials[key]
            for key in ("access_token", "refresh_token", "id_token", "account_id")
        )
        same_credentials = self._codex_credential_fields(current) == incoming
        if expected_revision is not None and self._authorization_revision(current) != expected_revision:
            raise CodexAuthorizationAttachError("codex_authorization_stale_target")

        submissions = current.get("codex_import_submissions")
        submissions = dict(submissions) if isinstance(submissions, dict) else {}
        if submitted_by:
            submissions[submitted_by] = {
                "digest": self.codex_credential_digest(credentials),
                "import_status": "unchanged" if same_credentials else "updated",
            }
        if same_credentials and not submitted_by and observation is None:
            return False

        if observation is not None:
            observation = dict(observation)
        else:
            existing_observation = current.get("codex_observation")
            observation = dict(existing_observation) if isinstance(existing_observation, dict) else {}
            if not same_credentials:
                observation.update({
                    "state": "unknown",
                    "observed_at": None,
                    "failed_at": None,
                    "error_code": None,
                })
        updates = {
            **current,
            "access_token": token,
            "codex_credentials": credentials,
            "codex_observation": observation,
            "codex_import_submissions": submissions,
        }
        if not same_credentials:
            updates.update(
                last_codex_token_refresh_at=None,
                last_codex_token_refresh_error=None,
                last_codex_token_refresh_error_at=None,
            )
        next_item = self._normalize_account(updates)
        if next_item is None:
            raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
        self._accounts[token] = next_item
        try:
            self._save_accounts()
        except Exception:
            self._accounts[token] = current
            raise
        return True

    def codex_login_target(self, owner: str, account_ref: str, *, pool: bool = False) -> dict[str, str]:
        """Resolve a browser-login target without exposing or persisting credentials."""
        with self._lock:
            matches = self._account_ref_matches_locked(account_ref)
            if len(matches) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            if not matches:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            _token, account = matches[0]
            if not pool and account.get("managed_owner") != owner:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            return {
                "account_ref": str(account_ref),
                "revision": self._authorization_revision(account),
            }

    def refresh_codex_observation(
        self,
        owner: str,
        account_ref: str,
        pool: bool = False,
        *,
        force_refresh: bool = False,
    ) -> dict:
        # Resolve only the already selected record. This never imports an account
        # or calls the image/Chat metadata path.
        with self._lock:
            matches = self._account_ref_matches_locked(account_ref)
            if len(matches) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            if not matches or (not pool and matches[0][1].get("managed_owner") != owner):
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            token, account = matches[0]
            # This new management action is exclusively for explicit Codex
            # authorization. Do not enter legacy Chat-token fallback/refresh.
            material = account.get("codex_credentials")
            if not isinstance(material, dict) and account.get("source_type") == "codex":
                material = account
            credentials = self._validated_codex_credentials(material)
            if self._account_identity(account) != self._codex_identity(credentials):
                raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        from services.codex_service import codex_service
        try:
            # Keep the ordinary observation call shape intact for existing
            # callers and test doubles.  The explicit pool-admin operation is
            # the sole path that may force one attached-Codex refresh.
            if force_refresh:
                result = codex_service.refresh_account(token, force_refresh=True)
            else:
                result = codex_service.refresh_account(token)
        except Exception as exc:
            if force_refresh and getattr(exc, "code", None) == "codex_authorization_refresh_failed":
                raise CodexAuthorizationAttachError("codex_authorization_refresh_failed") from None
            raise
        self.codex_login_target(owner, account_ref, pool=pool)
        return result

    @staticmethod
    def codex_credential_digest(credentials: dict) -> str:
        # Internal crash-recovery comparison only, never returned to clients.
        material = json.dumps([credentials.get(key, "") for key in
                               ("access_token", "refresh_token", "id_token", "account_id")],
                              separators=(",", ":")).encode()
        return hashlib.sha256(material).hexdigest()

    def codex_login_completion_readback(
        self,
        owner: str,
        scope: str,
        mode: str,
        account_ref: str,
        authorization_ref: str,
        credential_digest: str,
    ) -> dict[str, object]:
        """Read whether an exchanged authorization was already durably saved.

        This is used only after an interrupted local completion record. It never
        exchanges a code or mutates an account.
        """
        with self._lock:
            # The in-memory cache may have rolled back while replace committed.
            # Only the storage's authoritative snapshot can settle this result.
            persisted = self.storage.confirm_accounts_commit()
            restored = {}
            for item in persisted:
                normalized = self._normalize_account(item)
                if normalized is None:
                    raise RuntimeError("account storage has invalid account")
                restored[normalized["access_token"]] = normalized
            self._accounts = restored
            self._account_commit_uncertain = False
            lookup_ref = authorization_ref if mode == "import" else account_ref
            matches = self._account_ref_matches_locked(lookup_ref)
            if len(matches) != 1:
                return {"applied": False}
            _token, account = matches[0]
            if scope == "owned" and mode != "import" and account.get("managed_owner") != owner:
                return {"applied": False}
            raw = account.get("codex_credentials")
            try:
                credentials = self._validated_codex_credentials(raw)
            except CodexAuthorizationAttachError:
                return {"applied": False}
            stored_ref = self._authorization_ref(*self._codex_identity(credentials))
            if stored_ref != authorization_ref or self.codex_credential_digest(credentials) != credential_digest:
                return {"applied": False}
            submissions = account.get("codex_import_submissions")
            submission = submissions.get(owner) if isinstance(submissions, dict) else None
            if mode == "import" and (
                not isinstance(submission, dict) or submission.get("digest") != credential_digest
            ):
                return {"applied": False}
            return {
                "applied": True,
                "account_ref": self.codex_authorization_ref(account),
                "import_status": submission.get("import_status") if mode == "import" else None,
                "codex": self._submitted_codex_projection(account) if mode == "import" else None,
            }

    @staticmethod
    def _submitted_codex_projection(account: dict) -> dict:
        from services.codex_service import CodexService
        return CodexService.account_projection(account)

    def refresh_submitted_codex_observation(self, owner: str, account_ref: str) -> dict:
        """Read only the authorization this Workbench identity last submitted."""
        with self._lock:
            matches = self._account_ref_matches_locked(account_ref)
            if len(matches) != 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            token, account = matches[0]
            credentials = self._validated_codex_credentials(account.get("codex_credentials"))
            digest = self.codex_credential_digest(credentials)
            submissions = account.get("codex_import_submissions")
            submission = submissions.get(owner) if isinstance(submissions, dict) else None
            if not isinstance(submission, dict) or submission.get("digest") != digest:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
        from services.codex_service import codex_service
        observation = codex_service.observe_import_authorization(credentials)
        with self._lock:
            matches = self._account_ref_matches_locked(account_ref)
            if len(matches) != 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            account = matches[0][1]
            credentials = self._validated_codex_credentials(account.get("codex_credentials"))
            submissions = account.get("codex_import_submissions")
            submission = submissions.get(owner) if isinstance(submissions, dict) else None
            if not isinstance(submission, dict) or submission.get("digest") != digest or self.codex_credential_digest(credentials) != digest:
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
            token = matches[0][0]
            updated = dict(account)
            updated["codex_observation"] = observation
            self._accounts[token] = updated
            try:
                self._save_accounts()
            except Exception:
                self._accounts[token] = account
                raise
            return self._submitted_codex_projection(updated)

    def attach_codex_authorization(
        self,
        payload: dict,
        account_ref: str | None = None,
        expected_revision: str | None = None,
    ) -> dict:
        """Attach a separately issued Codex authorization to one existing account.

        JWT payloads are used only as trusted management consistency material.
        This method does not authenticate callers and never creates an account.
        """
        credentials = self._validated_codex_credentials(payload)
        identity = self._codex_identity(credentials)
        with self._lock:
            subject, account_id = identity
            invalid_related = self._has_invalid_exact_identity_locked(identity)
            if account_ref:
                exact = self._account_ref_matches_locked(account_ref)
                if len(exact) > 1:
                    raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
                if not exact:
                    raise CodexAuthorizationAttachError("codex_authorization_account_not_found")
                if self._account_identity(exact[0][1]) != identity:
                    raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            else:
                exact = self._identity_matches_locked(identity)

            if len(exact) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            if exact and invalid_related:
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            if not exact:
                related = any(
                    self._jwt_subject(account.get("access_token")) == subject
                    or self._validated_workspace_id(account.get("account_id")) == account_id
                    for account in self._accounts.values()
                )
                if related or invalid_related:
                    raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
                raise CodexAuthorizationAttachError("codex_authorization_account_not_found")

            token, current = exact[0]
            changed = self._attach_codex_locked(
                token,
                current,
                credentials,
                expected_revision=expected_revision,
            )
        if changed:
            log_service.add(LOG_TYPE_ACCOUNT, "附加 Codex 独立授权", {"status": "成功"})
        return {"attached": True}

    def attach_owned_codex_authorization(
        self,
        owner: str,
        managed_account_id: str,
        payload: dict,
        *,
        expected_revision: str | None = None,
    ) -> dict:
        credentials = self._validated_codex_credentials(payload)
        identity = self._codex_identity(credentials)
        with self._lock:
            exact = [
                (token, account)
                for token, account in self._accounts.items()
                if account.get("managed_owner") == owner
                and account.get("managed_account_id") == managed_account_id
            ]
            if not exact:
                raise KeyError("account not found")
            if len(exact) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            token, current = exact[0]
            identity_matches = self._identity_matches_locked(identity)
            if len(identity_matches) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            if self._has_invalid_exact_identity_locked(identity):
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            if self._account_identity(current) != identity:
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            changed = self._attach_codex_locked(
                token,
                current,
                credentials,
                expected_revision=expected_revision,
            )
        if changed:
            log_service.add(LOG_TYPE_ACCOUNT, "附加 Codex 独立授权", {"status": "成功"})
        return {"attached": True}

    def import_owned_codex_authorization(self, owner: str, payload: dict, *, verified_exchange: bool = False) -> dict:
        from services.owned_accounts import utc_now
        from services.codex_service import codex_service

        credentials = self._validated_codex_credentials(payload)
        identity = self._codex_identity(credentials)
        with self._lock:
            initial_matches = self._identity_matches_locked(identity)
            if len(initial_matches) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            initial_revision = (
                (initial_matches[0][0], self._authorization_revision(initial_matches[0][1]))
                if initial_matches else None
            )
            attached_refresh = ""
            prior_id = ""
            if initial_matches:
                current = initial_matches[0][1]
                attached = current.get("codex_credentials")
                if isinstance(attached, dict):
                    attached_refresh = str(attached.get("refresh_token") or "").strip()
                    prior_id = str(attached.get("id_token") or "").strip()
                primary_refresh = str(current.get("refresh_token") or "").strip()
                legacy_primary_codex = current.get("source_type") == "codex" and not isinstance(attached, dict)
                if legacy_primary_codex:
                    prior_id = str(current.get("id_token") or "").strip()
                if (credentials["refresh_token"] == primary_refresh
                        and credentials["refresh_token"] != attached_refresh
                        and not legacy_primary_codex):
                    raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            same_codex_refresh = bool(initial_matches and credentials["refresh_token"] == attached_refresh and attached_refresh)
            if initial_matches and legacy_primary_codex and credentials["refresh_token"] == primary_refresh:
                same_codex_refresh = True
            if same_codex_refresh and not verified_exchange:
                # The protected bearer read cannot authenticate a newly
                # supplied ID token. Keep the trusted stored Codex value.
                if not prior_id:
                    raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
                credentials = self._validated_codex_credentials({**credentials, "id_token": prior_id})
        # A decoded JWT is forgeable. The official device exchange already
        # proves issuance. Every newly submitted manual refresh token must
        # pass one official OAuth exchange, regardless of submitter or whether
        # this is the first pool record. Active Codex refresh tokens are read
        # without exchange so a failed import cannot consume them.
        exchanged_refresh = not verified_exchange and not same_codex_refresh
        if exchanged_refresh:
            try:
                refreshed = self._request_access_token_refresh(
                    credentials["refresh_token"], {"source_type": "codex"}, timeout=20,
                )
            except Exception:
                raise CodexAuthorizationAttachError("codex_authorization_refresh_unverified") from None
            trusted_id = str(refreshed.get("id_token") or prior_id).strip()
            if not trusted_id:
                raise CodexAuthorizationAttachError("codex_authorization_refresh_unverified")
            credentials = self._validated_codex_credentials({
                **credentials,
                "access_token": refreshed.get("access_token") or "",
                "refresh_token": refreshed.get("refresh_token") or credentials["refresh_token"],
                "id_token": trusted_id,
            })
            if self._codex_identity(credentials) != identity:
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
        observation = codex_service.observe_import_authorization(credentials)
        if (verified_exchange or exchanged_refresh) and observation["state"] == "auth_required":
            # OAuth just issued this bearer. Two immediate 401 reads may be
            # propagation lag; only a later persisted read can classify it
            # as a credential that actually needs reauthorization.
            observation = {**observation, "state": "read_failed", "error_code": "usage_unverified"}
        if not verified_exchange and not exchanged_refresh and observation["state"] not in {"observed", "limited"} and not observation.get("verified"):
            raise CodexAuthorizationAttachError("codex_authorization_upstream_unverified")
        with self._lock:
            matches = self._identity_matches_locked(identity)
            if len(matches) > 1:
                raise CodexAuthorizationAttachError("codex_authorization_account_ambiguous")
            if self._has_invalid_exact_identity_locked(identity):
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            if matches:
                token, current = matches[0]
                same_credentials = self._codex_credential_fields(current) == tuple(
                    credentials[key] for key in ("access_token", "refresh_token", "id_token", "account_id")
                )
                if not same_credentials and (
                    initial_revision is None
                    or initial_revision != (token, self._authorization_revision(current))
                ):
                    raise CodexAuthorizationAttachError("codex_authorization_stale_target")
                try:
                    self._attach_codex_locked(token, current, credentials, submitted_by=owner, observation=observation)
                except AccountCommitUncertain:
                    if verified_exchange:
                        raise
                    return self._readback_manual_codex_import(owner, identity, credentials)
                account = self._accounts[token]
                return {
                    "authorization_ref": self.codex_authorization_ref(account),
                    "import_status": "unchanged" if same_credentials else "updated",
                    "codex": self._submitted_codex_projection(account),
                }

            token = credentials["access_token"]
            if initial_revision is not None:
                raise CodexAuthorizationAttachError("codex_authorization_stale_target")
            if token in self._accounts:
                raise CodexAuthorizationAttachError("codex_authorization_account_conflict")
            account = self._normalize_account({
                **credentials,
                "access_token": token,
                "source_type": "codex",
                "status": "正常",
                "quota": None,
                "managed_owner": owner,
                "managed_account_id": uuid.uuid4().hex,
                "managed_updated_at": utc_now(),
                "codex_credentials": credentials,
                "codex_observation": observation,
                "codex_import_submissions": {owner: {
                    "digest": self.codex_credential_digest(credentials),
                    "import_status": "created",
                }},
            })
            if account is None:
                raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
            self._accounts[token] = account
            try:
                self._save_accounts()
            except AccountCommitUncertain:
                self._accounts.pop(token, None)
                if verified_exchange:
                    raise
                receipt = self._readback_manual_codex_import(owner, identity, credentials)
                self._cumulative_total += 1
                self._save_cumulative_total()
                return receipt
            except Exception:
                self._accounts.pop(token, None)
                raise
            self._cumulative_total += 1
            self._save_cumulative_total()
            return {
                "authorization_ref": self.codex_authorization_ref(account),
                "import_status": "created",
                "codex": self._submitted_codex_projection(account),
            }

    def _readback_manual_codex_import(
        self, owner: str, identity: tuple[str, str], credentials: dict[str, str],
    ) -> dict:
        # Called under the import lock. A second lock acquisition through
        # codex_login_completion_readback would deadlock this AccountService.
        authorization_ref = self._authorization_ref(*identity)
        digest = self.codex_credential_digest(credentials)
        try:
            persisted = self.storage.confirm_accounts_commit()
            restored = {}
            for item in persisted:
                account = self._normalize_account(item)
                if account is None or account["access_token"] in restored:
                    raise RuntimeError("account storage has invalid account")
                restored[account["access_token"]] = account
            self._accounts = restored
            self._account_commit_uncertain = False
        except Exception:
            raise CodexAuthorizationAttachError("codex_authorization_import_unknown") from None
        matches = self._account_ref_matches_locked(authorization_ref)
        if len(matches) != 1:
            raise CodexAuthorizationAttachError("codex_authorization_import_unknown")
        account = matches[0][1]
        try:
            stored_credentials = self._validated_codex_credentials(account.get("codex_credentials"))
        except CodexAuthorizationAttachError:
            raise CodexAuthorizationAttachError("codex_authorization_import_unknown") from None
        submissions = account.get("codex_import_submissions")
        submission = submissions.get(owner) if isinstance(submissions, dict) else None
        if (self.codex_credential_digest(stored_credentials) != digest
                or not isinstance(submission, dict) or submission.get("digest") != digest
                or submission.get("import_status") not in {"created", "updated", "unchanged"}):
            raise CodexAuthorizationAttachError("codex_authorization_import_unknown")
        return {
            "authorization_ref": authorization_ref,
            "import_status": submission["import_status"],
            "codex": self._submitted_codex_projection(account),
        }

    def _readback_manual_chat_import(
        self, old_token: str, previous: dict, replacement: dict, identity: tuple[str, str],
    ) -> dict:
        from services.owned_accounts import observed_capacity

        next_token = replacement["access_token"]
        expected_revision = self._authorization_revision({**previous, **replacement})
        try:
            with self._image_slot_condition:
                persisted = self.storage.confirm_accounts_commit()
                restored = {}
                for item in persisted:
                    account = self._normalize_account(item)
                    if account is None or account["access_token"] in restored:
                        raise RuntimeError("account storage has invalid account")
                    restored[account["access_token"]] = account
                account = restored.get(next_token)
                applied = bool(
                    account and self._account_identity(account) == identity
                    and self._authorization_revision(account) == expected_revision
                    and account.get("managed_owner") == previous.get("managed_owner")
                    and account.get("managed_account_id") == previous.get("managed_account_id")
                )
                self._accounts = restored
                self._account_commit_uncertain = False
                if applied and next_token != old_token:
                    self._token_aliases[old_token] = next_token
                    old_inflight = int(self._image_inflight.pop(old_token, 0))
                    if old_inflight:
                        self._image_inflight[next_token] = int(self._image_inflight.get(next_token, 0)) + old_inflight
                    self._image_slot_condition.notify_all()
        except Exception:
            raise CodexAuthorizationAttachError("chat_authorization_import_unknown") from None
        if not applied:
            raise CodexAuthorizationAttachError("chat_authorization_import_unknown")
        return self._chat_import_receipt(account, "updated")

    @classmethod
    def _chat_import_receipt(cls, account: dict, import_status: str) -> dict:
        from services.owned_accounts import observed_capacity

        return {
            "authorization_ref": cls.pool_account_ref(account),
            "import_status": import_status,
            "route": "chat",
            "capacity": observed_capacity(account),
        }

    def _import_verified_chat_account(
        self, owner: str, payload: dict, source_type: str, account_ref: str | None = None,
        *, verified_oauth: bool = False,
    ) -> dict:
        from services.owned_accounts import public_owned_account, utc_now

        token = str(payload.get("access_token") or "").strip()
        subject = self._jwt_subject(token) or (self._jwt_subject(payload.get("id_token")) if verified_oauth else "")
        workspace_ids = self._jwt_workspace_ids(token, payload.get("id_token"))
        supplied_workspace = str(payload.get("account_id") or "").strip()
        if supplied_workspace:
            parsed_workspace = self._validated_workspace_id(supplied_workspace)
            if parsed_workspace is None:
                raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
            workspace_ids.add(parsed_workspace)
        if len(workspace_ids) > 1:
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        identity = (subject, next(iter(workspace_ids))) if subject and len(workspace_ids) == 1 else None
        related = None
        observation = None
        expected_capacity = None
        capacity_observed_at = None
        with self._lock:
            if account_ref:
                target_token, target = self._pool_account_locked(account_ref)
                target_identity = self._account_identity(target)
                if target_identity is None:
                    target_subject = str(target.get("user_id") or "").strip()
                    target_workspace = self._validated_workspace_id(target.get("account_id"))
                    target_identity = (
                        (target_subject, target_workspace)
                        if target_subject and target_workspace else None
                    )
                if target_identity is None:
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                if identity is not None and identity != target_identity:
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                identity = target_identity
                related = (
                    target_token,
                    self._authorization_revision(target),
                    dict(target),
                )
            elif self._resolve_access_token_locked(token) != token:
                raise CodexAuthorizationAttachError("chat_authorization_stale_target")
            current = self._accounts.get(token) if not account_ref else None
            if current:
                if current.get("source_type") not in {"web", "oauth_login", "password", "codex"}:
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                changed_material = any(
                    str(payload.get(key) or "").strip()
                    and str(payload[key]).strip() != str(current.get(key) or "").strip()
                    for key in ("refresh_token", "id_token", "account_id")
                )
                if (not changed_material and current.get("source_type") != "codex"
                        and current.get("status") != "异常"):
                    if current.get("managed_owner") == owner:
                        return public_owned_account(current)
                    return self._chat_import_receipt(current, "unchanged")
                current_identity = self._account_identity(current)
                if identity and current_identity and identity != current_identity:
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                identity = current_identity or identity
                related = (token, self._authorization_revision(current), dict(current))
            elif identity is not None:
                matches = self._chat_identity_matches_locked(identity)
                if len(matches) > 1:
                    raise CodexAuthorizationAttachError("chat_authorization_account_ambiguous")
                if self._has_invalid_exact_identity_locked(identity):
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                if matches:
                    old_token, old_account = matches[0]
                    if old_account.get("source_type") not in {"web", "oauth_login", "password", "codex"}:
                        raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                    related = (old_token, self._authorization_revision(old_account), dict(old_account))

        if related is None and identity is None:
            with self._lock:
                capacity_observed_at = utc_now()
                capacity_before_probe = {
                    key: self._capacity_observation_revision(value)
                    for key, value in self._accounts.items()
                }
            chat_identity, preliminary_info = self._verified_chat_info(token)
            observation = (token, chat_identity, preliminary_info)
            identity = (subject or chat_identity[0], chat_identity[1])
            with self._lock:
                if self._resolve_access_token_locked(token) != token or token in self._accounts:
                    raise CodexAuthorizationAttachError("chat_authorization_stale_target")
                matches = self._chat_identity_matches_locked(identity, chat_identity)
                if len(matches) > 1:
                    raise CodexAuthorizationAttachError("chat_authorization_account_ambiguous")
                if self._has_invalid_exact_identity_locked(identity):
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                if matches:
                    old_token, old_account = matches[0]
                    if old_account.get("source_type") not in {"web", "oauth_login", "password", "codex"}:
                        raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
                    related = (old_token, self._authorization_revision(old_account), dict(old_account))
                    expected_capacity = capacity_before_probe.get(old_token)
                    if expected_capacity is None:
                        # The matched row appeared during identity discovery;
                        # acquire its own capacity evidence after its snapshot.
                        observation = None

        if related is not None:
            old_token, revision, previous = related
            if expected_capacity is None:
                expected_capacity = self._capacity_observation_revision(previous)
                capacity_observed_at = utc_now()
            if identity is None:
                identity, _old_info = self._verified_chat_info(old_token)
            replacement, verified_identity, info = self._verified_chat_import_material(
                payload, source_type, previous, identity, verified_oauth=verified_oauth,
                observation=observation,
            )
            replacement["source_type"] = source_type
            stored_identity = (
                str(previous.get("user_id") or "").strip(),
                self._validated_workspace_id(previous.get("account_id")),
            )
            if (self._chat_authorization_saved(previous)
                    and (not previous.get("capacity_observed_at")
                         or stored_identity != (info.get("user_id"), verified_identity[1])
                         or self._account_identity(previous) is None)):
                old_identity, _old_info = self._verified_chat_info(old_token)
                if old_identity != (info.get("user_id"), verified_identity[1]):
                    raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
            try:
                self._apply_refreshed_tokens(
                    old_token, replacement, "workbench_chat_authorization_import",
                    expected_revision=revision, chat_info=info,
                    expected_capacity_observation=expected_capacity,
                    capacity_observed_at=capacity_observed_at,
                )
            except AccountCommitUncertain:
                return self._readback_manual_chat_import(old_token, previous, replacement, verified_identity)
            with self._lock:
                account = self._accounts.get(replacement["access_token"])
                if account is None:
                    raise CodexAuthorizationAttachError("chat_authorization_stale_target")
                return self._chat_import_receipt(account, "updated")

        replacement, verified_identity, info = self._verified_chat_import_material(
            payload, source_type, None, identity, verified_oauth=verified_oauth,
            observation=observation,
        )
        replacement["source_type"] = source_type
        new_token = replacement["access_token"]
        now = utc_now()
        account = self._normalize_account({
            **replacement,
            "account_id": verified_identity[1],
            "user_id": info.get("user_id"),
            "source_type": source_type if source_type in {"web", "oauth_login", "password"} else "web",
            "managed_owner": owner,
            "managed_account_id": uuid.uuid4().hex,
            "managed_updated_at": now,
            "status": info.get("status") if info.get("status") in {"正常", "限流"} else "正常",
            "quota": info.get("quota") if type(info.get("quota")) is int and info["quota"] >= 0 else None,
            "limits_progress": info.get("limits_progress") if isinstance(info.get("limits_progress"), list) else [],
            "capacity_observed_at": now,
            "capacity_used_since_observation": False,
            "capacity_read_failed_at": None,
        })
        if account is None:
            raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
        with self._lock:
            if (self._resolve_access_token_locked(token) != token or token in self._accounts
                    or new_token in self._accounts or self._chat_identity_matches_locked(verified_identity)
                    or self._has_invalid_exact_identity_locked(verified_identity)):
                raise CodexAuthorizationAttachError("chat_authorization_stale_target")
            self._accounts[new_token] = account
            try:
                self._save_accounts()
            except AccountCommitUncertain:
                self._accounts.pop(new_token, None)
                try:
                    persisted = self.storage.confirm_accounts_commit()
                    restored = {}
                    for item in persisted:
                        normalized = self._normalize_account(item)
                        if normalized is None or normalized["access_token"] in restored:
                            raise RuntimeError("account storage has invalid account")
                        restored[normalized["access_token"]] = normalized
                    self._accounts = restored
                    self._account_commit_uncertain = False
                    saved = restored.get(new_token)
                    if (saved is None or self._authorization_revision(saved) != self._authorization_revision(account)
                            or saved.get("managed_owner") != owner
                            or saved.get("managed_account_id") != account.get("managed_account_id")
                            or str(saved.get("user_id") or "") != str(info.get("user_id") or "")
                            or self._validated_workspace_id(saved.get("account_id")) != verified_identity[1]):
                        raise RuntimeError("account import not confirmed")
                except Exception:
                    raise CodexAuthorizationAttachError("chat_authorization_import_unknown") from None
                return public_owned_account(saved)
            except Exception:
                self._accounts.pop(new_token, None)
                raise
            return public_owned_account(account)

    def chat_login_committed_receipt(self, credentials: dict, account_ref: str | None = None) -> dict | None:
        # Read back only exact material already issued by the scoped OAuth
        # exchange. Do not refresh it or change account ownership on recovery.
        with self._lock:
            if getattr(self, "_account_commit_uncertain", False):
                persisted = self.storage.confirm_accounts_commit()
                restored = {}
                for item in persisted:
                    normalized = self._normalize_account(item)
                    if normalized is None or normalized["access_token"] in restored:
                        raise RuntimeError("account storage has invalid account")
                    restored[normalized["access_token"]] = normalized
                self._accounts = restored
                self._account_commit_uncertain = False
            account = self._accounts.get(str(credentials.get("access_token") or ""))
            if not account or not self._chat_authorization_saved(account):
                return None
            if any(str(account.get(key) or "") != str(credentials.get(key) or "")
                   for key in ("refresh_token", "id_token") if credentials.get(key)):
                return None
            if account_ref and self.pool_account_ref(account) != account_ref:
                raise CodexAuthorizationAttachError("chat_authorization_account_conflict")
            # An identical OAuth exchange still needs a protected Chat read
            # before a previously abnormal row can become dispatchable again.
            if account.get("status") == "异常":
                return None
            return self._chat_import_receipt(account, "unchanged")

    def import_owned_account(self, owner: str, payload: dict, *, verified_oauth: bool = False) -> dict:
        from services.owned_accounts import public_owned_account, utc_now
        # Only existing token-based import is offered. Imported metadata cannot
        # assign ownership, quotas, status, proxy settings or a session binding.
        token = str(payload.get("access_token") or "").strip()
        if not token:
            raise ValueError("access_token is required")
        with self._lock:
            if getattr(self, "_account_commit_uncertain", False):
                persisted = self.storage.confirm_accounts_commit()
                restored = {}
                for item in persisted:
                    account = self._normalize_account(item)
                    if account is None:
                        raise RuntimeError("account storage has invalid account")
                    restored[account["access_token"]] = account
                self._accounts = restored
                self._account_commit_uncertain = False
        source_type = self._normalize_source_type(payload.get("source_type"))
        account_ref = str(payload.get("account_ref") or "").strip() or None
        if source_type == "codex" and all(
            str(payload.get(key) or "").strip()
            for key in ("access_token", "refresh_token", "id_token", "account_id")
        ):
            return self.import_owned_codex_authorization(owner, payload)

        if source_type != "codex":
            return self._import_verified_chat_account(owner, payload, source_type, account_ref, verified_oauth=verified_oauth)
        if any(str(payload.get(key) or "").strip() for key in ("refresh_token", "id_token", "account_id")):
            raise CodexAuthorizationAttachError("codex_authorization_invalid_material")
        with self._lock:
            submitted_token = token
            token = self._resolve_access_token_locked(token)
            if token != submitted_token:
                raise CodexAuthorizationAttachError("codex_authorization_stale_target")
            current = self._accounts.get(token)
            if current and current.get("managed_owner") != owner:
                if token != submitted_token:
                    raise ValueError("account already exists outside your account scope")
                from services.owned_accounts import observed_capacity
                return {
                    "authorization_ref": self.pool_account_ref(current),
                    "import_status": "unchanged",
                    "route": "chat",
                    "capacity": observed_capacity(current),
                }
            if current is None:
                subject = self._jwt_subject(token)
                workspace_ids = self._jwt_workspace_ids(token, payload.get("id_token"))
                if subject and len(workspace_ids) == 1:
                    identity = (subject, next(iter(workspace_ids)))
                    if self._identity_matches_locked(identity) or self._has_invalid_exact_identity_locked(identity):
                        raise ValueError("account already exists outside your account scope")
            item = dict(current or {})
            item.update({key: str(payload[key]).strip() for key in ("refresh_token", "id_token", "account_id") if payload.get(key)})
            item.update(access_token=token, managed_owner=owner,
                        managed_account_id=item.get("managed_account_id") or uuid.uuid4().hex,
                        managed_updated_at=utc_now())
            if not current:
                item["source_type"] = source_type if source_type in {"web", "oauth_login", "password", "codex"} else "web"
            account = self._normalize_account(item)
            self._accounts[token] = account
            self._save_accounts()
            return public_owned_account(account)

    def _owned_token(self, owner: str, account_id: str) -> str:
        with self._lock:
            for token, account in self._accounts.items():
                if account.get("managed_owner") == owner and account.get("managed_account_id") == account_id:
                    return token
        raise KeyError("account not found")

    def refresh_owned_account(self, owner: str, account_id: str) -> dict:
        from services.owned_accounts import public_owned_account, utc_now
        token = self._owned_token(owner, account_id)
        # Codex authorization and capacity are independent of image capacity.
        from services.codex_service import codex_service
        token = self.refresh_access_token(token, event="workbench_account_refresh") or token
        current = self.get_account(token) or {}
        if current.get("source_type") != "codex":
            try:
                self.fetch_remote_info(token, "workbench_account_refresh")
            except Exception:
                self.update_account(token, {"capacity_read_failed_at": utc_now()}, quiet=True)
        codex_service.refresh_account(token)
        account = self.get_account(token)
        if not account or account.get("managed_owner") != owner:
            raise KeyError("account not found")
        # A successful route probe can re-enable a deliberately retained account;
        # an image route failure must never invalidate a working Codex route.
        changes = {"managed_updated_at": utc_now()}
        if not account.get("managed_disabled") and account.get("codex_observation", {}).get("state") in {"observed", "limited"}:
            changes["status"] = "正常"
        account = self.update_account(token, changes, quiet=True)
        return public_owned_account(account)

    def set_owned_account_enabled(self, owner: str, account_id: str, enabled: bool) -> dict:
        from services.owned_accounts import public_owned_account, utc_now
        token = self._owned_token(owner, account_id)
        with self._lock:
            token = self._resolve_access_token_locked(token)
            current = self._accounts.get(token)
            if not current or current.get("managed_owner") != owner:
                raise KeyError("account not found")
            item = dict(current)
            item["managed_disabled"] = not enabled
            item["managed_updated_at"] = utc_now()
            # Re-enabling requires an explicit successful refresh before it can
            # supply new work. Existing receipts and account secrets stay put.
            item["status"] = "禁用"
            if enabled:
                item["quota"] = 0
            self._accounts[token] = item
            self._save_accounts()
            self._image_slot_condition.notify_all()
            return public_owned_account(item)

    def list_limited_tokens(self) -> list[str]:
        with maintenance_entry(self._lock):
            return [
                token
                for item in self._accounts.values()
                if item.get("status") == "限流"
                   and (token := item.get("access_token") or "")
            ]

    def list_normal_tokens(self) -> list[str]:
        with maintenance_entry(self._lock):
            return [
                token
                for item in self._accounts.values()
                if item.get("status") == "正常"
                   and (token := item.get("access_token") or "")
            ]

    @staticmethod
    def _account_payload_token(item: dict) -> str:
        return str(item.get("access_token") or item.get("accessToken") or "").strip()

    @staticmethod
    def _prepare_account_payload(item: dict) -> dict | None:
        if not isinstance(item, dict):
            return None
        access_token = AccountService._account_payload_token(item)
        if not access_token:
            return None
        payload = dict(item)
        payload.pop("accessToken", None)
        payload["access_token"] = access_token
        # CPA/Codex 导出文件里的 `type=codex` 是导出格式，不是号池套餐类型。
        if str(payload.get("type") or "").strip().lower() == "codex":
            payload["export_type"] = "codex"
            payload["source_type"] = "codex"
            payload.pop("type", None)
        if str(payload.get("export_type") or "").strip().lower() == "codex":
            payload["source_type"] = "codex"
        if payload.get("plan_type") and not payload.get("type"):
            payload["type"] = str(payload.get("plan_type") or "").strip()
        return payload

    def add_account_items(self, items: list[dict]) -> dict:
        payloads = [
            payload
            for item in items
            if (payload := self._prepare_account_payload(item)) is not None
        ]
        return self._add_account_payloads(payloads)

    def add_accounts(self, tokens: list[str], source_type: str = "web") -> dict:
        tokens = list(dict.fromkeys(token for token in tokens if token))
        if not tokens:
            return {"added": 0, "skipped": 0, "items": self.list_accounts()}
        return self._add_account_payloads([
            {"access_token": token, "source_type": self._normalize_source_type(source_type)}
            for token in tokens
        ])

    def _add_account_payloads(self, payloads: list[dict]) -> dict:
        deduped: dict[str, dict] = {}
        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            access_token = self._account_payload_token(payload)
            if not access_token:
                continue
            current = deduped.get(access_token, {})
            deduped[access_token] = {**current, **payload, "access_token": access_token}

        if not deduped:
            return {"added": 0, "skipped": 0, "items": self.list_accounts()}

        with maintenance_entry(self._lock, edit=True):
            added = 0
            skipped = 0
            for access_token, payload in deduped.items():
                current = self._accounts.get(access_token)
                if current is None:
                    added += 1
                    self._cumulative_total += 1
                    self._save_cumulative_total()
                    current = {"created_at": self._now()}
                else:
                    skipped += 1
                incoming = dict(payload)
                if access_token in self._accounts:
                    # Re-importing an old export cannot rewind server-owned
                    # consumption/observation state; fresh reads update it.
                    for key in ("success", "fail", "last_used_at", "quota", "limits_progress",
                                "capacity_observed_at", "capacity_used_since_observation",
                                "capacity_read_failed_at", "status", "restore_at"):
                        incoming.pop(key, None)
                if not incoming.get("created_at"):
                    incoming.pop("created_at", None)
                account = self._normalize_account(
                    {
                        **current,
                        **incoming,
                        "access_token": access_token,
                        "type": str(incoming.get("type") or current.get("type") or "free"),
                    }
                )
                if account is not None:
                    self._accounts[access_token] = account
            self._save_accounts()
            items = [dict(item) for item in self._accounts.values()]
            log_service.add(LOG_TYPE_ACCOUNT, f"新增 {added} 个账号，跳过 {skipped} 个",
                            {"added": added, "skipped": skipped})
        return {"added": added, "skipped": skipped, "items": items}

    def delete_accounts(self, tokens: list[str]) -> dict:
        target_set = set(token for token in tokens if token)
        if not target_set:
            return {"removed": 0, "items": self.list_accounts()}
        with maintenance_entry(self._lock, edit=True):
            target_set = {self._resolve_access_token_locked(token) for token in target_set if token}
            removed = sum(self._accounts.pop(token, None) is not None for token in target_set)
            for token in target_set:
                self._image_inflight.pop(token, None)
            self._token_aliases = {
                old: new
                for old, new in self._token_aliases.items()
                if old not in target_set and new not in target_set
            }
            if removed:
                if self._accounts:
                    self._index %= len(self._accounts)
                else:
                    self._index = 0
                self._save_accounts()
                log_service.add(LOG_TYPE_ACCOUNT, f"删除 {removed} 个账号", {"removed": removed})
            items = [dict(item) for item in self._accounts.values()]
        return {"removed": removed, "items": items}

    @staticmethod
    def _capacity_observation_revision(account: dict) -> tuple[int, int, str]:
        # Reuse the persisted consumption counters and last observation rather
        # than letting a slow response certify capacity from before a result.
        return (int(account.get("success") or 0), int(account.get("fail") or 0),
                str(account.get("capacity_observed_at") or ""))

    @classmethod
    def _capacity_observation_can_apply(
        cls, current: dict, expected: tuple[int, int, str] | None, observed_at: str | None,
    ) -> bool:
        if expected is None:
            return True
        actual = cls._capacity_observation_revision(current)
        if expected[:2] != actual[:2]:
            return False
        if expected[2] == actual[2]:
            return True
        # Order concurrent reads by their start, not their completion. A newer
        # zero must survive either completion order; an old positive cannot
        # replace it. Use the existing observation timestamp, no new counter.
        started = cls._parse_time(observed_at)
        saved = cls._parse_time(actual[2])
        return started is not None and saved is not None and started > saved

    def update_account(
        self,
        access_token: str,
        updates: dict,
        quiet: bool = False,
        *,
        expected_credentials: tuple[str, str] | None = None,
        expected_codex_credentials: tuple[str, str] | None = None,
        expected_capacity_observation: tuple[int, int, str] | None = None,
    ) -> dict | None:
        if not access_token:
            return None
        with maintenance_entry(self._lock, edit=True):
            access_token = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(access_token)
            if current is None:
                return None
            # An in-flight Codex observation belongs to the authorization sent,
            # not a replacement reached through a token alias. Compare and
            # update under the same lock as token/account rotation.
            if expected_credentials is not None and expected_credentials != (
                str(current.get("access_token") or ""), str(current.get("account_id") or "")
            ):
                return dict(current)
            if (expected_codex_credentials is not None
                    and expected_codex_credentials != self.codex_authorization_fields(current)):
                return dict(current)
            if not self._capacity_observation_can_apply(
                    current, expected_capacity_observation, updates.get("capacity_observed_at")):
                return dict(current)
            account = self._normalize_account({**current, **updates, "access_token": access_token})
            if account is None:
                return None
            if updates.get("status") == "限流" and account.get("status") == "限流" and config.auto_remove_rate_limited_accounts and not account.get("managed_owner"):
                self._accounts.pop(access_token, None)
                self._save_accounts()
                log_service.add(LOG_TYPE_ACCOUNT, "自动移除限流账号", {"token": anonymize_token(access_token)})
                return None
            self._accounts[access_token] = account
            self._save_accounts()
            if self._capacity_wake and any(current.get(key) != account.get(key) for key in (
                    "limits_progress", "quota", "status", "managed_disabled", "capacity_read_failed_at",
                    "capacity_observed_at", "capacity_used_since_observation")):
                self._capacity_wake()
            if not quiet:
                log_service.add(LOG_TYPE_ACCOUNT, "更新账号",
                                {"token": anonymize_token(access_token), "status": account.get("status")})
            return dict(account)
        return None

    def _should_defer_invalid_token(self, account: dict | None, now: datetime) -> bool:
        if not isinstance(account, dict):
            return False
        created_at = self._parse_time(account.get("created_at"))
        if created_at is not None and (now - created_at).total_seconds() < self._NEW_ACCOUNT_INVALID_GRACE_SECONDS:
            return True
        last_invalid_at = self._parse_time(account.get("last_invalid_at"))
        invalid_count = int(account.get("invalid_count") or 0)
        if invalid_count <= 1:
            return True
        if last_invalid_at is not None and (now - last_invalid_at).total_seconds() < self._INVALID_CONFIRM_SECONDS:
            return True
        return False

    def _record_invalid_token_seen(
        self,
        access_token: str,
        event: str,
        error: str,
        defer_invalid_removal: bool = True,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with self._lock:
            access_token = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(access_token)
            if current is None:
                return True
            should_defer = defer_invalid_removal and self._should_defer_invalid_token(current, now)
            next_item = dict(current)
            next_item["invalid_count"] = int(next_item.get("invalid_count") or 0) + 1
            next_item["last_invalid_at"] = now.isoformat()
            next_item["last_refresh_error"] = str(error or "invalid access token")
            next_item["last_refresh_error_at"] = now.isoformat()
            account = self._normalize_account(next_item)
            if account is not None:
                self._accounts[access_token] = account
                self._save_accounts()
            if should_defer:
                log_service.add(
                    LOG_TYPE_ACCOUNT,
                    "暂缓标记异常账号",
                    {"source": event, "token": anonymize_token(access_token), "error": str(error or "")},
                )
                return False
        return True

    def mark_image_result(self, access_token: str, success: bool, *, release_slot: bool = True) -> dict | None:
        if not access_token:
            return None
        if release_slot:
            self.release_image_slot(access_token)
        with self._lock:
            access_token = self._resolve_access_token_locked(access_token)
            current = self._accounts.get(access_token)
            if current is None:
                return None
            next_item = dict(current)
            next_item["capacity_used_since_observation"] = True
            next_item["last_used_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if success:
                next_item["success"] = int(next_item.get("success") or 0) + 1
                next_item["quota"] = max(0, int(next_item.get("quota") or 0) - 1)
                if next_item["quota"] == 0:
                    next_item["status"] = "限流"
                    next_item["restore_at"] = next_item.get("restore_at") or None
                elif next_item.get("status") == "限流":
                    next_item["status"] = "正常"
            else:
                next_item["fail"] = int(next_item.get("fail") or 0) + 1
            account = self._normalize_account(next_item)
            if account is None:
                return None
            if account.get("status") == "限流" and config.auto_remove_rate_limited_accounts and not account.get("managed_owner"):
                self._accounts.pop(access_token, None)
                self._save_accounts()
                log_service.add(LOG_TYPE_ACCOUNT, "自动移除限流账号", {"token": anonymize_token(access_token)})
                return None
            self._accounts[access_token] = account
            self._save_accounts()
            return dict(account)
        return None

    def fetch_remote_info(
        self,
        access_token: str,
        event: str = "fetch_remote_info",
        defer_invalid_removal: bool = True,
    ) -> dict[str, Any] | None:
        if not access_token:
            raise ValueError("access_token is required")

        from services.owned_accounts import utc_now
        active_token = self.refresh_access_token(access_token, event=f"{event}:preflight") or access_token
        if (self.get_account(active_token) or {}).get("source_type") == "codex":
            # Background refresh must use this authorization's actual route.
            from services.codex_service import codex_service
            observation = codex_service.refresh_account(active_token)
            updates = {}
            if observation.get("state") in {"observed", "limited"}:
                updates["status"] = "正常"
            return self.update_account(active_token, updates, quiet=True)
        try:
            from services.openai_backend_api import InvalidAccessTokenError, OpenAIBackendAPI
            request_account = self.get_account(active_token) or {}
            expected_credentials = (
                active_token,
                str(request_account.get("account_id") or ""),
            )
            expected_capacity = self._capacity_observation_revision(request_account)
            observed_at = utc_now()
            backend = OpenAIBackendAPI(active_token)
            try:
                result = backend.get_user_info()
            finally:
                backend.close()
        except InvalidAccessTokenError as exc:
            refreshed_token = self.refresh_access_token(active_token, force=True, event=f"{event}:invalid_access_token")
            if refreshed_token and refreshed_token != active_token:
                try:
                    request_account = self.get_account(refreshed_token) or {}
                    expected_credentials = (
                        refreshed_token,
                        str(request_account.get("account_id") or ""),
                    )
                    expected_capacity = self._capacity_observation_revision(request_account)
                    observed_at = utc_now()
                    backend = OpenAIBackendAPI(refreshed_token)
                    try:
                        result = backend.get_user_info()
                    finally:
                        backend.close()
                except InvalidAccessTokenError as retry_exc:
                    if self._record_invalid_token_seen(
                        refreshed_token,
                        event,
                        str(retry_exc),
                        defer_invalid_removal=defer_invalid_removal,
                    ):
                        self.remove_invalid_token(refreshed_token, event)
                    raise
                active_token = refreshed_token
            else:
                if self._record_invalid_token_seen(
                    active_token,
                    event,
                    str(exc),
                    defer_invalid_removal=defer_invalid_removal,
                ):
                    self.remove_invalid_token(active_token, event)
                raise
        incoming_account_id = OpenAIBackendAPI._validated_account_id(result.get("account_id"))
        existing_account_id = str(request_account.get("account_id") or "").strip()
        if incoming_account_id and (not existing_account_id or incoming_account_id == existing_account_id):
            result["account_id"] = incoming_account_id
        else:
            result.pop("account_id", None)
        from services.owned_accounts import utc_now
        result["capacity_observed_at"] = observed_at
        result["capacity_used_since_observation"] = False
        result["capacity_read_failed_at"] = None
        result["managed_updated_at"] = utc_now()
        result.update(
            invalid_count=0,
            last_invalid_at=None,
            last_refresh_error=None,
            last_refresh_error_at=None,
        )
        return self.update_account(
            active_token,
            result,
            expected_credentials=expected_credentials,
            expected_capacity_observation=expected_capacity,
        )

    # ---- 刷新进度追踪 ----

    def init_refresh_progress(self, progress_id: str, total: int) -> None:
        """初始化刷新进度记录。"""
        with self._refresh_progress_lock:
            self._refresh_progress[progress_id] = {
                "total": total,
                "processed": 0,
                "done": False,
                "error": None,
                "status_counts": {"正常": 0, "限流": 0, "异常": 0, "禁用": 0},
                "total_quota": 0,
            }

    def update_refresh_progress(self, progress_id: str, token: str) -> None:
        """刷新单个账号后，更新进度计数。"""
        account = self.get_account(token)
        status = str(account.get("status") or "正常").strip() if account else "正常"
        quota = max(0, int(account.get("quota") or 0)) if account else 0

        with self._refresh_progress_lock:
            progress = self._refresh_progress.get(progress_id)
            if progress is None:
                return
            progress["processed"] += 1
            progress["status_counts"][status] = progress["status_counts"].get(status, 0) + 1
            progress["total_quota"] += quota

    def finish_refresh_progress(self, progress_id: str, result: dict | None = None, error: str | None = None) -> None:
        """标记刷新完成。"""
        with self._refresh_progress_lock:
            progress = self._refresh_progress.get(progress_id)
            if progress is None:
                return
            progress["done"] = True
            progress["result"] = result
            if error:
                progress["error"] = error

    def get_refresh_progress(self, progress_id: str) -> dict | None:
        """查询刷新进度。"""
        with self._refresh_progress_lock:
            progress = self._refresh_progress.get(progress_id)
            return dict(progress) if progress else None

    def clean_refresh_progress(self, progress_id: str) -> None:
        """清理过期进度记录。"""
        with self._refresh_progress_lock:
            self._refresh_progress.pop(progress_id, None)

    # ---- 重新登录进度追踪 ----

    def init_relogin_progress(self, progress_id: str, total: int) -> None:
        """初始化重新登录进度记录。"""
        with self._relogin_progress_lock:
            self._relogin_progress[progress_id] = {
                "total": total,
                "processed": 0,
                "done": False,
                "error": None,
                "results": [],
            }

    def update_relogin_progress(self, progress_id: str, token: str, status: str, error: str | None = None) -> None:
        """更新单个重新登录进度。当所有账号处理完毕时自动标记完成。"""
        with self._relogin_progress_lock:
            progress = self._relogin_progress.get(progress_id)
            if progress is None:
                return
            progress["processed"] += 1
            progress["results"].append({
                "token": anonymize_token(token),
                "status": status,
                "error": error,
            })
            if progress["processed"] >= progress["total"]:
                progress["done"] = True

    def finish_relogin_progress(self, progress_id: str, result: dict | None = None, error: str | None = None) -> None:
        """标记重新登录完成。"""
        with self._relogin_progress_lock:
            progress = self._relogin_progress.get(progress_id)
            if progress is None:
                return
            progress["done"] = True
            progress["result"] = result
            if error:
                progress["error"] = error

    def get_relogin_progress(self, progress_id: str) -> dict | None:
        """查询重新登录进度。"""
        with self._relogin_progress_lock:
            progress = self._relogin_progress.get(progress_id)
            return dict(progress) if progress else None

    def clean_relogin_progress(self, progress_id: str) -> None:
        """清理过期进度记录。"""
        with self._relogin_progress_lock:
            self._relogin_progress.pop(progress_id, None)

    @bounded_maintenance_waits()
    def refresh_accounts(
        self,
        access_tokens: list[str],
        progress_id: str | None = None,
        defer_invalid_removal: bool = True,
    ) -> dict[str, Any]:
        access_tokens = list(dict.fromkeys(token for token in access_tokens if token))
        if not access_tokens:
            items = self.list_accounts()
            result = {"refreshed": 0, "errors": [], "items": items, "relogined": 0}
            if progress_id:
                self.finish_refresh_progress(progress_id, result)
            return result

        refreshed = 0
        errors = []
        max_workers = min(10, len(access_tokens))

        if progress_id:
            self.init_refresh_progress(progress_id, len(access_tokens))

        # ThreadPoolExecutor does not inherit the caller's context. A worker
        # waiting forever for a file lock would also prevent process exit.
        refresh = background_read(bounded_maintenance_waits()(self.fetch_remote_info))
        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {
                executor.submit(refresh, token, "refresh_accounts", defer_invalid_removal): token
                for token in access_tokens
            }
            for future in as_completed(futures):
                token = futures[future]
                try:
                    account = future.result()
                except (KeyboardInterrupt, SystemExit):
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                except AccountStateBusy:
                    # Local contention says nothing about the account. Do not
                    # count it as a remote failure or start follow-up work.
                    raise
                except Exception as exc:
                    error_str = str(exc)
                    # TLS/代理连接错误是网络问题，不计入账号失败
                    from services.protocol.conversation import is_tls_connection_error
                    if not is_tls_connection_error(error_str):
                        errors.append({"token": anonymize_token(token), "error": error_str})
                else:
                    if account is not None:
                        refreshed += 1

                if progress_id:
                    self.update_refresh_progress(progress_id, token)
        except (KeyboardInterrupt, SystemExit):
            if progress_id:
                self.finish_refresh_progress(progress_id, error="cancelled")
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        except Exception:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True, cancel_futures=True)

        # 自动重新登录异常账号（仅当配置开启时）
        relogined = 0
        if config.auto_relogin_after_refresh:
            for token in access_tokens:
                account = self.get_account(token)
                if not account:
                    continue
                status = str(account.get("status") or "").strip()
                if status != "异常":
                    continue
                email = str(account.get("email") or "").strip()
                password = str(account.get("password") or "").strip()
                if not email or not password:
                    continue
                t = Thread(
                    target=self._password_re_login_thread,
                    args=(token, email, password, "auto_relogin_after_refresh"),
                    daemon=True,
                )
                t.start()
                relogined += 1

        result = {
            "refreshed": refreshed,
            "errors": errors,
            "items": self.list_accounts(),
            "relogined": relogined,
        }

        if progress_id:
            self.finish_refresh_progress(progress_id, result)

        return result

    def re_login_accounts(self, access_tokens: list[str], progress_id: str | None = None) -> dict[str, Any]:
        """对选中账号执行密码重新登录流程。

        仅对包含 email + password 的账号有效。
        登录成功后自动将状态设为"正常"。
        """
        access_tokens = list(dict.fromkeys(token for token in access_tokens if token))
        if not access_tokens:
            result = {"relogined": 0, "skipped": 0, "errors": [], "items": self.list_accounts()}
            if progress_id:
                self.finish_relogin_progress(progress_id, result)
            return result

        if progress_id:
            self.init_relogin_progress(progress_id, len(access_tokens))

        relogined = 0
        skipped = 0
        errors = []

        for token in access_tokens:
            account = self.get_account(token)
            if not account:
                errors.append({"token": anonymize_token(token), "error": "账号不存在"})
                if progress_id:
                    self.update_relogin_progress(progress_id, token, "跳过", "账号不存在")
                continue

            email = str(account.get("email") or "").strip()
            password = str(account.get("password") or "").strip()
            if not email or not password:
                skipped += 1
                if progress_id:
                    self.update_relogin_progress(progress_id, token, "跳过", "无邮箱密码")
                continue

            # 在新线程中执行密码重新登录
            t = Thread(
                target=self._password_re_login_thread,
                args=(token, email, password, "manual_relogin", progress_id),
                daemon=True,
            )
            t.start()
            relogined += 1

        result = {
            "relogined": relogined,
            "skipped": skipped,
            "errors": errors,
            "items": self.list_accounts(),
        }
        if progress_id:
            # 如果所有账号都已同步处理完毕（没有启动线程），直接标记完成
            if relogined == 0:
                self.finish_relogin_progress(progress_id, result)
            else:
                # 有线程在运行，等线程结束后再完成
                pass
        return result

    def build_export_items(self, access_tokens: list[str] | None = None) -> list[dict[str, str]]:
        target_tokens = set(token for token in (access_tokens or []) if token)
        with bounded_lock(self._lock):
            accounts = [
                dict(item)
                for item in self._accounts.values()
                if not target_tokens or str(item.get("access_token") or "") in target_tokens
            ]

        items: list[dict[str, str]] = []
        for account in accounts:
            access_token = str(account.get("access_token") or "").strip()
            refresh_token = str(account.get("refresh_token") or "").strip()
            id_token = str(account.get("id_token") or "").strip()
            if not access_token or not refresh_token or not id_token:
                continue

            access_payload = self._decode_jwt_payload(access_token)
            id_payload = self._decode_jwt_payload(id_token)
            auth_claim = access_payload.get("https://api.openai.com/auth")
            auth_claim = auth_claim if isinstance(auth_claim, dict) else {}
            profile_claim = access_payload.get("https://api.openai.com/profile")
            profile_claim = profile_claim if isinstance(profile_claim, dict) else {}

            email = (
                str(account.get("email") or "").strip()
                or str(profile_claim.get("email") or "").strip()
                or str(id_payload.get("email") or "").strip()
            )
            account_id = (
                str(account.get("account_id") or "").strip()
                or str(auth_claim.get("chatgpt_account_id") or "").strip()
                or str(account.get("user_id") or "").strip()
            )
            item = {
                "type": str(account.get("export_type") or "codex"),
                "email": email,
                "account_id": account_id,
                "access_token": access_token,
                "refresh_token": refresh_token,
                "id_token": id_token,
                "expired": self._timestamp_to_iso(access_payload.get("exp")),
                "last_refresh": self._timestamp_to_iso(access_payload.get("iat")),
            }
            password = str(account.get("password") or "").strip()
            if password:
                item["password"] = password
            items.append(item)
        return items

    def get_stats(self) -> dict:
        with bounded_lock(self._lock):
            items = list(self._accounts.values())
        total = len(items)
        active = sum(1 for a in items if a.get("status") == "正常")
        limited = sum(1 for a in items if a.get("status") == "限流")
        abnormal = sum(1 for a in items if a.get("status") == "异常")
        disabled = sum(1 for a in items if a.get("status") == "禁用")
        total_quota = sum(max(0, int(a.get("quota") or 0)) for a in items if a.get("status") == "正常")
        total_success = sum(int(a.get("success") or 0) for a in items)
        total_fail = sum(int(a.get("fail") or 0) for a in items)
        by_type = {}
        for a in items:
            t = a.get("type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
        return {
            "total": total,
            "cumulative_total": self._cumulative_total,
            "active": active,
            "limited": limited,
            "abnormal": abnormal,
            "disabled": disabled,
            "total_quota": total_quota,
            "total_success": total_success,
            "total_fail": total_fail,
            "by_type": by_type,
        }

    def account_health(self) -> dict:
        stats = self.get_stats()
        return {
            "healthy": stats["active"] > 0,
            "status": "ok" if stats["active"] > 0 else "degraded",
            **stats,
        }


account_service = AccountService(config.get_storage_backend())
