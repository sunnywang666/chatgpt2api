"""Internal Workbench management bridge; never exposed by public AI ingress."""
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from typing import Literal

from api.support import require_admin
from services.account_service import CodexAuthorizationAttachError, account_service
from services.auth_service import auth_service
from services.chat_login_service import ChatLoginError, chat_login_service
from services.codex_login_service import CodexLoginError, codex_login_service
from services.program_key_policy import PolicyError


class ImportAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    access_token: SecretStr
    refresh_token: SecretStr | None = None
    id_token: SecretStr | None = None
    source_type: str = "web"
    account_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,200}$")
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")


class EnabledAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class AccountLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(max_length=80)


class AccountRefresh(BaseModel):
    model_config = ConfigDict(extra="forbid")
    routes: list[Literal["chat", "codex"]] | None = Field(default=None, min_length=1, max_length=2)
    stale_only: bool = False


class ResourceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: int = Field(ge=0)
    image_account_concurrency: int = Field(ge=1, le=16)
    codex_max_concurrency: int = Field(ge=1, le=32)
    # Optional for old Workbench clients. Omitted means keep the current value,
    # so an older client cannot silently reset the new account activity limit.
    chat_account_concurrency: int | None = Field(default=None, ge=1, le=16)


class TemporaryChatSecondSlot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: int = Field(ge=0)
    action: Literal["start", "stop"]
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    request_id: str | None = Field(default=None, min_length=1, max_length=300)
    ttl_seconds: int | None = Field(default=None, ge=1, le=600)


class TemporaryFirstSendModelTrial(BaseModel):
    """Arm exact unsent product Chat originals for the fixed safe trial."""
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: int = Field(ge=0)
    action: Literal["start", "stop"]
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")
    request_id: str | None = Field(default=None, min_length=1, max_length=300)
    request_ids: list[str] | None = Field(default=None, min_length=1, max_length=1000)
    ttl_seconds: int | None = Field(default=None, ge=1, le=3600)


class CodexAuthorization(BaseModel):
    model_config = ConfigDict(extra="forbid")
    access_token: SecretStr = Field(min_length=1, max_length=20_000)
    refresh_token: SecretStr = Field(min_length=1, max_length=20_000)
    id_token: SecretStr = Field(min_length=1, max_length=20_000)
    account_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,200}$")
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")


class CodexObservationTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_ref: str = Field(pattern=r"^car_[A-Za-z0-9_-]{43}$")


class PoolCodexObservationTarget(CodexObservationTarget):
    # Only the pool administrator's exact selected-account observation may
    # force a nested Codex authorization refresh.  Other observation actions
    # retain their normal, non-forcing behavior.
    force_refresh: bool = Field(default=False, strict=True)


class CodexLoginStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_request_id: str = Field(min_length=36, max_length=36)
    mode: Literal["import", "attach"]
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")


class ChatLoginStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_request_id: str = Field(min_length=36, max_length=36)
    mode: Literal["import", "attach"]
    account_ref: str | None = Field(default=None, pattern=r"^car_[A-Za-z0-9_-]{43}$")


class ChatLoginCallback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    callback_url: SecretStr = Field(min_length=1, max_length=30_000)


class KeyName(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = ""
    routes: list[str] = Field(default_factory=lambda: ["chat"])


class KeyPolicyUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    routes: list[str]
    expected_revision: int = Field(ge=0, strict=True)


def owner_scope(authorization: str | None, owner: str | None) -> str:
    require_admin(authorization)
    if not owner or not owner.startswith("workbench:") or len(owner) > 300:
        raise HTTPException(400, detail={"error": "trusted Workbench owner is required"})
    return owner


async def account_operation(handler, *args, **kwargs):
    try:
        return await run_in_threadpool(handler, *args, **kwargs)
    except KeyError:
        raise HTTPException(404, detail={"error": "account not found"}) from None
    except CodexAuthorizationAttachError as exc:
        status = (
            404 if exc.code == "codex_authorization_account_not_found"
            else 503 if exc.code == "codex_authorization_refresh_failed"
            else 409
        )
        raise HTTPException(status, detail={"code": exc.code}) from None
    except ValueError:
        raise HTTPException(409, detail={"error": "account import conflicts with existing account scope or has invalid input"}) from None


async def login_operation(handler, *args):
    try:
        return await run_in_threadpool(handler, *args)
    except CodexLoginError as exc:
        raise HTTPException(exc.status_code, detail={"code": exc.code}) from None
    except CodexAuthorizationAttachError as exc:
        status = 404 if exc.code == "codex_authorization_account_not_found" else 409
        raise HTTPException(status, detail={"code": exc.code}) from None


async def chat_login_operation(handler, *args):
    try:
        return await run_in_threadpool(handler, *args)
    except ChatLoginError as exc:
        raise HTTPException(exc.status_code, detail={"code": exc.code}) from None
    except CodexAuthorizationAttachError as exc:
        status = 404 if exc.code == "codex_authorization_account_not_found" else 409
        raise HTTPException(status, detail={"code": exc.code}) from None


def _pool_observation(read, *args):
    from services.account_request_pacing import AccountRequestDeadlineExceeded
    from services.pool_admission import AccountAuthorityBusy
    try:
        return read(*args)
    except (AccountAuthorityBusy, AccountRequestDeadlineExceeded):
        # A busy catalog has no authoritative count. Never advertise zero
        # or a cached number as currently runnable.
        raise HTTPException(503, detail={"code": "ACCOUNT_AUTHORITY_BUSY"}) from None


def _private_no_store(response: Response) -> None:
    # Includes one-time Key material and login URLs on successful responses.
    # The public Workbench bridge already applies the same response policy.
    response.headers["Cache-Control"] = "private, no-store"


def create_router() -> APIRouter:
    router = APIRouter(
        prefix="/api/workbench/ai", dependencies=[Depends(_private_no_store)],
    )

    @router.get("/accounts")
    async def accounts(authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        raise HTTPException(
            410,
            detail={"code": "COMPANY_ACCOUNT_ENTRY_REQUIRED",
                    "automatic_retry": False,
                    "message": "Use the company account pool management entry."},
            headers={"Cache-Control": "private, no-store"},
        )

    @router.get("/pool/accounts")
    async def pool_accounts(authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        return {"items": await run_in_threadpool(_pool_observation, account_service.list_pool_accounts)}

    @router.get("/pool/resources")
    async def pool_resources(authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        from services.pool_resources import resource_snapshot
        from services.image_task_service import image_task_service
        from services.codex_service import codex_service
        return await run_in_threadpool(_pool_observation, resource_snapshot, account_service, image_task_service, codex_service)

    @router.post("/pool/resource-settings")
    async def resource_settings(body: ResourceSettings, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        from services.config import config
        return await account_operation(config.update_resource_settings, body.expected_revision,
                                       body.image_account_concurrency, body.codex_max_concurrency,
                                       body.chat_account_concurrency)

    @router.post("/pool/chat-second-slot")
    async def temporary_chat_second_slot(body: TemporaryChatSecondSlot,
                                         authorization: str | None = Header(default=None),
                                         x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        from services.config import config
        if body.action == "stop":
            if any(value is not None for value in (body.account_ref, body.request_id, body.ttl_seconds)):
                raise HTTPException(400, detail={"error": "stop must not name a request"})
            return await account_operation(config.update_temporary_chat_second_slot, body.expected_revision, None)
        if not body.account_ref or not body.request_id or body.ttl_seconds is None:
            raise HTTPException(400, detail={"error": "exact account, original request and TTL are required"})
        all_accounts = await run_in_threadpool(account_service.list_accounts)
        accounts = [row for row in all_accounts if account_service.pool_account_ref(row) == body.account_ref]
        if len(accounts) != 1 or not accounts[0].get("provider_account_identity"):
            raise HTTPException(409, detail={"error": "target account identity is not exact"})
        account = accounts[0]
        if sum(row.get("provider_account_identity") == account["provider_account_identity"]
               for row in all_accounts) != 1:
            raise HTTPException(409, detail={"error": "target physical account is not unique"})
        if account.get("managed_disabled") or account.get("status") in {"禁用", "异常", "限流"}:
            raise HTTPException(409, detail={"error": "target account is unavailable"})
        from services.image_task_service import image_task_service
        admission = image_task_service.admission
        with admission.store.connect() as db:
            candidates = [receipt for kind, _owner, request_id, receipt in admission.store.receipts(db)
                          if kind == "text" and request_id == body.request_id]
        if (len(candidates) != 1 or candidates[0].get("status") != "queued"
                or candidates[0].get("_route", "chat") != "chat"
                or candidates[0].get("_operation", "text") != "text"
                or not candidates[0].get("_input_ref")
                or candidates[0].get("provider_account_identity") != account["provider_account_identity"]):
            raise HTTPException(409, detail={"error": "one durable queued Chat request bound to this account is required"})
        trial = {"account_identity": account["provider_account_identity"],
                 "request_id": body.request_id,
                 "expires_at": int(time.time()) + body.ttl_seconds}
        return await account_operation(config.update_temporary_chat_second_slot, body.expected_revision, trial)

    @router.post("/pool/first-send-model-trial")
    async def temporary_firstsend_model_trial(body: TemporaryFirstSendModelTrial,
                                              authorization: str | None = Header(default=None),
                                              x_workbench_account_owner: str | None = Header(default=None)):
        """Arm one verified original; the effective model is fixed in admission."""
        owner_scope(authorization, x_workbench_account_owner)
        from services.config import config
        if body.action == "stop":
            if any(value is not None for value in (body.account_ref, body.request_id, body.request_ids, body.ttl_seconds)):
                raise HTTPException(400, detail={"error": "stop must not name a request"})
            return await account_operation(config.update_temporary_firstsend_model_trial, body.expected_revision, None)
        batch_ids = body.request_ids
        if batch_ids is not None:
            if body.account_ref is not None or body.request_id is not None:
                raise HTTPException(400, detail={"error": "batch start accepts request_ids only"})
            if body.ttl_seconds is None:
                raise HTTPException(400, detail={"error": "exact original request IDs and TTL are required"})
            if (len(set(batch_ids)) != len(batch_ids) or any(not request_id or len(request_id) > 300
                    or any(ord(char) < 32 for char in request_id) for request_id in batch_ids)):
                raise HTTPException(400, detail={"error": "batch request IDs must be unique exact IDs"})
            all_accounts = await run_in_threadpool(account_service.list_accounts)
            accounts_by_identity = {}
            for account in all_accounts:
                identity = account.get("provider_account_identity") if isinstance(account, dict) else None
                if identity:
                    accounts_by_identity.setdefault(identity, []).append(account)
            from services.image_task_service import image_task_service
            from services.pool_admission import (_combined_copy_send_evidence,
                                                 firstsend_model_trial_scope)
            from types import SimpleNamespace
            admission = image_task_service.admission
            requested = set(batch_ids)
            targets = []
            with admission.store.connect() as db:
                candidates = {}
                for kind, owner, request_id, receipt in admission.store.receipts(db):
                    if kind == "text" and request_id in requested:
                        candidates.setdefault(request_id, []).append((owner, receipt))
                for request_id in sorted(requested):
                    rows = candidates.get(request_id, [])
                    if len(rows) != 1:
                        raise HTTPException(409, detail={"error": "every batch item must be one durable queued product Chat original"})
                    _owner, receipt = rows[0]
                    identity = receipt.get("provider_account_identity")
                    accounts = accounts_by_identity.get(identity, [])
                    if (len(accounts) != 1 or accounts[0].get("managed_disabled")
                            or accounts[0].get("status") in {"禁用", "异常", "限流"}):
                        raise HTTPException(409, detail={"error": "every batch item must retain one available bound account"})
                    try:
                        frozen = admission.store.load_input(receipt.get("_input_ref"))
                    except (OSError, TypeError, ValueError):
                        raise HTTPException(409, detail={"error": "original frozen input is unavailable"}) from None
                    if (receipt.get("status") != "queued" or receipt.get("_submission_started") is not False
                            or _combined_copy_send_evidence(receipt)
                            or not firstsend_model_trial_scope(SimpleNamespace(kind="text"), receipt, frozen)):
                        raise HTTPException(409, detail={"error": "every batch item must be one eligible unsent product Chat original"})
                    targets.append({"account_identity": identity, "request_id": request_id})
            trial = {"targets": targets, "expires_at": int(time.time()) + body.ttl_seconds}
            return await account_operation(config.update_temporary_firstsend_model_trial, body.expected_revision, trial)
        if not body.account_ref or not body.request_id or body.ttl_seconds is None:
            raise HTTPException(400, detail={"error": "exact account, original request and TTL are required"})
        if body.ttl_seconds > 600:
            raise HTTPException(400, detail={"error": "one original trial TTL must not exceed 600 seconds"})
        all_accounts = await run_in_threadpool(account_service.list_accounts)
        accounts = [row for row in all_accounts if account_service.pool_account_ref(row) == body.account_ref]
        if len(accounts) != 1 or not accounts[0].get("provider_account_identity"):
            raise HTTPException(409, detail={"error": "target account identity is not exact"})
        account = accounts[0]
        identity = account["provider_account_identity"]
        if (sum(row.get("provider_account_identity") == identity for row in all_accounts) != 1
                or account.get("managed_disabled") or account.get("status") in {"禁用", "异常", "限流"}):
            raise HTTPException(409, detail={"error": "target account is unavailable"})
        from services.image_task_service import image_task_service
        from services.pool_admission import (_combined_copy_send_evidence,
                                             firstsend_model_trial_scope)
        from types import SimpleNamespace
        admission = image_task_service.admission
        with admission.store.connect() as db:
            candidates = [(owner, receipt) for kind, owner, request_id, receipt in admission.store.receipts(db)
                          if kind == "text" and request_id == body.request_id]
            if len(candidates) != 1:
                raise HTTPException(409, detail={"error": "one durable queued product Chat original is required"})
            owner, receipt = candidates[0]
            try:
                frozen = admission.store.load_input(receipt.get("_input_ref"))
            except (OSError, TypeError, ValueError):
                raise HTTPException(409, detail={"error": "original frozen input is unavailable"}) from None
        if (receipt.get("status") != "queued" or receipt.get("provider_account_identity") != identity
                or receipt.get("_submission_started") is not False
                or _combined_copy_send_evidence(receipt)
                or not firstsend_model_trial_scope(SimpleNamespace(kind="text"), receipt, frozen)):
            raise HTTPException(409, detail={"error": "one eligible unsent product Chat original is required"})
        trial = {"account_identity": identity, "request_id": body.request_id,
                 "expires_at": int(time.time()) + body.ttl_seconds}
        return await account_operation(config.update_temporary_firstsend_model_trial, body.expected_revision, trial)

    @router.post("/accounts")
    async def import_account(body: ImportAccount, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        raise HTTPException(
            410,
            detail={"code": "COMPANY_ACCOUNT_ENTRY_REQUIRED",
                    "automatic_retry": False,
                    "message": "Use the company account pool management entry."},
            headers={"Cache-Control": "private, no-store"},
        )

    @router.post("/accounts/{account_id}/codex-authorization")
    async def attach_owned_codex_authorization(account_id: str, body: CodexAuthorization, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        raise HTTPException(
            410,
            detail={"code": "COMPANY_ACCOUNT_ENTRY_REQUIRED",
                    "automatic_retry": False,
                    "message": "Use the company account pool management entry."},
            headers={"Cache-Control": "private, no-store"},
        )

    @router.post("/pool/codex-authorization")
    async def attach_codex_authorization(body: CodexAuthorization, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        # This internal bridge is reached only through the BFF's existing boss
        # gate. A normal program key never authorizes account management.
        owner_scope(authorization, x_workbench_account_owner)
        payload = {key: value.get_secret_value() if isinstance(value, SecretStr) else value for key, value in body if value is not None}
        account_ref = payload.pop("account_ref", None)
        await account_operation(account_service.attach_codex_authorization, payload, account_ref)
        return {"attached": True}

    @router.post("/pool/accounts/{account_ref}/enabled")
    async def enable_pool_account(account_ref: str, body: EnabledAccount, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        return {"item": await account_operation(account_service.set_pool_account_enabled, account_ref, body.enabled)}

    @router.post("/pool/accounts/{account_ref}/label")
    async def label_pool_account(account_ref: str, body: AccountLabel, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        return {"item": await account_operation(account_service.set_pool_account_label, account_ref, body.label)}

    @router.post("/pool/accounts/{account_ref}/refresh")
    async def refresh_pool_account(account_ref: str, body: AccountRefresh, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        return {"item": await account_operation(account_service.refresh_pool_account, account_ref, body.routes or ["chat", "codex"], body.stale_only)}

    @router.post("/codex-observation")
    async def refresh_owned_codex_observation(body: CodexObservationTarget, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await account_operation(account_service.refresh_codex_observation, owner, body.account_ref, False)

    @router.post("/submitted-codex-observation")
    async def refresh_submitted_codex_observation(body: CodexObservationTarget, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await account_operation(account_service.refresh_submitted_codex_observation, owner, body.account_ref)

    @router.post("/pool/codex-observation")
    async def refresh_pool_codex_observation(body: PoolCodexObservationTarget, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        if body.force_refresh:
            return await account_operation(
                account_service.refresh_codex_observation,
                owner,
                body.account_ref,
                True,
                force_refresh=True,
            )
        return await account_operation(account_service.refresh_codex_observation, owner, body.account_ref, True)

    @router.post("/codex-login")
    async def start_codex_login(body: CodexLoginStart, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(
            codex_login_service.start,
            owner,
            "owned",
            body.mode,
            body.client_request_id,
            body.account_ref,
        )

    @router.get("/codex-login/{session_id}")
    async def get_codex_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(codex_login_service.get, owner, "owned", session_id)

    @router.delete("/codex-login/{session_id}")
    async def cancel_codex_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(codex_login_service.cancel, owner, "owned", session_id)

    @router.post("/chat-login")
    async def start_chat_login(body: ChatLoginStart, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(
            chat_login_service.start, owner, "owned", body.mode,
            body.client_request_id, body.account_ref,
        )

    @router.get("/chat-login/{session_id}")
    async def get_chat_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(chat_login_service.get, owner, "owned", session_id)

    @router.post("/chat-login/{session_id}/callback")
    async def submit_chat_login_callback(session_id: str, body: ChatLoginCallback, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(
            chat_login_service.submit_callback, owner, "owned", session_id,
            body.callback_url.get_secret_value(),
        )

    @router.delete("/chat-login/{session_id}")
    async def cancel_chat_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(chat_login_service.cancel, owner, "owned", session_id)

    @router.post("/pool/codex-login")
    async def start_pool_codex_login(body: CodexLoginStart, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(
            codex_login_service.start,
            owner,
            "pool",
            body.mode,
            body.client_request_id,
            body.account_ref,
        )

    @router.get("/pool/codex-login/{session_id}")
    async def get_pool_codex_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(codex_login_service.get, owner, "pool", session_id)

    @router.delete("/pool/codex-login/{session_id}")
    async def cancel_pool_codex_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await login_operation(codex_login_service.cancel, owner, "pool", session_id)

    @router.post("/pool/chat-login")
    async def start_pool_chat_login(body: ChatLoginStart, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(
            chat_login_service.start, owner, "pool", body.mode,
            body.client_request_id, body.account_ref,
        )

    @router.get("/pool/chat-login/{session_id}")
    async def get_pool_chat_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(chat_login_service.get, owner, "pool", session_id)

    @router.post("/pool/chat-login/{session_id}/callback")
    async def submit_pool_chat_login_callback(session_id: str, body: ChatLoginCallback, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(
            chat_login_service.submit_callback, owner, "pool", session_id,
            body.callback_url.get_secret_value(),
        )

    @router.delete("/pool/chat-login/{session_id}")
    async def cancel_pool_chat_login(session_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return await chat_login_operation(chat_login_service.cancel, owner, "pool", session_id)

    @router.post("/accounts/{account_id}/refresh")
    async def refresh_account(account_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        raise HTTPException(
            410,
            detail={"code": "COMPANY_ACCOUNT_ENTRY_REQUIRED",
                    "automatic_retry": False,
                    "message": "Use the company account pool management entry."},
            headers={"Cache-Control": "private, no-store"},
        )

    @router.post("/accounts/{account_id}/enabled")
    async def enable_account(account_id: str, body: EnabledAccount, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        raise HTTPException(
            410,
            detail={"code": "COMPANY_ACCOUNT_ENTRY_REQUIRED",
                    "automatic_retry": False,
                    "message": "Use the company account pool management entry."},
            headers={"Cache-Control": "private, no-store"},
        )

    @router.get("/models")
    async def models(authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner_scope(authorization, x_workbench_account_owner)
        from services.codex_service import codex_service
        return await run_in_threadpool(_pool_observation, codex_service.management_models)

    @router.get("/keys")
    async def keys(authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        return {"items": await run_in_threadpool(auth_service.list_owned_keys, owner)}

    @router.post("/keys")
    async def create_key(body: KeyName, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        try:
            item, key = await run_in_threadpool(auth_service.create_key, role="user", name=body.name, owner_subject=owner, routes=body.routes)
        except PolicyError as exc:
            raise HTTPException(422, detail={"code": exc.code}) from None
        except ValueError:
            raise HTTPException(409, detail={"error": "key name already exists"}) from None
        return {"item": item, "key": key}

    @router.patch("/keys/{key_id}/policy")
    async def update_key_policy(key_id: str, body: KeyPolicyUpdate, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        try:
            item = await run_in_threadpool(auth_service.update_owned_policy, owner, key_id, body.routes, body.expected_revision)
        except PolicyError as exc:
            raise HTTPException(409 if exc.code == "KEY_POLICY_REVISION_CONFLICT" else 422, detail={"code": exc.code}) from None
        if item is None:
            raise HTTPException(404, detail={"error": "key not found"})
        return {"item": item}

    @router.delete("/keys/{key_id}")
    async def revoke_key(key_id: str, authorization: str | None = Header(default=None), x_workbench_account_owner: str | None = Header(default=None)):
        owner = owner_scope(authorization, x_workbench_account_owner)
        if not await run_in_threadpool(auth_service.revoke_owned_key, owner, key_id):
            raise HTTPException(404, detail={"error": "key not found"})
        return {"revoked": True}

    return router
