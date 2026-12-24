"""Company listing only. No user supplied owner, endpoint, prompt or successor."""
import json
from typing import Literal

from fastapi import Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from api.key_policy import require_image_policy
from api.product_works import ProductFairnessInput
from services.request_context import trusted_source
from services import listing_program as program
from services import listing_program_adoption
from services.task_store import LISTING_STREAM_LIMIT as _STREAM_LIMIT
from services.work_lifecycle import WorkLifecycleError


# A single authenticated request. The first JSON line retains all original
# fields in order, except that each image data URL stops at its MIME prefix.
# The next lines supply its base64 strings in that same order. Nothing is
# saved until the ordinary full-envelope and individual SHA checks succeed.
_JSON_LIMIT = 96 * 1024 * 1024
_IMAGE_LINE_LIMIT = 2 + 4 * ((20 * 1024 * 1024 + 2) // 3)


async def _media_envelope(request):
    raw = bytearray()
    total = 0
    body = None
    index = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > _STREAM_LIMIT:
            raise HTTPException(413, detail={"code": "LISTING_PROGRAM_TOO_LARGE"})
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = end if end >= 0 else len(chunk)
            if len(raw) + stop - start > (_JSON_LIMIT if body is None else _IMAGE_LINE_LIMIT):
                raise HTTPException(413, detail={"code": "LISTING_PROGRAM_TOO_LARGE"})
            raw.extend(memoryview(chunk)[start:stop])
            if end < 0:
                break
            if body is not None and (index >= len(body["media"]) or not raw.startswith(b'"')):
                raise ValueError
            line = await run_in_threadpool(json.loads, raw)
            raw.clear()
            if body is None:
                if not isinstance(line, dict) or not isinstance(line.get("media"), list) or not line["media"]:
                    raise ValueError
                body = line
            else:
                if not isinstance(line, str) or not line:
                    raise ValueError
                image = body["media"][index]
                if not isinstance(image, dict) or image.get("data") not in (
                        "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,"):
                    raise ValueError
                image["data"] += line
                index += 1
            start = end + 1
    if raw or body is None or index != len(body["media"]):
        raise ValueError
    return body


class ProductActivation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    program_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    activation_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class DeliveryOrigin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_job_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    source_run_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    source_payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeliveredProgram(ProductActivation):
    fairness: ProductFairnessInput
    origin: DeliveryOrigin
    state: Literal["completed", "skipped"]
    version: int = Field(ge=1)
    originals: list[str] = Field(max_length=100)


def install_listing_routes(router, service, authenticate):
    def caller(request, authorization, response, *, release=False):
        identity, _ = authenticate(request, authorization)
        require_image_policy(identity, "gpt-image-2")
        if release and trusted_source(identity, request) != "internal:listing":
            raise HTTPException(403, detail={"code": "LISTING_DELIVERY_FORBIDDEN"})
        if not identity.get("id") or getattr(service.admission, "listing_executor", None) is None:
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        return str(identity["id"])

    async def invoke(method, owner, *args, **kwargs):
        try:
            return await run_in_threadpool(method, service.store, owner, *args, **kwargs)
        except WorkLifecycleError as exc:
            status = 404 if exc.code == "LISTING_PROGRAM_NOT_FOUND" else exc.status
            raise HTTPException(status, detail={"code": exc.code}) from None
        except (TypeError, ValueError, KeyError, OverflowError):
            raise HTTPException(409, detail={"code": "LISTING_PROGRAM_INVALID"}) from None

    async def envelope(request):
        # Parsing large images must not monopolize the HTTP event loop.
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() == "application/x-ndjson":
            try:
                return await _media_envelope(request)
            except (ValueError, RecursionError):
                raise HTTPException(400, detail={"code": "LISTING_PROGRAM_INVALID"}) from None
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > _JSON_LIMIT:
                raise HTTPException(413, detail={"code": "LISTING_PROGRAM_TOO_LARGE"})
            raw.extend(chunk)
        try:
            body = await run_in_threadpool(json.loads, raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, detail={"code": "LISTING_PROGRAM_INVALID"}) from None
        return body

    @router.post("/api/product-programs/prepare")
    async def prepare(request: Request, response: Response, authorization: str | None = Header(default=None)):
        owner = caller(request, authorization, response)
        return await invoke(program.prepare, owner, await envelope(request))

    @router.post("/api/product-programs/adopt")
    async def adopt(request: Request, response: Response, authorization: str | None = Header(default=None)):
        owner = caller(request, authorization, response)
        return await invoke(listing_program_adoption.adopt, owner, await envelope(request),
                            service.admission.listing_executor.rules)

    @router.get("/api/product-programs/{ref}")
    async def status(ref: str, request: Request, response: Response, authorization: str | None = Header(default=None)):
        return await invoke(program.read, caller(request, authorization, response), ref)

    @router.post("/api/product-programs/{ref}/activate")
    async def activate(ref: str, body: ProductActivation, request: Request, response: Response,
                       authorization: str | None = Header(default=None)):
        return await invoke(program.activate, caller(request, authorization, response),
                            ref, body.program_id, body.activation_id)

    @router.post("/api/product-programs/{ref}/delivered")
    async def delivered(ref: str, body: DeliveredProgram, request: Request, response: Response,
                        authorization: str | None = Header(default=None)):
        from services.listing_delivery import release_material
        owner = caller(request, authorization, response, release=True)
        return await invoke(release_material, owner, ref, **body.model_dump())

    @router.get("/api/product-programs/{ref}/result")
    async def result(ref: str, request: Request, response: Response, authorization: str | None = Header(default=None)):
        return await invoke(program.certificate, caller(request, authorization, response), ref)

    @router.get("/api/product-programs/{ref}/original-images/{rid}")
    async def original_image(ref: str, rid: str, request: Request, response: Response,
                             authorization: str | None = Header(default=None)):
        data = await invoke(program.asset_bytes, caller(request, authorization, response), ref, rid, True)
        return Response(data, media_type="application/octet-stream",
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    @router.get("/api/product-programs/{ref}/images/{rid}")
    async def image(ref: str, rid: str, request: Request, response: Response,
                    authorization: str | None = Header(default=None)):
        data = await invoke(program.asset_bytes, caller(request, authorization, response), ref, rid)
        return Response(data, media_type="application/octet-stream",
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
