"""Company listing only. No user supplied owner, endpoint, prompt or successor."""
from fastapi import Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from api.key_policy import require_image_policy
from services import listing_program as program
from services import listing_program_adoption
from services.work_lifecycle import WorkLifecycleError


class ProductActivation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    program_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    activation_id: str = Field(pattern=r"^[a-f0-9]{32}$")


def install_listing_routes(router, service, authenticate):
    def caller(request, authorization, response):
        identity, _ = authenticate(request, authorization)
        require_image_policy(identity, "gpt-image-2")
        if not identity.get("id") or getattr(service.admission, "listing_executor", None) is None:
            raise HTTPException(404, detail={"code": "TASK_NOT_FOUND"})
        response.headers["Cache-Control"] = "private, no-store"
        return str(identity["id"])

    async def invoke(method, owner, *args):
        try:
            return await run_in_threadpool(method, service.store, owner, *args)
        except WorkLifecycleError as exc:
            status = 404 if exc.code == "LISTING_PROGRAM_NOT_FOUND" else exc.status
            raise HTTPException(status, detail={"code": exc.code}) from None
        except (TypeError, ValueError, KeyError, OverflowError):
            raise HTTPException(409, detail={"code": "LISTING_PROGRAM_INVALID"}) from None

    async def envelope(request):
        # Parsing large images must not monopolize the HTTP event loop.
        maximum = 96 * 1024 * 1024
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > maximum:
                raise HTTPException(413, detail={"code": "LISTING_PROGRAM_TOO_LARGE"})
            raw.extend(chunk)
        import json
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
