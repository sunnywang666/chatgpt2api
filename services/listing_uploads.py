"""Retain confirmed file handles only across a known-unsent listing claim.

The next claim must independently pass the normal receipt, model, original
conversation and send checks. No inputs, credentials or upload URLs are kept
in the admission queue. A process restart simply prepares the original again.
"""
import time

from services.receipt_inputs import listing_image_urls


# These bounds only evict an optimization. They do not change a claim, a
# provider deadline, an account's slot count or a request's retry schedule.
_MAX_AGE = 600
_MAX_REQUESTS = 32
_MAX_PARTS = 512


def _expire(pending, now):
    for key in [key for key, (until, _, _) in pending.items() if until <= now]:
        del pending[key]


def prepare(context, original, account, binding, client, message, access_token):
    """Called after the original late-answer check on a verified length handoff."""
    from services.model_service import ModelCatalogService
    from services.pool_admission import ExecutionContext

    identity = getattr(context, "_prepared_input_identity", None)
    if (not isinstance(context, ExecutionContext) or context.kind != "text"
            or not context.is_preparing() or not context.claim or not identity
            or not all((account, binding, client, message, access_token))
            or original.get("provider_account_identity") != account
            or original.get("_source") != "internal:listing"):
        return None
    urls = [part.get("url") for part in listing_image_urls(original["_length_transfer"])]
    if not 0 < len(urls) <= _MAX_PARTS or not all(
            isinstance(url, str) and url.startswith("data:image/") for url in urls):
        return None
    admission = context.admission
    key = (context.owner, context.request_id)
    # Admission verified the complete frozen body, including every image.
    # Also bind the physical account and the exact sender chosen at runtime.
    scope = (identity, account, binding, client, message, ModelCatalogService._credential_fingerprint(access_token))
    now = time.monotonic()
    with admission._worker_lock:
        _expire(admission._listing_uploads, now)
        prior = admission._listing_uploads.pop(key, None)
    until, _, previous = prior if prior and prior[1] == scope else (now + _MAX_AGE, scope, ())
    # A second claim can itself expire before it reaches the end of an
    # earlier confirmed prefix. Keep the original progress in that case.
    confirmed = list(previous)
    index = 0
    context._listing_uploads = (until, scope, confirmed)

    def upload(send, data, name):
        nonlocal index
        context.check_preparation_owner()
        if (context._listing_uploads is None or time.monotonic() >= until
                or index >= len(urls) or data != urls[index]):
            context._listing_uploads = None
            return send(data, name)
        if index < len(confirmed):
            if confirmed[index]["file_name"] != name:
                context._listing_uploads = None
                return send(data, name)
            index += 1
            return dict(confirmed[index - 1])
        ref = send(data, name)
        # Keep only the metadata returned after upload confirmation, never
        # the signed upload URL, image data, or the surrounding request.
        if (not isinstance(ref, dict) or ref.get("file_name") != name
                or not isinstance(ref.get("file_id"), str) or not 0 < len(ref["file_id"]) <= 256
                or not isinstance(ref.get("mime_type"), str) or not 0 < len(ref["mime_type"]) <= 96
                or any(type(ref.get(k)) is not int or ref[k] <= 0 for k in ("width", "height", "file_size"))):
            context._listing_uploads = None
        else:
            confirmed.append({k: ref[k] for k in ("file_id", "file_name", "mime_type", "width", "height", "file_size")})
            index += 1
        return ref

    return upload


def keep_unsent(context):
    """Publish only after releasing this exact claim back to its original queue."""
    progress = getattr(context, "_listing_uploads", None)
    if not progress or context._send_committed or not progress[2]:
        return
    admission = context.admission
    key = (context.owner, context.request_id)
    until, scope, confirmed = progress
    with admission._worker_lock:
        now = time.monotonic()
        if admission._stop.is_set() or now >= until:
            return
        pending = admission._listing_uploads
        _expire(pending, now)
        if key not in pending and len(pending) >= _MAX_REQUESTS:
            del pending[next(iter(pending))]
        pending[key] = (until, scope, tuple(confirmed))
