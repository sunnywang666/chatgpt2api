"""Interpret a saved image item the same way for notification, read and download."""
from __future__ import annotations

import base64
import re
from collections.abc import Callable
from urllib.parse import unquote, urlsplit

from fastapi import HTTPException

from services.image_storage_service import image_storage_service


def _inline(item: object) -> str | None:
    encoded = item.get("b64_json") if isinstance(item, dict) else None
    if not encoded:
        return None
    # A notification needs a canonical non-empty payload, not a complete
    # decoded copy. Only the final quantum can contain unused padding bits.
    if (isinstance(encoded, str) and len(encoded) % 4 == 0
            and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded)):
        tail = encoded[-4:]
        if base64.b64encode(base64.b64decode(tail, validate=True)).decode("ascii") == tail:
            return encoded
    raise HTTPException(502, detail={"error": "stored image is invalid"})


def _storage_key(item: object) -> str:
    url = item.get("url") if isinstance(item, dict) else None
    if isinstance(url, str) and url.strip():
        base = str(image_storage_service.settings().get("public_base_url") or "").rstrip("/")
        try:
            if base and url.startswith(base + "/"):
                relative = urlsplit(url[len(base) + 1:]).path
            else:
                relative = urlsplit(url).path.partition("/images/")[2]
            if relative:
                return unquote(relative)
        except ValueError:
            pass
    raise HTTPException(404, detail={"error": "image not found"})


def saved_image_source(item: object) -> bytes | str:
    """Return inline bytes or a storage key. Never follow a receipt URL."""
    encoded = _inline(item)
    return base64.b64decode(encoded, validate=True) if encoded else _storage_key(item)


def saved_images_available(receipt: dict, *, exists: Callable[[str], bool] | None = None) -> bool:
    """Check every saved reference without downloading files or contacting upstream."""
    data = receipt.get("data")
    if receipt.get("status") != "success" or not isinstance(data, list) or not data:
        return False
    present = exists or image_storage_service.exists
    try:
        return all(_inline(item) is not None or present(_storage_key(item)) for item in data)
    except (HTTPException, OSError, ValueError, TypeError):
        return False
