"""Pure input and reply checks shared by live submission and offline review.

Do not import the running services here. An operator reading receipts must
not initialize account storage, boot a task queue or load upstream clients.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from typing import Any


def pack_input(value):
    if isinstance(value, (bytes, bytearray)):
        return ["bytes", base64.b64encode(value).decode("ascii")]
    if isinstance(value, dict):
        return ["dict", [[key, pack_input(item)] for key, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return ["tuple" if isinstance(value, tuple) else "list", [pack_input(item) for item in value]]
    if value is None or type(value) in (bool, int, float, str):
        return ["scalar", value]
    raise ValueError("unsupported durable input type")


def unpack_input(value):
    tag, data = value
    if tag == "bytes":
        return base64.b64decode(data, validate=True)
    if tag == "dict":
        return {key: unpack_input(item) for key, item in data}
    if tag in {"tuple", "list"}:
        items = [unpack_input(item) for item in data]
        return tuple(items) if tag == "tuple" else items
    if tag == "scalar" and (data is None or type(data) in (bool, int, float, str)):
        return data
    raise ValueError("invalid durable input")


def listing_request_digest(obj):
    if isinstance(obj, dict) and "media" in obj:
        # Preserve the existing canonical JSON, without holding the entire
        # image set a second time as a Unicode string and as UTF-8 bytes.
        digest = hashlib.sha256()
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
        for part in encoder.iterencode(obj):
            digest.update(part.encode())
        return digest.hexdigest()
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def text_request_hash(body: dict) -> str:
    return hashlib.sha256(text_request_bytes(body)).hexdigest()


def text_request_bytes(body: dict) -> bytes:
    def immutable(value):
        # Public multimodal requests are validated into bytes before they
        # reach the durable service. Hash the bytes without storing another
        # copy of the image in the receipt or relying on JSON serialization.
        if isinstance(value, (bytes, bytearray)):
            data = bytes(value)
            return {
                "$bytes_sha256": hashlib.sha256(data).hexdigest(),
                "$bytes_length": len(data),
            }
        if isinstance(value, dict):
            return {str(key): immutable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [immutable(item) for item in value]
        return value

    return json.dumps(immutable(body), sort_keys=True, separators=(",", ":")).encode()


TURN_END_EVIDENCE_FIELD = "_turn_end_evidence"
TERMINAL_EMPTY_REASON = "REQUEST_RESULT_TERMINAL_EMPTY"


def verified_terminal_empty(receipt):
    """Only an exact, persisted original-turn proof can open correction."""
    evidence = receipt.get(TURN_END_EVIDENCE_FIELD)
    if (receipt.get("route") != "chat" or not receipt.get("_public_session_ref")
            or receipt.get("status") not in {"unknown", "failed"}
            or (receipt.get("status") == "failed" and (
                receipt.get("error_code") != "RESULT_UNRECOVERABLE" or receipt.get("upstream_outcome") != "unknown"))
            or receipt.get("recovery_reason") != TERMINAL_EMPTY_REASON
            or receipt.get("_upstream_terminal") is not True
            or receipt.get("recovery_requires_new_conversation") is True
            or not isinstance(evidence, dict)
            or set(evidence) != {"conversation_id", "request_message_id", "final_message_id", "observed_at"}
            or any(not isinstance(evidence.get(k), str) or not evidence[k].strip()
                   for k in ("conversation_id", "request_message_id", "final_message_id"))
            or evidence["request_message_id"] != receipt.get("request_message_id")
            or evidence["final_message_id"] == evidence["request_message_id"]
            or evidence["conversation_id"] != receipt.get("conversation_id")
            or type(evidence["observed_at"]) not in {int, float}
            or not math.isfinite(evidence["observed_at"]) or evidence["observed_at"] <= 0
            or any(not isinstance(receipt.get(k), str) or not receipt[k]
                   for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "model"))):
        return None
    return evidence


def verified_retryable_empty(receipt):
    """An ended-empty turn OR a verified empty response after local completion.

    The latter is a one-retry policy, not evidence of remote cancellation.
    Legacy responses without stream diagnostics need the existing bounded
    unchanged-result observation; arbitrary timeouts are insufficient.
    """
    ended = verified_terminal_empty(receipt)
    if ended:
        return {**ended, "retry_parent_message_id": ended["final_message_id"]}
    evidence = receipt.get("_empty_reply_evidence")
    if (receipt.get("route") != "chat" or not receipt.get("_public_session_ref")
            or receipt.get("_forward_protocol") or receipt.get("_operation", "text") != "text"
            or receipt.get("status") != "unknown" or receipt.get("_executing")
            or receipt.get("content") or receipt.get("recovery_requires_new_conversation")
            or not safe_empty_reply_evidence(evidence, receipt)
            or any(not isinstance(receipt.get(k), str) or not receipt[k] for k in (
                "provider_binding_id", "provider_account_identity", "client_conversation_id", "model"))):
        return None
    timeline = receipt.get("_execution_timeline") or []
    stages = {item.get("stage") for item in timeline if isinstance(item, dict)}
    stream = next((item for item in reversed(timeline) if isinstance(item, dict)
                   and item.get("stage") == "stream_finished"), {})
    closed = (stream.get("stream_end") == "done" and not stream.get("sse_error_event")
              and not stream.get("sse_parse_errors"))
    legacy_observed = (not stream and type(receipt.get("_result_wait_ended_at")) in {int, float}
                       and (receipt.get("_result_no_progress_reads") or 0) >= 3)
    if (not {"send_call_started", "response_headers_received", "task_finished"} <= stages
            or not (closed or legacy_observed)):
        return None
    return evidence


def safe_empty_reply_evidence(evidence, receipt):
    fields = {"conversation_id", "request_message_id", "final_message_id", "retry_parent_message_id", "observed_at"}
    if (not isinstance(evidence, dict) or set(evidence) != fields
            or any(not isinstance(evidence.get(k), str) or not 1 <= len(evidence[k]) <= 200
                   for k in fields - {"observed_at"})
            or evidence["conversation_id"] != receipt.get("conversation_id")
            or evidence["request_message_id"] != receipt.get("request_message_id")
            or evidence["final_message_id"] == evidence["request_message_id"]
            or evidence["retry_parent_message_id"] == evidence["request_message_id"]
            or type(evidence["observed_at"]) not in {int, float}
            or not math.isfinite(evidence["observed_at"]) or evidence["observed_at"] <= 0):
        return None
    return dict(evidence)


UNRECOVERABLE_QUALIFIED_READS = 3
_FIELDS = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
           "conversation_id", "parent_message_id")


class ImageThreadError(ValueError):
    def __init__(self, code: str, *, status: int = 409, submitted: bool = False):
        super().__init__(code)
        self.code, self.status = code, status
        self.upstream_submitted = submitted


def _clean(value: object, default: str = "") -> str:
    return str(value or default).strip()


def _request_hash(mode: str, payload: dict[str, Any]) -> str:
    """Hash the immutable task request without persisting prompts or image bytes."""
    image_hashes = []
    for item in payload.get("images") or []:
        if isinstance(item, tuple) and item and isinstance(item[0], bytes):
            image_hashes.append(hashlib.sha256(item[0]).hexdigest())
    mask_hashes = []
    for item in payload.get("mask") or []:
        if isinstance(item, tuple) and item and isinstance(item[0], bytes):
            mask_hashes.append(hashlib.sha256(item[0]).hexdigest())
    contract = {
        "mode": mode,
        "prompt_sha256": hashlib.sha256(_clean(payload.get("prompt")).encode("utf-8")).hexdigest(),
        "model": _clean(payload.get("model"), "gpt-image-2"),
        "size": _clean(payload.get("size")),
        "quality": _clean(payload.get("quality"), "auto"),
        "provider_binding_id": _clean(payload.get("provider_binding_id")),
        "provider_account_identity": _clean(payload.get("provider_account_identity")),
        "client_conversation_id": _clean(payload.get("client_conversation_id")),
        "conversation_id": _clean(payload.get("conversation_id")),
        "parent_message_id": _clean(payload.get("parent_message_id")),
        "retain_conversation": bool(payload.get("retain_conversation")),
        "image_sha256": image_hashes,
        "mask_sha256": mask_hashes,
    }
    # Keep old task fingerprints unchanged when the caller has no override.
    if _clean(payload.get("upstream_model")):
        contract["upstream_model"] = _clean(payload.get("upstream_model"))
    if "_requested_account_ref" in payload:
        contract["_requested_account_ref"] = payload["_requested_account_ref"]
    if "_scheduling" in payload:
        contract["_scheduling"] = payload["_scheduling"]
    if "_product_work" in payload:
        contract["_product_work"] = payload["_product_work"]
    if "image_account_handoff_v1" in payload:
        contract["image_account_handoff_v1"] = payload["image_account_handoff_v1"]
    if "_confirmed_terminal_successor" in payload:
        contract["_confirmed_terminal_successor"] = payload["_confirmed_terminal_successor"]
    if "_retired_image_handoff" in payload:
        contract["_retired_image_handoff"] = payload["_retired_image_handoff"]
    contract.update(input_fields(payload))
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _id(value):
    return isinstance(value, str) and value not in {".", ".."} and bool(re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", value))


def input_fields(payload):
    """Return only explicit new fields; absence preserves old immutable hashes."""
    thread = payload.get("image_thread_id")
    source = payload.get("edit_source_task_id")
    index = payload.get("edit_source_index", 0)
    if not thread and not source and index in (0, None):
        return {}
    if not _id(thread) or (source and not _id(source)):
        raise ImageThreadError("IMAGE_THREAD_INPUT_INVALID", status=400)
    if type(index) is not int or index < 0 or index >= 16 or (not source and index != 0):
        raise ImageThreadError("IMAGE_THREAD_INPUT_INVALID", status=400)
    if any(payload.get(key) for key in (*_FIELDS, "retain_conversation", "upstream_model")):
        raise ImageThreadError("IMAGE_THREAD_CURSOR_FORBIDDEN", status=400)
    if payload.get("model", "gpt-image-2") != "gpt-image-2" or int(payload.get("n") or 1) != 1:
        raise ImageThreadError("IMAGE_THREAD_MODEL_UNSUPPORTED", status=400)
    return {"image_thread_id": thread, **({"edit_source_task_id": source, "edit_source_index": index} if source else {})}


def _listing_check(condition):
    if not condition:
        raise ValueError("invalid listing picture reference")


def listing_pictures(body, kind, digest):
    """Only inline images in an immutable original can supply another turn."""
    if kind == "plan":
        _listing_check(body.get("program_id") and listing_request_digest(body) == digest)
        ref = body["product_ref"]
        pictures = [item["data"] for item in body["media"]]
    else:
        _listing_check(kind == "text" and body.get("client_request_id") and text_request_hash(body) == digest)
        ref = body["product_work"]["product_ref"]
        pictures = [url["url"] for url in listing_image_urls(body)
                    if isinstance(url["url"], str) and url["url"].startswith("data:image/")]
    _listing_check(isinstance(ref, str) and ref and all(isinstance(p, str) and p.startswith("data:image/")
                                                       and ";base64," in p for p in pictures))
    return ref, pictures


def listing_image_urls(body):
    for message in body.get("messages", []):
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                    yield part["image_url"]


def restore_listing_step(record, read_original, unpack, limit, *, verified_plan=None):
    """Resolve references only at image positions. Never fetch or resubmit a request."""

    try:
        _listing_check(isinstance(record, list) and len(record) == 6)
        source_kind, name, source_hash, kind, request_hash, packed = record
        if verified_plan is not None and source_kind == "plan" and name == verified_plan[0]:
            _listing_check(source_hash == verified_plan[1])
            ref, pictures = verified_plan[2:]
        else:
            ref, pictures = listing_pictures(read_original(name), source_kind, source_hash)
        body = unpack(packed)
        expanded = 0

        def image(index):
            nonlocal expanded
            _listing_check(type(index) is int and 0 <= index < len(pictures))
            value = pictures[index]
            expanded += len(value)
            _listing_check(expanded <= limit)
            return value

        if kind == "text":
            _listing_check(body["product_work"]["product_ref"] == ref and body.get("client_request_id"))
            for slot in listing_image_urls(body):
                if not isinstance(slot["url"], str):
                    slot["url"] = image(slot["url"])
            actual = text_request_hash(body)
        else:
            _listing_check(kind == "image")
            payload = body["payload"]
            _listing_check(payload["_product_work"]["product_ref"] == ref)
            for pos, item in enumerate(payload["images"]):
                _listing_check(isinstance(item, tuple) and len(item) == 3)
                if not isinstance(item[0], bytes):
                    url = image(item[0])
                    _listing_check(url.startswith("data:" + item[2] + ";base64,"))
                    payload["images"][pos] = (base64.b64decode(url.split(",", 1)[1], validate=True), *item[1:])
            actual = _request_hash(body["mode"], payload)
        _listing_check(expanded and actual == request_hash)
        return body
    except (TypeError, AttributeError, KeyError, IndexError) as exc:
        raise ValueError("invalid listing picture reference") from exc


def pack_answered_pictures(original, source, body, kind, request_hash):
    """Keep every nonmatching image and all prompt/identity fields verbatim."""
    from copy import deepcopy

    _, pictures = listing_pictures(original, source[0], source[2])
    indexes = {}
    for i, picture in enumerate(pictures):
        indexes.setdefault(picture, i)
    compact = deepcopy(body)
    matches = 0
    if kind == "text":
        for slot in listing_image_urls(compact):
            _listing_check(isinstance(slot["url"], str))
            if slot["url"] in indexes:
                slot["url"] = indexes[slot["url"]]
                matches += 1
    elif kind == "image":
        items = compact["payload"].get("images", [])
        for i, item in enumerate(items):
            _listing_check(isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], bytes))
            data = "data:" + item[2] + ";base64," + base64.b64encode(item[0]).decode("ascii")
            if data in indexes:
                items[i] = (indexes[data], *item[1:])
                matches += 1
    else:
        raise ValueError("unsupported listing input")
    if not matches:
        return None
    return ["listing_step", [*source, kind, request_hash, pack_input(compact)]]
