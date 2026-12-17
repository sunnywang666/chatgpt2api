"""Recovery of legacy image protocols inside their existing text receipt.

Slots are execution progress, not additional tasks or capacity reservations.
Only the original admission worker sends; the recovery lease only reads and
downloads. Completed slot files share the original private output directory.
"""
import base64
from dataclasses import asdict, replace
import json
import os
import uuid

from services.request_context import AdmissionLost, current_request, executing
from services.task_store import EXECUTION_TIMELINE_LIMIT


PROTOCOLS = {"openai_v1_image_generations", "openai_v1_image_edit", "openai_v1_chat_complete", "openai_v1_response"}


class _RecoveryContext:
    """Attribute paced GETs to the existing lease; never authorize a POST."""
    def __init__(self, service, owner, receipt):
        self.service, self.owner, self.original = service, owner, receipt
        self.request_id = receipt["request_id"]
        self.phase = "read_image_request"

    def receipt(self):
        return self.original

    def before_send(self):
        raise AdmissionLost("image recovery cannot submit a model request")

    def release_turn(self):
        pass  # Only verified original-branch evidence releases its reservation.

    def log_fields(self):
        return {"model": self.original.get("model"), "operation": "image", "route": "chat",
                "retained_input_bytes": self.original.get("_input_bytes"), "recovery_phase": self.phase}

    def record_limit(self, evidence):
        self.service._update_recovery_claim(self.owner, self.original,
            rate_limit={**evidence, "recovery_phase": self.phase})

    def set_phase(self, phase):
        self.service._update_recovery_claim(self.owner, self.original, recovery_phase=phase)
        self.phase = phase


def supported(receipt):
    return (receipt.get("_route") == "chat" and receipt.get("_operation") == "image"
            and receipt.get("_forward_protocol") in PROTOCOLS and receipt.get("_input_ref")
            and isinstance(receipt.get("_image_recovery"), dict) and bool(receipt["_image_recovery"]))


def wire_identity():
    context = current_request.get()
    receipt = context.receipt() if context is not None else {}
    return receipt.get("_wire_identity", {}) if receipt.get("_operation") == "image" else {}


def prepare(context, request):
    receipt = context.receipt()
    if (context.kind != "text" or receipt.get("_route") != "chat"
            or receipt.get("_forward_protocol") not in PROTOCOLS or receipt.get("_operation") != "image"):
        return False
    if receipt.get("_image_recovery") and receipt["_image_recovery"].get("n") != request.n:
        raise AdmissionLost("original image request count changed")
    if not receipt.get("_image_recovery"):
        from services.protocol.conversation import count_text_tokens
        from utils.image_tokens import count_image_content_tokens
        context.admission.update_claim(context, _image_recovery={
            "model": request.model, "n": request.n, "response_format": request.response_format,
            "base_url": request.base_url, "size": request.size, "quality": request.quality,
            "input_text_tokens": count_text_tokens(request.prompt, request.model),
            "input_image_tokens": count_image_content_tokens([
                {"type": "image_url", "image_url": {"url": value}} for value in request.images or []], request.model),
        })
    return True


def _slot(receipt, index):
    return dict((receipt.get("_image_slots") or {}).get(str(index)) or {})


def _slot_changes(receipt, index, **changes):
    return {"_image_slots": {**receipt.get("_image_slots", {}), str(index): {**_slot(receipt, index), **changes}}}


def _load_outputs(store, slot):
    from services.protocol.conversation import ImageOutput
    with store.output_file(slot["output_ref"]) as handle:
        return [ImageOutput(**value) for value in json.load(handle)]


def _slot_message_id(owner, request_id, receipt, index):
    if index == 0:
        return receipt["request_message_id"]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, owner + ":" + request_id + ":" + str(index)))


def can_resume_unsent_slot(kind, owner, request_id, receipt, *, before_send=False):
    """A recovered multi-image call can send only its next, never-submitted slot.

    Keep the whole request classified as previously sent everywhere else. This
    check runs on the current receipt in the claim and send transactions. The
    worker also reads each saved output before it gets to the next send.
    """
    if (kind != "text" or not isinstance(receipt.get("_forward_protocol"), str) or not supported(receipt)
            or receipt.get("request_id") != request_id or not isinstance(receipt.get("request_message_id"), str)
            or not receipt["request_message_id"].strip()
            or not receipt.get("provider_binding_id") or not receipt.get("provider_account_identity")
            or receipt.get("status") not in ("queued", "running")
            or before_send and receipt["status"] != "running"
            or receipt.get("_submission_started") is not False
            or receipt.get("upstream_submission_started") not in (None, False)
            or receipt.get("upstream_outcome") != "generated" or receipt.get("upstream_unfinished") is not False
            or receipt.get("_upstream_terminal") is not False
            or any(receipt.get(key) for key in ("recovery_claim_id", "content", "data", "result",
                                               "result_file_ids", "result_sediment_ids"))):
        return False
    # Streaming forwards publish local SSE headers before iterating saved
    # outputs. Only that in-process response is valid here, never a queued one.
    head = receipt.get("_wire_head")
    if head is not None and not (receipt["status"] == "running" and isinstance(head, dict)
                                 and head.get("stream") is True and head.get("status") == 200):
        return False
    count, last = receipt.get("_expected_sends"), receipt.get("_last_sent_sequence")
    metadata, slots = receipt["_image_recovery"], receipt.get("_image_slots")
    if (any(type(i) is not int for i in (count, last, metadata.get("n"), receipt.get("_completed_slot"),
                                         receipt.get("_send_sequence")))
            or not 2 <= count <= 4 or metadata["n"] != count or not 0 <= last < count - 1
            or receipt["_completed_slot"] != last or not isinstance(slots, dict)):
        return False
    timeline = receipt.get("_execution_timeline")
    if (not isinstance(timeline, list) or any(not isinstance(e, dict) or not isinstance(e.get("stage"), str)
                                               for e in timeline)
            or receipt.get("send_count") not in (None, last + 1)):
        return False
    # Only a rolling tail survives long streams. The durable per-slot IDs,
    # send boundary and outputs below are required even if older events rolled off.
    guards = sum(e["stage"] == "send_guard_passed" for e in timeline)
    truncated = len(timeline) == EXECUTION_TIMELINE_LIMIT and not any(e["stage"] == "accepted" for e in timeline)
    if guards > last + 1 or (guards < last + 1 and not truncated):
        return False
    # A restart may leave the next message ID prepared, but never an extra
    # conversation, result or send marker. IDs belong to this owner and call.
    prepared = str(last + 1) in slots
    if ((before_send and not prepared) or receipt["_send_sequence"] not in (last + int(prepared), last + 1)
            or set(slots) != {str(i) for i in range(last + 1 + int(prepared))}):
        return False
    refs = set()
    for index in range(len(slots)):
        slot = slots[str(index)]
        if (not isinstance(slot, dict)
                or slot.get("request_message_id") != _slot_message_id(owner, request_id, receipt, index)):
            return False
        if index > last:
            return set(slot) <= {"request_message_id", "progress"}
        ref = slot.get("output_ref")
        if (slot.get("completed") is not True or not isinstance(ref, str) or len(ref) != 36
                or not ref.endswith(".bin") or any(c not in "0123456789abcdef" for c in ref[:-4]) or ref in refs):
            return False
        refs.add(ref)
    return True


def _saved_outputs(store, receipt, index):
    slot = _slot(receipt, index)
    outputs = _load_outputs(store, slot)
    if not outputs or any(item.index != index + 1 or item.total != receipt["_expected_sends"]
                          or item.kind not in ("result", "message")
                          or item.kind == "result" and not item.data
                          or item.kind == "message" and not item.text
                          or item.conversation_id and slot.get("conversation_id")
                          and item.conversation_id != slot["conversation_id"] for item in outputs):
        raise AdmissionLost("original image slot output does not match this request")
    return outputs


def cached_slot(context, index):
    receipt = context.receipt()
    if not _slot(receipt, index).get("completed"):
        return None
    return _saved_outputs(context.admission.store, receipt, index)


def slot_request(context, request, index):
    receipt = context.receipt()
    # A fresh admission claim resets _submission_started. The original slot's
    # persisted send boundary must still forbid replay after that reset.
    if "_last_sent_sequence" in receipt and index <= receipt["_last_sent_sequence"]:
        raise AdmissionLost("original image slot must be recovered before continuing")
    message_id = _slot_message_id(context.owner, context.request_id, receipt, index)
    context.admission.update_claim(context, **_slot_changes(receipt, index, request_message_id=message_id))
    def update(**changes):
        context.admission.update_claim(context, **_slot_changes(context.receipt(), index, **changes))
    def progress(step):
        update(progress=step)
    def cursor(conversation_id):
        previous = _slot(context.receipt(), index).get("conversation_id")
        if previous and previous != conversation_id:
            raise AdmissionLost("original image conversation changed")
        if conversation_id:
            update(conversation_id=conversation_id)
    def result_ids(file_ids, sediment_ids):
        if file_ids or sediment_ids:
            update(file_ids=list(dict.fromkeys(file_ids)), sediment_ids=list(dict.fromkeys(sediment_ids)))
    progress.request_message_id = message_id
    progress.record_conversation_id = cursor
    progress.record_result_ids = result_ids
    return replace(request, progress_callback=progress)


def _save_outputs(store, outputs):
    from services.durable_forward import MAX_OUTPUT_BYTES
    completed = [asdict(item) for item in outputs if item.kind in {"result", "message"}]
    if not completed:
        raise RuntimeError("original image slot has no completed output")
    data = json.dumps(completed, ensure_ascii=False).encode()
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError("private image output limit")
    ref = store.create_output()
    with store.output_file(ref, append=True) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return ref


def save_slot(context, index, outputs):
    ref = _save_outputs(context.admission.store, outputs)
    context.admission.update_claim(context, **_slot_changes(context.receipt(), index, output_ref=ref, completed=True),
                                   _completed_slot=index)
    if hasattr(context, "record_stage"):
        context.record_stage("artifact_saved", output_ref=ref)


def _prompt(spec):
    protocol, body = spec["protocol"], spec["payload"]
    if protocol == "openai_v1_chat_complete":
        from services.protocol.openai_v1_chat_complete import chat_image_args
        return chat_image_args(body)[1]
    if protocol == "openai_v1_response":
        from services.protocol.openai_v1_response import extract_response_prompt
        return extract_response_prompt(body.get("input"))
    return str(body.get("prompt") or "")


def _format(service, receipt, spec):
    from services.protocol import openai_v1_chat_complete as chat, openai_v1_response as responses
    from services.protocol.conversation import collect_image_outputs, stream_image_chunks
    from services.durable_forward import publish_recovered_wire
    from utils.image_tokens import image_usage, count_image_output_items_tokens
    metadata, identity = receipt["_image_recovery"], receipt.get("_wire_identity") or {}
    outputs = [output for index in range(metadata["n"]) for output in _saved_outputs(service.store, receipt, index)]
    result = collect_image_outputs(outputs)
    model, protocol = metadata["model"], receipt["_forward_protocol"]
    usage = image_usage(input_text_tokens=metadata["input_text_tokens"], input_image_tokens=metadata["input_image_tokens"],
                        output_tokens=count_image_output_items_tokens(result.get("data"), metadata["size"], metadata["quality"]))
    if protocol in {"openai_v1_image_generations", "openai_v1_image_edit"}:
        response, events = {**result, "usage": usage}, stream_image_chunks(outputs)
    elif protocol == "openai_v1_chat_complete":
        response = chat.completion_response(model, chat.image_result_content(result), identity.get("created") or result.get("created"))
        response["id"] = identity.get("id") or response["id"]
        response["usage"] = chat.chat_usage_from_image_usage(usage)
        events = chat.stream_image_chat_completion(outputs, model, identity=identity)
    else:
        events = list(responses.stream_image_response(outputs, _prompt(spec), model, metadata["input_image_tokens"],
                                                     metadata["size"], metadata["quality"], identity=identity))
        response = responses.collect_response(events)
    return publish_recovered_wire(service, receipt, response, events, bool(spec["payload"].get("stream")))


def _ended(document, conversation_id, message_id):
    from services.conversation_binding_service import ConversationBindingService, _completed_request_turn
    if ConversationBindingService._request_anchor_from_document(
            document, conversation_id, message_id, recovery_scan={}) is None:
        raise RuntimeError("original image user message is missing")
    mapping, children = document["mapping"], {}
    for node_id, node in mapping.items():
        if isinstance(node, dict) and node.get("parent"):
            children.setdefault(str(node["parent"]), []).append(str(node_id))
    return _completed_request_turn(mapping, children, message_id, conversation_id)


def _resolve_original_urls(backend, conversation_id, file_ids, sediment_ids):
    # The normal polling resolver tolerates partial URL failures. Recovery
    # must retain every saved original ID and propagate its 429/retry evidence.
    urls = []
    for source, ids in (("file", file_ids), ("sediment", sediment_ids)):
        for result_id in dict.fromkeys(ids):
            if result_id == "file_upload":
                continue
            url = (backend._get_file_download_url(result_id) if source == "file"
                   else backend._get_attachment_download_url(conversation_id, result_id))
            if not url:
                raise RuntimeError("original image download URL is unavailable")
            if url not in urls:
                urls.append(url)
    return urls


def _terminal_result_ids(backend, document, ended, message_id):
    records = backend._extract_image_tool_records({**document, "current_node": ended["final_message_id"]}, message_id)
    result = {key: list(dict.fromkeys(value for record in records for value in record[key]))
              for key in ("file_ids", "sediment_ids")}
    if not any(result.values()):
        raise RuntimeError("original image is still unresolved")
    return result


def recover(service, owner, receipt):
    context = _RecoveryContext(service, owner, receipt)
    with executing(context):
        context.set_phase("read_image_request")
        try:
            return _recover(service, owner, receipt, context)
        except Exception as exc:
            # The text recovery boundary persists generic read failures. Carry
            # the already-safe operation phase across that boundary so a
            # download failure is not relabelled as conversation_detail.
            from services.conversation_binding_service import ConversationBindingError
            if isinstance(exc, ConversationBindingError):
                raise
            evidence = {**service._generic_recovery_read_error(exc), "phase": context.phase}
            failure_code, _ = service._recovery_failure(exc)
            wrapped = ConversationBindingError(
                "original image recovery read failed",
                code=failure_code,
                recovery_read_error=evidence,
            )
            raise wrapped from exc


def _recover(service, owner, receipt, context):
    """Read/download the submitted slot; requeue only its unsent successors."""
    from services.account_service import account_service
    from services.openai_backend_api import OpenAIBackendAPI
    from services.conversation_binding_service import ConversationBindingService
    from services.protocol.conversation import ImageOutput, format_image_result
    spec = service.store.load_input(receipt["_input_ref"])["_forward"]
    metadata = receipt["_image_recovery"]
    index = next((i for i in range(metadata["n"]) if not _slot(receipt, i).get("completed")), metadata["n"])
    def save_slot_progress(**changes):
        nonlocal receipt
        receipt = service._update_recovery_claim(owner, receipt, **_slot_changes(receipt, index, **changes))
    if index < metadata["n"] and index <= receipt.get("_last_sent_sequence", -1):
        slot = _slot(receipt, index)
        if not slot.get("request_message_id"):
            raise RuntimeError("original image slot identity is unavailable")
        binding = receipt["provider_binding_id"]
        if account_service.get_bound_account_identity(binding) != receipt["provider_account_identity"]:
            raise RuntimeError("original image account changed")
        token = account_service.get_bound_text_access_token(binding, model="auto")
        with account_service.conversation_binding_lock(binding, receipt["client_conversation_id"]):
            backend = OpenAIBackendAPI(token)
            try:
                conversation_id = slot.get("conversation_id")
                document = None
                def download_results(result_ids):
                    context.set_phase("resolve_image_download")
                    urls = _resolve_original_urls(backend, conversation_id, **result_ids)
                    context.set_phase("download_image")
                    downloaded = []
                    for url in urls:
                        # The existing downloader deduplicates equal bytes.
                        # First prove every URL succeeded, then deduplicate.
                        images = backend.download_image_bytes([url])
                        if len(images) != 1 or not images[0]:
                            raise RuntimeError("original image download is incomplete")
                        if images[0] not in downloaded:
                            downloaded.append(images[0])
                    if not downloaded:
                        raise RuntimeError("original image download is incomplete")
                    context.set_phase("save_image_result")
                    data = format_image_result([{"b64_json": base64.b64encode(value).decode("ascii")} for value in downloaded],
                                               _prompt(spec), metadata["response_format"], metadata["base_url"])["data"]
                    ref = _save_outputs(service.store, [ImageOutput(kind="result", model=metadata["model"], index=index + 1,
                                        total=metadata["n"], data=data, conversation_id=conversation_id)])
                    save_slot_progress(output_ref=ref, output_result_ids=result_ids)

                if not conversation_id:
                    located, document = ConversationBindingService._locate_text_request_conversation(backend, {
                        **receipt, "request_message_id": slot["request_message_id"], "conversation_id": "",
                        "request_parent_message_id": "", "parent_message_id": "",
                    })
                    conversation_id = located["conversation_id"]
                    save_slot_progress(conversation_id=conversation_id)
                file_ids, sediment_ids = slot.get("file_ids") or [], slot.get("sediment_ids") or []
                # Saved image IDs are download authority. Never rerun an image
                # tool or poll generation when those original IDs are present.
                if not file_ids and not sediment_ids:
                    document = document or backend._get_conversation(conversation_id)
                    ended = _ended(document, conversation_id, slot["request_message_id"])
                    if not ended:
                        raise RuntimeError("original image branch is not known to have ended")
                    receipt = service._update_recovery_claim(owner, receipt,
                        **_slot_changes(receipt, index, turn_end=ended), _upstream_terminal=True, _turn_reserved=False)
                    result_ids = _terminal_result_ids(backend, document, ended, slot["request_message_id"])
                    file_ids, sediment_ids = result_ids["file_ids"], result_ids["sediment_ids"]
                    save_slot_progress(file_ids=file_ids, sediment_ids=sediment_ids)
                if not slot.get("output_ref"):
                    download_results({"file_ids": file_ids, "sediment_ids": sediment_ids})
                # A saved image is not, by itself, proof that other work on the
                # original branch ended. Keep the downloaded file while waiting.
                context.set_phase("read_image_request")
                document = document or backend._get_conversation(conversation_id)
                ended = _ended(document, conversation_id, slot["request_message_id"])
                if not ended:
                    raise RuntimeError("original image branch is not known to have ended")
                complete_ids = _terminal_result_ids(backend, document, ended, slot["request_message_id"])
                # SSE IDs and cached output can precede additional results on
                # the same original branch. Keep the cached file and its exact
                # coverage until a complete replacement has been saved.
                coverage = _slot(receipt, index).get("output_result_ids") or {"file_ids": file_ids, "sediment_ids": sediment_ids}
                receipt = service._update_recovery_claim(owner, receipt,
                    **_slot_changes(receipt, index, **complete_ids, output_result_ids=coverage, turn_end=ended),
                    _upstream_terminal=True, _turn_reserved=False)
                if any(set(complete_ids[key]) != set(coverage[key]) for key in complete_ids):
                    download_results(complete_ids)
                receipt = service._update_recovery_claim(owner, receipt,
                    **_slot_changes(receipt, index, completed=True, turn_end=ended), _completed_slot=index,
                    _upstream_terminal=True, _turn_reserved=False)
                index += 1
            finally:
                backend.close()
    if index < metadata["n"]:
        # Every preceding submitted slot is complete and saved. The original
        # scheduler will choose this source/account again before any next send.
        queued = {"status": "queued", "_claim_id": None, "_executing": False, "_submission_started": False,
                  "_turn_reserved": False, "_upstream_terminal": False, "_wire_head": None,
                  "upstream_unfinished": False, "upstream_outcome": "generated", "_ready_at": service._now()}
        # Reject damaged prefixes here, before they can bounce between an
        # immediately due queue and the original reader. No disk I/O in claim.
        candidate = {**receipt, **queued, "recovery_claim_id": None}
        if not can_resume_unsent_slot("text", owner, context.request_id, candidate):
            raise AdmissionLost("original image slot history needs reconciliation")
        for previous in range(index):
            _saved_outputs(service.store, receipt, previous)
        return queued
    context.set_phase("format_image_response")
    return {"status": "succeeded", **_format(service, receipt, spec)}
