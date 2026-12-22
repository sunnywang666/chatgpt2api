"""Deliver an explicitly length-rejected legacy screen in its original image turns."""
from __future__ import annotations

import json
from math import ceil

from services.listing_sequence import _object

MESSAGE_TOO_LONG = "你提交的消息过长，请编辑后重新发送。"
_MAX_BYTES = 96 * 1024
_BATCH = "direct_listing_procurement_fine_screen_batch"
_MORE = "direct_listing_procurement_fine_screen_more_images"


def rejected(row, now):
    """Only an explicit rejection of one physical first message, still a bare user leaf."""
    from services.generation_completion import retry_evidence
    from services.text_task_service import TextTaskService

    if (row.get("_source") != "internal:listing" or not row.get("_listing_program")
            or not (row.get("_product_work") or {}).get("step_ref", "").endswith(":source-facts-batch:1")
            or row.get("_route", "chat") != "chat" or row.get("_operation", "text") != "text"
            or row.get("status") != "failed" or row.get("error_code") != "RESULT_UNRECOVERABLE"
            or row.get("_submission_started") is not True or row.get("_expected_sends") != 1
            or row.get("upstream_outcome") != "unknown" or row.get("recovery_reason") != "REQUEST_RESULT_NOT_FOUND"
            or not row.get("request_parent_message_id")
            or row["request_parent_message_id"] != row.get("_submission_parent_message_id")
            or row.get("_execution_wait_ended_at") is None or "_missing_successor_resume" in row
            or any(row.get(k) for k in ("_public_session_ref", "_forward_protocol", "_derived_input",
                    "_text_account_handoff", "_supersedes_request_id", "_archived_account_exit", "_send_hold",
                    "_claim_id", "recovery_claim_id", "_recovery_claim_id", "_recovery_claim_until",
                    "_executing", "_turn_reserved", "_upstream_terminal", "_turn_end_evidence",
                    "content", "result", "data", "result_file_ids", "result_sediment_ids", "upstream_unfinished",
                    "_empty_reply_evidence", "manual_result", "recovery_requires_new_conversation"))
            or not TextTaskService._no_final_successor_source(row, now)):
        return False
    cursor = retry_evidence(row)
    if not cursor or cursor["retry_parent_message_id"] != row["request_message_id"]:
        return False
    timeline = row.get("_execution_timeline")
    if not isinstance(timeline, list) or not all(isinstance(e, dict) for e in timeline):
        return False
    stages = [e.get("stage") for e in timeline]
    required = ["send_call_started", "response_headers_received", "stream_finished", "task_finished"]
    if [s for s in stages if s in required] != required or "artifact_saved" in stages:
        return False
    stream = timeline[stages.index("stream_finished")]
    return (timeline[stages.index("response_headers_received")].get("status_code") == 200
            and stream.get("stream_end") == "done" and stream.get("sse_error_event") is True
            and stream.get("sse_parse_errors") == 0 and stream.get("sse_terminal_assistant_events") == 0
            and stream.get("upstream_error") == {"message": MESSAGE_TOO_LONG})


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _size(value):
    return len(_json(value).encode())


def distribute(first, count):
    """Spread specs in order, keeping all IDs, fields, labels and the number of calls."""
    question = _object(first)
    instructions = question.get("instructions")
    if (type(count) is not int or count < 2 or question.get("task") != _BATCH
            or question.get("batch") != 1 or question.get("batchCount") != count
            or not isinstance(instructions, dict) or "links" in question
            or instructions.get("task") != "direct_listing_procurement_fine_screen"
            or instructions.get("imageBatchCount") != count or not isinstance(instructions.get("links"), list)
            or not instructions["links"] or len(first.encode()) <= _MAX_BYTES):
        return None
    links = instructions.pop("links")
    rules = instructions.get("rules")
    if not isinstance(rules, list) or not rules or not isinstance(rules[-1], str) or not rules[-1].startswith(
            "Images arrive in imageBatchCount numbered batches of this same product and conversation."):
        return None
    rules[-1] = ("Combine links across every batch in this conversation. Append specs by offerId in order, "
                 "using the first appearance of that link for its images, options and quoteDefaults. "
                 "Image numbers refer to that link's list. Match attachments by batchImageRefs. "
                 "Wait for the last batch to decide. Cover every listed SKU exactly once.")
    groups = [[]]
    used = _size(instructions)
    goal = min(72 * 1024, max(24 * 1024, ceil(len(first.encode()) * 1.25 / count)))
    seen = set()
    for link in links:
        if (not isinstance(link, dict) or type(link.get("offerId")) is not str or not link["offerId"]
                or link["offerId"] in seen or not isinstance(link.get("specs"), list) or not link["specs"]):
            return None
        seen.add(link["offerId"])
        specs = link.pop("specs")
        part = None
        for spec in specs:
            if not isinstance(spec, dict):
                return None
            width = _size(spec) + 1
            overhead = 0 if part else _size(link) + 12
            if used + overhead + width > goal and (groups[-1] or used + overhead + width > _MAX_BYTES - 8192):
                if len(groups) >= count:
                    return None
                groups.append([])
                used = 0
                if part:
                    link = {"offerId": link["offerId"]}
                part = None
                overhead = _size(link) + 12
            if not part:
                part = {**link, "specs": []}
                groups[-1].append(part)
            part["specs"].append(spec)
            used += width + overhead
            if used > _MAX_BYTES - 8192:
                return None
    return instructions, groups


def render(layout, prompt, index, count):
    """Only the transport copy changes. Preserve the exact original attachment batch."""
    original = _object(prompt)
    if (original.get("batch") != index + 1 or original.get("batchCount") != count
            or original.get("task") != (_MORE if index else _BATCH)
            or not isinstance(original.get("responseRule"), str) or not 0 <= index < count):
        raise ValueError("screen batch identity changed")
    instructions, groups = layout
    part = {**original, "task": _BATCH, "links": groups[index] if index < len(groups) else []}
    if not index:
        part["instructions"] = instructions
    else:
        part["batchImageRefs"] = [im["attachmentRef"] for im in original["images"]]
    wire = _json(part)
    if len(wire.encode()) > _MAX_BYTES:
        raise ValueError("screen batch still too long")
    return wire


def project(messages, first, index, count):
    """Change only the current question. Prior handoff messages are already projected."""
    parts = messages[-1]["content"]
    prompt = parts[0]["text"]
    layout = distribute(first, count)
    if not layout:
        raise ValueError("screen plan cannot fit original turns")
    wire = render(layout, prompt, index, count)
    return [*messages[:-1], {**messages[-1], "content": [{**parts[0], "text": wire}, *parts[1:]]}]


def used(row):
    """A late answer for the original bundle keeps every remaining original prompt."""
    from services.text_task_service import TextTaskService

    marker = TextTaskService._missing_successor_attempt(row)
    return bool(marker and row.get("status") == "succeeded" and marker["state"] in ("submitted", "recovered")
                and marker.get("result_source") != "original" and marker.get("accepted_at")
                and rejected(marker["prior"], marker["accepted_at"]))


def continuation(store, owner, row, body):
    """Use the first turn's durable receipt, never a caller-provided switch."""
    from services.listing_program import _PROGRAM, _digest, _proof, current_waiting_text

    parts = body["messages"][-1]["content"]
    if (not isinstance(parts, list) or not parts or not isinstance(parts[0], dict)
            or not isinstance(parts[0].get("text"), str) or _MORE not in parts[0]["text"]):
        return body
    with store.connect() as db:
        db.execute("BEGIN")
        state = store.runtime(db, _PROGRAM + row["_product_work_key"])
        if not state or len(state["turns"]) < 2:
            return body
        head, tail = state["turns"][0], state["turns"][-1]
        if head["step"] != "source-facts-batch:1" or tail["stage"] != "procurement":
            return body
        first = store.read_receipt(db, "text", owner, head["rid"])
        if not first or not used(first):
            return body
        if (not current_waiting_text(store, db, owner, row["request_id"], row)
                or first.get("_listing_program") != state["id"] or _proof(first, "text") != head["proof"]):
            raise ValueError("screen owner changed")
    step = store.load_input(head["descriptor"])
    actual = store.load_input(tail["descriptor"])
    if (_digest(step) != head["descriptor_digest"] or _digest(actual) != tail["descriptor_digest"]
            or _digest(_object(parts[0]["text"])) != _digest(_object(actual["prompt"]))):
        raise ValueError("screen evidence changed")
    messages = project(body["messages"], step["prompt"], len(state["turns"]) - 1, len(state["procurement_turns"]))
    return {**body, "messages": messages}
