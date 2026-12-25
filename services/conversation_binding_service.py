from __future__ import annotations

import hashlib
import json
import math
import re
import time
from copy import deepcopy
from contextlib import ExitStack, closing, nullcontext
from datetime import datetime
from enum import Enum
from typing import Any
from curl_cffi import CurlInfo
from curl_cffi.requests.exceptions import RequestException

from services.account_service import account_service
from services.account_request_pacing import (AccountReadRetryBudgetInsufficient,
                                             AccountRequestDeadlineExceeded,
                                             account_pacing_snapshot)
from services.openai_backend_api import ConversationArchiveCursorMismatch, InvalidImageInputError, OpenAIBackendAPI, explicit_final_channel
from services.protocol.conversation import conversation_events, sanitize_output_text
from services.request_context import (ARCHIVE_OPERATION_BUDGET_SECONDS, bounded_lock,
                                      manual_conversation_read_budget, operation_budget,
                                      operation_effective_deadline, current_operation_deadline,
                                      current_request, current_sender_exact_read)
from services.receipt_inputs import TERMINAL_EMPTY_REASON, TURN_END_EVIDENCE_FIELD
from services.task_store import sqlite_diagnostics
from utils.helper import UpstreamHTTPError
from utils.log import logger
from utils.upstream_error import safe_upstream_error, safe_upstream_response_ids


class TextRecoveryReason(str, Enum):
    ACCOUNT_IDENTITY_MISMATCH = "ACCOUNT_IDENTITY_MISMATCH"
    CONVERSATION_ID_MISMATCH = "CONVERSATION_ID_MISMATCH"
    REQUEST_MESSAGE_NOT_FOUND = "REQUEST_MESSAGE_NOT_FOUND"
    REQUEST_PARENT_MISMATCH = "REQUEST_PARENT_MISMATCH"
    REQUEST_BRANCH_AMBIGUOUS = "REQUEST_BRANCH_AMBIGUOUS"
    REQUEST_BRANCH_SUPERSEDED = "REQUEST_BRANCH_SUPERSEDED"
    REQUEST_RESULT_INCOMPLETE = "REQUEST_RESULT_INCOMPLETE"
    REQUEST_CONVERSATION_ADVANCED = "REQUEST_CONVERSATION_ADVANCED"
    REQUEST_RESULT_NOT_FOUND = "REQUEST_RESULT_NOT_FOUND"
    REQUEST_RESULT_TERMINAL_EMPTY = TERMINAL_EMPTY_REASON
    REQUEST_RESULT_NON_TEXT = "REQUEST_RESULT_NON_TEXT"
    REQUEST_CONVERSATION_UNATTRIBUTABLE = "REQUEST_CONVERSATION_UNATTRIBUTABLE"
    REQUEST_CONVERSATION_SCAN_INCOMPLETE = "REQUEST_CONVERSATION_SCAN_INCOMPLETE"
    CONVERSATION_NOT_FOUND = "CONVERSATION_NOT_FOUND"


_ACTIVE_TEXT_RESULT_STATUSES = frozenset({"in_progress", "running", "pending", "queued"})
_PARTIAL_TEXT_RESULT_STATUS = "finished_partial_completion"
NON_TEXT_RESULT_FIELD = "_non_text_result"
COMPLETED_SUCCESSOR_EVIDENCE_FIELD = "_completed_successor_evidence"
RESULT_OBSERVATION_FIELD = "_original_result_observation"
OBSERVED_CONTENT_TYPES = frozenset({"text", "code", "execution_output", "thoughts", "reasoning_recap"})
_VERIFIED_EXACT_INCOMPLETE = object()
_VERIFIED_SENDER_READ = object()


def _content_observation(content):
    """Measure known text/tool envelopes without retaining their contents."""
    if not isinstance(content, dict):
        return None
    kind = content.get("content_type")
    if not isinstance(kind, str):
        return None
    items = finished = 0
    if kind == "text":
        parts = content.get("parts")
        if not isinstance(parts, list) or any(not isinstance(part, str) for part in parts):
            return None
        chars = sum(len(part) for part in parts)
    elif kind in {"code", "execution_output", "reasoning_recap"}:
        text = content.get("content" if kind == "reasoning_recap" else "text")
        if not isinstance(text, str):
            return None
        chars = len(text)
    elif kind == "thoughts":
        thoughts = content.get("thoughts")
        if not isinstance(thoughts, list) or len(thoughts) > 128:
            return None
        chars, items = 0, len(thoughts)
        for thought in thoughts:
            if (not isinstance(thought, dict)
                    or not isinstance(thought.get("summary"), str)
                    or not isinstance(thought.get("content"), str)
                    or type(thought.get("finished")) is not bool
                    or not isinstance(thought.get("chunks"), list)
                    or len(thought["chunks"]) > 512
                    or any(not isinstance(chunk, str) for chunk in thought["chunks"])):
                return None
            chars += len(thought["summary"]) + len(thought["content"]) + sum(map(len, thought["chunks"]))
            items += len(thought["chunks"])
            finished += int(thought["finished"])
    else:
        return None  # Media or unknown envelopes cannot qualify as empty text.
    return {"content_type": kind, "text_chars": chars, "content_items": items, "finished_items": finished}


def _phase_label(value, known):
    return None if value is None else value if isinstance(value, str) and value in known else "other"


def _result_phase_observation(mapping, nodes, request_message_id, current_node):
    """Retain only phase labels for the already validated original branch."""
    relation = ("missing" if current_node is None else "request" if current_node == request_message_id
                else "observed" if any(current_node == node["id"] for node in nodes) else "other")
    phases = []
    for node in nodes:
        message = mapping[node["id"]]["message"]
        metadata = message.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        finish = metadata.get("finish_details")
        finish = finish if isinstance(finish, dict) else {}
        phases.append({
            "id": node["id"],
            "channel": _phase_label(message.get("channel"), ("analysis", "final", "commentary")),
            "metadata_channel": _phase_label(metadata.get("channel"), ("analysis", "final", "commentary")),
            "recipient": _phase_label(message.get("recipient"), ("all",)),
            "is_complete": metadata.get("is_complete") if type(metadata.get("is_complete")) is bool else None,
            "finish_type": _phase_label(finish.get("type"), ("stop", "max_tokens", "length", "interrupted")),
        })
    return {"current_node_relation": relation,
            "current_node_id": current_node if relation in {"request", "observed"} else None,
            "nodes": phases}


def _strict_partial_text_final(message, node_id):
    """Recognize the one nonterminal final-text shape that may be observed.

    This is deliberately not a completion predicate.  It records the provider's
    partial result as an incomplete branch only, so a later complete answer
    still wins and a malformed/foreign partial tail cannot open a successor.
    """
    content = message.get("content") if isinstance(message, dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    author = message.get("author") if isinstance(message, dict) else None
    metadata = message.get("metadata") if isinstance(message, dict) else None
    return bool(
        isinstance(message, dict) and message.get("id") == node_id
        and isinstance(author, dict) and author.get("role") == "assistant"
        and message.get("status") == _PARTIAL_TEXT_RESULT_STATUS
        and "end_turn" in message
        and (message.get("end_turn") is None or message.get("end_turn") is False)
        and message.get("channel") == "final" and message.get("recipient") == "all"
        and (metadata is None or isinstance(metadata, dict) and metadata.get("channel") in (None, "final"))
        and isinstance(content, dict) and content.get("content_type") == "text"
        and isinstance(parts, list) and bool(parts)
        and all(isinstance(part, str) for part in parts) and bool("".join(parts).strip())
    )


def _partial_result_observation(value):
    """Return whether an already-unambiguous observation has the narrow partial tail."""
    if not isinstance(value, dict):
        return False
    nodes, phase = value.get("nodes"), value.get("phase")
    if not isinstance(nodes, list) or not nodes or not isinstance(phase, dict):
        return False
    partials = [node for node in nodes if isinstance(node, dict)
                and node.get("status") == _PARTIAL_TEXT_RESULT_STATUS]
    if len(partials) != 1 or partials[0] is not nodes[-1]:
        return False
    tail = partials[0]
    diagnostics = phase.get("nodes")
    if (tail.get("role") != "assistant" or tail.get("end_turn") is not False
            or tail.get("content_type") != "text" or tail.get("text_chars", 0) <= 0
            or phase.get("current_node_relation") != "observed"
            or phase.get("current_node_id") != tail.get("id")
            or not isinstance(diagnostics, list) or len(diagnostics) != len(nodes)):
        return False
    tail_phase = diagnostics[-1]
    if not isinstance(tail_phase, dict) or tail_phase.get("id") != tail.get("id"):
        return False
    if (tail_phase.get("channel") != "final" or tail_phase.get("recipient") != "all"
            or tail_phase.get("metadata_channel") not in (None, "final")):
        return False
    final_text = [node for node, diagnostic in zip(nodes, diagnostics)
                  if isinstance(node, dict) and isinstance(diagnostic, dict)
                  and node.get("role") == "assistant" and node.get("content_type") == "text"
                  and diagnostic.get("channel") == "final" and diagnostic.get("recipient") == "all"]
    if final_text != [tail]:
        return False
    return all(node.get("status") == "finished_successfully"
               for node in nodes if isinstance(node, dict) and node.get("role") == "tool")


def _result_observation(mapping, children, request_message_id, conversation_id, current_node=None):
    """Observe only this request's unambiguous branch, never message contents.

    An upstream heartbeat timestamp alone is not generation progress. Keep a
    bounded structural/text-length observation to distinguish a changing turn
    from a stale in_progress label. Missing or branching nodes cannot qualify.
    """
    node_id, visited, nodes, updated_at = request_message_id, {request_message_id}, [], None
    while children.get(node_id):
        successors = children[node_id]
        if len(successors) != 1 or len(nodes) >= 128:
            return None
        node_id = successors[0]
        if node_id in visited:
            return None
        visited.add(node_id)
        message = (mapping.get(node_id) or {}).get("message")
        if not isinstance(message, dict) or message.get("id") != node_id:
            return None
        author = message.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        if role == "user":
            return None  # A later user turn cannot establish our progress.
        status = message.get("status")
        if role not in {"assistant", "tool"}:
            return None
        partial = _strict_partial_text_final(message, node_id)
        if status not in _ACTIVE_TEXT_RESULT_STATUSES | {"finished_successfully"} and not partial:
            return None
        content = _content_observation(message.get("content"))
        if content is None:
            return None
        nodes.append({"id": node_id, "role": role, "status": status,
                      "end_turn": message.get("end_turn") is True, **content})
        value = message.get("update_time")
        if type(value) in (int, float) and math.isfinite(value) and value > 0:
            updated_at = max(updated_at or value, value)
    if not nodes:
        return None
    observation = {"conversation_id": conversation_id, "request_message_id": request_message_id,
            "nodes": nodes, "upstream_updated_at": updated_at,
            # Keep diagnostics outside nodes: changes to these labels alone
            # must not manufacture progress or restart the stalled-turn clock.
            "phase": _result_phase_observation(mapping, nodes, request_message_id, current_node)}
    # A partial final must be the current, sole leaf.  It may follow stale
    # assistant state and completed tools, but never an active tool or fork.
    if any(node["status"] == _PARTIAL_TEXT_RESULT_STATUS for node in nodes):
        return observation if _partial_result_observation(observation) else None
    return observation


def _request_parent_matches_receipt(
    receipt: dict[str, Any], observed_parent: str, mapping: dict[str, Any],
) -> bool:
    expected_parent = str(receipt.get(
        "request_parent_message_id", receipt.get("parent_message_id"),
    ) or "").strip()
    if not expected_parent or observed_parent == expected_parent:
        return True

    # A batched model POST can omit an intermediate context node from the GET
    # mapping. Accept only the exact outbound root saved before that POST,
    # and only when the predicted intermediate node was not persisted at all.
    # If it exists, a different parent is a real branch mismatch.
    submission_root = str(receipt.get("_submission_parent_message_id") or "").strip()
    return bool(
        submission_root
        and observed_parent == submission_root
        and submission_root in mapping
        and expected_parent not in mapping
    )


def _unique_review_ids(mapping, request_id, answer_id):
    # The mapping key alone is insufficient if the same message id appears
    # elsewhere in this conversation.
    for key, node in mapping.items():
        message = node.get("message") if isinstance(node, dict) else None
        if (isinstance(message, dict) and message.get("id") in (request_id, answer_id)
                and message["id"] != key):
            return False
    return True


def _matches_rechecked_review(backend, receipt, user_message):
    # A file pointer, size or name alone cannot prove image identity.
    text, images = receipt["_review_recheck"]
    content = user_message.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not images:
        return parts == [text] and content.get("content_type") == "text"
    if (not isinstance(parts, list) or content.get("content_type") != "multimodal_text"
            or len(parts) != len(images) + 1 or parts[-1] != text):
        return False
    for part, digest in zip(parts, images):
        pointer = part.get("asset_pointer") if isinstance(part, dict) else None
        if (not is_recovery_image_pointer(pointer) or not pointer.startswith("file-service://")
                or part.get("content_type") != "image_asset_pointer"):
            return False
        try:
            url = backend._get_file_download_url(pointer.removeprefix("file-service://"))
            if not url:
                return False
            data, = backend.download_image_bytes([url])
            if not data or hashlib.sha256(data).hexdigest() != digest:
                return False
        except Exception:
            # A missing attachment is not a missing conversation or an empty answer.
            return False
    return True


def _parent_mismatch_read_error(
    receipt: dict[str, Any], observed_parent: str, mapping: dict[str, Any],
) -> dict[str, Any]:
    """Retain only branch identity evidence from an already-read conversation."""
    expected = str(receipt.get(
        "request_parent_message_id", receipt.get("parent_message_id"),
    ) or "").strip()
    submission = str(receipt.get("_submission_parent_message_id") or "").strip()
    return {
        "phase": "conversation_detail", "category": "other",
        "http_status": None, "retry_after_seconds": None, "candidate_ref": None,
        "observed_parent_ref": hashlib.sha256(observed_parent.encode()).hexdigest()[:16]
            if observed_parent else None,
        "expected_parent_present": bool(expected and expected in mapping),
        "submission_parent_present": bool(submission and submission in mapping),
    }


def _completed_tool_call_output(mapping, children, node_id, message):
    """Pair a stale assistant call with its exact completed tool output."""
    author = message.get("author")
    role = author.get("role") if isinstance(author, dict) else None
    content = message.get("content")
    if not (role == "assistant" and isinstance(content, dict)
                and content.get("content_type") == "code" and isinstance(content.get("text"), str)
                and message.get("status") == "in_progress" and message.get("end_turn") is not True
                and message.get("channel") in (None, "analysis")
                and isinstance(message.get("recipient"), str) and message["recipient"].strip()
                and message["recipient"].strip() != "all"):
        return False
    following = children.get(node_id, [])
    tool_node = mapping.get(following[0]) if len(following) == 1 else None
    tool = tool_node.get("message") if isinstance(tool_node, dict) else None
    # The persisted view can place one assistant thought snapshot
    # between a call and its output. It is transparent only on the
    # same unique chain; another call, branch or terminal is not.
    if (isinstance(tool, dict) and tool.get("id") == following[0]
            and isinstance(tool.get("author"), dict)
            and tool["author"].get("role") == "assistant"
            and isinstance(tool.get("content"), dict)
            and tool["content"].get("content_type") == "thoughts"
            and tool.get("status") in {"in_progress", "finished_successfully"}
            and tool.get("end_turn") is not True
            and tool.get("channel") in (None, "analysis")
            and tool.get("recipient") in (None, "all")):
        following = children.get(following[0], [])
        tool_node = mapping.get(following[0]) if len(following) == 1 else None
        tool = tool_node.get("message") if isinstance(tool_node, dict) else None
    # Some completed tool calls retain an active assistant code node.
    # Require its exact, completed tool output before considering the
    # later nonempty final. This exception never establishes empty
    # reply evidence or permits another generation attempt.
    return bool(
        isinstance(tool, dict) and tool.get("id") == following[0]
        and isinstance(tool.get("author"), dict)
        and tool["author"].get("role") == "tool"
        and tool["author"].get("name") == message["recipient"]
        and tool.get("status") == "finished_successfully"
        and isinstance(tool.get("content"), dict)
        and tool["content"].get("content_type") == "execution_output"
        and isinstance(tool["content"].get("text"), str)
        and isinstance(tool.get("metadata"), dict)
        and tool["metadata"].get("is_complete") is True
    )


def _completed_request_turn(mapping, children, request_message_id, conversation_id, *, allow_completed_tool_call=False,
                            allow_completed_commentary=False):
    """Positive terminal evidence for the exact original branch, even without a usable answer."""
    node_id, visited = request_message_id, {request_message_id}
    while True:
        successors = children.get(node_id, [])
        if len(successors) != 1:
            return None
        node_id = successors[0]
        if node_id in visited:
            return None
        visited.add(node_id)
        node = mapping.get(node_id)
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict) or message.get("id") != node_id:
            return None
        author = message.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        content = message.get("content")
        # A completed final can follow a stale in_progress reasoning snapshot.
        # Only known assistant ancestors qualify; active tools and the final
        # itself still cannot prove that this exact turn ended.
        stale_reasoning = (role == "assistant" and isinstance(content, dict)
                           and content.get("content_type") in {"thoughts", "reasoning_recap"}
                           and message.get("status") == "in_progress"
                           and message.get("end_turn") is not True)
        stale_tool_call = (allow_completed_tool_call
                           and _completed_tool_call_output(mapping, children, node_id, message))
        if (role not in {"assistant", "tool"}
                or message.get("status") != "finished_successfully" and not (stale_reasoning or stale_tool_call)):
            return None
        if role == "assistant" and message.get("end_turn") is True:
            completed_commentary = (allow_completed_commentary and message.get("channel") == "commentary"
                and isinstance(content, dict) and content.get("content_type") == "text"
                and isinstance(content.get("parts"), list) and all(isinstance(p, str) for p in content["parts"])
                and any(p.strip() for p in content["parts"]))
            if explicit_final_channel(message) is False and not completed_commentary:
                return None
            for successor in children.get(node_id, []):
                following = mapping.get(successor, {}).get("message")
                if (not isinstance(following, dict) or following.get("id") != successor
                        or not isinstance(following.get("author"), dict)
                        or following["author"].get("role") != "user"):
                    return None
            return {"conversation_id": conversation_id, "request_message_id": request_message_id,
                    "final_message_id": node_id, "observed_at": time.time()}


def _completed_external_successor(mapping, children, request_message_id, current_node, conversation_id,
                                  *, with_evidence=False):
    """A later user turn completed on the same unambiguous current chain.

    This is diagnostic evidence only: it neither ends the original turn nor
    makes the later answer an answer to the original request.
    """
    if not isinstance(current_node, str):
        return False
    node_id, seen, later_user = current_node, set(), None
    later_users, active_tool = [], False
    while node_id != request_message_id:
        if not node_id or node_id in seen or len(seen) >= 128:
            return False
        seen.add(node_id)
        node = mapping.get(node_id)
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict) or message.get("id") != node_id:
            return False
        author = message.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        if role not in {"user", "assistant", "tool"}:
            return False
        if role == "user" and later_user is None:
            later_user = node_id
        if role == "user":
            later_users.append(node_id)
        if role == "tool" and message.get("status") != "finished_successfully":
            active_tool = True
        if (role == "assistant" and message.get("status") != "finished_successfully"
                and message.get("recipient") not in (None, "all")
                and not _completed_tool_call_output(mapping, children, node_id, message)):
            active_tool = True
        parent = node.get("parent")
        if not isinstance(parent, str) or children.get(parent) != [node_id]:
            return False
        node_id = parent
    if not later_user:
        return False
    ended = _completed_request_turn(mapping, children, later_user, conversation_id,
                                    allow_completed_tool_call=True)
    completed = bool(ended and ended["final_message_id"] == current_node)
    if not with_evidence:
        return completed
    # This proves which later turn was observed, not that the old turn ended.
    # Lifecycle may only use it after matching an owned, frozen successor.
    if not completed or active_tool or children.get(current_node):
        return None
    turns = []
    for index, user_id in enumerate(reversed(later_users)):
        turn = _completed_request_turn(mapping, children, user_id, conversation_id,
                                       allow_completed_tool_call=True)
        if not turn:
            return None
        content = mapping[turn["final_message_id"]]["message"].get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        text_result = (isinstance(content, dict) and content.get("content_type") == "text"
                       and isinstance(parts, list) and all(isinstance(part, str) for part in parts)
                       and bool("".join(parts).strip()))
        # The first later turn is the compact text child.  A later image turn
        # may end with an intentionally empty assistant final, but only after
        # this exact helper has verified its completed tool-result lineage.
        image_result = (index > 0 and _completed_image_result(
            mapping, children, user_id, conversation_id,
        ))
        if not text_result and not image_result:
            return None
        if image_result and image_result["final_message_id"] != turn["final_message_id"]:
            return None
        turns.append(turn)
    if any(mapping.get(turns[index + 1]["request_message_id"], {}).get("parent")
           != turns[index]["final_message_id"] for index in range(len(turns) - 1)):
        return None
    evidence = {"conversation_id": conversation_id, "request_message_id": request_message_id,
                "successor_request_message_id": turns[0]["request_message_id"],
                "successor_request_parent_message_id": mapping[turns[0]["request_message_id"]]["parent"],
                "successor_final_message_id": turns[0]["final_message_id"],
                "observed_at": ended["observed_at"]}
    if len(turns) > 1:
        evidence["tail_steps"] = [{"request_message_id": turn["request_message_id"],
                                   "final_message_id": turn["final_message_id"]}
                                  for turn in turns[1:]]
    return evidence


def _empty_reply_evidence(mapping, children, request_message_id, conversation_id, current_node):
    """Observe an empty original final and a safe current cursor, not remote cancellation.

    Some completed HTTP responses leave an empty final marked in_progress. The
    task service separately requires durable local response-end evidence before
    allowing the user's one same-conversation retry of this observation.
    """
    node_id, seen = request_message_id, {request_message_id}
    while len(seen) <= 128:
        successors = children.get(node_id, [])
        if len(successors) != 1:
            return None
        node_id = successors[0]
        if node_id in seen:
            return None
        seen.add(node_id)
        node = mapping.get(node_id)
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict) or message.get("id") != node_id:
            return None
        author = message.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        if role not in {"assistant", "tool"}:
            return None
        following = children.get(node_id, [])
        final = (role == "assistant" and explicit_final_channel(message) is not False
                 and (not following or all(
                     isinstance(mapping.get(child), dict)
                     and isinstance(mapping[child].get("message"), dict)
                     and mapping[child]["message"].get("id") == child
                     and isinstance(mapping[child]["message"].get("author"), dict)
                     and mapping[child]["message"]["author"].get("role") == "user"
                     for child in following)))
        content = message.get("content")
        if final:
            parts = content.get("parts") if isinstance(content, dict) else None
            if (not isinstance(content, dict) or content.get("content_type") != "text"
                    or not isinstance(parts, list) or not all(isinstance(p, str) for p in parts)
                    or "".join(parts).strip()):
                return None
            if not isinstance(current_node, str):
                return None
            if current_node != node_id and not _completed_external_successor(
                    mapping, children, node_id, current_node, conversation_id):
                return None
            return {"conversation_id": conversation_id, "request_message_id": request_message_id,
                    "final_message_id": node_id, "retry_parent_message_id": current_node,
                    "observed_at": time.time()}
        # Reasoning snapshots can retain in_progress even after a later final
        # exists. Only known assistant reasoning envelopes get that allowance;
        # tools/code must still be complete. The caller also proves local close.
        stale_reasoning = (role == "assistant" and isinstance(content, dict)
                           and content.get("content_type") in {"thoughts", "reasoning_recap"}
                           and message.get("status") == "in_progress")
        if (message.get("status") != "finished_successfully" and not stale_reasoning or not isinstance(content, dict)
                or content.get("content_type") not in OBSERVED_CONTENT_TYPES
                or role == "tool" and content.get("content_type") != "execution_output"):
            return None
    return None


def is_recovery_image_pointer(value: object) -> bool:
    # Retain an upstream reference, never a download URL or tool arguments.
    return isinstance(value, str) and bool(re.fullmatch(
        r"(?:file-service|sediment)://[A-Za-z0-9_-]{1,200}", value,
    ))


def finished_image_tool_leaf_stream(receipt: object) -> bool:
    """The exact original text send ended cleanly after an upstream image result."""
    if not isinstance(receipt, dict) or receipt.get("_submission_started") is not True \
            or receipt.get("_executing"):
        return False
    timeline = receipt.get("_execution_timeline")
    if not isinstance(timeline, list):
        return False
    stages = [event.get("stage") if isinstance(event, dict) else None for event in timeline]
    names = ("send_call_started", "response_headers_received", "first_output",
             "stream_finished", "task_finished")
    try:
        positions = [max(i for i, stage in enumerate(stages) if stage == name) for name in names]
    except ValueError:
        return False
    # A retry can append another send to the original timeline. An earlier
    # clean stream must not certify that later send's unfinished result.
    if positions != sorted(positions) or positions[-1] != len(timeline) - 1:
        return False
    stream, task = timeline[positions[3]], timeline[positions[4]]
    return (stream.get("stream_end") == "done"
            and stream.get("sse_error_event") is False and stream.get("sse_parse_errors") == 0
            and task.get("task_status") in {"unknown", "failed"})


def _completed_image_result(mapping, children, request_message_id, conversation_id, *,
                            current_node=None, receipt=None):
    """Require one completed lineage through an image to a final or finished tool leaf.

    A generic empty answer, a tool invocation, a sibling result, or an input
    attachment is not proof of this outcome. Later user turns are not ours.
    """
    node_id = request_message_id
    visited = {node_id}
    artifacts = []
    while True:
        successors = children.get(node_id, [])
        if len(successors) != 1:
            return None
        node_id = successors[0]
        if node_id in visited:
            return None
        visited.add(node_id)
        node = mapping.get(node_id)
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict) or message.get("id") != node_id:
            return None
        author = message.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        if role not in {"assistant", "tool"} or message.get("status") != "finished_successfully":
            return None
        content = message.get("content")
        if not isinstance(content, dict):
            return None
        parts = content.get("parts")
        if role == "tool" and content.get("content_type") == "multimodal_text" and isinstance(parts, list):
            for part in parts:
                if (isinstance(part, dict) and part.get("content_type") == "image_asset_pointer"
                        and is_recovery_image_pointer(part.get("asset_pointer"))):
                    artifact = {"tool_message_id": node_id, "asset_pointer": part["asset_pointer"]}
                    if artifact not in artifacts:
                        artifacts.append(artifact)
            # Some native image turns end at the image tool itself: there is
            # no assistant empty-final node. The tool leaf is a completed
            # non-text result only when the exact original request's stream
            # already recorded both terminal events and this tool is the
            # conversation's current, unbranched node. A merely visible image
            # or a local read timeout never supplies this proof.
            prior = mapping.get(node.get("parent"))
            prior_message = prior.get("message") if isinstance(prior, dict) else None
            prior_content = prior_message.get("content") if isinstance(prior_message, dict) else None
            if (current_node == node_id and not children.get(node_id)
                    and finished_image_tool_leaf_stream(receipt)
                    and isinstance(prior_message, dict)
                    and prior_message.get("id") == node.get("parent")
                    and prior.get("parent") == request_message_id
                    and isinstance(prior_message.get("author"), dict)
                    and prior_message["author"].get("role") == "assistant"
                    and prior_message.get("status") == "finished_successfully"
                    and prior_message.get("end_turn") is False
                    and isinstance(prior_content, dict)
                    and prior_content.get("content_type") == "code"
                    and len(artifacts) == len(parts) and artifacts):
                return {
                    "conversation_id": conversation_id,
                    "request_message_id": request_message_id,
                    "final_message_id": node_id,
                    "artifacts": artifacts,
                    "terminal_mode": "finished_image_tool_leaf",
                }
        if role == "assistant" and message.get("end_turn") is True:
            if (explicit_final_channel(message) is not True or content.get("content_type") != "text"
                    or not isinstance(parts, list) or not all(isinstance(part, str) for part in parts)
                    or "".join(parts).strip() or not artifacts):
                return None
            # Nothing in the original result may still branch or continue
            # after this final. Subsequent user turns remain separate.
            for successor in children.get(node_id, []):
                following = mapping.get(successor, {}).get("message")
                if (not isinstance(following, dict) or following.get("id") != successor
                        or not isinstance(following.get("author"), dict)
                        or following["author"].get("role") != "user"):
                    return None
            return {
                "conversation_id": conversation_id,
                "request_message_id": request_message_id,
                "final_message_id": node_id,
                "artifacts": artifacts,
            }


RECOVERY_CONVERSATION_SCAN_FIELD = "_recovery_conversation_scan"
RECOVERY_CONVERSATION_COVERAGE_VERSION_FIELD = "_recovery_conversation_coverage_version"
_TEXT_FAILURE_PHASES = frozenset({"stream_open", "stream_event", "result_check", "cursor_read", "runner", "image_input_validation"})
_TEXT_FAILURE_CATEGORIES = frozenset({
    "http", "timeout", "transport", "parse", "empty_result", "provider_error", "other", "invalid_image_input",
})
_TEXT_HTTP_REQUEST_STAGES = {
    "bootstrap": "bootstrap",
    "chat_requirements_prepare": "chat_requirements_prepare",
    "chat_requirements_finalize": "chat_requirements_finalize",
    "/backend-api/conversation": "conversation",
    "/backend-anon/conversation": "conversation",
}
_TEXT_HTTP_REQUEST_STAGE_VALUES = frozenset({*_TEXT_HTTP_REQUEST_STAGES.values(), "unknown"})
_TEXT_HTTP_ERROR_FORMS = frozenset({
    "error", "error_text", "detail_error", "detail_error_text", "detail",
    "detail_text", "validation", "message_text", "object", "list", "text",
    "empty", "opaque",
})
_TEXT_422_FIELDS = frozenset({
    "action", "messages", "model", "parent_message_id", "conversation_id",
    "conversation_mode", "thinking_effort", "history_and_training_disabled",
    "force_use_sse", "supported_encodings", "system_hints", "timezone",
    "websocket_request_id",
})


class NoFinalGuardPhase(str, Enum):
    INITIAL_NO_FINAL_TAIL = "initial_no_final_tail"
    PRE_SEND_NO_FINAL_TAIL = "pre_send_no_final_tail"
    CONTEXT_CHANGED = "context_changed"


class NoFinalGuardReason(str, Enum):
    ARCHIVED = "archived"
    CONVERSATION = "conversation"
    MAPPING = "mapping"
    MISSING_USER = "missing_user"
    PARENT = "parent"
    NODE_STATUS = "node_status"
    BRANCH = "branch"
    ROLE = "role"
    TOOL = "tool"
    CURRENT_NODE = "current_node"


_NO_FINAL_GUARD_PHASES = frozenset(item.value for item in NoFinalGuardPhase)
_NO_FINAL_GUARD_REASONS = frozenset(item.value for item in NoFinalGuardReason)
_NO_FINAL_GUARD_MESSAGES = {
    NoFinalGuardReason.ARCHIVED.value: "Conversation archive state does not permit continuation",
    NoFinalGuardReason.CONVERSATION.value: "Conversation identity could not be verified",
    NoFinalGuardReason.MAPPING.value: "Conversation mapping is unavailable",
    NoFinalGuardReason.MISSING_USER.value: "Original user node is unavailable",
    NoFinalGuardReason.PARENT.value: "Original parent changed",
    NoFinalGuardReason.NODE_STATUS.value: "Conversation node is not complete",
    NoFinalGuardReason.BRANCH.value: "Conversation branch changed",
    NoFinalGuardReason.ROLE.value: "Conversation role chain changed",
    NoFinalGuardReason.TOOL.value: "Conversation tool chain changed",
    NoFinalGuardReason.CURRENT_NODE.value: "Conversation cursor changed",
}


def safe_no_final_guard_diagnostic(value):
    """Accept only a fixed, content-free no-final guard diagnostic."""
    if (not isinstance(value, dict) or set(value) != {"phase", "reason"}
            or not isinstance(value.get("phase"), str) or not isinstance(value.get("reason"), str)
            or value["phase"] not in _NO_FINAL_GUARD_PHASES
            or value["reason"] not in _NO_FINAL_GUARD_REASONS
            or (value["phase"] == NoFinalGuardPhase.CONTEXT_CHANGED.value
                and value["reason"] != NoFinalGuardReason.CURRENT_NODE.value)):
        return None
    return {"phase": value["phase"], "reason": value["reason"]}


def public_no_final_guard_diagnostic(value, error_code, status):
    """Project one validated private guard diagnostic without upstream data."""
    diagnostic = safe_no_final_guard_diagnostic(value)
    if (diagnostic is None or status != "failed"
            or error_code != "CHAT_SUPERSEDE_CURSOR_CHANGED"):
        return None
    return {"code": error_code, **diagnostic, "message": _NO_FINAL_GUARD_MESSAGES[diagnostic["reason"]]}


def safe_public_no_final_guard_diagnostic(value, error_code, status):
    """Revalidate the public form instead of trusting a persisted projection."""
    if not isinstance(value, dict) or set(value) != {"code", "phase", "reason", "message"}:
        return None
    expected = public_no_final_guard_diagnostic(
        {"phase": value.get("phase"), "reason": value.get("reason")}, error_code, status,
    )
    return expected if expected is not None and value == expected else None


def _text_422_field(value: object) -> str:
    if not isinstance(value, str) or len(value) > 96:
        return ""
    top_level = value.split(".", 1)[0].split("[", 1)[0]
    return top_level if top_level in _TEXT_422_FIELDS else ""


def _explicit_http_error_detail(body: object) -> dict[str, str]:
    """Extract only named HTTP error envelopes, never an arbitrary body tree."""
    if isinstance(body, str):
        return safe_upstream_error({"message": body})
    if not isinstance(body, dict):
        return {}
    error = body.get("error")
    if isinstance(error, dict):
        return safe_upstream_error(error)
    if isinstance(error, str):
        return safe_upstream_error({"message": error})
    detail = body.get("detail")
    if isinstance(detail, dict):
        nested = detail.get("error")
        if isinstance(nested, dict):
            return safe_upstream_error(nested)
        if isinstance(nested, str):
            return safe_upstream_error({"message": nested})
        return safe_upstream_error(detail)
    if isinstance(detail, str):
        return safe_upstream_error({"message": detail})
    if any(key in body for key in ("code", "type", "message")):
        return safe_upstream_error(body)
    return {}


def _text_http_diagnostic(exc: UpstreamHTTPError) -> dict[str, object]:
    """Keep safe error details and shape; only 422 may name a validated field."""
    body = exc.body
    candidates: list[object] = []
    form = "opaque"
    if isinstance(body, dict):
        form = "object"
        candidates.append(body.get("param"))
        error = body.get("error")
        detail = body.get("detail")
        if isinstance(error, dict):
            form = "error"
            candidates.append(error.get("param"))
        elif isinstance(detail, dict):
            nested = detail.get("error")
            form = (
                "detail_error" if isinstance(nested, dict)
                else "detail_error_text" if isinstance(nested, str) else "detail"
            )
            candidates.append(detail.get("param"))
            if isinstance(nested, dict):
                candidates.append(nested.get("param"))
        elif isinstance(detail, list):
            form = "validation"
            for item in detail[:20]:
                if not isinstance(item, dict):
                    continue
                location = item.get("loc")
                if isinstance(location, list) and len(location) >= 2 and location[0] == "body":
                    candidates.append(location[1])
        elif isinstance(detail, str):
            form = "detail_text"
        elif isinstance(error, str):
            form = "error_text"
        elif isinstance(body.get("message"), str):
            form = "message_text"
    elif isinstance(body, list):
        form = "list"
    elif isinstance(body, str):
        form = "text" if body else "empty"
    elif body is None:
        form = "empty"
    fields = {_text_422_field(value) for value in candidates} - {""} if exc.status_code == 422 else set()
    diagnostic: dict[str, object] = {
        "original_upstream_error_form": form,
        **({"original_upstream_rejected_field": next(iter(fields))} if len(fields) == 1 else {}),
    }
    detail = _explicit_http_error_detail(body)
    if detail:
        diagnostic["original_upstream_error"] = detail
    response_ids = safe_upstream_response_ids(exc.response_ids)
    if response_ids:
        diagnostic["original_upstream_response_ids"] = response_ids
    return diagnostic


def is_model_not_found_rejection(receipt: object) -> bool:
    """Recognize only the provider's structured pre-stream model rejection."""
    if not isinstance(receipt, dict):
        return False
    return bool(
        receipt.get("_route", "chat") == "chat"
        and receipt.get("_operation", "text") == "text"
        and not receipt.get("_forward_protocol")
        and receipt.get("original_failure_phase") == "stream_open"
        and receipt.get("original_exception_category") == "http"
        and receipt.get("original_upstream_request_stage") == "conversation"
        and type(receipt.get("original_http_status")) is int
        and receipt.get("original_http_status") == 404
        and receipt.get("original_upstream_error_form") == "detail_text"
        and safe_upstream_error(receipt.get("original_upstream_error")) == {"message": "Model not found"}
    )


def _is_model_not_found_http_rejection(body: dict, failure_phase: str, exc: UpstreamHTTPError) -> tuple[bool, dict[str, object]]:
    diagnostic = _text_http_diagnostic(exc)
    if body.get("_forward") or body.get("_editable") or body.get("_forward_protocol"):
        return False, diagnostic
    receipt = {
        "_route": body.get("_route", "chat"),
        "_operation": body.get("_operation", "text"),
        "_forward_protocol": body.get("_forward_protocol"),
        "original_failure_phase": failure_phase,
        "original_exception_category": "http",
        "original_upstream_request_stage": _TEXT_HTTP_REQUEST_STAGES.get(exc.context, "unknown"),
        "original_http_status": exc.status_code,
        **diagnostic,
    }
    return is_model_not_found_rejection(receipt), diagnostic


def _text_failure_category(exc: Exception) -> str:
    if isinstance(exc, UpstreamHTTPError):
        return "http"
    name = type(exc).__name__
    if isinstance(exc, TimeoutError) or name in {"Timeout", "ReadTimeout", "ConnectTimeout"}:
        return "timeout"
    if isinstance(exc, ConnectionError) or name in {"ProxyError", "DNSError", "ConnectionError", "SSLError"}:
        return "transport"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "parse"
    return "other"


def _log_bound_text_failure(exc, phase, *, request_ref=None, retry_step=None, elapsed_secs=None):
    """Log the actual failure before wrapping it, without messages or DB reads."""
    try:
        allowed_types = {
            "OperationalError", "DatabaseError", "IntegrityError", "ProgrammingError",
            "AdmissionLost", "AccountRequestDeadlineExceeded", "AccountReadRetryBudgetInsufficient",
            "TimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout", "ConnectionError",
            "ProxyError", "DNSError", "SSLError", "RequestException", "UpstreamHTTPError",
            "ValueError", "TypeError", "KeyError", "AttributeError", "RuntimeError", "OSError",
            "NameError", "UnboundLocalError", "IndexError", "AssertionError",
            "PermissionError", "FileNotFoundError", "IsADirectoryError", "NotADirectoryError",
            "InvalidAccessTokenError", "InvalidImageInputError", "UnidentifiedImageError",
            "StreamHardTimeoutError", "ConversationArchiveCursorMismatch",
            "CurlError", "ImpersonateError", "HTTPError", "IncompleteRead", "SessionClosed",
            "CertificateVerifyError", "InvalidURL", "InvalidHeader", "InvalidSchema", "MissingSchema",
            "ChunkedEncodingError", "ContentDecodingError", "JSONDecodeError", "RetryError",
        }

        def safe(error):
            name = type(error).__name__
            result = {"error_type": name if name in allowed_types else "UnhandledError"}
            result.update(sqlite_diagnostics(error))
            # Keep only a fixed repository file label and line, never frame
            # locals, exception messages, arbitrary filenames or source text.
            source_root = __file__.rsplit("/services/", 1)[0]
            allowed_files = {
                source_root + "/" + relative: relative for relative in (
                    "services/conversation_binding_service.py", "services/openai_backend_api.py",
                    "services/protocol/conversation.py", "services/pool_admission.py",
                    "services/account_service.py", "services/account_request_pacing.py",
                    "services/request_context.py", "services/task_store.py", "services/config.py",
                    "utils/helper.py",
                )
            }
            trace, depth = error.__traceback__, 0
            while trace is not None and depth < 32:
                relative = allowed_files.get(trace.tb_frame.f_code.co_filename)
                if relative is not None:
                    result["source_file"] = relative
                    result["source_line"] = trace.tb_lineno
                trace, depth = trace.tb_next, depth + 1
            return result

        context = current_request.get()
        owner, request_id = getattr(context, "owner", None), getattr(context, "request_id", None)
        entry = {"event": "bound_text_failure", "at": time.time(),
                 "phase": phase if phase in _TEXT_FAILURE_PHASES else "unknown", **safe(exc)}
        if isinstance(owner, str) and isinstance(request_id, str):
            entry["request_ref"] = hashlib.sha256((owner + ":" + request_id).encode()).hexdigest()[:24]
        if isinstance(request_ref, str) and re.fullmatch(r"[0-9a-f]{24}", request_ref):
            entry["request_ref"] = request_ref
        if retry_step in {"token", "conversation_lock", "backend", "conversation_read", "chain_proof", "close"}:
            entry["retry_step"] = retry_step
            if isinstance(exc, UpstreamHTTPError) and type(exc.status_code) is int and 100 <= exc.status_code <= 599:
                entry["http_status"] = exc.status_code
        if type(elapsed_secs) in (int, float) and math.isfinite(elapsed_secs) and elapsed_secs >= 0:
            entry["elapsed_secs"] = round(elapsed_secs, 6)
        causes, seen = [], {id(exc)}
        cause = exc.__cause__ or exc.__context__
        while cause is not None and id(cause) not in seen and len(causes) < 2:
            seen.add(id(cause))
            causes.append(safe(cause))
            cause = cause.__cause__ or cause.__context__
        if causes:
            entry["causes"] = causes
        logger.warning(entry)
    except Exception:
        # Diagnostics cannot mask the original failure or alter send authority.
        pass


# Only typed, bounded evidence is persisted. Exception text, response bodies,
# URLs, tokens and conversation titles must never enter a recovery diagnostic.
_READ_PHASES = frozenset({
    "conversation_list", "conversation_anchor", "conversation_detail", "matched_conversation",
    "read_image_request", "resolve_image_download", "download_image", "save_image_result",
})
_READ_CATEGORIES = frozenset({"http", "timeout", "transport", "parse", "other"})
_READ_CODES = frozenset({"RECOVERY_READ_FAILED", "CONVERSATION_BINDING_CONTRACT_INVALID",
                         "CONVERSATION_BINDING_MISMATCH"})


def safe_recovery_read_error(value):
    required = {"phase", "category", "http_status", "retry_after_seconds", "candidate_ref"}
    diagnostic = {"read_stage", "local_wait_secs", "transport_elapsed_secs", "elapsed_secs"}
    parent_evidence = {
        "observed_parent_ref", "expected_parent_present", "submission_parent_present",
    }
    if (not isinstance(value, dict) or not required <= set(value)
            or set(value) - required - diagnostic - parent_evidence):
        return None
    status, delay = value["http_status"], value["retry_after_seconds"]
    ref = value["candidate_ref"]
    if (not isinstance(value["phase"], str) or value["phase"] not in _READ_PHASES
            or not isinstance(value["category"], str) or value["category"] not in _READ_CATEGORIES
            or status is not None and (type(status) is not int or not 100 <= status <= 599)
            or delay is not None and (type(delay) is not int or not 0 <= delay <= 2147483647)
            or ref is not None and (not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{16}", ref))):
        return None
    if set(value) & parent_evidence:
        if set(value) != required | parent_evidence:
            return None
        observed = value["observed_parent_ref"]
        if (value["phase"] != "conversation_detail" or value["category"] != "other"
                or status is not None or delay is not None or ref is not None
                or observed is not None and (not isinstance(observed, str)
                                             or not re.fullmatch(r"[0-9a-f]{16}", observed))
                or type(value["expected_parent_present"]) is not bool
                or type(value["submission_parent_present"]) is not bool):
            return None
    else:
        if "read_stage" in value and (not isinstance(value["read_stage"], str)
                or value["read_stage"] not in {"before_account_request", "before_http",
                                               "account_wait", "transport_started"}):
            return None
        for key in diagnostic - {"read_stage"}:
            number = value.get(key)
            if key in value and number is not None and (
                    type(number) not in (int, float) or not math.isfinite(number)
                    or number < 0 or number > 3600):
                return None
    return dict(value)


def safe_scan_failures(value, uninspected_ids):
    if not isinstance(value, dict) or len(value) > 100 or set(value) - set(uninspected_ids):
        return None
    result = {}
    for candidate, row in value.items():
        if not isinstance(row, dict) or set(row) != {"code", "error", "attempts", "next_at"}:
            return None
        error = safe_recovery_read_error(row["error"])
        if (not isinstance(row["code"], str) or row["code"] not in _READ_CODES or error is None
                or error["phase"] != "conversation_detail"
                or error["candidate_ref"] != hashlib.sha256(candidate.encode()).hexdigest()[:16]
                or type(row["attempts"]) is not int or not 1 <= row["attempts"] <= 2147483647
                or type(row["next_at"]) not in {int, float}
                or not math.isfinite(row["next_at"]) or row["next_at"] < 0):
            return None
        result[candidate] = {**row, "error": error}
    return result


class ConversationBindingError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "CONVERSATION_BINDING_UNAVAILABLE",
        provider_binding_id: str = "",
        provider_account_identity: str = "",
        conversation_id: str = "",
        parent_message_id: str = "",
        recovery_reason: str = "",
        recovery_observation: dict[str, Any] | None = None,
        recovery_scan: dict[str, Any] | None = None,
        recovery_coverage_version: int | None = None,
        recovery_read_error: dict[str, Any] | None = None,
        original_failure_phase: str = "",
        original_http_status: int | None = None,
        original_exception_category: str = "",
        original_upstream_request_stage: str = "",
        original_upstream_error_form: str = "",
        original_upstream_rejected_field: str = "",
        original_upstream_error: dict[str, str] | None = None,
        original_upstream_response_ids: dict[str, str] | None = None,
        no_final_guard: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.provider_binding_id = provider_binding_id
        self.provider_account_identity = provider_account_identity
        self.conversation_id = conversation_id
        self.parent_message_id = parent_message_id
        self.recovery_reason = recovery_reason
        # This remains private until TextTaskService validates it again against
        # the durable request identity.  Only complete_text marks its own exact
        # branch-read observation as eligible for that path below.
        self.recovery_observation = recovery_observation
        self.recovery_scan = recovery_scan
        self.recovery_read_error = safe_recovery_read_error(recovery_read_error)
        self.recovery_coverage_version = recovery_coverage_version
        self.original_failure_phase = (
            original_failure_phase if original_failure_phase in _TEXT_FAILURE_PHASES else ""
        )
        self.original_http_status = (
            original_http_status
            if type(original_http_status) is int and 100 <= original_http_status <= 599 else None
        )
        self.original_exception_category = (
            original_exception_category if original_exception_category in _TEXT_FAILURE_CATEGORIES else ""
        )
        self.original_upstream_request_stage = (
            original_upstream_request_stage
            if self.original_http_status is not None
            and original_upstream_request_stage in _TEXT_HTTP_REQUEST_STAGE_VALUES else ""
        )
        is_stream_open_http = (
            self.original_failure_phase == "stream_open"
            and self.original_exception_category == "http"
            and self.original_http_status is not None
        )
        self.original_upstream_error_form = (
            original_upstream_error_form
            if is_stream_open_http and original_upstream_error_form in _TEXT_HTTP_ERROR_FORMS else ""
        )
        self.original_upstream_rejected_field = (
            original_upstream_rejected_field
            if is_stream_open_http and self.original_http_status == 422
            and original_upstream_rejected_field in _TEXT_422_FIELDS else ""
        )
        self.original_upstream_error = (
            safe_upstream_error(original_upstream_error)
            if is_stream_open_http else {}
        )
        self.original_upstream_response_ids = (
            safe_upstream_response_ids(original_upstream_response_ids)
            if is_stream_open_http else {}
        )
        self.no_final_guard = safe_no_final_guard_diagnostic(no_final_guard)


class ManualTextFollowupReadDeferred(ConversationBindingError):
    """The explicit manual source read consumed only local pacing/budget time."""

    def __init__(self, request_id: str, next_poll_at: int, retry_after_seconds: int):
        super().__init__("manual conversation read is locally deferred",
                         code="CHAT_MANUAL_RECOVERY_READ_DEFERRED")
        self.request_id = request_id
        self.next_poll_at = next_poll_at
        self.retry_after_seconds = retry_after_seconds


class ConversationBindingService:
    RECOVERY_RECENT_CONVERSATION_LIMIT = 20
    RECOVERY_MAX_CONVERSATION_IDS = 100
    RECOVERY_SCAN_TIMEOUT_SECONDS = 20.0
    RECOVERY_LIST_TIMEOUT_SECONDS = 10.0
    RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS = 5.0
    # A known original conversation is one read, but its account FIFO wait is
    # still part of recovery.  Bound it so a pre-send pacing wait cannot keep
    # renewing the durable recovery lease forever.
    RECOVERY_EXACT_READ_TIMEOUT_SECONDS = 60.0
    RECOVERY_DISPATCH_CLOCK_SKEW_SECONDS = 30.0
    RECOVERY_COVERAGE_VERSION = 1

    @staticmethod
    def _stream_terminal_cursor(backend: OpenAIBackendAPI, body: dict[str, Any],
                                conversation_id: str, content: str, *,
                                allow_product_work: bool = False) -> dict[str, str] | None:
        """Reuse only this stack's fully verified visible terminal cursor.

        Public and sequential flows retain their existing exact document read.
        ProductWork may opt in only after its own fresh pre-send document check:
        its request user, parent cursor and bound conversation were all checked
        before this exact POST.  In either case the protocol assembler and
        handoff certificate must agree byte-for-byte after sanitization.
        """
        if (body.get("_public_session_ref") or body.get("_supersedes_request_message_id")
                or (body.get("product_work") is not None and not allow_product_work)):
            return None
        cursor = getattr(backend, "text_stream_terminal", None)
        if not isinstance(cursor, dict):
            return None
        expected_original = str(getattr(backend, "text_request_message_id", "") or "").strip()
        body_original = str(body.get("_request_message_id") or "").strip()
        candidate_conversation = cursor.get("conversation_id")
        candidate_message = cursor.get("message_id")
        candidate_text = cursor.get("text")
        candidate_original = cursor.get("original_message_id")
        if (not expected_original or body_original and body_original != expected_original
                or candidate_original != expected_original
                or candidate_conversation != conversation_id
                or not isinstance(candidate_message, str) or not candidate_message.strip()
                or not isinstance(candidate_text, str)):
            return None
        if sanitize_output_text(candidate_text).strip() != content:
            return None
        return {"conversation_id": candidate_conversation, "message_id": candidate_message}

    @staticmethod
    def _product_work_stream_terminal_result(
        backend: OpenAIBackendAPI,
        body: dict[str, Any],
        *,
        binding_id: str,
        account_identity: str,
        client_conversation_id: str,
        conversation_id: str,
        content: str,
    ) -> dict[str, Any] | None:
        """Project a certified ProductWork stream final into exact-read shape.

        ``complete_text`` has already fresh-read and checked the submitted
        ProductWork parent immediately before the POST.  The certificate is
        still narrow: it must bind that POST's original user and conversation
        to one nonempty final assistant text node on the same unambiguous
        branch.  Later sends and archive keep their independent fresh guards.
        """
        if (body.get("product_work") is None or body.get("_public_session_ref")
                or body.get("_supersedes_request_message_id")):
            return None
        cursor = ConversationBindingService._stream_terminal_cursor(
            backend, body, conversation_id, content, allow_product_work=True,
        )
        if cursor is None:
            return None
        original_message_id = str(getattr(backend, "text_request_message_id", "") or "").strip()
        request_parent_message_id = str(
            getattr(backend, "text_request_parent_message_id", "") or ""
        ).strip()
        # A terminal cursor alone proves neither the submitted user node nor
        # its unique finished path.  The backend supplies a bounded, body-free
        # structural trace from this same stream; rebuild the existing
        # positive turn proof rather than treating a current-looking final as
        # sufficient ProductWork authority.
        branch = getattr(backend, "text_stream_branch", None)
        if (not original_message_id or not request_parent_message_id
                or not sanitize_output_text(content).strip()
                or not isinstance(branch, dict)):
            return None
        original_node = branch.get(original_message_id)
        original_message = original_node.get("message") if isinstance(original_node, dict) else None
        original_author = original_message.get("author") if isinstance(original_message, dict) else None
        observed_parent = str(original_node.get("parent") or "") if isinstance(original_node, dict) else ""
        if (not isinstance(original_message, dict) or original_message.get("id") != original_message_id
                or not isinstance(original_author, dict) or original_author.get("role") != "user"
                or observed_parent != request_parent_message_id):
            return None
        children: dict[str, list[str]] = {}
        for node_id, node in branch.items():
            if not isinstance(node_id, str) or not isinstance(node, dict):
                return None
            message = node.get("message")
            if not isinstance(message, dict) or message.get("id") != node_id:
                return None
            parent = node.get("parent")
            if parent is not None and not isinstance(parent, str):
                return None
            if parent:
                children.setdefault(parent, []).append(node_id)
        ended = _completed_request_turn(
            branch, children, original_message_id, conversation_id,
        )
        if not ended or ended["final_message_id"] != cursor["message_id"]:
            return None
        return {
            "provider_binding_id": binding_id,
            "provider_account_identity": account_identity,
            "client_conversation_id": client_conversation_id,
            "conversation_id": conversation_id,
            "request_parent_message_id": request_parent_message_id,
            "binding_status": "bound",
            "status": "succeeded",
            "parent_message_id": cursor["message_id"],
            "content": content,
            TURN_END_EVIDENCE_FIELD: ended,
        }

    @operation_budget(ARCHIVE_OPERATION_BUDGET_SECONDS)
    def set_archived(self, body: dict[str, Any], archived: bool, *, gallery_chain=None) -> dict[str, Any]:
        binding = body["provider_binding_id"]
        if account_service.get_bound_account_identity(binding) != body["provider_account_identity"]:
            raise ConversationBindingError("provider account identity changed", code="CONVERSATION_BINDING_MISMATCH")
        token = account_service.get_bound_text_access_token(binding, model="auto")
        with bounded_lock(account_service.conversation_binding_lock(binding, body["client_conversation_id"])):
            backend = OpenAIBackendAPI(access_token=token)
            try:
                # The backend checks the original turn and current cursor before
                # PATCH, then verifies its readback. A second outer GET adds
                # account read pressure without another mutation boundary.
                validate_document = None
                manual = body.get("manual_result")
                cursor = body["parent_message_id"] if gallery_chain is None else None
                if gallery_chain is not None and archived is True:
                    # The original gallery cursor can differ from the current physical tail.
                    # Bind the archive to the verified tail and fence it again at PATCH.
                    def validate_document(document):
                        if type(document.get("is_archived")) is not bool:
                            raise ConversationArchiveCursorMismatch()
                        # Recheck the original source even after a lost archive acknowledgement.
                        if gallery_chain:
                            self._gallery_source_state(document, body)
                        else:
                            self._no_final_successor_tail(document, body, archive=True)
                    fresh = backend._get_conversation(body["conversation_id"])
                    validate_document(fresh)
                    cursor = fresh["current_node"]
                elif isinstance(manual, dict):
                    def validate_document(document):
                        observed = self._manual_followup_text_result(
                            body, document,
                            source_request_message_id=str(manual.get("source_request_message_id") or ""),
                            source_message_id=str(manual.get("source_message_id") or ""),
                            allow_archived=True,
                        )
                        if any(observed.get(key) != manual.get(key) for key in (
                                "conversation_id", "source_request_message_id", "source_message_id",
                                "parent_message_id", "content")):
                            raise ConversationArchiveCursorMismatch()
                try:
                    result = backend.set_conversation_archived(
                        body["conversation_id"], cursor, archived,
                        **({"validate_document": validate_document} if validate_document else {}),
                    )
                except ConversationArchiveCursorMismatch:
                    if body.get("_public_session_ref") or body.get("_product_work_key"):
                        raise ConversationBindingError("original product conversation changed", code="CONVERSATION_BINDING_MISMATCH") from None
                    raise
                return {**body, **result}
            finally:
                backend.close()

    def archive(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.set_archived(body, True)

    @operation_budget(lambda self: self.RECOVERY_EXACT_READ_TIMEOUT_SECONDS)
    def read_text_request(self, receipt: dict[str, Any]) -> dict[str, Any]:
        """Recover only the answer descending from this request's own user turn."""
        # Start one finite deadline for the whole exact-conversation recovery.
        # It covers account pacing before GET as well as the socket read; a
        # timeout therefore returns through TextTaskService recovery cleanup
        # instead of extending the durable lease without an HTTP attempt.
        if "_gallery_recheck" in receipt:
            return self.check_gallery_handoff(receipt, recover=True)
        deadline = current_operation_deadline.get()
        binding = receipt["provider_binding_id"]
        if account_service.get_bound_account_identity(binding) != receipt["provider_account_identity"]:
            raise ConversationBindingError(
                "provider account identity changed",
                code="CONVERSATION_BINDING_MISMATCH",
                recovery_reason=TextRecoveryReason.ACCOUNT_IDENTITY_MISMATCH.value,
            )
        try:
            token = account_service.get_bound_text_access_token(binding, model="auto")
        except RuntimeError as exc:
            # A known local disabled/invalidated bound account is not an
            # upstream branch observation. Preserve only a typed, redacted
            # recovery failure; never echo the account helper's exception.
            probe = getattr(account_service, "bound_text_recovery_auth_unavailable", None)
            if callable(probe) and probe(binding) is True:
                raise ConversationBindingError(
                    "bound account authorization needs restoration",
                    code="RECOVERY_AUTH_REQUIRED",
                    recovery_read_error={
                        "phase": "conversation_detail", "category": "other",
                        "http_status": None, "retry_after_seconds": None,
                        "candidate_ref": None,
                    },
                ) from exc
            raise
        with bounded_lock(account_service.conversation_binding_lock(binding, receipt["client_conversation_id"])):
            backend = OpenAIBackendAPI(access_token=token)
            try:
                if not str(receipt.get("conversation_id") or "").strip():
                    located_receipt, located_document = self._locate_text_request_conversation(
                        backend, receipt, deadline_monotonic=deadline,
                    )
                    try:
                        recovered = self._read_text_request_result(
                            backend, located_receipt, document=located_document,
                        )
                    except ConversationBindingError as exc:
                        exc.recovery_scan = {}
                        raise
                    return {**recovered, RECOVERY_CONVERSATION_SCAN_FIELD: {}}
                try:
                    return self._read_text_request_result(
                        backend, receipt,
                        deadline_monotonic=deadline,
                        connect_timeout_secs=10.0,
                        minimum_budget_secs=10.0,
                    )
                except UpstreamHTTPError as exc:
                    if exc.status_code != 404:
                        raise
                    raise ConversationBindingError(
                        "original conversation is missing",
                        code="CONVERSATION_OUTCOME_UNKNOWN",
                        conversation_id=str(receipt.get("conversation_id") or ""),
                        recovery_reason=TextRecoveryReason.CONVERSATION_NOT_FOUND.value,
                    ) from exc
            finally:
                backend.close()

    @classmethod
    def _locate_text_request_conversation(
        cls,
        backend: OpenAIBackendAPI,
        receipt: dict[str, Any],
        *, deadline_monotonic: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Find one exact request user node within a bounded recent-account scan."""
        request_message_id = str(receipt.get("request_message_id") or "").strip()
        if not request_message_id:
            raise ConversationBindingError(
                "original request message identity is required",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )
        started = time.monotonic()
        deadline = started + cls.RECOVERY_SCAN_TIMEOUT_SECONDS
        if (isinstance(deadline_monotonic, (int, float)) and not isinstance(deadline_monotonic, bool)
                and math.isfinite(deadline_monotonic)):
            deadline = min(deadline, float(deadline_monotonic))
        scan_identity = cls._recovery_scan_identity(receipt)
        scan: dict[str, Any] | None = None

        def remaining_timeout() -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise cls._scan_incomplete(scan)
            return remaining

        scan = cls._validated_recovery_scan(receipt, scan_identity)
        if scan is None:
            scan = {
                "identity": scan_identity,
                "conversation_ids": [],
                "next_offset": 0,
                "coverage_complete": False,
                "time_order_valid": True,
                "last_update_time": None,
                "next_index": 0,
                "matches": [],
            }

        # The upstream endpoint only exposes mutable offset pagination: it has
        # neither a snapshot token nor a cursor. Before following a persisted
        # offset in a later recovery window, prove that the preceding page is
        # still identical. A changed head, deletion, or reordering otherwise
        # makes ``offset`` skip an unknown part of the original range.
        pending = scan["conversation_ids"][scan["next_index"]:]
        failed_reads = scan.get("failed_reads", {})
        pending_has_uninspected_entry = any(
            conversation_id not in failed_reads
            for conversation_id in pending
        )
        if scan["next_offset"] and not scan.get("restart_from_head", False) and scan.get("page_anchor") is None:
            # A legacy completed scan without the preceding-page proof cannot
            # establish that its mutable offset covered the original range.
            scan["next_offset"] = 0
            scan["coverage_complete"] = False
            scan["time_order_valid"] = False
            scan["last_update_time"] = None
            scan["restart_from_head"] = True
            raise cls._scan_incomplete(scan)
        if (
            not scan["coverage_complete"]
            and scan["next_offset"]
            and not pending_has_uninspected_entry
            and not scan.get("restart_from_head", False)
        ):
            anchor = scan.get("page_anchor")
            try:
                anchored_recent = backend._list_recent_conversations(
                    limit=cls.RECOVERY_RECENT_CONVERSATION_LIMIT,
                    offset=anchor["offset"],
                    timeout_secs=min(cls.RECOVERY_LIST_TIMEOUT_SECONDS, remaining_timeout()),
                    strict_schema=True,
                    deadline_monotonic=deadline,
                    connect_timeout_secs=10.0,
                    minimum_budget_secs=cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                raise cls._scan_read_failed(scan, exc, phase="conversation_anchor") from exc
            anchored_ids = [
                str(item.get("id") or item.get("conversation_id") or "").strip()
                for item in anchored_recent
            ]
            if anchored_ids != anchor["ids"]:
                scan["next_offset"] = 0
                scan["coverage_complete"] = False
                scan["time_order_valid"] = False
                scan["last_update_time"] = None
                scan.pop("page_anchor", None)
                scan["restart_from_head"] = True
                raise cls._scan_incomplete(scan)

        while not scan["coverage_complete"]:
            # Finish a persisted page before requesting a later offset.  The
            # upstream recent-conversations list is live, so prefetching a
            # large range while the current page still has readable entries
            # makes an offset scan vulnerable to head drift across recovery
            # windows.  Deferred failed entries remain an exception: keep
            # advancing past a page whose remaining candidates are all in
            # their recorded cooldown, so one transient detail failure cannot
            # starve the rest of the bounded range.
            pending = scan["conversation_ids"][scan["next_index"]:]
            failed_reads = scan.get("failed_reads", {})
            # A failed detail read remains unresolved even when its retry is
            # due. It must not indefinitely preempt the next list page: with
            # staggered retry times, one of many failures can always be due.
            # Keep the failed ids for uniqueness, validate the page anchor,
            # and inspect both due failures and newly listed ids below.
            if pending and any(conversation_id not in failed_reads
                               for conversation_id in pending):
                break
            # After head drift there is no offset to defend. A fresh list can
            # use up the whole read window before a single known detail GET
            # reaches the account. Give due local waits their original turn
            # first. This pass cannot certify coverage or a unique match.
            if scan.get("restart_from_head") and any(
                failure["error"].get("read_stage") == "account_wait"
                and failure["next_at"] <= time.time()
                for failure in failed_reads.values()
            ):
                break
            # Bound each persisted candidate window, then inspect it before
            # continuing from the accumulated upstream offset in another
            # recovery round. This keeps the receipt small without turning the
            # cap into a permanent stop on older account histories.
            if (
                scan["conversation_ids"]
                and len(scan["conversation_ids"])
                    + cls.RECOVERY_RECENT_CONVERSATION_LIMIT
                    > cls.RECOVERY_MAX_CONVERSATION_IDS
            ):
                break
            list_timeout = remaining_timeout()
            if list_timeout < cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS:
                raise cls._scan_incomplete(scan)
            page_offset = scan["next_offset"]
            prior_anchor = scan.get("page_anchor")
            try:
                recent = backend._list_recent_conversations(
                    limit=cls.RECOVERY_RECENT_CONVERSATION_LIMIT,
                    offset=scan["next_offset"],
                    timeout_secs=min(
                        cls.RECOVERY_LIST_TIMEOUT_SECONDS,
                        list_timeout,
                    ),
                    strict_schema=True,
                    deadline_monotonic=deadline,
                    connect_timeout_secs=10.0,
                    minimum_budget_secs=cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                raise cls._scan_read_failed(scan, exc, phase="conversation_list") from exc
            # The validation above and this next page are separate upstream
            # GETs. A deletion, insertion, or reorder between them changes
            # the offset's meaning, so discard this uninspected page and
            # restart instead of advancing past an unknown interval.
            if prior_anchor is not None:
                try:
                    anchored_recent = backend._list_recent_conversations(
                        limit=cls.RECOVERY_RECENT_CONVERSATION_LIMIT,
                        offset=prior_anchor["offset"],
                        timeout_secs=min(cls.RECOVERY_LIST_TIMEOUT_SECONDS, remaining_timeout()),
                        strict_schema=True,
                        deadline_monotonic=deadline,
                        connect_timeout_secs=10.0,
                        minimum_budget_secs=cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS,
                    )
                except Exception as exc:
                    raise cls._scan_read_failed(scan, exc, phase="conversation_anchor") from exc
                anchored_ids = [
                    str(item.get("id") or item.get("conversation_id") or "").strip()
                    for item in anchored_recent
                ]
                if anchored_ids != prior_anchor["ids"]:
                    scan["next_offset"] = 0
                    scan["coverage_complete"] = False
                    scan["time_order_valid"] = False
                    scan["last_update_time"] = None
                    scan.pop("page_anchor", None)
                    scan["restart_from_head"] = True
                    raise cls._scan_incomplete(scan)
            raw_page_ids = [
                str(item.get("id") or item.get("conversation_id") or "").strip()
                for item in recent
            ]
            page_ids = list(dict.fromkeys(raw_page_ids))
            page_ids = [item for item in page_ids if item not in scan["conversation_ids"]]

            page_times = [cls._conversation_update_time(item) for item in recent]
            if scan["time_order_valid"] and all(value is not None for value in page_times):
                numeric_times = [float(value) for value in page_times]
                ordered = not (
                    any(left < right for left, right in zip(numeric_times, numeric_times[1:]))
                    or (numeric_times and scan["last_update_time"] is not None
                        and numeric_times[0] > scan["last_update_time"])
                )
                if ordered and numeric_times:
                    scan["last_update_time"] = numeric_times[-1]
                elif not ordered:
                    # Offset pagination can drift while newer conversations
                    # arrive. Once order is not trustworthy, only a short page
                    # may prove complete coverage.
                    scan["time_order_valid"] = False
                    scan["last_update_time"] = None
            else:
                scan["time_order_valid"] = False
                scan["last_update_time"] = None

            scan["conversation_ids"].extend(page_ids)
            scan["next_offset"] += len(raw_page_ids)
            # An empty terminal page does not advance the offset. Its preceding
            # full page was just revalidated and remains the offset's proof.
            if raw_page_ids:
                scan["page_anchor"] = {"offset": page_offset, "ids": raw_page_ids}
            scan.pop("restart_from_head", None)
            dispatch_at = cls._receipt_dispatch_time(receipt)
            covered_by_time = (
                scan["time_order_valid"]
                and scan["last_update_time"] is not None
                and dispatch_at is not None
                and scan["last_update_time"]
                    < dispatch_at - cls.RECOVERY_DISPATCH_CLOCK_SKEW_SECONDS
            )
            scan["coverage_complete"] = (
                len(recent) < cls.RECOVERY_RECENT_CONVERSATION_LIMIT
                or covered_by_time
            )

        conversation_ids = scan["conversation_ids"]
        matches = scan["matches"]
        failed_reads = scan.get("failed_reads", {})
        visited_this_round = set()
        last_failure = None
        while scan["next_index"] < len(conversation_ids):
            index = scan["next_index"]
            conversation_id = conversation_ids[index]
            # Failed/unread candidates remain in the tail. Inspect each at most
            # once per recovery window; a bad candidate cannot starve later ones.
            if conversation_id in visited_this_round:
                break
            prior_failure = failed_reads.get(conversation_id)
            if prior_failure and time.time() < prior_failure["next_at"]:
                visited_this_round.add(conversation_id)
                conversation_ids.append(conversation_ids.pop(index))
                continue
            detail_timeout = remaining_timeout()
            if detail_timeout < cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS:
                raise cls._scan_incomplete(scan)
            visited_this_round.add(conversation_id)
            try:
                document = backend._get_conversation(
                    conversation_id, timeout_secs=detail_timeout,
                    deadline_monotonic=deadline, connect_timeout_secs=10.0,
                    minimum_budget_secs=cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS,
                )
                if not isinstance(document, dict):
                    raise ConversationBindingError("conversation document is invalid",
                                                   code="CONVERSATION_BINDING_CONTRACT_INVALID")
                request_parent_message_id = cls._request_anchor_from_document(
                    document, conversation_id, request_message_id, recovery_scan=scan,
                )
            except Exception as exc:
                failure = cls._scan_read_failed(scan, exc, candidate=conversation_id)
                # Auth and rate limiting affect the account, not only one
                # document. Stop immediately; outer recovery honors Retry-After.
                if failure.recovery_read_error["http_status"] in {401, 403, 429}:
                    raise failure from exc
                attempts = min(2147483647, int((prior_failure or {}).get("attempts", 0)) + 1)
                delay = max(min(900, 30 * 2 ** min(attempts - 1, 5)),
                            failure.recovery_read_error["retry_after_seconds"] or 0)
                failed_reads[conversation_id] = {
                    "code": failure.code, "error": failure.recovery_read_error,
                    "attempts": attempts, "next_at": time.time() + delay,
                }
                scan["failed_reads"] = failed_reads
                conversation_ids.append(conversation_ids.pop(index))
                last_failure = failure
                continue
            failed_reads.pop(conversation_id, None)
            if not failed_reads:
                scan.pop("failed_reads", None)
            scan["next_index"] += 1
            if request_parent_message_id is not None:
                matches.append({"conversation_id": conversation_id,
                                "request_parent_message_id": request_parent_message_id})
                if len(matches) > 1:
                    break

        if len(matches) > 1:
            raise ConversationBindingError(
                "original request message appears in multiple conversations",
                code="CONVERSATION_BINDING_MISMATCH",
                recovery_scan={},
            )
        if not scan["coverage_complete"]:
            # All candidates in this bounded window were inspected. Retain a
            # found match for uniqueness checking, discard completed unrelated
            # ids, and continue from next_offset on the next short-delay read.
            retained_matches = [str(match["conversation_id"]) for match in matches]
            scan["conversation_ids"] = retained_matches + conversation_ids[scan["next_index"]:]
            scan["next_index"] = len(retained_matches)
            raise cls._scan_incomplete(scan)
        if failed_reads:
            # A match behind a failed read is provisional, not proven unique.
            # Never turn unread evidence into absence, success or freed capacity.
            first = min(failed_reads.values(), key=lambda row: row["next_at"])
            failure = last_failure or ConversationBindingError(
                "candidate reads remain unresolved", code=first["code"],
                recovery_read_error=first["error"],
            )
            failure.recovery_scan = cls._scan_checkpoint(scan)
            failure.retry_after = max(1, math.ceil(first["next_at"] - time.time()))
            raise failure
        if not matches:
            raise ConversationBindingError(
                "original request conversation cannot be attributed uniquely",
                code="CONVERSATION_OUTCOME_UNKNOWN",
                recovery_reason=(
                    TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value
                ),
                recovery_scan={},
                recovery_coverage_version=cls.RECOVERY_COVERAGE_VERSION,
            )
        if scan["next_index"] < len(conversation_ids):
            raise cls._scan_incomplete(scan)

        # Use a fresh bounded window for the exact matched conversation. A full
        # account scan may already have consumed nearly all of the 20-second
        # budget, while the durable recovery claim lasts 60 seconds.
        # A new empty head has no offset to certify. In that case the saved
        # checkpoint still asks for a fresh head. Only after that list GET
        # returns empty again with the same checked match may we read it.
        scan = cls._scan_checkpoint(scan)
        if receipt.get(RECOVERY_CONVERSATION_SCAN_FIELD) != scan:
            raise cls._scan_incomplete(scan)

        conversation_id = matches[0]["conversation_id"]
        request_parent_message_id = matches[0]["request_parent_message_id"]
        try:
            document = backend._get_conversation(
                conversation_id,
                timeout_secs=remaining_timeout(),
                deadline_monotonic=deadline, connect_timeout_secs=10.0,
                minimum_budget_secs=cls.RECOVERY_DETAIL_MIN_TIMEOUT_SECONDS,
            )
        except UpstreamHTTPError as exc:
            if exc.status_code == 404:
                raise ConversationBindingError(
                    "located request conversation is missing",
                    code="CONVERSATION_OUTCOME_UNKNOWN",
                    conversation_id=conversation_id,
                    recovery_reason=TextRecoveryReason.CONVERSATION_NOT_FOUND.value,
                    recovery_scan={},
                ) from exc
            raise cls._scan_read_failed(scan, exc, phase="matched_conversation", candidate=conversation_id) from exc
        except ConversationBindingError:
            raise
        except Exception as exc:
            raise cls._scan_read_failed(scan, exc, phase="matched_conversation", candidate=conversation_id) from exc
        fresh_request_parent_message_id = cls._request_anchor_from_document(
            document,
            conversation_id,
            request_message_id,
            recovery_scan=scan,
        )
        if fresh_request_parent_message_id is None:
            raise ConversationBindingError(
                "request message anchor is missing",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
                recovery_scan=scan,
            )
        if fresh_request_parent_message_id != request_parent_message_id:
            raise ConversationBindingError(
                "request parent changed after conversation recovery scan",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=conversation_id,
                parent_message_id=fresh_request_parent_message_id,
                recovery_reason=TextRecoveryReason.REQUEST_PARENT_MISMATCH.value,
                recovery_read_error=_parent_mismatch_read_error(
                    receipt, fresh_request_parent_message_id, document["mapping"],
                ),
                recovery_scan={},
            )
        if not _request_parent_matches_receipt(
            receipt, request_parent_message_id, document["mapping"],
        ):
            raise ConversationBindingError(
                "original request parent changed",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=conversation_id,
                parent_message_id=request_parent_message_id,
                recovery_reason=TextRecoveryReason.REQUEST_PARENT_MISMATCH.value,
                recovery_read_error=_parent_mismatch_read_error(
                    receipt, request_parent_message_id, document["mapping"],
                ),
            )
        return (
            {
                **receipt,
                "conversation_id": conversation_id,
                # Both anchors are exact nodes from the recovered mapping. The
                # request parent validates branch identity; the request node is a
                # usable continuation cursor until a completed answer replaces it.
                "parent_message_id": request_message_id,
                # An empty value is authoritative for a root request. Keeping
                # the key prevents the branch reader from falling back to the
                # request node itself as its expected parent.
                "request_parent_message_id": request_parent_message_id,
            },
            document,
        )

    @staticmethod
    def _recovery_scan_identity(receipt: dict[str, Any]) -> dict[str, str]:
        return {
            key: str(receipt.get(key) or "").strip()
            for key in (
                "provider_binding_id",
                "provider_account_identity",
                "client_conversation_id",
                "request_message_id",
            )
        }

    @staticmethod
    def _conversation_update_time(item: dict[str, Any]) -> float | None:
        value = item.get("update_time") or item.get("updated_at")
        return ConversationBindingService._timestamp(value)

    @staticmethod
    def _timestamp(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            timestamp = float(value)
        except (TypeError, ValueError):
            if not isinstance(value, str):
                return None
            normalized = value.strip()
            if normalized.endswith(("Z", "z")):
                normalized = normalized[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError:
                return None
            if parsed.tzinfo is None:
                return None
            timestamp = parsed.timestamp()
        return timestamp if math.isfinite(timestamp) and timestamp > 0 else None

    @staticmethod
    def _receipt_dispatch_time(receipt: dict[str, Any]) -> float | None:
        value = receipt.get("started_at") or receipt.get("created_at")
        return ConversationBindingService._timestamp(value)

    @classmethod
    def _validated_recovery_scan(
        cls,
        receipt: dict[str, Any],
        expected_identity: dict[str, str],
    ) -> dict[str, Any] | None:
        value = receipt.get(RECOVERY_CONVERSATION_SCAN_FIELD)
        if not isinstance(value, dict) or value.get("identity") != expected_identity:
            return None
        conversation_ids = value.get("conversation_ids")
        next_offset = value.get("next_offset")
        coverage_complete = value.get("coverage_complete")
        time_order_valid = value.get("time_order_valid")
        last_update_time = value.get("last_update_time")
        next_index = value.get("next_index")
        matches = value.get("matches")
        anchor = value.get("page_anchor")
        restarting = value.get("restart_from_head", False)
        if (
            set(value) - {"failed_reads", "page_anchor", "restart_from_head"} != {
                "identity", "conversation_ids", "next_offset", "coverage_complete",
                "time_order_valid", "last_update_time", "next_index", "matches",
            }
            or not isinstance(conversation_ids, list)
            or len(conversation_ids) > cls.RECOVERY_MAX_CONVERSATION_IDS
            or any(not isinstance(item, str) or not item or len(item) > 200 for item in conversation_ids)
            or len(set(conversation_ids)) != len(conversation_ids)
            or not isinstance(next_offset, int) or isinstance(next_offset, bool)
            or next_offset < 0
            or (not restarting and next_offset < len(conversation_ids))
            or not isinstance(coverage_complete, bool)
            or not isinstance(time_order_valid, bool)
            or (last_update_time is not None and (
                isinstance(last_update_time, bool)
                or not isinstance(last_update_time, (int, float))
                or not math.isfinite(last_update_time)
                or last_update_time <= 0
            ))
            or (not time_order_valid and last_update_time is not None)
            or not isinstance(next_index, int) or isinstance(next_index, bool)
            or next_index < 0 or next_index > len(conversation_ids)
            or not isinstance(matches, list) or len(matches) > 2
            or not isinstance(restarting, bool)
        ):
            return None
        if anchor is not None and (
            not isinstance(anchor, dict)
            or set(anchor) != {"offset", "ids"}
            or not isinstance(anchor.get("offset"), int)
            or isinstance(anchor.get("offset"), bool)
            or anchor["offset"] < 0
            or not isinstance(anchor.get("ids"), list)
            or not anchor["ids"]
            or len(anchor["ids"]) > cls.RECOVERY_RECENT_CONVERSATION_LIMIT
            or any(not isinstance(item, str) or not item or len(item) > 200 for item in anchor["ids"])
            or anchor["offset"] + len(anchor["ids"]) != next_offset
        ):
            return None
        failures = safe_scan_failures(value.get("failed_reads", {}), conversation_ids[next_index:])
        if failures is None:
            return None
        safe_matches = []
        for match in matches:
            if not isinstance(match, dict) or set(match) != {"conversation_id", "request_parent_message_id"}:
                return None
            conversation_id = match.get("conversation_id")
            parent_message_id = match.get("request_parent_message_id")
            if (
                not isinstance(conversation_id, str)
                or conversation_id not in conversation_ids
                or not isinstance(parent_message_id, str)
                or len(parent_message_id) > 200
            ):
                return None
            safe_matches.append({
                "conversation_id": conversation_id,
                "request_parent_message_id": parent_message_id,
            })
        return {
            "identity": expected_identity,
            "conversation_ids": list(conversation_ids),
            "next_offset": next_offset,
            "coverage_complete": coverage_complete,
            "time_order_valid": time_order_valid,
            "last_update_time": last_update_time,
            "next_index": next_index,
            "matches": safe_matches,
            **({"page_anchor": {"offset": anchor["offset"], "ids": list(anchor["ids"])}
                } if anchor is not None else {}),
            **({"restart_from_head": True} if restarting else {}),
            **({"failed_reads": failures} if failures else {}),
        }

    @staticmethod
    def _scan_checkpoint(scan: dict[str, Any] | None, *, refresh_match: bool = False) -> dict[str, Any] | None:
        # A moved head can be disjoint from the previous pending details.
        # Their union may exceed the number of entries seen in the *new*
        # list. Keep all detail evidence, but never advance a list offset
        # to fit it or persist a cursor the two receipt readers will reject.
        # If the final exact GET failed, a competing reply may have appeared
        # during the cooldown. Preserve the match and check the list again.
        if (scan and not scan.get("restart_from_head")
                and (refresh_match or scan["next_offset"] < len(scan["conversation_ids"]))):
            if (scan["coverage_complete"] and not scan.get("failed_reads")
                    and scan["next_index"] == len(scan["conversation_ids"])
                    and len(scan["matches"]) == 1):
                # Completed nonmatches from an earlier head need not fit in
                # the shorter page. Never discard a pending or failed detail.
                scan = dict(scan, conversation_ids=[scan["matches"][0]["conversation_id"]], next_index=1)
                if scan["next_offset"] and not refresh_match:
                    return scan
            scan = dict(scan, next_offset=0, coverage_complete=False, time_order_valid=False,
                        last_update_time=None, restart_from_head=True)
            scan.pop("page_anchor", None)
        return scan

    @staticmethod
    def _scan_incomplete(scan: dict[str, Any] | None = None) -> ConversationBindingError:
        return ConversationBindingError(
            "bounded recent conversation scan is incomplete",
            code="CONVERSATION_OUTCOME_UNKNOWN",
            recovery_reason=TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value,
            recovery_scan=ConversationBindingService._scan_checkpoint(scan),
        )

    @staticmethod
    def _scan_read_failed(scan=None, cause=None, *, phase="conversation_detail", candidate=None):
        status = getattr(cause, "status_code", None)
        status = status if type(status) is int and 100 <= status <= 599 else None
        delay = getattr(cause, "retry_after", None)
        delay = (math.ceil(delay) if type(delay) in {int, float} and math.isfinite(delay)
                 and 0 <= delay <= 2147483647 else None)
        category = _text_failure_category(cause) if cause is not None else "other"
        if isinstance(cause, ConversationBindingError):
            category = "parse"
        code = getattr(cause, "code", "RECOVERY_READ_FAILED")
        evidence = {"phase": phase, "category": category,
                    "http_status": status, "retry_after_seconds": delay,
                    "candidate_ref": hashlib.sha256(candidate.encode()).hexdigest()[:16] if candidate else None}
        diagnostic = getattr(cause, "_account_read_diagnostic", None)
        if isinstance(diagnostic, dict):
            for key in ("read_stage", "local_wait_secs", "transport_elapsed_secs", "elapsed_secs"):
                if key in diagnostic:
                    evidence[key] = diagnostic[key]
        elif getattr(cause, "_original_result_get_attempted", False) is True:
            evidence["read_stage"] = "transport_started"
        safe_evidence = safe_recovery_read_error(evidence)
        if safe_evidence is None:
            safe_evidence = {key: evidence[key] for key in (
                "phase", "category", "http_status", "retry_after_seconds", "candidate_ref")}
        return ConversationBindingError(
            "bounded recent conversation read failed",
            code=code if code in _READ_CODES else "RECOVERY_READ_FAILED",
            recovery_scan=ConversationBindingService._scan_checkpoint(scan, refresh_match=phase == "matched_conversation"),
            recovery_read_error=safe_evidence,
        )

    @staticmethod
    def _request_anchor_from_document(
        document: dict[str, Any],
        conversation_id: str,
        request_message_id: str,
        *,
        recovery_scan: dict[str, Any],
    ) -> str | None:
        returned_conversation_id = str(document.get("conversation_id") or conversation_id).strip()
        mapping = document.get("mapping")
        request_node = mapping.get(request_message_id) if isinstance(mapping, dict) else None
        request_message = request_node.get("message") if isinstance(request_node, dict) else None
        request_author = request_message.get("author") if isinstance(request_message, dict) else None
        if returned_conversation_id != conversation_id:
            raise ConversationBindingError(
                "conversation identity changed during request recovery",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
                recovery_scan=recovery_scan,
            )
        if not isinstance(mapping, dict):
            raise ConversationBindingError(
                "conversation mapping is missing or invalid",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
                recovery_scan=recovery_scan,
            )
        if request_node is None:
            return None
        if (
            not isinstance(request_node, dict)
            or not isinstance(request_message, dict)
            or request_message.get("id") != request_message_id
            or not isinstance(request_author, dict)
            or request_author.get("role") != "user"
        ):
            raise ConversationBindingError(
                "request message anchor is invalid",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
                recovery_scan=recovery_scan,
            )
        return str(request_node.get("parent") or "").strip()

    @operation_budget(60.0)
    def read_text(self, body: dict[str, Any]) -> dict[str, Any]:
        """Read an already-issued cursor on its bound account; never send a message."""
        # This direct, non-durable GET has the same 60-second budget for
        # queueing and HTTP. Do not leave a read queued after its caller gives
        # up; durable request recovery uses its own persisted scheduling.
        deadline = current_operation_deadline.get()
        keys = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "parent_message_id")
        if any(not isinstance(body.get(key), str) or not body[key].strip() for key in keys):
            raise ConversationBindingError("original text cursor is required", code="CONVERSATION_BINDING_CONTRACT_INVALID")
        binding_id = body["provider_binding_id"]
        if account_service.get_bound_account_identity(binding_id) != body["provider_account_identity"]:
            raise ConversationBindingError("provider account identity changed", code="CONVERSATION_BINDING_MISMATCH")
        token = account_service.get_bound_text_access_token(binding_id, model="auto")
        with bounded_lock(account_service.conversation_binding_lock(binding_id, body["client_conversation_id"])):
            backend = OpenAIBackendAPI(access_token=token)
            try:
                first_error = None
                for attempt in range(2):
                    try:
                        return self._read_text_result(backend, body, deadline_monotonic=deadline,
                                                      connect_timeout_secs=10.0,
                                                      minimum_budget_secs=10.0 if attempt else None)
                    except AccountReadRetryBudgetInsufficient:
                        if first_error is not None:
                            raise first_error from None
                        raise
                    except Exception as exc:
                        if (attempt or time.monotonic() >= deadline
                                or not self._retryable_direct_read_connection(exc)):
                            raise
                        first_error = exc
            finally:
                backend.close()

    @staticmethod
    def _retryable_direct_read_connection(exc):
        """Only one new connection for a failed, read-only original cursor GET.

        This does not apply to durable task recovery, polling, archive or sends.
        A timeout after HTTP/partial data and certificate/auth/rate errors are
        not retryable here. A reused TLS connection has num_connects=0 and
        cannot be mistaken for a new handshake that hit its connection cap.
        These observations do not prove that the server received no request;
        retry safety comes from reading the same cursor without any mutation.
        """
        try:
            if not isinstance(exc, RequestException) or exc.code not in (28, 35):
                return False
            response = exc.response
            if response is not None and response.status_code:
                return False
            infos = getattr(response, "infos", {}) or {}
            if infos.get(CurlInfo.HTTP_CONNECTCODE) in (401, 403, 407, 429):
                return False
            return (type(infos.get(CurlInfo.NUM_CONNECTS)) is int
                    and infos[CurlInfo.NUM_CONNECTS] > 0
                    and type(infos.get(CurlInfo.APPCONNECT_TIME)) in (int, float)
                    and infos.get(CurlInfo.APPCONNECT_TIME) == 0
                    and type(infos.get(CurlInfo.SIZE_DOWNLOAD_T)) is int
                    and infos.get(CurlInfo.SIZE_DOWNLOAD_T) == 0)
        except Exception:
            return False

    @staticmethod
    def _read_text_result(
        backend: OpenAIBackendAPI, cursor: dict[str, Any], *, deadline_monotonic: float | None = None,
        connect_timeout_secs: float | None = None,
        minimum_budget_secs: float | None = None,
    ) -> dict[str, Any]:
        options = {} if deadline_monotonic is None else {"deadline_monotonic": deadline_monotonic}
        if connect_timeout_secs is not None:
            options["connect_timeout_secs"] = connect_timeout_secs
        if minimum_budget_secs is not None:
            options["minimum_budget_secs"] = minimum_budget_secs
        document = backend._get_conversation(cursor["conversation_id"], **options)
        if document.get("conversation_id", cursor["conversation_id"]) != cursor["conversation_id"]:
            raise ConversationBindingError("conversation identity changed", code="CONVERSATION_BINDING_MISMATCH")
        mapping = document.get("mapping") or {}
        current = str(document.get("current_node") or "")
        node_id = current
        visited: set[str] = set()
        while node_id and node_id not in visited:
            visited.add(node_id)
            node = mapping.get(node_id) or {}
            if node_id == cursor["parent_message_id"]:
                break
            # A later user turn is not the result of the original request.
            if (node.get("message") or {}).get("author", {}).get("role") == "user":
                raise ConversationBindingError("original turn was superseded", code="CONVERSATION_BINDING_MISMATCH")
            node_id = str(node.get("parent") or "")
        if node_id != cursor["parent_message_id"]:
            raise ConversationBindingError("original turn is not on the active branch", code="CONVERSATION_BINDING_MISMATCH")
        message = (mapping.get(current) or {}).get("message") or {}
        result = {key: cursor[key] for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id")}
        if (message.get("id") != current or message.get("author", {}).get("role") != "assistant"
                or message.get("status") != "finished_successfully" or message.get("end_turn") is not True
                or explicit_final_channel(message) is False):
            return {**result, "binding_status": "unknown", "status": "running"}
        content = message.get("content") or {}
        parts = content.get("parts")
        if content.get("content_type") != "text" or not isinstance(parts, list) or not parts or not all(isinstance(part, str) for part in parts):
            return {**result, "binding_status": "unknown", "status": "running"}
        text = "".join(parts).strip()
        if not text:
            return {**result, "binding_status": "unknown", "status": "running"}
        return {**result, "binding_status": "bound", "status": "succeeded", "parent_message_id": current, "content": text}

    @staticmethod
    def _manual_followup_text_result(
        receipt: dict[str, Any], document: dict[str, Any], *,
        source_request_message_id: str = "", source_message_id: str = "",
        allow_archived: bool = False,
    ) -> dict[str, str]:
        """Validate one explicit later human turn without redefining the original.

        The ordinary original-result reader intentionally stops at a later user
        node.  Manual recovery is the narrow, separately authorized exception:
        it may use one later *active-branch* user -> final pair, but it never
        turns that pair into an answer for the original user turn.
        """
        def reject(code="CHAT_MANUAL_RECOVERY_INVALID"):
            raise ConversationBindingError("manual follow-up is not an exact completed text turn", code=code)

        conversation_id = str(receipt.get("conversation_id") or "").strip()
        original_id = str(receipt.get("request_message_id") or "").strip()
        expected_user = str(source_request_message_id or "").strip()
        expected_final = str(source_message_id or "").strip()
        if not conversation_id or not original_id:
            reject("CHAT_MANUAL_RECOVERY_ORIGINAL_UNAVAILABLE")
        if not isinstance(document, dict) or document.get("conversation_id", conversation_id) != conversation_id:
            reject("CONVERSATION_BINDING_MISMATCH")
        # Adoption cannot silently restore a closed conversation. Archive
        # confirmation, however, must recover a successful PATCH whose first
        # readback was interrupted, still validating the exact saved source.
        if document.get("is_archived") is True and not allow_archived:
            reject("CHAT_MANUAL_RECOVERY_ARCHIVED")
        mapping = document.get("mapping")
        current = document.get("current_node")
        if not isinstance(mapping, dict) or not isinstance(current, str) or not current:
            reject()

        children: dict[str, list[str]] = {}
        for node_id, node in mapping.items():
            if not isinstance(node_id, str) or not isinstance(node, dict):
                reject()
            parent = node.get("parent")
            if parent is not None and not isinstance(parent, str):
                reject()
            if parent:
                children.setdefault(parent, []).append(node_id)

        # Walk the active leaf backwards, proving every edge and rejecting
        # forks along this exact branch.  An unrelated mapping node cannot
        # supply a manual answer.
        reversed_path: list[str] = []
        cursor = current
        while cursor not in reversed_path and len(reversed_path) < 128:
            node = mapping.get(cursor)
            message = node.get("message") if isinstance(node, dict) else None
            author = message.get("author") if isinstance(message, dict) else None
            if (not isinstance(message, dict) or message.get("id") != cursor
                    or not isinstance(author, dict) or author.get("role") not in {"user", "assistant", "tool"}):
                reject()
            following = children.get(cursor, [])
            if reversed_path:
                if following != [reversed_path[-1]]:
                    reject("CHAT_MANUAL_RECOVERY_BRANCH_AMBIGUOUS")
            elif following:
                reject("CHAT_MANUAL_RECOVERY_BRANCH_AMBIGUOUS")
            if "children" in node and node["children"] != following:
                reject("CHAT_MANUAL_RECOVERY_BRANCH_AMBIGUOUS")
            reversed_path.append(cursor)
            if cursor == original_id:
                break
            cursor = node.get("parent")
            if not cursor:
                break
        if not reversed_path or reversed_path[-1] != original_id:
            reject("CHAT_MANUAL_RECOVERY_ORIGINAL_NOT_ACTIVE")
        path = list(reversed(reversed_path))
        original = mapping[original_id]
        original_message = original.get("message")
        if (not isinstance(original_message, dict)
                or (original_message.get("author") or {}).get("role") != "user"
                or not _request_parent_matches_receipt(receipt, str(original.get("parent") or ""), mapping)):
            reject("CONVERSATION_BINDING_MISMATCH")

        user_positions = [index for index, node_id in enumerate(path)
                          if (mapping[node_id].get("message") or {}).get("author", {}).get("role") == "user"]
        # The original user is an anchor, never an adoptable manual source.
        candidates: list[tuple[str, str, str]] = []
        # Only the newest human turn may be adopted.  An older completed turn
        # becomes context once another manual user turn exists, even if the
        # latter is still thinking.
        if user_positions and path[user_positions[-1]] != original_id:
            position = user_positions[-1]
            user_id, segment = path[position], path[position:]
            final_id = segment[-1]
            final = mapping[final_id].get("message") or {}
            intermediates_ok = True
            for node_id in segment[1:-1]:
                message = mapping[node_id].get("message") or {}
                role = (message.get("author") or {}).get("role")
                content = message.get("content") if isinstance(message, dict) else None
                if (message.get("status") != "finished_successfully" or message.get("end_turn") is True
                        or role not in {"assistant", "tool"}
                        or role == "assistant" and (not isinstance(content, dict)
                            or content.get("content_type") not in {"thoughts", "reasoning_recap", "code"})):
                    intermediates_ok = False
                    break
            content = final.get("content") if isinstance(final, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            text = "".join(parts).strip() if (
                intermediates_ok and isinstance(final, dict) and final_id == current and final.get("id") == final_id
                and (final.get("author") or {}).get("role") == "assistant"
                and final.get("status") == "finished_successfully" and final.get("end_turn") is True
                and explicit_final_channel(final) is not False and isinstance(content, dict)
                and content.get("content_type") == "text" and isinstance(parts, list) and parts
                and all(isinstance(part, str) for part in parts)
            ) else ""
            if text:
                candidates.append((user_id, final_id, text))
        if expected_user:
            candidates = [candidate for candidate in candidates if candidate[0] == expected_user]
        if expected_final:
            candidates = [candidate for candidate in candidates if candidate[1] == expected_final]
        if not candidates:
            reject("CHAT_MANUAL_RECOVERY_SOURCE_MISMATCH" if (expected_user or expected_final)
                   else "CHAT_MANUAL_RECOVERY_NO_COMPLETED_FOLLOWUP")
        if (expected_user or expected_final) and len(candidates) != 1:
            reject("CHAT_MANUAL_RECOVERY_SOURCE_MISMATCH")
        user_id, final_id, text = candidates[0]
        return {
            "conversation_id": conversation_id,
            "source_request_message_id": user_id,
            "source_message_id": final_id,
            "parent_message_id": final_id,
            "content": text,
        }

    def read_manual_text_followup(
        self, receipt: dict[str, Any], *, provider_binding_id: str,
        provider_account_identity: str, client_conversation_id: str,
        source_request_message_id: str = "", source_message_id: str = "",
    ) -> dict[str, str]:
        """Read one exact, explicitly adopted later human text turn; never send.

        The source is validated against one fresh complete conversation document.
        This saves the observed source, not a promise that it stays unchanged.
        Removing the second observation saves one read and its pacing wait;
        neither approach atomically locks the remote conversation. Later
        send/archive paths retain their own fresh cursor guards.
        """
        supplied = (str(provider_binding_id).strip(), str(provider_account_identity).strip(),
                    str(client_conversation_id).strip())
        stored = tuple(str(receipt.get(key) or "").strip() for key in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id"))
        if not all(supplied) or supplied != stored:
            raise ConversationBindingError("conversation authority does not match the original request",
                                           code="CONVERSATION_BINDING_MISMATCH")
        conversation_id = str(receipt.get("conversation_id") or "").strip()
        if not conversation_id:
            raise ConversationBindingError("original conversation identity is unavailable",
                                           code="CHAT_MANUAL_RECOVERY_ORIGINAL_UNAVAILABLE")
        # This budget begins before bound-account locks/token refresh/backend
        # setup. Those are local processing, never a new 240-second allowance.
        backend = None
        with manual_conversation_read_budget(60.0, 180.0) as read_budget:
            try:
                if account_service.get_bound_account_identity(supplied[0]) != supplied[1]:
                    raise ConversationBindingError("provider account identity changed", code="CONVERSATION_BINDING_MISMATCH")
                token = account_service.get_bound_text_access_token(supplied[0], model="auto")
                backend = OpenAIBackendAPI(access_token=token)
                with bounded_lock(account_service.conversation_binding_lock(supplied[0], supplied[2])):
                    deadline = operation_effective_deadline()
                    return self._manual_followup_text_result(
                        receipt, backend._get_conversation(
                            conversation_id, deadline_monotonic=deadline, connect_timeout_secs=10.0,
                            minimum_budget_secs=10.0,
                            local_wait=read_budget.record_local_pacing_wait,
                            local_wait_credit_remaining=read_budget.reserve_local_wait_credit,
                            local_wait_reservation_deadline=read_budget.reservation_deadline,
                        ),
                        source_request_message_id=source_request_message_id, source_message_id=source_message_id,
                    )
            except AccountRequestDeadlineExceeded:
                # This class is emitted before a GET enters transport.  It is
                # a local manual-read deferral, never proof that an upstream
                # response/transport failure can be replayed.
                now = time.time()
                pacing = account_pacing_snapshot(
                    (getattr(backend, "account", None) if backend is not None else None)
                    or {"provider_account_identity": supplied[1]},
                    now, include_turn=False, include_conversation_read=True,
                )
                next_at = pacing.get("next_at")
                if not isinstance(next_at, (int, float)) or not math.isfinite(next_at):
                    next_at = now + 1.0
                next_poll_at = max(int(math.ceil(now + 1.0)), int(math.ceil(next_at)))
                raise ManualTextFollowupReadDeferred(
                    str(receipt.get("request_id") or ""), next_poll_at,
                    max(1, int(math.ceil(next_poll_at - now))),
                ) from None
            finally:
                if backend is not None:
                    backend.close()

    @staticmethod
    def _late_clarification_result(backend, document, prior, replacement_id):
        """Use the same conversation response only when the replacement is absent."""
        mapping = document["mapping"]
        first = prior["request_message_id"]
        anchor = prior.get("_submission_parent_message_id") or prior.get("parent_message_id")
        end = document.get("current_node")
        if (document.get("is_archived") is not False or document.get("conversation_id") != prior["conversation_id"]
                or not isinstance(end, str) or not end or end in (anchor, first, replacement_id)
                or not isinstance(mapping.get(anchor), dict) or not isinstance(mapping.get(first), dict)
                or not isinstance(mapping.get(end), dict) or replacement_id in mapping
                or not _unique_review_ids(mapping, first, replacement_id)
                or not _unique_review_ids(mapping, anchor, end)
                or "_late_original" in prior):
            return None
        # Infer a single path from the current answer to the user node.
        # Some responses omit children. If present they must agree in both
        # directions, including any intermediate reasoning/tool nodes.
        path = {end: []}
        child = end
        while child != first:
            parent = mapping[child].get("parent")
            if (not isinstance(parent, str) or parent in path or parent == anchor
                    or not isinstance(mapping.get(parent), dict)):
                return None
            path[parent] = [child]
            child = parent
        path[anchor] = [first]
        for key, node in mapping.items():
            if not isinstance(node, dict):
                return None
            parent = node.get("parent")
            children = node.get("children", path.get(key, []))
            if (parent is not None and not isinstance(parent, str) or not isinstance(children, list)
                    or replacement_id == parent or replacement_id in children
                    or parent in path and path[parent] != [key]
                    or key in path and children != path[key]
                    or any(not isinstance(c, str) or c in path and c != anchor
                           and mapping[c].get("parent") != key for c in children)):
                return None
        original_message = mapping[first].get("message")
        if (mapping[first].get("parent") != anchor or not isinstance(original_message, dict)
                or original_message.get("status") not in (None, "finished_successfully")):
            return None
        try:
            result = ConversationBindingService._read_text_request_result(backend, prior, document=document)
        except ConversationBindingError:
            return None
        if (result.get("status") == "succeeded" and result.get("parent_message_id") == end
                and isinstance(result.get(TURN_END_EVIDENCE_FIELD), dict)):
            return {**result, "_missing_successor_result_source": "original"}
        return None

    @classmethod
    def _only_late_clarification(cls, backend, document, prior, users, outgoing):
        """One fresh document must prove the answer and the absence of all other nodes."""
        mapping = document.get("mapping") if isinstance(document, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ConversationBindingError("clarification unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
        present = [user for user in users if not cls._clarification_user_absent(mapping, user)]
        if not present:
            return None
        if len(present)==1 and cls._clarification_user_absent(mapping, outgoing):
            result = cls._late_clarification_result(backend, document, {**prior, "request_message_id":present[0]}, outgoing)
            if result:
                return result
        raise ConversationBindingError("clarification branch not settled", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")

    @staticmethod
    def _read_text_request_result(
        backend: OpenAIBackendAPI,
        receipt: dict[str, Any],
        *,
        document: dict[str, Any] | None = None,
        deadline_monotonic: float | None = None,
        connect_timeout_secs: float | None = None,
        minimum_budget_secs: float | None = None,
    ) -> dict[str, Any]:
        """Read the exact request branch without requiring it to be current.

        A later user turn can make the original request no longer reachable
        from ``current_node`` even though its completed answer is still in the
        conversation mapping. This reader starts at the persisted request user
        node, walks only assistant/tool descendants, and stops at later user
        nodes. It never changes the receipt's binding or cursor.
        """
        conversation_id = str(receipt.get("conversation_id") or "").strip()
        request_message_id = str(receipt.get("request_message_id") or "").strip()
        if document is None:
            options = {}
            if deadline_monotonic is not None:
                options["deadline_monotonic"] = deadline_monotonic
            if connect_timeout_secs is not None:
                options["connect_timeout_secs"] = connect_timeout_secs
            if minimum_budget_secs is not None:
                options["minimum_budget_secs"] = minimum_budget_secs
            document = backend._get_conversation(conversation_id, **options)
        returned_conversation_id = str(document.get("conversation_id") or conversation_id).strip()
        if returned_conversation_id != conversation_id:
            raise ConversationBindingError(
                "conversation identity changed",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=returned_conversation_id,
                recovery_reason=TextRecoveryReason.CONVERSATION_ID_MISMATCH.value,
            )

        if "mapping" not in document or not isinstance(document.get("mapping"), dict):
            raise ConversationBindingError(
                "conversation mapping is missing or invalid",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
                conversation_id=conversation_id,
            )
        mapping = document["mapping"]
        request_node = mapping.get(request_message_id)
        result = {key: receipt[key] for key in (
            "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id",
            "parent_message_id", "request_parent_message_id",
        ) if key in receipt and (
            key != "parent_message_id"
            or str(receipt[key] or "").strip()
        )}
        if request_node is not None and any(
                peer == document.get("current_node") or not ConversationBindingService._clarification_user_absent(mapping, peer)
                for peer in receipt.get("_clarification_peers", ())):
            return {**result, "binding_status": "unknown", "status": "running",
                    "recovery_reason": TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value}
        if request_message_id and request_node is None:
            current_node_id = str(document.get("current_node") or "").strip()
            current_node = mapping.get(current_node_id)
            current_message = current_node.get("message") if isinstance(current_node, dict) else None
            current_author = current_message.get("author") if isinstance(current_message, dict) else None
            current_role = str(current_author.get("role") or "").strip().lower() \
                if isinstance(current_author, dict) else ""
            current_status = str(current_message.get("status") or "").strip().lower() \
                if isinstance(current_message, dict) else ""
            if current_role in {"assistant", "tool"} and current_status in _ACTIVE_TEXT_RESULT_STATUSES:
                return {
                    **result,
                    "binding_status": "unknown",
                    "status": "running",
                    "recovery_reason": TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value,
                }
            if isinstance(receipt.get("_late_original"), dict):
                original = receipt["_late_original"]
                if "_missing_successor_resume" in original:
                    users = (original["request_message_id"], original["_missing_successor_resume"]["request_message_id"])
                    late = ConversationBindingService._only_late_clarification(
                        backend, document, original, users, request_message_id)
                    if late and late[TURN_END_EVIDENCE_FIELD]["request_message_id"] == users[1]:
                        late["_missing_successor_result_source"] = "previous"
                else:
                    late = ConversationBindingService._late_clarification_result(
                        backend, document, original, request_message_id)
                if late is not None:
                    return late
        request_message = request_node.get("message") if isinstance(request_node, dict) else None
        request_author = request_message.get("author") if isinstance(request_message, dict) else None
        request_role = request_author.get("role") if isinstance(request_author, dict) else None
        if (not request_message_id or not isinstance(request_node, dict)
                or not isinstance(request_message, dict)
                or request_message.get("id") != request_message_id
                or request_role != "user"):
            raise ConversationBindingError(
                "original request user turn is missing",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=conversation_id,
                recovery_reason=TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value,
            )

        children: dict[str, list[str]] = {}
        for raw_node_id, raw_node in mapping.items():
            if not isinstance(raw_node, dict):
                continue
            node_id = str(raw_node_id)
            parent = str(raw_node.get("parent") or "").strip()
            if parent:
                children.setdefault(parent, []).append(node_id)

        candidates: list[tuple[str, str]] = []
        visited: set[str] = set()
        later_user_seen = False
        active_result_seen = False
        terminal_empty_seen = False
        pending = list(children.get(request_message_id, []))
        while pending:
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            node = mapping.get(node_id)
            if not isinstance(node, dict):
                continue
            message = node.get("message") or {}
            if not isinstance(message, dict):
                message = {}
            author = message.get("author") or {}
            role = str(author.get("role") or "").strip().lower() if isinstance(author, dict) else ""
            if role == "user":
                later_user_seen = True
                continue
            if role and role not in {"assistant", "tool"}:
                continue
            status = str(message.get("status") or "").strip().lower()
            if status in _ACTIVE_TEXT_RESULT_STATUSES:
                active_result_seen = True
            if role == "assistant":
                content = message.get("content") or {}
                parts = content.get("parts") if isinstance(content, dict) else None
                terminal = status == "finished_successfully" and message.get("end_turn") is True
                text = "".join(parts).strip() if (
                    message.get("id") == node_id
                    and terminal
                    and explicit_final_channel(message) is not False
                    and isinstance(parts, list)
                    and parts
                    and all(isinstance(part, str) for part in parts)
                    and content.get("content_type") == "text"
                ) else ""
                if text:
                    candidates.append((node_id, text))
                elif terminal:
                    terminal_empty_seen = True
            pending.extend(children.get(node_id, []))

        observation = _result_observation(
            mapping, children, request_message_id, conversation_id, document.get("current_node"),
        )
        partial_result_seen = _partial_result_observation(observation)
        incomplete_result_seen = active_result_seen or partial_result_seen

        request_parent = str(request_node.get("parent") or "").strip()
        if "_gallery_recheck" in receipt:
            # A pre-send refusal has no sender proof. Authenticate both the
            # frozen parent and the actual user message in this same mapping.
            service = ConversationBindingService
            service._gallery_source_state(document, receipt, recover=True)
            first, comparison = receipt["_gallery_recheck"]
            anchor = first["parent_message_id"]
            current = document["current_node"]
            waiting = (not candidates and active_result_seen and observation
                       and len(observation["nodes"]) == 1 and observation["nodes"][0]["content_type"] == "text"
                       and request_node.get("children") == [current])
            # A conflicting second forward edge cannot be detected from the
            # reverse parent index alone, even for the same assistant id.
            def parents(target):
                return [k for k, node in mapping.items() for child in node.get("children", []) if child == target]

            if (request_parent != anchor or receipt.get("request_parent_message_id") != anchor
                    or parents(request_message_id) != [anchor] or parents(current) != [mapping[current].get("parent")]
                    or receipt.get(RESULT_OBSERVATION_FIELD) and request_node.get("children") != [current]
                    or request_node.get("children") != children.get(request_message_id)
                    or request_message.get("status") != "finished_successfully"
                    or not waiting and (len(candidates) != 1 or incomplete_result_seen or candidates[0][0] != current)
                    or mapping[document["current_node"]].get("children") or children.get(document["current_node"])):
                raise ConversationBindingError("gallery branch changed", code="CONVERSATION_BINDING_MISMATCH")
            saved = service._read_text_request_result(backend, first, document=document)
            if (saved.get("status") != "succeeded" or saved.get("parent_message_id") != anchor
                    or saved.get("content") != first["content"]
                    or not _matches_rechecked_review(backend, {"_review_recheck": comparison}, request_message)):
                raise ConversationBindingError("gallery input changed", code="CONVERSATION_BINDING_MISMATCH")
        parent_matches = _request_parent_matches_receipt(receipt, request_parent, mapping)
        ended = None
        if not parent_matches and len(candidates) == 1 and document.get("conversation_id") == conversation_id:
            final_id = candidates[0][0]
            work = receipt.get("_product_work")
            # A finished review may retain an in_progress thought or paired
            # tool call. Only the exact, unbranched current final can disprove
            # that activity. It cannot by itself authenticate an answer.
            check_activity = (
                incomplete_result_seen and not partial_result_seen
                and receipt.get("_source") == "internal:listing" and receipt.get("_submission_started") is True
                and receipt.get("_product_work_key") and isinstance(work, dict)
                and work.get("step_ref") == f"direct-listing.content.main-image-review:{receipt.get('request_id')}"
                and document.get("current_node") == final_id and not children.get(final_id)
            )
            recheck = (receipt.get("_review_recheck") and receipt.get("request_parent_message_id") in mapping
                       and request_parent in mapping)
            if check_activity or (recheck and not incomplete_result_seen):
                proof = _completed_request_turn(mapping, children, request_message_id, conversation_id,
                                                allow_completed_tool_call=True)
                if (proof and proof["final_message_id"] == final_id
                        and _unique_review_ids(mapping, request_message_id, final_id)):
                    incomplete_result_seen = False
                    if recheck and _matches_rechecked_review(backend, receipt, request_message):
                        ended = proof
        if not parent_matches and not ended:
            raise ConversationBindingError(
                "original request parent changed",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=conversation_id,
                parent_message_id=request_parent,
                recovery_reason=TextRecoveryReason.REQUEST_PARENT_MISMATCH.value,
                recovery_read_error=None if incomplete_result_seen else
                    _parent_mismatch_read_error(receipt, request_parent, mapping),
            )

        if len(candidates) > 1:
            raise ConversationBindingError(
                "multiple completed answers descend from the original request",
                code="CONVERSATION_BINDING_MISMATCH",
                conversation_id=conversation_id,
                recovery_reason=TextRecoveryReason.REQUEST_BRANCH_AMBIGUOUS.value,
            )
        if not candidates:
            from services.generation_completion import retry_cursor
            continuation = retry_cursor(document, receipt)
            non_text_result = None if incomplete_result_seen else _completed_image_result(
                mapping, children, request_message_id, conversation_id,
                current_node=document.get("current_node"), receipt=receipt,
            )
            if non_text_result:
                return {
                    **result,
                    "binding_status": "bound",
                    "status": "failed",
                    "error_code": "CHAT_RESPONSE_NOT_TEXT",
                    "recovery_reason": TextRecoveryReason.REQUEST_RESULT_NON_TEXT.value,
                    "parent_message_id": non_text_result["final_message_id"],
                    NON_TEXT_RESULT_FIELD: non_text_result,
                }
            advanced = incomplete_result_seen and later_user_seen and _completed_external_successor(
                mapping, children, request_message_id, document.get("current_node"), conversation_id)
            if advanced:
                recovery_reason = TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value
            elif incomplete_result_seen:
                recovery_reason = TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
            elif terminal_empty_seen:
                recovery_reason = TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
            elif later_user_seen:
                recovery_reason = TextRecoveryReason.REQUEST_BRANCH_SUPERSEDED.value
            else:
                recovery_reason = TextRecoveryReason.REQUEST_RESULT_NOT_FOUND.value
            return {
                **result,
                "binding_status": "unknown",
                "status": "running" if incomplete_result_seen and not advanced else "unknown",
                "recovery_reason": recovery_reason,
                "_retry_cursor": continuation,
                **({COMPLETED_SUCCESSOR_EVIDENCE_FIELD: successor_evidence}
                   if advanced and (successor_evidence := _completed_external_successor(
                       mapping, children, request_message_id, document.get("current_node"), conversation_id,
                       with_evidence=True)) else {}),
                **({RESULT_OBSERVATION_FIELD: observation} if incomplete_result_seen and observation else {}),
                **({TURN_END_EVIDENCE_FIELD: ended} if not incomplete_result_seen and terminal_empty_seen
                   and (ended := _completed_request_turn(mapping, children, request_message_id, conversation_id)) else {}),
                **({"_empty_reply_evidence": empty} if (empty := _empty_reply_evidence(
                    mapping, children, request_message_id, conversation_id, document.get("current_node"))) else {}),
            }
        parent_message_id, text = candidates[0]
        ended = ended or _completed_request_turn(mapping, children, request_message_id, conversation_id,
                                                 allow_completed_tool_call=True)
        if not ended or ended["final_message_id"] != parent_message_id:
            # One completed text message is insufficient when another branch
            # remains active or ambiguous. Use the same positive evidence as
            # empty-result recovery before declaring this request complete.
            return {
                **result, "binding_status": "unknown",
                "status": "running" if active_result_seen else "unknown",
                "recovery_reason": (TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value if active_result_seen
                                    else TextRecoveryReason.REQUEST_BRANCH_AMBIGUOUS.value),
            }
        search_result = None
        if (receipt.get("_chat_recovery") or {}).get("kind") == "search":
            search_result = backend._search_result_from_message(conversation_id, mapping[parent_message_id]["message"])
            text = search_result["answer"]
        return {
            **result,
            "binding_status": "bound",
            "status": "succeeded",
            "parent_message_id": parent_message_id,
            "content": text,
            # Preserve the exact-branch terminal proof for the durable
            # recovery writer.  A completed answer alone is not enough to
            # release the original turn: it must remain tied to this saved
            # request user node and its sole terminal descendant.
            TURN_END_EVIDENCE_FIELD: ended,
            **({"_search_result": search_result} if search_result is not None else {}),
        }

    @staticmethod
    def _completed_image_tool_parent(mapping, node_id):
        """Recognize the complete user -> image call -> completed image branch.

        A generic tool response or a null end_turn is never terminal evidence.
        Match both declared and reverse edges, including the tool recipient.
        """
        def message_at(key):
            node = mapping.get(key)
            message = node.get("message") if isinstance(node, dict) else None
            return message if (isinstance(message, dict) and message.get("id") == key
                and isinstance(message.get("author"), dict)
                and message.get("status") == "finished_successfully") else None

        def only_child(parent_id, child_id):
            return (mapping[parent_id].get("children") == [child_id]
                and [key for key, node in mapping.items() if node.get("parent") == parent_id] == [child_id])

        tool = message_at(node_id)
        if (not tool or tool["author"].get("role") != "tool" or tool.get("recipient") != "all"
                or mapping[node_id].get("children") != []
                or tool.get("end_turn") is not None and tool.get("end_turn") is not True):
            return False
        content = tool.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(content, dict) or content.get("content_type") != "multimodal_text" or not isinstance(parts, list):
            return False
        pointers = [part for part in parts if isinstance(part, dict)]
        if (not pointers or any(not isinstance(part, (str, dict)) for part in parts)
                or any(part.get("content_type") != "image_asset_pointer"
                    or not is_recovery_image_pointer(part.get("asset_pointer")) for part in pointers)):
            return False
        call_id = mapping[node_id].get("parent")
        call = message_at(call_id) if isinstance(call_id, str) else None
        if (not call or call_id == node_id or call["author"].get("role") != "assistant"
                or call.get("end_turn") is not False or not isinstance(call.get("content"), dict)
                or call["content"].get("content_type") != "code"
                or not isinstance(tool["author"].get("name"), str) or not tool["author"]["name"].strip()
                or call.get("recipient") != tool["author"]["name"] or not only_child(call_id, node_id)):
            return False
        user_id = mapping[call_id].get("parent")
        user = message_at(user_id) if isinstance(user_id, str) else None
        return bool(user and user_id not in {node_id, call_id}
            and user["author"].get("role") == "user" and only_child(user_id, call_id))

    @staticmethod
    def _check_superseded_original(document, conversation_id, parent_message_id, original_user):
        def reject(code):
            raise ConversationBindingError("original request cannot be superseded before send", code=code)
        if (not isinstance(document, dict) or document.get("conversation_id") != conversation_id
                or not isinstance(document.get("mapping"), dict) or not document["mapping"]
                or type(document.get("is_archived")) is not bool):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        mapping = document["mapping"]
        if any(not isinstance(node, dict) for node in mapping.values()):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        if original_user in mapping or any(isinstance(node.get("message"), dict)
                and node["message"].get("id") == original_user for node in mapping.values()):
            reject("CHAT_SUPERSEDE_ORIGINAL_FOUND")
        parent = mapping.get(parent_message_id) or {}
        message = parent.get("message") or {}
        if (not isinstance(message, dict) or not isinstance(message.get("author"), dict)):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        terminal = ((message.get("author") or {}).get("role") == "assistant"
            and message.get("status") == "finished_successfully" and message.get("end_turn") is True)
        if (document.get("current_node") != parent_message_id or message.get("id") != parent_message_id
                or not (terminal or ConversationBindingService._completed_image_tool_parent(mapping, parent_message_id))
                or parent.get("children") or any(node.get("parent") == parent_message_id for node in mapping.values())):
            reject("CHAT_SUPERSEDE_CURSOR_CHANGED")

    @staticmethod
    def _check_bound_unsent_retry_cursor(document, receipt, retry_parent_message_id, *, completed_turns=()):
        """Prove a fresh parent without treating a pre-send P as a late result."""
        def reject(code="CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"):
            raise ConversationBindingError("bound unsent retry cursor is unavailable", code=code)

        conversation_id = receipt.get("conversation_id")
        original_parent = receipt.get("parent_message_id")
        original_user = receipt.get("request_message_id")
        if (not all(isinstance(value, str) and value.strip() for value in (
                conversation_id, original_parent, original_user, retry_parent_message_id))
                or retry_parent_message_id == original_parent):
            reject()
        try:
            ConversationBindingService._check_superseded_original(
                document, conversation_id, retry_parent_message_id, original_user,
            )
        except ConversationBindingError as exc:
            if exc.code in {"CHAT_SUPERSEDE_ORIGINAL_FOUND", "CHAT_SUPERSEDE_CURSOR_CHANGED"}:
                reject()
            raise
        mapping = document["mapping"]
        reverse_children = {}
        for child_id, candidate in mapping.items():
            parent_id = candidate.get("parent") if isinstance(candidate, dict) else None
            if isinstance(parent_id, str) and parent_id:
                reverse_children.setdefault(parent_id, []).append(child_id)
        completed = {}
        users = set()
        for turn in completed_turns:
            if (not isinstance(turn, dict) or set(turn) != {
                    "request_id", "request_message_id", "request_parent_message_id", "parent_message_id", "content"}
                    or any(not isinstance(value, str) or not value.strip() for value in turn.values())
                    or turn["parent_message_id"] in completed or turn["request_message_id"] in users):
                reject()
            completed[turn["parent_message_id"]] = turn
            users.add(turn["request_message_id"])

        def previous(node_id):
            node = mapping.get(node_id)
            message = node.get("message") if isinstance(node, dict) else None
            parent_id = node.get("parent") if isinstance(node, dict) else None
            if (not isinstance(message, dict) or message.get("id") != node_id
                    or not isinstance(parent_id, str) or not parent_id or parent_id not in mapping
                    or node.get("children") != reverse_children.get(node_id, [])):
                reject()
            parent = mapping[parent_id]
            if (not isinstance(parent, dict) or parent.get("children") != [node_id]
                    or reverse_children.get(parent_id, []) != [node_id]):
                reject()
            return message, parent_id

        node_id, seen = retry_parent_message_id, set()
        used = []
        unmatched = False
        while node_id != original_parent:
            if node_id in seen:
                reject()
            seen.add(node_id)
            message, parent_id = previous(node_id)
            turn = completed.get(node_id)
            if turn is not None:
                if unmatched:
                    reject()
                content = message.get("content") or {}
                parts = content.get("parts")
                if ((message.get("author") or {}).get("role") != "assistant"
                        or message.get("status") != "finished_successfully" or message.get("end_turn") is not True
                        or explicit_final_channel(message) is False
                        or content.get("content_type") != "text" or not isinstance(parts, list)
                        or any(not isinstance(part, str) for part in parts)
                        or "".join(parts).strip() != turn["content"].strip()):
                    reject()
                # A completed final certifies this exact owned turn. Upstream
                # can retain an in_progress thoughts node before that final;
                # it does not authorize crossing any additional user/tool turn.
                node_id = parent_id
                while node_id != turn["request_message_id"]:
                    if node_id == original_parent or node_id in seen:
                        reject()
                    seen.add(node_id)
                    intermediate, node_id = previous(node_id)
                    if ((intermediate.get("author") or {}).get("role") != "assistant"
                            or intermediate.get("end_turn") is not False
                            or intermediate.get("status") not in {"in_progress", "finished_successfully"}
                            or (intermediate.get("content") or {}).get("content_type")
                               not in {"thoughts", "reasoning_recap"}):
                        reject()
                if node_id in seen:
                    reject()
                seen.add(node_id)
                user, parent_id = previous(node_id)
                if ((user.get("author") or {}).get("role") != "user"
                        or user.get("status") != "finished_successfully"
                        or parent_id != turn["request_parent_message_id"]):
                    reject()
                used.append(turn["request_id"])
            elif ((message.get("author") or {}).get("role") == "user"
                    or message.get("status") != "finished_successfully"):
                reject()
            else:
                unmatched = True
            node_id = parent_id
        if used and unmatched:
            reject()
        anchor = mapping.get(original_parent)
        anchor_message = anchor.get("message") if isinstance(anchor, dict) else None
        if (not isinstance(anchor_message, dict) or anchor_message.get("id") != original_parent
                or anchor.get("children") != reverse_children.get(original_parent, [])):
            reject()
        return {"conversation_id": conversation_id, "original_parent_message_id": original_parent,
                "retry_parent_message_id": retry_parent_message_id, "original_request_message_id": original_user,
                "completed_request_ids": used}

    @operation_budget(60.0)
    def bound_unsent_retry_cursor(self, receipt: dict[str, Any], *, completed_turns=None, request_ref=None) -> dict[str, Any]:
        """Read and prove a fresh retry cursor without submitting a message."""
        keys = ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                "conversation_id", "parent_message_id", "request_message_id")
        if any(not isinstance(receipt.get(key), str) or not receipt[key].strip() for key in keys):
            raise ConversationBindingError("bound unsent retry cursor is unavailable",
                                           code="CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE")
        binding_id = receipt["provider_binding_id"]
        if account_service.get_bound_account_identity(binding_id) != receipt["provider_account_identity"]:
            raise ConversationBindingError("provider account identity changed", code="CONVERSATION_BINDING_MISMATCH")
        started, retry_step = time.monotonic(), "token"
        try:
            token = account_service.get_bound_text_access_token(binding_id, model="auto")
            retry_step = "conversation_lock"
            with bounded_lock(account_service.conversation_binding_lock(binding_id, receipt["client_conversation_id"])):
                retry_step = "backend"
                backend = OpenAIBackendAPI(access_token=token)
                try:
                    retry_step = "conversation_read"
                    document = backend._get_conversation(receipt["conversation_id"])
                    retry_step = "chain_proof"
                    retry_parent = document.get("current_node") if isinstance(document, dict) else None
                    proof = self._check_bound_unsent_retry_cursor(
                        document, receipt, retry_parent,
                        completed_turns=completed_turns() if callable(completed_turns) else (),
                    )
                    return {key: receipt[key] for key in (
                        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id",
                    )} | {"parent_message_id": proof["retry_parent_message_id"]}
                finally:
                    try:
                        backend.close()
                    except Exception:
                        retry_step = "close"
                        raise
        except ConversationBindingError:
            # A received conversation that fails identity/branch validation is
            # a refusal, not a temporary transport failure.
            raise
        except Exception as exc:
            # The completion route runs before a child/request context exists.
            # Reuse the redacted failure logger so a pre-HTTP deadline is not
            # indistinguishable from a received upstream error. No DB writes.
            _log_bound_text_failure(exc, "cursor_read", request_ref=request_ref,
                                    retry_step=retry_step, elapsed_secs=time.monotonic() - started)
            transient = isinstance(exc, (TimeoutError, ConnectionError, RequestException)) or (
                isinstance(exc, UpstreamHTTPError)
                and (exc.status_code == 429 or 500 <= exc.status_code <= 599)
            )
            # This read runs before creating a child. It grants no retry or
            # send authority; callers still resolve the original's sole child.
            raise ConversationBindingError(
                "bound unsent retry cursor read is unavailable",
                code=("CHAT_BOUND_RETRY_READ_UNAVAILABLE" if transient
                      else "CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"),
            ) from exc

    @staticmethod
    def _incomplete_compact_successor_tail(backend, document, original):
        """Read one still-incomplete original branch without treating it as no-final.

        The saved observation is only an explicit-risk admission proof.  Both
        the initial read and the pre-send read must reproduce its identity and
        node observations exactly. A timestamp-only heartbeat is not progress;
        a late answer, measured progress, a branch change, or a different
        physical conversation tail prevents a second model POST.
        """
        from services.text_task_service import TextTaskService

        def reject(code="CHAT_SUPERSEDE_CURSOR_CHANGED"):
            raise ConversationBindingError("incomplete original branch changed", code=code)

        saved = TextTaskService._safe_result_observation(
            (original or {}).get(RESULT_OBSERVATION_FIELD), original or {})
        if saved is None:
            reject("CHAT_SUPERSEDE_INVALID")
        try:
            fresh = ConversationBindingService._read_text_request_result(backend, original, document=document)
        except ConversationBindingError as exc:
            if exc.code == "CONVERSATION_BINDING_UNAVAILABLE":
                reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
            reject()
        if fresh.get("status") == "succeeded":
            reject("CHAT_SUPERSEDE_ORIGINAL_FOUND")
        observation = TextTaskService._safe_result_observation(fresh.get(RESULT_OBSERVATION_FIELD), original)
        # ``upstream_updated_at`` is an upstream heartbeat, not evidence that
        # this branch made generation progress.  Keep the conversation and
        # request anchors plus the bounded node observation exact across both
        # guards, while allowing a timestamp-only refresh between them.
        observation_signature = ({
            "conversation_id": observation["conversation_id"],
            "request_message_id": observation["request_message_id"],
            "nodes": observation["nodes"],
        } if observation is not None else None)
        saved_signature = ({
            "conversation_id": saved["conversation_id"],
            "request_message_id": saved["request_message_id"],
            "nodes": saved["nodes"],
        })
        if (fresh.get("status") != "running"
                or fresh.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value
                or observation_signature is None or observation_signature != saved_signature
                or not isinstance(document, dict) or document.get("is_archived") is not False
                or document.get("conversation_id") != original.get("conversation_id")):
            reject()
        mapping, head = document.get("mapping"), document.get("current_node")
        if not isinstance(mapping, dict) or not isinstance(head, str) or not observation["nodes"]:
            reject()
        tail = observation["nodes"][-1]
        node = mapping.get(head)
        message = node.get("message") if isinstance(node, dict) else None
        # A completed thoughts segment is not a completed assistant turn.
        # Accept only that narrow leaf shape while the exact whole branch
        # above still proves REQUEST_RESULT_INCOMPLETE; final/code/tool tails
        # and later user turns cannot use this compatibility path.
        content = message.get("content") if isinstance(message, dict) else None
        thoughts = content.get("thoughts") if isinstance(content, dict) else None
        metadata = message.get("metadata") if isinstance(message, dict) else None
        metadata = metadata if isinstance(metadata, dict) else {}
        finished_thoughts = (isinstance(message, dict)
            and isinstance(message.get("author"), dict) and message["author"].get("role") == "assistant"
            and tail["status"] == "finished_successfully" and tail["end_turn"] is False
            and message.get("channel") in (None, "analysis") and message.get("recipient") in (None, "all")
            and metadata.get("channel") in (None, "analysis")
            and isinstance(content, dict) and content.get("content_type") == "thoughts"
            and isinstance(thoughts, list) and bool(thoughts)
            and all(isinstance(item, dict) and item.get("finished") is True for item in thoughts))
        partial_final = _strict_partial_text_final(message, head)
        if (head != tail["id"] or not (tail["status"] in _ACTIVE_TEXT_RESULT_STATUSES or finished_thoughts or partial_final)
                or tail["end_turn"] is not False or not isinstance(message, dict)
                or message.get("id") != head or node.get("children")
                or any(isinstance(item, dict) and item.get("parent") == head for item in mapping.values())):
            reject()
        return {"head": head, "observation": observation_signature}

    @staticmethod
    def _check_missing_node_model_retry(document, conversation_id, parent_message_id,
                                        root_user, rejected_user, retry_user):
        """Fence C beside an absent R -> P chain without treating R as no-final.

        The normal supersede check supplies the fixed terminal parent/current
        node proof for R.  P and C must also be absent by both mapping key and
        embedded message identity on the very same document.  Callers run this
        once before restoration and again at the final send preflight.
        """
        ConversationBindingService._check_superseded_original(
            document, conversation_id, parent_message_id, root_user,
        )
        mapping = document.get("mapping") if isinstance(document, dict) else None
        for user in (rejected_user, retry_user):
            if not ConversationBindingService._missing_successor_node_absent(mapping, user):
                raise ConversationBindingError("missing-node retry already appeared",
                                               code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
        # The two existing GETs must agree on more than a stable node ID. A
        # rewritten ancestor can keep `current_node` unchanged while changing
        # the context that C would extend. Fingerprint the complete validated
        # root-to-terminal branch; callers compare it before the POST without
        # adding another upstream read.
        branch, node_id, seen = [], parent_message_id, set()
        while True:
            if node_id in seen:
                raise ConversationBindingError("original conversation context is invalid",
                                               code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
            seen.add(node_id)
            node = mapping.get(node_id)
            if not isinstance(node, dict):
                raise ConversationBindingError("original conversation context is unavailable",
                                               code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
            message = node.get("message") if isinstance(node, dict) else None
            parent = node.get("parent")
            # Conversation mappings may start at a synthetic null-message
            # root. It is valid only as the final sentinel, never as an
            # intermediate part of the parent context.
            if message is None and parent is None:
                branch.append({"id": node_id, "parent": None, "children": node.get("children"),
                               "message": None})
                break
            if not isinstance(message, dict) or message.get("id") != node_id:
                raise ConversationBindingError("original conversation context is unavailable",
                                               code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
            if parent is not None and not isinstance(parent, str):
                raise ConversationBindingError("original conversation context is invalid",
                                               code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
            branch.append({"id": node_id, "parent": parent, "children": node.get("children"),
                           "message": message})
            if parent is None:
                break
            node_id = parent
        try:
            return hashlib.sha256(json.dumps(branch, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        except (TypeError, ValueError):
            raise ConversationBindingError("original conversation context is invalid",
                                           code="CHAT_SUPERSEDE_READ_UNAVAILABLE")

    @staticmethod
    def _no_final_successor_tail(document, original, *, phase=NoFinalGuardPhase.INITIAL_NO_FINAL_TAIL.value,
                                 following=None, archive=False):
        """Accept the unchanged original user leaf or completed code/tool context.

        The task service has already required a stopped no-final attempt and
        reserved its only successor. This does not prove upstream cancellation
        or erase the original UNKNOWN receipt.
        """
        def reject(reason):
            raise ConversationBindingError("original no-final branch cannot be continued",
                                           code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                                           no_final_guard={"phase": phase, "reason": reason})
        if not isinstance(document, dict) or document.get("conversation_id") != original.get("conversation_id"):
            reject(NoFinalGuardReason.CONVERSATION.value)
        if document.get("is_archived") is not False and not (archive and document.get("is_archived") is True):
            reject(NoFinalGuardReason.ARCHIVED.value)
        if not isinstance(document.get("mapping"), dict):
            reject(NoFinalGuardReason.MAPPING.value)
        mapping = document["mapping"]
        user = original.get("request_message_id")
        expected = original.get("request_parent_message_id") or original.get("_submission_parent_message_id")
        if not user or user not in mapping:
            reject(NoFinalGuardReason.MISSING_USER.value)
        if not expected:
            reject(NoFinalGuardReason.PARENT.value)
        if any(not isinstance(x, dict) for x in mapping.values()):
            reject(NoFinalGuardReason.MAPPING.value)
        children = {}
        for key, node in mapping.items():
            parent = node.get("parent")
            if parent is not None and not isinstance(parent, str):
                reject(NoFinalGuardReason.PARENT.value)
            children.setdefault(parent, []).append(key)
        node_id, seen, previous_role, context = user, set(), None, []
        while True:
            if node_id in seen:
                reject(NoFinalGuardReason.BRANCH.value)
            seen.add(node_id)
            node = mapping[node_id]
            message = node.get("message")
            if (not isinstance(message, dict) or message.get("id") != node_id
                    or not isinstance(message.get("author"), dict)):
                reject(NoFinalGuardReason.MAPPING.value)
            if message.get("status") != "finished_successfully":
                reject(NoFinalGuardReason.NODE_STATUS.value)
            role = message["author"].get("role")
            if node_id == user:
                if role != "user" or node.get("parent") != expected:
                    reject(NoFinalGuardReason.ROLE.value if role != "user" else NoFinalGuardReason.PARENT.value)
            elif role == "assistant":
                content = message.get("content")
                if (previous_role not in {"user", "tool"} or message.get("end_turn") is not False
                        or message.get("channel") not in {None, "analysis"}
                        or not isinstance(content, dict) or content.get("content_type") != "code"):
                    reject(NoFinalGuardReason.TOOL.value)
            elif role != "tool" or previous_role != "assistant" or message.get("end_turn") is True:
                reject(NoFinalGuardReason.TOOL.value)
            context.append(deepcopy({k: message.get(k) for k in
                ("id", "author", "recipient", "channel", "content", "status", "end_turn")}))
            next_nodes = children.get(node_id, [])
            if len(next_nodes) > 1 or (node.get("children") or []) != next_nodes:
                reject(NoFinalGuardReason.BRANCH.value)
            if following is not None and node_id == following.get("request_parent_message_id"):
                if role not in {"user", "tool"} or next_nodes != [following["request_message_id"]]:
                    reject(NoFinalGuardReason.BRANCH.value)
                return node_id, context
            if not next_nodes:
                if following is not None or (node_id != user and role != "tool") or document.get("current_node") != node_id:
                    reject(NoFinalGuardReason.ROLE.value if node_id != user and role != "tool"
                           else NoFinalGuardReason.CURRENT_NODE.value)
                return node_id, context
            previous_role, node_id = role, next_nodes[0]

    @classmethod
    def _gallery_recognition_prefix(cls, backend, document, chain, outgoing):
        """Verify the adopted answer and the sent or withdrawn third recognition step."""
        first, second, third = chain
        anchor = first["parent_message_id"]
        mapping = document.get("mapping") if isinstance(document, dict) else None
        if (not cls._missing_successor_node_absent(mapping, outgoing)
                or not _unique_review_ids(mapping, first["request_message_id"], anchor)
                or not _unique_review_ids(mapping, second["request_message_id"], third["request_message_id"])
                or not isinstance(mapping.get(anchor), dict)
                or mapping[anchor].get("children") != [second["request_message_id"]]
                or [k for k, v in mapping.items() if isinstance(v, dict) and v.get("parent") == anchor]
                    != [second["request_message_id"]]):
            raise ConversationBindingError("recognition branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
        saved = cls._read_text_request_result(backend, first, document=document)
        if (saved.get("status") != "succeeded" or saved.get("parent_message_id") != anchor
                or saved.get("content") != first["content"]):
            raise ConversationBindingError("recognition answer changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
        if third.get("status") == "cancelled":
            absent = (third["request_message_id"], outgoing)
            if (not cls._missing_successor_node_absent(mapping, absent[0])
                    or any(not isinstance(node, dict) or node.get("parent") in absent
                           or not isinstance(node.get("children", []), list)
                           or any(child in absent or child == second["request_message_id"] and key != anchor
                                  for child in node.get("children", []))
                           for key, node in mapping.items())):
                raise ConversationBindingError("withdrawn branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
            return ()
        return cls._no_final_successor_tail(document, second, following=third)[1]

    @classmethod
    def _gallery_recognition_tail(cls, backend, document, chain, outgoing):
        """The accepted answer and all sent attempts must form one unchanged branch."""
        prefix = cls._gallery_recognition_prefix(backend, document, chain, outgoing)
        last = chain[1] if chain[2].get("status") == "cancelled" else chain[2]
        head, tail = cls._no_final_successor_tail(document, last)
        return head, prefix, tail

    @classmethod
    def check_gallery_handoff(cls, original, *, recover=False):
        """One read of the original binding. Never refresh, create a session or send."""
        binding, identity = original["provider_binding_id"], original["provider_account_identity"]
        interrupted = None

        def reject():
            raise ConversationBindingError("gallery source unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from None

        try:
            with bounded_lock(account_service.conversation_binding_lock(binding, original["client_conversation_id"])):
                account = account_service.inspect_bound_chat_for_watch(binding, identity, original["model"])
                if account["reason"] != "ready" or not account["revision"]:
                    reject()
                token = account_service._bound_chat_token_for_watch(binding, identity, account["revision"])
                if not token:
                    reject()
                backend = OpenAIBackendAPI(access_token=token)
                try:
                    try:
                        doc = backend._get_conversation(original["conversation_id"],
                                                        deadline_monotonic=current_operation_deadline.get())
                    except (TimeoutError, ConnectionError, RequestException, UpstreamHTTPError) as exc:
                        # Only an interrupted original conversation GET can arm a retry.
                        # Verification, credentials and attachment errors remain refusals.
                        if (not recover or isinstance(exc, AccountRequestDeadlineExceeded)
                                or account_service.inspect_bound_chat_for_watch(binding, identity, original["model"]) != account):
                            reject()
                        interrupted = cls._scan_read_failed(cause=exc)
                        raise interrupted from None
                    if account_service.inspect_bound_chat_for_watch(binding, identity, original["model"]) != account:
                        reject()
                    if recover:
                        result = cls._read_text_request_result(backend, original, document=doc)
                        if account_service.inspect_bound_chat_for_watch(binding, identity, original["model"]) != account:
                            reject()
                        return result
                    cls._gallery_source_state(doc, original)
                finally:
                    backend.close()
        except ConversationBindingError as exc:
            if exc is interrupted or exc.code in {"CHAT_GALLERY_SOURCE_MESSAGE_PRESENT", "CHAT_GALLERY_SOURCE_MESSAGE_AMBIGUOUS"}:
                raise
            reject()
        except (KeyError, TypeError, AttributeError, ValueError, RuntimeError, OSError,
                RequestException, UpstreamHTTPError):
            reject()

    @staticmethod
    def _gallery_source_state(doc, original, *, recover=False):
        """A is frozen locally. The old physical branch no longer selects the new turn."""
        def pending():
            raise ConversationBindingError("gallery read pending", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")

        def ambiguous():
            raise ConversationBindingError("gallery message ambiguous", code="CHAT_GALLERY_SOURCE_MESSAGE_AMBIGUOUS")

        mapping = doc.get("mapping") if isinstance(doc, dict) else None
        if (not isinstance(mapping, dict) or not mapping or doc.get("conversation_id") != original["conversation_id"]
                or not isinstance(doc.get("current_node"), str) or doc["current_node"] not in mapping
                or type(doc.get("is_archived")) is not bool):
            pending()
        outgoing = original["request_message_id"]
        present = active = referenced = False
        for key, node in mapping.items():
            if (not isinstance(key, str) or not key.strip() or not isinstance(node, dict)
                    or "message" not in node or not isinstance(node.get("children", []), list)):
                pending()
            if node.get("id", key) != key:
                ambiguous()
            message = node.get("message")
            referenced |= node.get("parent") == outgoing or outgoing in node.get("children", [])
            if message is None and not node.get("parent") and key not in (outgoing, doc["current_node"]):
                continue  # Structural root.
            if (not isinstance(message, dict) or not isinstance(message.get("status"), str)
                    or not message["status"].strip()):
                pending()
            if message.get("id") != key:
                ambiguous()
            if key == outgoing:
                if not isinstance(message.get("author"), dict) or message["author"].get("role") != "user":
                    ambiguous()
                present = True
            if message["status"].strip().lower() in _ACTIVE_TEXT_RESULT_STATUSES:
                # Only the direct current assistant can be the original under observation.
                active |= not (recover and key == doc["current_node"] and node.get("parent") == outgoing
                               and message["status"] == "in_progress" and message.get("end_turn") is False
                               and isinstance(message.get("author"), dict)
                               and message["author"].get("role") == "assistant")
        if recover:
            if not present or active:
                pending()
            return
        if present:
            raise ConversationBindingError("original gallery message present", code="CHAT_GALLERY_SOURCE_MESSAGE_PRESENT")
        if referenced:
            ambiguous()
        if active:
            pending()

    @staticmethod
    def _native_no_final_prefix(document, conversation_id, prefix):
        """Verify the immutable R -> P(absent) -> N prefix beside N's live tail.

        N is a real submitted user node, so this is intentionally not the
        missing-successor fence.  It proves the root path still reaches N's
        recorded actual parent with no late R branch or P node.
        """
        def reject(code="CHAT_SUPERSEDE_CURSOR_CHANGED"):
            raise ConversationBindingError("native no-final prefix changed", code=code)
        if not isinstance(prefix, dict) or not isinstance(document, dict):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        root_user = prefix.get("root_request_message_id")
        root_parent = prefix.get("root_parent_message_id")
        rejected_user = prefix.get("rejected_request_message_id")
        native_user = prefix.get("native_request_message_id")
        native_parent = prefix.get("native_parent_message_id")
        if (not all(isinstance(value, str) and value for value in (
                root_user, root_parent, rejected_user, native_user, native_parent))
                or len({root_user, rejected_user, native_user}) != 3
                or document.get("conversation_id") != conversation_id
                or document.get("is_archived") is not False):
            reject()
        mapping = document.get("mapping")
        if not isinstance(mapping, dict):
            reject("CHAT_SUPERSEDE_READ_UNAVAILABLE")
        if not ConversationBindingService._missing_successor_node_absent(mapping, rejected_user):
            reject("CHAT_SUPERSEDE_ORIGINAL_FOUND")
        if native_user not in mapping or native_parent not in mapping or root_user not in mapping:
            reject()
        children = {}
        for key, node in mapping.items():
            if not isinstance(node, dict):
                reject()
            parent = node.get("parent")
            if parent is not None and not isinstance(parent, str):
                reject()
            children.setdefault(parent, []).append(key)
        node_id, seen, previous_role, context = root_user, set(), None, []
        while True:
            if node_id in seen or node_id not in mapping:
                reject()
            seen.add(node_id)
            node = mapping[node_id]
            message = node.get("message")
            if (not isinstance(message, dict) or message.get("id") != node_id
                    or not isinstance(message.get("author"), dict)
                    or message.get("status") != "finished_successfully"):
                reject()
            role = message["author"].get("role")
            if node_id == root_user:
                if role != "user" or node.get("parent") != root_parent:
                    reject()
            elif role == "assistant":
                content = message.get("content")
                if (previous_role not in {"user", "tool"} or message.get("end_turn") is not False
                        or message.get("channel") not in {None, "analysis"}
                        or not isinstance(content, dict) or content.get("content_type") != "code"):
                    reject()
            elif role != "tool" or previous_role != "assistant" or message.get("end_turn") is True:
                reject()
            context.append(deepcopy({key: message.get(key) for key in
                ("id", "author", "recipient", "channel", "content", "status", "end_turn")}))
            next_nodes = children.get(node_id, [])
            if len(next_nodes) != 1 or (node.get("children") or []) != next_nodes:
                reject()
            if node_id == native_parent:
                if role not in {"user", "tool"} or next_nodes[0] != native_user:
                    reject()
                return context
            previous_role, node_id = role, next_nodes[0]

    @staticmethod
    def _check_missing_successor_no_final(document, conversation_id, predecessor,
                                          original_successor_user, replacement_user, expected_tail, *,
                                          phase=NoFinalGuardPhase.INITIAL_NO_FINAL_TAIL.value):
        """Fence a resend beside a stopped no-final successor.

        The predecessor's proved tool chain supplies the live tail.  The
        frozen request root remains input-identity evidence; the outbound
        payload uses the freshly verified live tail.  Neither proves a late
        original successor or a prior resend is absent.
        """
        mapping = document.get("mapping") if isinstance(document, dict) else None
        if not isinstance(mapping, dict):
            raise ConversationBindingError("missing-successor conversation unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
        if not ConversationBindingService._missing_successor_node_absent(mapping, original_successor_user):
            raise ConversationBindingError("original successor appeared", code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
        ConversationBindingService._check_missing_successor_replacement_absent(document, replacement_user)
        tail, context = ConversationBindingService._no_final_successor_tail(document, predecessor, phase=phase)
        if document.get("conversation_id") != conversation_id or tail != expected_tail:
            raise ConversationBindingError(
                "original no-final cursor changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                no_final_guard={"phase": NoFinalGuardPhase.CONTEXT_CHANGED.value,
                                "reason": NoFinalGuardReason.CURRENT_NODE.value},
            )
        return tail, context

    @staticmethod
    def _missing_successor_node_absent(mapping, message_id):
        return (isinstance(mapping, dict) and isinstance(message_id, str) and bool(message_id)
                and message_id not in mapping and not any(
                    isinstance(node, dict) and isinstance(node.get("message"), dict)
                    and node["message"].get("id") == message_id for node in mapping.values()
                ))

    @staticmethod
    def _check_missing_successor_replacement_absent(document, replacement_user):
        mapping = document.get("mapping") if isinstance(document, dict) else None
        if not ConversationBindingService._missing_successor_node_absent(mapping, replacement_user):
            raise ConversationBindingError("replacement successor already appeared", code="CHAT_SUPERSEDE_CURSOR_CHANGED")

    @staticmethod
    def _check_rejected_question(document, prior, outgoing_id, previous_text):
        """Only a known, childless assistant tail can accept the shorter question.

        checked_both records a lookup, not its result. Check the document
        again at POST, including unlinked references to either old user ID.
        """
        users = (prior["request_message_id"], prior["_missing_successor_resume"]["request_message_id"])
        ConversationBindingService._check_clarification_tail(document, prior, outgoing_id, previous_text, users)

    @staticmethod
    def _check_clarification_tail(document, prior, outgoing_id, previous_text, users):
        parent = prior.get("_submission_parent_message_id") or prior["parent_message_id"]
        def refuse():
            raise ConversationBindingError("clarification branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
        if (not isinstance(document, dict) or document.get("is_archived") is not False
                or not outgoing_id or not users or len({*users, parent, outgoing_id}) != len(users) + 2):
            refuse()
        for user in users:
            ConversationBindingService._check_superseded_original(document, prior["conversation_id"], parent, user)
        mapping = document["mapping"]
        message = mapping[parent]["message"]
        content, metadata = message.get("content"), message.get("metadata") or {}
        parts = content.get("parts") if isinstance(content, dict) else None
        if (not isinstance(previous_text, str) or not previous_text.strip()
                or not isinstance(parts, list) or not all(isinstance(s, str) for s in parts)
                or "".join(parts).strip() != previous_text.strip() or content.get("content_type") != "text"
                or not isinstance(metadata, dict) or metadata.get("is_visually_hidden_from_conversation")
                or message.get("recipient") not in (None, "all") or explicit_final_channel(message) is False
                or message["author"].get("role") != "assistant" or message.get("end_turn") is not True
                or message.get("status") != "finished_successfully"
                or not _unique_review_ids(mapping, parent, outgoing_id)
                or outgoing_id in mapping):
            refuse()
        ids = (*users, outgoing_id)
        for node in mapping.values():
            children = node.get("children", [])
            if (not isinstance(children, list) or node.get("parent") in ids
                    or any(not isinstance(child, str) or child in ids for child in children)):
                refuse()

    @classmethod
    def _clarification_user_absent(cls, mapping, user):
        return cls._missing_successor_node_absent(mapping, user) and all(
            isinstance(node, dict) and node.get("parent") != user
            and isinstance(node.get("children", []), list) and user not in node.get("children", [])
            for node in mapping.values())

    @classmethod
    def _question_preflight(cls, backend, document, body):
        """Use one fresh tree for both refused IDs and the still-unused shorter form."""
        prior = body["_missing_successor_original_receipt"]
        outgoing = body["_missing_successor_attempt_message_id"]
        first = prior["request_message_id"]
        second = prior["_missing_successor_resume"]["request_message_id"]
        mapping = document.get("mapping") if isinstance(document, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ConversationBindingError("clarification unavailable", code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
        cls._check_missing_successor_replacement_absent(document, outgoing)
        for selected, other in ((first, second), (second, first)):
            if cls._missing_successor_node_absent(mapping, selected):
                continue
            if (not cls._clarification_user_absent(mapping, outgoing)
                    or not cls._clarification_user_absent(mapping, other)):
                raise ConversationBindingError("clarification branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
            result = cls._late_clarification_result(backend, document, {**prior, "request_message_id": selected}, other)
            if result is not None:
                return {**result, "_missing_successor_result_source": "original" if selected == first else "previous"}
            raise ConversationBindingError("prior clarification present", code=(
                "CHAT_SUPERSEDE_ORIGINAL_FOUND" if selected == first else "CHAT_SUPERSEDE_REPLACEMENT_FOUND"))
        cls._check_rejected_question(document, prior, outgoing, body["_rejected_question_parent"])
        return None

    @staticmethod
    def _check_advanced_session_document(backend, document, original, proof):
        """Recheck the old discussion without moving or restoring its cursor."""
        def reject():
            raise ConversationBindingError("advanced original conversation changed",
                                           code="CHAT_ADVANCED_SESSION_CHANGED")
        if (not isinstance(proof, dict) or proof.get("protocol") != "advanced-session-successor-v1"
                or not isinstance(document, dict) or document.get("is_archived") is not False
                or document.get("conversation_id") != proof.get("original_conversation_id")
                or document.get("current_node") != proof.get("original_head_message_id")
                or any(original.get(field) != proof.get(proof_field) for field, proof_field in (
                    ("request_id", "original_request_id"),
                    ("request_message_id", "original_request_message_id"),
                    ("provider_binding_id", "original_binding_id"),
                    ("provider_account_identity", "original_account_identity"),
                    ("conversation_id", "original_conversation_id")))):
            reject()
        fresh = ConversationBindingService._read_text_request_result(backend, original, document=document)
        expected = proof.get("completed_successor_evidence")
        actual = fresh.get(COMPLETED_SUCCESSOR_EVIDENCE_FIELD)
        if (fresh.get("status") != "unknown"
                or fresh.get("recovery_reason") != TextRecoveryReason.REQUEST_CONVERSATION_ADVANCED.value
                or fresh.get("content") or not isinstance(expected, dict) or not isinstance(actual, dict)
                or {k: v for k, v in actual.items() if k != "observed_at"}
                   != {k: v for k, v in expected.items() if k != "observed_at"}):
            reject()

    def complete_text(self, body: dict[str, Any], *, on_cursor=None) -> dict[str, Any]:
        binding_id = str(body.get("provider_binding_id") or "").strip()
        account_identity = str(body.get("provider_account_identity") or "").strip()
        client_conversation_id = str(body.get("client_conversation_id") or "").strip()
        conversation_id = str(body.get("conversation_id") or "").strip()
        parent_message_id = str(body.get("parent_message_id") or "").strip()
        requested_identity = body.get("_requested_account_identity")
        if body.get("_requested_account_ref") and not requested_identity:
            raise ConversationBindingError("account selection has no durable identity", code="CHAT_ACCOUNT_SELECTION_CONFLICT")
        if requested_identity and account_identity and requested_identity != account_identity:
            raise ConversationBindingError("account selection conflicts with binding", code="CHAT_ACCOUNT_SELECTION_CONFLICT")
        model = str(body.get("model") or "auto").strip() or "auto"
        image_model = str(body.get("image_model") or "gpt-image-2").strip() or "gpt-image-2"
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ConversationBindingError(
                "conversation messages are required",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )
        if not client_conversation_id:
            raise ConversationBindingError(
                "client_conversation_id is required",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )
        if binding_id:
            if not account_identity:
                raise ConversationBindingError(
                    "provider account identity is required for a bound account",
                    code="CONVERSATION_BINDING_CONTRACT_INVALID",
                )
            if bool(conversation_id) != bool(parent_message_id):
                raise ConversationBindingError(
                    "conversation continuation requires conversation_id and parent_message_id",
                    code="CONVERSATION_BINDING_CONTRACT_INVALID",
                )
            try:
                authoritative_identity = account_service.get_bound_account_identity(binding_id)
            except RuntimeError as exc:
                raise ConversationBindingError(str(exc)) from exc
            if authoritative_identity != account_identity:
                raise ConversationBindingError(
                    "provider account identity changed",
                    code="CONVERSATION_BINDING_MISMATCH",
                )
        elif conversation_id or parent_message_id:
            raise ConversationBindingError(
                "upstream cursor requires provider_binding_id",
                code="CONVERSATION_BINDING_CONTRACT_INVALID",
            )
        else:
            try:
                if body.get("_text_only_binding") is True:
                    binding_id, account_identity = account_service.create_text_conversation_binding(
                        text_model=model,
                        **({"requested_account_identity": requested_identity} if requested_identity else {}),
                    )
                else:
                    if requested_identity:
                        raise ConversationBindingError("account selection requires ordinary text binding", code="CHAT_ACCOUNT_SELECTION_CONFLICT")
                    binding_id, account_identity, image_token = account_service.create_conversation_binding(
                        image_model=image_model, text_model=model
                    )
                    account_service.release_image_slot(image_token)
            except RuntimeError as exc:
                raise ConversationBindingError(str(exc)) from exc

        if requested_identity and account_identity != requested_identity:
            raise ConversationBindingError("selected account changed", code="CHAT_ACCOUNT_SELECTION_CONFLICT")
        if on_cursor:
            on_cursor({"provider_binding_id": binding_id, "provider_account_identity": account_identity,
                       "client_conversation_id": client_conversation_id,
                       **({"conversation_id": conversation_id, "parent_message_id": parent_message_id} if conversation_id else {})})
        try:
            access_token = account_service.get_bound_text_access_token(
                binding_id,
                model=model,
                for_message=True,
                **({"requested_account_identity": requested_identity} if requested_identity else {}),
            )
        except RuntimeError as exc:
            raise ConversationBindingError(str(exc)) from exc

        # Backend construction only creates this request's in-memory session
        # and pacing binding; it does not open an upstream request.  Keep the
        # cursor checks and every transport operation under the conversation
        # lock, but do not make another continuation wait for local setup.
        context = current_request.get()
        backend_started_at = time.monotonic()
        backend = OpenAIBackendAPI(access_token=access_token)
        record_timing = getattr(context, "record_attempt_timing", None)
        if callable(record_timing):
            try:
                record_timing(backend_construct_secs=max(0.0, time.monotonic() - backend_started_at))
            except Exception:
                pass  # Optional diagnostics never affect a continuation.
        binding_lock_requested_at = time.monotonic()
        with ExitStack() as binding_locks, closing(backend):
            lock_keys = {(binding_id, client_conversation_id)}
            advanced_original = body.get("_advanced_session_original")
            gallery_source = getattr(context, "gallery_handoff_original", None)
            if gallery_source:
                if conversation_id or account_identity != gallery_source["provider_account_identity"]:
                    raise ConversationBindingError("gallery target changed", code="CHAT_ACCOUNT_HANDOFF_INVALID")
                lock_keys.add((gallery_source["provider_binding_id"], gallery_source["client_conversation_id"]))
            if advanced_original:
                if account_identity != advanced_original.get("provider_account_identity"):
                    raise ConversationBindingError("advanced successor account changed",
                                                   code="CHAT_ADVANCED_SESSION_CHANGED")
                lock_keys.add((advanced_original["provider_binding_id"], advanced_original["client_conversation_id"]))
            for lock_binding, lock_client in sorted(lock_keys):
                lock = account_service.conversation_binding_lock(lock_binding, lock_client)
                binding_locks.enter_context(bounded_lock(lock, stop_preparation=True))
            if callable(record_timing):
                try:
                    record_timing(binding_lock_wait_secs=max(0.0, time.monotonic() - binding_lock_requested_at))
                except Exception:
                    pass  # Optional diagnostics never affect a continuation.
            backend.retain_bound_conversation = True
            backend.text_request_message_id = str(body.get("_request_message_id") or "")
            # WS continuation is a text-only result-consumption feature.  The
            # same retained binding flag is also used by image paths.
            backend.text_stream_handoff_enabled = (
                body.get("_route", "chat") == "chat" and body.get("_operation", "text") == "text"
            )
            if (body.get("_public_session_ref") or body.get("_supersedes_request_message_id")
                    or advanced_original or body.get("product_work") is not None):
                backend.text_cursor_callback = on_cursor
            def check_supersession(document):
                user = body["_supersedes_request_message_id"]
                previous = getattr(context, "confirmed_terminal_original", None)
                if not isinstance(previous, dict):
                    return self._check_superseded_original(document, conversation_id, parent_message_id, user)
                # The private continuation was registered against a completed
                # empty reply. Its user node must be present on both reads.
                # A missing-node replacement requires the opposite evidence.
                def reject():
                    raise ConversationBindingError("confirmed empty turn changed",
                                                   code="CHAT_TERMINAL_EMPTY_UNVERIFIED")
                mapping = document.get("mapping") if isinstance(document, dict) else None
                prior = previous.get("request_parent_message_id") or previous.get("_submission_parent_message_id")
                if (not isinstance(mapping, dict) or document.get("is_archived") is not False
                        or document.get("conversation_id") != conversation_id
                        or document.get("current_node") != parent_message_id
                        or previous.get("request_message_id") != user
                        or not _unique_review_ids(mapping, user, parent_message_id)
                        or not isinstance(mapping.get(user), dict)
                        or (prior and mapping[user].get("parent") != prior)
                        or not self._missing_successor_node_absent(mapping, backend.text_request_message_id)
                        or not isinstance(mapping.get(parent_message_id), dict)
                        or mapping[parent_message_id].get("children")
                        or any(not isinstance(node, dict) or node.get("parent") == parent_message_id
                               for node in mapping.values())):
                    reject()
                saved = previous[TURN_END_EVIDENCE_FIELD]
                fresh = self._read_text_request_result(backend, previous, document=document)
                ended = fresh.get(TURN_END_EVIDENCE_FIELD) or {}
                empty = fresh.get("_empty_reply_evidence") or {}
                if (fresh.get("status") != "unknown"
                        or fresh.get("recovery_reason") != TextRecoveryReason.REQUEST_RESULT_TERMINAL_EMPTY.value
                        or fresh.get("content") or saved["final_message_id"] != parent_message_id
                        or empty.get("retry_parent_message_id") != parent_message_id
                        or any(saved[k] != ended.get(k) or saved[k] != empty.get(k)
                               for k in ("conversation_id", "request_message_id", "final_message_id"))):
                    reject()

            missing_no_final_context = None
            rejected_context = None
            verified_original = None
            native_no_final_prefix_context = None
            missing_node_context = None
            incomplete_context = None
            if advanced_original:
                def check_advanced_session(send=None):
                    try:
                        if account_service.get_bound_account_identity(advanced_original["provider_binding_id"]) != account_identity:
                            raise ConversationBindingError("advanced source account changed",
                                                           code="CHAT_ADVANCED_SESSION_CHANGED")
                        options = {"_send": send} if send is not None else {}
                        fresh = backend._get_conversation(advanced_original["conversation_id"], **options)
                        self._check_advanced_session_document(backend, fresh, advanced_original, body.get("_advanced_session"))
                    except ConversationBindingError:
                        raise
                    except Exception as exc:
                        raise ConversationBindingError("advanced original read unavailable",
                                                       code="CHAT_ADVANCED_SESSION_READ_UNAVAILABLE") from exc
                backend.text_pre_send_check = check_advanced_session
            elif gallery_source:
                def check_gallery_source(send=None, *, initial=False):
                    if account_service.get_bound_account_identity(gallery_source["provider_binding_id"]) != account_identity:
                        raise ConversationBindingError("gallery account changed", code="CHAT_ACCOUNT_HANDOFF_INVALID")
                    try:
                        fresh = backend._get_conversation(gallery_source["conversation_id"], _send=send)
                    except (RuntimeError, OSError, ValueError, RequestException, UpstreamHTTPError) as exc:
                        raise ConversationBindingError("gallery read unavailable",
                                                       code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                    if gallery_source.get("_length_transfer"):
                        from services.listing_program import _clarification_users
                        outgoing = backend.text_request_message_id
                        users = _clarification_users(gallery_source)
                        result = self._only_late_clarification(backend, fresh, gallery_source, users, outgoing)
                        if result:
                            context.late_clarification = result
                            raise ConversationBindingError("clarification found", code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
                        self._check_clarification_tail(fresh, gallery_source, outgoing,
                            gallery_source["_length_transfer"]["messages"][-2]["content"], users)
                    elif gallery_source.get("_gallery_continuation"):
                        self._no_final_successor_tail(fresh, gallery_source)
                    else:
                        self._gallery_source_state(fresh, gallery_source)
                    context.gallery_handoff_checked = not initial
                backend.text_pre_send_check = check_gallery_source
            elif getattr(context, "gallery_recognition_chain", None):
                def gallery_tail(document):
                    return self._gallery_recognition_tail(backend, document, context.gallery_recognition_chain,
                                                          backend.text_request_message_id)

                def check_gallery(send):
                    try:
                        fresh = backend._get_conversation(conversation_id, _send=send)
                    except Exception as exc:
                        raise ConversationBindingError("recognition read unavailable",
                                                       code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                    if gallery_tail(fresh) != gallery_context:
                        raise ConversationBindingError("recognition branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                    context.gallery_preflight = (context.gallery_recognition_chain, gallery_context[0],
                                                 backend.text_request_parent_message_id, backend.text_request_message_id)
                backend.text_pre_send_check = check_gallery
            elif body.get("_supersedes_request_message_id"):
                def check_original(send):
                    nonlocal missing_node_context, verified_original
                    try:
                        fresh = backend._get_conversation(conversation_id, _send=send)
                    except Exception as exc:
                        raise ConversationBindingError("original conversation read is temporarily unavailable",
                                                       code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                    if "_rejected_question_parent" in body:
                        verified_original = self._question_preflight(backend, fresh, body)
                        if verified_original is not None:
                            raise ConversationBindingError("clarification answered", code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
                    elif rejected_context:
                        self._check_missing_successor_replacement_absent(fresh, backend.text_request_message_id)
                        original = body["_missing_successor_original_receipt"]
                        result = self._read_text_request_result(backend, original, document=fresh)
                        if (result.get("status") == "succeeded"
                                or result.get("recovery_reason") == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value):
                            # Stop before POST. Keep the exact completed answer from
                            # this read, or follow the original if it is still running.
                            if result.get("status") == "succeeded":
                                verified_original = result
                            raise ConversationBindingError("original screen answered", code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
                        if self._no_final_successor_tail(fresh, original) != rejected_context:
                            raise ConversationBindingError("rejected screen changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                    elif body.get("_missing_node_retry_root_request_message_id"):
                        fresh_context = self._check_missing_node_model_retry(
                            fresh, conversation_id, parent_message_id,
                            body["_missing_node_retry_root_request_message_id"],
                            body["_supersedes_request_message_id"], backend.text_request_message_id,
                        )
                        if fresh_context != missing_node_context:
                            raise ConversationBindingError("original missing-node context changed",
                                                           code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                    elif body.get("_missing_successor_no_final_predecessor"):
                        if self._check_missing_successor_no_final(
                                fresh, conversation_id, body["_missing_successor_no_final_predecessor"],
                                body["_supersedes_request_message_id"], backend.text_request_message_id,
                                body["_missing_successor_expected_tail"],
                                phase=NoFinalGuardPhase.PRE_SEND_NO_FINAL_TAIL.value) != missing_no_final_context:
                            raise ConversationBindingError(
                                "original no-final cursor changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                                no_final_guard={"phase": NoFinalGuardPhase.CONTEXT_CHANGED.value,
                                                "reason": NoFinalGuardReason.CURRENT_NODE.value},
                            )
                    elif body.get("_native_no_final_prefix"):
                        if self._native_no_final_prefix(
                                fresh, conversation_id, body["_native_no_final_prefix"]) != native_no_final_prefix_context:
                            raise ConversationBindingError("native no-final prefix changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                        if self._no_final_successor_tail(
                                fresh, body["_supersedes_no_final_original"],
                                phase=NoFinalGuardPhase.PRE_SEND_NO_FINAL_TAIL.value) != no_final_context:
                            raise ConversationBindingError(
                                "original no-final cursor changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                                no_final_guard={"phase": NoFinalGuardPhase.CONTEXT_CHANGED.value,
                                                "reason": NoFinalGuardReason.CURRENT_NODE.value},
                            )
                    elif body.get("_supersedes_no_final_original"):
                        if self._no_final_successor_tail(
                                fresh, body["_supersedes_no_final_original"],
                                phase=NoFinalGuardPhase.PRE_SEND_NO_FINAL_TAIL.value) != no_final_context:
                            raise ConversationBindingError(
                                "original no-final cursor changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                                no_final_guard={"phase": NoFinalGuardPhase.CONTEXT_CHANGED.value,
                                                "reason": NoFinalGuardReason.CURRENT_NODE.value},
                            )
                    elif body.get("_supersedes_incomplete_original"):
                        fresh_context = self._incomplete_compact_successor_tail(
                            backend, fresh, body["_supersedes_incomplete_original"],
                        )
                        if fresh_context != incomplete_context:
                            raise ConversationBindingError(
                                "incomplete original branch changed", code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                            )
                    else:
                        check_supersession(fresh)
                        if body.get("_missing_successor_attempt_message_id"):
                            self._check_missing_successor_replacement_absent(
                                fresh, body["_missing_successor_attempt_message_id"],
                            )
                    if fresh["is_archived"]:
                        raise ConversationBindingError("original conversation restore is unconfirmed",
                                                       code="CHAT_SUPERSEDE_READ_UNAVAILABLE")
                backend.text_pre_send_check = check_original
            elif body.get("_bound_unsent_retry_original"):
                def check_unsent_document(document):
                    resolve = body.get("_bound_unsent_retry_completed_turns")
                    turns = resolve() if callable(resolve) else []
                    proof = self._check_bound_unsent_retry_cursor(
                        document, body["_bound_unsent_retry_original"], parent_message_id,
                        completed_turns=turns,
                    )
                    context = current_request.get()
                    if context is not None:
                        context._bound_unsent_completed_turns = [
                            turn for turn in turns if turn["request_id"] in proof["completed_request_ids"]]

                def check_bound_unsent_retry(send):
                    original = body["_bound_unsent_retry_original"]
                    try:
                        fresh = backend._get_conversation(conversation_id, _send=send)
                        check_unsent_document(fresh)
                    except ConversationBindingError:
                        raise
                    except Exception as exc:
                        raise ConversationBindingError("bound unsent retry cursor changed",
                                                       code="CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE") from exc
                    if fresh.get("is_archived"):
                        raise ConversationBindingError("original conversation restore is unconfirmed",
                                                       code="CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE")
                backend.text_pre_send_check = check_bound_unsent_retry
            elif body.get("_failed_retry_original"):
                def check_failed_retry(send):
                    from services.generation_completion import retry_cursor, retry_evidence
                    original = body["_failed_retry_original"]
                    try:
                        fresh = backend._get_conversation(conversation_id, _send=send)
                        current, saved = retry_cursor(fresh, original), retry_evidence(original)
                    except Exception as exc:
                        raise ConversationBindingError("original retry read unavailable",
                                                       code="COMPLETION_ORIGINAL_READ_UNAVAILABLE") from exc
                    if not current or not saved or any(current[k] != saved[k] for k in (
                            "conversation_id", "request_message_id", "retry_parent_message_id")):
                        raise ConversationBindingError("original retry branch changed",
                                                       code="COMPLETION_ORIGINAL_CURSOR_UNCONFIRMED")
                backend.text_pre_send_check = check_failed_retry
            elif body.get("_empty_retry_original"):
                def check_empty_retry(send):
                    from services.text_task_service import TextTaskService
                    original = body["_empty_retry_original"]
                    try:
                        fresh_document = backend._get_conversation(conversation_id, _send=send)
                        fresh = self._read_text_request_result(backend, original, document=fresh_document)
                    except Exception as exc:
                        raise ConversationBindingError("empty-response original read unavailable",
                                                       code="CHAT_TERMINAL_EMPTY_READ_UNAVAILABLE") from exc
                    if (fresh_document.get("is_archived") is True or not TextTaskService._fresh_terminal_empty_continuation(
                            original, body["_empty_retry_receipt"], fresh)):
                        raise ConversationBindingError("empty-response retry cursor changed",
                                                       code="CHAT_TERMINAL_EMPTY_UNVERIFIED")
                backend.text_pre_send_check = check_empty_retry
            failure_phase = "stream_open"
            try:
                if advanced_original:
                    # The new conversation has no upstream cursor yet. Its
                    # source discussion must still match both here and at POST.
                    check_advanced_session()
                elif gallery_source:
                    check_gallery_source(initial=True)
                    if gallery_source.get("_length_transfer"):
                        from services.listing_uploads import prepare
                        backend.listing_upload = prepare(context, gallery_source, account_identity, binding_id,
                                                         client_conversation_id, backend.text_request_message_id,
                                                         access_token)
                # All bound text consumers can resume an archived Chat. The
                # public-session flag describes a client protocol, not whether
                # the original upstream conversation needs restoring.
                if conversation_id:
                    try:
                        document = backend._get_conversation(conversation_id)
                    except Exception as exc:
                        raise ConversationBindingError("original conversation read is temporarily unavailable",
                                                       code=("CHAT_SUPERSEDE_READ_UNAVAILABLE" if body.get("_supersedes_request_message_id")
                                                             else "CHAT_ARCHIVE_RESTORE_UNCONFIRMED")) from exc
                    if getattr(context, "gallery_recognition_chain", None):
                        gallery_context = gallery_tail(document)
                        parent_message_id = gallery_context[0]
                        if on_cursor:
                            on_cursor({"request_parent_message_id": parent_message_id})
                    elif body.get("_supersedes_request_message_id"):
                        prior = body.get("_missing_successor_original_receipt")
                        if "_rejected_question_parent" in body:
                            result = self._question_preflight(backend, document, body)
                            if result is not None:
                                return result
                        elif prior:
                            # A late result for the original submitted
                            # successor wins over the reserved resend.  The
                            # service keeps both message IDs; do not turn a
                            # present-but-incomplete original branch into a
                            # second model POST.
                            try:
                                prior_result = self._read_text_request_result(backend, prior, document=document)
                            except ConversationBindingError as exc:
                                if getattr(exc, "recovery_reason", None) != TextRecoveryReason.REQUEST_MESSAGE_NOT_FOUND.value:
                                    raise
                            else:
                                if prior_result.get("status") == "succeeded":
                                    return {**prior_result, "_missing_successor_result_source": "original"}
                                mapping = document.get("mapping") if isinstance(document, dict) else None
                                if body.get("_rejected_screen_original"):
                                    if prior_result.get("recovery_reason") == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value:
                                        raise ConversationBindingError("original screen still running",
                                                                       code="CHAT_SUPERSEDE_ORIGINAL_FOUND")
                                    # Editing the oversized message branches from its original parent.
                                    # The rejected user node must still be the only current leaf.
                                    rejected_context = self._no_final_successor_tail(document, prior)
                                    if (rejected_context[0] != prior["request_message_id"]
                                            or body["_rejected_screen_original"] != prior
                                            or body["_supersedes_request_message_id"] != prior["request_message_id"]
                                            or parent_message_id != prior["request_parent_message_id"]):
                                        raise ConversationBindingError("original screen changed",
                                                                       code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                                elif not self._missing_successor_node_absent(
                                        mapping, prior.get("request_message_id")):
                                    # The original user node is now visible,
                                    # but has not reached a verified text
                                    # terminal.  Do not send the reserved
                                    # replacement; let the receipt resume its
                                    # exact original-ID read path instead.
                                    raise ConversationBindingError(
                                        "original successor appeared before resend",
                                        code="CHAT_SUPERSEDE_ORIGINAL_FOUND",
                                    )
                                else:
                                    raise ConversationBindingError(
                                        "original successor appeared before resend",
                                        code="CHAT_SUPERSEDE_CURSOR_CHANGED",
                                    )
                        if body.get("_rejected_screen_original"):
                            if not prior or not rejected_context:
                                raise ConversationBindingError("rejected screen is absent", code="CHAT_SUPERSEDE_CURSOR_CHANGED")
                            self._check_missing_successor_replacement_absent(document, backend.text_request_message_id)
                        elif body.get("_missing_node_retry_root_request_message_id"):
                            missing_node_context = self._check_missing_node_model_retry(
                                document, conversation_id, parent_message_id,
                                body["_missing_node_retry_root_request_message_id"],
                                body["_supersedes_request_message_id"], backend.text_request_message_id,
                            )
                        elif body.get("_missing_successor_no_final_predecessor"):
                            missing_no_final_context = self._check_missing_successor_no_final(
                                document, conversation_id, body["_missing_successor_no_final_predecessor"],
                                body["_supersedes_request_message_id"], backend.text_request_message_id,
                                body["_missing_successor_expected_tail"],
                                phase=NoFinalGuardPhase.INITIAL_NO_FINAL_TAIL.value)
                            # Keep the frozen submission root in the durable
                            # receipt, but send from the freshly verified live
                            # no-final tail.  This mirrors the original
                            # no-final continuation without reusing its user
                            # node or accepting a changed context.
                            parent_message_id = missing_no_final_context[0]
                            if on_cursor:
                                on_cursor({"request_parent_message_id": parent_message_id})
                        elif body.get("_native_no_final_prefix"):
                            native_no_final_prefix_context = self._native_no_final_prefix(
                                document, conversation_id, body["_native_no_final_prefix"])
                            no_final_context = self._no_final_successor_tail(
                                document, body["_supersedes_no_final_original"])
                            parent_message_id = no_final_context[0]
                            if on_cursor:
                                on_cursor({"request_parent_message_id": parent_message_id})
                        elif body.get("_supersedes_no_final_original"):
                            no_final_context = self._no_final_successor_tail(document, body["_supersedes_no_final_original"])
                            parent_message_id = no_final_context[0]
                            if on_cursor:
                                on_cursor({"request_parent_message_id": parent_message_id})
                        elif body.get("_supersedes_incomplete_original"):
                            incomplete_context = self._incomplete_compact_successor_tail(
                                backend, document, body["_supersedes_incomplete_original"],
                            )
                            parent_message_id = incomplete_context["head"]
                            if on_cursor:
                                on_cursor({"request_parent_message_id": parent_message_id})
                        else:
                            check_supersession(document)
                            if body.get("_missing_successor_attempt_message_id"):
                                self._check_missing_successor_replacement_absent(
                                    document, body["_missing_successor_attempt_message_id"],
                                )
                    elif body.get("_bound_unsent_retry_original"):
                        check_unsent_document(document)
                    if not isinstance(document, dict) or type(document.get("is_archived")) is not bool:
                        raise ConversationBindingError("original conversation visibility is unconfirmed",
                                                       code="CHAT_ARCHIVE_RESTORE_UNCONFIRMED")
                    if str(document.get("conversation_id") or conversation_id) != conversation_id:
                        raise ConversationBindingError("original conversation identity changed",
                                                       code="CONVERSATION_BINDING_MISMATCH")
                    current = rejected_context[0] if rejected_context else parent_message_id
                    if document.get("current_node") != current:
                        raise ConversationBindingError("original product conversation changed", code="CONVERSATION_BINDING_MISMATCH")
                    if document.get("is_archived") is True:
                        try:
                            backend.set_conversation_archived(
                                conversation_id, parent_message_id, False,
                                _restore_precheck_document=document,
                            )
                        except Exception as exc:
                            raise ConversationBindingError("original conversation restore is temporarily unavailable",
                                                           code="CHAT_ARCHIVE_RESTORE_UNCONFIRMED") from exc
                stream_text = ""
                returned_conversation_id = ""
                for event in conversation_events(
                    backend,
                    messages=messages,
                    model=model,
                    thinking_effort=str(body.get("thinking_effort") or ""),
                    conversation_id=conversation_id,
                    parent_message_id=parent_message_id,
                ):
                    failure_phase = "stream_event"
                    old_conversation_id = returned_conversation_id
                    returned_conversation_id = str(
                        event.get("conversation_id") or returned_conversation_id
                    )
                    if on_cursor and returned_conversation_id and returned_conversation_id != old_conversation_id:
                        on_cursor({"conversation_id": returned_conversation_id})
                    if event.get("type") == "conversation.delta":
                        # Protocol events carry the current assembled snapshot.
                        # A replace/reset is not an append, even when the new
                        # answer happens to equal an earlier one.
                        snapshot = event.get("text")
                        if isinstance(snapshot, str):
                            stream_text = snapshot
                        else:
                            stream_text += str(event.get("delta") or "")
                failure_phase = "result_check"
                # A bounded stream handoff can explicitly yield its normal
                # terminal marker after waiting for a result notification
                # without receiving one.  That does not prove a result, but
                # this original bound turn has enough stable identity to do
                # its single exact branch read.  Do not extend this exception
                # to stream/transport failures, which never reach here.
                result_check_due = bool(getattr(backend, "text_result_check_due", False))
                exact_request_message_id = str(
                    getattr(backend, "text_request_message_id", "") or ""
                ).strip()
                due_exact_read = bool(
                    result_check_due and conversation_id and exact_request_message_id
                )
                exact_conversation_id = returned_conversation_id or (
                    conversation_id if due_exact_read else ""
                )
                if not exact_conversation_id:
                    raise ConversationBindingError(
                        "upstream response has no conversation_id",
                        code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id=binding_id,
                        provider_account_identity=account_identity,
                        original_failure_phase=failure_phase,
                        original_exception_category="empty_result",
                    )
                if returned_conversation_id and conversation_id and returned_conversation_id != conversation_id:
                    raise ConversationBindingError(
                        "upstream conversation identity changed",
                        code="CONVERSATION_BINDING_MISMATCH",
                        provider_binding_id=binding_id,
                        provider_account_identity=account_identity,
                        conversation_id=returned_conversation_id,
                    )
                content = stream_text.strip()
                if body.get("product_work") is not None and returned_conversation_id:
                    certified = self._product_work_stream_terminal_result(
                        backend, body,
                        binding_id=binding_id,
                        account_identity=account_identity,
                        client_conversation_id=client_conversation_id,
                        conversation_id=returned_conversation_id,
                        content=content,
                    )
                    if certified is not None:
                        account_service.mark_text_used(access_token)
                        return {**certified, "_upstream_terminal": True}
                stream_cursor = self._stream_terminal_cursor(
                    backend, body, returned_conversation_id, content,
                )
                if (body.get("_public_session_ref") or body.get("_supersedes_request_message_id")
                        or body.get("product_work") is not None or due_exact_read
                        or exact_request_message_id and stream_cursor is None):
                    # Neither a socket EOF nor the conversation's latest cursor
                    # proves that the accumulated text is our completed answer.
                    # Without a matching stream certificate, adopt the exact
                    # original branch's text as well as its cursor.
                    # The explicit handoff due marker may reach this same
                    # branch with no stream conversation event; then the
                    # retained bound conversation supplies only the reader's
                    # identity, never a synthetic success.
                    failure_phase = "cursor_read"
                    try:
                        # A product already sent its turn. Keep its position for
                        # this one exact read instead of timing out in the local
                        # queue, then joining it again from background recovery.
                        # The existing read budget credits only local pacing
                        # (including read slots), never network or provider backoff.
                        seconds = self.RECOVERY_EXACT_READ_TIMEOUT_SECONDS
                        product = (body.get("product_work") is not None and exact_conversation_id
                                   and exact_request_message_id and not body.get("_public_session_ref"))
                        with (manual_conversation_read_budget(seconds, 120.0) if product else nullcontext()):
                            deadline = operation_effective_deadline() if product else time.monotonic() + seconds
                            sender = current_request.get()
                            token = current_sender_exact_read.set(
                                (sender, account_identity, exact_conversation_id, exact_request_message_id)
                                if product else None
                            )
                            try:
                                recovered = self._read_text_request_result(backend, {
                                    "provider_binding_id": binding_id, "provider_account_identity": account_identity,
                                    "client_conversation_id": client_conversation_id, "conversation_id": exact_conversation_id,
                                    "request_message_id": exact_request_message_id,
                                    "request_parent_message_id": getattr(backend, "text_request_parent_message_id", ""),
                                }, deadline_monotonic=deadline)
                            finally:
                                current_sender_exact_read.reset(token)
                    except Exception as exc:
                        # The model turn was sent. An unproven GET result must
                        # retain occupancy and original-request recovery, even
                        # when the returned document has a foreign cursor.
                        # The same read budget also covers account lock/FIFO
                        # waits. Do not fall through to the generic latest-cursor
                        # fallback, which would start a second, unbounded read.
                        failure = ConversationBindingError(
                            "original sequential response could not be verified",
                            code="CONVERSATION_OUTCOME_UNKNOWN",
                            provider_binding_id=binding_id, provider_account_identity=account_identity,
                            conversation_id=exact_conversation_id,
                            original_failure_phase=failure_phase,
                            original_exception_category=("provider_error" if isinstance(exc, ConversationBindingError)
                                                         else _text_failure_category(exc)),
                            original_http_status=exc.status_code if isinstance(exc, UpstreamHTTPError) else None,
                        )
                        failure._verified_sender_read = (
                            _VERIFIED_SENDER_READ, exact_request_message_id,
                            getattr(backend, "text_request_parent_message_id", ""), None, exc,
                        )
                        raise failure from exc
                    if recovered.get("status") != "succeeded":
                        failure = ConversationBindingError(
                            "original sequential response is not complete", code="CONVERSATION_OUTCOME_UNKNOWN",
                            provider_binding_id=binding_id, provider_account_identity=account_identity,
                            conversation_id=exact_conversation_id,
                            original_failure_phase=failure_phase, original_exception_category="empty_result",
                            recovery_reason=recovered.get("recovery_reason", ""),
                            recovery_observation=recovered.get(RESULT_OBSERVATION_FIELD),
                        )
                        # A running result from this exact, bound branch is
                        # safe diagnostic evidence only.  The durable sender
                        # still records UNKNOWN and leaves all capacity and
                        # continuation decisions to the normal recovery path.
                        if (recovered.get("status") == "running"
                                and recovered.get("recovery_reason")
                                == TextRecoveryReason.REQUEST_RESULT_INCOMPLETE.value):
                            failure._verified_exact_incomplete = _VERIFIED_EXACT_INCOMPLETE
                        failure._verified_sender_read = (
                            _VERIFIED_SENDER_READ, exact_request_message_id,
                            getattr(backend, "text_request_parent_message_id", ""), recovered, None,
                        )
                        raise failure
                    account_service.mark_text_used(access_token)
                    return {**recovered, "_upstream_terminal": True}
                if not content:
                    raise ConversationBindingError(
                        "upstream response was empty",
                        code="CONVERSATION_OUTCOME_UNKNOWN",
                        provider_binding_id=binding_id,
                        provider_account_identity=account_identity,
                        conversation_id=returned_conversation_id,
                        original_failure_phase=failure_phase,
                        original_exception_category="empty_result",
                    )
                failure_phase = "cursor_read"
                if stream_cursor is not None:
                    account_service.mark_text_used(access_token)
                    return {
                        "content": content,
                        "provider_binding_id": binding_id,
                        "provider_account_identity": account_identity,
                        "conversation_id": returned_conversation_id,
                        "parent_message_id": stream_cursor["message_id"],
                        "binding_status": "bound",
                    }
                next_parent_message_id = backend.get_conversation_parent_message_id(
                    returned_conversation_id
                )
                account_service.mark_text_used(access_token)
                return {
                    "content": content,
                    "provider_binding_id": binding_id,
                    "provider_account_identity": account_identity,
                    "conversation_id": returned_conversation_id,
                    "parent_message_id": next_parent_message_id,
                    "binding_status": "bound",
                }
            except ConversationBindingError as exc:
                if exc.code == "CHAT_SUPERSEDE_ORIGINAL_FOUND" and verified_original is not None:
                    return {"_missing_successor_result_source": "original", **verified_original}
                if exc.code == "CONVERSATION_OUTCOME_UNKNOWN" and not exc.original_failure_phase:
                    exc.original_failure_phase = failure_phase
                    exc.original_exception_category = "provider_error"
                raise
            except Exception as exc:
                _log_bound_text_failure(exc, failure_phase)
                context = current_request.get()
                if (isinstance(exc, InvalidImageInputError) and failure_phase == "stream_open"
                        and (context is None or context.receipt().get("_submission_started") is False)):
                    raise ConversationBindingError(
                        "message image is invalid or unsupported", code="INVALID_IMAGE_INPUT",
                        provider_binding_id=binding_id, provider_account_identity=account_identity,
                        conversation_id=conversation_id,
                        original_failure_phase="image_input_validation",
                        original_exception_category="invalid_image_input",
                    ) from exc
                if body.get("_supersedes_request_message_id"):
                    context = current_request.get()
                    if context is not None and not context.receipt().get("_submission_started"):
                        raise ConversationBindingError("successor pre-send check did not complete",
                                                       code="CHAT_SUPERSEDE_READ_UNAVAILABLE") from exc
                original_category = _text_failure_category(exc)
                original_status = exc.status_code if isinstance(exc, UpstreamHTTPError) else None
                if isinstance(exc, UpstreamHTTPError) and failure_phase == "stream_open":
                    model_not_found, diagnostic = _is_model_not_found_http_rejection(body, failure_phase, exc)
                    if model_not_found:
                        # A structured 404 before SSE is an explicit model
                        # rejection.  Do not consume an extra cursor GET: no
                        # upstream turn/result can be recovered from it.
                        raise ConversationBindingError(
                            "upstream model was not found",
                            code="MODEL_NOT_FOUND",
                            provider_binding_id=binding_id,
                            provider_account_identity=account_identity,
                            original_failure_phase=failure_phase,
                            original_http_status=original_status,
                            original_exception_category=original_category,
                            original_upstream_request_stage=_TEXT_HTTP_REQUEST_STAGES.get(exc.context, "unknown"),
                            **diagnostic,
                        ) from exc
                recovered_parent = ""
                if returned_conversation_id and body.get("product_work") is None:
                    try:
                        recovered_parent = backend.get_conversation_parent_message_id(
                            returned_conversation_id
                        )
                        # A stream timeout may happen after the answer was saved.
                        # Read that turn once, never regenerate it or accept an old continuation answer.
                        if recovered_parent and not conversation_id and not body.get("_public_session_ref"):
                            recovered = self._read_text_result(backend, {
                                "provider_binding_id": binding_id,
                                "provider_account_identity": account_identity,
                                "client_conversation_id": client_conversation_id,
                                "conversation_id": returned_conversation_id,
                                "parent_message_id": recovered_parent,
                            })
                            if recovered.get("status") == "succeeded":
                                return recovered
                    except Exception:
                        pass
                raise ConversationBindingError(
                    str(exc) or "upstream conversation outcome is unknown",
                    code="CONVERSATION_OUTCOME_UNKNOWN",
                    provider_binding_id=binding_id,
                    provider_account_identity=account_identity,
                    conversation_id=returned_conversation_id,
                    parent_message_id=recovered_parent,
                    original_failure_phase=failure_phase,
                    original_http_status=original_status,
                    original_exception_category=original_category,
                    original_upstream_request_stage=(
                        _TEXT_HTTP_REQUEST_STAGES.get(exc.context, "unknown")
                        if isinstance(exc, UpstreamHTTPError) else ""
                    ),
                    **(_text_http_diagnostic(exc)
                       if isinstance(exc, UpstreamHTTPError) and failure_phase == "stream_open" else {}),
                ) from exc


conversation_binding_service = ConversationBindingService()
