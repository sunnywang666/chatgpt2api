import base64
import copy
import json
import math
import mimetypes
import os
import random
import re
import select
import threading
import time
import uuid
import warnings

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from collections.abc import Callable
from typing import Any, Dict, Iterator, Optional
from urllib.parse import unquote, urlparse

from curl_cffi import CurlECode, CurlError, CurlInfo, CurlWsFlag, requests
from PIL import Image

from services.account_service import account_service
from services.account_request_pacing import AccountRequestDeadlineExceeded, pace_account_session, retry_after_seconds
from services.config import config
from services.request_context import (ARCHIVE_OPERATION_BUDGET_SECONDS, observing_archive_step,
                                      operation_budget, operation_remaining, operation_request_options,
                                      current_operation_deadline, current_manual_conversation_read_budget)
from services.proxy_service import proxy_settings
from utils.helper import UpstreamHTTPError, ensure_ok, is_supported_image_model, iter_sse_payloads, new_uuid, split_image_model
from utils.log import logger
from utils.pow import build_legacy_requirements_token, build_proof_token, parse_pow_resources
from utils.turnstile import solve_turnstile_token


class InvalidAccessTokenError(RuntimeError):
    pass


class InvalidImageInputError(ValueError):
    """A message attachment cannot be decoded locally, before any upload/send."""

    def __init__(self):
        super().__init__("message image is invalid or unsupported")


class ConversationArchiveCursorMismatch(RuntimeError):
    """The pre-mutation archive read found a different current conversation turn."""
    pass


class ImageTaskError(RuntimeError):
    """图片生成异常基类，携带上游会话 ID 供调用方清理对话。"""

    def __init__(self, message: str = "", conversation_id: str = "") -> None:
        super().__init__(message)
        self.conversation_id = conversation_id


class ImagePollTimeoutError(ImageTaskError):
    pass


class ImageContentPolicyError(ImageTaskError):
    """Raised when image generation is blocked by content policy moderation."""
    pass


class StreamHardTimeoutError(TimeoutError):
    """An upstream SSE stream exceeded its declared wall-clock budget."""
    pass


class ImageStreamHardTimeoutError(StreamHardTimeoutError):
    """图片 SSE 流读取超过硬上限时抛出，用于快速中断被挂起的长连接。"""
    pass


class ImageActiveDeadlineExceeded(ImageTaskError):
    """The persisted active generation attempt exhausted its wall-clock budget."""
    pass


@dataclass
class ChatRequirements:
    """保存一次对话请求所需的 sentinel token。"""
    token: str
    proof_token: str = ""
    turnstile_token: str = ""
    so_token: str = ""
    raw_finalize: Optional[Dict[str, Any]] = None


DEFAULT_CLIENT_VERSION = "prod-a194cd50d4416d3c0b47c740f206b12ce60f5887"
DEFAULT_CLIENT_BUILD_NUMBER = "6708908"
DEFAULT_POW_SCRIPT = "https://chatgpt.com/backend-api/sentinel/sdk.js"
CODEX_IMAGE_MODEL = "codex-gpt-image-2"
CODEX_RESPONSES_MODEL = "gpt-5.5"
SEARCH_MODEL = "gpt-5-5"
SEARCH_TIMEOUT_SECS = 300.0
TEXT_STREAM_HARD_CAP_SECS = 300.0
TEXT_RESULT_CHECK_AFTER_SECS = 120.0
STREAM_HANDOFF_WS_MAX_SECS = 60.0
STREAM_HANDOFF_WS_MAX_FRAMES = 128
STREAM_HANDOFF_WS_MAX_BYTES = 1_048_576
_STREAM_HANDOFF_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,160}\Z")
_STREAM_HANDOFF_MAX_PARENT_EDGES = 128
_STREAM_HANDOFF_TOPIC_PREFIX = "conversation-turn-"
_STREAM_HANDOFF_WS_PATH = "/backend-api/celsius/ws/user"
_STREAM_HANDOFF_WS_HOST = "ws.chatgpt.com"
SEARCH_POLL_INTERVAL_SECS = 3.0
SEARCH_CONVERSATION_ID_RE = re.compile(r'"conversation_id"\s*:\s*"([^"]+)"')
SEARCH_URL_RE = re.compile(r"https?://[^\s\"'<>）)\]}]+")
EDITABLE_FILE_MODEL = "gpt-5-5-thinking"
EDITABLE_FILE_THINKING_EFFORT = "extended"
EDITABLE_FILE_TIMEOUT_SECS = 1200.0
EDITABLE_FILE_POLL_INTERVAL_SECS = 5.0
EDITABLE_FILE_CLIENT_VERSION = "prod-bede35f9dcd856d080e012478f0c1031faa2588e"
EDITABLE_FILE_CLIENT_BUILD_NUMBER = "6631702"
EDITABLE_FILE_PSD_OUTPUT_DIR = "data/files/psd"
EDITABLE_FILE_PPT_OUTPUT_DIR = "data/files/ppt"


def explicit_final_channel(*containers: object) -> bool | None:
    """Resolve explicit message/frame phase without treating conflicts as final.

    A missing channel remains compatible with legacy final messages.  Once a
    channel is supplied, however, every message or metadata copy must agree on
    ``final`` after whitespace/case normalization.  This pure helper lives
    here because the protocol module already imports this backend module.
    """
    channels: set[str] = set()
    for container in containers:
        if not isinstance(container, dict):
            continue
        values = [container]
        metadata = container.get("metadata")
        if isinstance(metadata, dict):
            values.append(metadata)
        for value_container in values:
            if "channel" not in value_container:
                continue
            value = value_container.get("channel")
            if value is None or isinstance(value, str) and not value.strip():
                continue
            if not isinstance(value, str):
                return False
            channels.add(value.strip().lower())
    if not channels:
        return None
    return len(channels) == 1 and "final" in channels


@dataclass
class _StreamHandoff:
    """Ephemeral, same-stack evidence for one result-only WS continuation.

    Nothing here is placed in a receipt, timeline, exception, or log. A
    handoff is deliberately conservative: the SSE must independently identify
    the same conversation and turn as the advertised subscription topic.
    """
    expected_conversation_id: str = ""
    original_message_id: str = ""
    resume_conversation_id: str = ""
    handoff_conversation_id: str = ""
    turn_exchange_id: str = ""
    topic_id: str = ""
    handoff_count: int = 0
    handoff_source: str = ""
    candidate_conversation_id: str = ""
    candidate_turn_exchange_id: str = ""
    candidate_source: str = ""
    resume_token_kind: str = ""
    terminal_seen: bool = False
    ws_terminal_seen: bool = False
    ws_conversation_locked: bool = False
    invalid: bool = False
    _parents: dict[str, str] = field(default_factory=dict)
    _conflicted_parent_ids: set[str] = field(default_factory=set)
    _message_phases: dict[str, tuple[bool | None, bool | None]] = field(default_factory=dict)
    _branch_messages: dict[str, dict[str, Any]] = field(default_factory=dict)
    _branch_overflow: bool = False
    # Patches address the current message, never the last assistant in a
    # conversation. Keep one bounded snapshot, not a second conversation cache.
    _message_frame: dict[str, Any] = field(default_factory=dict)
    # Kept only on this backend instance.  It is deliberately not recorded in
    # diagnostics or a receipt: ConversationBindingService may use it only
    # while it is still assembling this exact stream.
    terminal_message_id: str = ""
    terminal_conversation_id: str = ""
    terminal_text: str = ""
    terminal_original_message_id: str = ""
    _terminal_cursor_invalid: bool = False
    # A completion notice can justify a read, never adoption of its body.
    # In particular its parent chain may be absent from this transport.
    completion_notice_seen: bool = False
    completion_notice_reason: str = "no_terminal"

    @staticmethod
    def _clean_id(value: object) -> str:
        value = value.strip() if isinstance(value, str) else ""
        return value if _STREAM_HANDOFF_ID_RE.fullmatch(value) else ""

    @staticmethod
    def _message(event: dict[str, Any]) -> dict[str, Any]:
        value = event.get("v")
        frame = value if isinstance(value, dict) and isinstance(value.get("message"), dict) else event
        message = frame.get("message")
        return message if isinstance(message, dict) else {}

    @staticmethod
    def _frame(event: dict[str, Any]) -> dict[str, Any]:
        value = event.get("v")
        return value if isinstance(value, dict) and "message" in value else event

    def _assembled_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Assemble supported sparse updates before testing terminal evidence.

        A message ID switch discards the old body/author/phase. ID-less path
        operations require an established current message in this same stream;
        unsupported message operations discard that context rather than letting
        a later terminal patch accidentally certify stale state.
        """
        # The protocol adapter accepts a bare string value as a text append.
        # Apply the same update to this stream's anchored message so its final
        # cursor cannot certify only the prefix of the delivered answer.
        if set(event) == {"v"} and isinstance(event["v"], str):
            current = self._message_frame.get("message", {})
            content = current.get("content", {})
            if not current:
                return event
            if not isinstance(content, dict) or content.get("content_type") != "text":
                self._message_frame = {}
                self._invalidate_terminal_cursor()
                return event
            parts = content.get("parts")
            # The protocol appends to its whole accumulated text, whereas a
            # parts/0 patch targets just one part. Only equate those operations
            # for a single known text part. The protocol ignores shorthand
            # deltas before any text has arrived.
            if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], str):
                self._message_frame = {}
                self._invalidate_terminal_cursor()
                return event
            if not parts[0]:
                return event
            event = {"p": "/message/content/parts/0", "o": "append", "v": event["v"]}
        message = self._message(event)
        if "message" in self._frame(event):
            message_id = self._clean_id(message.get("id"))
            if not message_id:
                self._message_frame = {}
                self._invalidate_terminal_cursor()
                return event
            frame = self._frame(event)
            previous = self._message_frame.get("message", {})
            if previous.get("id") != message_id:
                self._message_frame = {}
            merged = copy.deepcopy(self._message_frame)
            for key, value in frame.items():
                if key in {"message", "metadata"} and isinstance(value, dict):
                    target = merged.get(key)
                    target = target if isinstance(target, dict) else {}
                    for name, field_value in value.items():
                        if (key == "message" and name in {"author", "content", "metadata"}
                                and isinstance(field_value, dict) and isinstance(target.get(name), dict)):
                            target[name].update(copy.deepcopy(field_value))
                        else:
                            target[name] = copy.deepcopy(field_value)
                    merged[key] = target
                else:
                    merged[key] = copy.deepcopy(value)
        else:
            operations = event.get("v") if event.get("o") == "patch" else [event]
            if not isinstance(operations, list) or not any(
                    isinstance(op, dict) and "p" in op for op in operations):
                return event
            if not self._message_frame:
                return event
            merged = copy.deepcopy(self._message_frame)
            # A patch envelope can carry phase or parent evidence as well as
            # the operations. Never let the retained final phase hide a new
            # explicit analysis channel or conflicting branch on that frame.
            for key in ("channel", "parent", "parent_id", "metadata"):
                if key in event:
                    if key == "metadata" and isinstance(event[key], dict) and isinstance(merged.get(key), dict):
                        merged[key].update(copy.deepcopy(event[key]))
                    else:
                        merged[key] = copy.deepcopy(event[key])
            supported = {
                "/message/status", "/message/end_turn", "/message/channel",
                "/message/parent", "/message/parent_id", "/message/author/role",
                "/message/recipient", "/message/content/content_type",
                "/message/content/parts/0", "/message/metadata/channel",
                "/message/metadata/parent", "/message/metadata/parent_id",
                "/message/metadata/is_visually_hidden_from_conversation",
                "/message/metadata/is_complete",
            }
            for operation in operations:
                path = operation.get("p") if isinstance(operation, dict) else None
                op = operation.get("o") if isinstance(operation, dict) else None
                if (path not in supported or op not in {"replace", "append", "remove"}
                        or op == "append" and path != "/message/content/parts/0"):
                    self._message_frame = {}
                    self._invalidate_terminal_cursor()
                    return event
                keys = path.strip("/").split("/")
                target = merged
                # is_complete is descriptive metadata, never terminal proof.
                # Its arrival must not erase the already-bound message before
                # the independent status/end_turn/final-channel updates arrive.
                if path == "/message/metadata/is_complete":
                    if op != "remove" and type(operation.get("v")) is not bool:
                        self._message_frame = {}
                        self._invalidate_terminal_cursor()
                        return event
                    message_target = merged.get("message")
                    if isinstance(message_target, dict) and "metadata" not in message_target:
                        message_target["metadata"] = {}
                for key in keys[:-1]:
                    target = target.get(key) if isinstance(target, dict) else None
                    if target is None:
                        break
                key = keys[-1]
                if key == "0" and isinstance(target, list) and target and isinstance(target[0], str):
                    value = operation.get("v")
                    if op == "remove":
                        target.pop(0)
                    elif isinstance(value, str):
                        target[0] = target[0] + value if op == "append" else value
                    else:
                        self._message_frame = {}
                        self._invalidate_terminal_cursor()
                        return event
                elif isinstance(target, dict) and op != "append":
                    if op == "remove":
                        target.pop(key, None)
                    else:
                        target[key] = copy.deepcopy(operation.get("v"))
                else:
                    self._message_frame = {}
                    self._invalidate_terminal_cursor()
                    return event
        # Reuse the existing stream byte bound even for initial SSE snapshots.
        if len(json.dumps(merged).encode("utf-8")) > STREAM_HANDOFF_WS_MAX_BYTES:
            self._message_frame = {}
            self._invalidate_terminal_cursor()
            return event
        self._message_frame = merged
        return merged

    @classmethod
    def _event_containers(cls, event: dict[str, Any], message: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        """Return only protocol containers that may carry branch/phase fields."""
        frame = cls._frame(event)
        containers: list[dict[str, Any]] = [frame]
        if message is not frame:
            containers.append(message)
        for container in tuple(containers):
            metadata = container.get("metadata")
            if isinstance(metadata, dict):
                containers.append(metadata)
        return tuple(containers)

    @classmethod
    def _normalized_parent(cls, event: dict[str, Any], message: dict[str, Any]) -> tuple[str, bool]:
        """Return one bounded parent ID, rejecting conflicting protocol fields."""
        parents: set[str] = set()
        invalid = False
        for container in cls._event_containers(event, message):
            for key in ("parent", "parent_id"):
                if key not in container:
                    continue
                value = container.get(key)
                if value is None or isinstance(value, str) and not value.strip():
                    continue
                parent = cls._clean_id(value)
                if not parent:
                    invalid = True
                else:
                    parents.add(parent)
        if invalid or len(parents) != 1:
            return "", bool(parents) or invalid
        return next(iter(parents)), False

    @classmethod
    def _explicit_final_channel(cls, event: dict[str, Any], message: dict[str, Any]) -> bool | None:
        return explicit_final_channel(*cls._event_containers(event, message))

    @classmethod
    def _event_conversation_id(cls, event: dict[str, Any]) -> str:
        value = event.get("v")
        return cls._clean_id(event.get("conversation_id") or (
            value.get("conversation_id") if isinstance(value, dict) else ""))

    def _invalidate_terminal_cursor(self) -> None:
        """Make a stream certificate permanently unusable after conflicting evidence."""
        self._terminal_cursor_invalid = True
        self.terminal_seen = False
        self.ws_terminal_seen = False
        self.terminal_message_id = ""
        self.terminal_conversation_id = ""
        self.terminal_text = ""
        self.terminal_original_message_id = ""

    def _known_conversation_id(self) -> str:
        return self.handoff_conversation_id or self.resume_conversation_id or self.expected_conversation_id

    def _matches_known_conversation(self, event: dict[str, Any]) -> bool:
        expected = self._known_conversation_id()
        value = event.get("v")
        containers = (event, value) if isinstance(value, dict) else (event,)
        identities: set[str] = set()
        malformed = False
        for container in containers:
            raw = container.get("conversation_id")
            if raw is None or raw == "":
                continue
            identity = self._clean_id(raw)
            if identity:
                identities.add(identity)
            else:
                malformed = True
        if (malformed or len(identities) > 1
                or expected and identities and identities != {expected}):
            self.invalid = True
            self._invalidate_terminal_cursor()
            return False
        return True

    def _assistant_terminal(self, event: dict[str, Any], message: dict[str, Any]) -> bool:
        # A finished reasoning message is not the final answer. Some terminal
        # patches omit channel/content: retain known phase evidence for the
        # same bounded parent graph instead of forgetting it on such a patch.
        message_id = self._clean_id(message.get("id"))
        channel_final, content_text = self._message_phases.get(message_id, (None, None))
        explicit_channel = self._explicit_final_channel(event, message)
        if explicit_channel is not None:
            channel_final = explicit_channel
        content = message.get("content")
        if isinstance(content, dict) and content.get("content_type") is not None:
            content_text = content["content_type"] == "text"
        if message_id in self._parents:
            self._message_phases[message_id] = (channel_final, content_text)
        # Unknown legacy fields remain compatible; explicit intermediate
        # evidence must be replaced by an explicit final/text update.
        if channel_final is False or content_text is False:
            return False
        return (message.get("status") == "finished_successfully"
                and message.get("end_turn") is True
                and isinstance(message.get("author"), dict)
                and message["author"].get("role") == "assistant"
                and message.get("recipient") in (None, "", "all")
                and not (isinstance(message.get("metadata"), dict)
                         and message["metadata"].get("is_visually_hidden_from_conversation") is True))

    def _set_handoff(self, source: str, conversation_id: str, turn_exchange_id: str) -> None:
        if self.handoff_source or source not in {"stream_handoff", "server_ste_metadata"}:
            self.invalid = True
            return
        if (not conversation_id or not turn_exchange_id
                or (self.expected_conversation_id and self.expected_conversation_id != conversation_id)
                or self.resume_conversation_id != conversation_id):
            self.invalid = True
            return
        self.handoff_source = source
        self.handoff_conversation_id = conversation_id
        self.turn_exchange_id = turn_exchange_id
        self.topic_id = _STREAM_HANDOFF_TOPIC_PREFIX + turn_exchange_id

    def _record_handoff_candidate(self, source: str, conversation_id: str, turn_exchange_id: str) -> None:
        """Keep exactly one SSE candidate until its topic resume can bind it."""
        if (self.handoff_count != 1 or self.candidate_source
                or source not in {"stream_handoff", "server_ste_metadata"}
                or not turn_exchange_id
                or (conversation_id and self.expected_conversation_id
                    and conversation_id != self.expected_conversation_id)):
            self.invalid = True
            return
        self.candidate_source = source
        self.candidate_conversation_id = conversation_id
        self.candidate_turn_exchange_id = turn_exchange_id
        self._finalize_handoff_candidate()

    def _finalize_handoff_candidate(self) -> None:
        """Bind a saved candidate only after the exact topic resume arrives."""
        if self.invalid or self.handoff_source or not self.candidate_source:
            return
        if self.resume_token_kind != "topic" or not self.resume_conversation_id:
            return
        conversation_id = self.candidate_conversation_id or self.resume_conversation_id
        if (conversation_id != self.resume_conversation_id
                or (self.expected_conversation_id
                    and conversation_id != self.expected_conversation_id)):
            self.invalid = True
            return
        self._set_handoff(self.candidate_source, conversation_id,
                          self.candidate_turn_exchange_id)

    def _on_original_branch(self, event: dict[str, Any], message: dict[str, Any]) -> bool:
        """Require streamed terminal evidence to reach this request's user node."""
        original = self._clean_id(self.original_message_id)
        message_id = self._clean_id(message.get("id"))
        parent, parent_conflict = self._normalized_parent(event, message)
        # A later user turn is a branch boundary.  Remember thought/tool edges
        # from this SSE frame, but never connect a new user turn back to the
        # original request merely because it shares the same conversation.
        author = message.get("author") if isinstance(message.get("author"), dict) else {}
        if (message_id and message_id not in self._branch_messages
                and len(self._branch_messages) >= _STREAM_HANDOFF_MAX_PARENT_EDGES):
            self._branch_overflow = True
        if message_id and (message_id in self._branch_messages
                           or len(self._branch_messages) < _STREAM_HANDOFF_MAX_PARENT_EDGES):
            # Only the fields used by the existing exact-turn validator.
            # This bounded in-stack view contains no prompt or answer text.
            observed = {key: message[key] for key in ("id", "status", "end_turn", "channel", "recipient")
                        if key in message}
            observed["author"] = {"role": author.get("role")}
            content = message.get("content")
            if isinstance(content, dict):
                observed["content"] = {"content_type": content.get("content_type")}
            metadata = message.get("metadata")
            if isinstance(metadata, dict) and "channel" in metadata:
                observed["metadata"] = {"channel": metadata["channel"]}
            self._branch_messages[message_id] = observed
        if message_id and message_id != original and author.get("role") == "user":
            self._conflicted_parent_ids.add(message_id)
        if message_id and parent_conflict:
            self._conflicted_parent_ids.add(message_id)
        elif (message_id and parent
                and not (message_id != original and author.get("role") == "user")):
            existing = self._parents.get(message_id)
            if existing is None:
                if len(self._parents) < _STREAM_HANDOFF_MAX_PARENT_EDGES:
                    self._parents[message_id] = parent
            elif existing != parent:
                # A later patch may not rewrite a known node onto this request's
                # branch.  Keep the original edge for bounded diagnostics, but
                # treat either version as unusable terminal proof.
                self._conflicted_parent_ids.add(message_id)
        if not original or not message_id:
            return False
        current = message_id
        # Stored event frames may include thought/tool descendants.  Bound the
        # walk so malformed parent graphs cannot turn this into unbounded work.
        for _ in range(_STREAM_HANDOFF_MAX_PARENT_EDGES):
            if current in self._conflicted_parent_ids:
                return False
            if current == original:
                return True
            current = self._parents.get(current, "")
            if not current:
                return False
        return False

    def _terminal_still_on_original_branch(self) -> bool:
        original = self._clean_id(self.terminal_original_message_id)
        current = self._clean_id(self.terminal_message_id)
        if not original or not current:
            return False
        for _ in range(_STREAM_HANDOFF_MAX_PARENT_EDGES):
            if current in self._conflicted_parent_ids:
                return False
            if current == original:
                return True
            current = self._parents.get(current, "")
            if not current:
                return False
        return False

    def _observe_completion_notice(self, event, message, assistant_terminal, on_original_branch):
        if not assistant_terminal:
            return
        self.completion_notice_seen = True
        if self._terminal_cursor_invalid:
            reason = "invalid_snapshot"
        elif not self._clean_id(message.get("id")) or not self.original_message_id:
            reason = "missing_identity"
        elif not on_original_branch:
            current = self._clean_id(message.get("id"))
            reason = "missing_parent"
            for _ in range(_STREAM_HANDOFF_MAX_PARENT_EDGES):
                if current in self._conflicted_parent_ids:
                    reason = "parent_conflict"
                    break
                current = self._parents.get(current, "")
                if not current:
                    break
        elif self._explicit_final_channel(event, message) is not True:
            reason = "final_channel_unconfirmed"
        else:
            content = message.get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            reason = ("complete_candidate" if isinstance(parts, list) and parts
                      and all(isinstance(part, str) for part in parts) and "".join(parts)
                      else "body_unconfirmed")
        self.completion_notice_reason = reason

    def _remember_terminal(self, event: dict[str, Any], message: dict[str, Any]) -> None:
        """Save an in-stack cursor only for a complete, visible original result."""
        if self._terminal_cursor_invalid:
            return
        original = self._clean_id(self.original_message_id)
        message_id = self._clean_id(message.get("id"))
        if self.terminal_message_id and self.terminal_message_id != message_id:
            # The caller already established an original-branch terminal.
            # A second terminal invalidates the cursor even if its snapshot
            # omits visible content; do not keep the first answer's cursor.
            self._invalidate_terminal_cursor()
            return
        conversation_id = self._event_conversation_id(event)
        expected_conversation_id = (
            self.handoff_conversation_id or self.resume_conversation_id or self.expected_conversation_id
        )
        content = message.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if (not original or not message_id or message_id == original or not expected_conversation_id
                or conversation_id and conversation_id != expected_conversation_id
                or self._explicit_final_channel(event, message) is not True
                or not isinstance(content, dict) or content.get("content_type") != "text"
                or not isinstance(parts, list) or not parts or not all(isinstance(part, str) for part in parts)):
            return
        text = "".join(parts)
        if not text:
            return
        if self.terminal_message_id and self.terminal_text != text:
            # A changed completed snapshot cannot safely replace a cursor that
            # was already certified for this stream.
            self._invalidate_terminal_cursor()
            return
        self.terminal_message_id = message_id
        self.terminal_conversation_id = expected_conversation_id
        self.terminal_text = text
        self.terminal_original_message_id = original

    def terminal_cursor(self) -> dict[str, str] | None:
        if (self.invalid or self._terminal_cursor_invalid
                or not (self.terminal_message_id and self.terminal_conversation_id
                and self.terminal_text and self.terminal_original_message_id)):
            return None
        if not self._terminal_still_on_original_branch():
            self._invalidate_terminal_cursor()
            return None
        channel_final, content_text = self._message_phases.get(self.terminal_message_id, (None, None))
        if channel_final is False or content_text is False:
            self._invalidate_terminal_cursor()
            return None
        return {
            "conversation_id": self.terminal_conversation_id,
            "message_id": self.terminal_message_id,
            "text": self.terminal_text,
            "original_message_id": self.terminal_original_message_id,
            **({"original_parent_message_id": self._parents[self.terminal_original_message_id]}
               if self._parents.get(self.terminal_original_message_id) else {}),
        }

    def terminal_branch(self) -> dict[str, Any] | None:
        """Expose observed structure to the owning layer's existing validator."""
        if self.terminal_cursor() is None or self._conflicted_parent_ids or self._branch_overflow:
            return None
        return {node_id: {"parent": self._parents.get(node_id), "message": copy.deepcopy(message)}
                for node_id, message in self._branch_messages.items()}

    def accepts_ws_payload(self, payload: str) -> bool:
        """Admit only the handoff conversation's frames after its first ID."""
        if self.invalid:
            return False
        if payload == "[DONE]":
            return self.ws_conversation_locked and self.ws_terminal_seen
        try:
            event = json.loads(payload)
        except (TypeError, ValueError):
            return False
        if not isinstance(event, dict):
            return False
        if not self._matches_known_conversation(event):
            return False
        value = event.get("v")
        conversation_id = self._clean_id(
            event.get("conversation_id") or (value.get("conversation_id") if isinstance(value, dict) else "")
        )
        if not conversation_id:
            # Incremental patches may omit the ID only after a matching frame
            # has locked this ephemeral stream to the advertised handoff.
            if not self.ws_conversation_locked:
                return False
        elif conversation_id != self.handoff_conversation_id:
            self.invalid = True
            return False
        else:
            self.ws_conversation_locked = True
        event = self._assembled_event(event)
        message = self._message(event)
        on_original_branch = self._on_original_branch(event, message)
        assistant_terminal = self._assistant_terminal(event, message)
        self._observe_completion_notice(event, message, assistant_terminal, on_original_branch)
        if (self.terminal_message_id
                and self._clean_id(message.get("id")) == self.terminal_message_id
                and (not assistant_terminal or not on_original_branch)):
            self._invalidate_terminal_cursor()
        if assistant_terminal:
            if not on_original_branch:
                return False
            self.terminal_seen = True
            self.ws_terminal_seen = True
            self._remember_terminal(event, message)
        return True

    def observe(self, payload: str) -> None:
        if payload == "[DONE]":
            return
        try:
            event = json.loads(payload)
        except (TypeError, ValueError):
            return
        if not isinstance(event, dict):
            return
        event_type = event.get("type")
        if event_type == "resume_conversation_token":
            if not self._matches_known_conversation(event):
                return
            conversation_id = self._event_conversation_id(event)
            kind = event.get("kind")
            if (kind != "topic" or not conversation_id
                    or (self.resume_conversation_id and self.resume_conversation_id != conversation_id)):
                self.invalid = True
            else:
                self.resume_conversation_id = conversation_id
                self.resume_token_kind = kind
                self._finalize_handoff_candidate()
            return
        if not self._matches_known_conversation(event):
            return
        if self.invalid:
            return
        if event_type == "server_ste_metadata":
            self.handoff_count += 1
            metadata = event.get("metadata")
            top_turn = self._clean_id(event.get("turn_exchange_id"))
            nested_turn = self._clean_id(metadata.get("turn_exchange_id")) if isinstance(metadata, dict) else ""
            if (self.handoff_count != 1 or not isinstance(metadata, dict)
                    or (top_turn and nested_turn and top_turn != nested_turn)):
                self.invalid = True
                return
            self._record_handoff_candidate(
                "server_ste_metadata", self._event_conversation_id(event), top_turn or nested_turn)
            return
        if event_type == "stream_handoff":
            self.handoff_count += 1
            conversation_id = self._clean_id(event.get("conversation_id"))
            turn_exchange_id = self._clean_id(event.get("turn_exchange_id"))
            options = event.get("options")
            subscribe_options = [option for option in options if isinstance(option, dict)
                                 and option.get("type") == "subscribe_ws_topic"] if isinstance(options, list) else []
            topics = [self._clean_id(option.get("topic_id")) for option in subscribe_options]
            topics = [topic for topic in topics if topic]
            if (self.handoff_count != 1 or not conversation_id or not turn_exchange_id
                    or len(subscribe_options) != 1 or len(topics) != 1
                    or topics[0] != _STREAM_HANDOFF_TOPIC_PREFIX + turn_exchange_id):
                self.invalid = True
                return
            self._record_handoff_candidate("stream_handoff", conversation_id, turn_exchange_id)
            return
        # Before a resume/expected conversation exists, do not let an explicitly
        # named foreign conversation establish parent edges.  Legacy bare
        # snapshots remain observable but cannot produce a reusable cursor.
        if not self._known_conversation_id() and self._event_conversation_id(event):
            return
        event = self._assembled_event(event)
        message = self._message(event)
        on_original_branch = self._on_original_branch(event, message)
        assistant_terminal = self._assistant_terminal(event, message)
        self._observe_completion_notice(event, message, assistant_terminal, on_original_branch)
        if (self.terminal_message_id
                and self._clean_id(message.get("id")) == self.terminal_message_id
                and (not assistant_terminal or not on_original_branch)):
            self._invalidate_terminal_cursor()
        if assistant_terminal and on_original_branch:
            # A final can sit below a thinking/tool chain, but an unrelated
            # historical branch may not suppress this turn's handoff.
            self.terminal_seen = True
            self._remember_terminal(event, message)

    @property
    def diagnostic_stage(self) -> str:
        if self.handoff_source:
            return "candidate_bound"
        if self.invalid or self.candidate_source:
            return "candidate_invalid"
        return "candidate_absent"

    @property
    def eligible(self) -> bool:
        return (not self.invalid and not self.terminal_seen and self.handoff_count == 1
                and bool(self.topic_id) and bool(self.handoff_conversation_id)
                and self.resume_token_kind == "topic"
                and self.resume_conversation_id == self.handoff_conversation_id)


EDITABLE_FILE_PPT_PROMPT = """我需要你根据用户的需求，来制作一个可以编辑的PPT，你可以使用Agent来做，你不要再继续询问用户问题，内容风格、版式、配色、内容结构和页面信息你可以自行补充并直接执行。整体的流程如下：
1. 用生图的方式，帮我生成一个精美的产品介绍ppt，5-6个页面
2. 帮我把以上涉及到的所有图像和形状素材拆分成单独png，每个素材单独一张图片，不要有遗漏，让我可以直接在ppt里拼接素材还原，不要文字
3. 利用以上所有图片和形状素材，帮我还原你第一次生成的展示ppt，我需要是可编辑的ppt格式，主要部分需要你单独还原插入，文字需要可以编辑
最后只需要给我生成一个PPT文件，以及生成中遇到的各种素材压缩包zip文件就行。"""
EDITABLE_FILE_PSD_PROMPT = "帮我生成这个图像，把这张海报分成若干图像，包括背景图，每个元素不要改位置，这样子我可以直接在 平时里无需拖动，底色为白色，不要伪透明底。再帮我将以上拆分的图像拼合成一个psd文件，去除白色底，不要改变每个图层的相应位置，保留每个元素所在图层的相应位置，保留每个元素的图层，最后只需要给我输出psd文件，以及每个图层的zip文件"
EDITABLE_ASSET_POINTER_RE = re.compile(r"(?:file-service|sediment)://([A-Za-z0-9_-]+)")
EDITABLE_ZIP_MIME_TYPES = {"application/zip", "application/x-zip-compressed"}
EDITABLE_PSD_MIME_TYPES = {"image/vnd.adobe.photoshop", "application/vnd.adobe.photoshop"}
EDITABLE_PPT_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.ms-powerpoint",
}
EDITABLE_PSD_EXPORT_FILE_RE = re.compile(r"(?:sandbox:)?(/mnt/data/[^\s\"'\)\]]+\.(?:psd|zip))", re.IGNORECASE)
EDITABLE_PPT_EXPORT_FILE_RE = re.compile(r"(?:sandbox:)?(/mnt/data/[^\s\"'\)\]]+\.(?:pptx?|zip))", re.IGNORECASE)
FILE_SERVICE_ID_RE = re.compile(r"file-service://([A-Za-z0-9_-]+)")
FILE_ID_RE = re.compile(r"\b(file[-_](?!service\b)[A-Za-z0-9_-]+)\b")
# 真正的图片文件 ID 格式：file_00000000 + 24位十六进制字符（共32字符）
REAL_IMAGE_FILE_ID_RE = re.compile(r"\bfile_00000000[a-f0-9]{24}\b")
SEDIMENT_ID_RE = re.compile(r"sediment://([A-Za-z0-9_-]+)")
IMAGE_POLL_SETTLE_SECS = 2.0
CODEX_RESPONSES_INSTRUCTIONS = (
    "Use the image_generation tool to create exactly one image for the user's request. "
    "Return the generated image result."
)

# 内容政策违规错误关键词（上游拒绝生成图片的各种表述）
_CONTENT_POLICY_CONTEXT = (
    "内容政策", "防护限制", "违反内容", "moderation", "content policy",
    "content_policy", "policy violation", "safety policy", "safety system",
)
_CONTENT_POLICY_REFUSAL = (
    "不能", "无法", "拒绝", "不允许", "抱歉", "cannot", "can't", "unable", "refuse", "decline",
)
_CONTENT_POLICY_VIOLATION = (
    "违反", "违规", "violate", "violation", "breach", "blocked by", "rejected by",
)
_CONTENT_POLICY_SENSITIVE_SUBJECTS = (
    "裸体", "裸露", "色情", "性内容", "未成年", "sexual", "nudity", "minor",
)
_CONTENT_POLICY_NEGATION_RE = re.compile(
    r"\b(?:no|without)\s+(?:any\s+)?content[\s_-]+policy\s+violations?\b"
    r"|\b(?:do|does|did)\s+not\s+violate\s+(?:our\s+)?content[\s_-]+policy\b",
    re.IGNORECASE,
)


def _is_content_policy_error(error_msg: str) -> bool:
    """检查错误消息是否为内容政策违规。"""
    if not error_msg:
        return False
    msg_lower = _CONTENT_POLICY_NEGATION_RE.sub("", error_msg.lower())
    if (
        any(keyword in msg_lower for keyword in _CONTENT_POLICY_CONTEXT)
        and (
            any(keyword in msg_lower for keyword in _CONTENT_POLICY_REFUSAL)
            or any(keyword in msg_lower for keyword in _CONTENT_POLICY_VIOLATION)
        )
    ):
        return True
    return (
        any(keyword in msg_lower for keyword in _CONTENT_POLICY_REFUSAL)
        and any(keyword in msg_lower for keyword in _CONTENT_POLICY_SENSITIVE_SUBJECTS)
    )


@dataclass
class EditableFileArtifact:
    attachment_id: str = ""
    file_id: str = ""
    name: str = ""
    mime_type: str = ""
    create_time: float = 0.0
    author_role: str = ""
    sandbox_path: str = ""
    message_id: str = ""


@dataclass
class EditableFileExportResult:
    conversation_id: str
    primary_path: Path
    zip_path: Path


class OpenAIBackendAPI:
    """ChatGPT Web 后端封装。

    说明：
    - 传入 `access_token` 时，聊天和模型列表都会走已登录链路
      例如 `/backend-api/sentinel/chat-requirements`、`/backend-api/conversation`
    - 不传 `access_token` 时，会走未登录链路
      例如 `/backend-anon/sentinel/chat-requirements`、`/backend-anon/conversation`
    - `stream_conversation()` 是底层统一流式入口
    - 协议兼容转换放在 `services.protocol`
    """

    def __init__(self, access_token: str = "") -> None:
        """初始化后端客户端。

        参数：
        - `access_token`：可选。传入后表示使用已登录链路；不传则使用未登录链路。
        """
        from services.request_context import current_request
        context = current_request.get()
        if context is not None:
            import uuid
            receipt = context.receipt()
            sequence = int(receipt.get("_send_sequence") or 0)
            message_id = receipt.get("request_message_id") if sequence == 0 else None
            message_id = message_id or str(uuid.uuid5(uuid.NAMESPACE_URL, context.owner + ":" + context.request_id + ":" + str(sequence)))
            self.text_request_message_id = message_id
            self.image_request_message_id = message_id
        self.base_url = "https://chatgpt.com"
        self.client_version = DEFAULT_CLIENT_VERSION
        self.client_build_number = DEFAULT_CLIENT_BUILD_NUMBER
        self.access_token = access_token
        self.account = account_service.get_account(self.access_token) if self.access_token else {}
        self.account = self.account if isinstance(self.account, dict) else {}
        self.fp = self._build_fp()
        self.user_agent = self.fp["user-agent"]
        self.device_id = self.fp["oai-device-id"]
        self.session_id = self.fp["oai-session-id"]
        self.pow_script_sources: list[str] = []
        self.pow_data_build = ""
        self.progress_callback: Callable[[str], None] | None = None
        # This flag is per image attempt. It changes only at the exact
        # generation POST boundary; upload/bootstrap/requirements/prepare do
        # not prove that an image request was submitted.
        self.image_submission_started: bool | None = None
        self.session = requests.Session(**proxy_settings.build_session_kwargs(
            account=self.account,
            impersonate=self.fp["impersonate"],
            verify=True,
        ))
        self.session.headers.update({
            "User-Agent": self.user_agent,
            "Origin": self.base_url,
            "Referer": self.base_url + "/",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8,en-US;q=0.7",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Priority": "u=1, i",
            "Sec-Ch-Ua": self.fp["sec-ch-ua"],
            "Sec-Ch-Ua-Arch": '"x86"',
            "Sec-Ch-Ua-Bitness": '"64"',
            "Sec-Ch-Ua-Full-Version": '"143.0.3650.96"',
            "Sec-Ch-Ua-Full-Version-List": '"Microsoft Edge";v="143.0.3650.96", "Chromium";v="143.0.7499.147", "Not A(Brand";v="24.0.0.0"',
            "Sec-Ch-Ua-Mobile": self.fp["sec-ch-ua-mobile"],
            "Sec-Ch-Ua-Model": '""',
            "Sec-Ch-Ua-Platform": self.fp["sec-ch-ua-platform"],
            "Sec-Ch-Ua-Platform-Version": '"19.0.0"',
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "OAI-Device-Id": self.device_id,
            "OAI-Session-Id": self.session_id,
            "OAI-Language": "zh-CN",
            "OAI-Client-Version": self.client_version,
            "OAI-Client-Build-Number": self.client_build_number,
        })
        if self.access_token:
            self.session.headers["Authorization"] = f"Bearer {self.access_token}"
        pace_account_session(self.session, self.account, self.access_token)

    def _image_active_timeout(self, maximum_secs: float) -> float:
        """Cap image preparation/generation work by the persisted deadline."""
        maximum_secs = operation_remaining(maximum_secs)
        deadline = getattr(getattr(self, "progress_callback", None), "active_deadline_at", None)
        if not isinstance(deadline, (int, float)) or isinstance(deadline, bool) or deadline <= 0:
            return float(maximum_secs)
        remaining = float(deadline) - time.time()
        if remaining <= 0:
            raise ImageActiveDeadlineExceeded("image active generation deadline exhausted")
        return max(0.001, min(float(maximum_secs), remaining))

    def _image_request_options(self, maximum_secs: float) -> dict[str, Any]:
        """Bound waits by the active attempt, then cap the network operation."""
        timeout = self._image_active_timeout(maximum_secs)
        options = operation_request_options(timeout)
        deadline = getattr(getattr(self, "progress_callback", None), "active_deadline_at", None)
        if isinstance(deadline, (int, float)) and not isinstance(deadline, bool) and deadline > 0:
            # A slow account pace must not consume the entire per-HTTP timeout
            # before transport starts. The account clock caps that timeout
            # again at the send edge using the remaining active-attempt budget.
            active_deadline = time.monotonic() + max(0.0, deadline - time.time())
            options["_account_request_deadline_monotonic"] = min(
                active_deadline, options.get("_account_request_deadline_monotonic", active_deadline))
            if current_operation_deadline.get() is None and callable(getattr(self.progress_callback, "record_local_pacing_wait", None)):
                options["_account_request_local_wait"] = self.progress_callback.record_local_pacing_wait
        return options

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        session = getattr(self, "session", None)
        if session:
            try:
                session.close()
            except Exception:
                pass

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def _build_fp(self) -> Dict[str, str]:
        account = self.account
        raw_fp = account.get("fp")
        fp = {str(k).lower(): str(v) for k, v in raw_fp.items()} if isinstance(raw_fp, dict) else {}
        for key in (
                "user-agent",
                "impersonate",
                "oai-device-id",
                "oai-session-id",
                "sec-ch-ua",
                "sec-ch-ua-mobile",
                "sec-ch-ua-platform",
        ):
            value = str(account.get(key) or "").strip()
            if value:
                fp[key] = value
        fp.setdefault(
            "user-agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0",
        )
        fp.setdefault("impersonate", "chrome110")
        fp.setdefault("oai-device-id", new_uuid())
        fp.setdefault("oai-session-id", new_uuid())
        fp.setdefault("sec-ch-ua", '"Microsoft Edge";v="143", "Chromium";v="143", "Not A(Brand";v="24"')
        fp.setdefault("sec-ch-ua-mobile", "?0")
        fp.setdefault("sec-ch-ua-platform", '"Windows"')
        return fp

    def _headers(self, path: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """构造请求头，并补上 web 端要求的 target path/route。"""
        headers = dict(self.session.headers)
        headers["X-OpenAI-Target-Path"] = path
        headers["X-OpenAI-Target-Route"] = path
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _extract_quota_and_restore_at(limits_progress: list[Any]) -> tuple[int | None, str | None]:
        for item in limits_progress:
            if isinstance(item, dict) and item.get("feature_name") == "image_gen":
                restore_at = str(item.get("reset_after") or "") or None
                remaining = item.get("remaining")
                valid = (type(remaining) is int and remaining >= 0) or (
                    isinstance(remaining, float) and math.isfinite(remaining)
                    and remaining >= 0 and remaining.is_integer()
                )
                if not valid:
                    return None, restore_at
                return int(remaining), restore_at
        return None, None

    @staticmethod
    def _validated_account_id(value: object) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        try:
            return str(uuid.UUID(raw))
        except (ValueError, AttributeError):
            return None

    def _raise_on_error(self, response: Any, path: str) -> None:
        if response.status_code == 401:
            raise InvalidAccessTokenError(f"token invalidated ({path})")
        raise RuntimeError(f"{path} failed: HTTP {response.status_code}")

    def _metadata_request_options(self, *, capacity=False) -> dict:
        options = {"timeout": 20}
        deadline = getattr(self, "metadata_deadline", None)
        if deadline is not None:
            options["_account_request_deadline_monotonic"] = deadline
        guard = getattr(self, "metadata_before_send", None)
        if capacity or callable(guard):
            def before_read():
                if callable(guard):
                    guard()
                if capacity:
                    from datetime import datetime, timezone
                    self._capacity_observed_at = datetime.now(timezone.utc).isoformat()
            options["_account_request_before_send"] = before_read
        return options

    def _get_me(self) -> Dict[str, Any]:
        path = "/backend-api/me"
        response = self.session.get(self.base_url + path, headers=self._headers(path), **self._metadata_request_options())
        if response.status_code != 200:
            self._raise_on_error(response, path)
        return response.json()

    def _get_conversation_init(self) -> Dict[str, Any]:
        path = "/backend-api/conversation/init"
        response = self.session.post(
            self.base_url + path,
            headers=self._headers(path, {"Content-Type": "application/json"}),
            json={
                "gizmo_id": None,
                "requested_default_model": None,
                "conversation_id": None,
                "timezone_offset_min": -480,
            },
            **self._metadata_request_options(capacity=True),
        )
        if response.status_code != 200:
            self._raise_on_error(response, path)
        return response.json()

    def _get_default_account(self) -> Dict[str, Any]:
        path = "/backend-api/accounts/check/v4-2023-04-27"
        response = self.session.get(self.base_url + path + "?timezone_offset_min=-480", headers=self._headers(path),
                                    **self._metadata_request_options())
        if response.status_code != 200:
            self._raise_on_error(response, path)
        payload = response.json()
        default_account = ((payload.get("accounts") or {}).get("default") or {}).get("account") or {}
        logger.debug({
            "event": "backend_user_info_account_payload",
            "plan_type": default_account.get("plan_type"),
            "account_user_role": default_account.get("account_user_role"),
            "account_id": default_account.get("account_id"),
            "is_deactivated": default_account.get("is_deactivated"),
            "has_active_subscription": (payload.get("accounts") or {}).get("default", {}).get("entitlement", {}).get("has_active_subscription"),
            "subscription_plan": (payload.get("accounts") or {}).get("default", {}).get("entitlement", {}).get("subscription_plan"),
        })
        return default_account

    def get_user_info(self) -> Dict[str, Any]:
        """获取当前 token 的账号信息。"""
        if not self.access_token:
            raise RuntimeError("access_token is required")
        from services.account_state_lock import background_read
        executor = ThreadPoolExecutor(max_workers=3)
        try:
            me_future = executor.submit(background_read(self._get_me))
            init_future = executor.submit(background_read(self._get_conversation_init))
            account_future = executor.submit(background_read(self._get_default_account))
            me_payload, init_payload, default_account = me_future.result(), init_future.result(), account_future.result()
        except (KeyboardInterrupt, SystemExit):
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True, cancel_futures=True)

        plan_type = str(default_account.get("plan_type") or "free")

        limits_progress = init_payload.get("limits_progress")
        limits_progress = limits_progress if isinstance(limits_progress, list) else []
        quota, restore_at = self._extract_quota_and_restore_at(limits_progress)
        result = {
            "email": me_payload.get("email"),
            "user_id": me_payload.get("id"),
            "type": plan_type,
            "quota": quota,
            "limits_progress": limits_progress,
            "default_model_slug": init_payload.get("default_model_slug"),
            "restore_at": restore_at,
            "status": "限流" if quota == 0 else "正常",
        }
        if getattr(self, "_capacity_observed_at", None):
            result["capacity_observed_at"] = self._capacity_observed_at
        account_id = self._validated_account_id(default_account.get("account_id"))
        if account_id:
            result["account_id"] = account_id
        logger.debug({
            "event": "backend_user_info_result",
            "email": result.get("email"),
            "user_id": result.get("user_id"),
            "type": result.get("type"),
            "quota": result.get("quota"),
            "default_model_slug": result.get("default_model_slug"),
            "restore_at": result.get("restore_at"),
            "status": result.get("status"),
        })
        return result

    def _bootstrap_headers(self) -> Dict[str, str]:
        """构造首页预热请求头。"""
        return {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Sec-Ch-Ua": self.session.headers["Sec-Ch-Ua"],
            "Sec-Ch-Ua-Mobile": self.session.headers["Sec-Ch-Ua-Mobile"],
            "Sec-Ch-Ua-Platform": self.session.headers["Sec-Ch-Ua-Platform"],
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
        }

    def _build_requirements(self, data: Dict[str, Any], source_p: str = "") -> ChatRequirements:
        """把 sentinel 响应整理成后续对话需要的 token 集合。"""
        if (data.get("arkose") or {}).get("required"):
            raise RuntimeError("chat requirements requires arkose token, which is not implemented")

        proof_token = ""
        proof_info = data.get("proofofwork") or {}
        if proof_info.get("required"):
            proof_token = build_proof_token(
                proof_info.get("seed", ""),
                proof_info.get("difficulty", ""),
                self.user_agent,
                script_sources=self.pow_script_sources,
                data_build=self.pow_data_build,
            )

        turnstile_token = ""
        turnstile_info = data.get("turnstile") or {}
        if turnstile_info.get("required") and turnstile_info.get("dx"):
            turnstile_token = solve_turnstile_token(turnstile_info["dx"], source_p) or ""

        return ChatRequirements(
            token=data.get("token", ""),
            proof_token=proof_token,
            turnstile_token=turnstile_token,
            so_token=data.get("so_token", ""),
            raw_finalize=data,
        )

    def _conversation_headers(self, path: str, requirements: ChatRequirements) -> Dict[str, str]:
        """根据当前 requirements 构造对话 SSE 请求头。"""
        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "OpenAI-Sentinel-Chat-Requirements-Token": requirements.token,
        }
        if requirements.proof_token:
            headers["OpenAI-Sentinel-Proof-Token"] = requirements.proof_token
        if requirements.turnstile_token:
            headers["OpenAI-Sentinel-Turnstile-Token"] = requirements.turnstile_token
        if requirements.so_token:
            headers["OpenAI-Sentinel-SO-Token"] = requirements.so_token
        return self._headers(path, headers)

    def _api_messages_to_conversation_messages(self, messages: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        """把标准 chat messages 转成 web conversation 所需的 messages。"""
        # Validate the entire request first: a bad final attachment must not
        # repeatedly upload all earlier images, or be mistaken for a sent turn.
        for item in messages:
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image":
                    continue
                data = part.get("data")
                if not isinstance(data, (bytes, bytearray)):
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", Image.DecompressionBombWarning)
                        with Image.open(BytesIO(data)) as candidate:
                            candidate.verify()
                        # verify() checks structure; some raster formats only
                        # expose truncated pixel data while decoding.
                        with Image.open(BytesIO(data)) as candidate:
                            candidate.load()
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                        Image.DecompressionBombWarning) as exc:
                    raise InvalidImageInputError() from exc
        conversation_messages = []
        for item in messages:
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, str):
                conversation_messages.append({
                    "id": new_uuid(),
                    "author": {"role": role},
                    "content": {"content_type": "text", "parts": [content]},
                })
                continue
            if not isinstance(content, list):
                raise RuntimeError("only string or list message content is supported")
            text_parts: list[str] = []
            image_inputs: list[tuple[bytes, str]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = str(part.get("type") or "")
                if part_type == "text":
                    text_parts.append(str(part.get("text") or ""))
                elif part_type == "image":
                    data = part.get("data")
                    mime = str(part.get("mime") or "image/png")
                    if isinstance(data, (bytes, bytearray)):
                        image_inputs.append((bytes(data), mime))
            if not image_inputs:
                conversation_messages.append({
                    "id": new_uuid(),
                    "author": {"role": role},
                    "content": {"content_type": "text", "parts": ["".join(text_parts)]},
                })
                continue
            if not self.access_token:
                raise RuntimeError("authenticated upstream account required for image input")
            uploaded: list[Dict[str, Any]] = []
            for idx, (data, mime) in enumerate(image_inputs, start=1):
                ext_part = mime.split("/", 1)[1].split("+")[0] if "/" in mime else "png"
                extension = "jpg" if ext_part == "jpeg" else (ext_part or "png")
                b64 = base64.b64encode(data).decode("ascii")
                url, name = f"data:{mime};base64,{b64}", f"image_{idx}.{extension}"
                resume = getattr(self, "listing_upload", None)
                uploaded.append(self._upload_image(url, name) if resume is None else resume(self._upload_image, url, name))
            parts: list[Any] = []
            for ref in uploaded:
                parts.append({
                    "content_type": "image_asset_pointer",
                    "asset_pointer": f"file-service://{ref['file_id']}",
                    "width": ref["width"],
                    "height": ref["height"],
                    "size_bytes": ref["file_size"],
                })
            text = "".join(text_parts)
            if text:
                parts.append(text)
            conversation_messages.append({
                "id": new_uuid(),
                "author": {"role": role},
                "content": {"content_type": "multimodal_text", "parts": parts},
                "metadata": {
                    "attachments": [{
                        "id": ref["file_id"],
                        "mimeType": ref["mime_type"],
                        "name": ref["file_name"],
                        "size": ref["file_size"],
                        "width": ref["width"],
                        "height": ref["height"],
                    } for ref in uploaded],
                },
            })
        request_message_id = getattr(self, "text_request_message_id", "")
        if request_message_id:
            for message in reversed(conversation_messages):
                if message["author"]["role"] == "user":
                    message["id"] = request_message_id
                    break
        return conversation_messages

    @staticmethod
    def _normalize_thinking_effort(value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized in {"", "none", "auto"}:
            return ""
        if normalized in {"low", "medium", "high", "standard", "max"}:
            return normalized
        if normalized in {"xhigh", "extended"}:
            return "extended"
        return ""

    def _conversation_payload(
            self,
            messages: list[Dict[str, Any]],
            model: str,
            timezone: str,
            thinking_effort: str = "",
            conversation_id: str = "",
            parent_message_id: str = "",
    ) -> Dict[str, Any]:
        """把标准 messages 构造成 web 对话请求体。"""
        payload = {
            "action": "next",
            "messages": self._api_messages_to_conversation_messages(messages),
            "model": model,
            "parent_message_id": parent_message_id or new_uuid(),
            "conversation_mode": {"kind": "primary_assistant"},
            "conversation_origin": None,
            "force_paragen": False,
            "force_paragen_model_slug": "",
            "force_rate_limit": False,
            "force_use_sse": True,
            "history_and_training_disabled": not getattr(self, "retain_bound_conversation", False),
            "reset_rate_limits": False,
            "suggestions": [],
            "supported_encodings": [],
            "system_hints": [],
            "timezone": timezone,
            "timezone_offset_min": -480,
            "variant_purpose": "comparison_implicit",
            "websocket_request_id": new_uuid(),
            "client_contextual_info": {
                "is_dark_mode": False,
                "time_since_loaded": 120,
                "page_height": 900,
                "page_width": 1400,
                "pixel_ratio": 2,
                "screen_height": 1440,
                "screen_width": 2560,
            },
        }
        normalized_effort = self._normalize_thinking_effort(thinking_effort or config.default_thinking_effort)
        # The Chat conversation endpoint accepts `extended` for this text
        # model. Keep the public request and its durable identity at `high`;
        # this is only the final upstream transport representation.
        if model == "gpt-5-6-thinking" and normalized_effort == "high":
            normalized_effort = "extended"
        if normalized_effort:
            payload["thinking_effort"] = normalized_effort
        if conversation_id:
            if not parent_message_id:
                raise RuntimeError("conversation continuation requires parent_message_id")
            payload["conversation_id"] = conversation_id
        elif parent_message_id:
            raise RuntimeError("parent_message_id requires conversation_id")
        cursor_callback = getattr(self, "text_cursor_callback", None)
        if cursor_callback is not None:
            # Several context messages may be batched into ONE model POST. The
            # final user UUID's parent is not necessarily the submission root.
            index = next((i for i, item in enumerate(payload["messages"])
                          if item["id"] == getattr(self, "text_request_message_id", "")), None)
            if index is None:
                raise RuntimeError("original text request user is missing")
            self.text_request_parent_message_id = (payload["messages"][index - 1]["id"]
                                                    if index else payload["parent_message_id"])
            cursor_callback({"request_parent_message_id": self.text_request_parent_message_id,
                             "_submission_parent_message_id": payload["parent_message_id"]})
        from services.request_context import current_request
        context = current_request.get()
        if context is not None and context.receipt().get("_chat_recovery"):
            # Save the actual outbound cursor before the model POST. For a
            # batched history the root parent is not the last user's parent;
            # the original user UUID is subsequently located in the GET tree.
            context.admission.update_claim(context,
                request_parent_message_id=payload["parent_message_id"] if len(payload["messages"]) == 1 else "",
                _submission_parent_message_id=payload["parent_message_id"],
                **({"conversation_id": conversation_id} if conversation_id else {}))
        return payload

    def _image_model_settings(self, model: str) -> tuple[str, str]:
        """把标准图片模型名映射为上游模型及思考强度。"""
        _, base_model = split_image_model(model)
        if not base_model:
            return "auto", ""
        if base_model == "gpt-image-2":
            upstream_model = getattr(self, "image_upstream_model", "") or config.default_upstream_model_name
        elif base_model == CODEX_IMAGE_MODEL:
            upstream_model = base_model
        else:
            return "auto", ""
        model_name, separator, suffix = upstream_model.rpartition("-")
        if separator and suffix.lower() in {"standard", "extended", "max"}:
            return model_name, suffix.lower()
        # Instant does not inherit the global Work extended reasoning setting.
        return upstream_model, "" if upstream_model.endswith("-instant") else self._normalize_thinking_effort(config.default_thinking_effort)

    def _image_headers(self, path: str, requirements: ChatRequirements, conduit_token: str = "", accept: str = "*/*") -> \
            Dict[str, str]:
        """构造图片链路请求头。"""
        headers = {
            "Content-Type": "application/json",
            "Accept": accept,
            "OpenAI-Sentinel-Chat-Requirements-Token": requirements.token,
        }
        if requirements.proof_token:
            headers["OpenAI-Sentinel-Proof-Token"] = requirements.proof_token
        if conduit_token:
            headers["X-Conduit-Token"] = conduit_token
        if accept == "text/event-stream":
            headers["X-Oai-Turn-Trace-Id"] = new_uuid()
        return self._headers(path, headers)

    def _codex_responses_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

    def _ensure_codex_source_account(self, *, require_image_capacity: bool = False) -> None:
        account = account_service.get_account(self.access_token)
        source_type = str((account or {}).get("source_type") or "web").strip().lower()
        if source_type != "codex":
            raise RuntimeError("codex responses endpoint requires a codex source account")
        if require_image_capacity:
            # Shared selection logic includes current capacity, freshness, and
            # disabled/rate-limited state. Do not infer Codex image support
            # merely from a Codex source type.
            account_service.require_image_account(self.access_token, CODEX_IMAGE_MODEL)

    @staticmethod
    def _codex_image_input(prompt: str, images: list[str]) -> list[Dict[str, Any]]:
        content: list[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for image in images:
            payload = image if image.startswith("data:image/") else f"data:image/png;base64,{image}"
            content.append({"type": "input_image", "image_url": payload})
        return [{"role": "user", "content": content}]

    @staticmethod
    def _codex_body_preview(body: Any, limit: int = 4000) -> str:
        if isinstance(body, (dict, list)):
            try:
                text = json.dumps(body, ensure_ascii=False)
            except Exception:
                text = repr(body)
        else:
            text = str(body or "")
        return text if len(text) <= limit else text[:limit] + "...[truncated]"

    @staticmethod
    def _codex_event_image_result_lengths(value: Any) -> list[int]:
        if isinstance(value, dict):
            lengths: list[int] = []
            if value.get("type") == "image_generation_call" and isinstance(value.get("result"), str):
                lengths.append(len(value["result"]))
            for item in value.values():
                lengths.extend(OpenAIBackendAPI._codex_event_image_result_lengths(item))
            return lengths
        if isinstance(value, list):
            lengths: list[int] = []
            for item in value:
                lengths.extend(OpenAIBackendAPI._codex_event_image_result_lengths(item))
            return lengths
        return []

    @staticmethod
    def _codex_event_summary(event: Dict[str, Any]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "type": str(event.get("type") or ""),
            "keys": list(event.keys())[:30],
        }
        for key in ("id", "status", "sequence_number", "response_id", "item_id", "output_index", "content_index"):
            value = event.get(key)
            if isinstance(value, (str, int, float, bool)) or value is None:
                summary[key] = value
        for key in ("response", "item", "output"):
            value = event.get(key)
            if isinstance(value, dict):
                summary[f"{key}_type"] = value.get("type")
                summary[f"{key}_status"] = value.get("status")
                summary[f"{key}_keys"] = list(value.keys())[:30]
            elif isinstance(value, list):
                summary[f"{key}_len"] = len(value)
                summary[f"{key}_types"] = [
                    item.get("type") for item in value[:10] if isinstance(item, dict)
                ]
        error = event.get("error")
        if isinstance(error, dict):
            summary["error"] = {
                key: error.get(key)
                for key in ("type", "code", "message")
                if error.get(key) is not None
            }
        delta = event.get("delta")
        if isinstance(delta, str):
            summary["delta_len"] = len(delta)
            summary["delta_preview"] = delta[:200]
        result_lengths = OpenAIBackendAPI._codex_event_image_result_lengths(event)
        if result_lengths:
            summary["image_result_lengths"] = result_lengths[:10]
        return summary

    def _log_codex_response_failure(
            self,
            path: str,
            status_code: int,
            headers: Any,
            payload: Dict[str, Any],
            body: Any,
    ) -> None:
        request_headers = self._codex_responses_headers()
        safe_request_headers = {
            key: value for key, value in request_headers.items() if key.lower() != "authorization"
        }
        response_headers = dict(headers.items()) if hasattr(headers, "items") else dict(headers or {})
        tool = ((payload.get("tools") or [{}])[0]) if isinstance(payload.get("tools"), list) else {}
        logger.warning({
            "event": "codex_responses_http_error",
            "path": path,
            "status_code": status_code,
            "request": {
                "model": payload.get("model"),
                "tool_model": tool.get("model"),
                "tool_action": tool.get("action"),
                "size": tool.get("size"),
                "quality": tool.get("quality"),
                "image_input_count": max(len((payload.get("input") or [{}])[0].get("content") or []) - 1, 0),
                "prompt_preview": self._codex_body_preview(
                    (((payload.get("input") or [{}])[0].get("content") or [{}])[0].get("text") or ""),
                    500,
                ),
                "headers": safe_request_headers,
            },
            "response": {
                "headers": response_headers,
                "body_preview": self._codex_body_preview(body),
            },
        })

    @staticmethod
    def _iter_codex_response_events(raw: Any) -> Iterator[Dict[str, Any]]:
        content_type = str(raw.headers.get("content-type") or "").lower()
        text = raw.read().decode("utf-8", "replace")
        status_code = getattr(raw, "status", None)
        parse_errors: list[str] = []
        events: list[Dict[str, Any]] = []
        if "application/json" in content_type:
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    events.append(data)
            except Exception as exc:
                parse_errors.append(str(exc))
        else:
            lines: list[str] = []
            for line in text.splitlines() + [""]:
                if not line:
                    if lines:
                        payload_text = "\n".join(lines).strip()
                        if payload_text and payload_text != "[DONE]":
                            try:
                                data = json.loads(payload_text)
                            except Exception as exc:
                                parse_errors.append(str(exc))
                                data = None
                            if isinstance(data, dict):
                                events.append(data)
                        lines = []
                elif line.startswith("data:"):
                    lines.append(line[5:].lstrip())

        event_types: Dict[str, int] = {}
        image_result_lengths: list[int] = []
        for event in events:
            event_type = str(event.get("type") or "<missing>")
            event_types[event_type] = event_types.get(event_type, 0) + 1
            image_result_lengths.extend(OpenAIBackendAPI._codex_event_image_result_lengths(event))
        logger.info({
            "event": "codex_responses_response_debug",
            "status_code": status_code,
            "content_type": content_type,
            "response_text_len": len(text),
            "event_count": len(events),
            "event_types": event_types,
            "image_result_lengths": image_result_lengths[:10],
            "parse_error_count": len(parse_errors),
            "parse_errors": parse_errors[:5],
            "event_summaries": [OpenAIBackendAPI._codex_event_summary(event) for event in events[:30]],
            "event_previews": [
                OpenAIBackendAPI._codex_body_preview(event, 1500)
                for event in events[:10]
            ] if not image_result_lengths else [],
            "body_preview": text[:1000] if not events else "",
        })
        for event in events:
            yield event

    def iter_codex_image_response_events(
            self,
            prompt: str,
            images: list[str] | None = None,
            size: str | None = None,
            quality: str = "auto",
    ) -> Iterator[Dict[str, Any]]:
        if not self.access_token:
            raise RuntimeError("access_token is required for codex image endpoints")
        self._ensure_codex_source_account()
        path = "/backend-api/codex/responses"
        payload = {
            "model": CODEX_RESPONSES_MODEL,
            "instructions": CODEX_RESPONSES_INSTRUCTIONS,
            "store": False,
            "input": self._codex_image_input(prompt, images or []),
            "tools": [{
                "type": "image_generation",
                "model": "gpt-image-2",
                "action": "edit" if images else "generate",
                "size": str(size or "1024x1024"),
                "quality": str(quality or "auto"),
                "output_format": "png",
            }],
            "tool_choice": {"type": "image_generation"},
            "stream": True,
        }
        request = urllib.request.Request(
            self.base_url + path,
            json.dumps(payload).encode(),
            self._codex_responses_headers(),
            method="POST",
        )
        account = account_service.get_account(self.access_token) or {}
        token_payload = account_service._decode_jwt_payload(self.access_token)
        auth_claim = token_payload.get("https://api.openai.com/auth")
        auth_claim = auth_claim if isinstance(auth_claim, dict) else {}
        tool = payload["tools"][0]
        logger.info({
            "event": "codex_responses_request_debug",
            "url": self.base_url + path,
            "transport": "urllib.request",
            "timeout_secs": 1200,
            "account_email": str(account.get("email") or "").strip(),
            "source_type": str(account.get("source_type") or "").strip(),
            "account_type": str(account.get("type") or "").strip(),
            "token_claims": {
                "jti": token_payload.get("jti"),
                "iat": token_payload.get("iat"),
                "exp": token_payload.get("exp"),
                "client_id": token_payload.get("client_id"),
                "chatgpt_account_id": auth_claim.get("chatgpt_account_id"),
                "chatgpt_plan_type": auth_claim.get("chatgpt_plan_type"),
                "localhost": auth_claim.get("localhost"),
            },
            "request": {
                "model": payload.get("model"),
                "tool_model": tool.get("model"),
                "tool_action": tool.get("action"),
                "size": tool.get("size"),
                "quality": tool.get("quality"),
                "output_format": tool.get("output_format"),
                "stream": payload.get("stream"),
                "image_input_count": max(len((payload.get("input") or [{}])[0].get("content") or []) - 1, 0),
                "prompt_preview": self._codex_body_preview(
                    (((payload.get("input") or [{}])[0].get("content") or [{}])[0].get("text") or ""),
                    500,
                ),
            },
            "headers": {
                key: value for key, value in self._codex_responses_headers().items()
                if key.lower() != "authorization"
            },
        })
        # The caller may have spent time composing the upstream payload. The
        # admission claim must be rechecked at the actual urllib POST edge;
        # the context also fences a retry after an uncertain original send.
        from services.request_context import current_request
        context = current_request.get()
        if context is not None:
            context.before_send()
        else:
            # Legacy direct callers have no original claim. They still must
            # not send through a disabled, rate-limited, or zero-capacity
            # Codex image account.
            self._ensure_codex_source_account(require_image_capacity=True)
        try:
            with urllib.request.urlopen(request, timeout=1200) as raw:
                yield from self._iter_codex_response_events(raw)
        except urllib.error.HTTPError as error:
            body_text = error.read().decode("utf-8", "replace")
            body: Any = body_text
            try:
                body = json.loads(body_text)
            except Exception:
                pass
            self._log_codex_response_failure(path, error.code, error.headers, payload, body)
            retry_after_header = error.headers.get("Retry-After") if error.headers else None
            retry_after = int(retry_after_header) if str(retry_after_header or "").isdigit() else None
            raise UpstreamHTTPError(path, error.code, body, retry_after=retry_after) from error

    def _prepare_image_conversation(
            self,
            prompt: str,
            requirements: ChatRequirements,
            model: str,
            conversation_id: str = "",
            parent_message_id: str = "",
    ) -> str:
        """为图片生成准备 conduit token。"""
        path = "/backend-api/f/conversation/prepare"
        upstream_model, thinking_effort = self._image_model_settings(model)
        payload = {
            "action": "next",
            "fork_from_shared_post": False,
            "parent_message_id": parent_message_id or new_uuid(),
            "model": upstream_model,
            "client_prepare_state": "success",
            "timezone_offset_min": -480,
            "timezone": "Asia/Shanghai",
            "conversation_mode": {"kind": "primary_assistant"},
            "system_hints": ["picture_v2"],
            "partial_query": {
                "id": new_uuid(),
                "author": {"role": "user"},
                "content": {"content_type": "text", "parts": [prompt]},
            },
            "supports_buffering": True,
            "supported_encodings": ["v1"],
            "client_contextual_info": {"app_name": "chatgpt.com"},
        }
        if getattr(self, "retain_bound_conversation", False):
            payload["history_and_training_disabled"] = False
        if thinking_effort:
            payload["thinking_effort"] = thinking_effort
        if conversation_id:
            if not parent_message_id:
                raise RuntimeError("conversation continuation requires parent_message_id")
            payload["conversation_id"] = conversation_id
        elif parent_message_id:
            raise RuntimeError("parent_message_id requires conversation_id")
        response = self.session.post(
            self.base_url + path,
            headers=self._image_headers(path, requirements),
            json=payload,
            **self._image_request_options(60),
        )
        ensure_ok(response, path)
        return response.json().get("conduit_token", "")

    def _decode_image_base64(self, image: str) -> bytes:
        """把 base64 图片字符串或本地路径解码成二进制。"""
        if (
                image
                and len(image) < 512
                and not image.startswith("data:")
                and "\n" not in image
                and "\r" not in image
        ):
            file_path = Path(os.path.expanduser(image))
            if file_path.exists() and file_path.is_file():
                return file_path.read_bytes()
        payload = image.split(",", 1)[1] if image.startswith("data:") and "," in image else image
        return base64.b64decode(payload)

    def _upload_image(self, image: str, file_name: str = "image.png") -> Dict[str, Any]:
        """上传一张 base64 图片，返回底层文件元数据。"""
        stage, http_status = "preflight", None
        try:
            data = self._decode_image_base64(image)
            if (
                    image
                    and len(image) < 512
                    and not image.startswith("data:")
                    and "\n" not in image
                    and "\r" not in image
            ):
                candidate_path = Path(os.path.expanduser(image))
                if candidate_path.exists() and candidate_path.is_file():
                    file_name = candidate_path.name
            image = Image.open(BytesIO(data))
            width, height = image.size
            mime_type = Image.MIME.get(image.format, "image/png")
            stage, http_status = "file_create", None
            path = "/backend-api/files"
            response = self.session.post(
                self.base_url + path,
                headers=self._headers(path, {"Content-Type": "application/json", "Accept": "application/json"}),
                json={"file_name": file_name, "file_size": len(data), "use_case": "multimodal", "width": width,
                      "height": height},
                **self._image_request_options(60),
            )
            http_status = getattr(response, "status_code", None)
            ensure_ok(response, path)
            upload_meta = response.json()
            stage, http_status = "object_upload", None
            response = self.session.put(
                upload_meta["upload_url"],
                headers={
                    "Content-Type": mime_type,
                    "x-ms-blob-type": "BlockBlob",
                    "x-ms-version": "2020-04-08",
                    "Origin": self.base_url,
                    "Referer": self.base_url + "/",
                    "User-Agent": self.user_agent,
                    "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "en-US,en;q=0.8",
                },
                data=data,
                **self._image_request_options(120),
            )
            http_status = getattr(response, "status_code", None)
            ensure_ok(response, "image_upload")
            stage, http_status = "upload_confirm", None
            path = f"/backend-api/files/{upload_meta['file_id']}/uploaded"
            response = self.session.post(
                self.base_url + path,
                headers=self._headers(path, {"Content-Type": "application/json", "Accept": "application/json"}),
                data="{}",
                **self._image_request_options(60),
            )
            http_status = getattr(response, "status_code", None)
            ensure_ok(response, path)
            return {
                "file_id": upload_meta["file_id"],
                "file_name": file_name,
                "file_size": len(data),
                "mime_type": mime_type,
                "width": width,
                "height": height,
            }
        except Exception as exc:
            # Only fixed diagnostic values; retain the original exception and behavior.
            try:
                exc.reference_upload_stage = stage
                exc.reference_upload_http_status = (http_status if type(http_status) is int
                                                    and 100 <= http_status <= 599 else None)
                if http_status in (429, 503) and getattr(exc, "retry_after", None) is None:
                    delay = retry_after_seconds(str((getattr(response, "headers", {}) or {}).get("Retry-After") or ""))
                    if math.isfinite(delay) and delay > 0:
                        exc.retry_after = math.ceil(delay)
            except Exception:
                pass
            raise

    def _start_image_generation(self, prompt: str, requirements: ChatRequirements, conduit_token: str, model: str,
                                references: Optional[list[Dict[str, Any]]] = None,
                                conversation_id: str = "",
                                parent_message_id: str = "") -> requests.Response:
        """启动图片生成或编辑的 SSE 请求。"""
        upstream_model, thinking_effort = self._image_model_settings(model)
        references = references or []
        parts = [{
            "content_type": "image_asset_pointer",
            "asset_pointer": f"file-service://{item['file_id']}",
            "width": item["width"],
            "height": item["height"],
            "size_bytes": item["file_size"],
        } for item in references]
        parts.append(prompt)
        content = {"content_type": "multimodal_text", "parts": parts} if references else {"content_type": "text",
                                                                                          "parts": [prompt]}
        metadata = {
            "developer_mode_connector_ids": [],
            "selected_github_repos": [],
            "selected_all_github_repos": False,
            "system_hints": ["picture_v2"],
            "serialization_metadata": {"custom_symbol_offsets": []},
        }
        if references:
            metadata["attachments"] = [{
                "id": item["file_id"],
                "mimeType": item["mime_type"],
                "name": item["file_name"],
                "size": item["file_size"],
                "width": item["width"],
                "height": item["height"],
            } for item in references]
        request_message_id = str(getattr(self, "image_request_message_id", "") or "").strip() or new_uuid()
        self.image_request_message_id = request_message_id
        payload = {
            "action": "next",
            "messages": [{
                "id": request_message_id,
                "author": {"role": "user"},
                "create_time": time.time(),
                "content": content,
                "metadata": metadata,
            }],
            "parent_message_id": parent_message_id or new_uuid(),
            "model": upstream_model,
            "client_prepare_state": "sent",
            "timezone_offset_min": -480,
            "timezone": "Asia/Shanghai",
            "conversation_mode": {"kind": "primary_assistant"},
            "enable_message_followups": True,
            "system_hints": ["picture_v2"],
            "supports_buffering": True,
            "supported_encodings": ["v1"],
            "client_contextual_info": {
                "is_dark_mode": False,
                "time_since_loaded": 1200,
                "page_height": 1072,
                "page_width": 1724,
                "pixel_ratio": 1.2,
                "screen_height": 1440,
                "screen_width": 2560,
                "app_name": "chatgpt.com",
            },
            "paragen_cot_summary_display_override": "allow",
            "force_parallel_switch": "auto",
        }
        if getattr(self, "retain_bound_conversation", False):
            payload["history_and_training_disabled"] = False
        if thinking_effort:
            payload["thinking_effort"] = thinking_effort
        if conversation_id:
            if not parent_message_id:
                raise RuntimeError("conversation continuation requires parent_message_id")
            payload["conversation_id"] = conversation_id
        elif parent_message_id:
            raise RuntimeError("parent_message_id requires conversation_id")
        path = "/backend-api/f/conversation"
        record_submission_started = getattr(
            getattr(self, "progress_callback", None), "record_submission_started", None,
        )
        request_timeout = self._image_active_timeout(300)
        request_deadline = time.monotonic() + request_timeout
        local_wait = getattr(getattr(self, "progress_callback", None), "record_local_pacing_wait", None)

        def record_actual_submission() -> None:
            # Upload, bootstrap, and prepare can take long enough for local
            # image capability evidence to become stale. Recheck immediately
            # before the paced generation POST, while it is still known not
            # submitted. This is deliberately not used by result readers.
            account_service.require_image_account(self.access_token, model)
            if callable(record_submission_started):
                # The pacing wrapper invokes this immediately before its
                # underlying send. A deadline spent on an account lock or
                # cooldown therefore remains known-not-submitted.
                record_submission_started()
            self.image_submission_started = True

        try:
            response = self.session.post(
                self.base_url + path,
                headers=self._image_headers(path, requirements, conduit_token, "text/event-stream"),
                json=payload,
                timeout=request_timeout,
                stream=True,
                _account_request_deadline_monotonic=request_deadline,
                _account_request_before_send=record_actual_submission,
                **({"_account_request_local_wait": local_wait} if callable(local_wait) else {}),
                **({"_account_request_preflight": self.image_pre_send_check} if callable(getattr(self, "image_pre_send_check", None)) else {}),
            )
        except AccountRequestDeadlineExceeded:
            # This typed local exception is raised before transport. A durable
            # send reservation is not proof that the POST actually happened.
            self.image_submission_started = False
            raise
        if response.status_code == 404:
            response.close()
            path = "/backend-api/conversation"
            # An explicit endpoint-not-found response did not start generation.
            # The fallback has its own durable reservation/transport boundary.
            self.image_submission_started = False
            try:
                response = self.session.post(
                    self.base_url + path,
                    headers=self._image_headers(path, requirements, conduit_token, "text/event-stream"),
                    json=payload,
                    timeout=self._image_active_timeout(300),
                    stream=True,
                    _account_request_deadline_monotonic=time.monotonic() + self._image_active_timeout(300),
                    _account_request_before_send=record_actual_submission,
                    **({"_account_request_local_wait": local_wait} if callable(local_wait) else {}),
                    **({"_account_request_preflight": self.image_pre_send_check} if callable(getattr(self, "image_pre_send_check", None)) else {}),
                )
            except AccountRequestDeadlineExceeded:
                self.image_submission_started = False
                raise
        ensure_ok(response, path)
        return response

    def _get_conversation(
        self,
        conversation_id: str,
        timeout_secs: float = 60.0,
        *, _send=None, deadline_monotonic: float | None = None, connect_timeout_secs: float | None = 10.0,
        minimum_budget_secs: float | None = None, local_wait=None,
        local_wait_credit_remaining=None, local_wait_reservation_deadline=None,
    ) -> Dict[str, Any]:
        """获取完整 conversation 详情。"""
        path = f"/backend-api/conversation/{conversation_id}"
        read_budget = current_manual_conversation_read_budget.get()
        if _send is None and read_budget is not None and local_wait is None:
            # Only this exact result GET receives pacing credit. Other API
            # calls, account locks, network and parsing still spend the normal
            # processing budget; preflight raw sends keep their own ceiling.
            local_wait = read_budget.record_local_pacing_wait
            local_wait_credit_remaining = read_budget.reserve_local_wait_credit
            local_wait_reservation_deadline = read_budget.reservation_deadline
        request = self.session.get if _send is None else lambda url, **kw: _send("GET", url, **kw)
        # Preflight already holds the account clock and caps its raw read.
        # Internal pacing arguments must never reach that raw HTTP transport.
        options = (self._image_request_options(timeout_secs) if _send is None
                   else {"timeout": self._image_active_timeout(timeout_secs)})
        if _send is None and deadline_monotonic is not None:
            existing = options.get("_account_request_deadline_monotonic")
            options["_account_request_deadline_monotonic"] = (
                min(existing, deadline_monotonic) if existing is not None else deadline_monotonic
            )
        # Image recovery, publication checks and archive reads share the same
        # bounded connection setup as direct text recovery. Pacing caps this
        # sub-budget inside the remaining total timeout, never in addition to it.
        if _send is None and connect_timeout_secs is not None:
            options["_account_request_connect_timeout_secs"] = connect_timeout_secs
        if _send is None and minimum_budget_secs is not None:
            options["_account_request_minimum_budget_secs"] = minimum_budget_secs
        if _send is None and callable(local_wait):
            options["_account_request_local_wait"] = local_wait
            if callable(local_wait_credit_remaining):
                options["_account_request_local_wait_credit_remaining"] = local_wait_credit_remaining
            if callable(local_wait_reservation_deadline):
                options["_account_request_local_wait_reservation_deadline"] = local_wait_reservation_deadline
        response = request(self.base_url + path, headers=self._headers(path, {"Accept": "application/json"}),
                           **options)
        try:
            ensure_ok(response, path)
            return response.json()
        except Exception as exc:
            # Only a received exact-conversation response proves this GET ran.
            # Pre-send pacing/credential failures must retain their own evidence.
            exc._original_result_get_attempted = True
            raise
        finally:
            if _send is not None:
                response.close()

    def get_conversation_parent_message_id(self, conversation_id: str) -> str:
        document = self._get_conversation(conversation_id)
        parent_message_id = str(document.get("current_node") or "").strip()
        if not parent_message_id:
            raise RuntimeError("upstream conversation has no authoritative current_node")
        return parent_message_id

    @operation_budget(ARCHIVE_OPERATION_BUDGET_SECONDS)
    def set_conversation_archived(self, conversation_id: str, parent_message_id: str, archived: bool,
                                  *, validate_document=None, _restore_precheck_document=None) -> Dict[str, Any]:
        """Change visibility only after checking the original conversation and cursor."""
        if _restore_precheck_document is None:
            with observing_archive_step("precheck"):
                document = self._get_conversation(conversation_id)
        else:
            # Only bound text continuation supplies its just-read document,
            # while still holding the same conversation lock. Repeating that
            # GET can spend the entire restore budget in the account FIFO.
            # This is not an input/API option or an archive-result cache.
            document = _restore_precheck_document
            if (archived is not False or not isinstance(document, dict)
                    or document.get("is_archived") is not True
                    or str(document.get("conversation_id") or conversation_id) != conversation_id):
                raise ValueError("invalid bound conversation restore precheck")
        if str(document.get("current_node") or "").strip() != parent_message_id:
            raise ConversationArchiveCursorMismatch("original conversation cursor changed")
        if parent_message_id not in (document.get("mapping") or {}):
            raise RuntimeError("original product turn is missing")
        if validate_document is not None:
            # Both checks use this fresh pre-PATCH read, never a cached poll
            # snapshot from before the result download.
            validate_document(document)
        if document.get("is_archived") is archived:
            return {"archived": archived}
        path = f"/backend-api/conversation/{conversation_id}"
        with observing_archive_step("patch"):
            response = self.session.patch(self.base_url + path,
                headers=self._headers(path, {"Accept": "application/json", "Content-Type": "application/json"}),
                json={"is_archived": archived}, **operation_request_options(60))
        ensure_ok(response, path)
        # A timeout on PATCH is safe to recover by reading this exact chat first.
        with observing_archive_step("readback"):
            readback = self._get_conversation(conversation_id)
        if str(readback.get("current_node") or "").strip() != parent_message_id:
            raise RuntimeError("original conversation cursor changed during archive update")
        if readback.get("is_archived") is not archived:
            raise RuntimeError("conversation archive readback is not confirmed")
        return {"archived": archived}

    def archive_conversation(self, conversation_id: str, parent_message_id: str) -> Dict[str, Any]:
        return self.set_conversation_archived(conversation_id, parent_message_id, True)

    def delete_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """删除本地对话记录。"""
        path = f"/backend-api/conversation/{conversation_id}"
        headers = self._headers(path, {
            "Accept": "*/*",
            "Content-Type": "application/json",
            "Referer": f"{self.base_url}/c/{conversation_id}",
            "X-OpenAI-Target-Route": "/backend-api/conversation/{conversation_id}",
        })
        response = self.session.patch(
            self.base_url + path,
            headers=headers,
            json={"is_visible": False},
            timeout=60,
        )
        ensure_ok(response, path)
        return response.json()

    def _list_recent_conversations(
        self,
        limit: int = 5,
        offset: int = 0,
        timeout_secs: float = 10.0,
        strict_schema: bool = False,
        *, deadline_monotonic: float | None = None, connect_timeout_secs: float | None = 10.0,
        minimum_budget_secs: float | None = None,
    ) -> list[Dict[str, Any]]:
        """列出最近的对话列表，按更新时间倒序。

        当 SSE 流太短导致 conversation_id 丢失时，可以通过此方法
        查找最近创建的对话来恢复 conversation_id。
        """
        path = f"/backend-api/conversations?offset={offset}&limit={limit}&order=updated&conversation_filter=all"
        options = self._image_request_options(timeout_secs)
        if deadline_monotonic is not None:
            existing = options.get("_account_request_deadline_monotonic")
            options["_account_request_deadline_monotonic"] = (
                min(existing, deadline_monotonic) if existing is not None else deadline_monotonic
            )
        if connect_timeout_secs is not None:
            options["_account_request_connect_timeout_secs"] = connect_timeout_secs
        if minimum_budget_secs is not None:
            options["_account_request_minimum_budget_secs"] = minimum_budget_secs
        try:
            response = self.session.get(
                self.base_url + path,
                headers=self._headers(path, {"Accept": "application/json"}),
                **options,
            )
            ensure_ok(response, path)
            data = response.json()
            if not strict_schema:
                if not isinstance(data, dict):
                    return []
                items = data.get("items") or data.get("conversations") or []
                return items if isinstance(items, list) else []
            if strict_schema and not isinstance(data, dict):
                raise RuntimeError("recent conversations response is not an object")
            if isinstance(data, dict) and "items" in data:
                items = data["items"]
            elif isinstance(data, dict) and "conversations" in data:
                items = data["conversations"]
            else:
                if strict_schema:
                    raise RuntimeError("recent conversations response is missing the conversation list")
                return []
            if not isinstance(items, list):
                if strict_schema:
                    raise RuntimeError("recent conversations response has an invalid conversation list")
                return []
            if strict_schema:
                if len(items) > limit:
                    raise RuntimeError("recent conversations response exceeds the requested limit")
                for item in items:
                    if not isinstance(item, dict):
                        raise RuntimeError("recent conversations response contains an invalid conversation")
                    conversation_id = item.get("id") or item.get("conversation_id")
                    if not isinstance(conversation_id, str) or not conversation_id.strip():
                        raise RuntimeError("recent conversations response contains a conversation without an id")
            return items
        except Exception as exc:
            logger.debug({"event": "list_conversations_failed", "error": str(exc)})
            if strict_schema:
                raise
            return []

    def find_conversation_by_prompt(self, prompt: str, started_at: float, timeout_secs: float = 10.0) -> str:
        """根据 prompt 和开始时间，从最近对话列表中查找匹配的 conversation_id。

        当 SSE 流太短导致 conversation_id 丢失时，使用此方法恢复。
        通过对比 prompt 关键词和时间戳来匹配最可能的对话。

        参数：
            prompt: 用户输入的 prompt 文本
            started_at: 请求开始的时间戳（epoch seconds）
            timeout_secs: 请求超时秒数

        返回：
            匹配的 conversation_id，如果未找到返回空字符串
        """
        items = self._list_recent_conversations(limit=10, timeout_secs=timeout_secs)
        if not items:
            return ""
        # 筛选在 started_at 之前或附近创建的对话（最多往前 5 分钟）
        # ChatGPT 的 updated_at 通常晚于实际请求时间
        prompt_lower = str(prompt or "").lower().strip()
        best_match = ""
        best_score = 0.0
        for item in items:
            # item 可能是完整的 conversation 对象或摘要
            conv_id = str(item.get("id") or item.get("conversation_id") or "")
            if not conv_id:
                continue
            # 检查时间范围：对话的 updated_at 应该在请求开始时间之后（或附近）
            updated_at = float(item.get("update_time") or item.get("updated_at") or 0)
            if updated_at and started_at and (updated_at < started_at - 30 or updated_at > started_at + 600):
                continue
            # 匹配 prompt 关键词
            title = str(item.get("title") or "").lower()
            # 计算匹配分数
            score = 0.0
            if prompt_lower and title:
                # 简单的关键词匹配
                prompt_words = set(prompt_lower.split())
                title_words = set(title.split())
                common = prompt_words & title_words
                if common:
                    score = len(common) / max(len(prompt_words), 1)
            # 图生图通常标题为 "Image" 开头
            if title.startswith("image"):
                score += 0.3
            if score > best_score:
                best_score = score
                best_match = conv_id
        if best_match and best_score > 0.1:
            logger.info({
                "event": "conversation_prompt_match_found",
                "conversation_id": best_match,
                "match_score": round(best_score, 2),
            })
            return best_match
        # 如果没有标题匹配，返回最新的对话（时间最近的）
        for item in items:
            conv_id = str(item.get("id") or item.get("conversation_id") or "")
            updated_at = float(item.get("update_time") or item.get("updated_at") or 0)
            if conv_id and updated_at and started_at and updated_at >= started_at - 30:
                logger.info({
                    "event": "conversation_latest_match",
                    "conversation_id": conv_id,
                    "updated_at": updated_at,
                })
                return conv_id
        return ""

    @staticmethod
    def _editable_prompt(fixed_prompt: str, user_prompt_text: str) -> str:
        extra = str(user_prompt_text or "").strip()
        return fixed_prompt if not extra else fixed_prompt + "\n\n以下是用户补充需求，请直接结合执行：\n" + extra

    def export_ppt_zip(
            self,
            base64_images: list[str] | None,
            prompt: str,
            output_dir: str | Path = EDITABLE_FILE_PPT_OUTPUT_DIR,
            timeout_secs: float = EDITABLE_FILE_TIMEOUT_SECS,
            poll_interval_secs: float = EDITABLE_FILE_POLL_INTERVAL_SECS,
    ) -> EditableFileExportResult:
        return self._export_editable_file_zip(
            base64_images or [],
            self._editable_prompt(EDITABLE_FILE_PPT_PROMPT, prompt),
            output_dir,
            primary_label="ppt",
            primary_suffixes=(".ppt", ".pptx"),
            primary_mime_types=EDITABLE_PPT_MIME_TYPES,
            primary_mime_keywords=("presentationml.presentation", "ms-powerpoint"),
            primary_default_extension=".pptx",
            export_file_re=EDITABLE_PPT_EXPORT_FILE_RE,
            timeout_secs=timeout_secs,
            poll_interval_secs=poll_interval_secs,
        )

    def export_psd_zip(
            self,
            base64_images: list[str],
            prompt: str,
            output_dir: str | Path = EDITABLE_FILE_PSD_OUTPUT_DIR,
            timeout_secs: float = EDITABLE_FILE_TIMEOUT_SECS,
            poll_interval_secs: float = EDITABLE_FILE_POLL_INTERVAL_SECS,
    ) -> EditableFileExportResult:
        if not base64_images:
            raise ValueError("base64_images is empty")
        return self._export_editable_file_zip(
            base64_images,
            self._editable_prompt(EDITABLE_FILE_PSD_PROMPT, prompt),
            output_dir,
            primary_label="psd",
            primary_suffixes=(".psd",),
            primary_mime_types=EDITABLE_PSD_MIME_TYPES,
            primary_mime_keywords=("photoshop",),
            primary_default_extension=".psd",
            export_file_re=EDITABLE_PSD_EXPORT_FILE_RE,
            timeout_secs=timeout_secs,
            poll_interval_secs=poll_interval_secs,
        )

    def _export_editable_file_zip(
            self,
            base64_images: list[str],
            prompt: str,
            output_dir: str | Path,
            *,
            primary_label: str,
            primary_suffixes: tuple[str, ...],
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
            primary_default_extension: str,
            export_file_re: re.Pattern[str],
            timeout_secs: float,
            poll_interval_secs: float,
    ) -> EditableFileExportResult:
        if not self.access_token:
            raise RuntimeError("access_token is required for editable file export")
        self.client_version = EDITABLE_FILE_CLIENT_VERSION
        self.client_build_number = EDITABLE_FILE_CLIENT_BUILD_NUMBER
        self.session.headers["OAI-Client-Version"] = EDITABLE_FILE_CLIENT_VERSION
        self.session.headers["OAI-Client-Build-Number"] = EDITABLE_FILE_CLIENT_BUILD_NUMBER
        output_path = Path(output_dir).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        uploaded = [self._upload_editable_base64_image(item, index) for index, item in enumerate(base64_images, start=1)]
        conduit_token = self._prepare_editable_conversation(prompt, [item["mime_type"] for item in uploaded])
        conversation_id = self._run_editable_conversation(prompt, uploaded, conduit_token)
        artifacts = self._wait_editable_output_artifacts(
            conversation_id,
            primary_label,
            primary_suffixes,
            primary_mime_types,
            primary_mime_keywords,
            export_file_re,
            timeout_secs,
            poll_interval_secs,
        )
        downloaded = [self._download_editable_artifact(
            conversation_id,
            item,
            output_path,
            primary_mime_types,
            primary_mime_keywords,
            primary_default_extension,
        ) for item in artifacts]
        primary_path = next((item for item in downloaded if item.suffix.lower() in primary_suffixes), None)
        zip_path = next((item for item in downloaded if item.suffix.lower() == ".zip"), None)
        if not primary_path or not zip_path:
            raise RuntimeError(f"download finished but did not get both {primary_label} and zip files: {downloaded}")
        return EditableFileExportResult(conversation_id=conversation_id, primary_path=primary_path, zip_path=zip_path)

    def _upload_editable_base64_image(self, base64_image: str, index: int) -> Dict[str, Any]:
        data, file_name, mime_type, width, height = self._decode_editable_base64_image(base64_image, index)
        path = "/backend-api/files"
        response = self.session.post(
            self.base_url + path,
            headers=self._headers(path, {"Accept": "*/*", "Content-Type": "application/json"}),
            json={
                "file_name": file_name,
                "file_size": len(data),
                "use_case": "multimodal",
                "timezone_offset_min": -480,
                "reset_rate_limits": False,
                "store_in_library": True,
                "library_persistence_mode": "opportunistic",
            },
            timeout=60,
        )
        ensure_ok(response, path)
        payload = response.json()
        upload_url = str(payload.get("upload_url") or "")
        file_id = str(payload.get("file_id") or "")
        if not upload_url or not file_id:
            raise RuntimeError(f"invalid upload response: {payload}")
        response = self.session.put(
            upload_url,
            headers={
                "Content-Type": mime_type,
                "x-ms-blob-type": "BlockBlob",
                "x-ms-version": "2020-04-08",
                "Origin": self.base_url,
                "Referer": self.base_url + "/",
                "User-Agent": self.user_agent,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.8",
            },
            data=data,
            timeout=120,
        )
        ensure_ok(response, "image_upload")
        path = f"/backend-api/files/{file_id}/uploaded"
        response = self.session.post(
            self.base_url + path,
            headers=self._headers(path, {"Accept": "*/*", "Content-Type": "application/json"}),
            data="{}",
            timeout=60,
        )
        ensure_ok(response, path)
        return {
            "file_id": file_id,
            "library_file_id": str(payload.get("library_file_id") or ""),
            "file_name": file_name,
            "file_size": len(data),
            "mime_type": mime_type,
            "width": width,
            "height": height,
        }

    def _decode_editable_base64_image(self, base64_image: str, index: int) -> tuple[bytes, str, str, int, int]:
        raw = str(base64_image or "").strip()
        if not raw:
            raise ValueError("base64 image is empty")
        mime_type = ""
        payload = raw
        match = re.match(r"^data:([^;]+);base64,(.*)$", raw, re.IGNORECASE | re.DOTALL)
        if match:
            mime_type = str(match.group(1) or "").strip().lower()
            payload = str(match.group(2) or "").strip()
        data = base64.b64decode(payload)
        image = Image.open(BytesIO(data))
        image.load()
        width, height = image.size
        mime_type = Image.MIME.get(image.format, mime_type or "image/png")
        extension = mimetypes.guess_extension(mime_type) or ".png"
        return data, f"image_{index}{extension}", mime_type, width, height

    def _prepare_editable_conversation(self, prompt: str, attachment_mime_types: list[str]) -> str:
        path = "/backend-api/f/conversation/prepare"
        payload: Dict[str, Any] = {
            "action": "next",
            "fork_from_shared_post": False,
            "parent_message_id": "client-created-root",
            "model": EDITABLE_FILE_MODEL,
            "client_prepare_state": "success",
            "timezone_offset_min": -480,
            "timezone": "Asia/Shanghai",
            "conversation_mode": {"kind": "primary_assistant"},
            "system_hints": [],
            "partial_query": {"id": new_uuid(), "author": {"role": "user"}, "content": {"content_type": "text", "parts": [prompt]}},
            "supports_buffering": True,
            "supported_encodings": ["v1"],
            "client_contextual_info": {"app_name": "chatgpt.com"},
            "thinking_effort": EDITABLE_FILE_THINKING_EFFORT,
        }
        if attachment_mime_types:
            payload["attachment_mime_types"] = attachment_mime_types
        response = self.session.post(
            self.base_url + path,
            headers=self._headers(path, {"Accept": "*/*", "Content-Type": "application/json", "X-Conduit-Token": "no-token"}),
            json=payload,
            timeout=60,
        )
        ensure_ok(response, path)
        conduit_token = str(response.json().get("conduit_token") or "")
        if not conduit_token:
            raise RuntimeError(f"missing conduit_token: {response.text}")
        return conduit_token

    def _run_editable_conversation(self, prompt: str, uploaded: list[Dict[str, Any]], conduit_token: str) -> str:
        self._bootstrap()
        requirements = self._get_chat_requirements()
        message: Dict[str, Any] = {"id": new_uuid(), "author": {"role": "user"}, "create_time": time.time()}
        if uploaded:
            parts = [{
                "content_type": "image_asset_pointer",
                "asset_pointer": f"sediment://{item['file_id']}",
                "size_bytes": item["file_size"],
                "width": item["width"],
                "height": item["height"],
            } for item in uploaded]
            parts.append(prompt)
            message["content"] = {"content_type": "multimodal_text", "parts": parts}
            message["metadata"] = {
                "attachments": [{
                    "id": item["file_id"],
                    "size": item["file_size"],
                    "name": item["file_name"],
                    "mime_type": item["mime_type"],
                    "width": item["width"],
                    "height": item["height"],
                    "source": "library",
                    "library_file_id": item["library_file_id"],
                    "is_big_paste": False,
                } for item in uploaded],
                "developer_mode_connector_ids": [],
                "selected_sources": [],
                "selected_github_repos": [],
                "selected_all_github_repos": False,
                "serialization_metadata": {"custom_symbol_offsets": []},
            }
        else:
            message["content"] = {"content_type": "text", "parts": [prompt]}
        path = "/backend-api/f/conversation"
        response = self.session.post(
            self.base_url + path,
            headers=self._image_headers(path, requirements, conduit_token, "text/event-stream"),
            json={
                "action": "next",
                "messages": [message],
                "parent_message_id": "client-created-root",
                "model": EDITABLE_FILE_MODEL,
                "client_prepare_state": "sent",
                "timezone_offset_min": -480,
                "timezone": "Asia/Shanghai",
                "conversation_mode": {"kind": "primary_assistant"},
                "enable_message_followups": True,
                "system_hints": [],
                "supports_buffering": True,
                "supported_encodings": ["v1"],
                "client_contextual_info": {
                    "is_dark_mode": False,
                    "time_since_loaded": 401,
                    "page_height": 1138,
                    "page_width": 803,
                    "pixel_ratio": 2,
                    "screen_height": 1440,
                    "screen_width": 2560,
                    "app_name": "chatgpt.com",
                },
                "paragen_cot_summary_display_override": "allow",
                "force_parallel_switch": "auto",
                "thinking_effort": EDITABLE_FILE_THINKING_EFFORT,
            },
            timeout=300,
            stream=True,
        )
        ensure_ok(response, path)
        conversation_id = ""
        try:
            for payload in iter_sse_payloads(response):
                if payload == "[DONE]":
                    break
                conversation_id = conversation_id or self._find_editable_value(payload, "conversation_id")
        finally:
            response.close()
        if not conversation_id:
            raise RuntimeError("conversation_id not found in stream")
        return conversation_id

    def _wait_editable_output_artifacts(
            self,
            conversation_id: str,
            primary_label: str,
            primary_suffixes: tuple[str, ...],
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
            export_file_re: re.Pattern[str],
            timeout_secs: float,
            poll_interval_secs: float,
    ) -> list[EditableFileArtifact]:
        deadline = time.time() + timeout_secs
        while time.time() < deadline:
            try:
                conversation = self._get_editable_conversation_detail(conversation_id)
            except UpstreamHTTPError as exc:
                if exc.status_code in {404, 409, 423, 429, 500, 502, 503, 504}:
                    time.sleep(poll_interval_secs)
                    continue
                raise
            targeted = self._pick_editable_target_artifacts(
                self._extract_editable_artifacts(conversation, export_file_re),
                primary_suffixes,
                primary_mime_types,
                primary_mime_keywords,
            )
            if targeted:
                return targeted
            time.sleep(poll_interval_secs)
        raise RuntimeError(f"timed out waiting for {primary_label}/zip outputs")

    def _get_editable_conversation_detail(self, conversation_id: str) -> Dict[str, Any]:
        path = f"/backend-api/conversation/{conversation_id}"
        response = self.session.get(self.base_url + path, headers=self._editable_conversation_document_headers(path, conversation_id), timeout=60)
        ensure_ok(response, path)
        return response.json()

    def _editable_browser_headers(self, path: str, conversation_id: str) -> Dict[str, str]:
        headers = self._headers(path, {"Accept": "*/*"})
        headers["Referer"] = f"{self.base_url}/c/{conversation_id}"
        return headers

    def _editable_conversation_document_headers(self, path: str, conversation_id: str) -> Dict[str, str]:
        headers = self._editable_browser_headers(path, conversation_id)
        headers["X-OpenAI-Target-Route"] = "/backend-api/conversation/{conversation_id}"
        return headers

    def _extract_editable_artifacts(self, conversation: Dict[str, Any], export_file_re: re.Pattern[str]) -> list[EditableFileArtifact]:
        artifacts: dict[str, EditableFileArtifact] = {}
        for node in sorted((conversation.get("mapping") or {}).values(), key=lambda item: float(((item or {}).get("message") or {}).get("create_time") or 0.0)):
            message = (node or {}).get("message") or {}
            message_id = str(message.get("id") or "")
            author_role = str(((message.get("author") or {}).get("role") or "")).strip()
            if author_role not in {"assistant", "tool"}:
                continue
            create_time = float(message.get("create_time") or 0.0)
            message_text = self._editable_message_text(message)
            for artifact in self._extract_editable_message_artifacts(message, message_id, author_role, create_time, export_file_re):
                key = artifact.attachment_id or artifact.file_id or artifact.name or artifact.sandbox_path
                if key:
                    artifacts[key] = self._merge_editable_artifact(artifacts.get(key), artifact)
            for export_path in self._extract_editable_export_paths(message_text, export_file_re):
                inferred = EditableFileArtifact(name=Path(export_path).name, create_time=create_time, author_role=author_role, sandbox_path=export_path, message_id=message_id)
                artifacts[export_path] = self._merge_editable_artifact(artifacts.get(export_path), inferred)
        return sorted(artifacts.values(), key=lambda item: item.create_time)

    def _extract_editable_message_artifacts(
            self,
            message: Dict[str, Any],
            message_id: str,
            author_role: str,
            create_time: float,
            export_file_re: re.Pattern[str],
    ) -> list[EditableFileArtifact]:
        artifacts: list[EditableFileArtifact] = []
        for item in (message.get("metadata") or {}).get("attachments") or []:
            artifact = self._editable_artifact_from_dict(item, message_id, author_role, create_time, export_file_re)
            if artifact:
                artifacts.append(artifact)
        for obj in self._walk_search_dicts(message):
            artifact = self._editable_artifact_from_dict(obj, message_id, author_role, create_time, export_file_re)
            if artifact:
                artifacts.append(artifact)
        return artifacts

    def _editable_artifact_from_dict(
            self,
            payload: Dict[str, Any],
            message_id: str,
            author_role: str,
            create_time: float,
            export_file_re: re.Pattern[str],
    ) -> EditableFileArtifact | None:
        if not ({"id", "file_id", "asset_pointer", "name", "file_name", "filename", "mime_type", "mimeType"} & set(payload.keys())):
            return None
        attachment_id = self._match_editable_file_id(str(payload.get("id") or ""))
        file_id = self._match_editable_file_id(str(payload.get("file_id") or ""))
        name = self._sanitize_editable_filename(str(payload.get("name") or payload.get("file_name") or payload.get("filename") or payload.get("title") or "").strip())
        mime_type = self._clean_editable_mime_type(payload.get("mime_type") or payload.get("mimeType") or "")
        for asset_id in EDITABLE_ASSET_POINTER_RE.findall(str(payload.get("asset_pointer") or "")):
            attachment_id = attachment_id or asset_id
            file_id = file_id or asset_id
        if not attachment_id or not file_id:
            ids = self._extract_editable_file_ids(json.dumps(payload, ensure_ascii=False))
            attachment_id = attachment_id or (ids[0] if ids else "")
            file_id = file_id or (ids[0] if ids else "")
        if not attachment_id and not file_id:
            return None
        return EditableFileArtifact(
            attachment_id=attachment_id,
            file_id=file_id,
            name=name,
            mime_type=mime_type,
            create_time=create_time,
            author_role=author_role,
            sandbox_path=(self._extract_editable_export_paths(payload, export_file_re) or [""])[0],
            message_id=message_id,
        )

    def _pick_editable_target_artifacts(
            self,
            artifacts: list[EditableFileArtifact],
            primary_suffixes: tuple[str, ...],
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
    ) -> list[EditableFileArtifact]:
        primary = next((item for item in reversed(artifacts) if self._looks_like_editable_primary(item, primary_suffixes, primary_mime_types, primary_mime_keywords)), None)
        zip_item = next((item for item in reversed(artifacts) if self._looks_like_editable_zip(item)), None)
        return [primary, zip_item] if primary and zip_item else []

    def _download_editable_artifact(
            self,
            conversation_id: str,
            artifact: EditableFileArtifact,
            output_dir: Path,
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
            primary_default_extension: str,
    ) -> Path:
        download_url = self._resolve_editable_download_url(conversation_id, artifact)
        if not download_url:
            raise RuntimeError(f"download url not found for artifact: {artifact}")
        response = self.session.get(download_url, timeout=300)
        ensure_ok(response, "artifact_download")
        content_type = self._clean_editable_mime_type(response.headers.get("Content-Type") or artifact.mime_type)
        file_name = self._resolve_editable_output_name(artifact, response.url, response.headers.get("Content-Disposition"), content_type, primary_mime_types, primary_mime_keywords, primary_default_extension)
        target_path = self._unique_editable_path(output_dir / file_name)
        target_path.write_bytes(response.content)
        return target_path

    def _resolve_editable_download_url(self, conversation_id: str, artifact: EditableFileArtifact) -> str:
        ids: list[str] = []
        for item in (artifact.attachment_id, artifact.file_id):
            if item and item not in ids:
                ids.append(item)
        if artifact.sandbox_path and artifact.message_id:
            path = f"/backend-api/conversation/{conversation_id}/interpreter/download"
            response = self.session.get(
                self.base_url + path,
                headers=self._editable_download_headers(path, conversation_id, "/backend-api/conversation/{conversation_id}/interpreter/download"),
                params={"message_id": artifact.message_id, "sandbox_path": artifact.sandbox_path},
                timeout=60,
            )
            if 200 <= response.status_code < 300:
                url = self._download_url_from_response(response)
                if url:
                    return url
        for attachment_id in ids:
            path = f"/backend-api/conversation/{conversation_id}/attachment/{attachment_id}/download"
            response = self.session.get(
                self.base_url + path,
                headers=self._editable_download_headers(path, conversation_id, "/backend-api/conversation/{conversation_id}/attachment/{attachment_id}/download"),
                timeout=60,
            )
            if 200 <= response.status_code < 300:
                url = self._download_url_from_response(response)
                if url:
                    return url
        for file_id in ids:
            path = f"/backend-api/files/download/{file_id}"
            response = self.session.get(
                self.base_url + path,
                headers=self._editable_download_headers(path, conversation_id, "/backend-api/files/download/{file_id}"),
                params={"post_id": "", "inline": "false"},
                timeout=60,
            )
            if 200 <= response.status_code < 300:
                url = self._download_url_from_response(response)
                if url:
                    return url
        for file_id in ids:
            path = f"/backend-api/files/{file_id}/download"
            response = self.session.get(
                self.base_url + path,
                headers=self._editable_download_headers(path, conversation_id, "/backend-api/files/download/{file_id}"),
                timeout=60,
            )
            if 200 <= response.status_code < 300:
                url = self._download_url_from_response(response)
                if url:
                    return url
        return ""

    def _editable_download_headers(self, path: str, conversation_id: str, route: str) -> Dict[str, str]:
        headers = self._editable_browser_headers(path, conversation_id)
        headers["X-OpenAI-Target-Route"] = route
        return headers

    @staticmethod
    def _download_url_from_response(response: Any) -> str:
        try:
            payload = response.json()
        except Exception:
            payload = {}
        return str(payload.get("download_url") or payload.get("url") or "")

    def _resolve_editable_output_name(
            self,
            artifact: EditableFileArtifact,
            final_url: str,
            content_disposition: str | None,
            content_type: str,
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
            primary_default_extension: str,
    ) -> str:
        file_name = self._sanitize_editable_filename(artifact.name)
        if not file_name and artifact.sandbox_path:
            file_name = self._sanitize_editable_filename(Path(artifact.sandbox_path).name)
        if not file_name:
            file_name = self._sanitize_editable_filename(self._editable_filename_from_content_disposition(content_disposition or ""))
        if not file_name:
            file_name = self._sanitize_editable_filename(Path(urlparse(final_url).path).name)
        extension = self._editable_extension_from_mime_type(content_type, primary_mime_types, primary_mime_keywords, primary_default_extension)
        return f"artifact{extension}" if not file_name else (file_name if Path(file_name).suffix else file_name + extension)

    def _find_editable_value(self, payload: Any, key: str) -> str:
        if isinstance(payload, str):
            match = SEARCH_CONVERSATION_ID_RE.search(payload) if key == "conversation_id" else None
            if match:
                return match.group(1)
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return ""
        if isinstance(payload, dict):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
            return next((found for item in payload.values() if (found := self._find_editable_value(item, key))), "")
        if isinstance(payload, list):
            return next((found for item in payload if (found := self._find_editable_value(item, key))), "")
        return ""

    def _extract_editable_file_ids(self, text: str) -> list[str]:
        values: list[str] = []
        for item in EDITABLE_ASSET_POINTER_RE.findall(text):
            if item not in values:
                values.append(item)
        for item in FILE_ID_RE.findall(text):
            if item not in values:
                values.append(item)
        return values

    @staticmethod
    def _match_editable_file_id(value: str) -> str:
        match = FILE_ID_RE.search(value)
        return match.group(1) if match else ""

    @staticmethod
    def _clean_editable_mime_type(value: Any) -> str:
        text = str(value or "").strip().lower()
        return text.split(";", 1)[0] if "/" in text else ""

    def _looks_like_editable_primary(
            self,
            artifact: EditableFileArtifact,
            primary_suffixes: tuple[str, ...],
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
    ) -> bool:
        path, name, mime = artifact.sandbox_path.lower(), artifact.name.lower(), artifact.mime_type
        return name.endswith(primary_suffixes) or path.endswith(primary_suffixes) or mime in primary_mime_types or any(keyword in mime for keyword in primary_mime_keywords)

    @staticmethod
    def _looks_like_editable_zip(artifact: EditableFileArtifact) -> bool:
        path, name, mime = artifact.sandbox_path.lower(), artifact.name.lower(), artifact.mime_type
        return name.endswith(".zip") or path.endswith(".zip") or mime in EDITABLE_ZIP_MIME_TYPES or mime.endswith("/zip")

    @staticmethod
    def _editable_extension_from_mime_type(
            mime_type: str,
            primary_mime_types: set[str],
            primary_mime_keywords: tuple[str, ...],
            primary_default_extension: str,
    ) -> str:
        if mime_type in primary_mime_types or any(keyword in mime_type for keyword in primary_mime_keywords):
            return primary_default_extension
        if mime_type in EDITABLE_ZIP_MIME_TYPES or mime_type.endswith("/zip"):
            return ".zip"
        return mimetypes.guess_extension(mime_type) or ""

    @staticmethod
    def _editable_filename_from_content_disposition(content_disposition: str) -> str:
        extended_match = re.search(r"filename\*=UTF-8''([^;]+)", content_disposition, re.IGNORECASE)
        if extended_match:
            return unquote(extended_match.group(1)).strip()
        plain_match = re.search(r'filename="([^"]+)"', content_disposition, re.IGNORECASE)
        return plain_match.group(1).strip() if plain_match else ""

    @staticmethod
    def _sanitize_editable_filename(value: str) -> str:
        return Path(str(value or "").strip()).name.replace("\x00", "").strip()

    @staticmethod
    def _unique_editable_path(path: Path) -> Path:
        if not path.exists():
            return path
        for index in range(1, 1000):
            candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"failed to allocate output path for {path}")

    @staticmethod
    def _merge_editable_artifact(current: EditableFileArtifact | None, latest: EditableFileArtifact) -> EditableFileArtifact:
        if current is None:
            return latest
        return EditableFileArtifact(
            attachment_id=latest.attachment_id or current.attachment_id,
            file_id=latest.file_id or current.file_id,
            name=latest.name or current.name,
            mime_type=latest.mime_type or current.mime_type,
            create_time=max(current.create_time, latest.create_time),
            author_role=latest.author_role or current.author_role,
            sandbox_path=latest.sandbox_path or current.sandbox_path,
            message_id=latest.message_id or current.message_id,
        )

    @staticmethod
    def _editable_message_text(message: Any) -> str:
        if not isinstance(message, dict):
            return ""
        content = message.get("content") or {}
        parts: list[str] = []
        if isinstance(content, dict):
            if isinstance(content.get("text"), str):
                parts.append(content["text"])
            for part in content.get("parts") or []:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    parts.extend(str(part.get(key) or "") for key in ("text", "asset_pointer", "model_set_context") if part.get(key))
        if isinstance(message.get("content"), str):
            parts.append(str(message["content"]))
        return "\n".join(part for part in parts if part).strip()

    @staticmethod
    def _extract_editable_export_paths(payload: Any, export_file_re: re.Pattern[str]) -> list[str]:
        if isinstance(payload, str):
            text = payload
        else:
            try:
                text = json.dumps(payload, ensure_ascii=False)
            except Exception:
                text = str(payload)
        values: list[str] = []
        for item in export_file_re.findall(text):
            path = str(item or "").strip()
            if path and path not in values:
                values.append(path)
        return values

    def search(self, prompt: str, model: str = SEARCH_MODEL, timeout_secs: float = SEARCH_TIMEOUT_SECS,
               poll_interval_secs: float = SEARCH_POLL_INTERVAL_SECS) -> Dict[str, Any]:
        if not self.access_token:
            raise RuntimeError("access_token is required for search")
        self.search_request_message_id = getattr(self, "text_request_message_id", "") or new_uuid()
        from services.request_context import current_request
        context = current_request.get()
        if context is not None:
            if self.search_request_message_id != context.receipt()["request_message_id"]:
                raise RuntimeError("original search request identity changed")
            # The upstream may resolve its client-created-root placeholder to
            # a server node. The actual user UUID, not that placeholder, is
            # the durable lookup boundary; its real parent is read from GET.
            context.admission.update_claim(context, request_parent_message_id="",
                                           _submission_parent_message_id="client-created-root")
        conduit_token = self._prepare_search_conversation(prompt, model)
        self._bootstrap()
        conversation_id = self._run_search_conversation(prompt, conduit_token, model)
        return self._wait_search_result(conversation_id, timeout_secs, poll_interval_secs)

    def _prepare_search_conversation(self, prompt: str, model: str) -> str:
        path = "/backend-api/f/conversation/prepare"
        response = self.session.post(
            self.base_url + path,
            headers=self._headers(path, {"Accept": "*/*", "Content-Type": "application/json", "X-Conduit-Token": "no-token"}),
            json={
                "action": "next",
                "fork_from_shared_post": False,
                "parent_message_id": "client-created-root",
                "model": model,
                "client_prepare_state": "success",
                "timezone_offset_min": -480,
                "timezone": "Asia/Shanghai",
                "conversation_mode": {"kind": "primary_assistant"},
                "system_hints": ["search"],
                "partial_query": {"id": self.search_request_message_id, "author": {"role": "user"}, "content": {"content_type": "text", "parts": [prompt]}},
                "supports_buffering": True,
                "supported_encodings": ["v1"],
                "client_contextual_info": {"app_name": "chatgpt.com"},
            },
            timeout=60,
        )
        ensure_ok(response, path)
        token = str(response.json().get("conduit_token") or "")
        if not token:
            raise RuntimeError("missing conduit_token")
        return token

    def _run_search_conversation(self, prompt: str, conduit_token: str, model: str) -> str:
        requirements = self._get_chat_requirements()
        path = "/backend-api/f/conversation"
        response = self.session.post(
            self.base_url + path,
            headers=self._image_headers(path, requirements, conduit_token, "text/event-stream"),
            json={
                "action": "next",
                "messages": [{
                    "id": self.search_request_message_id,
                    "author": {"role": "user"},
                    "create_time": time.time(),
                    "content": {"content_type": "text", "parts": [prompt]},
                    "metadata": {
                        "developer_mode_connector_ids": [],
                        "selected_github_repos": [],
                        "selected_all_github_repos": False,
                        "system_hints": ["search"],
                        "serialization_metadata": {"custom_symbol_offsets": []},
                    },
                }],
                "parent_message_id": "client-created-root",
                "model": model,
                "client_prepare_state": "success",
                "timezone_offset_min": -480,
                "timezone": "Asia/Shanghai",
                "conversation_mode": {"kind": "primary_assistant"},
                "enable_message_followups": True,
                "system_hints": [],
                "supports_buffering": True,
                "supported_encodings": ["v1"],
                "force_use_search": True,
                "client_reported_search_source": "conversation_composer_web_icon",
                "client_contextual_info": {"is_dark_mode": False, "time_since_loaded": 36, "page_height": 925, "page_width": 886, "pixel_ratio": 2, "screen_height": 1440, "screen_width": 2560, "app_name": "chatgpt.com"},
                "paragen_cot_summary_display_override": "allow",
                "force_parallel_switch": "auto",
            },
            timeout=300,
            stream=True,
        )
        ensure_ok(response, path)
        conversation_id = ""
        done = False
        from services.request_context import current_request
        context = current_request.get()
        try:
            for payload in iter_sse_payloads(response):
                observed_id = self._find_search_value(payload, "conversation_id")
                if observed_id:
                    if conversation_id and observed_id != conversation_id:
                        raise RuntimeError("original search conversation identity changed")
                    conversation_id = observed_id
                    if context is not None:
                        original_id = context.receipt().get("conversation_id")
                        if original_id and original_id != observed_id:
                            raise RuntimeError("original search conversation identity changed")
                        context.admission.update_claim(context, conversation_id=observed_id)
                if payload == "[DONE]":
                    done = True
                    break
        finally:
            response.close()
        if not conversation_id:
            raise RuntimeError("conversation_id not found in stream")
        if not done:
            raise RuntimeError("original search stream ended without its terminal event")
        return conversation_id

    def _wait_search_result(self, conversation_id: str, timeout_secs: float, poll_interval_secs: float) -> Dict[str, Any]:
        deadline = time.time() + timeout_secs
        last_result: Dict[str, Any] | None = None
        while time.time() < deadline:
            try:
                last_result = self._extract_search_result(conversation_id, self._get_search_conversation(conversation_id))
            except UpstreamHTTPError as exc:
                if exc.status_code not in {404, 409, 423, 429, 500, 502, 503, 504}:
                    raise
            if last_result and last_result.get("answer") and last_result.get("status") == "finished_successfully":
                return last_result
            time.sleep(poll_interval_secs)
        raise RuntimeError(f"timed out waiting for search result: {conversation_id}")

    def _get_search_conversation(self, conversation_id: str) -> Dict[str, Any]:
        path = f"/backend-api/conversation/{conversation_id}"
        headers = self._headers(path, {"Accept": "*/*"})
        headers["Referer"] = f"{self.base_url}/c/{conversation_id}"
        headers["X-OpenAI-Target-Route"] = "/backend-api/conversation/{conversation_id}"
        response = self.session.get(self.base_url + path, headers=headers, timeout=60)
        ensure_ok(response, path)
        return response.json()

    def _extract_search_result(self, conversation_id: str, conversation: Dict[str, Any]) -> Dict[str, Any]:
        from services.conversation_binding_service import ConversationBindingService
        recovered = ConversationBindingService._read_text_request_result(self, {
            "conversation_id": conversation_id,
            "request_message_id": self.search_request_message_id,
            "_chat_recovery": {"kind": "search"},
        }, document=conversation)
        if recovered["status"] == "succeeded":
            return recovered["_search_result"]
        return {"conversation_id": conversation_id, "status": recovered["status"], "answer": "", "sources": []}

    def _search_result_from_message(self, conversation_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Format only a final message already matched to its original request."""
        answer = self._search_message_text(message)
        sources = self._extract_search_sources(message)
        for url in SEARCH_URL_RE.findall(answer):
            url = self._clean_search_url(url)
            if url and all(item["url"] != url for item in sources):
                sources.append({"title": "", "url": url, "snippet": "", "source_type": ""})
        return {
            "conversation_id": conversation_id,
            "status": str(message.get("status") or ""),
            "answer": answer,
            "sources": sources,
            "assistant_message_id": str(message.get("id") or ""),
            "create_time": float(message.get("create_time") or 0.0),
        }

    def _extract_search_sources(self, payload: Any) -> list[Dict[str, str]]:
        sources: list[Dict[str, str]] = []
        for obj in self._walk_search_dicts(payload):
            metadata = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            url = self._clean_search_url(obj.get("url") or obj.get("link") or obj.get("source_url") or metadata.get("url"))
            if url and all(item["url"] != url for item in sources):
                sources.append({
                    "title": str(obj.get("title") or obj.get("name") or obj.get("source") or "").strip(),
                    "url": url,
                    "snippet": str(obj.get("snippet") or obj.get("text") or obj.get("description") or "").strip(),
                    "source_type": str(obj.get("type") or obj.get("source_type") or "").strip(),
                })
        return sources

    def _search_message_text(self, message: Any) -> str:
        content = message.get("content") if isinstance(message, dict) else {}
        parts = []
        if isinstance(content, dict):
            if isinstance(content.get("text"), str):
                parts.append(content["text"])
            for part in content.get("parts") or []:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    parts.extend(str(part.get(key) or "") for key in ("text", "summary", "content") if part.get(key))
        elif isinstance(content, str):
            parts.append(content)
        return "\n".join(part.strip() for part in parts if str(part).strip()).strip()

    def _find_search_value(self, payload: Any, key: str) -> str:
        if isinstance(payload, str):
            match = SEARCH_CONVERSATION_ID_RE.search(payload) if key == "conversation_id" else None
            if match:
                return match.group(1)
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return ""
        if isinstance(payload, dict):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
            return next((found for item in payload.values() if (found := self._find_search_value(item, key))), "")
        if isinstance(payload, list):
            return next((found for item in payload if (found := self._find_search_value(item, key))), "")
        return ""

    def _walk_search_dicts(self, payload: Any) -> list[Dict[str, Any]]:
        if isinstance(payload, dict):
            return [payload, *(item for value in payload.values() for item in self._walk_search_dicts(value))]
        if isinstance(payload, list):
            return [item for value in payload for item in self._walk_search_dicts(value)]
        return []

    def _clean_search_url(self, value: Any) -> str:
        return str(value or "").strip().rstrip(".,;，。；")

    @staticmethod
    def _add_unique(values: list[str], candidates: list[str]) -> None:
        for candidate in candidates:
            if candidate and candidate not in values:
                values.append(candidate)

    @classmethod
    def _extract_image_reference_ids(cls, payload: Any) -> tuple[list[str], list[str]]:
        file_ids: list[str] = []
        sediment_ids: list[str] = []

        def walk(value: Any) -> None:
            if isinstance(value, str):
                # 只提取真正的图片文件 ID（file_00000000... 格式）和 file-service:// URI
                cls._add_unique(file_ids, FILE_SERVICE_ID_RE.findall(value))
                cls._add_unique(file_ids, REAL_IMAGE_FILE_ID_RE.findall(value))
                cls._add_unique(sediment_ids, SEDIMENT_ID_RE.findall(value))
                return
            if isinstance(value, dict):
                for item in value.values():
                    walk(item)
                return
            if isinstance(value, list):
                for item in value:
                    walk(item)

        walk(payload)
        return file_ids, sediment_ids

    @classmethod
    def _has_image_asset_pointer(cls, payload: Any) -> bool:
        if isinstance(payload, dict):
            if str(payload.get("content_type") or "") == "image_asset_pointer":
                return True
            asset_pointer = str(payload.get("asset_pointer") or "")
            if asset_pointer.startswith(("file-service://", "sediment://")):
                return True
            return any(cls._has_image_asset_pointer(item) for item in payload.values())
        if isinstance(payload, list):
            return any(cls._has_image_asset_pointer(item) for item in payload)
        return False

    @staticmethod
    def _current_message_branch_ids(data: Dict[str, Any], request_message_id: str) -> set[str]:
        """Return the committed current branch from its leaf back to this request.

        A retained product conversation contains outputs from prior stages. A
        generated asset or refusal is attributable to the request being polled
        only when its submitted user message is on the authoritative
        ``current_node`` parent chain. Missing or divergent links are not
        guessed from timestamps or the newest image.
        """
        mapping = data.get("mapping") or {}
        current_node = str(data.get("current_node") or "").strip()
        request_message_id = str(request_message_id or "").strip()
        if not isinstance(mapping, dict) or not current_node or not request_message_id:
            return set()

        reversed_path: list[str] = []
        message_id = current_node
        while message_id and message_id not in reversed_path:
            node = mapping.get(message_id)
            if not isinstance(node, dict):
                return set()
            reversed_path.append(message_id)
            if message_id == request_message_id:
                break
            message_id = str(node.get("parent") or "").strip()
        if request_message_id not in reversed_path:
            return set()

        path = list(reversed(reversed_path))
        request_index = path.index(request_message_id)
        for message_id in path[request_index + 1:]:
            node = mapping.get(message_id) or {}
            message = node.get("message") if isinstance(node, dict) else {}
            author = message.get("author") if isinstance(message, dict) else {}
            if str(author.get("role") or "").strip().lower() == "user":
                return set(path[request_index:path.index(message_id)])
        return set(path[request_index:])

    def _extract_image_tool_records(
            self,
            data: Dict[str, Any],
            request_message_id: str,
    ) -> list[Dict[str, Any]]:
        """Extract image records only from this submitted request's current branch."""
        mapping = data.get("mapping") or {}
        branch_ids = self._current_message_branch_ids(data, request_message_id)
        if not branch_ids:
            return []
        records = []
        for message_id, node in mapping.items():
            if message_id not in branch_ids:
                continue
            message = (node or {}).get("message") or {}
            author = message.get("author") or {}
            metadata = message.get("metadata") or {}
            content = message.get("content") or {}
            role = str(author.get("role") or "").strip().lower()
            if role not in {"tool", "assistant"}:
                continue
            is_image_gen = metadata.get("async_task_type") == "image_gen"
            has_asset_pointer = self._has_image_asset_pointer(content) or self._has_image_asset_pointer(metadata)
            if role == "assistant" and not (is_image_gen or has_asset_pointer):
                continue
            file_ids, sediment_ids = self._extract_image_reference_ids({"content": content, "metadata": metadata})
            if not is_image_gen and not has_asset_pointer and not file_ids and not sediment_ids:
                continue
            records.append(
                {"message_id": message_id, "create_time": message.get("create_time") or 0, "file_ids": file_ids,
                 "sediment_ids": sediment_ids})
        return sorted(records, key=lambda item: item["create_time"])

    @staticmethod
    def _find_content_policy_error_in_conversation(
            data: Dict[str, Any], request_message_id: str,
    ) -> str:
        """Find a policy rejection only on the submitted request's current branch."""
        mapping = data.get("mapping") or {}
        branch_ids = OpenAIBackendAPI._current_message_branch_ids(data, request_message_id)
        if not branch_ids:
            return ""
        for message_id in branch_ids:
            node = mapping.get(message_id)
            message = (node or {}).get("message") or {}
            author = message.get("author") or {}
            role = str(author.get("role") or "").strip().lower()
            if role not in {"assistant", "tool"}:
                continue
            content = message.get("content") or {}
            # 提取消息文本
            text_parts: list[str] = []
            if isinstance(content, dict):
                msg_parts = content.get("parts") or []
                if isinstance(msg_parts, list):
                    for part in msg_parts:
                        if isinstance(part, str) and part.strip():
                            text_parts.append(part.strip())
                text_field = str(content.get("text") or "")
                if text_field.strip():
                    text_parts.append(text_field.strip())
            elif isinstance(content, str) and content.strip():
                text_parts.append(content.strip())
            msg_text = "\n".join(text_parts)
            if msg_text and _is_content_policy_error(msg_text):
                return msg_text[:500]
        return ""

    def _poll_image_results(
            self,
            conversation_id: str,
            timeout_secs: float = 120.0,
            initial_file_ids: list[str] | None = None,
            initial_sediment_ids: list[str] | None = None,
            request_message_id: str = "",
            require_fresh_result_ids: bool = False,
            initial_document: dict | None = None,
    ) -> tuple[list[str], list[str]]:
        """Poll the conversation document until image file ids appear or budget runs out.

        - The first authoritative read runs as soon as the account clock allows.
          Stream/asset signals do not add an unconditional initial or settle wait.
        - Subsequent polls are image_poll_interval_secs apart (default 10s).
        - On upstream 429 / 5xx or network errors, backs off exponentially
          (capped at 16s, +jitter) honoring Retry-After when present.
        - All sleeps stay within timeout_secs; on exhaustion raises ImagePollTimeoutError.
        """
        timeout_secs = self._image_active_timeout(timeout_secs)
        request_message_id = str(request_message_id or "").strip()
        if not request_message_id:
            raise RuntimeError("image result boundary unavailable: submitted message id missing")
        start = time.time()
        initial_pacing_wait = float(getattr(getattr(self, "progress_callback", None), "local_pacing_wait_secs", 0))
        attempt = 0
        interval = float(config.image_poll_interval_secs)
        file_ids: list[str] = []
        sediment_ids: list[str] = []
        self._add_unique(file_ids, initial_file_ids or [])
        self._add_unique(sediment_ids, initial_sediment_ids or [])
        has_initial_ids = bool(file_ids or sediment_ids)
        single_snapshot = initial_document is not None
        last_hit_key: tuple[tuple[str, ...], tuple[str, ...]] | None = (
            (tuple(file_ids), tuple(sediment_ids)) if has_initial_ids and single_snapshot else None
        )
        logger.info({
            "event": "image_poll_start",
            "conversation_id": conversation_id,
            "timeout_secs": timeout_secs,
            "initial_wait_secs": 0,
            "interval_secs": interval,
            "initial_file_ids": file_ids,
            "initial_sediment_ids": sediment_ids,
            "request_message_id": request_message_id,
        })

        def _remaining() -> float:
            pacing_wait = float(getattr(getattr(self, "progress_callback", None), "local_pacing_wait_secs", 0)) - initial_pacing_wait
            return operation_remaining(timeout_secs - (time.time() - start - pacing_wait))

        # Recovery has already read this exact conversation under the account
        # clock. Consume that fresh observation once; a second immediate GET
        # cannot fit a short recovery budget when the read interval is longer.
        # The recovery caller already enforced any pending-observation settle
        # window. Live streams instead get a first read before any fallback wait.

        def _retry_sleep(reason: str, status_code: int | None, error: str | None, retry_after: int | None) -> bool:
            # retry_after=0 means "retry immediately" — must not be coerced via falsy check.
            base = retry_after if retry_after is not None else min(2 ** min(attempt, 4), 16)
            backoff = base + random.uniform(0, 0.5)
            remaining = _remaining()
            if remaining <= 0:
                return False
            sleep_for = min(backoff, remaining)
            log_payload: Dict[str, Any] = {
                "event": "image_poll_retry",
                "conversation_id": conversation_id,
                "attempt": attempt,
                "reason": reason,
                "sleep_secs": round(sleep_for, 2),
            }
            if status_code is not None:
                log_payload["status_code"] = status_code
            if error is not None:
                log_payload["error"] = error
            logger.warning(log_payload)
            time.sleep(sleep_for)
            return True

        last_task_error = ""
        last_read_status: int | None = None
        last_retry_after: int | None = None
        last_read_was_transport = False
        while _remaining() > 0:
            attempt += 1
            supplied_snapshot = initial_document is not None

            try:
                conversation = initial_document if supplied_snapshot else self._get_conversation(conversation_id)
                initial_document = None
            except UpstreamHTTPError as exc:
                last_read_status = exc.status_code
                last_retry_after = exc.retry_after
                last_read_was_transport = False
                if exc.status_code in (429, 500, 502, 503, 504):
                    if _retry_sleep("upstream_status", exc.status_code, None, exc.retry_after):
                        continue
                    break
                raise
            except requests.exceptions.RequestException as exc:
                last_read_status = None
                last_retry_after = None
                last_read_was_transport = True
                if _retry_sleep("network", None, str(exc), None):
                    continue
                break
            else:
                # A successful authoritative read supersedes a prior transient
                # 429/network failure. If the generation is merely still
                # running, report that current state rather than stale failure.
                last_read_status = None
                last_retry_after = None
                last_read_was_transport = False

            previous_ids = (tuple(file_ids), tuple(sediment_ids))
            current_file_ids: set[str] = set()
            current_sediment_ids: set[str] = set()
            for record in self._extract_image_tool_records(conversation, request_message_id):
                for file_id in record["file_ids"]:
                    current_file_ids.add(file_id)
                    if file_id not in file_ids:
                        file_ids.append(file_id)
                for sediment_id in record["sediment_ids"]:
                    current_sediment_ids.add(sediment_id)
                    if sediment_id not in sediment_ids:
                        sediment_ids.append(sediment_id)

            # Preserve request-scoped observations before another paced read
            # can exhaust the budget. They are not settled/downloadable yet.
            if previous_ids != (tuple(file_ids), tuple(sediment_ids)):
                record_pending = getattr(getattr(self, "progress_callback", None), "record_pending_result_ids", None)
                if callable(record_pending):
                    record_pending(list(file_ids), list(sediment_ids))

            if not file_ids and not sediment_ids:
                # Successful asset reads need no separate task-list query. Only
                # diagnose a missing result after the authoritative conversation read.
                last_task_error = ""
                try:
                    tasks = [] if supplied_snapshot else self._query_backend_tasks(conversation_id=conversation_id, timeout_secs=5.0)
                    for task in tasks:
                        is_error, error_msg, metadata = self.check_task_error(task)
                        if is_error and error_msg:
                            last_task_error = error_msg
                            logger.info({
                                "event": "image_poll_task_error_not_blocking",
                                "conversation_id": conversation_id,
                                "attempt": attempt,
                                "error_msg": error_msg,
                                "metadata": metadata,
                            })
                except Exception as exc:
                    # tasks 查询失败不影响正常轮询流程
                    logger.debug({
                        "event": "image_poll_task_check_failed",
                        "conversation_id": conversation_id,
                        "attempt": attempt,
                        "error": str(exc),
                    })

            # 检查对话文本中是否包含内容政策违规错误
            # 当上游拒绝生成图片时，错误消息会出现在对话文档的 assistant 消息中，
            # 而非 /backend-api/tasks/ 的 task error 结构中。
            # 如果在没有找到图片文件 ID 的同时检测到内容政策违规，立即中断轮询。
            if not file_ids and not sediment_ids:
                policy_msg = self._find_content_policy_error_in_conversation(conversation, request_message_id)
                if policy_msg:
                    logger.warning({
                        "event": "image_poll_conversation_text_policy_violation",
                        "conversation_id": conversation_id,
                        "attempt": attempt,
                        "error_msg": policy_msg[:200],
                    })
                    raise ImageContentPolicyError(policy_msg, conversation_id or "")

            logger.debug({"event": "image_poll_check", "conversation_id": conversation_id, "attempt": attempt,
                          "file_ids": file_ids, "sediment_ids": sediment_ids})
            if file_ids or sediment_ids:
                if (require_fresh_result_ids or supplied_snapshot) and (
                    not set(file_ids).issubset(current_file_ids)
                    or not set(sediment_ids).issubset(current_sediment_ids)
                ):
                    # A saved observation cannot confirm itself after restart.
                    if supplied_snapshot:
                        break
                    wait = min(interval, max(0.0, _remaining()))
                    if wait > 0:
                        time.sleep(wait)
                    continue
                if not config.image_check_before_hit_enabled:
                    # 先check再hit 机制关闭：直接返回首次发现的 file_ids
                    logger.info({"event": "image_poll_hit_no_settle", "conversation_id": conversation_id,
                                 "file_ids": file_ids, "sediment_ids": sediment_ids})
                    return file_ids, sediment_ids
                hit_key = (tuple(file_ids), tuple(sediment_ids))
                if last_hit_key == hit_key:
                    logger.info({"event": "image_poll_hit", "conversation_id": conversation_id, "file_ids": file_ids,
                                 "sediment_ids": sediment_ids})
                    return file_ids, sediment_ids
                terminal_check = getattr(self, "image_poll_terminal_check", None)
                if (config.image_settle_enabled and not supplied_snapshot
                        and not require_fresh_result_ids and callable(terminal_check)
                        and set(file_ids) == current_file_ids and set(sediment_ids) == current_sediment_ids
                        and terminal_check(conversation, conversation_id, request_message_id,
                                           list(file_ids), list(sediment_ids)) is True):
                    logger.info({"event": "image_poll_strict_terminal_hit", "conversation_id": conversation_id})
                    return file_ids, sediment_ids
                last_hit_key = hit_key
                if not config.image_settle_enabled:
                    # 二次确认机制关闭：直接返回首次发现的 file_ids
                    logger.info({"event": "image_poll_hit_settle_disabled", "conversation_id": conversation_id,
                                 "file_ids": file_ids, "sediment_ids": sediment_ids})
                    return file_ids, sediment_ids
                logger.info({"event": "image_poll_hit_pending_settle", "conversation_id": conversation_id,
                             "file_ids": file_ids, "sediment_ids": sediment_ids,
                             "settle_secs": config.image_settle_secs})
                if supplied_snapshot:
                    # The durable pending IDs become the first observation for
                    # the next original read, never a generated result now.
                    break
                wait = min(config.image_settle_secs, max(0.0, _remaining()))
                if wait > 0:
                    time.sleep(wait)
                    continue
                return file_ids, sediment_ids
            if supplied_snapshot:
                break
            logger.debug({"event": "image_poll_wait", "conversation_id": conversation_id,
                          "elapsed_secs": round(time.time() - start, 1)})
            wait = min(interval, max(0.0, _remaining()))
            if wait > 0:
                time.sleep(wait)
        logger.info({
            "event": "image_poll_timeout",
            "conversation_id": conversation_id,
            "timeout_secs": timeout_secs,
            "attempts_made": attempt,
            # No read was attempted if the active budget was already exhausted.
            "budget_exhausted_before_first_read": attempt == 0,
            "last_task_error": last_task_error if last_task_error else None,
        })
        exc = ImagePollTimeoutError(
            ("本次原会话读取尚未确认稳定图片结果，等待下一次原请求读取。" if single_snapshot else
             f"ChatGPT 生图超时（已等待 {timeout_secs} 秒）。"
             f"当前超时阈值可在 config.json 中调大 image_poll_timeout_secs，"
             f"也可能是账号被限流或生图队列拥堵导致。"),
            conversation_id or "",
        )
        if last_task_error:
            setattr(exc, "task_error", last_task_error)
        if last_read_status is not None:
            setattr(exc, "status_code", last_read_status)
        if last_retry_after is not None:
            setattr(exc, "retry_after", last_retry_after)
        if last_read_was_transport:
            setattr(exc, "recovery_transport_failure", True)
        raise exc

    def _get_file_download_url(self, file_id: str) -> str:
        """获取文件下载地址。"""
        path = f"/backend-api/files/{file_id}/download"
        response = self.session.get(self.base_url + path, headers=self._headers(path, {"Accept": "application/json"}),
                                    **self._image_request_options(60))
        ensure_ok(response, path)
        data = response.json()
        return data.get("download_url") or data.get("url") or ""

    def _get_attachment_download_url(self, conversation_id: str, attachment_id: str) -> str:
        """通过 conversation 附件接口获取下载地址。"""
        path = f"/backend-api/conversation/{conversation_id}/attachment/{attachment_id}/download"
        response = self.session.get(self.base_url + path, headers=self._headers(path, {"Accept": "application/json"}),
                                    **self._image_request_options(60))
        ensure_ok(response, path)
        data = response.json()
        return data.get("download_url") or data.get("url") or ""

    def _query_backend_tasks(
        self,
        conversation_id: str = "",
        task_id: str = "",
        timeout_secs: float = 30.0,
        strict_schema: bool = False,
    ) -> list[Dict[str, Any]]:
        """查询 /backend-api/tasks/ 接口获取异步任务状态和错误信息。

        参数：
        - `conversation_id`：可选。按 conversation_id 过滤任务。
        - `task_id`：可选。按 task_id 过滤任务。
        - `timeout_secs`：请求超时秒数。
        - `strict_schema`：恢复判定使用；缺失或畸形 tasks 必须失败关闭。

        返回：
        - 任务列表，每个任务包含 image_gen_message 等字段。
        """
        path = "/backend-api/tasks"
        response = self.session.get(
            self.base_url + path,
            headers=self._headers(path, {"Accept": "application/json"}),
            **self._image_request_options(timeout_secs),
        )
        ensure_ok(response, path)
        data = response.json()
        if strict_schema and (not isinstance(data, dict) or "tasks" not in data):
            raise RuntimeError("backend tasks response is missing the tasks list")
        tasks = data.get("tasks", []) if isinstance(data, dict) else []
        if not isinstance(tasks, list):
            if strict_schema:
                raise RuntimeError("backend tasks response has an invalid tasks list")
            return []
        if strict_schema and any(not isinstance(task, dict) for task in tasks):
            raise RuntimeError("backend tasks response contains an invalid task")

        # 按 conversation_id 或 task_id 过滤
        if conversation_id:
            tasks = [
                t for t in tasks
                if isinstance(t, dict) and (
                    t.get("conversation_id") == conversation_id
                    or t.get("original_conversation_id") == conversation_id
                )
            ]
        if task_id:
            tasks = [t for t in tasks if isinstance(t, dict) and t.get("task_id") == task_id]
        return tasks

    def check_task_error(self, task: Dict[str, Any]) -> tuple[bool, str, Dict[str, Any]]:
        """检查单个任务是否包含结构化错误。

        通过以下字段判断（不依赖文本匹配）：
        - image_gen_message.metadata.is_error == True
        - image_gen_message.author.role == "assistant" (而非 "tool")
        - image_gen_message.content.content_type == "text" (而非 "multimodal_text")

        返回：
        - (is_error, error_msg, metadata)
        """
        img_msg = task.get("image_gen_message") or {}
        if not img_msg:
            return False, "", {}

        metadata = img_msg.get("metadata") or {}
        content = img_msg.get("content") or {}
        author = img_msg.get("author") or {}

        is_error = metadata.get("is_error", False)
        is_text_only = content.get("content_type") == "text"
        is_assistant_role = author.get("role") == "assistant"

        # 提取错误文本
        error_msg = ""
        if is_error and is_text_only:
            parts = content.get("parts", [])
            error_msg = "".join(p for p in parts if isinstance(p, str))

        return is_error, error_msg, metadata

    def _resolve_image_urls(self, conversation_id: str, file_ids: list[str], sediment_ids: list[str]) -> list[str]:
        """把图片结果 id 解析成可下载 URL。"""
        urls = []
        first_error = None
        skip_patterns = {"file_upload"}
        for file_id in file_ids:
            if file_id in skip_patterns:
                logger.debug({
                    "event": "image_file_id_skipped",
                    "source": "file",
                    "conversation_id": conversation_id,
                    "id": file_id,
                })
                continue
            try:
                url = self._get_file_download_url(file_id)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                logger.debug({
                    "event": "image_download_url_failed",
                    "source": "file",
                    "conversation_id": conversation_id,
                    "id": file_id,
                    "error": repr(exc),
                })
                continue
            if url:
                if url not in urls:
                    urls.append(url)
            else:
                logger.debug({
                    "event": "image_download_url_empty",
                    "source": "file",
                    "conversation_id": conversation_id,
                    "id": file_id,
                })
        if not conversation_id or not sediment_ids:
            logger.debug({
                "event": "image_urls_resolved",
                "conversation_id": conversation_id,
                "file_ids": file_ids,
                "sediment_ids": sediment_ids,
                "urls": urls,
            })
            if not urls and first_error is not None:
                raise first_error
            return urls
        for sediment_id in sediment_ids:
            try:
                url = self._get_attachment_download_url(conversation_id, sediment_id)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                logger.debug({
                    "event": "image_download_url_failed",
                    "source": "sediment",
                    "conversation_id": conversation_id,
                    "id": sediment_id,
                    "error": repr(exc),
                })
                continue
            if url:
                if url not in urls:
                    urls.append(url)
            else:
                logger.debug({
                    "event": "image_download_url_empty",
                    "source": "sediment",
                    "conversation_id": conversation_id,
                    "id": sediment_id,
                })
        logger.debug({
            "event": "image_urls_resolved",
            "conversation_id": conversation_id,
            "file_ids": file_ids,
            "sediment_ids": sediment_ids,
            "urls": urls,
        })
        if not urls and first_error is not None:
            raise first_error
        return urls

    def resolve_conversation_image_urls(
            self,
            conversation_id: str,
            file_ids: list[str],
            sediment_ids: list[str],
            poll: bool = True,
            poll_timeout_secs: float | None = None,
            request_message_id: str = "",
    ) -> list[str]:
        caller_file_ids, caller_sediment_ids = file_ids, sediment_ids
        file_ids = [item for item in file_ids if item != "file_upload"]
        sediment_ids = list(sediment_ids)
        timeout = poll_timeout_secs if poll_timeout_secs is not None else config.image_poll_timeout_secs
        # 当 check-before-hit 和 settle 均已关闭，且 SSE 已给出 file_ids 时，
        # 跳过轮询直接解析 URL，省去 initial_wait + 轮询耗时。
        if poll and conversation_id and (file_ids or sediment_ids):
            if not config.image_check_before_hit_enabled and not config.image_settle_enabled:
                logger.info({
                    "event": "image_resolve_skip_poll_direct_resolve",
                    "conversation_id": conversation_id,
                    "file_ids": file_ids,
                    "sediment_ids": sediment_ids,
                })
                return self._resolve_image_urls(conversation_id, file_ids, sediment_ids)
        if poll and conversation_id:
            logger.info({
                "event": "image_resolve_poll_needed",
                "conversation_id": conversation_id,
                "initial_file_ids": file_ids,
                "initial_sediment_ids": sediment_ids,
                "poll_timeout_secs": timeout,
            })
            try:
                polled_file_ids, polled_sediment_ids = self._poll_image_results(
                    conversation_id,
                    timeout,
                    file_ids,
                    sediment_ids,
                    request_message_id=request_message_id,
                )
            except ImagePollTimeoutError as exc:
                # 如果轮询超时且有 task error（如 moderation 拦截），抛出 ImageContentPolicyError
                # 而非 ImagePollTimeoutError，让调用方能区分真正的超时和上游拒绝
                task_error = getattr(exc, "task_error", "")
                if not file_ids and not sediment_ids:
                    if task_error:
                        raise ImageContentPolicyError(task_error, conversation_id or "") from exc
                    raise
                logger.warning({
                    "event": "image_resolve_poll_partial_timeout",
                    "conversation_id": conversation_id,
                    "file_ids": file_ids,
                    "sediment_ids": sediment_ids,
                })
            except Exception as exc:
                if not file_ids and not sediment_ids:
                    raise
                logger.warning({
                    "event": "image_resolve_poll_partial_error",
                    "conversation_id": conversation_id,
                    "file_ids": file_ids,
                    "sediment_ids": sediment_ids,
                    "error": repr(exc),
                })
            else:
                file_ids.extend(item for item in polled_file_ids if item and item not in file_ids)
                sediment_ids.extend(item for item in polled_sediment_ids if item and item not in sediment_ids)
                # The stream may finish before its image tool. Return the
                # request-scoped, settled poll IDs to the protocol too, so it
                # persists them before download and exact-turn confirmation.
                # Pending observations from a failed poll are not promoted.
                caller_file_ids[:] = file_ids
                caller_sediment_ids[:] = sediment_ids
        return self._resolve_image_urls(conversation_id, file_ids, sediment_ids)

    def download_image_bytes(self, urls: list[str]) -> list[bytes]:
        from services.request_context import current_request
        context = current_request.get()

        def observe(stage, count):
            if context is not None:
                try:
                    context.record_stage(stage, image_count=count)
                except Exception:
                    # Diagnostics cannot fail an original download or retry it.
                    pass

        images = []
        for index, url in enumerate(urls):
            options = self._image_request_options(120)
            if index == 0:
                # Local call bracket; includes recording overhead, not the
                # remote server's receive time or socket-only transfer time.
                observe("attachment_download_started", len(urls))
            response = self.session.get(url, **options)
            ensure_ok(response, "image_download")
            if response.content not in images:
                images.append(response.content)
        if urls:
            observe("attachment_download_finished", len(images))
        return images

    def stream_conversation(
            self,
            messages: Optional[list[Dict[str, Any]]] = None,
            model: str = "auto",
            prompt: str = "",
            images: Optional[list[str]] = None,
            system_hints: Optional[list[str]] = None,
            thinking_effort: str = "",
            conversation_id: str = "",
            parent_message_id: str = "",
    ) -> Iterator[str]:
        system_hints = system_hints or []
        if "picture_v2" in system_hints:
            yield from self._stream_picture_conversation(
                prompt,
                model,
                images or [],
                conversation_id=conversation_id,
                parent_message_id=parent_message_id,
            )
            return

        normalized = messages or [{"role": "user", "content": prompt}]
        self._bootstrap()
        requirements = self._get_chat_requirements()
        path, timezone = self._chat_target()
        payload = self._conversation_payload(
            normalized,
            model,
            timezone,
            thinking_effort=thinking_effort,
            conversation_id=conversation_id,
            parent_message_id=parent_message_id,
        )
        # curl_cffi's json= path serializes non-ASCII text with its default
        # ASCII escapes. Keep the constructed payload object intact, but give
        # this one final conversation transport a compact UTF-8 JSON string.
        # The explicit model side-channel is consumed by account pacing only;
        # it never reaches curl as a transport option.
        transport_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        # The paced transport checks after any cooldown, before marking a send.
        pre_send_check = getattr(self, "text_pre_send_check", None)
        request_deadline = time.monotonic() + TEXT_STREAM_HARD_CAP_SECS
        response = self.session.post(
            self.base_url + path,
            headers=self._conversation_headers(path, requirements),
            data=transport_body,
            timeout=300,
            stream=True,
            _account_request_model=model,
            _account_request_conversation=payload.get("conversation_id"),
            _account_request_deadline_monotonic=request_deadline,
            **({"_account_request_preflight": pre_send_check} if pre_send_check is not None else {}),
        )
        ensure_ok(response, path)
        # This certificate belongs to this one stream only.  Never let a prior
        # call on a reused backend instance supply a later cursor.
        self.text_stream_terminal = None
        self.text_stream_branch = None
        self.text_result_check_due = False
        handoff = _StreamHandoff(
            expected_conversation_id=conversation_id,
            original_message_id=str(getattr(self, "text_request_message_id", "") or ""),
        )
        # This continuation is deliberately unavailable to generic streams.
        # Keep the predicate outside the normal-completion path too: an SSE
        # body can fail after it has supplied a bound resume candidate.
        handoff_enabled = (getattr(self, "retain_bound_conversation", False)
                           and getattr(self, "text_stream_handoff_enabled", False)
                           and not is_supported_image_model(model))
        # Start the fallback observation window after transport setup. Local
        # admission/pacing is not time spent waiting for the model's answer.
        result_check_deadline = (min(request_deadline, time.monotonic() + TEXT_RESULT_CHECK_AFTER_SECS)
                                 if handoff_enabled else request_deadline)
        try:
            initial_done = False
            remaining_stream_budget = max(0.001, result_check_deadline - time.monotonic())
            try:
                for payload in self._iter_sse_payloads_capped(
                    response,
                    remaining_stream_budget,
                    timeout_error_type=StreamHardTimeoutError,
                    timeout_message=(
                        f"conversation stream reached result-check window of {int(TEXT_RESULT_CHECK_AFTER_SECS)} seconds"
                        if handoff_enabled else
                        f"conversation stream exceeded hard limit of {int(TEXT_STREAM_HARD_CAP_SECS)} seconds"
                    ),
                    observe_text=True,
                    request_message_id=str(getattr(self, "text_request_message_id", "") or ""),
                ):
                    handoff.observe(payload)
                    self.text_stream_terminal = handoff.terminal_cursor()
                    if (handoff_enabled and handoff.completion_notice_seen
                            and self.text_stream_terminal is None):
                        self._request_original_result_check(handoff, "result_check_ready")
                        if payload != "[DONE]":
                            yield payload
                        yield "[DONE]"
                        return
                    if payload == "[DONE]":
                        if self.text_stream_terminal is not None:
                            self.text_stream_branch = handoff.terminal_branch()
                            yield payload
                            return
                        # A protocol consumer stops at DONE. Defer this one until
                        # the same-turn WS handoff has either supplied its own
                        # terminal marker or declined safely.
                        initial_done = True
                        continue
                    yield payload
            except (TimeoutError, OSError, CurlError, requests.exceptions.RequestException) as exc:
                if (handoff_enabled and isinstance(exc, StreamHardTimeoutError)
                        and time.monotonic() >= result_check_deadline):
                    # Close local consumption and inspect this original once.
                    # This is not a stopped upstream turn or an empty answer.
                    if self.text_stream_terminal is None:
                        self._request_original_result_check(handoff, "result_check_due")
                    else:
                        self.text_stream_branch = handoff.terminal_branch()
                    yield "[DONE]"
                    return
                if handoff_enabled and handoff.completion_notice_seen:
                    self._request_original_result_check(handoff, "result_check_ready")
                    yield "[DONE]"
                    return
                # A broken SSE body can arrive after it has identified one
                # exact, same-turn continuation topic.  The old normal-exit
                # handoff below was unreachable in that case, leaving an
                # otherwise safe continuation unused.  Do not turn a failed
                # or ineligible handoff into success: preserve the original
                # stream exception unless the WS path itself supplies its
                # validated terminal marker.
                if not (handoff_enabled and handoff.eligible):
                    raise
                self._record_stream_handoff_stage(handoff.diagnostic_stage)
                handoff_done = yield from self._consume_stream_handoff(handoff, result_check_deadline)
                if handoff_done:
                    return
                raise
            # ConversationBindingService sets this while holding its existing
            # binding/account lock. Generic unbound streams retain SSE-only
            # behavior rather than opening a second transport.
            # ``retain_bound_conversation`` also protects bound image work.
            # Only ConversationBindingService's retained text path opts into
            # result-only WS continuation; text prompts may still contain
            # reference images, so do not infer this from ``images``.
            # An original-branch terminal was already observed from this SSE
            # stream.  `eligible` is false in that case, so there is no
            # continuation transport to diagnose.  Do not put a second,
            # purely diagnostic receipt write ahead of saving the completed
            # answer.  Keep every non-terminal case durable: it may still
            # enter the bounded WS recovery path below.
            if (handoff_enabled and handoff.completion_notice_seen
                    and self.text_stream_terminal is None):
                # A finished-answer notification with insufficient streamed
                # proof should lead straight to the original result reader,
                # not a second 60-second wait for the same notification.
                self._request_original_result_check(handoff, "result_check_ready")
                yield "[DONE]"
                return
            if handoff_enabled and not handoff.terminal_seen:
                self._record_stream_handoff_stage(handoff.diagnostic_stage)
            if handoff.eligible and handoff_enabled:
                handoff_done = yield from self._consume_stream_handoff(handoff, result_check_deadline)
                if initial_done and handoff_done:
                    return
            if initial_done:
                self.text_stream_branch = handoff.terminal_branch()
                yield "[DONE]"
            elif self.text_stream_terminal is not None:
                self.text_stream_branch = handoff.terminal_branch()
        finally:
            response.close()

    @staticmethod
    def _handoff_websocket_url(value: object) -> str:
        """Accept only the fixed, authenticated ChatGPT WS origin.

        The upstream SSE endpoint is deliberately never dereferenced: this
        avoids converting an event body into a generic outbound URL fetch.
        """
        value = value.strip() if isinstance(value, str) else ""
        if not value or len(value) > 4096:
            return ""
        try:
            parsed = urlparse(value)
            port = parsed.port or 443
        except ValueError:
            return ""
        if (parsed.scheme != "wss" or parsed.hostname != _STREAM_HANDOFF_WS_HOST
                or port != 443 or parsed.username or parsed.password or parsed.fragment
                or not parsed.path.startswith("/")):
            return ""
        return value

    @staticmethod
    def _handoff_ws_text(ws: Any, deadline: float, max_bytes: int) -> str:
        """Read one complete WS TEXT frame without exceeding the shared deadline.

        curl-cffi's synchronous ``recv_str`` retries EAGAIN internally.  Its
        retry loop has no caller deadline, so a silent socket can outlive the
        original-result budget even after a cross-thread terminate attempt.
        Consume fragments here when that native interface is available; the
        fallback keeps compatibility with lightweight test doubles.
        """
        receive_fragment = getattr(ws, "recv_fragment", None)
        curl = getattr(ws, "curl", None)
        if callable(receive_fragment) and curl is not None:
            fragments = bytearray()
            # Retain the TEXT type across continuation chunks, including
            # adapters that mark only the first chunk as TEXT, until libcurl
            # indicates the final fragment has arrived.
            collecting_text: bool | None = None
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AccountRequestDeadlineExceeded("stream handoff deadline exceeded")
                try:
                    chunk, frame = receive_fragment()
                except CurlError as exc:
                    if exc.code != CurlECode.AGAIN:
                        raise
                    socket_fd = curl.getinfo(CurlInfo.ACTIVESOCKET)
                    if not isinstance(socket_fd, int) or socket_fd < 0:
                        raise RuntimeError("stream handoff socket unavailable") from exc
                    select.select([socket_fd], [], [], min(0.5, remaining))
                    continue
                flags = frame.flags
                if flags & CurlWsFlag.CLOSE:
                    return ""
                if flags & CurlWsFlag.PING:
                    continue
                if collecting_text is None:
                    if flags & CurlWsFlag.TEXT:
                        collecting_text = True
                    elif flags & (CurlWsFlag.BINARY | CurlWsFlag.CONT):
                        collecting_text = False
                    else:
                        continue
                if collecting_text:
                    fragments.extend(chunk)
                    if len(fragments) > max_bytes:
                        raise AccountRequestDeadlineExceeded("stream handoff frame exceeds bound")
                if frame.bytesleft or flags & CurlWsFlag.CONT:
                    continue
                if collecting_text:
                    return bytes(fragments).decode("utf-8", errors="strict")
                collecting_text = None
        receive = getattr(ws, "recv_str", None)
        value = receive() if callable(receive) else ws.recv()
        if isinstance(value, tuple):
            value = value[0]
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="strict")
        return value if isinstance(value, str) else ""

    @staticmethod
    def _handoff_ws_send(ws: Any, payload: str) -> None:
        send = getattr(ws, "send_str", None)
        if callable(send):
            send(payload)
        else:
            ws.send(payload)

    def _handoff_ws_options(self, deadline: float) -> dict[str, Any] | None:
        """Explicitly preserve the HTTP session's auth and transport profile.

        curl_cffi 0.15 only carries cookies into ``Session.ws_connect``.  The
        bound account's Authorization/client headers, proxy, TLS verification,
        and impersonation must therefore be passed again for this one WS hop.
        """
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        session = self.session
        options: dict[str, Any] = {
            "headers": self._headers(_STREAM_HANDOFF_WS_PATH, {"Origin": self.base_url}),
            "timeout": remaining,
            "allow_redirects": False,
        }
        for name in ("verify", "impersonate", "ja3", "akamai", "extra_fp", "default_headers",
                     "http_version", "interface", "cert", "proxy_auth"):
            value = getattr(session, name, None)
            if value is not None:
                options[name] = value
        proxies = getattr(session, "proxies", None)
        if proxies:
            options["proxies"] = proxies
        cookies = getattr(session, "cookies", None)
        if cookies is not None:
            options["cookies"] = cookies
        return options

    @staticmethod
    def _handoff_encoded_payloads(frame: object, topic_id: str) -> Iterator[str]:
        """Yield only exact-topic encoded SSE data from a WS message frame."""
        frames = frame if isinstance(frame, list) else [frame]
        for item in frames:
            if not isinstance(item, dict):
                continue
            candidates: list[object] = []
            if item.get("type") == "reply":
                reply = item.get("reply")
                if isinstance(reply, dict) and reply.get("topic_id") == topic_id:
                    catchups = reply.get("catchups")
                    candidates = catchups if isinstance(catchups, list) else []
            elif item.get("type") == "message" and item.get("topic_id") == topic_id:
                candidates = [item]
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                outer = candidate.get("payload")
                inner = outer.get("payload") if isinstance(outer, dict) else None
                encoded = inner.get("encoded_item") if isinstance(inner, dict) else None
                if not isinstance(encoded, str) or len(encoded) > STREAM_HANDOFF_WS_MAX_BYTES:
                    continue
                for line in encoded.splitlines():
                    line = line.rstrip("\r")
                    if line.startswith("data:"):
                        payload = line[5:].strip()
                        if payload:
                            yield payload

    @staticmethod
    def _record_stream_handoff_stage(stage: str, *, frames: int = 0, total_bytes: int = 0,
                                     terminal_seen: bool = False, terminal_reason: str = "") -> None:
        """Best-effort fixed diagnostics; they never alter stream authority."""
        from services.request_context import current_request
        context = current_request.get()
        if context is None:
            return
        try:
            context.record_stage("stream_handoff", handoff_stage=stage,
                                 handoff_frame_count=frames,
                                 handoff_byte_count=total_bytes,
                                 handoff_terminal_seen=terminal_seen,
                                 **({"handoff_terminal_reason": terminal_reason} if terminal_reason else {}))
        except Exception:
            pass

    def _request_original_result_check(self, handoff: _StreamHandoff, stage: str) -> None:
        self.text_result_check_due = True
        self._record_stream_handoff_stage(
            stage, terminal_seen=handoff.terminal_seen,
            terminal_reason=handoff.completion_notice_reason)

    def _consume_stream_handoff(self, handoff: _StreamHandoff, request_deadline: float) -> Iterator[str]:
        """Consume one bounded, result-only WS handoff without a new model send.

        Failures intentionally produce no synthetic completion. The caller's
        existing exact original-branch GET remains the sole success authority.
        """
        ws = watchdog = None
        frames = total_bytes = 0
        force_terminate = False
        # Endpoint discovery, connection and subscription are bounded setup.
        # A successfully subscribed socket receives its own bounded window so
        # a slow-but-in-budget TLS/WS setup cannot consume every receive tick.
        # Both legs remain capped by the original conversation deadline.
        setup_deadline = min(request_deadline, time.monotonic() + STREAM_HANDOFF_WS_MAX_SECS)
        try:
            remaining = setup_deadline - time.monotonic()
            if remaining <= 0:
                self._record_stream_handoff_stage("ws_budget_exhausted")
                return False
            self._record_stream_handoff_stage("ws_endpoint_get_entered")
            response = self.session.get(
                self.base_url + _STREAM_HANDOFF_WS_PATH,
                headers=self._headers(_STREAM_HANDOFF_WS_PATH, {"Accept": "application/json"}),
                timeout=remaining,
                _account_request_deadline_monotonic=setup_deadline,
            )
            try:
                ensure_ok(response, _STREAM_HANDOFF_WS_PATH)
                body = response.json()
            finally:
                response.close()
            self._record_stream_handoff_stage("ws_endpoint_get_completed")
            ws_url = self._handoff_websocket_url(body.get("websocket_url") if isinstance(body, dict) else "")
            if not ws_url:
                self._record_stream_handoff_stage("ws_endpoint_invalid")
                return False
            options = self._handoff_ws_options(setup_deadline)
            if options is None:
                self._record_stream_handoff_stage("ws_budget_exhausted")
                return False
            ws = self.session.ws_connect(ws_url, **options)
            self._record_stream_handoff_stage("ws_connected")
            # A connect implementation may return after its requested timeout.
            # Never let that late return reset setup or issue a subscription.
            remaining = setup_deadline - time.monotonic()
            terminate = getattr(ws, "terminate", None)
            if remaining <= 0 or not callable(terminate):
                force_terminate = True
                self._record_stream_handoff_stage("ws_budget_exhausted")
                return False
            # Keep the existing bound on a blocking subscription send. A new
            # receive window is available only if setup actually finishes on time.
            watchdog = threading.Timer(remaining, terminate)
            watchdog.daemon = True
            watchdog.start()
            # ``celsius/ws/user`` requires the same connection preface as the
            # browser-compatible recovery client.  A bare turn subscription
            # can leave the socket open without making the topic available.
            # Keep this one bounded, result-only command: it neither opens a
            # global feed nor changes the original request's account or turn.
            self._handoff_ws_send(ws, json.dumps([
                {"id": 1, "command": {
                    "type": "connect",
                    "presence": {"type": "presence", "state": "foreground"},
                }},
                {"id": 2, "command": {
                    "type": "subscribe", "topic_id": handoff.topic_id, "offset": "0",
                }},
            ], separators=(",", ":")))
            subscribed_at = time.monotonic()
            if subscribed_at >= setup_deadline:
                force_terminate = True
                self._record_stream_handoff_stage("ws_budget_exhausted")
                return False
            watchdog.cancel()
            watchdog = None
            # Start the receive timer only after the subscription has been
            # accepted locally.  This is still bounded by request_deadline;
            # it cannot turn one original stream into an unbounded listener.
            receive_deadline = min(request_deadline, subscribed_at + STREAM_HANDOFF_WS_MAX_SECS)
            remaining = receive_deadline - time.monotonic()
            if remaining <= 0:
                force_terminate = True
                self._record_stream_handoff_stage("ws_budget_exhausted")
                return False
            # The fragment reader checks the receive deadline between native
            # readiness waits; retain the timer for lightweight/legacy socket
            # adapters whose blocking receive cannot expose fragments.
            watchdog = threading.Timer(remaining, terminate)
            watchdog.daemon = True
            watchdog.start()
            self._record_stream_handoff_stage("ws_subscribed")
            while frames < STREAM_HANDOFF_WS_MAX_FRAMES and total_bytes < STREAM_HANDOFF_WS_MAX_BYTES:
                raw = self._handoff_ws_text(
                    ws, receive_deadline, STREAM_HANDOFF_WS_MAX_BYTES - total_bytes)
                if not raw:
                    self._record_stream_handoff_stage("ws_transport_error", frames=frames,
                                                      total_bytes=total_bytes)
                    return False
                frames += 1
                total_bytes += len(raw.encode("utf-8"))
                if total_bytes > STREAM_HANDOFF_WS_MAX_BYTES:
                    self._record_stream_handoff_stage("ws_budget_exhausted", frames=frames,
                                                      total_bytes=total_bytes)
                    return False
                try:
                    frame = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                for payload in self._handoff_encoded_payloads(frame, handoff.topic_id):
                    accepted = handoff.accepts_ws_payload(payload)
                    self.text_stream_terminal = handoff.terminal_cursor()
                    if handoff.completion_notice_seen and self.text_stream_terminal is None:
                        self._request_original_result_check(handoff, "result_check_ready")
                        yield "[DONE]"
                        return True
                    if not accepted:
                        if handoff.invalid:
                            self._record_stream_handoff_stage("ws_payload_rejected", frames=frames,
                                                              total_bytes=total_bytes)
                            return False
                        if payload == "[DONE]":
                            self._record_stream_handoff_stage("ws_no_terminal", frames=frames,
                                                              total_bytes=total_bytes)
                            # A WS SSE delimiter does not prove this exact
                            # turn is complete.  Keep the already-bound
                            # subscription open for the remainder of its
                            # existing deadline: a following frame may carry
                            # the validated original-branch terminal.
                            # It is never forwarded to the protocol adapter,
                            # which would otherwise close the generator.
                            continue
                        continue
                    if payload == "[DONE]":
                        # The protocol adapter stops at DONE and closes this
                        # generator.  Persist terminal evidence before that
                        # yield can inject GeneratorExit into this frame.
                        self._record_stream_handoff_stage("ws_terminal", frames=frames,
                                                          total_bytes=total_bytes, terminal_seen=True)
                        self.text_stream_terminal = handoff.terminal_cursor()
                        self.text_stream_branch = handoff.terminal_branch()
                        yield payload
                        return True
                    yield payload
            self._record_stream_handoff_stage("ws_budget_exhausted", frames=frames,
                                              total_bytes=total_bytes)
            return False
        except AccountRequestDeadlineExceeded:
            force_terminate = True
            self._record_stream_handoff_stage("ws_budget_exhausted", frames=frames,
                                              total_bytes=total_bytes)
            return False
        except Exception:
            # Never persist or log an endpoint, topic, token, or raw WS error.
            # A failed continuation is still an original-request UNKNOWN until
            # the caller's exact branch read proves otherwise.
            self._record_stream_handoff_stage("ws_transport_error", frames=frames,
                                              total_bytes=total_bytes)
            return False
        finally:
            if watchdog is not None:
                watchdog.cancel()
            if ws is not None:
                if force_terminate:
                    terminate = getattr(ws, "terminate", None)
                    if callable(terminate):
                        try:
                            terminate()
                        except Exception:
                            pass
                else:
                    try:
                        ws.close()
                    except Exception:
                        pass

    def _report_progress(self, step: str) -> None:
        """Report progress step to the callback if set."""
        if self.progress_callback:
            try:
                self.progress_callback(step)
            except Exception:
                pass

    def _stream_picture_conversation(
            self,
            prompt: str,
            model: str,
            images: list[str],
            conversation_id: str = "",
            parent_message_id: str = "",
    ) -> Iterator[str]:
        if not self.access_token:
            raise RuntimeError("access_token is required for image endpoints")
        self.image_submission_started = False
        self._report_progress("uploading")
        references = [self._upload_image(image, f"image_{idx}.png") for idx, image in enumerate(images, start=1)]
        self._report_progress("bootstrapping")
        self._bootstrap()
        self._report_progress("getting_token")
        requirements = self._get_chat_requirements()
        self._report_progress("preparing_conversation")
        conduit_token = self._prepare_image_conversation(
            prompt,
            requirements,
            model,
            conversation_id=conversation_id,
            parent_message_id=parent_message_id,
        )
        self._report_progress("starting_generation")
        response = self._start_image_generation(
            prompt,
            requirements,
            conduit_token,
            model,
            references,
            conversation_id=conversation_id,
            parent_message_id=parent_message_id,
        )
        self._report_progress("generating")
        yield from self._iter_sse_payloads_capped(
            response,
            self._image_active_timeout(float(config.image_poll_timeout_secs)),
            observe_text=True,
            request_message_id=str(getattr(self, "image_request_message_id", "") or ""),
        )

    def _iter_sse_payloads_capped(
            self,
            response: Any,
            hard_cap_secs: float,
            *,
            timeout_error_type: type[StreamHardTimeoutError] = ImageStreamHardTimeoutError,
            timeout_message: str | None = None,
            observe_text: bool = False,
            request_message_id: str = "",
    ) -> Iterator[str]:
        """按墙钟硬上限消费图片 SSE 流，避免上游异常时长连接被无限挂起。

        curl_cffi 在 stream=True + 标量 timeout 下不限制流式 body 的总读取时长，
        上游未生成图片却保持连接时，读取会一直阻塞直到边缘重置（曾观测到单条流
        挂起约 29.5 分钟才失败）。这里复用「图片轮询超时」作为收取硬上限：到点
        后请求关闭并唤醒读取方；账号传输适配层在既有总时限内回收静默连接。
        停止本地收取不证明上游已经停止生成，原请求仍须沿原会话恢复。
        """
        deadline = time.monotonic() + hard_cap_secs
        # Native close is adapted to wake the consumer without waiting for curl's Future.
        watchdog = threading.Timer(hard_cap_secs, response.close)
        watchdog.daemon = True
        watchdog.start()
        timeout_message = timeout_message or (
            f"图片结果收取已超过硬上限 {int(hard_cap_secs)} 秒，本次收取已停止（上游结果尚待确认）"
        )
        observation = {"sse_data_count": 0, "sse_parse_errors": 0, "sse_error_event": False} if observe_text else None
        try:
            payloads = (iter_sse_payloads(response, observation=observation, request_message_id=request_message_id)
                        if observe_text else iter_sse_payloads(response))
            for payload in payloads:
                yield payload
                if time.monotonic() >= deadline:
                    raise timeout_error_type(timeout_message)
            if time.monotonic() >= deadline:
                raise timeout_error_type(timeout_message)
            if observation is not None:
                observation.setdefault("stream_end", "eof")
        except GeneratorExit:
            if observation is not None:
                observation.setdefault("stream_end", "consumer_closed")
            raise
        except StreamHardTimeoutError:
            if observation is not None:
                observation["stream_end"] = "hard_timeout"
            raise
        except Exception as exc:
            # 看门狗关闭连接后，底层读取会抛出 curl 错误，这里统一转成明确的硬上限错误
            if time.monotonic() >= deadline:
                if observation is not None:
                    observation["stream_end"] = "hard_timeout"
                raise timeout_error_type(timeout_message) from exc
            if observation is not None:
                observation["stream_end"] = "transport_error"
            raise
        finally:
            watchdog.cancel()
            try:
                response.close()
            except Exception:
                pass
            if observation is not None:
                # Retain structure and the bounded, redacted error reason;
                # never the SSE body, tool/reasoning content or credentials.
                from services.request_context import current_request
                context = current_request.get()
                if context is not None:
                    try:
                        context.record_stage("stream_finished", **observation)
                    except Exception:
                        # Losing diagnostic storage must not mask the original
                        # transport outcome or cause another model submission.
                        pass

    def _bootstrap(self) -> None:
        """预热首页，并提取 PoW 相关脚本引用。"""
        response = self.session.get(
            self.base_url + "/",
            headers=self._bootstrap_headers(),
            **(self._image_request_options(30)
               if self.image_submission_started is False else {"timeout": 30}),
        )
        ensure_ok(response, "bootstrap")
        self.pow_script_sources, self.pow_data_build = parse_pow_resources(response.text)
        if not self.pow_script_sources:
            self.pow_script_sources = [DEFAULT_POW_SCRIPT]

    def _get_chat_requirements(self) -> ChatRequirements:
        """获取当前模式对话所需的 sentinel token（prepare + finalize 两步流程）。"""
        base = "/backend-api/sentinel/chat-requirements" if self.access_token else "/backend-anon/sentinel/chat-requirements"
        p_token = build_legacy_requirements_token(self.user_agent, self.pow_script_sources, self.pow_data_build)

        prepare_path = base + "/prepare"
        response = self.session.post(
            self.base_url + prepare_path,
            headers=self._headers(prepare_path, {"Content-Type": "application/json"}),
            json={"p": p_token},
            **self._image_request_options(30),
        )
        ensure_ok(response, "chat_requirements_prepare")
        prepare_data = response.json()

        if (prepare_data.get("arkose") or {}).get("required"):
            raise RuntimeError("chat requirements requires arkose token, which is not implemented")

        proof_token = ""
        proof_info = prepare_data.get("proofofwork") or {}
        if proof_info.get("required"):
            proof_token = build_proof_token(
                proof_info.get("seed", ""),
                proof_info.get("difficulty", ""),
                self.user_agent,
                script_sources=self.pow_script_sources,
                data_build=self.pow_data_build,
            )

        turnstile_token = ""
        turnstile_info = prepare_data.get("turnstile") or {}
        if turnstile_info.get("required") and turnstile_info.get("dx"):
            turnstile_token = solve_turnstile_token(turnstile_info["dx"], p_token) or ""

        finalize_path = base + "/finalize"
        response = self.session.post(
            self.base_url + finalize_path,
            headers=self._headers(finalize_path, {"Content-Type": "application/json"}),
            json={
                "prepare_token": prepare_data.get("prepare_token", ""),
                "proof_token": proof_token,
                "turnstile_token": turnstile_token,
            },
            **self._image_request_options(30),
        )
        ensure_ok(response, "chat_requirements_finalize")
        data = response.json()

        token = data.get("token", "")
        if not token:
            message = "missing auth chat requirements token" if self.access_token else "missing chat requirements token"
            raise RuntimeError(f"{message}: {data}")

        return ChatRequirements(
            token=token,
            proof_token=proof_token,
            turnstile_token=turnstile_token,
            so_token=data.get("so_token", ""),
            raw_finalize=data,
        )

    def _chat_target(self) -> tuple[str, str]:
        if self.access_token:
            return "/backend-api/conversation", "Asia/Shanghai"
        return "/backend-anon/conversation", "America/Los_Angeles"

    def list_models(self) -> Dict[str, Any]:
        """返回当前模式下可用模型，格式对齐 OpenAI `/v1/models`。"""
        self._bootstrap()
        path = "/backend-api/models?history_and_training_disabled=false" if self.access_token else (
            "/backend-anon/models?iim=false&is_gizmo=false"
        )
        route = "/backend-api/models" if self.access_token else "/backend-anon/models"
        context = "auth_models" if self.access_token else "anon_models"
        response = self.session.get(
            self.base_url + path,
            headers=self._headers(route),
            timeout=30,
        )
        try:
            ensure_ok(response, context)
        except UpstreamHTTPError as exc:
            # ensure_ok intentionally has a small generic parser.  Catalog
            # reads also accept the HTTP-date form of Retry-After, including
            # anonymous reads that have no account pacing wrapper.
            if exc.status_code == 429:
                retry_after = retry_after_seconds(
                    str((getattr(response, "headers", {}) or {}).get("Retry-After") or "")
                )
                if math.isfinite(retry_after) and retry_after > 0:
                    exc.retry_after = retry_after
            raise
        data = []
        seen = set()
        for item in response.json().get("models", []):
            if not isinstance(item, dict):
                continue
            slug = str(item.get("slug", "")).strip()
            if not slug or slug in seen:
                continue
            seen.add(slug)
            data.append({
                "id": slug,
                "object": "model",
                "created": int(item.get("created") or 0),
                "owned_by": str(item.get("owned_by") or "chatgpt"),
                "permission": [],
                "root": slug,
                "parent": None,
            })
        data.sort(key=lambda item: item["id"])
        return {"object": "list", "data": data}
