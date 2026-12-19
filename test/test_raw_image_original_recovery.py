"""Legacy image formatters on the original receipt, fake sends/GETs/downloads."""
import asyncio
import base64
import hashlib
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from PIL import Image
import pytest

from services import durable_forward
from services.openai_backend_api import OpenAIBackendAPI
from services.protocol.conversation import ImageOutput
from services.request_context import current_request
from services.text_task_service import TextTaskService
from test.test_reliable_pool_routes import runtime, request


WHO = {"id": "image-user", "role": "user"}
PROTOCOLS = ["openai_v1_image_generations", "openai_v1_image_edit", "openai_v1_chat_complete", "openai_v1_response"]


def image_bytes(index):
    output = BytesIO()
    Image.new("RGB", (2, 2), (index * 30, 20, 10)).save(output, format="PNG")
    return output.getvalue()


def image_url(data, base_url=None):
    return "https://image.example/" + hashlib.sha256(data).hexdigest()


def original(runtime):
    return durable_forward.raw_receipt(runtime.service, WHO["id"], "original-wire")


def fixture_upstream(runtime, monkeypatch, *, fail_slot=1, saved_ids=False, cursor=True):
    from services import openai_backend_api
    from services.protocol import conversation
    # This suite fakes the upstream, files and wire client. Counting the
    # fixture prompt must also be local. A cold BPE download can outlive
    # the image observation even before the simulated send is reached.
    monkeypatch.setattr(conversation, "encoding_for_model", lambda _model: SimpleNamespace(encode=str.split))
    runtime.admission.recoveries["text"] = lambda owner, rid: runtime.service.read(owner, rid)
    observed = SimpleNamespace(sends=[], reads=[], downloads=[], resolves=[], lists=[], active=False,
                               download_failure=False, before_download=None, before_read=None, before_resolve=None,
                               extra_file_ids=[])
    def generate(req, index, total):
        ctx = current_request.get()
        assert ctx.selected_account()["provider_account_identity"] == "account-0"
        callback = req.progress_callback
        message_id = callback.request_message_id
        assert original(runtime)["_image_slots"][str(index - 1)]["request_message_id"] == message_id
        ctx.before_send()
        observed.sends.append((index, message_id))
        for _ in range(getattr(observed, "handoff_count", 0)):
            ctx.record_stage("stream_handoff")
        cid = "image-conversation-" + str(index)
        if cursor:
            callback.record_conversation_id(cid)
        if saved_ids:
            callback.record_result_ids(["original-file-" + str(index)], [])
        if index == fail_slot:
            raise ConnectionError("synthetic interrupted original image")
        data = image_bytes(index)
        return [ImageOutput(kind="result", model=req.model, index=index, total=total, conversation_id=cid,
                            account_email="PRIVATE_ACCOUNT_EMAIL", data=[{"b64_json": base64.b64encode(data).decode(),
                            "url": image_url(data), "revised_prompt": req.prompt}])]
    class Backend(OpenAIBackendAPI):
        def __init__(self, access_token):
            assert access_token == runtime.account["access_token"]
        def _get_conversation(self, cid, **kwargs):
            observed.reads.append(cid)
            if observed.before_read:
                observed.before_read()
            index = int(cid.rsplit("-", 1)[1])
            user = dict(observed.sends)[index]
            def message(mid, role, content, **extra):
                return {"id": mid, "author": {"role": role}, "content": content, **extra}
            return {"conversation_id": cid, "current_node": "unrelated-answer", "mapping": {
                user: {"parent": "root", "message": message(user, "user", {"content_type": "text", "parts": ["original prompt"]})},
                "original-image": {"parent": user, "message": message("original-image", "tool", {
                    "content_type": "multimodal_text", "parts": [{"content_type": "image_asset_pointer",
                    "asset_pointer": "file-service://original-file-" + str(index)}, *[
                        {"content_type": "image_asset_pointer", "asset_pointer": "file-service://" + fid}
                        for fid in observed.extra_file_ids]]}, status="finished_successfully", create_time=1)},
                "original-final": {"parent": "original-image", "message": message("original-final", "assistant",
                    {"content_type": "text", "parts": [""]}, channel="final",
                    status="in_progress" if observed.active else "finished_successfully", end_turn=not observed.active)},
                "unrelated-user": {"parent": "root", "message": message("unrelated-user", "user", {"content_type": "text", "parts": ["other"]})},
                "unrelated-answer": {"parent": "unrelated-user", "message": message("unrelated-answer", "assistant",
                    {"content_type": "text", "parts": ["unrelated answer"]}, status="finished_successfully", end_turn=True)},
            }}
        def _list_recent_conversations(self, **kwargs):
            observed.lists.append(kwargs)
            return [{"id": "image-conversation-" + str(index), "update_time": runtime.clock.now} for index, _ in reversed(observed.sends)]
        def _get_file_download_url(self, file_id):
            assert file_id.startswith("original-file-")
            index = int(file_id.rsplit("-", 1)[1])
            observed.resolves.append(index)
            if observed.before_resolve:
                observed.before_resolve(index)
            return "https://download.example/" + str(index)
        def _poll_image_results(self, *args, **kwargs):
            raise AssertionError("saved original IDs must not poll or regenerate")
        def download_image_bytes(self, urls):
            index = int(urls[0].rsplit("/", 1)[1])
            observed.downloads.append(index)
            if observed.before_download:
                observed.before_download()
            if observed.download_failure:
                raise ConnectionError("synthetic download interruption")
            return [image_bytes(index)]
        def close(self):
            pass
    monkeypatch.setattr(conversation, "_generate_single_image", generate)
    monkeypatch.setattr(conversation, "save_image_bytes", image_url)
    monkeypatch.setattr(openai_backend_api, "OpenAIBackendAPI", Backend)
    monkeypatch.setattr("services.account_service.account_service", runtime.accounts)
    return observed


def execute(runtime, protocol, *, stream=False, n=1, scheduling=None):
    data = {"model": "gpt-image-2", "stream": stream, "n": n, "prompt": "original prompt"}
    if protocol == "openai_v1_image_edit":
        data["images"] = [(image_bytes(0), "reference.png", "image/png")]
    if protocol == "openai_v1_chat_complete":
        data["messages"] = [{"role": "user", "content": "original prompt"}]
    if protocol == "openai_v1_response":
        data["input"] = "original prompt"
        data["tools"] = [{"type": "image_generation"}]
    runtime.service.submit(WHO["id"], durable_forward.envelope(WHO, data, request(), protocol, operation="image"))
    if scheduling:
        runtime.service._update(WHO["id"], "original-wire", _scheduling=scheduling)
    context = runtime.admission.claim_next()
    assert context is not None, original(runtime)
    runtime.admission.execute(context)
    return data


def recover(runtime):
    runtime.clock.now = max(runtime.clock.now, original(runtime).get("recovery_next_at") or 0) + 1
    return runtime.service.read(WHO["id"], "original-wire")


async def response_bytes(runtime, protocol, data):
    response = await durable_forward.respond(WHO, data, request(), protocol, operation="image", service=runtime.service)
    return response.body if hasattr(response, "body") else b"".join([part async for part in response.body_iterator])


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("saved_ids", [False, True])
def test_restart_recovers_original_image_without_a_second_send(runtime, monkeypatch, protocol, stream, saved_ids):
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=saved_ids)
    data = execute(runtime, protocol, stream=stream)
    before = original(runtime)
    assert before["status"] == "unknown"
    with runtime.store.output_file(before["_wire_output"]) as handle:
        prefix = handle.read()
    assert runtime.admission.resource_snapshot()["chat_turn"]["inflight"] == 1
    runtime.service = TextTaskService(runtime.store.path, admission=runtime.admission, clock=runtime.clock)
    assert recover(runtime)["status"] == "succeeded", original(runtime)
    wire = asyncio.run(response_bytes(runtime, protocol, data))
    assert image_url(image_bytes(1)).encode() in wire or base64.b64encode(image_bytes(1)) in wire
    assert b"PRIVATE_ACCOUNT_EMAIL" not in wire
    assert original(runtime)["provider_account_identity"] == before["provider_account_identity"]
    assert original(runtime)["request_message_id"] == before["request_message_id"]
    if before.get("_wire_identity", {}).get("id"):
        assert before["_wire_identity"]["id"].encode() in wire
    with runtime.store.output_file(before["_wire_output"]) as handle:
        assert handle.read() == prefix
    assert len(observed.sends) == len(observed.downloads) == len(runtime.logs.list(type="call")) == 1
    assert runtime.admission.resource_snapshot()["chat_turn"]["inflight"] == 0


@pytest.mark.parametrize("age", [299, 301])
def test_image_capacity_is_rechecked_after_prompt_preparation(runtime, monkeypatch, age):
    from services import owned_accounts
    from services.protocol import conversation

    observed = fixture_upstream(runtime, monkeypatch)
    measured = datetime.fromisoformat(runtime.account["capacity_observed_at"])

    class Wall(datetime):
        offset = 0

        @classmethod
        def now(cls, tz=None):
            return measured.astimezone(tz) + timedelta(seconds=cls.offset)

    def prepare_tokens(text):
        assert not observed.sends
        Wall.offset = age
        return text.split()

    monkeypatch.setattr(owned_accounts, "datetime", Wall)
    monkeypatch.setattr(conversation, "encoding_for_model", lambda _model: SimpleNamespace(encode=prepare_tokens))
    execute(runtime, "openai_v1_image_generations")
    before = original(runtime)
    assert Wall.offset == age
    if age == 299:
        assert before["status"] == "unknown"
        assert len(observed.sends) == 1
    else:
        assert before["status"] == "queued" and before["upstream_outcome"] == "not_sent"
        assert not observed.sends and not before["_submission_started"]
        assert [item["reason"] for item in before["_execution_timeline"]
                if item["stage"] == "pre_submit_failure"] == ["image_capability_unavailable"]


def test_missing_cursor_recovers_by_original_message_not_latest_image(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, cursor=False)
    execute(runtime, "openai_v1_image_generations")
    assert recover(runtime)["status"] == "unknown"
    assert recover(runtime)["status"] == "succeeded", original(runtime)
    assert len(observed.sends) == len(observed.downloads) == len(observed.lists) == 1


def test_download_failure_and_active_branch_keep_saved_result_without_redrawing(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=True)
    execute(runtime, "openai_v1_image_generations")
    observed.download_failure = True
    assert recover(runtime)["status"] == "unknown"
    assert observed.reads == []  # Known file IDs go straight to download.
    observed.download_failure, observed.active = False, True
    assert recover(runtime)["status"] == "unknown"
    saved = original(runtime)["_image_slots"]["0"]["output_ref"]
    assert runtime.admission.resource_snapshot()["chat_turn"]["inflight"] == 1
    observed.active = False
    assert recover(runtime)["status"] == "succeeded"
    assert original(runtime)["_image_slots"]["0"]["output_ref"] == saved
    assert len(observed.sends) == 1 and len(observed.downloads) == 2


@pytest.mark.parametrize("protocol", ["openai_v1_image_generations", "openai_v1_chat_complete"])
def test_recovery_requeues_only_unsent_slots_and_keeps_original_account(runtime, monkeypatch, protocol):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=2)
    data = execute(runtime, protocol, n=3, stream=True)
    before = original(runtime)
    assert [index for index, _ in observed.sends] == [1, 2]
    first_ref = before["_image_slots"]["0"]["output_ref"]
    assert recover(runtime)["status"] == "queued"
    runtime.accounts.update_account(runtime.account["access_token"], {"managed_disabled": True})
    assert runtime.admission.claim_next() is None
    runtime.accounts.update_account(runtime.account["access_token"], {"managed_disabled": False})
    assert runtime.admission.claim_next() is None  # Re-enable still needs a valid refresh.
    runtime.accounts.update_account(runtime.account["access_token"], {"status": "正常"})
    context = runtime.admission.claim_next()
    assert context is not None, original(runtime).get("waiting")
    runtime.admission.execute(context)
    after = original(runtime)
    assert after["status"] == "succeeded", after
    assert after["_image_slots"]["0"]["output_ref"] == first_ref
    assert [index for index, _ in observed.sends] == [1, 2, 3]
    assert observed.downloads == [2]
    assert len(runtime.logs.list(type="call")) == 1
    wire = asyncio.run(response_bytes(runtime, protocol, data))
    for index in [1, 2, 3]:
        assert image_url(image_bytes(index)).encode() in wire or base64.b64encode(image_bytes(index)) in wire
    if before.get("_wire_identity", {}).get("id"):
        assert before["_wire_identity"]["id"].encode() in wire


@pytest.mark.parametrize("corruption", [
    "missing_ref", "foreign_message", "different_count", "duplicate_ref", "missing_slot",
    "later_send", "extra_conversation", "hold", "no_guard", "wrong_owner",
])
def test_contradictory_saved_prefix_never_authorizes_another_send(runtime, monkeypatch, corruption):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=2)
    execute(runtime, "openai_v1_image_generations", n=3)
    assert recover(runtime)["status"] == "queued"
    receipt = original(runtime)
    slots = receipt["_image_slots"]
    changes = {}
    if corruption == "missing_ref":
        slots["0"].pop("output_ref")
    elif corruption == "foreign_message":
        slots["0"]["request_message_id"] = "unrelated"
    elif corruption == "different_count":
        changes["_image_recovery"] = {**receipt["_image_recovery"], "n": 4}
    elif corruption == "duplicate_ref":
        slots["0"]["output_ref"] = slots["1"]["output_ref"]
    elif corruption == "missing_slot":
        slots.pop("0")
    elif corruption == "later_send":
        changes["_last_sent_sequence"] = 2
    elif corruption == "extra_conversation":
        from services.durable_image_forward import _slot_message_id
        slots["2"] = {"request_message_id": _slot_message_id(WHO["id"], "original-wire", receipt, 2),
                      "conversation_id": "may-already-have-sent"}
        changes["_send_sequence"] = 2
    elif corruption == "hold":
        changes["_send_hold"] = True
    elif corruption == "no_guard":
        changes["_execution_timeline"] = []
    else:
        from services.durable_image_forward import _slot_message_id
        slots["1"]["request_message_id"] = _slot_message_id("other-owner", "original-wire", receipt, 1)
    runtime.service._update(WHO["id"], "original-wire", _image_slots=slots, **changes)
    assert runtime.admission.claim_next() is None
    assert [index for index, _ in observed.sends] == [1, 2]
    assert original(runtime)["_image_slots"] == slots
    if corruption != "hold":
        assert recover(runtime)["status"] != "queued"
        assert runtime.admission.claim_next() is None
        assert [index for index, _ in observed.sends] == [1, 2]


@pytest.mark.parametrize("changed", ["before_send", "missing_file", "wrong_output", "empty_file"])
def test_read_saved_slots_and_revalidate_after_claim(runtime, monkeypatch, changed):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=2)
    execute(runtime, "openai_v1_image_generations", n=3)
    assert recover(runtime)["status"] == "queued"
    ctx = runtime.admission.claim_next()
    assert ctx is not None
    slots = original(runtime)["_image_slots"]
    if changed == "before_send":
        send = ctx.before_send
        def corrupt():
            latest = original(runtime)["_image_slots"]
            latest["2"]["conversation_id"] = "conflicting-conversation"
            runtime.admission.update_claim(ctx, _image_slots=latest)
            send()
        monkeypatch.setattr(ctx, "before_send", corrupt)
    elif changed == "missing_file":
        (runtime.store.input_dir / slots["1"]["output_ref"]).unlink()
    elif changed == "empty_file":
        (runtime.store.input_dir / slots["1"]["output_ref"]).write_bytes(b"[]")
    else:
        slots["0"]["output_ref"], slots["1"]["output_ref"] = slots["1"]["output_ref"], slots["0"]["output_ref"]
        runtime.admission.update_claim(ctx, _image_slots=slots)
    runtime.admission.execute(ctx)
    assert [index for index, _ in observed.sends] == [1, 2]
    assert original(runtime)["status"] == "unknown"
    assert original(runtime)["upstream_outcome"] == "generated"
    assert recover(runtime)["status"] == "unknown"
    assert original(runtime)["recovery_next_at"] > runtime.clock.now
    assert original(runtime)["_image_slots"]["0"]["output_ref"] == slots["0"]["output_ref"]
    if changed in {"empty_file", "missing_file"}:
        assert original(runtime)["_turn_reserved"] is False
    if changed == "before_send":
        assert original(runtime)["_image_slots"]["2"]["conversation_id"] == "conflicting-conversation"


@pytest.mark.parametrize("flag", ["_send_hold", "_recovery_paused", "_recovery_suppressed"])
def test_paused_saved_prefix_keeps_its_place_until_released(runtime, monkeypatch, flag):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=1)
    execute(runtime, "openai_v1_image_generations", n=2)
    assert recover(runtime)["status"] == "queued"
    runtime.service._update(WHO["id"], "original-wire", **{flag: True})
    saved = original(runtime)["_image_slots"]
    for _ in range(2):
        assert runtime.admission.claim_next() is None
        assert original(runtime)["status"] == "queued"
        assert original(runtime)["_image_slots"] == saved
    runtime.service._update(WHO["id"], "original-wire", **{flag: False})
    ctx = runtime.admission.claim_next()
    assert ctx is not None
    runtime.admission.execute(ctx)
    assert original(runtime)["status"] == "succeeded"
    assert [i for i, _ in observed.sends] == [1, 2]


def test_saved_slots_survive_rolling_diagnostic_timeline(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=3)
    observed.handoff_count = 12
    execute(runtime, "openai_v1_image_generations", n=4)
    assert recover(runtime)["status"] == "queued"
    timeline = original(runtime)["_execution_timeline"]
    assert len(timeline) == 32 and sum(e["stage"] == "send_guard_passed" for e in timeline) < 3
    ctx = runtime.admission.claim_next()
    assert ctx is not None
    runtime.admission.execute(ctx)
    assert original(runtime)["status"] == "succeeded"
    assert [i for i, _ in observed.sends] == [1, 2, 3, 4]


def test_first_send_deadline_does_not_restart_after_a_verified_original_image(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch)
    deadline = datetime.fromtimestamp(runtime.clock.now + 1, timezone.utc).isoformat()
    execute(runtime, "openai_v1_image_generations", n=2,
            scheduling={"wait_deadline": deadline, "workflow_id": "multi-image"})
    runtime.clock.now += 10
    assert recover(runtime)["status"] == "queued"
    ctx = runtime.admission.claim_next()
    assert ctx is not None
    runtime.admission.execute(ctx)
    assert original(runtime)["status"] == "succeeded"
    assert original(runtime)["_scheduling"]["wait_deadline"] == deadline
    assert [i for i, _ in observed.sends] == [1, 2]


@pytest.mark.parametrize("interrupt", ["claim", "sequence", "identity"])
def test_lost_claim_for_next_slot_uses_saved_prefix_after_restart(runtime, monkeypatch, interrupt):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=1)
    execute(runtime, "openai_v1_image_generations", n=2)
    assert recover(runtime)["status"] == "queued"
    stale = runtime.admission.claim_next()
    assert stale is not None
    if interrupt != "claim":
        stale.image_slot(1)
    if interrupt == "identity":
        from services.durable_image_forward import _slot_message_id
        receipt = original(runtime)
        slots = receipt["_image_slots"]
        slots["1"] = {"request_message_id": _slot_message_id(WHO["id"], "original-wire", receipt, 1)}
        runtime.admission.update_claim(stale, _image_slots=slots)
    runtime.clock.now += runtime.admission.CLAIM_SECONDS + 2
    runtime.admission.start()
    try:
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and original(runtime)["status"] != "succeeded":
            time.sleep(0.02)
        assert original(runtime)["status"] == "succeeded", original(runtime).get("waiting")
        assert [i for i, _ in observed.sends] == [1, 2]
        from services.request_context import AdmissionLost
        with pytest.raises(AdmissionLost):
            stale.before_send()
        assert original(runtime)["status"] == "succeeded"
    finally:
        runtime.admission.stop()


def test_daemon_recovers_original_then_dispatches_only_remaining_slots(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=2)
    execute(runtime, "openai_v1_image_generations", n=4, stream=True)
    receipt = original(runtime)
    first = receipt["_image_slots"]["0"]["output_ref"]
    runtime.clock.now = max(runtime.clock.now, receipt.get("recovery_next_at") or 0) + 1
    runtime.admission.start()
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and original(runtime)["status"] != "succeeded":
            time.sleep(0.02)  # Observe the stored receipt only. No read/claim/wake callback.
        after = original(runtime)
        assert after["status"] == "succeeded", after.get("waiting")
        assert after["_image_slots"]["0"]["output_ref"] == first
        assert after["provider_binding_id"] == receipt["provider_binding_id"]
        assert [index for index, _ in observed.sends] == [1, 2, 3, 4]
        assert observed.downloads == [2]
    finally:
        runtime.admission.stop()


def test_expired_recovery_worker_cannot_overwrite_new_claim_or_requeue_twice(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=True)
    execute(runtime, "openai_v1_image_generations", n=2)
    entered, release = threading.Event(), threading.Event()
    first = []
    def block_first():
        if not first:
            first.append(True)
            entered.set()
            assert release.wait(10)
    observed.before_download = block_first
    with ThreadPoolExecutor() as executor:
        reading = executor.submit(runtime.service.read, WHO["id"], "original-wire")
        assert entered.wait(2)
        second = TextTaskService(runtime.store.path, admission=runtime.admission, clock=runtime.clock)
        assert second.read(WHO["id"], "original-wire")["status"] == "unknown"
        assert len(observed.downloads) == 1
        # A second process has its own conversation locks; SQLite is the
        # shared lease fence even after the first worker stops heartbeating.
        from services.account_service import AccountService
        from services.storage.json_storage import JSONStorageBackend
        monkeypatch.setattr("services.account_service.account_service", AccountService(
            JSONStorageBackend(runtime.store.path.parent / "accounts.json")))
        runtime.clock.now += 61
        assert second.read(WHO["id"], "original-wire")["status"] == "queued"
        new_ref = original(runtime)["_image_slots"]["0"]["output_ref"]
        release.set()
        assert reading.result(timeout=2)["status"] == "queued"
    assert original(runtime)["_image_slots"]["0"]["output_ref"] == new_ref
    admitted = runtime.admission.claim_next()
    assert admitted is not None
    runtime.admission.execute(admitted)
    assert original(runtime)["status"] == "succeeded"
    assert [index for index, _ in observed.sends] == [1, 2]


def test_saved_slots_rebuild_incomplete_wire_without_upstream_or_duplicate_log(runtime, monkeypatch):
    from services.protocol import openai_v1_chat_complete as chat
    observed = fixture_upstream(runtime, monkeypatch, fail_slot=0)
    formatter = chat.stream_image_chat_completion
    def disconnected(outputs, model, **kwargs):
        yield from formatter(outputs, model, **kwargs)
        raise ConnectionError("synthetic wire completion failure")
    monkeypatch.setattr(chat, "stream_image_chat_completion", disconnected)
    data = execute(runtime, "openai_v1_chat_complete", stream=True, n=2)
    before = original(runtime)
    assert before["status"] == "unknown" and before["_completed_slot"] == 1
    monkeypatch.setattr(chat, "stream_image_chat_completion", formatter)
    runtime.admission.recover_one()  # No subscriber or explicit recover request.
    assert original(runtime)["status"] == "succeeded"
    wire = asyncio.run(response_bytes(runtime, "openai_v1_chat_complete", data))
    assert before["_wire_identity"]["id"].encode() in wire
    assert [index for index, _ in observed.sends] == [1, 2]
    assert observed.reads == observed.downloads == []
    assert original(runtime)["_image_slots"] == before["_image_slots"]
    assert len(runtime.logs.list(type="call")) == 1


def test_old_raw_image_without_recovery_metadata_is_not_replayed(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch)
    execute(runtime, "openai_v1_image_generations")
    runtime.service._update(WHO["id"], "original-wire", _image_recovery=None)
    runtime.admission.recover_one()
    assert recover(runtime)["status"] == "unknown"
    assert len(observed.sends) == 1 and observed.reads == observed.downloads == []


@pytest.mark.parametrize("stage", ["read_image_request", "resolve_image_download", "download_image"])
def test_recovery_429_keeps_original_request_and_distinguishes_account_from_download(runtime, monkeypatch, stage):
    from services.account_request_pacing import AccountRequestClock
    from services.request_context import AdmissionLost
    from utils.helper import UpstreamHTTPError
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=stage != "read_image_request")
    execute(runtime, "openai_v1_image_generations")
    clock = AccountRequestClock("synthetic-account", runtime.store.path.parent / "test-pacing.json")
    def limited(*args):
        with pytest.raises(AdmissionLost):
            current_request.get().before_send()
        if stage != "download_image":
            clock.limited(123, evidence={"phase": "account_read", "upstream_request_id": "original-upstream-get"})
        raise UpstreamHTTPError(stage, 429, "PRIVATE_ERROR_BODY", retry_after=123)
    if stage == "read_image_request":
        observed.before_read = limited
    elif stage == "resolve_image_download":
        observed.before_resolve = limited
    else:
        observed.before_download = limited
    assert recover(runtime)["status"] == "unknown"
    receipt = original(runtime)
    assert receipt["recovery_error_code"] == "RECOVERY_RATE_LIMITED"
    assert receipt["recovery_phase"] == stage and receipt["recovery_retry_after_seconds"] == 123
    assert receipt["recovery_last_read_error"]["phase"] == stage
    assert receipt["recovery_last_read_error"]["category"] == "http"
    assert receipt["recovery_last_read_error"]["http_status"] == 429
    assert receipt["recovery_next_at"] == runtime.clock.now + 123
    if stage != "download_image":
        assert receipt["rate_limit"]["layer"] == "upstream_chatgpt"
        assert receipt["rate_limit"]["recovery_phase"] == stage
        assert receipt["rate_limit"]["upstream_request_id"] == "original-upstream-get"
        assert receipt["rate_limit"]["request_ref"] == hashlib.sha256((WHO["id"] + ":original-wire").encode()).hexdigest()[:24]
        assert clock.cooldown_until > 0
    else:
        assert "rate_limit" not in receipt and clock.cooldown_until == 0
    assert "PRIVATE_ERROR_BODY" not in json.dumps(receipt)
    assert len(observed.sends) == 1
    observed.before_read = observed.before_resolve = observed.before_download = None
    assert recover(runtime)["status"] == "succeeded"
    assert len(observed.sends) == 1


@pytest.mark.parametrize("kind,code,category", [
    ("connection", "RECOVERY_TRANSPORT_FAILED", "transport"),
    ("timeout", "RECOVERY_READ_FAILED", "timeout"),
    ("invalid_delay", "RECOVERY_RATE_LIMITED", "http"),
])
def test_image_recovery_preserves_typed_failure_without_exception_text(runtime, monkeypatch, kind, code, category):
    from utils.helper import UpstreamHTTPError
    observed = fixture_upstream(runtime, monkeypatch)
    execute(runtime, "openai_v1_image_generations")
    def fail(*args):
        if kind == "connection":
            raise ConnectionError("PRIVATE_TRANSPORT_ERROR")
        if kind == "timeout":
            raise TimeoutError("PRIVATE_TRANSPORT_ERROR")
        raise UpstreamHTTPError("read_image_request", 429, "PRIVATE_TRANSPORT_ERROR", retry_after=float("inf"))
    observed.before_read = fail
    assert recover(runtime)["status"] == "unknown"
    receipt = original(runtime)
    assert receipt["recovery_error_code"] == code
    assert receipt["recovery_last_read_error"]["phase"] == "read_image_request"
    assert receipt["recovery_last_read_error"]["category"] == category
    assert receipt["recovery_retry_after_seconds"] is None
    assert "PRIVATE_TRANSPORT_ERROR" not in json.dumps(receipt)
    assert len(observed.sends) == 1


def test_partial_original_url_failure_does_not_publish_partial_success(runtime, monkeypatch):
    from services import durable_image_forward
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=True)
    execute(runtime, "openai_v1_image_generations")
    runtime.service._update(WHO["id"], "original-wire", **durable_image_forward._slot_changes(
        original(runtime), 0, file_ids=["original-file-1", "original-file-2"]))
    def fail_second(index):
        if index == 2:
            raise ConnectionError("synthetic second original URL unavailable")
    observed.before_resolve = fail_second
    assert recover(runtime)["status"] == "unknown"
    assert original(runtime)["_image_slots"]["0"]["file_ids"] == ["original-file-1", "original-file-2"]
    assert not original(runtime)["_image_slots"]["0"].get("completed")
    assert observed.resolves == [1, 2] and observed.downloads == []
    assert len(observed.sends) == 1


def test_verified_turn_end_releases_model_during_download_failure(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch)
    execute(runtime, "openai_v1_image_generations")
    observed.download_failure = True
    assert recover(runtime)["status"] == "unknown"
    receipt = original(runtime)
    assert receipt["_image_slots"]["0"]["turn_end"]["request_message_id"] == receipt["request_message_id"]
    assert runtime.admission.resource_snapshot()["chat_turn"]["inflight"] == 0
    assert receipt["recovery_phase"] == "download_image"
    assert not receipt["_image_slots"]["0"].get("completed")
    assert len(observed.sends) == 1


@pytest.mark.parametrize("cached", [False, True])
def test_completed_branch_adds_results_missing_from_saved_ids(runtime, monkeypatch, cached):
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=True)
    data = execute(runtime, "openai_v1_image_generations")
    previous_ref = None
    if cached:
        observed.active = True
        assert recover(runtime)["status"] == "unknown"
        previous_ref = original(runtime)["_image_slots"]["0"]["output_ref"]
        with runtime.store.output_file(previous_ref) as handle:
            previous_bytes = handle.read()
        observed.active = False
    observed.extra_file_ids = ["original-file-2"]
    assert recover(runtime)["status"] == "succeeded"
    wire = json.loads(asyncio.run(response_bytes(runtime, "openai_v1_image_generations", data)))
    assert [item["url"] for item in wire["data"]] == [image_url(image_bytes(1)), image_url(image_bytes(2))]
    assert original(runtime)["_image_slots"]["0"]["file_ids"] == ["original-file-1", "original-file-2"]
    assert len(observed.sends) == 1
    if previous_ref:
        with runtime.store.output_file(previous_ref) as handle:
            assert handle.read() == previous_bytes


def test_missing_terminal_result_download_failure_preserves_cached_output_until_complete(runtime, monkeypatch):
    observed = fixture_upstream(runtime, monkeypatch, saved_ids=True)
    data = execute(runtime, "openai_v1_image_generations")
    observed.active = True
    assert recover(runtime)["status"] == "unknown"
    cached = original(runtime)["_image_slots"]["0"]["output_ref"]
    observed.active = False
    observed.extra_file_ids = ["original-file-2"]
    def fail_second(index):
        if index == 2:
            raise ConnectionError("synthetic original second result download unavailable")
    observed.before_resolve = fail_second
    assert recover(runtime)["status"] == "unknown"
    assert original(runtime)["_image_slots"]["0"]["output_ref"] == cached
    assert not original(runtime)["_image_slots"]["0"].get("completed")
    observed.before_resolve = None
    assert recover(runtime)["status"] == "succeeded"
    wire = json.loads(asyncio.run(response_bytes(runtime, "openai_v1_image_generations", data)))
    assert len(wire["data"]) == 2 and len(observed.sends) == 1


def test_duplicate_bytes_from_successful_original_urls_complete_without_repeated_downloads(runtime, monkeypatch):
    from services import openai_backend_api
    observed = fixture_upstream(runtime, monkeypatch)
    observed.extra_file_ids = ["original-file-2"]
    downloads = []
    class Session:
        def get(self, url, **kwargs):
            downloads.append(url)
            return SimpleNamespace(status_code=200, content=image_bytes(1))
    monkeypatch.setattr(openai_backend_api.OpenAIBackendAPI, "session", Session(), raising=False)
    monkeypatch.setattr(openai_backend_api.OpenAIBackendAPI, "download_image_bytes", OpenAIBackendAPI.download_image_bytes)
    data = execute(runtime, "openai_v1_image_generations")
    assert recover(runtime)["status"] == "succeeded"
    wire = json.loads(asyncio.run(response_bytes(runtime, "openai_v1_image_generations", data)))
    assert len(wire["data"]) == 1 and wire["data"][0]["url"] == image_url(image_bytes(1))
    assert recover(runtime)["status"] == "succeeded"
    assert downloads == ["https://download.example/1", "https://download.example/2"]
    assert len(observed.sends) == 1
