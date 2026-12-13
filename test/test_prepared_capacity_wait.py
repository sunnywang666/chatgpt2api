import json
import threading

import pytest
from services.account_request_pacing import AccountRequestClock
from services import pool_admission
PreparedCapacityBusy = getattr(pool_admission, "PreparedCapacityBusy", pool_admission.AdmissionLost)
from services.request_context import AdmissionLost, executing
from services.config import config
from test.test_image_thread_continuity import runtime
from test.test_account_request_pacing import Response


def body(mid):
    return {"action": "next", "messages": [{"id": mid, "author": {"role": "user"},
        "content": {"content_type": "multimodal_text", "parts": [
            {"content_type": "image_asset_pointer", "asset_pointer": "file-service://fixture"}, "prompt"]}}]}


@pytest.mark.parametrize('encoded', [False, True])
def test_prepared_same_payload_waits_unlocked_and_rechecks(runtime, monkeypatch, encoded):
    r = runtime
    r.submit('wait')
    ctx = r.admission.claim_next()
    mid = 'fixture-original-message'
    r.admission.update_claim(ctx, request_message_id=mid)
    clock = AccountRequestClock('fixture-wait')
    for name in ('account_request_interval_secs', 'account_message_interval_secs'):
        monkeypatch.setattr(type(config), name, property(lambda _: 0))
    monkeypatch.setattr(ctx, 'image_capability_refresh', lambda: None)
    calls, sent, checks = [], [], []
    released = threading.Event()
    original_wait = r.admission.wait_capacity
    def wait(generation, timeout):
        assert clock.turn_lock.acquire(blocking=False)
        clock.turn_lock.release()
        assert clock.lock.acquire(blocking=False)
        clock.lock.release()
        released.set()
        return original_wait(generation, timeout)
    monkeypatch.setattr(r.admission, 'wait_capacity', wait)
    def guard(context, *, send_call_started=False):
        calls.append(context.claim)
        if len(calls) == 1:
            raise PreparedCapacityBusy('original Chat account capacity changed before send')
    monkeypatch.setattr(r.admission, '_before_send_guard', guard)
    def release():
        assert released.wait(2)
        r.admission.wake()
    t = threading.Thread(target=release)
    t.start()
    payload = body(mid)
    opts = {'data': json.dumps(payload)} if encoded else {'json': payload}
    def send(*args, **kwargs):
        sent.append(kwargs.get('data') if encoded else kwargs.get('json'))
        return Response()
    with executing(ctx):
        resp = clock.request(send, 'POST', 'https://fixture.invalid/backend-api/conversation',
                             _account_request_preflight=lambda _read: checks.append('read'), **opts)
    t.join()
    resp.close()
    assert len(calls) == len(checks) == 2 and len(sent) == 1
    assert (json.loads(sent[0]) if encoded else sent[0]) == payload
    assert calls[0] == calls[1] == ctx.claim


def test_changed_original_never_posts_after_wait(runtime, monkeypatch):
    r = runtime
    r.submit('changed')
    ctx = r.admission.claim_next()
    r.admission.update_claim(ctx, request_message_id='fixture-original-message')
    clock = AccountRequestClock('fixture-changed')
    for name in ('account_request_interval_secs', 'account_message_interval_secs'):
        monkeypatch.setattr(type(config), name, property(lambda _: 0))
    monkeypatch.setattr(ctx, 'image_capability_refresh', lambda: None)
    count = []
    def guard(_context, *, send_call_started=False):
        count.append(True)
        if len(count) == 1:
            raise PreparedCapacityBusy('original Chat account capacity changed before send')
        raise AdmissionLost('original image binding changed before send')
    monkeypatch.setattr(r.admission, '_before_send_guard', guard)
    monkeypatch.setattr(r.admission, 'wait_capacity', lambda *_args: None)
    sent = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(lambda *a, **k: sent.append(True), 'POST',
            'https://fixture.invalid/backend-api/conversation', json=body(r.read('changed')['request_message_id']))
    assert not sent and len(count) == 2
    assert not r.read('changed').get('_submission_started')


def test_busy_timeout_requeues_without_marking_sent(runtime, monkeypatch):
    r = runtime
    r.submit('timeout')
    ctx = r.admission.claim_next()
    r.admission.update_claim(ctx, request_message_id='original-message')
    clock = AccountRequestClock('fixture-timeout')
    for name in ('account_request_interval_secs', 'account_message_interval_secs'):
        monkeypatch.setattr(type(config), name, property(lambda _: 0))
    monkeypatch.setattr(ctx, 'image_capability_refresh', lambda: None)
    def guard(_context, *, send_call_started=False):
        raise PreparedCapacityBusy('original Chat account capacity changed before send')
    monkeypatch.setattr(r.admission, '_before_send_guard', guard)
    sent = []
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(lambda *a, **k: sent.append(True), 'POST',
            'https://fixture.invalid/backend-api/conversation', json=body('original-message'))
    saved = r.read('timeout')
    assert not sent and saved['status'] == 'queued' and not saved.get('_submission_started')
    assert not saved.get('_claim_id')


@pytest.mark.parametrize('case', ['multi', 'wrong_message'])
def test_ineligible_claim_does_not_wait(runtime, monkeypatch, case):
    r = runtime
    r.submit('not-eligible')
    ctx = r.admission.claim_next()
    changes = {'request_message_id': 'original-message'}
    if case == 'multi':
        changes['_expected_sends'] = 2
    r.admission.update_claim(ctx, **changes)
    clock = AccountRequestClock('fixture-ineligible')
    for name in ('account_request_interval_secs', 'account_message_interval_secs'):
        monkeypatch.setattr(type(config), name, property(lambda _: 0))
    monkeypatch.setattr(ctx, 'image_capability_refresh', lambda: None)
    def guard(_context, *, send_call_started=False):
        raise PreparedCapacityBusy('original Chat account capacity changed before send')
    monkeypatch.setattr(r.admission, '_before_send_guard', guard)
    def forbidden(*_args):
        raise AssertionError('ineligible claim waited')
    monkeypatch.setattr(r.admission, 'wait_capacity', forbidden)
    message_id = 'different-message' if case == 'wrong_message' else 'original-message'
    with executing(ctx), pytest.raises(AdmissionLost):
        clock.request(lambda *a, **k: pytest.fail('no POST'), 'POST',
            'https://fixture.invalid/backend-api/conversation', json=body(message_id))
    assert r.read('not-eligible')['status'] == 'queued'


@pytest.mark.parametrize("kind", ["image", "text"])
def test_real_capacity_race_reuses_prepared_payload(monkeypatch, kind):
    from test.test_pool_admission import AdmissionTests
    case = AdmissionTests(methodName='runTest')
    case.setUp()
    try:
        case.admission.settings = lambda: {'chat_account_concurrency': 1,
            'image_account_concurrency': 1, 'codex_max_concurrency': 4}
        if kind == 'image':
            case.image('prepared')
            second = case.admission.claim_next()
            case.submit('first')
            first = case.admission.claim_next()
        else:
            case.submit('prepared')
            second = case.admission.claim_next()
            case.image('first')
            first = case.admission.claim_next()
        assert first and second
        first.before_send()
        original_message = 'fixture-original-message'
        case.admission.update_claim(second, request_message_id=original_message)
        clock = AccountRequestClock('real-race')
        for name in ('account_request_interval_secs', 'account_message_interval_secs'):
            monkeypatch.setattr(type(config), name, property(lambda _: 0))
        monkeypatch.setattr(second, 'image_capability_refresh', lambda: None)
        entered = threading.Event()
        saved_wait = case.admission.wait_capacity
        def wait(generation, timeout):
            entered.set()
            return saved_wait(generation, timeout)
        monkeypatch.setattr(case.admission, 'wait_capacity', wait)
        sent = []
        def release():
            assert entered.wait(2)
            if kind == 'image':
                first.terminal(True)
            else:
                case.images._update_task('happy:first', request_message_id='winning-original',
                    upstream_unfinished=False, upstream_outcome='generated', result_file_ids=['winning-file'])
                case.admission.wake()
        t = threading.Thread(target=release)
        t.start()
        from services.openai_backend_api import OpenAIBackendAPI
        from test.test_image_thread_continuity import SOURCE
        backend = OpenAIBackendAPI.__new__(OpenAIBackendAPI)
        backend.access_token = 'fixture-token'
        backend.text_request_message_id = original_message
        backend.progress_callback = None
        uploads = []
        def upload(*_args):
            uploads.append(True)
            return {'file_id': 'fixture', 'width': 3, 'height': 4,
                    'file_size': len(SOURCE), 'mime_type': 'image/png', 'file_name': 'image.png'}
        backend._upload_image = upload
        expected = body(original_message)
        with executing(second):
            if kind == 'text':
                messages = backend._api_messages_to_conversation_messages([
                    {'role': 'user', 'content': [{'type': 'image', 'data': SOURCE, 'mime': 'image/png'},
                                                 {'type': 'text', 'text': 'prompt'}]}])
                prepared = {'action': 'next', 'messages': messages}
                result = clock.request(lambda *a, **kw: sent.append(kw['json']) or Response(), 'POST',
                    'https://fixture.invalid/backend-api/conversation', json=prepared)
                result.close()
            else:
                backend._bootstrap = lambda: None
                backend._get_chat_requirements = lambda: None
                backend._prepare_image_conversation = lambda *a, **k: None
                def start(_prompt, _requirements, _conduit, _model, references, **_kwargs):
                    prepared = body(original_message)
                    prepared['messages'][0]['content']['parts'][0]['asset_pointer'] = 'file-service://' + references[0]['file_id']
                    return clock.request(lambda *a, **kw: sent.append(kw['json']) or Response(), 'POST',
                        'https://fixture.invalid/backend-api/conversation', json=prepared)
                backend._start_image_generation = start
                backend._iter_sse_payloads_capped = lambda *_a, **_kw: iter(())
                backend._image_active_timeout = lambda value: value
                list(backend._stream_picture_conversation('prompt', 'gpt-image-2', ['fixture']))
        t.join()
        assert len(uploads) == 1 and len(sent) == 1
        assert sent[0]['messages'][0]['id'] == original_message
        assert sent[0]['messages'][0]['content']['parts'][0]['asset_pointer'] == 'file-service://fixture'
        assert second.receipt()['_submission_started'] is True
    finally:
        case.doCleanups()
