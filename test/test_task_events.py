"""Owner-scoped, committed-only notifications without an upstream dependency."""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api import task_events as events
from services.program_key_policy import make_policy
from services.task_store import TaskStore


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / 'events.sqlite3')
    store.initialize()
    identity = {'id': 'one', 'role': 'user', 'policy': make_policy(['chat'], revision=1).to_record()}
    monkeypatch.setattr(events, 'require_identity', lambda *a, **k: identity.copy())
    monkeypatch.setattr(events, 'CHECK_SECONDS', 0.001)
    app = FastAPI()
    service = SimpleNamespace(store=store, admission=None)
    app.state.event_service = service
    for kind in ('image', 'text'):
        app.include_router(events.create_router(kind, lambda: service))
    def put(kind='image', rid='original', owner='one', **fields):
        row = {'model': 'gpt-image-2' if kind == 'image' else 'gpt-5-6-thinking', **fields}
        with store.transaction() as db:
            if kind == 'text':
                # The ordinary acceptance service owns insertion of text rows.
                cols = [r[1] for r in db.execute('PRAGMA table_info(requests)')]
                values = {'owner': owner, 'id': rid, 'receipt': json.dumps(row),
                          'request_hash': 'fixture', 'input_path': '', 'created_at': 1}
                names = [name for name in cols if name in values]
                db.execute('INSERT OR REPLACE INTO requests (' + ','.join(names) + ') VALUES (' + ','.join('?' for _ in names) + ')', [values[name] for name in names])
            else:
                store.write_receipt(db, kind, owner, rid, row)
    with TestClient(app) as client:
        yield client, put, identity, store


def test_current_saved_result_and_reconnect_are_read_only_and_redacted(runtime):
    client, put, _, store = runtime
    put(status='success', data=[{'url': 'private-signed-url', 'b64_json': 'YQ=='}], access_token='secret')
    for _ in range(2):
        response = client.get('/api/image-tasks/original/events')
        assert response.status_code == 200
        assert 'event: result_ready' in response.text
        assert 'private' not in response.text and 'secret' not in response.text
        assert response.headers['x-accel-buffering'] == 'no'
    with store.connect() as db:
        assert store.read_receipt(db, 'image', 'one', 'original')['status'] == 'success'
    assert client.get('/api/image-tasks/other/events').status_code == 404
    put(owner='other', rid='someone-else', status='success', data=[{}])
    assert client.get('/api/image-tasks/someone-else/events').status_code == 404


def test_running_to_committed_result_and_revocation(runtime, monkeypatch):
    client, put, identity, _ = runtime
    put(status='running', data=[])
    calls = 0
    def authenticate(*a, **k):
        nonlocal calls
        calls += 1
        if calls == 2:
            put(status='success', data=[{'url': 'saved', 'b64_json': 'YQ=='}])
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', authenticate)
    result = client.get('/api/image-tasks/original/events')
    assert result.text.index('event: state') < result.text.index('event: result_ready')
    put(status='running', data=[])
    calls = 0
    def revoked(*a, **k):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise HTTPException(401)
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', revoked)
    result = client.get('/api/image-tasks/original/events')
    assert 'event: access_lost' in result.text and 'event: result_ready' not in result.text


def test_image_stages_emit_state_changes_without_exposing_assets(runtime, monkeypatch):
    client, put, identity, _ = runtime
    put(status='running', upstream_outcome='unknown', conversation_id='original')
    changes = iter([
        {'status': 'running', 'upstream_submission_started': False},
        {'status': 'running', 'upstream_submission_started': True},
        {'status': 'running', 'result_file_ids': ['private-asset']},
        {'status': 'running', 'result_file_ids': ['private-asset'],
         '_execution_timeline': [{'stage': 'upstream_terminal', 'known': True}]},
        {'status': 'running', '_pending_image_output': {'output_ref': 'private-ref', 'coverage': {}}},
        {'status': 'success', 'data': [{'url': 'private-result', 'b64_json': 'YQ=='}]},
    ])
    calls = 0
    def authenticate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            put(**next(changes))
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', authenticate)
    response = client.get('/api/image-tasks/original/events')
    payloads = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    assert [p['result_stage'] for p in payloads] == ['submission_unconfirmed', 'preparing', 'submitted', 'assets_discovered',
        'upstream_finished', 'downloaded_waiting_original_confirmation', 'result_ready']
    assert all(p['result_ready'] is False for p in payloads[:-1])
    assert response.text.count('event: state\n') == 6
    assert response.text.count('event: result_ready\n') == 1
    assert 'private-' not in response.text


def test_policy_change_and_bounded_wait(runtime, monkeypatch):
    client, put, identity, _ = runtime
    put(status='running', data=[])
    monkeypatch.setattr(events, 'STREAM_SECONDS', 0)
    result = client.get('/api/image-tasks/original/events')
    assert 'event: reconnect' in result.text and 'event: result_ready' not in result.text
    identity['policy'] = make_policy(['codex'], revision=2).to_record()
    assert client.get('/api/image-tasks/original/events').status_code == 403


@pytest.mark.parametrize('fields,expected', [
    ({}, 'upstream_finished'),
    ({'_send_sequence': 2}, 'assets_discovered'),
    ({'_expected_sends': 2}, 'assets_discovered'),
    ({'_recovery_paused': True}, 'needs_attention'),
    ({'_recovery_suppressed': True}, 'needs_attention'),
    ({'_execution_timeline': [{'stage': 'upstream_terminal', 'known': False}]}, 'assets_discovered'),
])
def test_terminal_observation_is_current_progress_only(runtime, fields, expected):
    _, put, identity, store = runtime
    row = {'status': 'running', 'result_file_ids': ['private-asset'],
           '_execution_timeline': [{'stage': 'upstream_terminal', 'known': True}], **fields}
    put(**row)
    snapshot = events._snapshot('image', SimpleNamespace(store=store), identity, 'original')
    assert snapshot['result_stage'] == expected
    assert snapshot['result_ready'] is False and snapshot['result_count'] == 0
    with store.connect() as db:
        unchanged = store.read_receipt(db, 'image', identity['id'], 'original')
    assert unchanged == {'model': 'gpt-image-2', **row}


@pytest.mark.parametrize('kind,status,body', [('image', 'success', {'data': []}),
    ('text', 'succeeded', {'content': '  '}), ('image', 'unknown', {})])
def test_empty_or_unknown_is_attention_not_success(runtime, kind, status, body):
    client, put, _, _ = runtime
    put(kind=kind, status=status, **body)
    prefix = 'image-tasks' if kind == 'image' else 'chat-requests'
    result = client.get('/api/' + prefix + '/original/events')
    assert 'event: needs_attention' in result.text and 'event: result_ready' not in result.text


def test_text_saved_result_is_not_exposed_in_notification(runtime):
    client, put, _, _ = runtime
    put(kind='text', status='succeeded', content='confidential result')
    result = client.get('/api/chat-requests/original/events')
    assert 'event: result_ready' in result.text and 'confidential' not in result.text


def test_policy_reduction_during_stream_never_releases_ready_result(runtime, monkeypatch):
    client, put, identity, _ = runtime
    put(status='running', data=[])
    calls = 0
    def authenticate(*a, **k):
        nonlocal calls
        calls += 1
        if calls > 1:
            put(status='success', data=[{'url': 'saved', 'b64_json': 'YQ=='}])
            identity['policy'] = make_policy(['codex'], revision=2).to_record()
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', authenticate)
    result = client.get('/api/image-tasks/original/events')
    assert 'event: access_lost' in result.text and 'event: result_ready' not in result.text


@pytest.mark.parametrize('extra', [
    {'upstream_unfinished': True},
    {'upstream_unfinished': False, 'result_file_ids': ['original-file'], '_attempt_finished_at': 1},
    {'upstream_unfinished': False, 'result_file_ids': ['original-file'], '_attempt_finished_at': 1, 'error_code': 'RESULT_UNRECOVERABLE'},
    {'upstream_unfinished': False, '_pending_image_result_ids': {'file_ids': ['pending-file'], 'sediment_ids': []}},
])
def test_original_recovery_error_keeps_waiting_until_result_is_saved(runtime, monkeypatch, extra):
    client, put, identity, _ = runtime
    put(**{'status': 'error', 'error_code': 'CONVERSATION_OUTCOME_UNKNOWN', 'conversation_id': 'conversation',
           'request_message_id': 'message', 'next_poll_at': 9999999999, **extra})
    calls = 0
    def authenticate(*a, **k):
        nonlocal calls
        calls += 1
        if calls == 2:
            put(status='success', data=[{'url': 'private-result', 'b64_json': 'YQ=='}])
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', authenticate)
    response = client.get('/api/image-tasks/original/events')
    assert 'event: needs_attention' not in response.text
    assert '"recovering_original":true' in response.text
    assert 'event: result_ready' in response.text
    assert 'private-result' not in response.text and 'original-file' not in response.text


@pytest.mark.parametrize('extra', [
    {'_recovery_paused': True}, {'_recovery_suppressed': True},
    {'_attempt_finished_at': 1}, {'request_message_id': ''},
    {'error_code': 'RESULT_UNRECOVERABLE'},
])
def test_stopped_or_ineligible_original_recovery_still_needs_attention(runtime, extra):
    client, put, _, _ = runtime
    fields = {'status': 'error', 'error_code': 'CONVERSATION_OUTCOME_UNKNOWN',
              'conversation_id': 'conversation', 'request_message_id': 'message',
              'upstream_unfinished': True, **extra}
    put(**fields)
    response = client.get('/api/image-tasks/original/events')
    assert 'event: needs_attention' in response.text
    assert 'event: result_ready' not in response.text


@pytest.mark.parametrize("kind,status,code", [("image", "error", "IMAGE_RESOURCE_UNAVAILABLE"),
    ("text", "failed", "CONVERSATION_BINDING_UNAVAILABLE"),
    ("text", "unknown", "CONVERSATION_OUTCOME_UNKNOWN")])
def test_claimed_unsent_resource_failure_waits_for_original_requeue(runtime, monkeypatch, kind, status, code):
    client, put, identity, _ = runtime
    put(kind=kind, status=status, error_code=code,
        _submission_started=False, _executing=True, _claim_id="original-claim",
        _claim_until=9999999999)
    calls = 0
    def authenticate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            put(kind=kind, status="queued", _submission_started=False)
        elif calls == 3:
            put(kind=kind, **({"status": "success", "data": [{"url": "private", "b64_json": "YQ=="}]}
                             if kind == "image" else {"status": "succeeded", "content": "private"}))
        return identity.copy()
    monkeypatch.setattr(events, "require_identity", authenticate)
    prefix = "image-tasks" if kind == "image" else "chat-requests"
    response = client.get("/api/" + prefix + "/original/events")
    assert "event: needs_attention" not in response.text
    assert '"retrying_unsent":true' in response.text
    assert "event: result_ready" in response.text
    assert "original-claim" not in response.text and "private" not in response.text


@pytest.mark.parametrize("extra", [
    {"_submission_started": True}, {"_executing": False}, {"_claim_id": None},
    {"_claim_until": 1}, {"_recovery_paused": True}, {"_recovery_suppressed": True},
    {"_attempt_finished_at": 1}, {"_submission_started": None},
    {"error_code": "TASK_INPUT_UNAVAILABLE"},
])
def test_unsent_wait_never_hides_finished_or_paused_failure(runtime, extra):
    client, put, _, _ = runtime
    fields = {"status": "error", "error_code": "CONVERSATION_BINDING_UNAVAILABLE",
              "_submission_started": False, "_executing": True,
              "_claim_id": "claim", "_claim_until": 9999999999, **extra}
    put(**fields)
    response = client.get("/api/image-tasks/original/events")
    assert "event: needs_attention" in response.text
    assert "event: result_ready" not in response.text


def unsent_automatic_image():
    return {'status': 'error', 'error_code': 'RESULT_UNRECOVERABLE',
        '_automatic_generation_recovery': True, 'recovery_retryable': True,
        '_submission_started': False, 'upstream_submission_started': False,
        'upstream_unfinished': False, 'upstream_outcome': 'not_submitted'}


@pytest.mark.parametrize('initial', [{}, {'_executing': True, '_claim_id': 'claim', '_claim_until': 9999999999},
    {'_completion': {'state': 'checking_original', 'automatic_failure_retry': True, 'next_at': 1}}])
def test_automatic_unsent_notification_survives_all_same_id_handoff_windows(runtime, monkeypatch, initial):
    client, put, identity, _ = runtime
    client.app.state.event_service.admission = SimpleNamespace(generation_completion=object())
    original = unsent_automatic_image()
    put(**{**original, **initial})
    changes = iter([
        original,
        {**original, '_completion': {'state': 'checking_original', 'automatic_failure_retry': True, 'next_at': 1}},
        {'status': 'queued', '_completion': {'same_request_retry': True}},
        {'status': 'success', 'data': [{'url': 'private-result', 'b64_json': 'YQ=='}]},
    ])
    calls = 0
    def authenticate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1: put(**next(changes))
        return identity.copy()
    monkeypatch.setattr(events, 'require_identity', authenticate)
    result = client.get('/api/image-tasks/original/events')
    assert 'event: needs_attention' not in result.text
    assert '"retrying_unsent":true' in result.text
    assert 'event: result_ready' in result.text
    assert 'private-result' not in result.text
    payloads = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith('data: ')]
    assert all(p['result_stage'] == 'preparing' for p in payloads if p['retrying_unsent'])


@pytest.mark.parametrize('extra', [
    {'_automatic_generation_recovery': None}, {'recovery_retryable': False},
    {'_submission_started': True}, {'_submission_started': None},
    {'upstream_submission_started': True}, {'upstream_submission_started': None},
    {'upstream_outcome': 'unknown'}, {'upstream_unfinished': True},
    {'_recovery_paused': True}, {'_recovery_suppressed': True}, {'_attempt_finished_at': 1},
    {'_completion_of': 'original-parent'}, {'result_file_ids': ['private-asset']},
    {'_pending_image_result_ids': {'file_ids': ['private-asset']}},
    {'_completion': {'state': 'needs_attention'}},
    {'_completion': {'state': 'checking_original', 'automatic_failure_retry': True, 'next_at': 1, 'same_request_retry': True}},
    {'_completion': {'state': 'checking_original', 'automatic_failure_retry': False, 'next_at': 1}},
    {'_completion': {'state': 'checking_original', 'automatic_failure_retry': True}},
    {'_completion': {'state': 'checking_original', 'automatic_failure_retry': True, 'next_at': 1, 'replacement_id': 'other'}},
    {'_work_key': 'missing-work'},
])
def test_automatic_unsent_wait_does_not_hide_terminal_or_ambiguous_result(runtime, extra):
    client, put, _, _ = runtime
    client.app.state.event_service.admission = SimpleNamespace(generation_completion=object())
    put(**{**unsent_automatic_image(), **extra})
    result = client.get('/api/image-tasks/original/events')
    assert 'event: needs_attention' in result.text
    assert '"retrying_unsent":true' not in result.text
    assert 'event: result_ready' not in result.text
    assert '"result_stage":"needs_attention"' in result.text


def test_no_completion_scheduler_does_not_promise_automatic_unsent_retry(runtime):
    client, put, _, _ = runtime
    put(**unsent_automatic_image())
    result = client.get('/api/image-tasks/original/events')
    assert 'event: needs_attention' in result.text
    assert '"retrying_unsent":true' not in result.text


@pytest.mark.parametrize('state,waiting', [('active', True), ('paused', False), ('completed', False)])
def test_automatic_unsent_wait_respects_original_work_state(runtime, monkeypatch, state, waiting):
    client, put, _, store = runtime
    client.app.state.event_service.admission = SimpleNamespace(generation_completion=object())
    put(**{**unsent_automatic_image(), '_work_key': 'original-work'})
    with store.transaction() as db:
        store.set_runtime(db, 'original-work', {'state': state})
    monkeypatch.setattr(events, 'STREAM_SECONDS', 0)
    result = client.get('/api/image-tasks/original/events')
    assert ('event: needs_attention' in result.text) is not waiting
    assert ('"retrying_unsent":true' in result.text) is waiting
    assert 'event: result_ready' not in result.text


@pytest.mark.parametrize('expected', [
    ['earlier_group_request_unfinished'], ['bound_account_unavailable'],
    ['earlier_group_request_unfinished', 'bound_account_unavailable'],
])
def test_queued_text_notifies_only_safe_reasons(runtime, monkeypatch, expected):
    client, put, _, _ = runtime
    monkeypatch.setattr(events, 'STREAM_SECONDS', 0)
    reason = expected[0]
    put('text', status='queued', waiting={'reasons': ['resource_full', *reversed(expected), 'private', reason],
                                          'next_check_at': 123, 'detail': 'private'})
    response = client.get('/api/chat-requests/original/events')
    first = response.text.split('\n\n', 1)[0]
    assert first.startswith('event: state\ndata: ')
    assert json.loads(first.split('data: ', 1)[1]) == {
        'protocol': 'task-notification-v1', 'kind': 'text', 'request_id': 'original',
        'status': 'queued', 'result_ready': False, 'result_count': 0,
        'retrying_unsent': False, 'recovering_original': False, 'waiting_reasons': expected,
    }
    assert 'private' not in response.text and 'resource_full' not in response.text
    put('text', rid='hidden', owner='other', status='queued', waiting={'reasons': [reason]})
    assert client.get('/api/chat-requests/hidden/events').status_code == 404


@pytest.mark.parametrize('kind,status,reasons', [
    ('text', 'queued', ['resource_full', 'private']),
    ('text', 'queued', 'earlier_group_request_unfinished'),
    ('text', 'queued', [{'earlier_group_request_unfinished': True}]),
    ('text', 'running', ['earlier_group_request_unfinished']),
    ('text', 'succeeded', ['earlier_group_request_unfinished']),
    ('image', 'queued', ['earlier_group_request_unfinished', 'bound_account_unavailable']),
    ('text', 'running', ['bound_account_unavailable']),
])
def test_notification_omits_unrelated_or_stale_waiting_reasons(runtime, kind, status, reasons):
    client, put, identity, _ = runtime
    service = client.app.state.event_service
    put(kind, status=status)
    before = events._snapshot(kind, service, identity, 'original')
    assert 'waiting_reasons' not in before
    put(kind, status=status, waiting={'reasons': reasons}, waiting_reasons=['earlier_group_request_unfinished'])
    assert events._snapshot(kind, service, identity, 'original') == before


def test_product_delivery_only_after_commit_for_the_bound_caller(runtime):
    """The subscriber may live on another handle, never another DB or owner."""
    _, put, _, store = runtime
    from services.product_work import ensure_product_work

    other = TaskStore(store.path)
    updates = []
    put(kind="text", status="running", _source="internal:listing")
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "one", "original")
        ensure_product_work(store, db, "text", "one", "original", row,
                            {"product_ref": "item", "step_ref": "copy"})
        store.write_receipt(db, "text", "one", "original", row)
    final = {**row, "status": "succeeded", "content": "private answer"}
    def received(keys):
        with other.connect() as db:
            assert other.read_receipt(db, "text", "one", "original")["status"] == "succeeded"
        updates.append(keys)
    with other.product_changes("one", "internal:listing", received), \
            other.product_changes("two", "internal:listing", lambda _: updates.append("other owner")), \
            other.product_changes("one", "internal:content", lambda _: updates.append("other source")):
        with pytest.raises(ValueError), store.transaction() as db:
            store.write_receipt(db, "text", "one", "original", final)
            raise ValueError("rolled back")
        with store.transaction() as db:
            store.write_receipt(db, "text", "one", "original", row)
            store.write_receipt(db, "text", "one", "original", final)
            store.write_receipt(db, "text", "one", "original", final)
            assert updates == []
        assert updates == [{("text", "original")}]
    with store.transaction() as db:
        store.write_receipt(db, "text", "one", "original", final)
    assert updates == [{("text", "original")}]


def test_product_notification_never_turns_a_committed_write_into_a_retry(runtime):
    _, _, _, store = runtime
    from services.product_work import ensure_product_work
    from services.product_work import admission_control
    def lost(_):
        raise RuntimeError("subscriber was closed")
    seen = []
    with store.product_changes("one", "internal:listing", lost), \
            store.product_changes("one", "internal:listing", seen.append), store.transaction() as db:
        r = {"status": "success", "owner_id": "one", "_source": "internal:listing",
             "id": "art", "data": [{"url": "image", "b64_json": "YQ=="}], "model": "gpt-image-2"}
        parent = ensure_product_work(store, db, "image", "one", "art", r,
                                     {"product_ref": "item", "step_ref": "image"})
        assert admission_control(parent)["state"] == "active"
        store.write_receipt(db, "image", "one", "art", r)
    with store.connect() as db:
        assert store.read_receipt(db, "image", "one", "art") == r
    assert seen == [{("image", "art")}]


def _listing_turn(store, kind, rid, *, source="internal:listing", owner="one",
                  product=None, status="succeeded", org="org", step=None):
    from services.product_work import ensure_product_work
    row = {"owner_id": owner, "_source": source, "status": status,
           "model": "gpt-image-2" if kind == "image" else "gpt-5-6-thinking"}
    if kind == "image":
        row.update(id=rid, data=[{"url": "private-url", "b64_json": "YQ=="}])
    else:
        row.update(request_id=rid, content="private answer")
    with store.transaction() as db:
        if kind == "text":
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, "hash", "{}"))
        ensure_product_work(store, db, kind, owner, rid, row, {
            "product_ref": product or "product-" + rid, "step_ref": step or "direct-listing.copy:" + rid,
            "fairness": {"organization_id": org, "subject_id": "private-user", "root_workflow_id": "root"}})
        store.write_receipt(db, kind, owner, rid, row)
    return row


def test_product_stream_replays_real_ready_steps_and_wakes_without_a_timer(runtime, monkeypatch):
    import asyncio
    from contextlib import aclosing
    from api import product_works as api
    _, _, identity, store = runtime
    identity.update(role="admin")
    request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace())
    async def connected():
        return False
    request.is_disconnected = connected
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    service = SimpleNamespace(store=store)
    _listing_turn(store, "text", "copy")
    _listing_turn(store, "text", "foreign", owner="other")
    _listing_turn(store, "text", "wrong-org", org="other")
    _listing_turn(store, "text", "other-client", source="internal:content")
    _listing_turn(store, "text", "busy", status="running")
    paused = _listing_turn(store, "text", "paused")
    with store.transaction() as db:
        parent = store.runtime(db, paused["_product_work_key"])
        parent["admission_control"]["state"] = "paused"
        store.set_runtime(db, parent["key"], parent)
    async def receive():
        async with aclosing(api.product_events(request, "auth", service, "one", "internal:listing", "org")) as stream:
            assert "subscribed" in await anext(stream)
            replay = await anext(stream)
            assert "product_step" in replay and '"request_id":"copy"' in replay and "private" not in replay
            assert "caught_up" in await anext(stream)
            # No intermediate GET, application tick or database scan starts the next turn.
            wait = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            await asyncio.to_thread(_listing_turn, TaskStore(store.path), "image", "photo", status="success")
            live = await asyncio.wait_for(wait, timeout=1.5)
            assert '"request_id":"photo"' in live and '"kind":"image"' in live and "private" not in live
            identity["role"] = "user"
            _listing_turn(store, "text", "revoked")
            assert "access_lost" in await asyncio.wait_for(anext(stream), timeout=1.5)
    asyncio.run(receive())
    assert not store._local_order.product_listeners


def test_product_events_route_requires_an_internal_identity(runtime, monkeypatch):
    from api import product_works as api
    _, _, identity, store = runtime
    app = FastAPI()
    app.include_router(api.create_router())
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    monkeypatch.setattr(api, "get_product_work_service", lambda: SimpleNamespace(store=store))
    with TestClient(app) as client:
        assert client.get("/api/product-works/events?organization_id=org",
                          headers={"x-workbench-consumer": "listing"}).status_code == 403
        identity.update(role="admin")
        assert client.get("/api/product-works/events?organization_id=org").status_code == 403


def test_product_stream_correlates_external_image_task_with_exact_original_only(runtime):
    from api.product_works import _ready_turns
    _, _, identity, store = runtime
    attempt = "41d2157c-4700-4be1-8d34-e809078b6ca0"
    for index, prefix in enumerate(("direct-listing.content.image:", "other:", "direct-listing.content.image:bad:")):
        _listing_turn(store, "image", f"external-{index}", status="success", step=prefix + attempt)
    turns = _ready_turns(store, identity, "one", "internal:listing", "org",
                         [("image", f"external-{i}") for i in range(3)])
    assert [turn.get("write_attempt_id") for turn in turns] == [attempt, None, None]
    assert turns[0]["request_id"] == "external-0"


def test_product_heartbeat_ends_a_complete_frame_before_the_next_reply(runtime, monkeypatch):
    import asyncio
    from contextlib import aclosing
    from api import product_works as api
    _, _, identity, store = runtime
    identity.update(role="admin")
    async def connected():
        return False
    request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace(),
                              is_disconnected=connected)
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    async def idle(coro, timeout):
        assert timeout == 10
        coro.close()
        raise asyncio.TimeoutError()
    async def receive():
        async with aclosing(api.product_events(request, "auth", SimpleNamespace(store=store),
                                               "one", "internal:listing", "org")) as stream:
            assert "subscribed" in await anext(stream)
            assert "caught_up" in await anext(stream)
            with monkeypatch.context() as patch:
                patch.setattr(api.asyncio, "wait_for", idle)
                heartbeat = await anext(stream)
            assert heartbeat.startswith(":") and heartbeat.endswith("\n\n")
            _listing_turn(store, "text", "after-idle")
            assert "after-idle" in await asyncio.wait_for(anext(stream), timeout=1.5)
    asyncio.run(receive())


def test_ack_lost_but_committed_original_wakes_subscriber_after_verified_read(runtime):
    import sqlite3
    _, _, _, store = runtime
    after = _listing_turn(store, "text", "uncertain-commit")
    after.update(_claim_id="lease")
    with store.transaction() as db:
        store.write_receipt(db, "text", "one", "uncertain-commit", after)
    before = {**after, "status": "running", "_submission_started": True}
    ctx = SimpleNamespace(kind="text", owner="one", request_id="uncertain-commit", claim="lease")
    observed = []
    with store.product_changes("one", "internal:listing", observed.append):
        with store.final_receipt_write() as remember:
            remember(ctx, before, after, "hash")
            failure = sqlite3.OperationalError("lost commit acknowledgement")
            failure.sqlite_errorcode = sqlite3.SQLITE_IOERR_FSYNC
            raise failure
    assert observed == [frozenset({("text", "uncertain-commit")})]
    with store.connect() as db:
        assert store.read_receipt(db, "text", "one", "uncertain-commit") == after

def test_product_archive_signals_only_a_committed_complete_original_without_reserving_a_slot(runtime):
    from api.product_works import _ready_turns
    from services.product_work import ProductWorkService
    _, _, identity, store = runtime
    row = _listing_turn(store, "text", "review")
    key = row["_product_work_key"]
    service = ProductWorkService(SimpleNamespace(store=store), None)
    child = dict(key="archive:1", _product_archive_parent=key, kind="text")
    seen = []
    with store.product_changes("one", "internal:listing", seen.append):
        with store.transaction() as db:
            parent = store.runtime(db, key)
            parent.update(state="closing", results_saved=True, outcome="completed", archive_keys=["archive:1", "archive:2"])
            store.set_runtime(db, key, parent)
            store.set_runtime(db, "archive:1", {"archive": {"status": "confirmed"}})
            service.archive_confirmed(db, child)
        assert not seen
        with pytest.raises(ValueError), store.transaction() as db:
            store.set_runtime(db, "archive:2", {"archive": {"status": "confirmed"}})
            service.archive_confirmed(db, child)
            raise ValueError("rollback")
        assert not seen
        with store.transaction() as db:
            store.set_runtime(db, "archive:2", {"archive": {"status": "confirmed"}})
            service.archive_confirmed(db, child)
            assert not seen
        assert seen == [{("archive:text", "review")}]
        assert not store._local_order.turn_handoffs
        assert _ready_turns(store, identity, "one", "internal:listing", "org", seen[0]) == [
            {"kind": "text", "request_id": "review", "result_ready": True, "archived": True}]
        assert not _ready_turns(store, identity, "one", "internal:listing", "other", seen[0])
        assert not _ready_turns(store, identity, "one", "internal:listing", "org", [("text", "review")])
    # Simulate a disconnect after commit and before receipt of the event.
    from services.product_work import pending_turn_page
    replay = pending_turn_page(store, "one", "internal:listing", "org", "")
    assert [(kind, rid) for _, kind, rid in replay] == [("archive:text", "review")]
    with store.transaction() as db:
        parent = store.runtime(db, key)
        parent.update(updated_at=1)
        store.set_runtime(db, key, parent)
    assert not pending_turn_page(store, "one", "internal:listing", "org", "")

@pytest.mark.parametrize("transition", ["receipt_hold", "parent_pause", "superseded", "unrelated_owner"])
def test_product_stream_revokes_only_announced_wait_addresses(runtime, monkeypatch, transition):
    from contextlib import aclosing
    from api import product_works as api
    from services.product_work import ProductWorkService
    _, _, identity, store = runtime
    identity.update(role="admin", _trusted_source="internal:listing")
    service = ProductWorkService(SimpleNamespace(store=store), None)
    async def connected():
        return False
    request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace(),
                              query_params={"include_waiting": "true"}, is_disconnected=connected)
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    image_key = "0d6ac26c-4b5f-4c9b-beb6-dfed19920af7"
    original = _listing_turn(store, "image", "picture", step="direct-listing.content.image:" + image_key, status="queued")

    async def receive():
        async with aclosing(api.product_events(request, "auth", SimpleNamespace(store=store),
                                               "one", "internal:listing", "org")) as stream:
            assert "subscribed" in await anext(stream)
            first = await anext(stream)
            assert "product_wait" in first and '"waiting":true' in first and image_key in first
            assert "caught_up" in await anext(stream)
            if transition == "parent_pause":
                service.admission_control(identity, "product-picture", True, 0)
            elif transition == "superseded":
                _listing_turn(store, "text", "new", product="product-picture", status="queued")
            else:
                if transition == "unrelated_owner":
                    _listing_turn(store, "text", "another", status="running", org="another")
                with store.transaction() as db:
                    store.write_receipt(db, "image", "one", "picture", dict(original, _send_hold=True))
            event = await asyncio.wait_for(anext(stream), 1)
            if transition == "superseded" and '"request_id":"new"' in event:
                event = await asyncio.wait_for(anext(stream), 1)
            assert "product_wait" in event and '"waiting":false' in event
            assert image_key in event and '"request_id":"picture"' in event
            assert "private" not in event and "another" not in event
            if transition == "parent_pause":
                service.admission_control(identity, "product-picture", False, 1)
                assert '"waiting":true' in await asyncio.wait_for(anext(stream), 1)
    import asyncio
    asyncio.run(receive())


def test_product_waits_are_scoped_replayed_and_released_on_original_notifications(runtime, monkeypatch):
    import asyncio
    from contextlib import aclosing
    from api import product_works as api
    _, _, identity, store = runtime
    identity.update(role="admin")
    request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace(),
                              query_params={"include_waiting": "true"})
    async def connected():
        return False
    request.is_disconnected = connected
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    _listing_turn(store, "text", "wrong-account", status="running", owner="other")
    _listing_turn(store, "text", "wrong-tenant", status="running", org="other")
    busy = _listing_turn(store, "text", "busy", status="queued")
    async def receive():
        async with aclosing(api.product_events(request, "auth", SimpleNamespace(store=store),
                                               "one", "internal:listing", "org")) as stream:
            assert "subscribed" in await anext(stream)
            waiting = await anext(stream)
            assert "product_wait" in waiting and '"request_id":"busy"' in waiting and '"waiting":true' in waiting
            assert "private" not in waiting and "caught_up" in await anext(stream)
            more = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            key = "0d6ac26c-4b5f-4c9b-beb6-dfed19920af7"
            _listing_turn(store, "image", "picture", step="direct-listing.content.image:" + key, status="queued")
            other = await asyncio.wait_for(more, 1)
            assert "product_wait" in other and key in other and '"request_id":"picture"' in other and "private" not in other
            with store.transaction() as db:
                store.write_receipt(db, "text", "one", "busy", dict(busy, status="unknown"))
            released = await asyncio.wait_for(anext(stream), 1)
            assert "product_wait" in released and '"waiting":false' in released
            with store.transaction() as db:
                store.write_receipt(db, "text", "one", "busy", dict(busy, status="succeeded"))
            final = await asyncio.wait_for(anext(stream), 1)
            assert "product_step" in final and '"result_ready":true' in final
    asyncio.run(receive())


@pytest.mark.parametrize("duplicate", [True, False])
def test_product_stream_interleaves_reconnect_backlog_with_a_full_live_page(runtime, monkeypatch, duplicate):
    import asyncio
    from contextlib import aclosing
    from api import product_works as api
    _, _, identity, store = runtime
    identity.update(role="admin")
    request = SimpleNamespace(headers={"x-workbench-consumer": "listing"}, state=SimpleNamespace())
    async def connected():
        return False
    request.is_disconnected = connected
    monkeypatch.setattr(api, "require_identity", lambda *a, **k: identity.copy())
    _listing_turn(store, "text", "missed")
    _listing_turn(store, "text", "now", org="elsewhere")
    # Keep only the old tail in the replay page. A fresh large burst arrives
    # after subscribing, but before scanning durable rows.
    async def receive():
        async with aclosing(api.product_events(request, "auth", SimpleNamespace(store=store),
                                               "one", "internal:listing", "org")) as stream:
            assert "subscribed" in await anext(stream)
            wake, = store._local_order.product_listeners[("one", "internal:listing")].values()
            keys = [("text", f"unrelated-{i}") for i in range(512)]
            keys[0] = ("text", "now")
            wake(keys)
            if duplicate:
                wake([keys[0]])
            await asyncio.sleep(0)
            assert '"request_id":"missed"' in await asyncio.wait_for(anext(stream), 2)
            assert len(batches) == 2 and batches[0] == keys[:32]
    batches = []
    actual = api._ready_turns
    def record(*args, **kwargs):
        batches.append(list(args[-1]))
        return actual(*args, **kwargs)
    monkeypatch.setattr(api, "_ready_turns", record)
    asyncio.run(receive())
