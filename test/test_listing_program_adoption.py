from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

import pytest

from services import listing_program as p, listing_program_adoption as adoption
from services.work_lifecycle import WorkLifecycleError
from test.test_listing_program import PLAN, OWNER, ORIGINAL, PRODUCT, rules
from test.test_product_work_admission import runtime, receipt, update_receipt


def setup_original(rt, plan=PLAN, engine=rules, *, unclaimed=False):
    step = engine('next', {'receipts': []})['step']
    media = plan['media'][0]
    body = {'client_request_id': ORIGINAL, 'client_conversation_id': plan['client_conversation_id'],
            'model': plan['text_model'], 'thinking_effort': 'standard',
            'product_work': {'product_ref': PRODUCT, 'step_ref': plan['procurement_turns'][0]['step_ref'],
                             'fairness': plan['fairness']},
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': step['prompt']},
                {'type': 'text', 'text': media['sourceImageRef']},
                {'type': 'image_url', 'image_url': {'url': media['data']}}]}]}
    rt[4].submit(OWNER, body, source='internal:listing')
    if unclaimed:
        return body
    with rt[2].transaction() as db:
        row = rt[2].read_receipt(db, 'text', OWNER, ORIGINAL)
        parent = rt[2].runtime(db, row['_product_work_key'])
        parent.update(state='active', slot_held=True)
        rt[2].set_runtime(db, parent['key'], parent)
    return body


def test_unclaimed_original_keeps_its_queue_position_without_claiming_a_slot(runtime):
    setup_original(runtime, unclaimed=True)
    row = receipt(runtime, 'text', OWNER, ORIGINAL)
    with runtime[2].connect() as db:
        before = runtime[2].runtime(db, row['_product_work_key'])
    assert before['state'] == 'queued' and before['slot_held'] is False
    adopted = adoption.adopt(runtime[2], OWNER, PLAN, rules)
    assert adopted['steps'][0]['request_id'] == ORIGINAL
    with runtime[2].connect() as db:
        after = runtime[2].runtime(db, row['_product_work_key'])
    assert after == {**before, '_listing_program': PLAN['program_id']}
    assert runtime[3].claim_next().request_id == ORIGINAL


def test_single_original_source_facts_is_adopted(runtime):
    plan = deepcopy(PLAN)
    plan['procurement_turns'] = [{**plan['procurement_turns'][0], 'step_id': 'source-facts',
        'step_ref': plan['procurement_turns'][1]['step_ref']}]
    def single_rules(name, body):
        result = rules(name, body)
        if not body['receipts']:
            result['step']['stepId'] = 'source-facts'
        return result
    setup_original(runtime, plan, single_rules)
    result = adoption.adopt(runtime[2], OWNER, plan, single_rules)
    assert result['steps'][0]['step_id'] == 'source-facts'
    assert runtime[3].claim_next().request_id == ORIGINAL


def test_adopt_keeps_original_and_can_continue_from_its_saved_answer(runtime):
    from test.test_original_procurement_intake import series_answer
    setup_original(runtime)
    before = receipt(runtime, 'text', OWNER, ORIGINAL)
    adopted = adoption.adopt(runtime[2], OWNER, PLAN, rules)
    assert adopted['adopted_first'] is True
    assert adopted['state'] == 'waiting' and adopted['steps'][0]['request_id'] == ORIGINAL
    assert adoption.adopt(runtime[2], OWNER, PLAN, rules) == adopted
    after = receipt(runtime, 'text', OWNER, ORIGINAL)
    assert {k: v for k, v in after.items() if k != '_listing_program'} == before
    claim = runtime[3].claim_next()
    assert claim and claim.request_id == ORIGINAL
    series_answer(runtime, claim)
    assert p.read(runtime[2], OWNER, PRODUCT)['state'] == 'ready'
    assert p.advance_one(runtime[4], runtime[5], p._name(OWNER, PRODUCT), rules)
    next_claim = runtime[3].claim_next()
    assert next_claim and next_claim.request_id == PLAN['procurement_turns'][1]['request_id']


@pytest.mark.parametrize('field,value', [('_claim_id', 'lease'), ('_claim_until', 1),
    ('_claim_until', False), ('_claim_until', '0'), ('_claim_until', -1), ('_recovery_claim_until', 0),
    ('_submission_started', True), ('send_count', 1), ('_upstream_call_count', 1), ('_executing', True), ('_turn_reserved', True)])
def test_original_send_or_lease_is_distinct_refusal(runtime, field, value):
    setup_original(runtime)
    update_receipt(runtime, 'text', OWNER, ORIGINAL, **{field: value})
    with pytest.raises(WorkLifecycleError) as error:
        adoption.adopt(runtime[2], OWNER, PLAN, rules)
    assert error.value.code == 'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT'
    with pytest.raises(WorkLifecycleError):
        p.read(runtime[2], OWNER, PRODUCT)


def test_changed_input_and_pause_fail_closed(runtime):
    setup_original(runtime)
    changed = deepcopy(PLAN)
    changed['text_model'] = 'other-model'
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(runtime[2], OWNER, changed, rules)
    with runtime[2].transaction() as db:
        old = runtime[2].read_receipt(db, 'text', OWNER, ORIGINAL)
        parent = runtime[2].runtime(db, old['_product_work_key'])
        parent['admission_control'] = {'state': 'paused', 'version': 1, 'slot_held': False}
        runtime[2].set_runtime(db, parent['key'], parent)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(runtime[2], OWNER, PLAN, rules)


def test_concurrent_same_plan_and_lost_reply_read_original(runtime):
    setup_original(runtime)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: adoption.adopt(runtime[2], OWNER, PLAN, rules), range(2)))
    assert results[0] == results[1] == p.read(runtime[2], OWNER, PRODUCT)
    claim = runtime[3].claim_next()
    assert claim.request_id == ORIGINAL
    # A lost adoption reply is only a read once its transaction committed;
    # it must not test the now-claimed original or register another request.
    assert adoption.adopt(runtime[2], OWNER, PLAN, rules)['steps'][0]['request_id'] == ORIGINAL
    changed = deepcopy(PLAN)
    changed['input']['content']['runId'] = '00000000-0000-0000-0000-000000000000'
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(runtime[2], OWNER, changed, rules)
    with runtime[2].connect() as db:
        assert db.execute('SELECT count(*) FROM requests WHERE id=?', (ORIGINAL,)).fetchone()[0] == 1


def test_first_round_must_be_recomputed_not_invented(runtime):
    setup_original(runtime)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(runtime[2], OWNER, PLAN, lambda *_: {'state': 'market_required'})
    with pytest.raises(WorkLifecycleError):
        p.read(runtime[2], OWNER, PRODUCT)


def test_claim_between_calculation_and_commit_refuses_without_modifying_original(runtime):
    setup_original(runtime)
    def racing_rules(name, body):
        result = rules(name, body)
        claim = runtime[3].claim_next()
        assert claim and claim.request_id == ORIGINAL
        return result
    with pytest.raises(WorkLifecycleError) as error:
        adoption.adopt(runtime[2], OWNER, PLAN, racing_rules)
    assert error.value.code == 'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT'
    assert '_listing_program' not in receipt(runtime, 'text', OWNER, ORIGINAL)
    with pytest.raises(WorkLifecycleError):
        p.read(runtime[2], OWNER, PRODUCT)


def _listing_client(runtime, monkeypatch):
    from fastapi import APIRouter, FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from api import listing_programs
    monkeypatch.setattr(listing_programs, 'require_image_policy', lambda identity, model: None)
    service = SimpleNamespace(store=runtime[2], admission=SimpleNamespace(
        listing_executor=SimpleNamespace(rules=rules)))
    def authenticate(request, authorization):
        if authorization != 'internal':
            raise HTTPException(401)
        return {'id': OWNER}, None
    router = APIRouter()
    listing_programs.install_listing_routes(router, service, authenticate)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _media_lines(plan):
    import json
    header = deepcopy(plan)
    rows = []
    for image in header["media"]:
        prefix, data = image["data"].split(",", 1)
        image["data"] = prefix + ","
        rows.append(data)
    return [json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
            for record in [header, *rows]]


def test_product_media_lines_require_every_original_before_one_atomic_prepare(runtime, monkeypatch):
    import base64
    import hashlib
    import json
    from api import listing_programs as api

    store = runtime[2]
    variant = b"second image"
    plan = deepcopy(PLAN)
    one, = plan["media"]
    plan["input"]["label"] = "资料\n🟡"
    plan["media"] += [{**one, "sourceImageRef": "another-ref"},
                      {"sourceImageRef": "supplier:two", "url": "https://example.invalid/two",
                       "sha256": hashlib.sha256(variant).hexdigest(),
                       "data": "data:image/jpeg;base64," + base64.b64encode(variant).decode()}]
    header, first, same, other = _media_lines(plan)
    raw = header + first + same + other
    endpoint = "/api/product-programs/prepare"
    headers = {"authorization": "internal", "content-type": "application/x-ndjson"}
    with _listing_client(runtime, monkeypatch) as client:
        assert client.post(endpoint, content=raw, headers={"content-type": headers["content-type"]}).status_code == 401
        monkeypatch.setattr(api, "_JSON_LIMIT", len(header) - 1)
        monkeypatch.setattr(api, "_STREAM_LIMIT", len(raw))
        assert client.post(endpoint, json=plan, headers={"authorization": "internal"}).status_code == 413
        for bad in [header, raw[:-1], header + first + other, header + b'1\n', b'null\n', b'[]\n',
                    header + b'\n', header + b'""\n']:
            assert client.post(endpoint, content=bad, headers=headers).status_code == 400
        for bad in [header + other + same + first, header + first + other + same,
                    header + b'"wrong image"\n' + same + other]:
            assert client.post(endpoint, content=bad, headers=headers).status_code == 409
        assert client.post(endpoint, content=raw + first, headers=headers).status_code == 413
        with monkeypatch.context() as patch:
            patch.setattr(api, "_STREAM_LIMIT", len(raw) + len(first))
            assert client.post(endpoint, content=raw + first, headers=headers).status_code == 400
            patch.setattr(api, "_IMAGE_LINE_LIMIT", len(first) - 2)
            assert client.post(endpoint, content=raw, headers=headers).status_code == 413
        assert client.get("/api/product-programs/" + PRODUCT, headers=headers).status_code == 404
        assert not p.ready_keys(store)
        result = client.post(endpoint, content=raw, headers=headers)
        assert result.status_code == 200 and result.json()["state"] == "prepared"
        assert not p.ready_keys(store)
        assert client.post(endpoint, content=raw, headers=headers).json() == result.json()
        monkeypatch.setattr(api, "_JSON_LIMIT", len(raw) * 2)
        assert client.post(endpoint, json=plan, headers={"authorization": "internal"}).json() == result.json()
        with store.connect() as db:
            saved = store.runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT))
        assert (store.input_dir / saved["input"]).read_bytes().isascii()
        assert store.load_input(saved["input"]) == plan
        assert saved["digest"] == hashlib.sha256(json.dumps(
            plan, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_product_media_lines_survive_arbitrary_transport_boundaries_and_adopt_once(runtime, monkeypatch):
    import asyncio
    from api import listing_programs as api
    setup_original(runtime)
    lines = _media_lines(PLAN)
    packed = b"".join(lines)

    class Fragments:
        async def stream(self):
            for byte in packed:
                yield bytes([byte])
            yield b""

    assert asyncio.run(api._media_envelope(Fragments())) == PLAN
    headers = {"authorization": "internal", "content-type": "application/x-ndjson; charset=utf-8"}
    with _listing_client(runtime, monkeypatch) as client:
        endpoint = "/api/product-programs/adopt"
        response = client.post(endpoint, content=packed, headers=headers)
        assert response.status_code == 200 and response.json()["state"] == "waiting"
        assert client.post(endpoint, content=packed, headers=headers).json() == response.json()
        assert client.post(endpoint, json=PLAN, headers={"authorization": "internal"}).json() == response.json()
    assert runtime[3].claim_next().request_id == ORIGINAL
    assert runtime[3].claim_next() is None


def test_adopt_route_uses_same_authentication_and_status_contract(runtime, monkeypatch):
    setup_original(runtime)
    with _listing_client(runtime, monkeypatch) as client:
        assert client.post('/api/product-programs/adopt', json=PLAN).status_code == 401
        result = client.post('/api/product-programs/adopt', json=PLAN, headers={'authorization': 'internal'})
        assert result.status_code == 200 and result.json()['state'] == 'waiting'
        assert result.headers['cache-control'] == 'private, no-store'
        assert client.get('/api/product-programs/' + PRODUCT, headers={'authorization': 'internal'}).json() == result.json()


def test_adoption_matches_only_original_http_defaults_and_unique_prompt_keys():
    expected = {'client_request_id': ORIGINAL, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': '{"keep":true,"part":{"one":1,"two":2}}'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QUJD'}}]}]}
    actual = {**deepcopy(expected), 'image_model': 'gpt-image-2', 'provider_binding_id': None,
              'provider_account_identity': None, 'conversation_id': None, 'parent_message_id': None}
    actual['messages'][0]['content'][0]['text'] = '{"part":{"two":2,"one":1},"keep":true}'
    assert adoption._same_initial_request(actual, expected)
    assert not adoption._same_initial_request({**actual, 'conversation_id': 'unrelated'}, expected)
    assert not adoption._same_initial_request({**actual, 'image_model': 'different'}, expected)
    assert not adoption._same_initial_request({**actual, 'retry_unsent_request_id': ORIGINAL}, expected)
    for changed in ('{"keep":true,"part":{"one":1,"two":3}}', '{"keep":1,"part":{"one":1,"two":2}}',
                    '{"keep":true,"part":{"one":1,"two":2,"two":2}}'):
        invalid = deepcopy(actual)
        invalid['messages'][0]['content'][0]['text'] = changed
        assert not adoption._same_initial_request(invalid, expected)
    actual['messages'][0]['content'][1]['image_url']['url'] = 'data:image/png;base64,REVG'
    assert not adoption._same_initial_request(actual, expected)


def saved_prefix(rt, *, queued=False, count=1, legacy=False, extra=0):
    from test.test_listing_program import procurement_turns
    from test.test_original_procurement_intake import JOB, PRIOR, series_answer
    from uuid import uuid4
    plan = deepcopy(PLAN)
    ids = [ORIGINAL] + [str(uuid4()) for _ in range(count + extra - 1)] + [PRIOR]
    turns = plan['procurement_turns'] = procurement_turns(JOB, ids)

    def engine(name, data):
        i = len(data['receipts'])
        if i >= len(turns):
            assert i == len(turns)
            return {'state': 'market_required'}
        assert name == 'next'
        assert all(step['stepId'] == turns[j]['step_id'] and step['result'] == '{"received":true}'
                   and step['savedAt'].endswith('Z') for j, step in enumerate(data['receipts']))
        return {'state': 'next', 'step': {'stage': 'procurement', 'stepId': turns[i]['step_id'],
                'prompt': 'Frozen step ' + str(i),
                'images': [{k: v for k, v in plan['media'][0].items() if k != 'data'}]}}

    body = setup_original(rt, plan, engine, unclaimed=True)
    saved = []
    for i in range(count):
        claim = rt[3].claim_next()
        assert claim and claim.request_id == ids[i]
        cursor = series_answer(rt, claim)
        with rt[2].transaction() as db:
            row = rt[2].read_receipt(db, 'text', OWNER, ids[i])
            row['finished_at'] = 1700000010.0 + i
            if i:
                # Live execution records the cursor it submitted before saving the answer.
                row['_submission_parent_message_id'] = row['request_parent_message_id']
            if legacy:
                row.pop('_upstream_terminal')
            rt[2].write_receipt(db, 'text', OWNER, ids[i], row)
        saved.append({'provider': 'company_pool', 'requestId': ids[i], 'model': plan['text_model'],
                      'providerBindingId': cursor['provider_binding_id'],
                      'providerAccountIdentity': cursor['provider_account_identity'],
                      'clientConversationId': plan['client_conversation_id'],
                      'providerConversationId': cursor['conversation_id'],
                      'currentParentMessageId': cursor['parent_message_id']})
        if queued or i+1 < count:
            body = deepcopy(body)
            body['client_request_id'] = ids[i+1]
            body['product_work']['step_ref'] = turns[i+1]['step_ref']
            body['messages'][0]['content'][0]['text'] = 'Frozen step ' + str(i+1)
            body.update(**cursor, image_model='gpt-image-2')
            rt[4].submit(OWNER, body, source='internal:listing')
    plan['original_prefix'] = {'receipts': saved, 'queued': queued}
    return plan, engine


@pytest.mark.parametrize('queued', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('count', [1, 4])
def test_adopt_saved_prefix_continues_only_the_first_outstanding_turn(runtime, queued, legacy, count):
    from test.test_original_procurement_intake import series_answer
    store = runtime[2]
    plan, engine = saved_prefix(runtime, queued=queued, count=count, legacy=legacy, extra=1)
    turns = plan['procurement_turns']
    prior = [receipt(runtime, 'text', OWNER, t['request_id']) for t in turns[:count + int(queued)]]
    adopted = adoption.adopt(store, OWNER, plan, engine)
    assert adopted['state'] == ('waiting' if queued else 'ready')
    assert [e['saved'] for e in adopted['steps']] == [True]*count + [False]*int(queued)
    assert [e['request_id'] for e in adopted['steps']] == [row['request_id'] for row in prior]
    for row in prior:
        assert receipt(runtime, 'text', OWNER, row['request_id']) == {**row, '_listing_program': ORIGINAL}
    key = p._name(OWNER, PRODUCT)
    if not queued:
        assert p.advance_one(runtime[4], runtime[5], key, engine)
    current = runtime[3].claim_next()
    assert current and current.request_id == turns[count]['request_id']
    assert adoption.adopt(store, OWNER, plan, engine) == p.read(store, OWNER, PRODUCT)
    series_answer(runtime, current)
    assert p.advance_one(runtime[4], runtime[5], key, engine)
    final = runtime[3].claim_next()
    assert final and final.request_id == turns[-1]['request_id']
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM requests WHERE owner=?', (OWNER,)).fetchone() == (count + 2,)


@pytest.mark.parametrize('conflict', [
    'reported-id', 'reported-parent', 'reported-model', 'reported-owner', 'reported-conversation',
    'reported-binding', 'wrong-order', 'not-ack', 'duplicate', 'explicit-false', 'paused', 'incomplete-pause', 'claim',
    'missing-input', 'other-body', 'queued-missing', 'queued-extra', 'other-account', 'other-parent',
    'active-recovery', 'unknown', 'reported-count', 'false-as-number', 'other-tail', 'missing-time',
    'changed-while-reading', 'claimed-while-reading', 'prior-control', 'queued-prior-message'])
def test_ambiguous_saved_prefix_never_attaches_or_reserves_new_turns(runtime, conflict):
    from services.original_procurement import _scope_key
    plan, engine = saved_prefix(runtime, count=2, queued=True, extra=1)
    store = runtime[2]
    prefix = plan['original_prefix']
    ids = [turn['request_id'] for turn in plan['procurement_turns']]
    key = p._name(OWNER, PRODUCT)
    fields = {'reported-id': 'requestId', 'reported-parent': 'currentParentMessageId', 'reported-model': 'model',
              'reported-owner': 'providerAccountIdentity', 'reported-conversation': 'providerConversationId',
              'reported-binding': 'providerBindingId'}
    if conflict in fields:
        prefix['receipts'][0][fields[conflict]] = 'other'
    elif conflict == 'wrong-order':
        prefix['receipts'].reverse()
    elif conflict == 'reported-count':
        prefix['receipts'].append(prefix['receipts'][-1])
    elif conflict == 'false-as-number':
        prefix['queued'] = 1
    elif conflict == 'queued-missing':
        plan['procurement_turns'][2]['request_id'] = 'a0000000-0000-0000-0000-000000000000'
    elif conflict == 'queued-extra':
        prefix['queued'] = False
    elif conflict in ('paused', 'incomplete-pause', 'other-tail'):
        with store.transaction() as db:
            parent = store.runtime(db, key)
            if conflict in ('paused', 'incomplete-pause'):
                parent.update(admission_control={'state': 'paused', 'version': 1})
                if conflict == 'paused':
                    parent['admission_control']['slot_held'] = False
            else:
                parent['members'].append(dict(parent['members'][0]))
            store.set_runtime(db, key, parent)
    elif conflict not in ('changed-while-reading', 'claimed-while-reading'):
        i, change = {
            'not-ack': (0, {'content': 'done'}),
            'duplicate': (0, {'content': '{"received":false,"received":true}'}),
            'explicit-false': (0, {'_upstream_terminal': False}),
            'claim': (0, {'_executing': True}),
            'other-body': (0, {'_input_ref': receipt(runtime, 'text', OWNER, ids[1])['_input_ref']}),
            'missing-input': (0, {'_input_ref': None}),
            'other-account': (1, {'provider_account_identity': 'unexpected'}),
            'other-parent': (1, {'_submission_parent_message_id': 'wrong'}),
            'active-recovery': (1, {'_recovery_claim_id': 'getting-result'}),
            'unknown': (1, {'status': 'unknown'}),
            'missing-time': (0, {'finished_at': None}),
            'prior-control': (0, {'_recovery_paused': True}),
            'queued-prior-message': (2, {'parent_message_id': 'changed'}),
        }[conflict]
        update_receipt(runtime, 'text', OWNER, ids[i], **change)

    def compete(name, body):
        if not body['receipts']:
            if conflict == 'changed-while-reading':
                update_receipt(runtime, 'text', OWNER, ids[0], content='changed')
            if conflict == 'claimed-while-reading':
                assert runtime[3].claim_next().request_id == ids[2]
        return engine(name, body)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, plan, compete)
    with store.connect() as db:
        assert store.runtime(db, p._PROGRAM + key) is None
        assert store.runtime(db, _scope_key(ids[-1])) is None
        assert not store.runtime(db, key).get('_listing_program')
        for rid in ids[:-1]:
            assert not store.read_receipt(db, 'text', OWNER, rid).get('_listing_program')


def test_simultaneous_prefix_attachment_reserves_only_one_continuation(runtime):
    plan, engine = saved_prefix(runtime, count=2, legacy=True)
    store = runtime[2]
    key = p._name(OWNER, PRODUCT)
    with ThreadPoolExecutor(2) as threads:
        results = list(threads.map(lambda _: adoption.adopt(store, OWNER, plan, engine), range(2)))
    assert results[0] == results[1] == p.read(store, OWNER, PRODUCT)
    assert p.advance_one(runtime[4], runtime[5], key, engine)
    assert not p.advance_one(runtime[4], runtime[5], key, engine)
    assert runtime[3].claim_next().request_id == plan['procurement_turns'][-1]['request_id']
    changed = deepcopy(plan)
    changed['original_prefix']['queued'] = True
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, changed, engine)
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM requests WHERE owner=?', (OWNER,)).fetchone() == (3,)


def test_legacy_ack_only_applies_to_that_saved_reply(runtime):
    plan, engine = saved_prefix(runtime, legacy=True, queued=True)
    store = runtime[2]
    adoption.adopt(store, OWNER, plan, engine)
    with store.connect() as db:
        key = p._name(OWNER, PRODUCT)
        state = store.runtime(db, p._PROGRAM + key)
        prior, = p._verify_chain(store, db, key, {**state, 'turns': state['turns'][:-1]})
        assert '_upstream_terminal' not in prior
        tail = state['turns'][-1]
        altered = {**prior, '_product_work': {**prior['_product_work'], 'step_ref': tail['step_ref']}}
        assert not p._finished(altered, 'text', key, state, tail)
        assert not p._finished({**prior, '_upstream_terminal': False}, 'text', key, state, state['turns'][0])
        assert not p._finished({**prior, 'content': 'changed'}, 'text', key, state, state['turns'][0])

@pytest.mark.parametrize('queued', [True, False])
@pytest.mark.parametrize('resumed', [True, False])
def test_saved_legacy_product_must_actually_claim_before_owning_a_place(runtime, queued, resumed):
    plan, engine = saved_prefix(runtime, queued=queued)
    store = runtime[2]
    key = p._name(OWNER, PRODUCT)
    with store.transaction() as db:
        parent = store.runtime(db, key)
        parent['admission_control'] = {'state': 'active', 'version': 2 if resumed else 0, 'slot_held': not resumed}
        store.set_runtime(db, key, parent)
    adoption.adopt(store, OWNER, plan, engine)
    with store.connect() as db:
        assert p.continuation_places(store, db, None, set()) == {}
    if not queued:
        assert p.advance_one(runtime[4], runtime[5], key, engine)
    rid = plan['procurement_turns'][-1]['request_id']
    with store.connect() as db:
        current = store.read_receipt(db, 'text', OWNER, rid)
        assert not p.owns_program_place(store, db, None, 'text', OWNER, rid, current)
    assert runtime[3].claim_next().request_id == rid
    with store.connect() as db:
        current = store.read_receipt(db, 'text', OWNER, rid)
        assert p.owns_program_place(store, db, None, 'text', OWNER, rid, current)


@pytest.mark.parametrize('conflict', ['cycle', 'client_conversation_id', 'provider_binding_id', 'provider_account_identity'])
def test_prior_cursor_must_be_unique_and_belong_to_the_current_session(runtime, conflict):
    plan, engine = saved_prefix(runtime, count=3)
    store = runtime[2]
    key = p._name(OWNER, PRODUCT)
    saved = plan['original_prefix']['receipts']
    if conflict == 'cycle':
        old = saved[0]['currentParentMessageId']
        saved[2]['currentParentMessageId'] = old
        update_receipt(runtime, 'text', OWNER, saved[2]['requestId'], parent_message_id=old)
    else:
        with store.transaction() as db:
            parent = store.runtime(db, key)
            row = store.read_receipt(db, 'text', OWNER, ORIGINAL)
            parent['active_session'] = {k: row[k] for k in ('provider_binding_id', 'provider_account_identity', 'client_conversation_id')}
            parent['active_session'][conflict] = 'other'
            store.set_runtime(db, key, parent)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, plan, engine)
    with store.connect() as db:
        assert not store.runtime(db, key).get('_listing_program')
        assert not store.runtime(db, p._PROGRAM + key)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("state", ["consumed", "wrong-id", "ambiguous-owner", "pending", "extra-fields"])
def test_only_an_exact_consumed_receipt_can_continue_a_reviewed_prefix(runtime, position, state):
    from services.original_procurement import _scope_key
    plan, engine = saved_prefix(runtime, count=1, queued=True)
    store = runtime[2]
    rid = plan["procurement_turns"][position]["request_id"]
    status = dict(state="consumed", request_id=rid)
    if state == "pending":
        status["state"] = "reviewed"
    if state == "wrong-id":
        status["request_id"] = "other"
    if state == "extra-fields":
        status["ticket"] = "0" * 64
    with store.transaction() as db:
        store.set_runtime(db, _scope_key(rid), status)
        if state == "ambiguous-owner":
            db.execute("INSERT INTO requests SELECT 'other', id, request_hash, receipt FROM requests WHERE owner=? AND id=?",
                       (OWNER, rid))
    before = receipt(runtime, "text", OWNER, rid)
    if state == "consumed":
        result = adoption.adopt(store, OWNER, plan, engine)
        assert result["adopted_first"] and result["steps"][position]["request_id"] == rid
        assert receipt(runtime, "text", OWNER, rid) == {**before, "_listing_program": ORIGINAL}
    else:
        with pytest.raises(WorkLifecycleError):
            adoption.adopt(store, OWNER, plan, engine)
        assert receipt(runtime, "text", OWNER, rid) == before
    with store.connect() as db:
        assert store.runtime(db, _scope_key(rid)) == status


def activated_group(rt, count, monkeypatch):
    import tempfile
    from services import listing_sequence as seq
    from test.test_listing_program import MEDIA, procurement_turns
    from test.test_original_procurement_intake import JOB, SOURCE, series_answer, three_turns
    folder = rt[2].path.parent
    monkeypatch.setattr(tempfile, "tempdir", str(folder.parent))
    turns = three_turns()
    plan = deepcopy(PLAN)
    plan["media"] = []
    ids = [t["client_request_id"] for t in turns]
    steps = plan["procurement_turns"] = procurement_turns(JOB, ids)
    for i, turn in enumerate(turns):
        media = dict(PLAN["media"][0], sourceImageRef="source:" + str(i + 1), url=MEDIA["url"] + str(i))
        plan["media"].append(media)
        turn["messages"][0]["content"][2]["image_url"]["url"] = media["data"]
    prepared = seq.prepare(rt[4], OWNER, turns, SOURCE)
    seq.activate(rt[4], OWNER, prepared, SOURCE)
    plan["original_series_activation"] = prepared["activation_id"]
    prefix = []
    for i in range(count):
        claim = rt[3].claim_next()
        assert claim.request_id == ids[i]
        cursor = series_answer(rt, claim)
        with rt[2].transaction() as db:
            row = rt[2].read_receipt(db, "text", OWNER, ids[i])
            row["finished_at"] = 1700000010.0 + i
            row.update(_claim_id=None, _claim_until=0)
            if i:
                row["_submission_parent_message_id"] = row["request_parent_message_id"]
            rt[2].write_receipt(db, "text", OWNER, ids[i], row)
        prefix.append(dict(provider="company_pool", requestId=ids[i], model=plan["text_model"],
                           providerBindingId=cursor["provider_binding_id"],
                           providerAccountIdentity=cursor["provider_account_identity"],
                           clientConversationId=plan["client_conversation_id"],
                           providerConversationId=cursor["conversation_id"],
                           currentParentMessageId=cursor["parent_message_id"]))
        seq.advance(rt[4])
        assert receipt(rt, "text", OWNER, ids[i + 1])["status"] == "queued"
    if prefix:
        plan["original_prefix"] = {"receipts": prefix, "queued": True}

    def engine(name, body):
        assert name == "next"
        i = len(body["receipts"])
        if i == len(turns):
            return {"state": "next", "step": {"stepId": "gallery", "stage": "gallery",
                    "prompt": "Choose gallery", "images": [MEDIA | {"sourceImageRef": "source:1", "url": MEDIA["url"]+"0"}]}}
        step = steps[i]
        return {"state": "next", "step": {
            "stepId": step["step_id"], "stage": "procurement", "prompt": turns[i]["messages"][0]["content"][0]["text"],
            "images": [{k: v for k, v in plan["media"][i].items() if k != "data"}]}}
    return plan, engine, ids, prepared


def answered_original(rt, mode, monkeypatch):
    from test.test_original_procurement_intake import series_answer
    if mode == "activated":
        plan, engine, ids, _ = activated_group(rt, 2, monkeypatch)
    elif mode == "legacy":
        plan, original_engine = saved_prefix(rt, count=1, queued=True, legacy=True)
        ids = [t["request_id"] for t in plan["procurement_turns"]]

        def engine(name, body):
            if len(body["receipts"]) < len(ids):
                return original_engine(name, body)
            assert [r["result"] for r in body["receipts"]] == ['{"received":true}', '{"ok":true}']
            return {"state": "next", "step": {"stepId": "gallery", "stage": "gallery",
                    "prompt": "Choose gallery", "images": [{k: v for k, v in plan["media"][0].items() if k != "data"}]}}
    else:
        plan = deepcopy(PLAN)
        plan["procurement_turns"] = [dict(plan["procurement_turns"][1], request_id=ORIGINAL)]
        ids = [ORIGINAL]

        def engine(name, body):
            if body["receipts"]:
                assert len(body["receipts"]) == 1 and body["receipts"][0]["result"] == '{"ok":true}'
                return {"state": "next", "step": {"stepId": "gallery", "stage": "gallery",
                        "prompt": "Choose gallery", "images": [{k: v for k, v in plan["media"][0].items() if k != "data"}]}}
            result = rules(name, body)
            result["step"]["stepId"] = "source-facts"
            return result
        setup_original(rt, plan, engine)
    claim = rt[3].claim_next()
    assert claim and claim.request_id == ids[-1]
    cursor = series_answer(rt, claim, '{"ok":true}')
    with rt[2].transaction() as db:
        row = rt[2].read_receipt(db, "text", OWNER, claim.request_id)
        row.update(finished_at=1700000110., _claim_id=None, _claim_until=0)
        if len(ids) > 1:
            row["_submission_parent_message_id"] = row["request_parent_message_id"]
        rt[2].write_receipt(db, "text", OWNER, claim.request_id, row)
    prefix = plan.setdefault("original_prefix", {"receipts": []})
    prefix["queued"] = False
    prefix["receipts"].append(dict(provider="company_pool", requestId=ids[-1], model=plan["text_model"],
         providerBindingId=cursor["provider_binding_id"], providerAccountIdentity=cursor["provider_account_identity"],
         clientConversationId=plan["client_conversation_id"], providerConversationId=cursor["conversation_id"],
         currentParentMessageId=cursor["parent_message_id"]))
    return plan, engine, ids


@pytest.mark.parametrize("mode", ["single", "legacy", "activated"])
@pytest.mark.parametrize("original_read", [False, True])
def test_saved_final_procurement_moves_to_gallery_without_rebuying_answers(runtime, mode, monkeypatch, original_read):
    plan, engine, ids = answered_original(runtime, mode, monkeypatch)
    store = runtime[2]
    if original_read:
        with store.transaction() as db:
            saved = store.read_receipt(db, "text", OWNER, ids[-1])
            saved.pop("_upstream_terminal")
            saved["binding_status"] = "bound"
            saved["_turn_end_evidence"] = dict(conversation_id=saved["conversation_id"],
                request_message_id=saved["request_message_id"], final_message_id=saved["parent_message_id"],
                observed_at=saved["finished_at"])
            store.write_receipt(db, "text", OWNER, ids[-1], saved)
    if mode == "activated":
        # A terminal original can retain its old claim ID for attribution
        # after the executor and its reservation have both been released.
        update_receipt(runtime, "text", OWNER, ids[-1], _claim_id="retired", _claim_until=500)
    originals = [receipt(runtime, "text", OWNER, rid) for rid in ids]
    view = adoption.adopt(store, OWNER, plan, engine)
    assert view["state"] == "ready" and view["adopted_first"] is True
    assert [e["request_id"] for e in view["steps"] if e["saved"]] == ids
    assert adoption.adopt(store, OWNER, plan, engine) == view
    for before in originals:
        assert receipt(runtime, "text", OWNER, before["request_id"]) == {**before, "_listing_program": ORIGINAL}
    key, = p.ready_keys(store)
    assert p.advance_one(runtime[4], runtime[5], key, engine)
    next_turn = runtime[3].claim_next()
    assert next_turn and next_turn.request_id not in ids
    job = receipt(runtime, "text", OWNER, next_turn.request_id)
    assert job["_product_work"]["step_ref"] == "gallery"
    assert job["request_parent_message_id"] == originals[-1]["parent_message_id"]
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests WHERE owner=?", (OWNER,)).fetchone() == (len(ids) + 1,)


@pytest.mark.parametrize("conflict", ["still-queued", "terminal-missing", "terminal-false", "ack-only", "recovered",
                                       "wrong-reply", "wrong-parent", "wrong-chat", "status", "active-claim", "raced"])
def test_saved_final_procurement_requires_the_current_proven_answer(runtime, conflict, monkeypatch):
    plan, engine, ids = answered_original(runtime, "activated", monkeypatch)
    store = runtime[2]
    if conflict == "still-queued":
        plan["original_prefix"]["queued"] = True
    elif conflict == "wrong-reply":
        plan["original_prefix"]["receipts"][-1]["currentParentMessageId"] = "other"
    elif conflict == "raced":
        def changed(name, body):
            if not body["receipts"]:
                update_receipt(runtime, "text", OWNER, ids[-1], content='{"changed":true}')
            return original_engine(name, body)
        original_engine, engine = engine, changed
    else:
        changes = {"terminal-false": {"_upstream_terminal": False}, "ack-only": {"content": '{"received":true}'},
                   "recovered": {"_original_result_observation": {"pending": True}},
                   "wrong-parent": {"_submission_parent_message_id": "wrong"}, "wrong-chat": {"conversation_id": "elsewhere"},
                   "status": {"status": "unknown"}, "active-claim": {"_claim_id": "busy", "_claim_until": 500, "_executing": True}}
        with store.transaction() as db:
            row = store.read_receipt(db, "text", OWNER, ids[-1])
            if conflict == "terminal-missing":
                row.pop("_upstream_terminal")
            else:
                row.update(changes[conflict])
            store.write_receipt(db, "text", OWNER, ids[-1], row)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, plan, engine)
    with pytest.raises(WorkLifecycleError, match="LISTING_PROGRAM_NOT_FOUND"):
        p.read(store, OWNER, PRODUCT)
    assert not list(p.ready_keys(store))
    assert all(not receipt(runtime, "text", OWNER, rid).get("_listing_program") for rid in ids)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_activated_group_keeps_all_ids_and_advances_to_gallery_without_a_second_scheduler(runtime, count, monkeypatch):
    from services import listing_sequence as seq
    from services.original_procurement import _scope_key
    from test.test_original_procurement_intake import SOURCE, series_answer
    plan, engine, ids, ticket = activated_group(runtime, count, monkeypatch)
    store = runtime[2]
    before = receipt(runtime, "text", OWNER, ids[count])
    first = adoption.adopt(store, OWNER, plan, engine)
    assert first["state"] == "waiting" and first["adopted_first"]
    assert first == adoption.adopt(store, OWNER, plan, engine)
    assert seq.activate(runtime[4], OWNER, ticket, SOURCE)["request_id"] == ORIGINAL
    assert receipt(runtime, "text", OWNER, ids[count]) == {**before, "_listing_program": ORIGINAL}
    with store.connect() as db:
        assert store.runtime(db, _scope_key(ORIGINAL))["state"] == "activated_series"
        assert store.runtime(db, before["_product_work_key"]).get("_listing_series") is None
        for rid in ids[count+1:]:
            assert store.runtime(db, _scope_key(rid)) == p._reservation(OWNER, PRODUCT, ORIGINAL)
    for i in range(count, 3):
        claim = runtime[3].claim_next()
        assert claim and claim.request_id == ids[i]
        series_answer(runtime, claim, '{"received":true}' if i < 2 else '{"ok":true}')
        with store.connect() as db:
            assert not seq.ready_answers(db)
        key, = p.ready_keys(store)
        assert p.advance_one(runtime[4], runtime[5], key, engine)
    gallery = runtime[3].claim_next()
    assert gallery and gallery.request_id not in ids
    assert receipt(runtime, "text", OWNER, gallery.request_id)["_product_work"]["step_ref"] == "gallery"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests WHERE owner=?", (OWNER,)).fetchone() == (4,)


@pytest.mark.parametrize("count", [0, 1])
def test_activated_group_after_a_real_known_unsent_release(runtime, monkeypatch, count):
    plan, engine, ids, _ = activated_group(runtime, count, monkeypatch)
    pool, store = runtime[3], runtime[2]
    claim = pool.claim_next()
    assert claim and claim.request_id == ids[count]
    pool._reject_before_send(claim, RuntimeError("original Chat account capacity changed before send"))
    released = receipt(runtime, "text", OWNER, ids[count])
    assert released["status"] == "queued" and released["_claim_until"] == 0 and released["_claim_id"] is None
    assert released["upstream_outcome"] == "not_sent" and not released.get("_submission_started")
    assert adoption.adopt(store, OWNER, plan, engine)["adopted_first"]
    assert receipt(runtime, "text", OWNER, ids[count]) == {**released, "_listing_program": ORIGINAL}
    runtime[0].now += 5
    assert pool.claim_next().request_id == ids[count]


@pytest.mark.parametrize("conflict", [
    "no-activation", "wrong-ticket", "wrong-product", "moved-id", "wrong-media", "gone-template",
    "tampered-template", "foreign-child", "claim", "reserved", "competing-plan", "paused",
    "wrong-parent", "wrong-index", "saved-changed", "different-cursor", "pending-not-observed",
])
def test_activated_group_refuses_unproved_or_changed_turns_atomically(runtime, monkeypatch, conflict):
    from services.original_procurement import _scope_key
    from services import listing_sequence as seq
    store = runtime[2]
    plan, engine, ids, _ = activated_group(runtime, 1, monkeypatch)
    head = receipt(runtime, "text", OWNER, ids[0])
    key = head["_product_work_key"]
    if conflict == "no-activation":
        del plan["original_series_activation"]
    elif conflict == "wrong-ticket":
        plan["original_series_activation"] = "0" * 32
    elif conflict == "wrong-product":
        plan["product_ref"] += "-other"
    elif conflict == "moved-id":
        plan["procurement_turns"][2]["request_id"] = "6e23fb3d-e284-4da7-b7aa-358a6a709718"
    elif conflict == "wrong-media":
        plan["media"][2]["sourceImageRef"] = "an-unrelated-attachment"
    elif conflict in ("gone-template", "tampered-template"):
        path = store.input_dir / head["_listing_inputs"][-1]
        if conflict == "gone-template":
            path.unlink()
        else:
            path.write_text("{}")
    elif conflict == "wrong-index":
        update_receipt(runtime, "text", OWNER, ids[1], _listing_index=2)
    elif conflict == "different-cursor":
        plan["original_prefix"]["receipts"][0]["currentParentMessageId"] += "-later"
    elif conflict == "pending-not-observed":
        plan["original_prefix"]["queued"] = False
    elif conflict == "reserved":
        update_receipt(runtime, "text", OWNER, ids[1], _turn_reserved=True)

    def competing(name, data):
        if not data["receipts"]:
            if conflict == "claim":
                assert runtime[3].claim_next().request_id == ids[1]
            elif conflict == "saved-changed":
                update_receipt(runtime, "text", OWNER, ids[0], content="a different answer")
            elif conflict in ("foreign-child", "competing-plan", "paused", "wrong-parent"):
                with store.transaction() as db:
                    parent = store.runtime(db, key)
                    if conflict == "foreign-child":
                        store.set_runtime(db, _scope_key(ids[2]), seq._child("another-owner", ORIGINAL))
                    elif conflict == "competing-plan":
                        store.set_runtime(db, seq._PREFIX + key, {"first": ORIGINAL})
                    elif conflict == "paused":
                        parent.update(admission_control={"state": "paused", "version": 1, "slot_held": False})
                    else:
                        parent["_listing_series"] = ids[2]
                    store.set_runtime(db, key, parent)
        return engine(name, data)

    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, plan, competing)
    with store.connect() as db:
        assert store.runtime(db, p._PROGRAM + key) is None
        assert not store.runtime(db, key).get("_listing_program")
        assert store.runtime(db, _scope_key(ids[2])) == seq._child(
            "another-owner" if conflict == "foreign-child" else OWNER, ORIGINAL)
        assert store.runtime(db, _scope_key(ids[0]))["state"] == "activated_series"
        assert db.execute("SELECT count(*) FROM requests WHERE owner=?", (OWNER,)).fetchone() == (2,)
        for rid in ids[:2]:
            assert not store.read_receipt(db, "text", OWNER, rid).get("_listing_program")


def prepared_original(rt, monkeypatch, stages=("gallery",), *, legacy=False):
    import json
    from uuid import uuid4
    from test.test_original_procurement_intake import series_answer
    plan, _, ids = answered_original(rt, "single", monkeypatch)
    first = ids[0]
    plan["original_prefix"]["queued"] = True
    origin = receipt(rt, "text", OWNER, first)
    before = {k: origin[k] for k in p._CURSOR}
    originals = []
    info = dict(sourceRequestId=first, preparationId=str(uuid4()), contentJobId=str(uuid4()), sourceAssessment=False,
                contentPayloadHash="d" * 64, saleComposition=[{"item": "fixture", "quantity": 1}], steps=originals)
    plan["input"]["procurement"] = {"preparedContent": info}
    if legacy:
        plan.update(copy_model="gpt-5-6-thinking", copy_effort="high")
        # The actual root POST carries a freshly generated parent even when
        # the original client supplied no cursor. Subsequent turns are bound.
        root = str(uuid4())
        update_receipt(rt, "text", OWNER, first, request_parent_message_id=root, _submission_parent_message_id=root)
    names = {"gallery": "gallery.review", "attributes": "content.attributes", "copy": "content.copy"}
    for i, stage in enumerate(stages):
        rid = str(uuid4())
        ids.append(rid)
        work = {"product_ref": PRODUCT, "step_ref": "direct-listing." + names[stage] + ":" + rid,
                "fairness": plan["fairness"]}
        body = {"client_request_id": rid, "client_conversation_id": plan["client_conversation_id"],
                "model": plan["text_model"] if stage == "gallery" else plan["copy_model"],
                "thinking_effort": "standard" if stage == "gallery" else plan["copy_effort"], "product_work": work, **before,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Original " + stage}]}]}
        originals.append({"requestId": rid, "stage": stage})
        if stage == "gallery":
            media = plan["media"][0]
            originals[-1].update(images=[{k: v for k, v in media.items() if k != "data"}],
                                 primaryImageRefs=[], previewSha256=[media["sha256"]])
            body["messages"][0]["content"].extend([
                {"type": "text", "text": json.dumps({"image_ref": media["sourceImageRef"]})},
                {"type": "image_url", "image_url": {"url": media["data"]}},
            ])
        rt[4].submit(OWNER, body, source="internal:listing")
        if i + 1 == len(stages):
            break
        claim = rt[3].claim_next()
        assert claim and claim.request_id == rid
        cursor = series_answer(rt, claim, '{"confirmed":true}')
        if legacy:
            cursor["parent_message_id"] = str(uuid4())
        with rt[2].transaction() as db:
            row = rt[2].read_receipt(db, "text", OWNER, rid)
            row.update(finished_at=1700000115. + i, parent_message_id=cursor["parent_message_id"],
                       _submission_parent_message_id=before["parent_message_id"],
                       _claim_id=None, _claim_until=0)
            rt[2].write_receipt(db, "text", OWNER, rid, row)
        plan["original_prefix"]["receipts"].append(dict(plan["original_prefix"]["receipts"][0],
            requestId=rid, model=body["model"], currentParentMessageId=cursor["parent_message_id"]))
        before = cursor
    if legacy:
        with rt[2].transaction() as db:
            for rid in ids[:-1]:
                old = rt[2].read_receipt(db, "text", OWNER, rid)
                old.pop("_upstream_terminal")
                rt[2].write_receipt(db, "text", OWNER, rid, old)

    def engine(name, body):
        assert name == "next"
        pos = len(body["receipts"])
        if pos < len(ids):
            return {"state": "next", "step": {"stepId": "source-facts" if not pos else "prepared-" + str(pos),
                    "stage": "procurement" if not pos else stages[pos-1], "originalRequestId": ids[pos]}}
        return {"state": "next", "step": {"stepId": "following-original", "stage": "attributes",
                "prompt": "Continue this product", "images": []}}
    return plan, engine, ids


@pytest.mark.parametrize("stages", [("gallery",), ("gallery", "gallery"), ("gallery", "attributes"),
                                    ("gallery", "gallery", "attributes", "copy")])
@pytest.mark.parametrize("legacy", [False, True])
def test_prepared_content_keeps_its_queued_tail_and_every_previous_request(runtime, monkeypatch, stages, legacy):
    from test.test_original_procurement_intake import series_answer
    plan, engine, ids = prepared_original(runtime, monkeypatch, stages, legacy=legacy)
    store = runtime[2]
    originals = [receipt(runtime, "text", OWNER, rid) for rid in ids]
    view = adoption.adopt(store, OWNER, plan, engine)
    assert view == adoption.adopt(store, OWNER, plan, engine)
    assert view["state"] == "waiting" and [s["stage"] for s in view["steps"]] == ["procurement", *stages]
    assert [s["request_id"] for s in view["steps"]] == ids
    for old in originals:
        assert receipt(runtime, "text", OWNER, old["request_id"]) == {**old, "_listing_program": ORIGINAL}
    claim = runtime[3].claim_next()
    assert claim and claim.request_id == ids[-1]
    cursor = series_answer(runtime, claim, '{"approved":true}')
    key, = p.ready_keys(store)
    assert p.advance_one(runtime[4], runtime[5], key, engine)
    next_turn = runtime[3].claim_next()
    assert next_turn and next_turn.request_id not in ids
    assert receipt(runtime, "text", OWNER, next_turn.request_id)["request_parent_message_id"] == cursor["parent_message_id"]
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests WHERE owner=?", (OWNER,)).fetchone() == (len(ids)+1,)


@pytest.mark.parametrize("root", ["batch", "batch-two"])
@pytest.mark.parametrize("stage", ["gallery", "attributes", "copy", "image"])
@pytest.mark.parametrize("ready", [True, False])
def test_adopted_step_gets_the_free_place_before_another_first_turn(runtime, monkeypatch, root, stage, ready):
    from uuid import uuid4
    from test.test_listing_program import one_slot, procurement_turns
    from test.test_product_work_admission import finish

    clock, _, store, pool, text, images = runtime
    one_slot(runtime)
    kind = "image" if stage == "image" else "text"
    if kind == "image":
        plan, engine, pending = prepared_picture(runtime, monkeypatch)
    else:
        stages = ("gallery", "attributes", "copy")
        plan, engine, ids = prepared_original(runtime, monkeypatch, stages[:stages.index(stage) + 1])
        pending = ids[-1]
    adoption.adopt(store, OWNER, plan, engine)
    if not ready:
        update_receipt(runtime, kind, OWNER, pending, _ready_at=clock.now + 30)

    # The last claim in this root was a continuation. Charging each step
    # to the rotation again used to put every new product ahead of this one.
    fresh = deepcopy(PLAN)
    ref = "product-work-v1:" + "f" * 64
    first, second, job = (str(uuid4()) for _ in range(3))
    fresh.update(product_ref=ref, program_id=first, client_conversation_id="direct-listing-product:" + ref,
                 procurement_turns=procurement_turns(job, [first, second]))
    fresh["fairness"]["root_workflow_id"] = root
    fresh["input"]["content"].update(jobId=job, runId=second)
    prepared = p.prepare(store, OWNER, fresh)
    p.activate(store, OWNER, ref, first, prepared["activation_id"])
    key, = p.ready_keys(store)
    assert p.advance_one(text, images, key, rules)
    with store.connect() as db:
        assert not p.continuation_places(store, db, None, set())
    claim = pool.claim_next()
    assert claim and claim.request_id == (pending if ready else first)
    assert receipt(runtime, "text" if ready else kind, OWNER, first if ready else pending)["status"] == "queued"
    assert all(receipt(runtime, "text", OWNER, item["requestId"])["status"] == "succeeded"
               for item in plan["original_prefix"]["receipts"])
    claim.before_send()
    if not ready:
        update_receipt(runtime, "text", OWNER, first, content='{"received":true}', _upstream_terminal=True,
                       provider_binding_id="binding-0", provider_account_identity="account-0",
                       conversation_id="fresh-chat", parent_message_id="fresh-reply")
        finish(runtime, "text", OWNER, first)
        clock.now += 35
        key, = p.ready_keys(store)
        assert p.advance_one(text, images, key, rules)
        assert pool.claim_next().request_id == second


@pytest.mark.parametrize("conflict", ["unconfirmed", "synthetic-prepare", "missing-step", "different-order", "earlier-lease",
                                       "reused-id", "other-product", "claim", "sent", "other-owner", "input", "chat",
                                       "missing-cursor", "altered-reply", "missing-reply", "renamed-stage", "changed-model",
                                       "race", "paused", "other-source", "preview", "media-ref", "original-sha", "primary", "original-terminal-false", "repeated-output", "interrupted",
                                       "assessment-enabled", "different-root", "missing-root", "malformed-root",
                                       "ambiguous-image-ref", "generated-root-cycle"])
def test_prepared_content_requires_the_exact_contiguous_original(runtime, monkeypatch, conflict):
    plan, engine, ids = prepared_original(runtime, monkeypatch, ("gallery", "attributes", "copy"), legacy=True)
    prefix = plan["original_prefix"]
    steps = plan["input"]["procurement"]["preparedContent"]["steps"]
    store = runtime[2]
    rid = ids[-1]
    old = receipt(runtime, "text", OWNER, rid)
    key = old["_product_work_key"]
    if conflict == "synthetic-prepare":
        del plan["original_prefix"]
        with pytest.raises(WorkLifecycleError):
            p.prepare(store, OWNER, plan)
    elif conflict == "other-source":
        plan["input"]["procurement"]["preparedContent"]["sourceRequestId"] = rid
    elif conflict == "preview":
        steps[0]["previewSha256"] = ["a" * 64]
    elif conflict == "media-ref":
        steps[0]["images"][0]["sourceImageRef"] = "other"
    elif conflict == "original-sha":
        steps[0]["images"][0]["sha256"] = "c" * 64
    elif conflict == "primary":
        steps[0]["primaryImageRefs"] = [steps[0]["images"][0]["sourceImageRef"]]
    elif conflict == "unconfirmed":
        prefix["queued"] = False
    elif conflict == "missing-step":
        steps.pop(0)
        prefix["receipts"].pop(0)
    elif conflict == "different-order":
        steps[0], steps[1] = steps[1], steps[0]
    elif conflict == "earlier-lease":
        update_receipt(runtime, "text", OWNER, ids[1], _executing=True)
    elif conflict == "reused-id":
        steps[-1]["requestId"] = ids[1]
    elif conflict == "other-product":
        plan["product_ref"] = "product-work-v1:" + "5" * 64
    elif conflict == "claim":
        assert runtime[3].claim_next().request_id == rid
    elif conflict == "sent":
        update_receipt(runtime, "text", OWNER, rid, _submission_started=True)
    elif conflict == "input":
        update_receipt(runtime, "text", OWNER, rid, _input_ref=receipt(runtime, "text", OWNER, ids[-2])["_input_ref"])
    elif conflict == "chat":
        update_receipt(runtime, "text", OWNER, rid, conversation_id="different")
    elif conflict == "missing-cursor":
        del prefix["receipts"][0]["currentParentMessageId"]
    elif conflict == "altered-reply":
        prefix["receipts"][1]["currentParentMessageId"] = "different-message"
    elif conflict == "missing-reply":
        update_receipt(runtime, "text", OWNER, ids[0], content="")
    elif conflict == "renamed-stage":
        steps[1]["stage"] = "gallery"
    elif conflict == "changed-model":
        plan.update(copy_model="other-model", copy_effort="standard")
    elif conflict == "race":
        original_engine = engine
        def engine(name, data):
            if not data["receipts"]:
                assert runtime[3].claim_next().request_id == rid
            return original_engine(name, data)
    elif conflict == "paused":
        update_receipt(runtime, "text", OWNER, rid, _recovery_paused=True)
    elif conflict == "generated-root-cycle":
        root = prefix["receipts"][1]["currentParentMessageId"]
        update_receipt(runtime, "text", OWNER, ids[0], request_parent_message_id=root, _submission_parent_message_id=root)
    elif conflict == "ambiguous-image-ref":
        plan["media"].append({**plan["media"][0], "url": "https://another.invalid/side.png"})
        steps[0]["images"][0]["url"] = plan["media"][-1]["url"]
    elif conflict == "assessment-enabled":
        plan["input"]["procurement"]["preparedContent"]["sourceAssessment"] = True
    elif conflict == "different-root":
        update_receipt(runtime, "text", OWNER, ids[0], _submission_parent_message_id=ids[-1])
    elif conflict == "missing-root":
        update_receipt(runtime, "text", OWNER, ids[0], _submission_parent_message_id=None)
    elif conflict == "malformed-root":
        update_receipt(runtime, "text", OWNER, ids[0], request_parent_message_id="bad", _submission_parent_message_id="bad")
    elif conflict == "original-terminal-false":
        update_receipt(runtime, "text", OWNER, ids[0], _upstream_terminal=False)
    elif conflict == "repeated-output":
        cur = prefix["receipts"][0]["currentParentMessageId"]
        update_receipt(runtime, "text", OWNER, ids[2], parent_message_id=cur)
        prefix["receipts"][2]["currentParentMessageId"] = cur
    elif conflict == "interrupted":
        update_receipt(runtime, "text", OWNER, ids[0], upstream_unfinished=True)
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, "different" if conflict == "other-owner" else OWNER, plan, engine)
    with store.connect() as db:
        assert store.runtime(db, p._PROGRAM + key) is None
        assert not store.runtime(db, key).get("_listing_program")
        assert store.runtime(db, p._READY + key) is None
        assert db.execute("SELECT count(*) FROM requests").fetchone() == (len(ids),)
    for request in ids:
        assert not receipt(runtime, "text", OWNER, request).get("_listing_program")


def prepared_picture(rt, monkeypatch, *, legacy=False, prior_edits=0):
    from uuid import uuid4
    from test.test_listing_program import IMAGE, MEDIA
    from test.test_original_procurement_intake import series_answer
    plan, text_rules, ids = prepared_original(rt, monkeypatch, ('gallery', 'attributes', 'copy'), legacy=legacy)
    claim = rt[3].claim_next()
    assert claim and claim.request_id == ids[-1]
    before = series_answer(rt, claim, '{"title":"saved copy"}')
    with rt[2].transaction() as db:
        row = rt[2].read_receipt(db, 'text', OWNER, ids[-1])
        row.update(finished_at=1700000125., _submission_parent_message_id=row['request_parent_message_id'],
                   _claim_id=None, _claim_until=0)
        if legacy:
            row.pop('_upstream_terminal')
        rt[2].write_receipt(db, 'text', OWNER, ids[-1], row)
    plan['original_prefix']['receipts'].append(dict(plan['original_prefix']['receipts'][0],
        requestId=ids[-1],model=row['model'],currentParentMessageId=before['parent_message_id']))
    item = plan['input']['procurement']['preparedContent']
    plan['input']['content']['productId'] = '123456789'
    rid = 'direct-listing:' + item['contentJobId'] + ':123456789:' + p._hash(b'wb-1')[:32]
    prompt = '{"task":"ecommerce_main_image","title":"fixture"}'
    from test.test_product_work import unsent_preparation_failure
    initial = rid
    earlier = []
    for attempt in range(1, prior_edits + 2):
        rid = initial if attempt == 1 else initial + ':retry:' + str(attempt)
        origin = str(uuid4())
        work = dict(product_ref=PRODUCT, step_ref='direct-listing.content.image:' + origin, fairness=plan['fairness'])
        rt[5].submit_edit({'id':OWNER, 'role':'admin', '_trusted_source':'internal:listing', 'external_image_client':True},
            client_task_id=rid, prompt=prompt, model=plan['image_model'], size=plan['image_size'], quality='high',
            upstream_model=plan['image_conversation_model'], client_conversation_id=plan['client_conversation_id'],
            retain_conversation=True, product_work=work, images=[(IMAGE,'source.png','image/png')], **before)
        if attempt <= prior_edits:
            earlier.append(origin)
            update_receipt(rt, 'image', OWNER, rid, **{**unsent_preparation_failure(), '_turn_reserved': False})
    item['steps'].append(dict(stage='image', requestId=origin, taskId=rid,
        promptSha256=p._hash(prompt.encode()), images=[deepcopy(MEDIA)], watermarkProfile='none',
        **({'priorImageAttempts': earlier} if earlier else {})))

    def engine(name, body):
        if name == 'image':
            return rules(name, body)
        pos = len(body['receipts'])
        if pos < len(ids):
            return text_rules(name, body)
        if pos == len(ids):
            return {'state':'next', 'step':dict(stage='image', stepId='prepared-4', originalRequestId=rid,
                             context=dict(sourceImageRef='wb-1',poolWatermarkProfile='none'))}
        image = body['receipts'][4]
        if pos == 5:
            return {'state':'next','step':dict(stage='image_review',stepId='review',prompt='check saved image',
                context=dict(generatedAssetReference=image['asset']['reference']),images=[])}
        return {'state':'completed','material':{'content':{'images':[dict(
            imageStepId=image['stepId'],reviewStepId='review', asset=image['asset'],review=dict(title_rendered=True,
              product_matches_source=True,quantity_matches_sale_spec=True,aspect_ratio_3_4=True,
              evidence='same product and reference image', rendered_title='fixture'))]}}}
    return plan,engine,rid


@pytest.mark.parametrize('legacy,prior_edits', [(False,0),(True,0),(True,1),(True,2),(True,3)])
def test_prepared_picture_keeps_first_queued_image_and_advances_review(runtime, monkeypatch, legacy, prior_edits):
    from test.test_listing_program import image_answer
    from test.test_original_procurement_intake import series_answer
    plan,engine,rid = prepared_picture(runtime,monkeypatch,legacy=legacy,prior_edits=prior_edits)
    store = runtime[2]
    before = receipt(runtime,'image',OWNER,rid)
    base = rid.split(':retry:')[0]
    earlier = {name:receipt(runtime,'image',OWNER,name) for name in
               (base if i==1 else f'{base}:retry:{i}' for i in range(1, prior_edits+1))}
    view = adoption.adopt(store,OWNER,plan,engine)
    assert view == adoption.adopt(store,OWNER,plan,engine)
    assert view['steps'][-1] == dict(request_id=rid,kind='image',stage='image',step_id='prepared-4',saved=False)
    assert receipt(runtime,'image',OWNER,rid)=={**before,'_listing_program':ORIGINAL}
    claim = runtime[3].claim_next()
    assert claim and claim.kind=='image' and claim.request_id==rid
    image_answer(runtime,claim)
    key, = p.ready_keys(store)
    assert p.advance_one(runtime[4],runtime[5],key,engine)
    check = runtime[3].claim_next()
    assert check and check.kind=='text'
    assert receipt(runtime,'text',OWNER,check.request_id)['request_parent_message_id']=='image-reply-'+rid
    series_answer(runtime,check,'{"review":"ok"}')
    assert p.advance_one(runtime[4],runtime[5],key,engine)
    assert p.read(store,OWNER,PRODUCT)['state']=='completed'
    assert len(p.certificate(store,OWNER,PRODUCT)['steps'])==6
    assert p.asset_bytes(store,OWNER,PRODUCT,rid)==b'output'
    for name, old in earlier.items():
        assert receipt(runtime,'image',OWNER,name) == old


@pytest.mark.parametrize('changed', ['sent', 'claim', 'output', 'finished', 'cursor', 'next_claim', 'different_task',
                                     'prompt', 'source', 'request', 'product', 'profile', 'duplicate', 'new_attempt'])
def test_queued_picture_does_not_move_a_different_or_started_request(runtime, monkeypatch, changed):
    from uuid import uuid4
    plan,engine,rid = prepared_picture(runtime,monkeypatch)
    store = runtime[2]
    info = plan['input']['procurement']['preparedContent']
    item = info['steps'][-1]
    if changed == 'sent':
        update_receipt(runtime,'image',OWNER,rid,upstream_submission_started=True)
    if changed == 'claim':
        assert runtime[3].claim_next().request_id == rid
    if changed == 'output':
        update_receipt(runtime,'image',OWNER,rid,data=[{'url':'existing-output'}])
    if changed == 'finished':
        update_receipt(runtime,'image',OWNER,rid,status='success')
    if changed == 'cursor':
        update_receipt(runtime,'image',OWNER,rid,parent_message_id='other')
    if changed == 'next_claim':
        old = engine
        def engine(action,data):
            if not data['receipts']:
                assert runtime[3].claim_next().request_id == rid
            return old(action,data)
    if changed == 'different_task':
        item['taskId'] = str(uuid4())
    if changed == 'prompt':
        item['promptSha256'] = '0'*64
    if changed == 'source':
        item['images'][0]['sha256'] = '1'*64
    if changed == 'request':
        item['requestId'] = str(uuid4())
    if changed == 'product':
        plan['input']['content']['productId'] = '123456780'
    if changed == 'profile':
        item['watermarkProfile'] = 'balloon'
    if changed == 'duplicate':
        info['steps'].append(deepcopy(item))
    if changed == 'new_attempt':
        item['taskId'] += ':retry:2'
    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store,OWNER,plan,engine)
    assert not receipt(runtime,'image',OWNER,rid).get('_listing_program')
    assert not receipt(runtime,'text',OWNER,ORIGINAL).get('_listing_program')
    assert not p.ready_keys(store)


@pytest.mark.parametrize('conflict', [
    'send', 'submitted', 'pending', 'held', 'claim', 'running', 'phase', 'output', 'body',
    'step', 'cursor', 'order', 'missing', 'not_image', 'duplicate', 'swapped', 'in_rules',
])
def test_prepared_picture_preserves_earlier_edits_without_ignoring_conflicting_evidence(
        runtime, monkeypatch, conflict):
    plan, engine, rid = prepared_picture(runtime, monkeypatch, legacy=True, prior_edits=2)
    store = runtime[2]
    first = rid.split(':retry:')[0]
    steps = plan['input']['procurement']['preparedContent']['steps']
    current = steps[-1]
    before = receipt(runtime, 'image', OWNER, first)
    changes = {
        'send': {'_execution_timeline': [*before['_execution_timeline'], {'stage': 'send_call_started'}]},
        'submitted': {'upstream_submission_started': True},
        'pending': {'_pending_image_output': {'key': 'pending'}},
        'held': {'_recovery_paused': True},
        'claim': {'_claim_until': 9999999999},
        'running': {'_executing': True},
        'phase': {'last_recovery_failure': dict(before['last_recovery_failure'], phase='start_image_generation')},
        'output': {'result_file_ids': ['completed']},
        'body': {'request_hash': '1' * 64},
        'step': {'_product_work': dict(before['_product_work'], step_ref='other')},
        'cursor': {'parent_message_id': 'other'},
        'order': {'_sequence': receipt(runtime, 'image', OWNER, rid)['_sequence']},
    }
    if conflict in changes:
        update_receipt(runtime, 'image', OWNER, first, **changes[conflict])
    elif conflict == 'not_image':
        steps[0]['priorImageAttempts'] = current['priorImageAttempts']
    elif conflict == 'missing':
        current.pop('priorImageAttempts')
    elif conflict == 'duplicate':
        current['priorImageAttempts'][0] = steps[0]['requestId']
    elif conflict == 'swapped':
        current['priorImageAttempts'].reverse()

    def checking(name, body):
        if conflict == 'in_rules' and len(body.get('receipts', [])) == 3:
            update_receipt(runtime, 'image', OWNER, first, _recovery_paused=True)
        return engine(name, body)

    with pytest.raises(WorkLifecycleError):
        adoption.adopt(store, OWNER, plan, checking)
    if conflict == 'in_rules':
        assert receipt(runtime, 'image', OWNER, first)['_recovery_paused'] is True
    for name in [first, first + ':retry:2', rid]:
        assert not receipt(runtime, 'image', OWNER, name).get('_listing_program')
    assert not receipt(runtime, 'text', OWNER, ORIGINAL).get('_listing_program')
    assert not p.ready_keys(store)


@pytest.mark.parametrize("adopt", [False, True])
def test_one_private_copy_per_identical_listing_picture_survives_reopen_and_handoff(runtime, adopt):
    from services.task_store import TaskStore

    store = runtime[2]
    original = deepcopy(PLAN)
    first = original["media"][0]
    original["input"]["label"] = "同款 🎈"
    original["media"].extend([
        {**first, "sourceImageRef": "different-ref"},
        {**first, "url": "https://example.invalid/another"},
        {**first, "sourceImageRef": "different-mime", "data": first["data"].replace("png", "jpeg")},
    ])
    caller_copy = deepcopy(original)
    if adopt:
        setup_original(runtime, original, unclaimed=True)
        prior = receipt(runtime, "text", OWNER, ORIGINAL)["_input_ref"]
        old = (store.input_dir / prior).read_bytes()
        saved = adoption.adopt(store, OWNER, original, rules)
    else:
        saved = p.prepare(store, OWNER, original)

    assert original == caller_copy
    reopened = TaskStore(store.path)
    with reopened.connect() as db:
        state = reopened.runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT))
    persisted = (reopened.input_dir / state["input"]).read_bytes()
    assert persisted.isascii() and persisted.count(first["data"].encode()) == 1
    assert persisted.count(original["media"][-1]["data"].encode()) == 1
    body = reopened.load_input(state["input"])
    assert body == caller_copy and p._digest(body) == state["digest"]
    assert len(p._sources(body["media"])) == 4
    if adopt:
        assert adoption.adopt(reopened, OWNER, original, rules) == saved
        assert (store.input_dir / prior).read_bytes() == old
        assert runtime[3].claim_next().request_id == ORIGINAL
    else:
        from test.test_listing_program import next_turn
        assert p.prepare(reopened, OWNER, original) == saved
        p.activate(reopened, OWNER, PRODUCT, ORIGINAL, saved["activation_id"])
        assert next_turn(runtime).request_id == ORIGINAL


def test_compact_storage_does_not_change_distinct_media_or_interpret_incoming_indices(runtime):
    import json
    from services.task_store import _pack
    store = runtime[2]
    malformed = deepcopy(PLAN)
    malformed["media"].append({**malformed["media"][0], "data": 0, "sourceImageRef": "new"})
    with pytest.raises(WorkLifecycleError):
        p.prepare(store, OWNER, malformed)
    p.prepare(store, OWNER, PLAN)
    with store.connect() as db:
        state = store.runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT))
    path = store.input_dir / state["input"]
    assert path.read_bytes() == json.dumps(_pack(PLAN), ensure_ascii=True, separators=(",", ":")).encode()
    other = {"media": [PLAN["media"][0], PLAN["media"][0]], "notes": [0, 1, 2]}
    saved = store.save_input(other)
    assert store.load_input(saved) == other
    assert (store.input_dir / saved).read_bytes().count(other["media"][0]["data"].encode()) == 2


def test_duplicate_listing_prepare_reuses_the_existing_file_even_on_full_disk(runtime, monkeypatch):
    import errno

    store = runtime[2]
    prepared = p.prepare(store, OWNER, PLAN)
    existing = list(store.input_dir.iterdir())

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "simulated full volume")

    monkeypatch.setattr(store, "save_input", full)
    assert p.prepare(store, OWNER, deepcopy(PLAN)) == prepared
    different = deepcopy(PLAN)
    different["input"]["changed"] = True
    with pytest.raises(WorkLifecycleError):
        p.prepare(store, OWNER, different)
    p.activate(store, OWNER, PRODUCT, ORIGINAL, prepared["activation_id"])
    replay = p.prepare(store, OWNER, PLAN)
    assert replay["state"] == "ready" and "activation_id" not in replay
    assert list(store.input_dir.iterdir()) == existing


@pytest.mark.parametrize("fault", ["write", "file-sync", "directory-sync", "swapped"])
def test_failed_private_input_write_leaves_no_new_partial_copy(runtime, monkeypatch, fault):
    import errno
    import os
    import stat
    from services import task_store

    store = runtime[2]
    saved = store.save_input(PLAN)
    existing = set(store.input_dir.iterdir())
    original_fsync = os.fsync
    original_dump = task_store.json.dump

    def fail_after_part(value, out, **kwargs):
        if fault == "write":
            out.write("[")
            raise OSError(errno.ENOSPC, "partial JSON")
        return original_dump(value, out, **kwargs)

    def fail_sync(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if fault == "swapped" and not directory:
            added, = set(store.input_dir.iterdir()) - existing
            added.unlink()
            added.write_bytes(b"later file")
            raise OSError(errno.EIO, "replacement")
        if fault == ("directory-sync" if directory else "file-sync"):
            raise OSError(errno.ENOSPC, "simulated sync error")
        return original_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(task_store.json, "dump", fail_after_part)
        patch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError) as error:
            store.save_input(PLAN, listing_media=True)
        assert error.value.errno == (errno.EIO if fault == "swapped" else errno.ENOSPC)
    assert store.load_input(saved) == PLAN
    added = set(store.input_dir.iterdir()) - existing
    if fault == "swapped":
        other, = added
        assert other.read_bytes() == b"later file"
    else:
        assert not added


@pytest.mark.parametrize("adopt", [False, True])
def test_large_listing_writes_are_readable_after_restart_without_image_reencoding(runtime, monkeypatch, adopt):
    import base64
    import gzip
    import hashlib
    import random

    from services.receipt_inputs import text_request_hash
    from services.task_store import TaskStore
    from test.test_listing_program import MEDIA, next_turn

    store = runtime[2]
    plan = deepcopy(PLAN)
    first = plan["media"][0]
    data = random.Random(794).randbytes(320 * 1024)
    first.update(data="data:image/jpeg;base64," + base64.b64encode(data).decode(),
                 sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(MEDIA, "sha256", first["sha256"])
    plan["media"].append({**first, "sourceImageRef": "other-original"})
    if adopt:
        original = setup_original(runtime, plan, unclaimed=True)
        result = adoption.adopt(store, OWNER, plan, rules)
    else:
        result = p.prepare(store, OWNER, plan)
    reopened = TaskStore(store.path)
    with reopened.connect() as db:
        state = reopened.runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT))
    filename = state["input"]
    stored = (store.input_dir / filename).read_bytes()
    assert stored.startswith(b"\x1f\x8b")
    assert gzip.decompress(stored).count(first["data"].encode()) == 1
    assert len(stored) < len(first["data"]) * .85
    assert reopened.load_input(filename) == plan
    if not adopt:
        assert p.prepare(reopened, OWNER, plan) == result
        p.activate(reopened, OWNER, PRODUCT, ORIGINAL, result["activation_id"])
        assert next_turn(runtime).request_id == ORIGINAL
    else:
        assert adoption.adopt(reopened, OWNER, plan, rules) == result
    with reopened.connect() as db:
        saved = reopened.read_receipt(db, "text", OWNER, ORIGINAL)
        digest, = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (OWNER, ORIGINAL)).fetchone()
    name = saved["_input_ref"]
    assert (store.input_dir / name).read_bytes().startswith(b"\x1f\x8b")
    body = reopened.load_input(name)
    assert text_request_hash(body) == digest
    if adopt:
        assert body == original
    # Other callers keep their existing storage format even with the same inputs.
    standalone = store.save_input(body)
    assert not (store.input_dir / standalone).read_bytes().startswith(b"\x1f\x8b")


def test_large_private_json_over_the_reader_limit_stays_readable_in_the_old_format(runtime, monkeypatch):
    from services import task_store

    store = runtime[2]
    body = deepcopy(PLAN)
    body["media"][0]["data"] = "data:image/jpeg;base64," + "YQ==" * 100000
    monkeypatch.setattr(task_store, "LISTING_STREAM_LIMIT", 1000)
    name = store.save_input(body, listing_media=True)
    assert (store.input_dir / name).read_bytes().startswith(b'["dict"')
    assert store.load_input(name) == body


def _original_large_inputs(runtime, monkeypatch):
    """Create the previous plain-JSON layout through real intake and adoption."""
    import base64
    import hashlib
    import random
    from services import task_store
    from test.test_listing_program import MEDIA

    plan = deepcopy(PLAN)
    first = plan["media"][0]
    data = random.Random(796).randbytes(280 * 1024)
    first.update(data="data:image/jpeg;base64," + base64.b64encode(data).decode(),
                 sha256=hashlib.sha256(data).hexdigest())
    store = runtime[2]
    with monkeypatch.context() as plain:
        plain.setitem(MEDIA, "sha256", first["sha256"])
        plain.setattr(task_store, "_picture_chars", lambda _body: 0)
        body = setup_original(runtime, plan, unclaimed=True)
        adoption.adopt(store, OWNER, plan, rules)
    with store.connect() as db:
        state = store.runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT))
        row = store.read_receipt(db, "text", OWNER, ORIGINAL)
    return {"plan": (state["input"], plan), "text": (row["_input_ref"], body)}


def test_compact_existing_inputs_leaves_the_original_requests_and_every_byte_in_place(runtime, monkeypatch):
    import gzip
    import os
    from scripts.compact_listing_inputs import compact
    from services.task_store import TaskStore

    store = runtime[2]
    inputs = _original_large_inputs(runtime, monkeypatch)
    other = store.save_input(inputs["text"][1])
    before = {f: f.read_bytes() for f in store.input_dir.iterdir()}
    db_bytes = store.path.read_bytes()
    for kind, (name, body) in inputs.items():
        file = store.input_dir / name
        old = file.stat()
        assert before[file].startswith(b'["dict"')
        dry = compact(store.path, kind=kind, count=1)
        assert dry["eligible"] == dry["inspected"] == 1
        assert dry["possible_bytes"] > 0 and not dry["end"]
        assert file.read_bytes() == before[file]
        assert file.stat().st_ino == old.st_ino
        # A reader which opened the old file before publication must also
        # finish reading its exact original bytes.
        with file.open("rb") as reader:
            done = compact(store.path, kind=kind, count=1, apply=True)
            assert reader.read() == before[file]
        new = file.stat()
        assert done["compacted"] == 1
        assert done["file_bytes_saved"] == dry["possible_bytes"] == old.st_size - new.st_size
        assert new.st_mtime_ns == old.st_mtime_ns and new.st_mode == old.st_mode
        assert new.st_uid == old.st_uid and new.st_gid == old.st_gid and new.st_nlink == 1
        assert gzip.decompress(file.read_bytes()) == before[file]
        assert TaskStore(store.path).load_input(name) == body
        again = compact(store.path, kind=kind, apply=True)
        assert again["compressed"] == 1 and again["file_bytes_saved"] == 0
        assert file.stat().st_ino == new.st_ino
        assert compact(store.path, kind=kind, after=done["through"])["inspected"] == 0
    assert set(before) == set(store.input_dir.iterdir())
    assert (store.input_dir / other).read_bytes() == before[store.input_dir / other]
    assert store.path.read_bytes() == db_bytes
    assert os.path.isfile(store.path)


@pytest.mark.parametrize("change", ["different_receipt", "different_file", "space", "locked", "hardlink", "symlink", "bad_digest"])
def test_existing_input_compaction_never_substitutes_a_file_or_reissues_work(runtime, monkeypatch, change):
    import os
    import json
    from contextlib import nullcontext
    from scripts import compact_listing_inputs as ops

    store = runtime[2]
    name, body = _original_large_inputs(runtime, monkeypatch)["text"]
    file = store.input_dir / name
    old = file.read_bytes()
    other = store.input_dir / store.save_input(body)
    prev = ops._publish
    calls = []
    def update_row():
        with store.transaction() as db:
            if change == "bad_digest":
                db.execute("UPDATE requests SET request_hash='changed' WHERE owner=? AND id=?", (OWNER, ORIGINAL))
            else:
                row = store.read_receipt(db, "text", OWNER, ORIGINAL)
                row["_input_ref"] = other.name
                db.execute("UPDATE requests SET receipt=? WHERE owner=? AND id=?", (json.dumps(row), OWNER, ORIGINAL))

    def intercept(*args):
        calls.append(True)
        if change == "different_receipt":
            update_row()
        if change == "different_file":
            os.replace(other, file)
        if change == "space":
            raise OSError(28, "disk full")
        return prev(*args)
    monkeypatch.setattr(ops, "_publish", intercept)
    if change == "hardlink":
        os.link(file, store.input_dir / "other")
    if change == "symlink":
        file.unlink()
        file.symlink_to(other)
    if change == "bad_digest":
        update_row()
    with (store.input_directory() if change == "locked" else nullcontext()):
        with pytest.raises((OSError, ValueError)):
            ops.compact(store.path, kind="text", apply=True)
    assert bool(calls) == (change in {"different_receipt", "different_file", "space", "locked"})
    assert file.read_bytes() == old
    assert not any(f.name.endswith(".partial") for f in store.input_dir.iterdir())
    with store.connect() as db:
        saved = store.read_receipt(db, "text", OWNER, ORIGINAL)
        assert saved["_input_ref"] == (other.name if change == "different_receipt" else name)
        assert db.execute("SELECT count(*) FROM requests").fetchone() == (1,)


def test_cold_volume_restores_prepared_program_before_any_turn_exists(runtime, tmp_path, monkeypatch):
    import base64
    import hashlib
    import random
    import sqlite3
    import tarfile
    from services.task_store import TaskStore
    from test.test_listing_program import MEDIA

    source = runtime[2]
    plan = deepcopy(PLAN)
    photo = plan["media"][0]
    raw = random.Random(797).randbytes(288 * 1024)
    photo.update(data="data:image/jpeg;base64," + base64.b64encode(raw).decode(),
                 sha256=hashlib.sha256(raw).hexdigest())
    monkeypatch.setitem(MEDIA, "sha256", photo["sha256"])
    plan["media"].append({**photo, "sourceImageRef": "second-photo-label"})
    prepared = p.prepare(source, OWNER, plan)
    key = p._PROGRAM + p._name(OWNER, PRODUCT)
    snapshot = tmp_path / "snapshot.sqlite3"
    with source.connect() as db, sqlite3.connect(snapshot) as saved:
        assert not list(source.receipts(db))
        state = source.runtime(db, key)
        db.backup(saved)
    original = (source.input_dir / state["input"]).read_bytes()
    assert original.startswith(b"\x1f\x8b")
    # A cold volume backup includes the input directory independently of
    # request rows. A prepared program does not yet have a request receipt.
    bundle = tmp_path / "volume.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        archive.add(snapshot, arcname=source.path.name)
        archive.add(source.input_dir, arcname=source.input_dir.name)
    target = tmp_path / "restore"
    with tarfile.open(bundle, "r:gz") as archive:
        archive.extractall(target, filter="data")
    reopened = TaskStore(target / source.path.name)
    with reopened.connect() as db:
        assert reopened.runtime(db, key) == state
        assert not list(reopened.receipts(db))
    assert (reopened.input_dir / state["input"]).read_bytes() == original
    assert reopened.load_input(state["input"]) == plan
    assert p.prepare(reopened, OWNER, plan) == prepared
    assert not p.ready_keys(reopened)
    assert p.activate(reopened, OWNER, PRODUCT, ORIGINAL, prepared["activation_id"])["state"] == "ready"
    assert not p.ready_keys(source)


def _saved_picture_step(store, *, kind="text", source="plan", compressed=False):
    """Reader compatibility fixture. A previous deployment still writes full inputs."""
    import base64
    import gzip
    import json
    from services.receipt_inputs import _request_hash, text_request_hash
    from services.task_store import _pack

    data = PLAN["media"][0]["data"]
    raw = base64.b64decode(data.split(",", 1)[1])
    work = dict(product_ref=PRODUCT, step_ref="review", fairness=PLAN["fairness"])
    def message(value):
        return [{"role": "user", "content": [{"type": "text", "text": "图一"},
                 {"type": "image_url", "image_url": {"url": value}}]}]
    original = dict(client_request_id=ORIGINAL, product_work=work, messages=message(data))
    parent = PLAN if source == "plan" else original
    digest = p._digest(parent) if source == "plan" else text_request_hash(parent)
    name = store.save_input(parent, listing_media=source == "plan")
    if kind == "text":
        body = dict(client_request_id="child", product_work=work, messages=message(data))
        compact = {**body, "messages": message(0)}
        target = text_request_hash(body)
    else:
        body = dict(mode="edit", identity={"id": OWNER}, payload={"images": [(raw, "one.png", "image/png")],
                                                                   "_product_work": work, "prompt": "edit"})
        compact = deepcopy(body)
        compact["payload"]["images"][0] = (0, "one.png", "image/png")
        target = _request_hash("edit", body["payload"])
    saved = store.save_input(body)
    doc = ["listing_step", [source, name, digest, kind, target, _pack(compact)]]
    buf = json.dumps(doc, ensure_ascii=True, separators=(",", ":")).encode()
    (store.input_dir / saved).write_bytes(gzip.compress(buf) if compressed else buf)
    return name, saved, doc, body


@pytest.mark.parametrize("source", ["plan", "text"])
@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("compressed", [False, True])
def test_answered_step_reads_original_picture_without_saving_it_again(tmp_path, source, kind, compressed):
    from pydantic_core import from_json
    from services.task_store import TaskStore
    store = TaskStore(tmp_path / "text_tasks.sqlite3")
    original, name, _, body = _saved_picture_step(store, kind=kind, source=source, compressed=compressed)
    assert original != name
    assert PLAN["media"][0]["data"].encode() not in (store.input_dir / name).read_bytes()
    cold = TaskStore(store.path)
    assert cold.load_input(name) == body
    assert cold.load_input(name, read_json=lambda stream: from_json(stream.buffer.read())) == body


@pytest.mark.parametrize("bad", ["absent", "cycle", "wrong_file", "different_product", "changed_bytes",
                                 "changed_hash", "negative", "bool", "out_of_bounds", "chained", "linked"])
def test_answered_step_never_uses_another_original_or_a_link_chain(tmp_path, bad):
    import json
    from services.task_store import TaskStore, _pack, _unpack
    store = TaskStore(tmp_path / "text_tasks.sqlite3")
    original, name, doc, _ = _saved_picture_step(store)
    if bad == "absent":
        (store.input_dir / original).unlink()
    elif bad == "cycle":
        doc[1][1] = name
    elif bad == "linked":
        first = store.input_dir / original
        other = first.with_name("other")
        first.rename(other)
        first.symlink_to(other)
    elif bad == "chained":
        doc[1][1] = _saved_picture_step(store)[1]
    elif bad == "wrong_file":
        doc[1][1] = "../" + original
    elif bad == "changed_hash":
        doc[1][4] = "e" * 64
    elif bad in ("different_product", "changed_bytes"):
        other = deepcopy(PLAN)
        if bad == "different_product":
            other["product_ref"] = "product-work-v1:" + "1" * 64
        else:
            other["media"][0]["data"] += "AA"
        doc[1][1] = store.save_input(other)
        doc[1][2] = p._digest(other)
    else:
        body = _unpack(doc[1][-1])
        body["messages"][0]["content"][1]["image_url"]["url"] = {
            "negative": -1, "bool": False, "out_of_bounds": 3}[bad]
        doc[1][-1] = _pack(body)
    (store.input_dir / name).write_text(json.dumps(doc))
    with pytest.raises((OSError, ValueError)):
        store.load_input(name)



@pytest.mark.parametrize("source", ["plan", "text"])
def test_application_backup_covers_prepared_program_and_answered_media_dependencies(tmp_path, monkeypatch, source):
    import io
    import json
    import os
    import sqlite3
    import tarfile
    from services import backup_service
    from services.task_store import TaskStore

    root = tmp_path / "original"
    store = TaskStore(root / "text_tasks.sqlite3")
    anchor, ref, doc, body = _saved_picture_step(store, source=source, compressed=True)
    artifacts = {kind: store.save_input({"artifact": kind}) for kind in ("descriptor", "rendered", "output", "market", "prior", "prior_content")}
    # This prepared plan has no attached turn or submission yet.
    second = {**PLAN, "product_ref": "product-work-v1:" + "8" * 64}
    assert second["product_ref"] != PRODUCT
    prepared = store.save_input(second, listing_media=True)
    orphan = store.save_input({"not": "a task"})
    with store.transaction() as db:
        store.set_runtime(db, p._PROGRAM + p._name(OWNER, second["product_ref"]),
                          dict(input=prepared, turns=[], status="prepared"))
        if source == "plan":
            store.set_runtime(db, p._PROGRAM + p._name(OWNER, PRODUCT), {
                "input": anchor, "output": artifacts["output"], "market": artifacts["market"],
                "previous_procurement": {"output": artifacts["prior"]},
                "previous_content": {"output": artifacts["prior_content"]},
                "turns": [{"descriptor": artifacts["descriptor"], "rendered": artifacts["rendered"]}]})
        for rid in ("first", "second"):
            db.execute("INSERT INTO requests VALUES(?,?,?,?)",
                       (OWNER, rid, doc[1][4], json.dumps({"_input_ref": ref})))
    monkeypatch.setattr(backup_service, "DATA_DIR", root)
    monkeypatch.setattr(backup_service, "IMAGE_INDEX_FILE", root / "missing-index")
    tar = backup_service.BackupService()._build_backup_archive({"include": {"image_tasks": True}}, trigger="test")
    recovered = TaskStore(tmp_path / "restored" / store.path.name)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:gz") as handle:
        paths = [m for m in handle.getmembers() if m.name.startswith("data/")]
        assert len(paths) == len(set(m.name for m in paths))
        for item in paths:
            assert item.mode == 0o600
            dest = recovered.path.parent / item.name.removeprefix("data/")
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            dest.write_bytes(handle.extractfile(item).read())
            os.chmod(dest, item.mode)
    assert recovered.load_input(ref) == body
    assert recovered.load_input(prepared) == second
    assert not (recovered.input_dir / orphan).exists()
    if source == "plan":
        for kind, filename in artifacts.items():
            assert recovered.load_input(filename) == {"artifact": kind}
    with sqlite3.connect(recovered.path) as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone() == (2,)


def _rich_listing_plan(monkeypatch):
    import base64
    import hashlib
    from test import test_listing_program as listing

    picture = listing.IMAGE + b"\x91\xb5" * (150 * 1024)
    digest = hashlib.sha256(picture).hexdigest()
    # Exercise the actual large-input writer and the public program paths.
    monkeypatch.setattr(listing, "IMAGE", picture)
    monkeypatch.setattr(listing, "SHA", digest)
    monkeypatch.setitem(listing.MEDIA, "sha256", digest)
    monkeypatch.setitem(PLAN["media"][0], "sha256", digest)
    monkeypatch.setitem(PLAN["media"][0], "data", "data:image/png;base64," + base64.b64encode(picture).decode())


def test_program_picture_encoding_leaves_the_receipt_writer_available(runtime, monkeypatch):
    import sqlite3
    from services import task_store
    from test.test_listing_program import begin, next_turn

    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    encode = task_store._dump_input
    observations = []

    def observe(handle, packed, **kwargs):
        if kwargs["compact"]:
            with sqlite3.connect(store.path, timeout=0) as other:
                other.execute("BEGIN IMMEDIATE")
                assert not other.execute("SELECT 1 FROM requests WHERE owner=? AND id=?",
                                         (OWNER, ORIGINAL)).fetchone()
                observations.append(set(store.input_dir.iterdir()))
        return encode(handle, packed, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "_dump_input", observe)
        claim = next_turn(runtime)
    assert len(observations) == 1 and claim.request_id == ORIGINAL
    name = receipt(runtime, "text", OWNER, ORIGINAL)["_input_ref"]
    path = store.input_dir / name
    assert path not in observations[0]
    body = store.load_input(name)
    assert body["client_request_id"] == ORIGINAL
    assert path.read_bytes() == (store.input_dir / store.save_input(body, listing_turn=True)).read_bytes()


def test_pause_during_program_encoding_leaves_no_turn_file_and_resumes_once(runtime, monkeypatch):
    from services import task_store
    from test.test_listing_program import PRIOR, begin, next_turn, series_answer
    from test.test_original_procurement_intake import _series_controls

    _rich_listing_plan(monkeypatch)
    _, _, store, pool, text, images = runtime
    begin(runtime)
    series_answer(runtime, next_turn(runtime))
    control, identity = _series_controls(runtime)
    key, = p.ready_keys(store)
    files = set(store.input_dir.iterdir())
    encode = task_store._dump_input
    paused = {}

    def pause(handle, packed, **kwargs):
        result = encode(handle, packed, **kwargs)
        if kwargs["compact"]:
            paused.update(control.admission_control(identity, PRODUCT, True, 0)["admission_control"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "_dump_input", pause)
        with pytest.raises(WorkLifecycleError, match="LISTING_PROGRAM_CONFLICT"):
            p.advance_one(text, images, key, rules)
    assert paused["state"] == "paused" and not p.ready_keys(store)
    assert set(store.input_dir.iterdir()) == files
    with store.connect() as db:
        assert not store.read_receipt(db, "text", OWNER, PRIOR)
    control.admission_control(identity, PRODUCT, False, paused["version"])
    assert next_turn(runtime).request_id == PRIOR
    assert pool.claim_next() is None


def test_program_turn_sync_failure_rolls_back_member_and_can_resume(runtime, monkeypatch):
    import errno
    import os
    import stat
    from test.test_listing_program import begin, next_turn

    _rich_listing_plan(monkeypatch)
    store, pool, text, images = runtime[2:]
    begin(runtime)
    key, = p.ready_keys(store)
    files = set(store.input_dir.iterdir())
    sync = os.fsync

    def disk_full(fd):
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) and info.st_size > 4096:
            raise OSError(errno.ENOSPC, "turn sync")
        return sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", disk_full)
        with pytest.raises(OSError, match="turn sync"):
            p.advance_one(text, images, key, rules)
    assert set(store.input_dir.iterdir()) == files
    assert p.ready_keys(store) == [key] and pool.claim_next() is None
    with store.connect() as db:
        assert not store.read_receipt(db, "text", OWNER, ORIGINAL)
    assert next_turn(runtime).request_id == ORIGINAL
    assert pool.claim_next() is None


def test_program_turn_streams_when_prompt_exceeds_encoding_buffer(runtime, monkeypatch):
    from services import task_store
    store = runtime[2]
    monkeypatch.setattr(task_store, "_TURN_BUFFER_LIMIT", 512 * 1024)
    body = {"picture": "data:image/png;base64," + "x" * (256 * 1024), "prompt": "z" * (300 * 1024)}
    files = set(store.input_dir.iterdir()) if store.input_dir.exists() else set()
    write = store.listing_turn_writer(body)
    assert not store.input_dir.exists() or set(store.input_dir.iterdir()) == files
    name = write()
    assert store.load_input(name) == body
    original = store.input_dir / store.save_input(body, listing_turn=True)
    assert (store.input_dir / name).read_bytes() == original.read_bytes()


@pytest.mark.parametrize("expanded", [False, True])
def test_saved_turns_share_original_media_only_after_the_answer_and_keep_every_stage(runtime, monkeypatch, expanded):
    import json
    from test import test_listing_program as listing
    from test.test_listing_program import begin, next_turn, image_answer, series_answer
    from services.task_store import TaskStore
    if expanded:
        monkeypatch.setattr(listing, "STEPS", [*listing.STEPS[:2], "diagnose", "category", *listing.STEPS[2:]])
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    executor = p.ListingExecutor(runtime[4], runtime[5], rules)
    begin(runtime)
    saved = {}
    for stage in listing.STEPS:
        claim = next_turn(runtime)
        key = claim.kind, OWNER, claim.request_id
        original = receipt(runtime, *key)
        path = store.input_dir / original["_input_ref"]
        initial = path.read_bytes()
        saved[path.name] = store.load_input(path.name)
        assert not executor.share_one_answer()
        assert path.read_bytes() == initial
        if stage == "image":
            image_answer(runtime, claim)
        else:
            series_answer(runtime, claim)
        answered = receipt(runtime, *key)
        assert executor.share_one_answer()
        assert not executor.share_one_answer()
        assert receipt(runtime, *key) == answered
        assert path.stat().st_size < len(initial) // 2
        packed = store._packed_input(path.name, json.load)
        assert packed[0] == "listing_step" and packed[1][0] == "plan"
        assert TaskStore(store.path).load_input(path.name) == saved[path.name]
    assert next_turn(runtime) is None
    assert p.certificate(store, OWNER, PRODUCT)["state"] == "completed"
    assert len(saved) == len(listing.STEPS)
    assert all(store.load_input(name) == before for name, before in saved.items())


@pytest.mark.parametrize("answer_kind", ["text", "image"])
def test_saved_input_dry_run_and_page_resume_keep_the_original_receipt(runtime, monkeypatch, answer_kind):
    import os
    from scripts.compact_listing_inputs import compact
    from test.test_listing_program import begin, STEPS, next_turn, image_answer, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    for stage in STEPS:
        claim = next_turn(runtime)
        if stage == "image":
            image_answer(runtime, claim)
            break
        series_answer(runtime, claim)
        if answer_kind == "text":
            break
    key = claim.kind, OWNER, claim.request_id
    before = receipt(runtime, *key)
    path = store.input_dir / before["_input_ref"]
    old = path.stat()
    body = store.load_input(path.name)
    kind = "answered-" + answer_kind
    forecast = compact(store.path, kind=kind, count=1)
    assert forecast["inspected"] == forecast["eligible"] == 1
    assert forecast["possible_bytes"] > 1024
    assert old.st_ino == path.stat().st_ino
    actual = compact(store.path, kind=kind, count=1, apply=True)
    stat = path.stat()
    assert actual["shared"] == 1
    assert actual["file_bytes_saved"] == forecast["possible_bytes"] == old.st_size - stat.st_size
    assert stat.st_mtime_ns == old.st_mtime_ns and stat.st_ino != old.st_ino
    assert stat.st_mode == old.st_mode and stat.st_uid == old.st_uid == os.getuid()
    assert compact(store.path, kind=kind, after=actual["through"], count=1)["inspected"] == 0
    assert compact(store.path, kind=kind, apply=True)["already_shared"] == 1
    assert path.stat().st_ino == stat.st_ino
    assert store.load_input(path.name) == body and receipt(runtime, *key) == before


def _legacy_answered_batch(runtime):
    import base64
    from test.test_original_procurement_intake import three_turns, series_answer, SOURCE
    import random
    data = "data:image/png;base64," + base64.b64encode(random.Random(779).randbytes(20000)).decode()
    turns = three_turns()
    for turn in turns:
        turn["messages"][0]["content"][2]["image_url"]["url"] = data
    assert runtime[4].submit_procurement_series(OWNER, turns, source=SOURCE)["request_id"] == ORIGINAL
    for turn in turns[:2]:
        claim = runtime[3].claim_next()
        assert claim and claim.request_id == turn["client_request_id"]
        series_answer(runtime, claim)
    return turns


def test_legacy_answers_use_one_literal_original_and_resume_with_no_program(runtime):
    from scripts.compact_listing_inputs import compact
    from test.test_original_procurement_intake import series_answer, SOURCE
    from services.task_store import TaskStore
    store = runtime[2]
    turns = _legacy_answered_batch(runtime)
    first, second = [receipt(runtime, "text", OWNER, t["client_request_id"]) for t in turns[:2]]
    anchor = store.input_dir / first["_input_ref"]
    literal = anchor.read_bytes()
    body = store.load_input(second["_input_ref"])
    stats = compact(store.path, kind="answered-text", apply=True)
    assert stats["shared"] == 1 and stats["not_applicable"] == 1
    assert anchor.read_bytes() == literal
    assert TaskStore(store.path).load_input(second["_input_ref"]) == body
    claim = runtime[3].claim_next()
    assert claim and claim.request_id == turns[-1]["client_request_id"]
    series_answer(runtime, claim, '{"result":"final"}')
    assert compact(store.path, kind="answered-text", apply=True)["shared"] == 1
    assert runtime[4].submit_procurement_series(OWNER, turns, source=SOURCE)["request_id"] == ORIGINAL
    assert runtime[3].claim_next() is None
    assert anchor.read_bytes() == literal


@pytest.mark.parametrize("bad", ["queued", "reading", "paused", "unfinished", "unconfirmed", "missing_reply",
                                 "submitting", "different_owner", "wrong_member", "changed_answer", "wrong_source",
                                 "wrong_metadata", "wrong_product", "unknown", "manual"])
def test_only_retired_matching_answers_may_replace_duplicate_pictures(runtime, monkeypatch, bad):
    from services.listing_media import share_saved
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    if bad != "queued":
        series_answer(runtime, claim)
    path = store.input_dir / receipt(runtime, *key)["_input_ref"]
    old = path.read_bytes()
    changes = dict(queued={}, reading={"_recovery_claim_id": "in-progress"},
                   unfinished={"_upstream_terminal": False}, unconfirmed={"_submission_started": False},
                   missing_reply={"content": ""}, submitting={"_executing": True},
                   changed_answer={"content": "other"}, wrong_source={"_source": "internal:content"},
                   unknown={"status": "unknown"}, manual={"manual_result": True})
    if bad in changes:
        update_receipt(runtime, *key, **changes[bad])
    elif bad == "different_owner":
        key = claim.kind, "another", claim.request_id
    else:
        with store.transaction() as db:
            k = p._name(OWNER, PRODUCT)
            parent = store.runtime(db, k)
            if bad == "paused":
                parent["admission_control"]["state"] = "paused"
            elif bad == "wrong_member":
                parent["members"][0]["request_id"] = "another"
            elif bad == "wrong_metadata":
                parent["fairness"]["subject_id"] = "another"
            else:
                parent["product_ref"] = "other"
            store.set_runtime(db, k, parent)
    assert share_saved(store, key) == ("not_applicable", 0)
    assert path.read_bytes() == old


@pytest.mark.parametrize("race", ["target", "source", "answer", "paused", "locked", "links", "wrong_digest"])
def test_share_preserves_original_on_concurrent_changes(runtime, monkeypatch, race):
    import os
    from contextlib import nullcontext
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    target = store.input_dir / receipt(runtime, *key)["_input_ref"]
    k = p._name(OWNER, PRODUCT)
    with store.connect() as db:
        source = store.input_dir / store.runtime(db, p._PROGRAM + k)["input"]
    original = target.read_bytes()
    replacement = store.input_dir / store.save_input({"keep": "other"})
    new = replacement.read_bytes()
    if race == "links":
        os.link(target, target.with_suffix(".other"))
    if race == "wrong_digest":
        with store.transaction() as db:
            db.execute("UPDATE requests SET request_hash='wrong' WHERE owner=? AND id=?", key[1:])
    publish = media._publish
    def replace(*args):
        if race == "target":
            os.replace(replacement, target)
        elif race == "source":
            os.replace(replacement, source)
        elif race == "answer":
            update_receipt(runtime, *key, content="superseding answer")
        elif race == "paused":
            with store.transaction() as db:
                parent = store.runtime(db, k)
                parent["admission_control"]["state"] = "paused"
                store.set_runtime(db, k, parent)
        return publish(*args)
    monkeypatch.setattr(media, "_publish", replace)
    with (store.input_directory() if race == "locked" else nullcontext()):
        with pytest.raises((ValueError, OSError)):
            media.share_saved(store, key)
    assert target.read_bytes() == (new if race == "target" else original)
    assert not list(store.input_dir.glob("*.partial"))


def test_duplicate_pictures_after_commit_only_and_local_failure_never_resubmits(runtime, monkeypatch):
    from services import listing_media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    executor = p.ListingExecutor(runtime[4], runtime[5], rules)
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    with pytest.raises(RuntimeError, match="rollback"):
        with store.transaction() as db:
            row = store.read_receipt(db, *key)
            row.update(status="succeeded", content="reply", _turn_reserved=False, _executing=False,
                       _submission_started=True, provider_account_identity="received")
            store.write_receipt(db, *key, row)
            raise RuntimeError("rollback")
    assert not executor.share_one_answer()
    series_answer(runtime, claim)
    old = receipt(runtime, *key)
    path = store.input_dir / old["_input_ref"]
    content = path.read_bytes()
    def interrupted(*args):
        raise OSError("simulated full disk")
    monkeypatch.setattr(listing_media, "_publish", interrupted)
    assert executor.share_one_answer()
    assert not executor.share_one_answer()
    assert receipt(runtime, *key) == old and path.read_bytes() == content
    assert next_turn(runtime).request_id == PLAN["procurement_turns"][1]["request_id"]


def test_large_answer_file_work_cannot_hold_the_next_model_turn(runtime, monkeypatch):
    import threading
    from services import listing_media
    from test.test_listing_program import begin, one_slot, series_answer
    _rich_listing_plan(monkeypatch)
    pool = one_slot(runtime)
    in_file = threading.Event()
    second_sent = threading.Event()
    let_file_finish = threading.Event()
    finished = threading.Event()
    calls = []
    share = listing_media.share_saved

    def delay(store, turn):
        in_file.set()
        assert let_file_finish.wait(10)
        result = share(store, turn)
        if result[0] == "shared":
            finished.set()
        return result

    def respond(claim, body):
        calls.append(claim.request_id)
        if len(calls) == 1:
            series_answer(runtime, claim)
        elif len(calls) == 2:
            claim.before_send()
            second_sent.set()

    monkeypatch.setattr(listing_media, "share_saved", delay)
    pool.register("text", respond)
    begin(runtime)
    pool.start()
    try:
        assert in_file.wait(10)
        assert second_sent.wait(5)
        assert not finished.is_set()
        let_file_finish.set()
        assert finished.wait(5)
    finally:
        let_file_finish.set()
        pool.stop(timeout=5)
    assert calls == [t["request_id"] for t in PLAN["procurement_turns"]]
    assert not pool._workers


def test_answered_file_with_distinct_pictures_keeps_only_its_unique_bytes(runtime, monkeypatch):
    from services.listing_media import share_saved
    from test.test_listing_program import begin, next_turn, series_answer, STEPS, image_answer
    from services.task_store import TaskStore
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    for stage in STEPS:
        claim = next_turn(runtime)
        if stage == "image":
            image_answer(runtime, claim)
        else:
            series_answer(runtime, claim)
    key = claim.kind, OWNER, claim.request_id
    ref = receipt(runtime, *key)["_input_ref"]
    path = store.input_dir / ref
    body = store.load_input(ref)
    assert share_saved(store, key)[0] == "shared"
    assert b"data:image/jpeg;base64,b3V0cHV0" in path.read_bytes()
    assert PLAN["media"][0]["data"].encode() not in path.read_bytes()
    assert TaskStore(store.path).load_input(ref) == body
    assert next_turn(runtime) is None
    assert p.certificate(store, OWNER, PRODUCT)["state"] == "completed"


def test_answer_publication_keeps_pause_and_replace_in_commit_order(runtime, monkeypatch):
    import os
    import sqlite3
    from contextlib import closing
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    path = store.input_dir / receipt(runtime, *key)["_input_ref"]
    before = store.load_input(path.name)
    k = p._name(OWNER, PRODUCT)
    real_replace = os.replace
    with closing(sqlite3.connect(store.path, timeout=0)) as other:
        def pause_before_replace(*args, **kw):
            parent = store.runtime(other, k)
            parent["admission_control"]["state"] = "paused"
            store.set_runtime(other, k, parent)
            # This second connection must not commit between the final
            # receipt read and the single rename. No hold during encoding.
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.commit()
            assert other.in_transaction
            return real_replace(*args, **kw)

        monkeypatch.setattr(media.os, "replace", pause_before_replace)
        assert media.share_saved(store, key)[0] == "shared"
        other.commit()
        assert store.runtime(other, k)["admission_control"]["state"] == "paused"
    assert store.load_input(path.name) == before
    assert media.share_saved(store, key) == ("not_applicable", 0)


def test_answer_publication_skips_snapshots_that_do_not_serialize_commits(runtime, monkeypatch):
    import sqlite3
    from contextlib import closing
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    path = store.input_dir / receipt(runtime, *key)["_input_ref"]
    before = path.read_bytes()
    with closing(sqlite3.connect(store.path)) as other:
        assert other.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        with pytest.raises(ValueError):
            media.share_saved(store, key)
    assert path.read_bytes() == before
    assert not list(store.input_dir.glob("*.partial"))


@pytest.mark.parametrize("mismatch", ["input", "anchor", "old_size", "new_size", "same"])
def test_answered_page_publishes_only_the_previewed_input(runtime, monkeypatch, mismatch):
    import os
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    before = receipt(runtime, *key)
    path = store.input_dir / before["_input_ref"]
    data = path.read_bytes()
    with store.connect() as db, store.input_directory() as folder:
        choice = media._snapshot(db, store, key)
        action, saved = media.share(store, db, key, folder, apply=False)
        assert action == "eligible" and saved > 0
    original, target = len(data), len(data) - saved
    alternative = None
    if mismatch == "input":
        # A change to an equally valid file between preview and selection
        # used to rewrite the newer file before the caller could detect it.
        alt = store.save_input(store.load_input(path.name))
        alternative = store.input_dir / alt
        alternative.write_bytes(data)
        assert alternative.read_bytes() == data
        update_receipt(runtime, *key, _input_ref=alt)
    elif mismatch == "anchor":
        with store.transaction() as db:
            name = p._PROGRAM + p._name(OWNER, PRODUCT)
            state = store.runtime(db, name)
            state["input"] = store.save_input(store.load_input(state["input"]), listing_media=True)
            store.set_runtime(db, name, state)
    elif mismatch == "old_size":
        original += 1
    elif mismatch == "new_size":
        target -= 1
    with store.connect() as db:
        folder = os.open(store.input_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            expected = choice, original, target
            if mismatch == "same":
                assert media.share(store, db, key, folder, apply=True, expected=expected) == ("shared", saved)
            else:
                with pytest.raises(ValueError):
                    media.share(store, db, key, folder, apply=True, expected=expected)
        finally:
            os.close(folder)
    if mismatch == "same":
        assert path.stat().st_size == target
    else:
        assert path.read_bytes() == data
    if alternative is not None:
        assert alternative.read_bytes() == data
    assert not list(store.input_dir.glob("*.partial"))


def test_committed_answer_survives_a_brief_sqlite_writer_without_restarting_model(runtime, monkeypatch):
    import sqlite3
    import threading
    from contextlib import closing
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    executor = p.ListingExecutor(runtime[4], runtime[5], rules)
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    row = receipt(runtime, *key)
    path = store.input_dir / row["_input_ref"]
    size = path.stat().st_size
    original = store.load_input(path.name)
    selecting = threading.Event()
    done = threading.Event()
    snapshot = media._snapshot

    def observed(*args):
        selecting.set()
        return snapshot(*args)

    monkeypatch.setattr(media, "_snapshot", observed)
    with ThreadPoolExecutor(max_workers=1) as pool, closing(sqlite3.connect(store.path)) as other:
        other.execute("BEGIN EXCLUSIVE")
        try:
            future = pool.submit(executor.share_one_answer)
            future.add_done_callback(lambda f: done.set())
            assert selecting.wait(5)
            done.wait(0.12)
            assert path.stat().st_size == size
        finally:
            other.rollback()
        assert future.result(timeout=8)
    assert path.stat().st_size < size and store.load_input(path.name) == original
    assert receipt(runtime, *key) == row and not executor.share_one_answer()
    assert next_turn(runtime).request_id == PLAN["procurement_turns"][1]["request_id"]


def test_answered_readback_rejects_same_content_from_a_different_source(runtime, monkeypatch):
    import json
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    path = store.input_dir / receipt(runtime, *key)["_input_ref"]
    assert media.share_saved(store, key)[0] == "shared"
    original = store.load_input(path.name)
    packed = store._packed_input(path.name, json.load)
    reference = packed[1]
    assert packed[0] == "listing_step" and reference[0] == "plan"
    same = store.save_input(store.load_input(reference[1]), listing_media=True)
    assert same != reference[1]
    reference[1] = same
    path.write_text(json.dumps(packed, separators=(",", ":"), ensure_ascii=False))
    copied = path.read_bytes()
    assert store.load_input(path.name) == original
    with pytest.raises(ValueError):
        media.share_saved(store, key)
    assert path.read_bytes() == copied


@pytest.mark.parametrize("busy", ["directory", "database", "locked"])
def test_answer_media_contention_keeps_only_local_file_work_until_a_later_tick(runtime, monkeypatch, busy):
    import sqlite3
    from contextlib import nullcontext
    from services import listing_media as media
    from test.test_listing_program import begin, next_turn, series_answer
    _rich_listing_plan(monkeypatch)
    store = runtime[2]
    executor = p.ListingExecutor(runtime[4], runtime[5], rules)
    begin(runtime)
    claim = next_turn(runtime)
    key = claim.kind, OWNER, claim.request_id
    series_answer(runtime, claim)
    row = receipt(runtime, *key)
    path = store.input_dir / row["_input_ref"]
    data = path.read_bytes()
    original = store.load_input(path.name)
    pending = store._local_order.listing_answers.copy()
    assert list(pending) == [key]
    with monkeypatch.context() as first:
        if busy != "directory":
            def occupied(*args):
                exc = sqlite3.OperationalError("temporary contention")
                exc.sqlite_errorcode = (sqlite3.SQLITE_BUSY if busy == "database" else sqlite3.SQLITE_LOCKED) | 256
                raise exc
            first.setattr(media, "share_saved", occupied)
        with (store.input_directory() if busy == "directory" else nullcontext()):
            assert not executor.share_one_answer()
    assert store._local_order.listing_answers == pending
    assert path.read_bytes() == data and not list(store.input_dir.glob("*.partial"))
    assert receipt(runtime, *key) == row
    assert next_turn(runtime).request_id == PLAN["procurement_turns"][1]["request_id"]
    assert executor._has_active_answer()
    assert executor.share_one_answer() and not executor.share_one_answer()
    assert path.stat().st_size < len(data) and store.load_input(path.name) == original
    assert receipt(runtime, *key) == row


_GALLERY_SKIP = {"state": "skipped", "code": "DIRECT_LISTING_GALLERY_RETRY_EXHAUSTED"}
_GALLERY_BLOCK = {"state": "blocked", "code": "POOL_CONTENT_INCOMPLETE"}


def blocked_original(runtime, monkeypatch):
    from test.test_original_procurement_intake import series_answer
    _, _, store, admission, text, images = runtime
    plan, original, ids = prepared_original(runtime, monkeypatch, ("gallery", "gallery"))
    adoption.adopt(store, OWNER, plan, original)
    follow = ["gallery", "diagnose", "gallery", "diagnose", "gallery"]

    def old_rules(operation, evidence):
        assert operation == "next"
        n = len(evidence["receipts"]) - len(ids)
        if n == len(follow):
            return _GALLERY_BLOCK
        return {"state": "next", "step": {"stepId": f"saved-{n}", "stage": follow[n],
                "prompt": f"Original gallery {n}", "images": []}}

    for _ in range(len(follow) + 1):
        claim = admission.claim_next()
        assert claim
        series_answer(runtime, claim, "[]")
        key, = p.ready_keys(store)
        assert p.advance_one(text, images, key, old_rules)
    assert not p.ready_keys(store)
    with store.connect() as db:
        state = store.runtime(db, p._PROGRAM + key)
        assert not store.runtime(db, key)["admission_control"]["slot_held"]
    assert state["code"] == _GALLERY_BLOCK["code"] and len(state["turns"]) == 8
    return key, state


def test_gallery_probe_reuses_every_original_and_can_only_skip(runtime, monkeypatch):
    _, _, store, admission, text, images = runtime
    key, state = blocked_original(runtime, monkeypatch)
    assert p.incomplete_procurement_keys(store) == [key]
    for result in (_GALLERY_BLOCK, {"state": "completed"}, {"state": "market_required"},
                   {"state": "next", "step": {"stage": "gallery"}}, {**_GALLERY_SKIP, "code": "OTHER"}):
        assert not p.advance_one(text, images, key, lambda *_: result)
        with store.connect() as db:
            assert store.runtime(db, p._PROGRAM + key) == state

    def decide(op, evidence):
        assert op == "next" and len(evidence["receipts"]) == 8
        return _GALLERY_SKIP

    assert p.advance_one(text, images, key, decide)
    assert p.certificate(store, OWNER, PRODUCT)["result"] == _GALLERY_SKIP
    assert not p.incomplete_procurement_keys(store)
    assert not p.advance_one(text, images, key, decide)
    with store.connect() as db:
        final = store.runtime(db, p._PROGRAM + key)
        assert final["turns"] == state["turns"]
        assert final["previous_content"]["output"] == state["output"]
        assert store.load_input(state["output"]) == _GALLERY_BLOCK
        assert db.execute("SELECT count(*) FROM requests WHERE owner=?", (OWNER,)).fetchone() == (8,)
        parent = store.runtime(db, key)
        assert parent["results_saved"] and not parent["admission_control"]["slot_held"]
    assert not admission.claim_next()


def test_gallery_rechecks_identity_after_rules_and_keeps_a_changed_original(runtime, monkeypatch):
    _, _, store, _, text, images = runtime
    key, state = blocked_original(runtime, monkeypatch)
    for changed in ({"adopted_first": False}, {"code": "OTHER"}, {"turns": state["turns"][:-1]},
                    {"market": "prior"}, {"status": "waiting"}):
        assert not p._blocked_gallery({**state, **changed})

    def race(*_):
        with store.transaction() as db:
            store.set_runtime(db, p._PROGRAM + key, {**state, "code": "OTHER"})
        return _GALLERY_SKIP

    with pytest.raises(WorkLifecycleError):
        p.advance_one(text, images, key, race)
    with store.connect() as db:
        assert store.runtime(db, p._PROGRAM + key) == {**state, "code": "OTHER"}
        assert not store.runtime(db, key).get("results_saved")
    assert not p.incomplete_procurement_keys(store)


@pytest.mark.parametrize("paused", [False, True])
def test_executor_finds_the_old_gallery_once_and_respects_pause(runtime, monkeypatch, paused):
    import threading
    from test.test_original_procurement_intake import _series_controls

    store, pool, text, images = runtime[2:]
    key, original = blocked_original(runtime, monkeypatch)
    control, identity = _series_controls(runtime)
    if paused:
        version = control.admission_control(identity, PRODUCT, True, 0)["admission_control"]["version"]
    started, saved = threading.Event(), threading.Event()
    discover, archive = p.incomplete_procurement_keys, p._archive_saved
    calls = []

    def scan(db):
        keys = discover(db)
        assert keys == ([] if paused else [key])
        started.set()
        return keys

    def close(*args):
        result = archive(*args)
        saved.set()
        return result

    def rules(action, evidence):
        calls.append((action, len(evidence["receipts"])))
        return _GALLERY_SKIP

    monkeypatch.setattr(p, "incomplete_procurement_keys", scan)
    monkeypatch.setattr(p, "_archive_saved", close)
    pool.listing_executor = p.ListingExecutor(text, images, rules)
    thread = threading.Thread(target=pool.listing_executor.run)
    thread.start()
    try:
        assert started.wait(3)
        if paused:
            assert not calls
            control.admission_control(identity, PRODUCT, False, version)
        assert saved.wait(5), pool.listing_executor._errors
        assert calls == [("next", 8)]
        with store.connect() as db:
            final = store.runtime(db, p._PROGRAM + key)
            assert final["status"] == "skipped" and final["turns"] == original["turns"]
        assert not pool.claim_next()
    finally:
        pool.stop(timeout=3)
        thread.join(3)
        pool._stop.clear()
        assert not thread.is_alive()

@pytest.mark.parametrize('corruption', ['not_saved', 'wrong_owner_binding', 'changed_original'])
def test_gallery_probe_keeps_unsaved_or_misbound_original_without_sending(runtime, monkeypatch, corruption):
    from test.test_product_work_admission import update_receipt
    _, _, store, admission, text, images = runtime
    key, state = blocked_original(runtime, monkeypatch)
    # The non-tail original is checked by the whole-chain verifier, not just
    # by the last-turn eligibility test.
    rid = state['turns'][2]['rid']
    if corruption == 'not_saved':
        update_receipt(runtime, 'text', OWNER, rid, status='running')
    elif corruption == 'wrong_owner_binding':
        update_receipt(runtime, 'text', OWNER, rid, _product_work_key='product_work:wrong')
    else:
        update_receipt(runtime, 'text', OWNER, rid, content='a different retained answer')
    called = []
    with pytest.raises(WorkLifecycleError):
        p.advance_one(text, images, key, lambda *args: called.append(args) or _GALLERY_SKIP)
    assert called == []
    with store.connect() as db:
        assert store.runtime(db, p._PROGRAM + key) == state
        assert db.execute('SELECT count(*) FROM requests WHERE owner=?', (OWNER,)).fetchone() == (8,)
    assert not admission.claim_next()
