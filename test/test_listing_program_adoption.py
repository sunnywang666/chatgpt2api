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


def test_adopt_route_uses_same_authentication_and_status_contract(runtime, monkeypatch):
    from fastapi import APIRouter, FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from api import listing_programs
    setup_original(runtime)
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
    with TestClient(app) as client:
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
