"""Attach a proved, unclaimed original to one frozen listing program."""
import base64
import secrets

from services import listing_program as p
from services.product_work import admission_control, normalize_product_work
from services.text_task_service import TextTaskService
from services.original_procurement import _scope_key
from services.listing_sequence import _group_scope, _object


def _same_initial_request(actual, expected):
    if not isinstance(actual, dict):
        return False
    # An ordinary HTTP submission carries these model defaults; the
    # equivalent internal request omits them. No bound cursor is admissible.
    http_expected = {**expected, 'image_model': 'gpt-image-2', 'provider_binding_id': None,
                     'provider_account_identity': None, 'conversation_id': None, 'parent_message_id': None}
    template = expected if set(actual) == set(expected) else http_expected
    if actual == template:
        return True
    # PostgreSQL JSONB can reorder keys in the first prompt. Ignore that
    # order only. Keep every byte of the durable input and its original hash.
    try:
        actual_prompt = actual['messages'][0]['content'][0]['text']
        target = template['messages'][0]['content']
        a, b = _object(actual_prompt), _object(target[0]['text'])
        if not a or not b or p._digest(a) != p._digest(b):
            return False
        content = [{'type': 'text', 'text': actual_prompt}, *target[1:]]
        return actual == {**template, 'messages': [{'role': 'user', 'content': content}]}
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        return False


def _in_flight(old):
    return (old.get('_submission_started') is True or old.get('upstream_submission_started') is True
        or old.get('send_count', 0) != 0 or old.get('_upstream_call_count', 0) not in (0, None)
        or old.get('_executing') is True or old.get('_turn_reserved') is True
        or any(old.get(f) is not None for f in ('_claim_id', '_claim_until',
            'recovery_claim_id', 'recovery_claimed_at', 'recovery_lease_until',
            '_recovery_claim_id', '_recovery_claim_until', '_last_sent_sequence')))


def adopt(store, owner, envelope, rules):
    key = p._validate(owner, envelope)
    record = p._PROGRAM + key
    fingerprint = p._digest(envelope)
    # Pure calculation and filesystem reads happen outside the SQLite writer.
    # A previously attached program is read as-is, even after it starts.
    with store.connect() as db:
        prior = store.runtime(db, record)
        original = store.read_receipt(db, 'text', owner, envelope['program_id'])
    if prior:
        p._require(prior.get('owner') == owner and prior.get('digest') == fingerprint and prior.get('adopted_first') is True)
        return p._view(prior)
    p._require(original and original.get('_source') == p._SOURCE and original.get('_product_work_key') == key)
    if _in_flight(original):
        p._require(False, 'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT')
    provisional = {'ref': envelope['product_ref'], 'fairness': envelope['fairness']}
    result = rules('next', p._evidence(store, provisional, envelope, [], p._now()))
    p._require(type(result) is dict and result.get('state') == 'next')
    step = result.get('step')
    first = envelope['procurement_turns'][0]
    p._require(type(step) is dict and step.get('stage') == 'procurement'
               and step.get('stepId') == first['step_id'] and isinstance(step.get('prompt'), str)
               and step['prompt'].strip())
    attachments = p._attachments(step, p._sources(envelope['media']))
    content = [{'type': 'text', 'text': step['prompt']}]
    for label, mime, data in attachments:
        content.extend([{'type': 'text', 'text': label}, {'type': 'image_url',
            'image_url': {'url': 'data:' + mime + ';base64,' + base64.b64encode(data).decode()}}])
    work = normalize_product_work({'product_ref': envelope['product_ref'], 'step_ref': first['step_ref'],
                                   'fairness': envelope['fairness']})
    expected = {'client_request_id': first['request_id'], 'client_conversation_id': envelope['client_conversation_id'],
                'model': envelope['text_model'], 'thinking_effort': 'standard', 'product_work': work,
                'messages': [{'role': 'user', 'content': content}]}
    name = store.save_input(envelope)
    descriptor = None
    try:
        descriptor = store.save_input(step)
        with store.transaction() as db:
            prior = store.runtime(db, record)
            if prior:
                p._require(prior.get('owner') == owner and prior.get('digest') == fingerprint and prior.get('adopted_first') is True)
                return p._view(prior)
            parent = store.runtime(db, key)
            old = store.read_receipt(db, 'text', owner, first['request_id'])
            p._require(old and old.get('_source') == p._SOURCE and old.get('_product_work_key') == key)
            # A recorded claim or send is never an authorization to retry,
            # regardless of whether the original parent has since changed.
            if _in_flight(old):
                p._require(False, 'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT')
            p._require(parent and old and parent.get('key') == key and parent.get('owner') == owner
                       and parent.get('source') == p._SOURCE
                       and ((parent.get('state') == 'active' and parent.get('slot_held') is True)
                            or (parent.get('state') == 'queued' and parent.get('slot_held') is False
                                and not admission_control(parent)['slot_held']))
                       and parent.get('outcome') is None
                       and parent.get('results_saved') is False and parent.get('cleanup_pending') is False
                       and not parent.get('archive_keys') and not parent.get('retired_sessions')
                       and parent.get('fairness') == envelope['fairness']
                       and admission_control(parent)['state'] == 'active'
                       and not parent.get('_listing_program') and not parent.get('_listing_series')
                       and not store.runtime(db, _group_scope(owner, envelope['product_ref']))
                       and store.runtime(db, _scope_key(first['request_id'])) is None
                       and parent.get('members') == [{'kind': 'text', 'owner': owner,
                           'request_id': first['request_id'], 'step_ref': first['step_ref']}]
                       and old.get('_source') == p._SOURCE and old.get('_product_work_key') == key
                       and old.get('_product_work') == work and not old.get('_listing_program'))
            p._require(TextTaskService._queued_read_snapshot(old)
                       and not old.get('_send_hold') and not old.get('upstream_submission_started')
                       and not old.get('_text_account_handoff') and not old.get('_image_quota_failover')
                       # request_message_id is assigned at queue time, before any upstream call.
                       and old.get('request_message_id') == original.get('request_message_id')
                       and old.get('_input_ref') == original.get('_input_ref')
                       and not any(old.get(field) for field in ('content', 'result', '_upstream_terminal',
                           '_original_result_observation', '_recovery_claimed_at')))
            row = db.execute('SELECT request_hash FROM requests WHERE owner=? AND id=?',
                             (owner, first['request_id'])).fetchone()
            actual = store.load_input(old['_input_ref'])
            p._require(_same_initial_request(actual, expected) and row and TextTaskService._submission_identity(owner, actual)
                       == (first['request_id'], row[0]))
            reservation = p._reservation(owner, envelope['product_ref'], envelope['program_id'])
            for turn in envelope['procurement_turns'][1:]:
                rid = turn['request_id']
                p._require(store.runtime(db, _scope_key(rid)) is None
                           and not db.execute('SELECT 1 FROM requests WHERE id=? LIMIT 1', (rid,)).fetchone())
                store.set_runtime(db, _scope_key(rid), reservation)
            job = envelope['input']['content']
            entry = dict(kind='text', rid=first['request_id'], step=first['step_id'],
                         step_ref=first['step_ref'], stage='procurement', client=envelope['client_conversation_id'],
                         descriptor=descriptor, descriptor_digest=p._digest(step))
            state = dict(id=envelope['program_id'], owner=owner, ref=envelope['product_ref'],
                         origin=dict(source_job_id=job['jobId'], source_run_id=job['runId'],
                                     source_payload_hash=job['payloadHash']),
                         procurement_turns=envelope['procurement_turns'], client=envelope['client_conversation_id'],
                         fairness=envelope['fairness'], token=secrets.token_hex(16), adopted_first=True, status='waiting',
                         turns=[entry], input=name, digest=fingerprint)
            parent['_listing_program'] = old['_listing_program'] = state['id']
            store.set_runtime(db, key, parent)
            store.write_receipt(db, 'text', owner, first['request_id'], old)
            store.set_runtime(db, record, state)
        return p._view(state)
    finally:
        p._clean(store, name, record, 'input')
        if descriptor is not None:
            p._clean(store, descriptor, record, 'descriptor')
