"""Attach an exact saved procurement prefix or unclaimed original to one frozen listing program."""
import base64
import re
import secrets
import time
from datetime import datetime, timezone

from services import listing_program as p, listing_sequence as seq
from services.receipt_inputs import text_request_hash
from services.product_work import _saved_current_session_result, admission_control, current_product_session, normalize_product_work
from services.original_procurement import _scope_key
from services.listing_sequence import _group_scope, _object, procurement_acknowledged


def _same_initial_request(actual, expected):
    if not isinstance(actual, dict):
        return False
    # An ordinary HTTP submission carries these model defaults; the
    # equivalent internal request omits them. Only a proved predecessor can bind a cursor.
    http_expected = {'image_model': 'gpt-image-2', 'provider_binding_id': None,
                     'provider_account_identity': None, 'conversation_id': None, 'parent_message_id': None, **expected}
    template = expected if set(actual) == set(expected) else http_expected
    if actual == template:
        return True
    messages = actual.get('messages')
    return (isinstance(messages, list) and len(messages) == 1
            and isinstance(template.get('messages'), list) and len(template['messages']) == 1
            and actual == {**template, 'messages': messages}
            and same_original_message(messages[0], template['messages'][0]))


def same_original_message(actual, expected):
    """JSONB can reorder the prompt. Keep the original role, attachments and signed bytes."""
    if actual == expected:
        return True
    try:
        text = actual['content'][0]['text']
        parts = expected['content']
        if (not isinstance(text, str) or expected['role'] != 'user' or parts[0].get('type') != 'text'
                or actual != {**expected, 'content': [{**parts[0], 'text': text}, *parts[1:]]}):
            return False
        a, b = _object(text), _object(parts[0]['text'])
        return bool(a and b and p._digest(a) == p._digest(b))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return False


def _in_flight(old):
    # The send guard clears an unused claim with a numeric zero. An expired
    # timestamp, a false boolean or an outstanding recovery are not releases.
    until = old.get('_claim_until')
    return (old.get('_submission_started') is True or old.get('upstream_submission_started') is True
        or old.get('send_count', 0) != 0 or old.get('_upstream_call_count', 0) not in (0, None)
        or old.get('_executing') is True or old.get('_turn_reserved') is True
        or (until is not None and (type(until) not in (int, float) or until != 0))
        or any(old.get(f) is not None for f in ('_claim_id',
            'recovery_claim_id', 'recovery_claimed_at', 'recovery_lease_until',
            '_recovery_claim_id', '_recovery_claim_until', '_last_sent_sequence')))


def _prepared_turns(envelope):
    """Real previously issued requests, never a recipe for sending replacements."""
    source = envelope['input'].get('procurement')
    if not isinstance(source, dict) or 'preparedContent' not in source:
        return []
    prepared = source['preparedContent']
    p._require(isinstance(prepared, dict) and prepared.get('sourceRequestId') == envelope['program_id']
               and prepared.get('sourceAssessment') is False
               and p._id(prepared.get('preparationId'))
               and p._id(prepared.get('contentJobId'))
               and prepared['contentJobId'] != envelope['input']['content']['jobId']
               and isinstance(prepared.get('contentPayloadHash'), str)
               and re.fullmatch('[a-f0-9]{64}', prepared['contentPayloadHash'])
               and isinstance(prepared.get('saleComposition'), list) and prepared['saleComposition']
               and isinstance(prepared.get('steps'), list) and 1 <= len(prepared['steps']) <= 64
               and len(envelope['procurement_turns']) == 1 and 'original_series_activation' not in envelope)
    names = {'gallery': 'gallery.review', 'attributes': 'content.attributes', 'copy': 'content.copy', 'image': 'content.image'}
    seen = {envelope['program_id']}
    originals = []
    previous = None
    for i, item in enumerate(prepared['steps'], 1):
        p._require(isinstance(item, dict) and p._id(item.get('requestId')) and item['requestId'] not in seen
                   and isinstance(item.get('stage'), str) and item['stage'] in names)
        stage, rid = item['stage'], item['requestId']
        p._require((previous in (None, 'gallery') and stage in ('gallery', 'attributes'))
                   or (previous == 'attributes' and stage == 'copy')
                   or (previous == 'copy' and stage == 'image' and i == len(prepared['steps'])))
        physical = rid
        if 'priorImageAttempts' in item:
            p._require(stage == 'image' and type(item['priorImageAttempts']) is list and item['priorImageAttempts'])
        if stage == 'image':
            product = envelope['input']['content'].get('productId')
            media = item.get('images')
            p._require(isinstance(product, str) and re.fullmatch('[0-9]{1,32}', product)
                       and isinstance(media, list) and media and isinstance(media[0], dict)
                       and isinstance(media[0].get('sourceImageRef'), str))
            suffix = p._hash(media[0]['sourceImageRef'].encode())[:32]
            physical = f"direct-listing:{prepared['contentJobId']}:{product}:{suffix}"
            prior = item.get('priorImageAttempts', [])
            p._require(len(prior) + len(prepared['steps']) <= 64)
            for uid in prior:
                p._require(p._id(uid) and uid != rid and uid not in seen)
                seen.add(uid)
            if prior:
                physical += ':retry:' + str(len(prior) + 1)
            p._require(item.get('taskId') == physical)
        originals.append(dict(request_id=physical, step_id=f'prepared-{i}', stage=stage,
                              step_ref=f'direct-listing.{names[stage]}:{rid}'))
        seen.add(rid)
        previous = stage
    return originals


def _prepared_gallery(item, parts, sources):
    # Workbench sent resized JPEG previews, so the preview digest and the
    # original full-resolution digest are two different pieces of evidence.
    # Recheck the exact image labels and both byte identities in request order.
    images, primary = item.get('images'), item.get('primaryImageRefs')
    p._require(type(images) is list and 1 <= len(images) <= 6
               and type(primary) is list and all(isinstance(r, str) and r for r in primary)
               and len(primary) == len(set(primary)) and type(parts) is list)
    refs = []
    for image in images:
        p._require(type(image) is dict and set(image) == {'sourceImageRef', 'url', 'sha256'}
                   and all(isinstance(v, str) and v for v in image.values()))
        ref = image['sourceImageRef']
        source = sources.get((ref, image['url']))
        p._require(source and source[0] == image['sha256'] and ref not in refs)
        refs.append(ref)
    p._require(all(sum(key[0] == ref for key in sources) == 1 for ref in primary + refs))
    labels = [('primary_image_ref', ref) for ref in primary] + [('image_ref', ref) for ref in refs]
    markers, previews, categories = [], [], []
    pending = False
    for part in parts:
        p._require(type(part) is dict and part.get('type') in ('text', 'image_url'))
        if part['type'] == 'image_url':
            p._require(pending and type(part.get('image_url')) is dict)
            try:
                _, data = p._picture(part['image_url'].get('url'))
            except ValueError:
                p._require(False)
            previews.append(p._hash(data))
            pending = False
            continue
        p._require(not pending and isinstance(part.get('text'), str))
        obj = _object(part['text'])
        if 'preselected_category' in obj:
            categories.append(obj['preselected_category'])
        for name in ('primary_image_ref', 'image_ref'):
            if name in obj:
                p._require(set(obj) == {name})
                markers.append((name, obj[name]))
                pending = name == 'image_ref' or obj[name] not in refs
    p._require(not pending and markers == labels and previews == item.get('previewSha256')
               and categories == ([item['preselectedCategory']] if 'preselectedCategory' in item else []))


def _prepared_image(envelope, turn, step, body, previous, sources, old):
    """An edit already queued by the original client. No new image is submitted."""
    from services.receipt_inputs import _request_hash
    item = envelope['input']['procurement']['preparedContent']['steps'][-1]
    payload = body['payload']
    media = p._attachments(item, sources)
    p._require(media and body['mode'] == old.get('mode') == 'edit'
               and body['identity']['id'] == old['owner_id']
               and body['identity'].get('_trusted_source') == p._SOURCE
               and body['identity'].get('role') == 'admin'
               and _request_hash('edit', payload) == old['request_hash']
               and payload['_product_work'] == old.get('_product_work') == normalize_product_work(dict(
                   product_ref=envelope['product_ref'], step_ref=turn['step_ref'], fairness=envelope['fairness']))
               and payload['client_conversation_id'] == old.get('client_conversation_id') == envelope['client_conversation_id']
               and all(payload.get(k) == old.get(k) == previous[k] for k in p._CURSOR)
               and payload.get('retain_conversation') is True and payload.get('n') == 1 and not payload.get('mask')
               and payload.get('model') == envelope['image_model'] and payload.get('size') == envelope['image_size']
               and payload.get('upstream_model') == envelope['image_conversation_model'] and payload.get('quality') == 'high'
               and p._hash(payload['prompt'].encode()) == item['promptSha256']
               and [image[0] for image in payload['images']] == [data for _, _, data in media]
               and item['watermarkProfile'] in ('none', 'hair_accessory', 'balloon')
               and step == dict(stage='image', stepId=turn['step_id'], originalRequestId=turn['request_id'],
                                context=dict(sourceImageRef=media[0][0], poolWatermarkProfile=item['watermarkProfile'])))


def _prepared_original(envelope, turn, step, actual, previous, sources, position):
    # Older prompts differ from those for a new program. Bind the actual,
    # immutable submitted body and its database hash. The rules service only
    # names an existing turn, and cannot replace its messages or submit it.
    stage = turn.get('stage', 'procurement')
    p._require(step == dict(stage=stage, stepId=turn['step_id'], originalRequestId=turn['request_id'])
               and isinstance(actual, dict)
               and actual.get('client_request_id') == turn['request_id']
               and actual.get('client_conversation_id') == envelope['client_conversation_id']
               and actual.get('product_work') == normalize_product_work(dict(product_ref=envelope['product_ref'],
                   step_ref=turn['step_ref'], fairness=envelope['fairness']))
               and actual.get('model') == envelope['copy_model' if stage in ('attributes', 'copy') else 'text_model']
               and actual.get('thinking_effort', 'standard') == (
                   envelope['copy_effort'] if stage in ('attributes', 'copy') else 'standard')
               and all(actual.get(k) == previous[k] if previous else actual.get(k) in (None, '') for k in p._CURSOR)
               and isinstance(actual.get('messages'), list) and len(actual['messages']) == 1
               and isinstance(actual['messages'][0], dict) and actual['messages'][0].get('role') == 'user'
               and actual['messages'][0].get('content')
               and not any(actual.get(k) for k in ('supersedes_request_id', 'retry_unsent_request_id',
                                                     'completion_of', 'account_handoff')))
    if stage == 'gallery':
        item = envelope['input']['procurement']['preparedContent']['steps'][position - 1]
        _prepared_gallery(item, actual['messages'][0]['content'], sources)
    return actual


def _layout(owner, envelope):
    p._require(type(envelope) is dict)
    body = dict(envelope)
    if 'original_series_activation' in body:
        token = body.pop('original_series_activation')
        p._require(type(token) is str and re.fullmatch('[a-f0-9]{32}', token))
    if 'original_prefix' not in body:
        key = p._validate(owner, body)
        p._require(not _prepared_turns(body))
        return key, [], True
    prefix = body.pop('original_prefix')
    key = p._validate(owner, body)
    prepared = _prepared_turns(envelope)
    if prepared:
        p._require(type(prefix) is dict and set(prefix) == {'receipts', 'queued'} and prefix['queued'] is True
                   and type(prefix['receipts']) is list and len(prefix['receipts']) == len(prepared))
        return key, prefix['receipts'], True
    p._require(type(prefix) is dict and set(prefix) == {'receipts', 'queued'}
               and type(prefix['queued']) is bool and type(prefix['receipts']) is list
               and 0 < len(prefix['receipts']) <= len(body['procurement_turns']))
    complete = len(prefix['receipts']) == len(body['procurement_turns'])
    p._require(not (complete and prefix['queued']))
    p._require('original_series_activation' not in envelope or prefix['queued'] or complete)
    return key, prefix['receipts'], prefix['queued']


def _inputs(envelope, turn, step, sources, previous):
    p._require(type(step) is dict and step.get('stage') == 'procurement'
               and step.get('stepId') == turn['step_id'] and isinstance(step.get('prompt'), str)
               and step['prompt'].strip())
    content = [{'type': 'text', 'text': step['prompt']}]
    for label, mime, data in p._attachments(step, sources):
        content.extend([{'type': 'text', 'text': label}, {'type': 'image_url',
            'image_url': {'url': 'data:' + mime + ';base64,' + base64.b64encode(data).decode()}}])
    work = normalize_product_work({'product_ref': envelope['product_ref'], 'step_ref': turn['step_ref'],
                                   'fairness': envelope['fairness']})
    return {'client_request_id': turn['request_id'], 'client_conversation_id': envelope['client_conversation_id'],
            'model': envelope['text_model'], 'thinking_effort': 'standard', 'product_work': work,
            'messages': [{'role': 'user', 'content': content}],
            **({k: previous[k] for k in p._CURSOR} if previous else {})}


def _saved_reply(row, reported, entry, expected, prior, *, final, prepared=False):
    # A settled Content continuation also proves that the previous exact
    # answer was used as a parent. A standalone final still needs its marker.
    ended = seq.listing_text_ended(row)
    p._require(_saved_current_session_result(row)
               and procurement_acknowledged(row['content']) is not final
               and (ended or ('_upstream_terminal' not in row and (prepared or not final)))
               and row.get('_executing') is False and row.get('_turn_reserved') is False
               and not row.get('error_code') and not row.get('_original_result_observation')
               and all(isinstance(row.get(k), str) and row[k].strip() for k in p._CURSOR))
    p._require(reported == dict(provider='company_pool', requestId=entry['rid'], model=expected['model'],
                                clientConversationId=entry['client'], providerBindingId=row['provider_binding_id'],
                                providerAccountIdentity=row['provider_account_identity'],
                                providerConversationId=row['conversation_id'], currentParentMessageId=row['parent_message_id']))
    if prior:
        p._require(all(row[k] == prior[k] for k in p._CURSOR[:-1])
                   and row.get('_submission_parent_message_id') == prior['parent_message_id']
                   and row['parent_message_id'] != prior['parent_message_id'])
    stamp = row.get('finished_at')
    p._require(type(stamp) in (float, int) and 0 < stamp <= time.time())
    entry.update(savedAt=datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
                 proof=p._proof(row, 'text'))
    if not ended:
        entry['legacy_parent' if prepared else 'legacy_ack'] = True


def _read_original(store, db, owner, key, turn, pending, *, series=None):
    from services.text_task_service import TextTaskService
    rid = turn['request_id']
    if turn.get('stage') == 'image':
        from services.task_store import original_send_uncertain
        old = store.read_receipt(db, 'image', owner, rid)
        p._require(pending and old and old.get('owner_id') == owner and old.get('id') == rid
                   and old.get('_source') == p._SOURCE and old.get('_product_work_key') == key
                   and not old.get('_listing_program') and old.get('status') == 'queued'
                   and old.get('binding_status') == 'bound' and old.get('_input_ref') and old.get('request_hash')
                   and not any(old.get(k) for k in ('_send_hold','_recovery_paused','_completion','_completion_of',
                                                   '_retired_image_handoff','_image_quota_failover','upstream_unfinished')))
        p._require(not _in_flight(old) and not original_send_uncertain('image', old),
                   'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT')
        return old, old['request_hash']
    old = store.read_receipt(db, 'text', owner, rid)
    p._require(old and old.get('request_id') == rid and old.get('_source') == p._SOURCE
               and old.get('_product_work_key') == key and not old.get('_listing_program')
               and old.get('_listing_first') == series and not old.get('_send_hold') and not old.get('_recovery_paused')
               and not old.get('_text_account_handoff') and not old.get('_image_quota_failover')
               and not old.get('_supersedes_request_id') and not old.get('_superseded_by_request_id'))
    permit = store.runtime(db, _scope_key(rid))
    if series:
        expected = dict(state='activated_series', owner=owner, request_id=rid) if rid == series else None
        p._require(permit == expected)
    elif permit is not None:
        # Original intake spends this one-use permission in the same commit
        # as the text receipt. It does not authorize another registration.
        # Older tombstones omit the owner, so require the one physical row.
        p._require(permit == {'state': 'consumed', 'request_id': rid}
                   and db.execute('SELECT owner FROM requests WHERE id=? LIMIT 2', (rid,)).fetchall() == [(owner,)])
    if pending:
        if _in_flight(old):
            p._require(False, 'LISTING_PROGRAM_ORIGINAL_IN_FLIGHT')
        p._require(TextTaskService._queued_read_snapshot(old) and not old.get('upstream_submission_started')
                   and not any(old.get(field) for field in ('content', 'result', '_upstream_terminal',
                                                            '_original_result_observation', '_recovery_claimed_at')))
    match = db.execute('SELECT request_hash FROM requests WHERE owner=? AND id=?', (owner, rid)).fetchone()
    p._require(match and match[0] and isinstance(old.get('_input_ref'), str) and old['_input_ref'])
    return old, match[0]


def _group_inputs(store, owner, envelope, originals, sources):
    """Prove the activated group before exchanging its unstarted reservations.

    A queued tail has no pending series advancement. Used templates may have
    been unlinked, but their exact bodies must still match the original hash.
    """
    turns = envelope['procurement_turns']
    ids = [t['request_id'] for t in turns]
    head = originals[0][0]
    entries, files = head.get('_listing_series'), head.get('_listing_inputs')
    p._require(len(ids) >= 2 and head.get('_listing_activation') ==
               dict(state='prepared', activation_id=envelope['original_series_activation'],
                    product_ref=envelope['product_ref'], request_ids=ids)
               and type(entries) is list and len(entries) == len(ids)
               and all(type(r) is list and len(r) == 2 and r[0] == rid for r, rid in zip(entries, ids))
               and type(files) is list and len(files) == len(ids) - 1
               and all(isinstance(f, str) and f for f in files)
               and len(set(files + [row['_input_ref'] for row, _ in originals])) == len(files) + len(originals))
    templates = []
    for i, turn in enumerate(turns):
        if i < len(originals):
            row = originals[i][0]
            p._require(row.get('_listing_first') == ids[0] and type(row.get('_listing_index')) is int
                       and row['_listing_index'] == i and row.get('_listing_more') is (i + 1 < len(ids))
                       and not row.get('_listing_replacement'))
            actual = store.load_input(row['_input_ref'])
            body = (seq.used_template(actual, envelope['client_conversation_id'], entries[i][1]) if i else actual)
        else:
            body = store.load_input(files[i-1])
        p._require(isinstance(body, dict) and body.get('client_request_id') == ids[i]
                   and text_request_hash(body) == entries[i][1]
                   and body.get('product_work') == {'product_ref': envelope['product_ref'],
                                                    'step_ref': turn['step_ref'], 'fairness': envelope['fairness']}
                   and body.get('client_conversation_id') == envelope['client_conversation_id']
                   and body.get('model') == envelope['text_model'] and body.get('thinking_effort') == 'standard')
        templates.append(body)
    seq._validate(owner, templates, p._SOURCE)
    # Every later round has already been signed with its own images.
    # Compare the label, content type and bytes before transferring ownership.
    media = {(ref, mime, sha) for (ref, _), (sha, mime, _) in sources.items()}
    from services.original_procurement import _input_identity
    for template in templates:
        p._require(all(tuple(image) in media for image in _input_identity(template)['images']))


def _selected_reservations(original, count):
    p._require(type(count) is int and 1 <= count <= len(original))
    return [original[0]] if count == 1 else [*original[:count-1], original[-1]]


def original_group_turn(store, state, envelope, position, body):
    """Register the exact frozen turn, with only its already verified live cursor."""
    with store.connect() as db:
        first = store.read_receipt(db, 'text', state['owner'], state['id'])
    p._require(first and first.get('_listing_program') == state['id']
               and first.get('_listing_activation', {}).get('activation_id') == envelope['original_series_activation'])
    selected = state.get('queued_selection') == 'image-search-v2'
    if selected:
        original, active = envelope['procurement_turns'], state['procurement_turns']
        p._require(active == _selected_reservations(original, len(active))
                   and state.get('adopted_first') is True and 'original_prefix' not in envelope
                   and state['turns'][0].get('original_descriptor_digest')
                   and 0 < position < len(active) and active[position]['request_id'] == body['client_request_id'])
        if position == len(active)-1:
            position = len(original)-1
    entry = first['_listing_series'][position]
    template = store.load_input(first['_listing_inputs'][position-1])
    # A proved account handoff may change the physical client. Compare with
    # the frozen logical client before applying that physical cursor.
    logical = {k: v for k, v in body.items() if k not in p._CURSOR}
    logical['client_conversation_id'] = state['client']
    p._require(type(template) is dict and entry == [body['client_request_id'], text_request_hash(template)])
    # The activated group still owns its signed reservation. Only a question
    # rederived from the selected plan may replace its unsent message parts.
    actual = {**template, 'messages': body['messages']} if selected else template
    p._require(_same_initial_request(actual, logical))
    return {**actual, 'client_conversation_id': body['client_conversation_id'],
            **{k: body[k] for k in p._CURSOR}}


def _matches_request_parent(old, expected, first_saved):
    parent = old.get('request_parent_message_id', '')
    if parent == expected.get('parent_message_id', ''):
        return True
    # For a new conversation the provider generates a UUID when constructing
    # the upstream POST. Only the stored first reply can prove such a root.
    # A queued request or any continuation must keep the exact submitted cursor.
    return (first_saved and not any(expected.get(k) for k in p._CURSOR)
            and p._id(parent) and parent == old.get('_submission_parent_message_id')
            and parent not in (old.get('parent_message_id'), old.get('request_message_id')))


def _attached(prior, owner, digest):
    p._require(prior.get('owner') == owner and prior.get('digest') == digest and prior.get('adopted_first') is True)
    return p._view(prior)


def _previous_edits(store, db, owner, envelope, prepared):
    if not prepared or prepared[-1]['stage'] != 'image':
        return []
    item = envelope['input']['procurement']['preparedContent']['steps'][-1]
    base = item['taskId'].split(':retry:')[0]
    rows = []
    for attempt, uid in enumerate(item.get('priorImageAttempts', ()), 1):
        rid = base if attempt == 1 else base + ':retry:' + str(attempt)
        member = dict(kind='image', owner=owner, request_id=rid, step_ref='direct-listing.content.image:' + uid)
        rows.append((member, store.read_receipt(db, 'image', owner, rid)))
    return rows


def _check_edits(store, parent, earlier, turn, current, previous):
    """Older local preparation failures never consumed a conversation turn."""
    from services.product_work import _same_frozen_image_attempt_input
    from services.task_store import proven_unsent_image_failure
    member = dict(kind='image', owner=parent['owner'], request_id=turn['request_id'], step_ref=turn['step_ref'])
    now = time.time()
    sequence = previous.get('_sequence')
    for old_member, old in earlier:
        p._require(old and not old.get('_listing_program') and old.get('binding_status') == 'bound'
                   and old.get('parent_message_id') == previous.get('parent_message_id')
                   and type(sequence) is int and type(old.get('_sequence')) is int
                   and type(current.get('_sequence')) is int and sequence < old['_sequence'] < current['_sequence']
                   and old.get('_turn_reserved') is False and proven_unsent_image_failure(old, now)
                   and (old.get('_upstream_call_count') is None or
                        (type(old['_upstream_call_count']) is int and old['_upstream_call_count'] == 0))
                   and not old.get('_retired_image_handoff') and not old.get('_image_quota_failover')
                   and _same_frozen_image_attempt_input(store, parent, old_member, old, member, current))
        sequence = old['_sequence']


def adopt(store, owner, envelope, rules):
    from services.text_task_service import TextTaskService
    key, reported, queued = _layout(owner, envelope)
    record = p._PROGRAM + key
    fingerprint = p._digest(envelope)
    turns = envelope['procurement_turns']
    prepared = _prepared_turns(envelope)
    existing = (turns + prepared)[:len(reported) + int(queued)]

    series = envelope['program_id'] if 'original_series_activation' in envelope else None

    def snapshot(db):
        return [_read_original(store, db, owner, key, t, i == len(reported), series=series)
                for i, t in enumerate(existing)]

    with store.connect() as db:
        db.execute('BEGIN')
        prior = store.runtime(db, record)
        if prior:
            return _attached(prior, owner, fingerprint)
        originals = snapshot(db)
        earlier = _previous_edits(store, db, owner, envelope, prepared)
        if earlier:
            product = store.runtime(db, key)
    sources = p._sources(envelope['media'])
    if series:
        try:
            _group_inputs(store, owner, envelope, originals, sources)
        except (OSError, IndexError, TypeError, ValueError, KeyError) as exc:
            from services.work_lifecycle import WorkLifecycleError
            raise WorkLifecycleError('LISTING_PROGRAM_CONFLICT') from exc

    # The only external computation is a pure replay of each frozen instruction.
    # The caller's cursor never supplies AI content or overrides saved results.
    job = envelope['input']['content']
    state = dict(id=envelope['program_id'], owner=owner, ref=envelope['product_ref'],
                 origin=dict(source_job_id=job['jobId'], source_run_id=job['runId'],
                             source_payload_hash=job['payloadHash']),
                 procurement_turns=turns, client=envelope['client_conversation_id'],
                 fairness=envelope['fairness'], token=secrets.token_hex(16), adopted_first=True,
                 status='waiting' if queued else 'ready', turns=[], digest=fingerprint)
    answers = []
    descriptors = []
    previous = None
    outputs = set()
    for i, (turn, (old, stored_hash)) in enumerate(zip(existing, originals, strict=True)):
        result = rules('next', p._evidence(store, state, envelope, list(answers), p._now()))
        p._require(type(result) is dict and result.get('state') == 'next')
        step = result.get('step')
        actual = store.load_input(old['_input_ref'])
        if turn.get('stage') == 'image':
            _prepared_image(envelope, turn, step, actual, previous, sources, old)
            if earlier:
                p._require(product and product.get('owner') == owner and product.get('key') == key)
                _check_edits(store, product, earlier, turn, old, previous)
            state['turns'].append(dict(kind='image', rid=turn['request_id'], step=turn['step_id'],
                stage='image', step_ref=turn['step_ref'], client=state['client'], descriptor_digest=p._digest(step),
                prepared_input_hash=stored_hash))
            if earlier:
                state['turns'][-1]['prior_image_members'] = [member for member, _ in earlier]
            descriptors.append(step)
            continue
        expected = (_prepared_original(envelope, turn, step, actual, previous, sources, i) if prepared
                    else _inputs(envelope, turn, step, sources, previous))
        p._require(old.get('_product_work') == expected['product_work']
                   and old.get('client_conversation_id') == state['client']
                   and old.get('model') == expected['model']
                   and _matches_request_parent(old, expected, i == 0 and bool(reported))
                   and (i < len(reported) or not previous or all(old.get(k) == previous[k] for k in p._CURSOR))
                   and (prepared or _same_initial_request(actual, expected))
                   and TextTaskService._submission_identity(owner, actual) == (turn['request_id'], stored_hash))
        entry = dict(kind='text', rid=turn['request_id'], step=turn['step_id'], step_ref=turn['step_ref'],
                     stage=turn.get('stage', 'procurement'), client=state['client'], descriptor_digest=p._digest(step))
        if prepared:
            entry['prepared_input_hash'] = stored_hash
        if i < len(reported):
            _saved_reply(old, reported[i], entry, expected, previous, final=bool(prepared) or i + 1 == len(turns),
                         prepared=bool(prepared))
            if i == 0 and old.get('request_parent_message_id'):
                outputs.add(old['request_parent_message_id'])
            p._require(old['parent_message_id'] not in outputs)
            outputs.add(old['parent_message_id'])
            answers.append(dict(stepId=entry['step'], descriptor=step, savedAt=entry['savedAt'], result=old['content']))
        state['turns'].append(entry)
        descriptors.append(step)
        previous = old

    state['input'] = store.save_input(envelope, listing_media=True)
    try:
        for entry, step in zip(state['turns'], descriptors, strict=True):
            entry['descriptor'] = store.save_input(step)
        with store.transaction() as db:
            prior = store.runtime(db, record)
            if prior:
                return _attached(prior, owner, fingerprint)
            # A claim, late result, transfer, control, or a different tail
            # during calculation invalidates the whole comparison.
            p._require(snapshot(db) == originals)
            parent = store.runtime(db, key)
            if earlier:
                p._require(parent == product and _previous_edits(store, db, owner, envelope, prepared) == earlier)
            p._require(parent and parent.get('key') == key and parent.get('owner') == owner
                       and parent.get('source') == p._SOURCE
                       and ((parent.get('state') == 'active' and parent.get('slot_held') is True)
                            or (not reported and parent.get('state') == 'queued' and parent.get('slot_held') is False
                                and not admission_control(parent)['slot_held']))
                       and parent.get('outcome') is None
                       and parent.get('results_saved') is False and parent.get('cleanup_pending') is False
                       and not parent.get('archive_keys') and not parent.get('retired_sessions')
                       and parent.get('fairness') == envelope['fairness']
                       and admission_control(parent)['state'] == 'active'
                       and ('admission_control' not in parent or parent['admission_control'] == admission_control(parent))
                       and not parent.get('_listing_program')
                       and parent.get('_listing_series') == (series if len(existing) < len(turns) else None)
                       and store.runtime(db, seq._PREFIX + key) is None
                       and not store.runtime(db, _group_scope(owner, envelope['product_ref']))
                       and parent.get('members') == p._program_members(state)
                       and not parent.get('_quota_pending') and not parent.get('_retired_image_pending')
                       and (parent.get('active_session') is None or
                            (isinstance(parent['active_session'], dict)
                             and all(current_product_session(parent, row) for row, _ in originals))))
            reservation = p._reservation(owner, envelope['product_ref'], envelope['program_id'])
            for turn in turns[len(existing):]:
                rid = turn['request_id']
                expected = seq._child(owner, series) if series else None
                p._require(store.runtime(db, _scope_key(rid)) == expected
                           and not db.execute('SELECT 1 FROM requests WHERE id=? LIMIT 1', (rid,)).fetchone())
                store.set_runtime(db, _scope_key(rid), reservation)
            if series:
                parent.pop('_listing_series', None)
            parent['_listing_program'] = state['id']
            if reported:
                # These are retained historical parents, not live model turns.
                # Keep ownership and queue order; only an actual new claim can
                # take a physical place. A ready ACK has no account reservation.
                parent['admission_control'] = {**admission_control(parent), 'slot_held': False}
            store.set_runtime(db, key, parent)
            for entry, (old, _) in zip(state['turns'], originals, strict=True):
                old['_listing_program'] = state['id']
                store.write_receipt(db, entry['kind'], owner, entry['rid'], old)
            if queued:
                store.set_runtime(db, record, state)
            else:
                p._notify(store, db, key, state)
        return p._view(state)
    finally:
        p._clean(store, state['input'], record, 'input')
        for entry in state['turns']:
            if 'descriptor' in entry:
                p._clean(store, entry['descriptor'], record, 'descriptor')


def selected_message(envelope, sources, step):
    """The first send and any later reconstruction display identical labels."""
    slot = envelope['procurement_turns'][0]
    message, = _inputs(envelope, slot, step, sources, None)['messages']
    p._format_chat_parts(message['content'], step)
    return message


def _first_not_sent(row):
    from services.task_store import _has_send_evidence
    return (row.get('_submission_started') is False and not _has_send_evidence(row)
            and not row.get('_supersedes_request_id') and not row.get('result_file_ids')
            and not row.get('result_sediment_ids') and row.get('_upstream_call_count') in (0, None)
            and not any(row.get(field) is not None for field in (
                'recovery_claim_id', 'recovery_claimed_at', 'recovery_lease_until',
                '_recovery_claim_id', '_recovery_claim_until')))


def selected_first_input(admission, context, row, body):
    """Choose once under the actual first claim, before any external send.

    The registered request, its input file, all reservations and original plan
    remain immutable. Only the execution copy and its answer descriptors use
    the calculator's view of the original search. No historical prefix may
    enter this transition.
    """
    from services.content_filter import check_request

    store, owner, rid = admission.store, context.owner, context.request_id
    key = row.get('_product_work_key')
    if (not key or row.get('_listing_program') != rid or row.get('_source') != p._SOURCE
            or not (row.get('_product_work') or {}).get('step_ref', '').endswith(':source-facts-batch:1')):
        return body
    with store.connect() as db:
        db.execute('BEGIN')
        state = store.runtime(db, p._PROGRAM + key)
        if not state or state.get('adopted_first') is not True:
            return body
        parent = store.runtime(db, key)

    head, = state['turns']
    selected = state.get('queued_selection')
    p._require(('original_descriptor' in head) == ('original_descriptor_digest' in head) == bool(selected))
    if not selected and not _first_not_sent(row):
        return body
    p._require(state['owner'] == owner and state['id'] == head['rid'] == rid and state['status'] == 'waiting'
               and head['stage'] == 'procurement' and head['step'] == 'source-facts-batch:1'
               and 'proof' not in head and 'prepared_input_hash' not in head and not head.get('quota_ids')
               and not any(k in state for k in ('previous_procurement', 'market', 'output')))
    envelope = store.load_input(state['input'])
    p._require(p._digest(envelope) == state['digest'] and envelope['program_id'] == rid
               and envelope['product_ref'] == state['ref'] and envelope['fairness'] == state['fairness'])
    original = envelope['procurement_turns']
    if not selected:
        proc = envelope['input'].get('procurement', {})
        screen = proc.get('initialScreen') or {}
        if (len(original) < 2 or 'original_prefix' in envelope or 'preparedContent' in proc
                or screen.get('skuScope') not in (None, 'image-search-v1')
                or not any(link.get('search_sku_ids') for link in screen.get('search', {}).get('candidates', []))):
            return body
    first = store.load_input(head.get('original_descriptor', head['descriptor']))
    p._require(p._digest(first) == head.get('original_descriptor_digest', head['descriptor_digest']))
    sources = p._sources(envelope['media'])
    p._require(_same_initial_request(body, _inputs(envelope, original[0], first, sources, None)))
    if selected:
        step = store.load_input(head['descriptor'])
        p._require(selected == 'image-search-v2' and p._digest(step) == head['descriptor_digest'])
        count = len(state['procurement_turns'])
    else:
        p._require(state['procurement_turns'] == original and admission.listing_executor is not None)
        request = p._evidence(store, state, envelope, [], p._now())
        result = admission.listing_executor.rules('next', {**request, 'queuedSelection': 'image-search-v2'})
        if result == {'state': 'unchanged'}:
            return body
        p._require(type(result) is dict and result.get('state') == 'next'
                   and result.get('originalTurns') == len(original))
        step, count = result['step'], result['selectedTurns']
    active = _selected_reservations(original, count)
    messages = [selected_message(envelope, sources, step)]
    check_request(step['prompt'])
    # The potentially large plan and the local calculation never occupy the
    # writer. Recheck the exact live claim, admission, ownership and every
    # remaining reservation in the same transaction as the choice.
    with store.transaction() as db:
        current = store.read_receipt(db, 'text', owner, rid)
        stored_hash, = db.execute('SELECT request_hash FROM requests WHERE owner=? AND id=?', (owner, rid)).fetchone()
        p._require(current and current.get('status') == 'running' and current.get('_claim_id') == context.claim
                   and current.get('_executing') is True and current.get('_claim_until', 0) > admission.clock()
                   and (stored_hash, current.get('_input_ref')) == context._prepared_input_identity
                   and _first_not_sent(current)
                   and store.runtime(db, key) == parent and store.runtime(db, p._PROGRAM + key) == state
                   and parent.get('members') == p._program_members(state) and admission_control(parent)['slot_held']
                   and p.current_waiting_text(store, db, owner, rid, current))
        permit = p._reservation(owner, state['ref'], rid)
        for turn in original[1:]:
            request_id = turn['request_id']
            p._require(store.runtime(db, _scope_key(request_id)) == permit
                       and not db.execute('SELECT 1 FROM requests WHERE id=? LIMIT 1', (request_id,)).fetchone())
        if selected:
            p._require(state['procurement_turns'] == active)
        else:
            head.update(original_descriptor=head['descriptor'], original_descriptor_digest=head['descriptor_digest'],
                        descriptor=store.save_input(step), descriptor_digest=p._digest(step))
            state.update(queued_selection='image-search-v2', procurement_turns=active)
            store.set_runtime(db, p._PROGRAM + key, state)
    return {**body, 'messages': messages}
