"""Trusted all-store acknowledgment against synthetic original product work."""
import base64
import hashlib
import pytest
from services.product_work import _key
from services.work_lifecycle import WorkLifecycleError
from test.test_product_work import runtime, IDENTITY

FAIR = {'organization_id': 'org', 'subject_id': 'actor', 'root_workflow_id': 'root'}
SHA = hashlib.sha256(b'original-main').hexdigest()


def attach_input(store, db, member, row):
    from services.receipt_inputs import text_request_hash, _request_hash
    rid=member['request_id']; work=row['_product_work']
    if member['kind']=='text':
        body={'client_request_id':rid,'product_work':work,'messages':[{'role':'user','content':'synthetic'}]}
        digest=text_request_hash(body)
        db.execute('UPDATE requests SET request_hash=? WHERE owner=? AND id=?',(digest,'owner',rid))
    else:
        payload={'_product_work':work,'prompt':'synthetic'}
        body={'identity':{'id':'owner'},'mode':'edit','payload':payload}
        row['request_hash']=_request_hash('edit',payload)
    row['_input_ref']=store.save_input(body)
    store.write_receipt(db,member['kind'],'owner',rid,row)


def setup_work(runtime, skipped=False, *, provider_failure=True):
    service, lifecycle, store, _, _, _, add = runtime
    common = {'upstream_unfinished': False, '_executing': False, '_turn_reserved': False}
    add('image', kind='image', step='direct-listing.content.image:image',
        **common, upstream_outcome='generated', binding_status='bound', result_file_ids=['file'], request_hash='fixture',
        data=[{'b64_json': base64.b64encode(b'original-main').decode(), 'revised_prompt':'temporary'}])
    if skipped and not provider_failure:
        add('copy',step='direct-listing.content.copy:copy',content='saved copy',**common)
    reviews=[]
    for i in range(5 if skipped else 1):
        if i and not provider_failure:
            add(f'image{i}',kind='image',step=f'direct-listing.content.image:image{i}',**common,
                upstream_outcome='generated',binding_status='bound',result_file_ids=[f'file{i}'],
                request_hash='fixture',data=[{'b64_json':base64.b64encode(f'image{i}'.encode()).decode()}])
        rid = f'00000000-0000-4000-8000-{i:012d}'; reviews.append(rid)
        add(rid, step='direct-listing.content.main-image-review:' + rid,
            **common, content='saved review')
    if skipped and provider_failure:
        add('terminal-failure', status='failed', upstream_outcome='failed', **common)
    key = _key('internal:listing', 'owner', 'P')
    with store.transaction() as db:
        parent = store.runtime(db, key); parent['fairness'] = FAIR; store.set_runtime(db, key, parent)
        for member in parent['members']:
            row=store.read_receipt(db, member['kind'], 'owner', member['request_id'])
            row['_product_work']['fairness'] = FAIR
            attach_input(store, db, member, row)
    service.close(IDENTITY, 'P', outcome='failed' if skipped else 'completed')
    for _ in range(20):
        if not lifecycle.process_one(): break
    request = dict(product_ref='P', expected_version=1, fairness=FAIR,
                   state='skipped' if skipped else 'completed', originals=[] if skipped else [SHA],
                   skip_reason='DIRECT_LISTING_MAIN_IMAGE_REVIEW_REPAIR_EXHAUSTED' if skipped else None,
                   review_request_ids=reviews if skipped else None)
    return service, store, key, request


def test_completed_preserves_image_and_is_idempotent(runtime):
    service,store,key,req=setup_work(runtime)
    assert service.deliver(IDENTITY, **req) == {'product_ref':'P','version':1,'released':True}
    assert service.deliver(IDENTITY, **req)['released']
    with store.connect() as db:
        assert store.read_receipt(db,'image','owner','image')['data'][0]['b64_json'] == base64.b64encode(b'original-main').decode()
        assert 'content' not in store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
    with pytest.raises(WorkLifecycleError): service.resume(IDENTITY, 'P', 1)
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY, **{**req,'originals':['a'*64]})


def test_all_saved_reviews_can_close_after_bodies_are_retired(runtime):
    # All provider calls succeeded. Only the review decision rejected the images.
    service,store,key,req=setup_work(runtime,skipped=True,provider_failure=False)
    with store.connect() as db:
        before=service._members(db,store.runtime(db,key))
        names=[r['_input_ref'] for m,r in before]
        assert len([m for m,r in before if m['kind']=='image'])==5
        assert len([m for m,r in before if m['kind']=='text'])==6
    proof=service.deliver(IDENTITY, **req)
    assert proof['released'] and service.deliver(IDENTITY,**req)==proof
    assert not any((store.input_dir/name).exists() for name in names)
    with store.connect() as db:
        parent=store.runtime(db,key)
        members=service._members(db,parent)
        assert all('content' not in r for m,r in members if m['kind']=='text')
        assert all(r['data'][0]['b64_json'] for m,r in members if m['kind']=='image')
        assert not service._reasons(db,parent,members)
        # Neither a stale receipt nor a different set of reviews proves a skip.
        import copy
        for change in ({'product_ref':'other'}, {'expected_version':2}, {'fairness':{}},
                       {'state':'completed'}, {'review_request_ids':req['review_request_ids'][1:]},
                       {'skip_reason':'unrelated'}):
            altered=copy.deepcopy(parent)
            altered['work_delivery']['request'].update(change)
            assert 'PRODUCT_WORK_FAILURE_REQUIRED' in service._reasons(db,altered,members)
        for field,value in (('upstream_outcome','unknown'),('_submission_started',False),('_upstream_terminal',False)):
            changed=copy.deepcopy(members)
            next(r for m,r in changed if m['kind']=='text')[field]=value
            assert 'PRODUCT_WORK_FAILURE_REQUIRED' in service._reasons(db,parent,changed)
    final=service.get(IDENTITY,'P')
    assert final['state']=='failed' and not final['slot_held'] and not final['blocked_reasons']


@pytest.mark.parametrize('change',['missing_copy','missing_review','missing_image_ids','changed_order'])
def test_business_skip_does_not_authorize_early_retirement(runtime,change):
    service,store,key,req=setup_work(runtime,skipped=True,provider_failure=False)
    with store.transaction() as db:
        members=service._members(db,store.runtime(db,key))
        if change=='changed_order':
            req['review_request_ids'].reverse()
        else:
            rid={'missing_copy':'copy','missing_review':req['review_request_ids'][0],'missing_image_ids':'image'}[change]
            member,row=next((m,r) for m,r in members if m['request_id']==rid)
            row.pop('result_file_ids' if change=='missing_image_ids' else 'content')
            store.write_receipt(db,member['kind'],'owner',rid,row)
    with pytest.raises(WorkLifecycleError):
        service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert not store.runtime(db,key).get('material_released')
        assert all((store.input_dir/r['_input_ref']).exists() for m,r in members)


def test_failed_exhausted_requires_all_ordered_reviews(runtime):
    service,store,key,req=setup_work(runtime,skipped=True)
    for bad in (req['review_request_ids'][:-1], list(reversed(req['review_request_ids'])), ['other']):
        with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY, **{**req,'review_request_ids':bad})
    with store.connect() as db:
        before = [r['_input_ref'] for _,r in service._members(db,store.runtime(db,key))]
    assert service.deliver(IDENTITY, **req)['released']
    assert not any((store.input_dir/name).exists() for name in before)


@pytest.mark.parametrize('change', ['owner','fairness','version','sha','inflight','unknown'])
def test_mismatch_and_unresolved_fail_closed(runtime, change):
    service,store,key,req=setup_work(runtime)
    identity=IDENTITY
    if change=='owner': identity={**IDENTITY,'id':'other'}
    if change=='fairness': req={**req,'fairness':{**FAIR,'organization_id':'other'}}
    if change=='version': req={**req,'expected_version':2}
    if change=='sha': req={**req,'originals':['a'*64]}
    if change in ('inflight','unknown'):
        with store.transaction() as db:
            row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
            row.update(**({'_executing':True} if change=='inflight' else {'upstream_outcome':'unknown'}))
            store.write_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000',row)
    with pytest.raises(WorkLifecycleError): service.deliver(identity,**req)
    with store.connect() as db: assert 'content' in store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')


def test_mixed_batch_24_products_keeps_incomplete_and_releases_terminal(runtime):
    service, lifecycle, store, _, calls, _, add = runtime
    requests=[]
    for i in range(24):
        product=f'product-{i}'
        state=('completed','skipped','active','unknown')[i%4]
        common={'upstream_unfinished':False,'_executing':False,'_turn_reserved':False}
        image=f'image-{i}'
        add(image, kind='image', product=product, step='direct-listing.content.image:'+image,
            **common, upstream_outcome='generated', binding_status='bound', result_file_ids=['file'], request_hash='fixture',
            data=[{'b64_json':base64.b64encode(b'original-main').decode()}])
        ids=[]
        for j in range(5 if state=='skipped' else 1):
            rid=f'{i:08x}-0000-4000-8000-{j:012d}'; ids.append(rid)
            add(rid, product=product, step='direct-listing.content.main-image-review:'+rid,
                **common, content='synthetic saved review')
        if state=='skipped':
            add(f'failed-{i}', product=product, status='failed', upstream_outcome='failed', **common)
        if state=='unknown':
            add(f'unknown-{i}', product=product, status='unknown', **common)
        key=_key('internal:listing','owner',product)
        with store.transaction() as db:
            parent=store.runtime(db,key); parent['fairness']=FAIR; store.set_runtime(db,key,parent)
            for member in parent['members']:
                row=store.read_receipt(db,member['kind'],'owner',member['request_id'])
                row['_product_work']['fairness']=FAIR
                attach_input(store,db,member,row)
        if state in ('completed','skipped'):
            service.close(IDENTITY,product,outcome='failed' if state=='skipped' else 'completed')
        req=dict(product_ref=product,expected_version=1,fairness=FAIR,
                 state='skipped' if state=='skipped' else 'completed', originals=[] if state=='skipped' else [SHA],
                 skip_reason='DIRECT_LISTING_MAIN_IMAGE_REVIEW_REPAIR_EXHAUSTED' if state=='skipped' else None,
                 review_request_ids=ids if state=='skipped' else None)
        requests.append((state,req,ids))
    for _ in range(100):
        if not lifecycle.process_one(): break
    before_calls=len(calls)
    counts={'released':0,'retained':0}
    for state,req,ids in requests:
        if state in ('completed','skipped'):
            with store.connect() as db:
                parent=store.runtime(db,_key('internal:listing','owner',req['product_ref']))
                refs=[row['_input_ref'] for _,row in service._members(db,parent)]
            assert service.deliver(IDENTITY,**req)['released']; counts['released']+=1
            assert not any((store.input_dir/ref).exists() for ref in refs)
        else:
            with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
            with store.connect() as db:
                assert store.read_receipt(db,'text','owner',ids[0])['content']=='synthetic saved review'
            counts['retained']+=1
    assert counts=={'released':12,'retained':12}
    assert len(calls)==before_calls  # cleanup never starts an archive operation


def test_retry_finishes_committed_pending_without_changing_original(runtime, monkeypatch):
    import os
    from services import listing_media
    service,store,key,req=setup_work(runtime)
    assert service.deliver(IDENTITY,**req)['released']
    name=store.save_input({'synthetic':'retired-after-commit'})
    with store.input_directory() as folder:
        info=list(listing_media._identity(listing_media._stat(folder,name)))
    with store.transaction() as db:
        parent=store.runtime(db,key); parent['work_delivery']['pending']={name:info}
        store.set_runtime(db,key,parent)
    real_unlink=os.unlink
    def stop(target,*args,**kwargs):
        if target==name: raise OSError('interrupted')
        return real_unlink(target,*args,**kwargs)
    with monkeypatch.context() as m:
        m.setattr(os,'unlink',stop)
        with pytest.raises(WorkLifecycleError, match='LISTING_DELIVERY_CLEANUP_PENDING'): service.deliver(IDENTITY,**req)
    assert (store.input_dir/name).exists()
    assert service.deliver(IDENTITY,**req)['released']
    assert not (store.input_dir/name).exists()
    with store.connect() as db:
        assert store.read_receipt(db,'image','owner','image')['data'][0]['b64_json']==base64.b64encode(b'original-main').decode()


def test_original_input_corruption_never_releases_other_text(runtime):
    service,store,key,req=setup_work(runtime,skipped=True)
    with store.connect() as db:
        parent=store.runtime(db,key)
        rows=service._members(db,parent)
    target=store.input_dir/rows[0][1]['_input_ref']
    target.write_bytes(b'{}')
    with pytest.raises((WorkLifecycleError, ValueError)):
        service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',req['review_request_ids'][0])['content']=='saved review'
        assert not store.runtime(db,key).get('material_released')


def test_committed_file_deletion_interruption_retries_same_work(runtime, monkeypatch):
    import os
    service,store,key,req=setup_work(runtime,skipped=True)
    with store.connect() as db:
        parent=store.runtime(db,key)
        refs=[row['_input_ref'] for _,row in service._members(db,parent)]
    real_unlink=os.unlink
    def stop(target,*args,**kwargs):
        if target==refs[-1]: raise OSError('interrupted')
        return real_unlink(target,*args,**kwargs)
    with monkeypatch.context() as m:
        m.setattr(os,'unlink',stop)
        with pytest.raises(WorkLifecycleError, match='LISTING_DELIVERY_CLEANUP_PENDING'): service.deliver(IDENTITY,**req)
    assert (store.input_dir/refs[-1]).exists()
    assert service.deliver(IDENTITY,**req)['released']
    assert not any((store.input_dir/ref).exists() for ref in refs)


@pytest.mark.parametrize('skipped',[False,True])
def test_backup_after_work_delivery_preserves_original_image(runtime, tmp_path, monkeypatch, skipped):
    import io, sqlite3, shutil, tarfile
    from services import backup_service
    service,store,key,req=setup_work(runtime,skipped=skipped)
    assert service.deliver(IDENTITY,**req)['released']
    dest=tmp_path/'snapshot'; dest.mkdir()
    with sqlite3.connect(store.path) as source, sqlite3.connect(dest/'text_tasks.sqlite3') as copy:
        source.backup(copy)
    shutil.copytree(store.input_dir,dest/'text_tasks_inputs')
    monkeypatch.setattr(backup_service,'DATA_DIR',dest)
    monkeypatch.setattr(backup_service,'IMAGE_INDEX_FILE',dest/'absent-index')
    data=backup_service.BackupService()._build_backup_archive({'include':{'image_tasks':True}},trigger='test')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as bundle:
        restored=tmp_path/'restored'; restored.mkdir()
        (restored/'tasks.sqlite3').write_bytes(bundle.extractfile('data/text_tasks.sqlite3').read())
    from services.task_store import TaskStore
    with sqlite3.connect(restored/'tasks.sqlite3') as db:
        image=TaskStore.read_receipt(db,'image','owner','image')
    assert base64.b64decode(image['data'][0]['b64_json'])==b'original-main'


def test_other_owner_input_reference_prevents_retirement(runtime):
    import json
    service,store,key,req=setup_work(runtime)
    with store.transaction() as db:
        original=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('other','other','hash',json.dumps({
            'status':'queued','_input_ref':original['_input_ref']})))
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',original['request_id'])['content']=='saved review'


def test_http_delivery_requires_internal_listing_and_rejects_extra_fields(runtime, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api import product_works
    service,store,key,req=setup_work(runtime)
    monkeypatch.setattr(product_works,'require_identity',lambda *a,**k: IDENTITY)
    monkeypatch.setattr(product_works,'get_product_work_service',lambda: service)
    app=FastAPI(); app.include_router(product_works.create_router()); client=TestClient(app)
    body={k:v for k,v in req.items() if v is not None}
    assert client.post('/api/product-works/delivered',json=body).status_code==403
    headers={'x-workbench-consumer':'listing'}
    assert client.post('/api/product-works/delivered',headers=headers,json={**body,'extra':True}).status_code==422
    response=client.post('/api/product-works/delivered',headers=headers,json=body)
    assert response.status_code==200 and response.json()=={'product_ref':'P','version':1,'released':True}
    assert client.post('/api/product-works/delivered',headers=headers,json=body).json()==response.json()


def test_concurrent_same_delivery_is_retryable_and_never_reopens(runtime):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    service,store,key,req=setup_work(runtime,skipped=True)
    barrier=threading.Barrier(2)
    def deliver():
        barrier.wait()
        try:
            return service.deliver(IDENTITY,**req)
        except WorkLifecycleError as exc:
            assert exc.code in ('LISTING_DELIVERY_BUSY','LISTING_DELIVERY_RETRY','LISTING_DELIVERY_CLEANUP_PENDING')
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes=list(pool.map(lambda _:deliver(),range(2)))
    assert any(x and x['released'] for x in outcomes)
    assert service.deliver(IDENTITY,**req)['released']
    with store.connect() as db:
        assert store.runtime(db,key)['material_released'] is True


@pytest.mark.parametrize('skipped',[False,True])
def test_remote_only_original_is_never_fetched_or_released(runtime, monkeypatch, skipped):
    from services import image_storage_service
    service,store,key,req=setup_work(runtime,skipped=skipped)
    with store.transaction() as db:
        image=store.read_receipt(db,'image','owner','image')
        image['data']=[{'url':'https://example.invalid/images/unavailable.png'}]
        store.write_receipt(db,'image','owner','image',image)
    monkeypatch.setattr(image_storage_service.image_storage_service,'get_bytes',lambda *a: pytest.fail('unexpected network'))
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',req['review_request_ids'][0] if skipped else
                                  '00000000-0000-4000-8000-000000000000')['content']=='saved review'
        assert not store.runtime(db,key).get('material_released')


def test_local_original_is_preserved_inline_after_directory_removal(runtime, tmp_path, monkeypatch):
    from services import image_storage_service
    service,store,key,req=setup_work(runtime)
    local=tmp_path/'synthetic-original.png'; local.write_bytes(b'original-main')
    with store.transaction() as db:
        image=store.read_receipt(db,'image','owner','image')
        image['data']=[{'url':'https://example.invalid/images/known.png'}]
        store.write_receipt(db,'image','owner','image',image)
    monkeypatch.setattr(image_storage_service,'_local_image_path',lambda _:local)
    monkeypatch.setattr(image_storage_service.image_storage_service,'get_bytes',lambda *a: pytest.fail('unexpected network'))
    assert service.deliver(IDENTITY,**req)['released']
    local.unlink()
    with store.connect() as db:
        item=store.read_receipt(db,'image','owner','image')['data'][0]
    assert base64.b64decode(item['b64_json'])==b'original-main'


def test_prepared_replacement_in_another_task_blocks_all_retirement(runtime):
    import json
    service,store,key,req=setup_work(runtime)
    with store.transaction() as db:
        row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('other','other','hash',json.dumps({
            'status':'running','_completion':{'prepared_input':row['_input_ref']}})))
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',row['request_id'])['content']=='saved review'


def test_pause_committed_between_snapshot_and_release_wins(runtime,monkeypatch):
    from services import listing_delivery
    service,store,key,req=setup_work(runtime)
    original=listing_delivery._local_original
    changed=False
    def pause(item):
        nonlocal changed
        if not changed:
            with store.transaction() as db:
                parent=store.runtime(db,key)
                parent['admission_control']={'state':'paused','version':1,'slot_held':False}
                store.set_runtime(db,key,parent)
            changed=True
        return original(item)
    monkeypatch.setattr(listing_delivery,'_local_original',pause)
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        assert row['content']=='saved review' and (store.input_dir/row['_input_ref']).exists()
        assert not store.runtime(db,key).get('material_released')


def test_reviewed_procurement_anchor_blocks_retirement(runtime):
    service,store,key,req=setup_work(runtime)
    with store.transaction() as db:
        row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        store.set_runtime(db,'original_procurement:other',
                          {'state':'reviewed','input':'a'*64,'anchor_input':row['_input_ref']})
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',row['request_id'])['content']=='saved review'
        assert not store.runtime(db,key).get('material_released')


def test_terminal_own_reference_requires_existing_closure_proof(runtime, tmp_path, monkeypatch):
    service,store,key,req=setup_work(runtime)
    with store.transaction() as db:
        row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        image=store.read_receipt(db,'image','owner','image')
        row['_completion']={'state':'completed','prepared_input':image['_input_ref']}
        store.write_receipt(db,'text','owner',row['request_id'],row)
    # If another existing closure proof still needs it, the service declines;
    # otherwise the complete same-product terminal reference is safe to retire.
    assert service.deliver(IDENTITY,**req)['released']
    import sqlite3, shutil
    from services import backup_service
    dest=tmp_path/'nested-backup'; dest.mkdir()
    with sqlite3.connect(store.path) as source, sqlite3.connect(dest/'text_tasks.sqlite3') as copy:
        source.backup(copy)
    shutil.copytree(store.input_dir,dest/'text_tasks_inputs')
    monkeypatch.setattr(backup_service,'DATA_DIR',dest)
    monkeypatch.setattr(backup_service,'IMAGE_INDEX_FILE',dest/'absent-index')
    assert backup_service.BackupService()._build_backup_archive({'include':{'image_tasks':True}},trigger='test')


@pytest.mark.parametrize('field',['_input_ref','_completion','_retired_image_reservation'])
def test_unrelated_image_reference_is_never_hidden_by_projection(runtime,field):
    import json
    service,store,key,req=setup_work(runtime)
    with store.transaction() as db:
        row=store.read_receipt(db,'text','owner','00000000-0000-4000-8000-000000000000')
        foreign={'id':'foreign','owner_id':'other','status':'running','data':[{'b64_json':'eA=='}]}
        foreign[field]=row['_input_ref'] if field=='_input_ref' else {'prepared_input':row['_input_ref']}
        db.execute('INSERT INTO image_requests VALUES(?,?)',('other:foreign',json.dumps(foreign)))
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert store.read_receipt(db,'text','owner',row['request_id'])['content']=='saved review'


@pytest.mark.parametrize('amend', [{}, {'upstream_unfinished': True}, {'upstream_unfinished': None},
                                  {'upstream_outcome': 'unknown'}, {'_upstream_terminal': False},
                                  {'_submission_started': False}, {'content': ''}])
def test_real_saved_text_can_omit_unfinished_only_with_complete_result(runtime, amend):
    service,store,key,req = setup_work(runtime)
    rid='00000000-0000-4000-8000-000000000000'
    with store.transaction() as db:
        row=store.read_receipt(db,'text','owner',rid)
        row.pop('upstream_unfinished')
        row.update(amend)
        store.write_receipt(db,'text','owner',rid,row)
    if not amend:
        first=service.deliver(IDENTITY,**req)
        assert first['released'] and service.deliver(IDENTITY,**req)==first
        return
    with pytest.raises(WorkLifecycleError):
        service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert not store.runtime(db,key).get('material_released')
        assert store.read_receipt(db,'text','owner',rid).get('content')==row.get('content')


@pytest.mark.parametrize('damage', ['none','wrong_bytes','unbound','unfinished','missing_data','skipped'])
def test_inline_only_original_must_match_delivered_bytes_and_bound_success(runtime, damage):
    service,store,key,req=setup_work(runtime, skipped=damage=='skipped')
    with store.transaction() as db:
        row=store.read_receipt(db,'image','owner','image')
        row.pop('result_file_ids')
        if damage=='wrong_bytes': row['data'][0]['b64_json']=base64.b64encode(b'other').decode()
        if damage=='unbound': row['binding_status']='unknown'
        if damage=='unfinished': row['upstream_unfinished']=True
        if damage=='missing_data': row.pop('data')
        store.write_receipt(db,'image','owner','image',row)
    if damage=='none':
        assert service.deliver(IDENTITY,**req)['released']
        with store.connect() as db:
            item=store.read_receipt(db,'image','owner','image')['data'][0]
            assert base64.b64decode(item['b64_json'])==b'original-main'
        return
    with pytest.raises(WorkLifecycleError): service.deliver(IDENTITY,**req)
    with store.connect() as db:
        assert not store.runtime(db,key).get('material_released')


def test_retirement_and_admission_do_not_revisit_completed_history(runtime):
    """Measure actual statements. Extra unrelated receipts cannot extend a write transaction."""
    import json
    from services.listing_delivery import _work_inputs

    service, store, key, _ = setup_work(runtime)
    with store.transaction() as db:
        parent = store.runtime(db, key)
        members = service._members(db, parent)
        for name, state in [('paused', {'state': 'completed', 'admission_control': {'state': 'pausing'}}),
                            ('held', {'state': 'completed', 'slot_held': True}),
                            ('control', {'state': 'completed', 'admission_control': {'slot_held': True}}),
                            ('open', {'state': 'open'}), ('legacy', {})]:
            store.set_runtime(db, 'product_work:' + name, state)

        def cost():
            ticks = []
            db.set_progress_handler(lambda: ticks.append(1), 100)
            try:
                evidence = _work_inputs(store, db, parent, members)
                active = store.admission_products(db)
            finally:
                db.set_progress_handler(None, 0)
            assert set(active) == {'product_work:' + s for s in ('paused', 'held', 'control', 'open', 'legacy')}
            return evidence, len(ticks)

        before, empty_cost = cost()
        for i in range(1001):
            name = f'history-{i}'
            extra = json.dumps({'status': 'succeeded', '_input_ref': name,
                                '_completion': {'prepared_input': name},
                                '_retired_image_reservation': {'prepared_input': name}})
            db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('old', name, 'hash', extra))
            db.execute('INSERT INTO image_requests VALUES(?,?)', (name, extra))
            store.set_runtime(db, 'original_procurement:' + name, {'state': 'reviewed', 'anchor_input': name})
            store.set_runtime(db, 'product_work:' + name, {'state': 'completed', 'slot_held': False})
        after, full_cost = cost()
        assert after == before
        # Allow different SQLite versions and plan setup, but no per-row walk.
        assert full_cost <= empty_cost + 10, (empty_cost, full_cost)


def confirmed_text_delivery(runtime):
    from services.confirmed_terminal_attempt import FIELD, text_body
    from services.receipt_inputs import text_request_hash
    from test.test_confirmed_terminal_attempt import receipt

    service, lifecycle, store, now, _, _, add = runtime
    add('image', kind='image', step='direct-listing.content.image:image',
        upstream_unfinished=False, _executing=False, _turn_reserved=False,
        upstream_outcome='generated', binding_status='bound', result_file_ids=['file'],
        data=[{'b64_json':base64.b64encode(b'original-main').decode()}])
    terminal = receipt()
    terminal.pop('conversation_id')
    add('original', step='copy', conversation='conversation', **terminal,
        provider_account_identity='account', client_conversation_id='session', model='fixture-text',
        _claim_id='ended-claim', _claim_until=99.0)
    key = _key('internal:listing', 'owner', 'P')
    with store.transaction() as db:
        parent = store.runtime(db, key)
        parent['fairness'] = FAIR
        store.set_runtime(db, key, parent)
        for member in parent['members']:
            row = store.read_receipt(db, member['kind'], 'owner', member['request_id'])
            row['_product_work']['fairness'] = FAIR
            if member['kind'] == 'image':
                attach_input(store, db, member, row)
                continue
            body = dict(client_request_id='original', client_conversation_id='session',
                        conversation_id='conversation', provider_account_identity='account',
                        provider_binding_id='binding', model='fixture-text', parent_message_id='prior',
                        messages=[{'role':'user','content':'frozen'}], product_work=row['_product_work'])
            digest = text_request_hash(body)
            db.execute("UPDATE requests SET request_hash=? WHERE owner='owner' AND id='original'", (digest,))
            row['_input_ref'] = store.save_input(body)
            store.write_receipt(db, 'text', 'owner', 'original', row)
        successor = text_body(store, db, 'owner', 'original', digest, 1, now[0], max_extra_requests=2)
    rid = successor['client_request_id']
    from services.product_work import ensure_product_work, record_slot
    import json
    with store.transaction() as db:
        child = dict(request_id=rid, owner_id='owner', status='succeeded', upstream_outcome='completed',
                     _source='internal:listing', _sequence=2, _input_ref=store.save_input(successor),
                     _submission_started=True, _upstream_terminal=True, upstream_unfinished=False,
                     _executing=False, _turn_reserved=False, _supersedes_request_id='original',
                     _supersedes_input_hash=digest, _submission_parent_message_id=successor['parent_message_id'],
                     provider_account_identity='account', provider_binding_id='binding',
                     client_conversation_id='session', conversation_id='conversation', model='fixture-text',
                     parent_message_id='answer', content='saved answer', **{FIELD: successor[FIELD]})
        ensure_product_work(store, db, 'text', 'owner', rid, child, successor['product_work'],
                            source='internal:listing')
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',
                   ('owner', rid, text_request_hash(successor), json.dumps(child)))
        record_slot(store, db, child)
    service.close(IDENTITY, 'P', outcome='completed')
    for _ in range(10):
        if not lifecycle.process_one():
            break
    assert service.get(IDENTITY, 'P')['state'] == 'completed'
    req = dict(product_ref='P', expected_version=1, fairness=FAIR, state='completed', originals=[SHA])
    return service, store, key, req, rid


def test_confirmed_text_delivery_retires_only_after_proven_saved_successor(runtime):
    service, store, key, req, rid = confirmed_text_delivery(runtime)
    with store.connect() as db:
        old = store.read_receipt(db, 'text', 'owner', 'original')
    assert service.deliver(IDENTITY, **req)['released']
    assert service.deliver(IDENTITY, **req)['released']
    with store.connect() as db:
        parent = store.runtime(db, key)
        assert store.read_receipt(db, 'text', 'owner', 'original') == old
        assert 'content' not in store.read_receipt(db, 'text', 'owner', rid)
        assert store.read_receipt(db, 'image', 'owner', 'image')['data'][0]['b64_json']
        assert not service._reasons(db, parent, service._members(db, parent), 'completed')
        assert 'pending' not in parent['work_delivery']
        assert len(parent['work_delivery']['retired_inputs']) == 3
        for name in parent['work_delivery']['retired_inputs']:
            assert not (store.input_dir / name).exists()


@pytest.mark.parametrize('target,change', [
    ('original', {'_executing':True}),
    ('original', {'_turn_reserved':True}),
    ('original', {'_claim_until':2000.0}),
    ('original', {'_turn_end_evidence':None}),
    ('original', {'upstream_unfinished':True}),
    ('original', {'_recovery_claim_id':'other'}),
    ('child', {'content':' '}),
    ('child', {'_confirmed_terminal_successor':{}}),
    ('child', {'_supersedes_input_hash':'different'}),
    ('child', {'provider_account_identity':'different'}),
    ('child', {'_submission_parent_message_id':'different'}),
])
def test_confirmed_text_delivery_rejects_unproved_or_live_turns(runtime, target, change):
    service, store, key, req, rid = confirmed_text_delivery(runtime)
    with store.transaction() as db:
        request_id = rid if target == 'child' else 'original'
        row = store.read_receipt(db, 'text', 'owner', request_id)
        row.update(change)
        store.write_receipt(db, 'text', 'owner', request_id, row)
        before = service._members(db, store.runtime(db, key))
    with pytest.raises(WorkLifecycleError):
        service.deliver(IDENTITY, **req)
    with store.connect() as db:
        parent = store.runtime(db, key)
        assert not parent.get('material_released') and 'work_delivery' not in parent
        assert service._members(db, parent) == before
        assert all((store.input_dir / row['_input_ref']).is_file() for _, row in before)


def test_confirmed_text_delivery_never_authorizes_another_turn_or_different_inputs(runtime):
    from services.confirmed_terminal_attempt import text_body
    from services.conversation_binding_service import ConversationBindingError
    service, store, key, req, rid = confirmed_text_delivery(runtime)
    with store.connect() as db:
        digest = db.execute("SELECT request_hash FROM requests WHERE owner='owner' AND id='original'").fetchone()[0]
        with pytest.raises(ConversationBindingError):
            text_body(store, db, 'owner', 'original', digest, 1, 1000, max_extra_requests=2)
    assert service.deliver(IDENTITY, **req)['released']
    with store.connect() as db:
        parent = store.runtime(db, key)
        members = service._members(db, parent)
        assert not service._reasons(db, parent, members, 'completed')
        name = store.read_receipt(db, 'text', 'owner', rid)['_input_ref']
        parent['work_delivery']['retired_inputs'][name][-1] = 'unrelated'
        assert 'PRODUCT_WORK_TURN_UNFINISHED' in service._reasons(db, parent, members, 'completed')
