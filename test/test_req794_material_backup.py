"""Pool material lifecycle: local snapshot only, no upstream operations."""
import io
import json
import os
import tarfile

import pytest

from services import backup_service
from services.task_store import TaskStore
from test.test_product_work_admission import runtime
from test.test_listing_input_retirement import _closed
from test.test_listing_delivery import prepared, release


def archive(store, monkeypatch):
    monkeypatch.setattr(backup_service, 'DATA_DIR', store.path.parent)
    monkeypatch.setattr(backup_service, 'IMAGE_INDEX_FILE', store.path.parent / 'absent-index')
    data = backup_service.BackupService()._build_backup_archive({'include': {'image_tasks': True}}, trigger='test')
    return tarfile.open(fileobj=io.BytesIO(data), mode='r:gz')


def test_archive_retirement_keeps_snapshot_restorable(runtime, monkeypatch):
    _, _, executor, complete, rows, paths = _closed(runtime)
    store = runtime[2]
    with store.transaction() as db:
        complete(db)
    assert executor.share_one_answer()
    assert all(not path.exists() for path in paths)
    with archive(store, monkeypatch) as bundle:
        assert 'data/text_tasks.sqlite3' in bundle.getnames()
    # A different owner or extra non-member cannot use the retired member's proof.
    with store.transaction() as db:
        db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('another-owner', 'foreign', 'hash', json.dumps({
            'status': 'queued', '_input_ref': paths[0].name, '_product_work_key': rows[0]['_product_work_key']})))
    with pytest.raises(FileNotFoundError):
        archive(store, monkeypatch)


def test_delivered_program_backup_does_not_restore_retired_copies(runtime, monkeypatch):
    store, _, _, key, image, args = prepared(runtime)
    with store.connect() as db:
        plan = store.runtime(db, 'listing_program:' + key)
        input_name = plan['input']
    assert release(store, args)['released']
    with archive(store, monkeypatch) as bundle:
        assert not any(name.endswith('/' + input_name) for name in bundle.getnames())
    from services import listing_program
    from test.test_original_procurement_intake import OWNER, PRODUCT
    from test import test_listing_program as listing
    assert listing_program.asset_bytes(store, OWNER, PRODUCT, image, True) == listing.IMAGE


def test_missing_live_input_fails_closed_and_pending_image_restores(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / 'text_tasks.sqlite3')
    refs = []
    # 24 synthetic originals: active, saved, skipped, interrupted. None is a
    # product-delivery proof; every input is therefore still required.
    for i in range(24):
        ref = store.save_input({'item': i, 'text': 'synthetic'})
        refs.append(ref)
        status = ('queued', 'succeeded', 'cancelled', 'unknown')[i % 4]
        receipt = {'request_id': str(i), 'status': status, '_input_ref': ref}
        if i == 23:
            pending = store.create_output()
            with store.output_file(pending, append=True) as f:
                f.write(b'synthetic-image-original')
            receipt['_pending_image_output'] = {'output_ref': pending, 'coverage': {'conversation_id': 'synthetic'}}
        with store.transaction() as db:
            db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('owner', str(i), 'hash', json.dumps(receipt)))
    with archive(store, monkeypatch) as bundle:
        names = bundle.getnames()
        assert sum(any(name.endswith('/' + ref) for name in names) for ref in refs) == 24
        item = next(n for n in names if n.endswith('/' + pending))
        assert bundle.extractfile(item).read() == b'synthetic-image-original'
        # Restore the pending bytes and database, then read through TaskStore.
        restored = tmp_path / 'restored'
        for info in bundle.getmembers():
            if info.name.startswith('data/') and info.isfile():
                target = restored / info.name.removeprefix('data/')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.extractfile(info).read())
                os.chmod(target, info.mode)
    restored_store = TaskStore(restored / 'text_tasks.sqlite3')
    with restored_store.output_file(pending) as f:
        assert f.read() == b'synthetic-image-original'
    first_bytes = (store.input_dir / refs[0]).read_bytes()
    (store.input_dir / refs[0]).unlink()
    with pytest.raises(FileNotFoundError):
        archive(store, monkeypatch)
    (store.input_dir / refs[0]).write_bytes(first_bytes)
    os.chmod(store.input_dir / refs[0], 0o600)
    (store.input_dir / pending).unlink()
    with pytest.raises(FileNotFoundError):
        archive(store, monkeypatch)


def test_backup_snapshot_prevents_concurrent_delivery_deletion(runtime, monkeypatch):
    import threading
    store, _, _, _, _, args = prepared(runtime)
    started=threading.Event(); resume=threading.Event(); errors=[]
    monkeypatch.setattr(backup_service, 'DATA_DIR', store.path.parent)
    monkeypatch.setattr(backup_service, 'IMAGE_INDEX_FILE', store.path.parent/'absent-index')
    service=backup_service.BackupService()
    old=service._add_bytes_to_archive
    def slow(bundle, name, data, **kwargs):
        if 'text_tasks_inputs/' in name and not started.is_set():
            started.set()
            assert resume.wait(10)
        return old(bundle,name,data,**kwargs)
    monkeypatch.setattr(service,'_add_bytes_to_archive',slow)
    def run():
        try: service._build_backup_archive({'include':{'image_tasks':True}},trigger='test')
        except Exception as exc: errors.append(exc)
    thread=threading.Thread(target=run); thread.start()
    assert started.wait(10)
    try:
        with pytest.raises(BlockingIOError): release(store,args)
    finally:
        resume.set(); thread.join(10)
    assert not thread.is_alive() and errors==[]
    assert release(store,args)['released']


def test_backup_keeps_pending_replacement_and_reviewed_procurement_inputs(tmp_path, monkeypatch):
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    original=store.save_input({'original':True}); prepared=store.save_input({'pending':True})
    handoff=store.save_input({'handoff':True})
    receipt={'request_id':'root','status':'unknown','_input_ref':original,
             '_completion':{'state':'checking_original','prepared_input':prepared},
             '_retired_image_reservation':{'prepared_input':handoff}}
    with store.transaction() as db:
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('owner','root','hash',json.dumps(receipt)))
        store.set_runtime(db,'original_procurement:reviewed',
                          {'state':'reviewed','input':'a'*64,'anchor_input':original})
    with archive(store,monkeypatch) as bundle:
        names=bundle.getnames()
        assert all(any(n.endswith('/'+ref) for n in names) for ref in (original,prepared,handoff))
    (store.input_dir/prepared).unlink()
    with pytest.raises(FileNotFoundError): archive(store,monkeypatch)
