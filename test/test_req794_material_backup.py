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
    old=service._add_stream_to_archive
    def slow(bundle, name, data, **kwargs):
        if 'text_tasks_inputs/' in name and not started.is_set():
            started.set()
            assert resume.wait(10)
        return old(bundle,name,data,**kwargs)
    monkeypatch.setattr(service,'_add_stream_to_archive',slow)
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


def test_delivery_can_retire_inputs_while_backup_compresses(runtime, monkeypatch):
    import threading
    store, _, _, _, _, args = prepared(runtime)
    monkeypatch.setattr(backup_service, 'DATA_DIR', store.path.parent)
    monkeypatch.setattr(backup_service, 'IMAGE_INDEX_FILE', store.path.parent / 'absent-index')
    started = threading.Event()
    resume = threading.Event()
    original = backup_service.gzip.GzipFile
    result, errors = [], []

    def paused_compressor(*args, **kwargs):
        started.set()
        assert resume.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(backup_service.gzip, 'GzipFile', paused_compressor)

    def run():
        try:
            result.append(backup_service.BackupService()._build_backup_archive(
                {'include': {'image_tasks': True}}, trigger='test'))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert started.wait(10)
    try:
        assert release(store, args)['released']
    finally:
        resume.set()
        thread.join(10)
    assert not thread.is_alive() and not errors and result
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(result[0]), mode='r:gz') as bundle:
        assert bundle.getmember('data/text_tasks.sqlite3').size > 0


def test_backup_stream_error_keeps_inputs_and_releases_snapshot_lock(runtime, monkeypatch):
    store, _, _, _, _, args = prepared(runtime)
    monkeypatch.setattr(backup_service, 'DATA_DIR', store.path.parent)
    monkeypatch.setattr(backup_service, 'IMAGE_INDEX_FILE', store.path.parent / 'absent-index')
    service = backup_service.BackupService()
    original = service._add_stream_to_archive

    def fail_on_input(archive, name, stream, **kwargs):
        if 'text_tasks_inputs/' in name:
            raise OSError('synthetic disk error')
        return original(archive, name, stream, **kwargs)

    monkeypatch.setattr(service, '_add_stream_to_archive', fail_on_input)
    with pytest.raises(OSError, match='synthetic disk error'):
        service._build_backup_archive({'include': {'image_tasks': True}}, trigger='test')
    assert not list(store.path.parent.glob('.backup-snapshot-*'))
    assert release(store, args)['released']


def test_completed_database_snapshot_has_no_name_while_archive_is_built(runtime, monkeypatch):
    store, _, _, _, _, _ = prepared(runtime)
    monkeypatch.setattr(backup_service,'DATA_DIR',store.path.parent)
    monkeypatch.setattr(backup_service,'IMAGE_INDEX_FILE',store.path.parent/'absent-index')
    service=backup_service.BackupService();old=service._add_stream_to_archive;checked=[]
    def inspect(bundle,name,stream,**kwargs):
        if name=='data/text_tasks.sqlite3':
            assert not list(store.path.parent.glob('.backup-snapshot-*'))
            checked.append(True)
        return old(bundle,name,stream,**kwargs)
    monkeypatch.setattr(service,'_add_stream_to_archive',inspect)
    assert service._build_backup_archive({'include':{'image_tasks':True}},trigger='test')
    assert checked==[True]


@pytest.mark.parametrize("fail_copy", [False, True])
def test_snapshot_releases_both_sqlite_descriptors_on_every_exit(runtime, monkeypatch, fail_copy):
    import sqlite3

    store, *_ = prepared(runtime)
    retained = []
    connect = sqlite3.connect

    class Source(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            retained.extend([self, target])  # Keep refs alive so GC cannot hide a leak.
            if fail_copy:
                raise sqlite3.OperationalError("interrupted snapshot")
            return super().backup(target, *args, **kwargs)

    def observed(database, *args, **kwargs):
        if str(database).endswith("text_tasks.sqlite3?mode=ro"):
            kwargs["factory"] = Source
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observed)
    if fail_copy:
        with pytest.raises(sqlite3.OperationalError, match="interrupted snapshot"):
            archive(store, monkeypatch)
    else:
        with archive(store, monkeypatch) as bundle:
            assert "data/text_tasks.sqlite3" in bundle.getnames()
    assert len(retained) == 2
    for db in retained:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")


def _hold_snapshot_copy_until_killed(root, ready):
    import sqlite3
    import time
    from pathlib import Path
    from services import backup_service as service_module
    root=Path(root)
    service_module.DATA_DIR=root
    service_module.IMAGE_INDEX_FILE=root/'absent-index'
    real=sqlite3.connect
    class HeldConnection(sqlite3.Connection):
        def backup(self,target,**kwargs):
            def progress(*_):
                ready.set()
                time.sleep(60)
            return super().backup(target,pages=1,progress=progress)
    def connect(database,*args,**kwargs):
        if str(database).startswith('file:') and 'mode=ro' in str(database):
            kwargs['factory']=HeldConnection
        return real(database,*args,**kwargs)
    sqlite3.connect=connect
    service_module.BackupService()._build_backup_archive({'include':{'image_tasks':True}},trigger='test')


@pytest.mark.skipif(os.name != 'posix', reason='Requires POSIX process kill')
def test_killed_during_sqlite_copy_leaves_no_named_sensitive_snapshot(tmp_path):
    import multiprocessing
    import signal
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    original=store.save_input({'original':'synthetic retained input'})
    with store.transaction() as db:
        db.execute('CREATE TABLE synthetic_padding(payload BLOB)')
        db.execute('INSERT INTO synthetic_padding VALUES(zeroblob(1048576))')
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('owner','original','hash',json.dumps({
            'request_id':'original','status':'queued','_input_ref':original})))
    mp=multiprocessing.get_context('spawn');ready=mp.Event()
    child=mp.Process(target=_hold_snapshot_copy_until_killed,args=(str(tmp_path),ready));child.start()
    try:
        assert ready.wait(10)
        assert not list(tmp_path.glob('.backup-snapshot-*'))
        os.kill(child.pid,signal.SIGKILL);child.join(10)
        assert not child.is_alive()
        assert not list(tmp_path.glob('.backup-snapshot-*'))
        assert store.load_input(original)=={'original':'synthetic retained input'}
        with store.input_directory(review=True): pass
    finally:
        if child.is_alive():
            child.terminate();child.join(10)


def test_snapshot_is_consistent_while_other_sqlite_writer_commits(tmp_path, monkeypatch):
    import sqlite3
    import threading
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    first=store.save_input({'input':'first'})
    with store.transaction() as db:
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('owner','first','hash',json.dumps({
            'request_id':'first','status':'queued','_input_ref':first})))
    monkeypatch.setattr(backup_service,'DATA_DIR',tmp_path)
    monkeypatch.setattr(backup_service,'IMAGE_INDEX_FILE',tmp_path/'absent-index')
    service=backup_service.BackupService();old=service._add_stream_to_archive
    snapshot_done=threading.Event();resume=threading.Event();results=[];errors=[]
    def pause(bundle,name,stream,**kwargs):
        if name=='data/text_tasks.sqlite3':
            snapshot_done.set();assert resume.wait(10)
        return old(bundle,name,stream,**kwargs)
    monkeypatch.setattr(service,'_add_stream_to_archive',pause)
    def run():
        try: results.append(service._build_backup_archive({'include':{'image_tasks':True}},trigger='test'))
        except Exception as exc: errors.append(exc)
    thread=threading.Thread(target=run);thread.start()
    assert snapshot_done.wait(10)
    try:
        second=store.save_input({'input':'second'})
        with store.transaction() as db:
            db.execute('INSERT INTO requests VALUES(?,?,?,?)',('owner','second','hash',json.dumps({
                'request_id':'second','status':'queued','_input_ref':second})))
    finally:
        resume.set();thread.join(10)
    assert not thread.is_alive() and not errors and results
    with tarfile.open(fileobj=io.BytesIO(results[0]),mode='r:gz') as bundle:
        copy=tmp_path/'restored.sqlite3';copy.write_bytes(bundle.extractfile('data/text_tasks.sqlite3').read())
        names=bundle.getnames()
    with sqlite3.connect(copy) as db:
        assert db.execute('select id from requests order by id').fetchall()==[('first',)]
    assert any(name.endswith('/'+first) for name in names)
    assert not any(name.endswith('/'+second) for name in names)
    assert store.load_input(second)=={'input':'second'}


def test_unsupported_anonymous_snapshot_fails_without_touching_original(tmp_path, monkeypatch):
    import sqlite3
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    name=store.save_input({'original':'synthetic'})
    with store.transaction() as db:
        db.execute('INSERT INTO requests VALUES(?,?,?,?)',('owner','original','hash',json.dumps({
            'request_id':'original','status':'queued','_input_ref':name})))
    monkeypatch.setattr(backup_service,'DATA_DIR',tmp_path)
    monkeypatch.setattr(backup_service,'IMAGE_INDEX_FILE',tmp_path/'absent-index')
    real=sqlite3.connect
    class NoAnonymousSnapshot(sqlite3.Connection):
        def execute(self,sql,*args,**kwargs):
            if sql=='PRAGMA journal_mode=OFF':
                class Result:
                    def fetchone(self): return ('delete',)
                return Result()
            return super().execute(sql,*args,**kwargs)
    def connect(database,*args,**kwargs):
        if '.backup-snapshot-' in str(database): kwargs['factory']=NoAnonymousSnapshot
        return real(database,*args,**kwargs)
    monkeypatch.setattr(sqlite3,'connect',connect)
    with pytest.raises(backup_service.BackupError,match='匿名备份快照'):
        backup_service.BackupService()._build_backup_archive({'include':{'image_tasks':True}},trigger='test')
    assert not list(tmp_path.glob('.backup-snapshot-*'))
    assert store.load_input(name)=={'original':'synthetic'}
