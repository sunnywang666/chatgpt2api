"""The claim path reads only workflow data its current receipts can use."""
import json
import pytest
from services import workflow_scheduling as ws
from services.task_store import TaskStore
from test.test_pool_admission import build, Clock


def test_24_products_skip_unrelated_work_history_but_keep_exact_clock(tmp_path):
    store = TaskStore(tmp_path / 'tasks.sqlite3')
    receipts = [('text', 'owner', str(i), {'request_id':str(i), '_source':'internal:listing'}) for i in range(24)]
    receipts[0][3]['_scheduling'] = {'workflow_id':'batch', 'min_send_interval_seconds':5}
    clock = 'workflow_send:' + ws.group(receipts[0][3])
    with store.transaction() as db:
        for i in range(1001):
            store.set_runtime(db, f'work:historical-{i}', {'state':'completed', 'slot_held':False})
            store.set_runtime(db, f'workflow_send:historical-{i}', i)
        store.set_runtime(db, clock, 100)
        full = ws.state_snapshot(store, db)
        queries=[]; db.set_trace_callback(queries.append)
        scoped = ws.state_snapshot(store, db, receipts)
        db.set_trace_callback(None)
        assert scoped == ({}, {clock:100})
        assert not any("name LIKE 'work:%'" in sql for sql in queries)
        for _, _, _, row in receipts:
            assert ws.constraints(row, *full, receipts, 102) == ws.constraints(row, *scoped, receipts, 102)


def test_completion_child_preserves_paused_original_work(tmp_path):
    store = TaskStore(tmp_path / 'tasks.sqlite3')
    with store.transaction() as db:
        store.set_runtime(db, 'work:original', {'state':'paused', 'slot_held':True})
        child = [('text','owner','child', {'request_id':'child', '_completion_of':'original'})]
        works, clocks = ws.state_snapshot(store, db, child)
        assert works['work:original']['state'] == 'paused'
        assert clocks == {}


def test_metadata_discovery_reads_only_original_works_of_queued_receipts(tmp_path):
    _, store, admission = build(tmp_path, Clock())
    with store.transaction() as db:
        for i in range(1001):
            store.set_runtime(db, f'work:history-{i}', {'state':'completed'})
        store.set_runtime(db, 'work:paused', {'state':'paused'})
        store.set_runtime(db, 'work:active', {'state':'active'})
        for rid, work in (('paused','work:paused'), ('active','work:active')):
            db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('owner', rid, 'hash', json.dumps({
                'status':'queued', 'request_id':rid, '_work_key':work})))
        queries=[]; db.set_trace_callback(queries.append)
        selected = list(admission._metadata_receipts(db, ('queued',)))
        db.set_trace_callback(None)
        assert [rid for _, _, rid, _ in selected] == ['active']
        scans = [q for q in queries if "name LIKE 'work:%'" in q]
        assert len(scans) == 1 and 'name IN (' in scans[0]


def test_codex_and_chat_discovery_share_one_metadata_read(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _, _, admission = build(tmp_path, Clock())
    admission.codex = SimpleNamespace()
    calls=[]
    original=admission._metadata_receipts
    def counted(db, statuses):
        calls.append(tuple(statuses))
        yield from original(db, statuses)
    monkeypatch.setattr(admission, '_metadata_receipts', counted)
    assert admission.claim_ready() == ()
    assert calls == [('queued', 'running', 'not_started')]


def test_scoped_snapshot_ignores_malformed_scheduling_on_unrelated_terminal_receipt(tmp_path):
    store = TaskStore(tmp_path / 'text_tasks.sqlite3')
    rows = [('text', 'owner', 'old', {'request_id': 'old', 'status': 'succeeded', '_scheduling': 'invalid'})]
    with store.connect() as db:
        assert ws.state_snapshot(store, db, rows) == ({}, {})


def test_idle_hint_only_after_empty_planning_and_not_for_queued_work(tmp_path):
    _, store, admission = build(tmp_path, Clock())
    assert admission.claim_ready() == ()
    assert admission._idle_empty is True
    with store.transaction() as db:
        db.execute('INSERT INTO requests VALUES(?,?,?,?)', ('owner', 'queued', 'hash', json.dumps({
            'status':'queued', 'request_id':'queued', '_source':'internal:listing', 'model':'auto'})))
    admission.claim_ready()
    assert admission._idle_empty is False


@pytest.mark.parametrize("notified", [True, False])
def test_idle_loop_waits_for_wake_with_bounded_fallback(tmp_path, monkeypatch, notified):
    from types import SimpleNamespace
    _, store, admission = build(tmp_path, Clock())
    waits, calls = [], []
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    def claim_ready():
        calls.append(1)
        admission._idle_empty = True
        return ()
    monkeypatch.setattr(admission, 'claim_ready', claim_ready)
    class FakeEvent:
        pending = False
        def is_set(self): return self.pending
        def clear(self): self.pending = False
        def wait(self, delay):
            waits.append(delay)
            if len(waits) == 1:
                if notified:
                    self.pending = True
                else:
                    # Simulate a different process committing without a local wake.
                    with store.transaction() as db:
                        store.set_runtime(db, 'synthetic-new-work', {'state':'ready'})
            if len(waits) == 2:
                admission._stop.set()
            return notified
    admission._event = FakeEvent()
    admission._loop()
    assert waits == [5.0, 5.0] and len(calls) == 2


def test_24_waiting_originals_recheck_per_account_not_per_request():
    from datetime import datetime, timezone
    from test.test_pool_admission import AdmissionTests
    case = AdmissionTests(methodName='runTest')
    case.setUp()
    try:
        case.write_accounts(2)
        case.clock.now = datetime.now(timezone.utc).timestamp()
        start = case.clock.now
        for index in range(2):
            case.accounts.update_account(f'fixture-token-{index}', {
                'limits_progress': [{'feature_name':'fixture-text', 'remaining':0},
                                    {'feature_name':'image_gen', 'remaining':0}],
                'capacity_observed_at': datetime.fromtimestamp(start, timezone.utc).isoformat(),
                'quota':0}, quiet=True)
        for index in range(24):
            case.submit(f'quota-original-{index}', source='internal:listing')
        assert case.admission.claim_next() is None
        assert len(case.admission._quota_checks) == 2
        assert set(case.admission._quota_checks.values()) == {start + 1800}
        checks=[]
        def refresh(ref):
            checks.append(ref)
        case.accounts.refresh_image_capability = refresh
        case.clock.now = start + 1799
        case.admission._refresh_waiting_image_capabilities()
        assert checks == []
        case.clock.now = start + 1800
        case.admission._refresh_waiting_image_capabilities()
        assert len(checks) == len(set(checks)) == 2
        assert case.calls == []
        with case.store.connect() as db:
            assert all(case.store.read_receipt(db, 'text', 'happy', f'quota-original-{index}')['status'] == 'queued'
                       for index in range(24))
    finally:
        case.doCleanups()


def test_active_wait_keeps_one_second_cadence(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _, _, admission = build(tmp_path, Clock())
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    monkeypatch.setattr(admission, 'claim_ready', lambda: ())
    waits=[]
    class FakeEvent:
        def is_set(self): return False
        def clear(self): pass
        def wait(self, delay):
            waits.append(delay)
            admission._stop.set()
            return False
    admission._event = FakeEvent()
    admission._loop()
    assert waits == [1.0]


def test_keyed_works_read_only_current_rows_unless_shared_limit_needs_siblings(tmp_path):
    store = TaskStore(tmp_path / 'text_tasks.sqlite3')
    with store.transaction() as db:
        for i in range(1001):
            store.set_runtime(db, f'work:history-{i}', {'key':f'work:history-{i}', 'state':'completed'})
        current = {'key':'work:current', 'state':'active', 'slot_held':False, 'source':'source'}
        store.set_runtime(db, 'work:current', current)
        rows = [('text', 'owner', 'request', {'request_id':'request', '_work_key':'work:current', '_source':'source'})]
        full = ws.state_snapshot(store, db)
        scoped = ws.state_snapshot(store, db, rows)
        assert scoped[0] == {'work:current':current}
        assert ws.constraints(rows[0][3], *full, rows, 100) == ws.constraints(rows[0][3], *scoped, rows, 100)
        store.set_runtime(db, 'work:other', {'key':'work:other', 'state':'active', 'slot_held':True,
                                             'source':'source', 'workflow_id':'group', 'workflow_concurrency':1})
        rows[0][3]['_scheduling'] = {'workflow_id':'group', 'workflow_concurrency':1}
        full = ws.state_snapshot(store, db)
        scoped = ws.state_snapshot(store, db, rows)
        assert scoped == full
        assert ws.constraints(rows[0][3], *full, rows, 100) == ws.constraints(rows[0][3], *scoped, rows, 100)


def test_idle_observer_skips_full_planning_without_database_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _, _, admission = build(tmp_path, Clock())
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    calls, waits = [], []
    def claim_ready():
        calls.append(1)
        admission._idle_empty = True
        return ()
    monkeypatch.setattr(admission, 'claim_ready', claim_ready)
    class FakeEvent:
        def is_set(self): return False
        def clear(self): pass
        def wait(self, delay):
            waits.append(delay)
            if len(waits) == 3:
                admission._stop.set()
            return False
    admission._event = FakeEvent()
    admission._loop()
    assert len(calls) == 1 and waits == [5.0, 5.0, 5.0]


def test_idle_observer_error_falls_back_to_planning(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    _, store, admission = build(tmp_path, Clock())
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    calls, waits = [], []
    @contextmanager
    def broken():
        raise OSError('synthetic observer failure')
        yield
    monkeypatch.setattr(store, 'connect', broken)
    def claim_ready():
        calls.append(1)
        admission._idle_empty = True
        return ()
    monkeypatch.setattr(admission, 'claim_ready', claim_ready)
    class FakeEvent:
        def is_set(self): return False
        def clear(self): pass
        def wait(self, delay):
            waits.append(delay)
            if len(waits) == 2:
                admission._stop.set()
            return False
    admission._event = FakeEvent()
    admission._loop()
    assert len(calls) == 2 and waits == [5.0, 5.0]


def test_idle_observer_does_not_cache_a_commit_racing_with_the_plan(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _, store, admission = build(tmp_path, Clock())
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    calls, waits = [], []
    def claim_ready():
        calls.append(1)
        if len(calls) == 1:
            with store.transaction() as db:
                store.set_runtime(db, 'concurrent-commit', {'state':'ready'})
        admission._idle_empty = True
        return ()
    monkeypatch.setattr(admission, 'claim_ready', claim_ready)
    class FakeEvent:
        def is_set(self): return False
        def clear(self): pass
        def wait(self, delay):
            waits.append(delay)
            if len(waits) == 2:
                admission._stop.set()
            return False
    admission._event = FakeEvent()
    admission._loop()
    assert len(calls) == 2 and waits == [5.0, 5.0]


def test_idle_observer_rechecks_at_thirty_seconds_without_full_scans_each_second(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import time
    from services import pool_admission
    _, _, admission = build(tmp_path, Clock())
    admission._recovery_thread = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(admission, '_start_image_capability_refresh', lambda: None)
    tick = [0.0]
    monkeypatch.setattr(pool_admission, 'time', SimpleNamespace(monotonic=lambda: tick[0], time=time.time, sleep=time.sleep))
    plans=[]
    def claim_ready():
        plans.append(tick[0])
        admission._idle_empty = True
        return ()
    monkeypatch.setattr(admission, 'claim_ready', claim_ready)
    class FakeEvent:
        def clear(self): pass
        def wait(self, delay):
            tick[0] += delay
            if tick[0] >= 65:
                admission._stop.set()
            return False
    admission._event = FakeEvent()
    admission._loop()
    assert plans == [0, 30, 60]


def test_quota_observation_times_share_the_first_round_deadline():
    from datetime import datetime, timezone
    from test.test_pool_admission import AdmissionTests
    case = AdmissionTests(methodName='runTest')
    case.setUp()
    try:
        case.write_accounts(2)
        case.clock.now = datetime.now(timezone.utc).timestamp()
        now = case.clock.now
        for index, observed in enumerate((now - 600, now)):
            case.accounts.update_account(f'fixture-token-{index}', {
                'limits_progress':[{'feature_name':'fixture-text', 'remaining':0},
                                   {'feature_name':'image_gen', 'remaining':0}],
                'capacity_observed_at':datetime.fromtimestamp(observed, timezone.utc).isoformat(),
                'quota':0}, quiet=True)
        case.submit('original', source='internal:listing')
        assert case.admission.claim_next() is None
        assert case.admission._quota_checks == {'account-0':now + 1200, 'account-1':now + 1200}
    finally:
        case.doCleanups()
