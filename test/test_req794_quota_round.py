"""Synthetic quota-round observations; no provider network calls."""
from datetime import datetime, timezone
import multiprocessing

import test.test_pool_admission as fixtures


def _depleted_case(case, *, count=1, aged=1800):
    case.write_accounts(count)
    case.clock.now = datetime.now(timezone.utc).timestamp()
    now = case.clock.now
    for index in range(count):
        case.accounts.update_account(f'fixture-token-{index}', {
            'limits_progress':[{'feature_name':'fixture-text', 'remaining':0},
                               {'feature_name':'image_gen', 'remaining':0}],
            'capacity_observed_at':datetime.fromtimestamp(now - aged, timezone.utc).isoformat(),
            'quota':0}, quiet=True)
    return now


def quota_probe_worker(root, now, ready, start, calls):
    clock = fixtures.Clock(); clock.now = now
    accounts, _, admission = fixtures.build(root, clock)
    admission.claim_next()
    def unavailable(ref):
        calls.put(ref)
        raise RuntimeError('synthetic temporary unavailability')
    accounts.refresh_image_capability = unavailable
    ready.put(True)
    start.wait(10)
    admission._refresh_waiting_image_capabilities()


def test_temporary_unavailable_account_is_checked_only_once_per_round():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case)
        for n in range(3): case.submit(f'original-{n}', source='internal:listing')
        case.submit('other-workload', source='internal:content')
        assert case.admission.claim_next() is None
        seen=[]
        def unavailable(ref):
            seen.append(ref)
            raise RuntimeError('synthetic temporary unavailability')
        case.accounts.refresh_image_capability=unavailable
        case.admission._refresh_waiting_image_capabilities()
        case.clock.now=now+30
        case.admission._refresh_waiting_image_capabilities()
        assert len(seen)==1
    finally:
        case.doCleanups()


def test_two_processes_claim_a_depleted_account_once():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case)
        for n in range(3): case.submit(f'original-{n}', source='internal:listing')
        case.submit('other-workload', source='internal:content')
        mp=multiprocessing.get_context('spawn')
        ready, calls, start=mp.Queue(),mp.Queue(),mp.Event()
        children=[mp.Process(target=quota_probe_worker,args=(str(case.root),now,ready,start,calls)) for _ in range(2)]
        for child in children: child.start()
        for child in children: assert ready.get(timeout=10)
        start.set()
        for child in children:
            child.join(10)
            assert child.exitcode == 0
        from queue import Empty
        refs=[calls.get(timeout=5)]
        try:
            refs.append(calls.get(timeout=.2))
        except Empty:
            pass
        assert len(refs) == 1
    finally:
        case.doCleanups()


def test_failed_metadata_is_unknown_but_remains_due_next_round():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case)
        case.submit('original', source='internal:listing')
        assert case.admission.claim_next() is None
        calls=[]
        def fail(ref):
            calls.append(ref)
            case.accounts.update_account('fixture-token-0', {
                'capacity_read_failed_at':datetime.fromtimestamp(case.clock.now, timezone.utc).isoformat()}, quiet=True)
        case.accounts.refresh_image_capability=fail
        case.admission._refresh_waiting_image_capabilities()
        case.clock.now=now+30
        case.admission.claim_next()
        assert case.admission._quota_checks['account-0'] == now+1800
        assert 'account-0' in case.admission._quota_exclusive
        assert case.accounts.automatic_refresh_candidates(['fixture-token-0']) == []
        case.admission._refresh_waiting_image_capabilities()
        assert len(calls)==1
        with case.store.connect() as db:
            saved=case.store.read_receipt(db,'text','happy','original')
            assert saved.get('upstream_outcome') != 'completed'
            assert 'quota_exhausted' not in (saved.get('waiting') or {}).get('reasons', [])
        case.accounts.update_account('fixture-token-0', {
            'capacity_read_failed_at':None,
            'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat(),
            'limits_progress':[{'feature_name':'fixture-text','remaining':2},
                               {'feature_name':'image_gen','remaining':2}], 'quota':2},quiet=True)
        resumed=case.admission.claim_next()
        assert resumed and resumed.request_id=='original'
    finally:
        case.doCleanups()


def test_staggered_observations_cannot_postpone_the_first_group_check():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case,count=2,aged=0)
        case.accounts.update_account('fixture-token-0', {
            'capacity_observed_at':datetime.fromtimestamp(now-600,timezone.utc).isoformat()}, quiet=True)
        case.submit('original',source='internal:listing')
        assert case.admission.claim_next() is None
        first=now+1200
        assert set(case.admission._quota_checks.values())=={first}
        case.clock.now=now+300
        for index in range(2):
            case.accounts.update_account(f'fixture-token-{index}', {
                'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat()}, quiet=True)
        assert case.admission.claim_next() is None
        assert set(case.admission._quota_checks.values())=={first}
        seen=[]
        case.accounts.refresh_image_capability=lambda ref: seen.append(ref)
        case.clock.now=first+1
        for index in range(2):
            case.accounts.update_account(f'fixture-token-{index}', {
                'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat()}, quiet=True)
        assert case.admission.claim_next() is None
        assert set(case.admission._quota_checks.values())=={first}
        case.admission._refresh_waiting_image_capabilities()
        assert len(seen)==len(set(seen))==2
        assert case.admission.claim_next() is None
        assert set(case.admission._quota_checks.values())=={first+1+1800}
    finally:
        case.doCleanups()


def test_interrupted_first_claim_does_not_lose_remaining_three_accounts():
    from services.quota_wait import claim_round
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case,count=4)
        case.submit('original',source='internal:listing')
        assert case.admission.claim_next() is None
        claimed=claim_round(case.store,'account-0',now)  # process exits before a receipt
        assert claimed
        with case.store.connect() as db:
            attempt=case.store.runtime(db,'quota_recheck_rounds')['groups'][claimed]['attempts']['account-0']
            assert attempt['outcome']=='unknown'
        accounts, _, restarted=fixtures.build(case.root,case.clock)
        assert restarted.claim_next() is None
        with case.store.connect() as db:
            original=case.store.read_receipt(db,'text','happy','original')
            assert 'quota_exhausted' not in (original.get('waiting') or {}).get('reasons', [])
        seen=[]
        accounts.refresh_image_capability=lambda ref: seen.append(ref)
        restarted._refresh_waiting_image_capabilities()
        assert len(seen)==len(set(seen))==3
        assert accounts.pool_account_ref(accounts.list_accounts()[0]) not in seen
        assert restarted.claim_next() is None
        assert set(restarted._quota_checks.values())=={now+1800}
    finally:
        case.doCleanups()


def test_distinct_authorized_cohorts_do_not_block_each_other(tmp_path):
    from services.quota_wait import schedule_rounds,claim_round,record_round_observation
    from services.task_store import TaskStore
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    groups={('model','text',None):{'deadlines':{'shared':100,'a':100},'refs':[]},
            ('model','text','shared'):{'deadlines':{'shared':100},'refs':[]}}
    with store.transaction() as db:
        schedule_rounds(store,db,groups,{}, {},100)
    claimed=claim_round(store,'shared',100)
    assert claimed
    record_round_observation(store,'shared',claimed, {
        'capacity_observed_at':datetime.fromtimestamp(100,timezone.utc).isoformat(),
        'limits_progress':[{'feature_name':'model','remaining':0}]}, 100)
    assert claim_round(store,'shared',100)
    assert not claim_round(store,'shared',100)
    assert claim_round(store,'a',100)


def test_new_available_account_resumes_without_waiting_for_round():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case,count=2,aged=0)
        case.submit('original',source='internal:listing')
        assert case.admission.claim_next() is None
        case.clock.now=now+60
        case.accounts.update_account('fixture-token-1', {
            'limits_progress':[{'feature_name':'fixture-text','remaining':5},
                               {'feature_name':'image_gen','remaining':5}],
            'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat(),
            'quota':5},quiet=True)
        claim=case.admission.claim_next()
        assert claim and claim.request_id=='original'
        assert claim.receipt()['provider_account_identity']=='account-1'
        assert case.calls == []
    finally:
        case.doCleanups()


def test_unrelated_timestamp_change_without_refresh_does_not_complete_other_capability():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case)
        case.submit('text-original',source='internal:listing')
        case.image('image-original')
        assert case.admission.claim_next() is None
        case.accounts.update_account('fixture-token-0', {
            'capacity_observed_at':datetime.fromtimestamp(now,timezone.utc).isoformat()}, quiet=True)
        assert case.admission.claim_next() is None
        seen=[]
        case.accounts.refresh_image_capability=lambda ref:seen.append(ref)  # no new observation
        case.admission._refresh_waiting_image_capabilities()
        case.clock.now=now+30
        case.admission.claim_next()
        case.admission._refresh_waiting_image_capabilities()
        assert len(seen)==2  # distinct due capabilities remain independent
    finally:
        case.doCleanups()


def test_claimed_round_stays_unknown_until_fresh_matching_capability_receipt(tmp_path):
    from services.quota_wait import schedule_rounds,claim_round,record_round_observation
    from services.task_store import TaskStore
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    groups={('model','text',None):{'deadlines':{'account':100},'refs':[]}}
    with store.transaction() as db:
        schedule_rounds(store,db,groups,{}, {},100)
    key=claim_round(store,'account',100)
    def outcome():
        with store.connect() as db:
            return store.runtime(db,'quota_recheck_rounds')['groups'][key]['attempts']['account']['outcome']
    record_round_observation(store,'account',key, {
        'capacity_observed_at':datetime.fromtimestamp(101,timezone.utc).isoformat(),
        'limits_progress':[{'feature_name':'other','remaining':0}]}, 101)
    assert outcome()=='unknown'
    record_round_observation(store,'account',key, {
        'capacity_observed_at':datetime.fromtimestamp(99,timezone.utc).isoformat(),
        'limits_progress':[{'feature_name':'model','remaining':0}]}, 101)
    assert outcome()=='unknown'
    record_round_observation(store,'account',key, {
        'capacity_observed_at':datetime.fromtimestamp(101,timezone.utc).isoformat(),
        'limits_progress':[{'feature_name':'model','remaining':0}]}, 101)
    assert outcome()=='confirmed'


def test_temporarily_unavailable_peer_does_not_move_the_first_deadline():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case,count=2,aged=0)
        case.accounts.update_account('fixture-token-0', {
            'capacity_observed_at':datetime.fromtimestamp(now-600,timezone.utc).isoformat()},quiet=True)
        case.submit('original',source='internal:listing')
        assert case.admission.claim_next() is None
        assert set(case.admission._quota_checks.values())=={now+1200}
        case.clock.now=now+300
        case.accounts.update_account('fixture-token-0', {
            'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat()},quiet=True)
        case.accounts.update_account('fixture-token-1', {'status':'异常'},quiet=True)
        assert case.admission.claim_next() is None
        assert case.admission._quota_checks['account-0']==now+1200
        case.clock.now=now+600
        case.accounts.update_account('fixture-token-1', {'status':'正常',
            'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat()},quiet=True)
        assert case.admission.claim_next() is None
        assert set(case.admission._quota_checks.values())=={now+1200}
    finally:
        case.doCleanups()


def test_peer_returns_mid_round_without_repeating_a_checked_account():
    case=fixtures.AdmissionTests(methodName='runTest');case.setUp()
    try:
        now=_depleted_case(case,count=2,aged=0)
        case.accounts.update_account('fixture-token-0', {
            'capacity_observed_at':datetime.fromtimestamp(now-600,timezone.utc).isoformat()},quiet=True)
        case.submit('original',source='internal:listing')
        assert case.admission.claim_next() is None
        case.clock.now=now+300
        case.accounts.update_account('fixture-token-1', {'status':'异常'},quiet=True)
        assert case.admission.claim_next() is None
        refs={case.accounts.pool_account_ref(a):a['provider_account_identity'] for a in case.accounts.list_accounts()}
        seen=[]
        case.accounts.refresh_image_capability=lambda ref: seen.append(refs[ref])
        case.clock.now=now+1200
        case.admission._refresh_waiting_image_capabilities()
        assert seen==['account-0']
        assert case.admission.claim_next() is None
        case.clock.now=now+1300
        case.accounts.update_account('fixture-token-1', {'status':'正常',
            'capacity_observed_at':datetime.fromtimestamp(case.clock.now,timezone.utc).isoformat()},quiet=True)
        assert case.admission.claim_next() is None
        case.admission._refresh_waiting_image_capabilities()
        assert seen==['account-0','account-1']
    finally:
        case.doCleanups()
