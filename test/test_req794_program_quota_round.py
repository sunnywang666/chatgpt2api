"""The original bound program's metadata sweep remains one eligible pool."""
from datetime import datetime, timezone
import time
import pytest
from test.test_listing_program import runtime, program, rules, begin, next_turn, series_answer, row, OWNER, PRIOR


@pytest.mark.parametrize("all_features_depleted", [False, True])
def test_bound_program_staggered_account_observations_share_sweep(runtime, monkeypatch, all_features_depleted):
    clock, accounts, store, pool, text, images = runtime
    clock.now=int(time.time())-2
    class WallClock(datetime):
        @classmethod
        def now(cls,tz=None): return cls.fromtimestamp(clock.now,tz)
    monkeypatch.setattr('services.owned_accounts.datetime',WallClock)
    pool.listing_executor=program.ListingExecutor(text,images,rules)
    begin(runtime)
    first=next_turn(runtime);series_answer(runtime,first)
    key,=program.ready_keys(store)
    assert program.advance_one(text,images,key,rules)
    bound=row(runtime,'text',OWNER,PRIOR)['provider_account_identity']
    for index in range(2):
        accounts.update_account(f'fixture-token-{index}', {
            'limits_progress':[{'feature_name':'fixture-text','remaining':0},
                               {'feature_name':'image_gen','remaining':0 if all_features_depleted else 99}],
            'capacity_observed_at':datetime.fromtimestamp(clock.now-(600 if index==0 else 0),timezone.utc).isoformat(),
            'capacity_used_since_observation':False},quiet=True)
    assert pool.claim_next() is None
    assert bound in pool._quota_checks
    assert pool._quota_checks=={'account-0':clock.now+1200,'account-1':clock.now+1200}

    refs={accounts.pool_account_ref(account):account["provider_account_identity"] for account in accounts.admission_accounts()}
    seen=[]
    def refresh(ref):
        identity=refs[ref];seen.append(identity)
        token='fixture-token-0' if identity=='account-0' else 'fixture-token-1'
        if identity=='account-0':
            accounts.update_account(token, {'capacity_read_failed_at':datetime.fromtimestamp(clock.now,timezone.utc).isoformat()}, quiet=True)
        else:
            accounts.update_account(token, {'capacity_observed_at':datetime.fromtimestamp(clock.now,timezone.utc).isoformat()}, quiet=True)
    monkeypatch.setattr(accounts,'refresh_image_capability',refresh)
    clock.now+=1200
    assert pool._refresh_waiting_image_capabilities()
    assert set(seen)=={'account-0','account-1'}
    assert pool.claim_next() is None
    assert set(pool._quota_checks.values())=={clock.now+1800}
    waiting=row(runtime,'text',OWNER,PRIOR).get('waiting') or {}
    assert 'quota_exhausted' not in waiting.get('reasons',[])
    candidates=accounts.automatic_refresh_candidates(['fixture-token-0'])
    assert candidates == ([] if all_features_depleted else ['fixture-token-0'])


@pytest.mark.parametrize("ordinary_bound", [False, True])
def test_two_bound_programs_share_only_the_same_verified_pool(tmp_path, ordinary_bound):
    from types import SimpleNamespace
    from services.admission_planner import RequestRef
    from services.quota_wait import depleted_checks, schedule_rounds, claim_round
    from services.task_store import TaskStore
    store=TaskStore(tmp_path/'text_tasks.sqlite3')
    now=2000.0
    requests=[]; receipts=[]
    with store.transaction() as db:
        for i in range(2):
            rid=f'original-{i}';key=f'product_work:synthetic-{i}';program_id=f'program-{i}'
            state={'id':program_id,'owner':'owner','status':'waiting',
                   'turns':[{'kind':'text','rid':rid,'step_ref':'step'}]}
            parent={'owner':'owner','state':'active','_listing_program':program_id,
                    'members':program._program_members(state),
                    'admission_control':{'state':'active','version':0,'slot_held':False}}
            store.set_runtime(db,'listing_program:'+key,state);store.set_runtime(db,key,parent)
            receipt={'_product_work_key':key,'_listing_program':program_id,'_source':'internal:listing',
                     'status':'queued','_input_ref':'synthetic','_submission_started':False,
                     '_turn_reserved':False,'_executing':False,'_execution_timeline':[]}
            receipts.append(('text','owner',rid,receipt))
            requests.append(SimpleNamespace(ref=RequestRef('owner','text',rid),route='chat',state='queued',
                ready_at=0,payload_saved=True,send_count_valid=True,needs=(),model='model',operation='text',
                bound_account=f'account-{i}'))
        if ordinary_bound:
            requests.append(SimpleNamespace(ref=RequestRef('owner','text','ordinary'),route='chat',state='queued',
                ready_at=0,payload_saved=True,send_count_valid=True,needs=(),model='model',operation='text',
                bound_account='account-0'))
        rows=[{'provider_account_identity':f'account-{i}','status':'正常',
               'limits_progress':[{'feature_name':'model','remaining':0}],
               'capacity_observed_at':datetime.fromtimestamp(now-1800+i*300,timezone.utc).isoformat()}
              for i in range(2)]
        offers=[SimpleNamespace(account=f'account-{i}',route='chat',model='model',operation='text',
                                ineligible_reasons=('model_limit_zero',),enabled=False,quota_refused_at=None)
                for i in range(2)]
        snapshot=SimpleNamespace(requests=requests,offers=offers)
        groups={}
        checks,waits,_=depleted_checks(snapshot,rows,now,groups_out=groups)
        program.additional_quota_checks(store,db,snapshot,rows,receipts,checks,now,groups_out=groups,waits=waits)
        assert len(groups)==(2 if ordinary_bound else 1)
        if ordinary_bound:
            assert [ref.request_id for ref in groups[('model','text','account-0')]['refs']]==['ordinary']
        checks,_=schedule_rounds(store,db,groups,checks,waits,now)
        assert checks=={'account-0':now,'account-1':now}
    assert claim_round(store,'account-0',now)
    assert claim_round(store,'account-1',now)
    if ordinary_bound:
        assert claim_round(store,'account-0',now)
    assert not claim_round(store,'account-0',now)
