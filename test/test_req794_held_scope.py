"""Bound continuations recheck their original held place under the writer."""
from test.test_product_work_admission import runtime, _queued_product_continuation, receipt


def test_bound_refill_rechecks_only_observed_product_even_with_old_fairness(runtime, monkeypatch):
    _, _, store, admission, _, _ = runtime
    _queued_product_continuation(runtime, 'current', 0)
    row = receipt(runtime, 'text', 'owner-a', 'current')
    key = row['_product_work_key']
    from types import SimpleNamespace
    admission.listing_executor = SimpleNamespace(deferred=lambda: set())
    with store.transaction() as db:
        parent = store.runtime(db, key)
        parent['product_ref'] = 'product-work-v1:synthetic'
        parent['admission_control'] = {'state':'active', 'version':0, 'slot_held':True}
        store.set_runtime(db, key, parent)
        fairness = store.runtime(db, 'fairness', {})
        fairness.setdefault('products', {})['account-0'] = [key]
        fairness['products']['irrelevant-account'] = [f'product_work:old-{i}' for i in range(1001)]
        store.set_runtime(db, 'fairness', fairness)
    calls=[]
    original = admission._held_conversations
    def observed(db, keys=None):
        calls.append((db.in_transaction, keys))
        return original(db, keys)
    monkeypatch.setattr(admission, '_held_conversations', observed)
    claims = admission.claim_ready()
    assert [claim.request_id for claim in claims] == ['current']
    assert calls[0] == (True, None)
    assert calls[1][0] is True and calls[1][1] == {key}


def test_two_rounds_of_24_across_restarted_concurrent_planners(runtime, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from test.test_product_work_admission import text_submit, finish, update_receipt
    from test.test_pool_admission import build
    clock, _, store, first, _, _ = runtime
    settings = lambda: {'image_account_concurrency':4, 'codex_max_concurrency':4, 'chat_account_concurrency':12}
    first.settings = settings
    _, _, second = build(tmp_path, clock)
    second.settings = settings

    def collect(schedulers):
        found=[]
        with ThreadPoolExecutor(max_workers=2) as jobs:
            for _ in range(24):
                groups=list(jobs.map(lambda worker: worker.claim_ready(), schedulers))
                current=[item for group in groups for item in group]
                if not current:
                    break
                found.extend(current)
        return found

    for i in range(24):
        text_submit(runtime, f'round-one-{i}', product=f'round-one-{i}')
    claims=collect((first, second))
    assert len(claims) == len({c.request_id for c in claims}) == 24
    for claim in claims:
        finish(runtime, 'text', claim.owner, claim.request_id)
        update_receipt(runtime, 'text', claim.owner, claim.request_id, content=f'saved-{claim.request_id}')
    _, _, restarted = build(tmp_path, clock)
    restarted.settings = settings
    for i in range(24):
        text_submit(runtime, f'round-two-{i}', product=f'round-two-{i}')
    next_claims=collect((first, restarted))
    assert len(next_claims) == len({c.request_id for c in next_claims}) == 24
    assert {c.request_id for c in claims}.isdisjoint({c.request_id for c in next_claims})
    assert all(receipt(runtime, 'text', c.owner, c.request_id)['content'] == f'saved-{c.request_id}' for c in claims)
    assert all(not receipt(runtime, 'text', c.owner, c.request_id)['_submission_started'] for c in next_claims)


def test_two_rounds_of_24_continue_the_original_accounts_after_restart(runtime, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from test.test_product_work_admission import finish, update_receipt
    from test.test_pool_admission import build
    clock, _, _, first, _, _ = runtime
    settings = lambda: {'image_account_concurrency':4, 'codex_max_concurrency':4, 'chat_account_concurrency':12}
    first.settings = settings
    _, _, second = build(tmp_path, clock)
    second.settings = settings

    def collect(workers):
        result=[]
        with ThreadPoolExecutor(max_workers=2) as executor:
            for _ in range(24):
                groups=list(executor.map(lambda worker: worker.claim_ready(), workers))
                batch=[claim for group in groups for claim in group]
                if not batch:
                    break
                result.extend(batch)
        return result

    for round_no in (1, 2):
        for i in range(24):
            _queued_product_continuation(runtime, f'continue-{round_no}-{i}', i % 2)
        claims=collect((first, second))
        assert len(claims) == len({claim.request_id for claim in claims}) == 24
        for claim in claims:
            index=int(claim.request_id.rsplit('-', 1)[1])
            saved=receipt(runtime, 'text', claim.owner, claim.request_id)
            assert saved['provider_account_identity'] == f'account-{index % 2}'
            assert saved['provider_binding_id'] == f'binding-{index % 2}'
            assert saved['conversation_id'] == f'conversation-{claim.request_id}'
            assert saved['_submission_started'] is False
            finish(runtime, 'text', claim.owner, claim.request_id)
            update_receipt(runtime, 'text', claim.owner, claim.request_id, content=f'saved-{claim.request_id}')
        _, _, second = build(tmp_path, clock)
        second.settings = settings


def test_new_held_product_is_discovered_next_without_stealing_original(runtime, monkeypatch):
    from types import SimpleNamespace
    _, _, store, admission, _, _ = runtime
    for i in range(2):
        _queued_product_continuation(runtime, f'candidate-{i}', i)
    keys = [receipt(runtime, 'text', 'owner-a', f'candidate-{i}')['_product_work_key'] for i in range(2)]
    admission.listing_executor = SimpleNamespace(deferred=lambda: set())
    with store.transaction() as db:
        for key in keys:
            parent=store.runtime(db,key)
            parent['product_ref']='product-work-v1:synthetic'
            parent['admission_control']={'state':'active', 'version':0, 'slot_held':True}
            store.set_runtime(db,key,parent)
        fair=store.runtime(db,'fairness',{})
        fair['products']={'account-0':[keys[0]]}
        store.set_runtime(db,'fairness',fair)
    read=admission._read_account_authority
    added=[]
    def interleave():
        if not added:
            with store.transaction() as db:
                fair=store.runtime(db,'fairness',{})
                fair['products']['account-1']=[keys[1]]
                store.set_runtime(db,'fairness',fair)
            added.append(True)
        return read()
    monkeypatch.setattr(admission, '_read_account_authority', interleave)
    assert [claim.request_id for claim in admission.claim_ready()] == ['candidate-0']
    assert [claim.request_id for claim in admission.claim_ready()] == ['candidate-1']
