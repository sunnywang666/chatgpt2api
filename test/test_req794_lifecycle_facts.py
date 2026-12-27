"""One product has separate answer, execution, conversation and delivery facts."""
import pytest

from services.product_work import product_lifecycle, _saved_current_session_result


@pytest.mark.parametrize('state', ['queued', 'active', 'closing', 'completed', 'failed', 'cancelled'])
@pytest.mark.parametrize('saved', [False, True])
@pytest.mark.parametrize('execution_held', [False, True])
def test_24_product_lifecycle_combinations_do_not_conflate_slots(state, saved, execution_held):
    closed = state in {'completed', 'failed', 'cancelled'}
    parent = {'state': state, 'results_saved': saved, 'slot_held': not closed,
              'cleanup_pending': not closed,
              'admission_control': {'state': 'active', 'version': 0, 'slot_held': execution_held}}
    facts = product_lifecycle(parent)
    assert facts['answers_saved'] is saved
    assert facts['execution_slot_held'] is execution_held
    assert facts['conversation_closed'] is closed
    assert facts['material_released'] is False
    assert 'material_ready' not in facts  # Workbench verifies complete sale material.


@pytest.mark.parametrize('patch', [
    {'status':'unknown'}, {'upstream_outcome':'unknown'}, {'upstream_unfinished':True},
    {'content':''}, {'_submission_started':False}, {'_turn_reserved':True},
])
def test_unknown_or_incomplete_original_is_not_a_saved_answer(patch):
    original = {'status':'succeeded', 'upstream_outcome':'completed', '_submission_started':True,
                '_executing':False, '_turn_reserved':False, 'upstream_unfinished':False,
                'content':'complete synthetic reply'}
    assert _saved_current_session_result(original)
    assert not _saved_current_session_result({**original, **patch})


def test_material_release_does_not_depend_on_archive_slot_truthiness():
    parent = {'state':'completed', 'results_saved':True, 'slot_held':False, 'cleanup_pending':False,
              'admission_control':{'state':'active','version':1,'slot_held':False}, 'material_released':True}
    assert product_lifecycle(parent)['material_released']
    assert not product_lifecycle({**parent, 'material_released':'true'})['material_released']
    assert not product_lifecycle({**parent, 'state':'closing'})['conversation_closed']
    assert not product_lifecycle({**parent, 'cleanup_pending':True})['conversation_closed']


def test_successor_conflicts_are_exact_without_scanning_unrelated_history(tmp_path):
    import json
    from services.task_store import TaskStore
    store = TaskStore(tmp_path / 'tasks.sqlite3')
    with store.transaction() as db:
        records = [
            ('owner', 'child', {'_supersedes_request_id':'root', '_codex_fallback_of':'root', 'status':'succeeded'}),
            ('owner', 'conflict', {'_codex_fallback_of':'root', 'status':'failed'}),
            ('other', 'wrong-owner', {'_supersedes_request_id':'root', 'status':'unknown'}),
            ('owner', 'descendant', {'_supersedes_request_id':'child', 'status':'queued'}),
        ]
        records.extend(('owner', f'old-{i}', {'_supersedes_request_id':f'unrelated-{i}', 'status':'succeeded'})
                       for i in range(1001))
        db.executemany('INSERT INTO requests VALUES(?,?,?,?)',
                       ((owner, rid, 'hash', json.dumps(row)) for owner, rid, row in records))
        all_links = store.text_successor_links(db)
        traced = []
        db.set_trace_callback(traced.append)
        selected = store.text_successor_links(db, keys={('owner','root'),('owner','child')})
        db.set_trace_callback(None)
        assert selected == {key:value for key,value in all_links.items() if key in {('owner','root'),('owner','child')}}
        assert selected[('owner','root')] == {'child','conflict'}
        assert selected[('owner','child')] == {'descendant'}
        assert len(traced) == 2
        for sql in traced:
            plan = ' '.join(str(row) for row in db.execute('EXPLAIN QUERY PLAN ' + sql))
            assert 'SEARCH r USING' in plan and 'successor_' in plan


def test_skipped_product_does_not_rewrite_unchanged_original_image(tmp_path):
    """Once retained, a main image stays in its original receipt without a second write."""
    import base64
    from test.test_product_work import runtime as runtime_fixture, IDENTITY
    from test.test_req794_work_delivery import setup_work
    # The shared fixture is invoked by pytest through its wrapped factory here
    # so this test still creates only its own synthetic task store.
    runtime = runtime_fixture.__wrapped__(tmp_path)
    service, store, _, request = setup_work(runtime, skipped=True)
    with store.transaction() as db:
        image = store.read_receipt(db, 'image', 'owner', 'image')
        image['data'][0].pop('revised_prompt', None)
        store.write_receipt(db, 'image', 'owner', 'image', image)
        db.execute('CREATE TABLE observed_image_updates(n INTEGER)')
        db.execute('CREATE TRIGGER observed_image_update AFTER UPDATE ON image_requests '
                   'BEGIN INSERT INTO observed_image_updates VALUES(1); END')
    assert service.deliver(IDENTITY, **request)['released']
    with store.connect() as db:
        assert db.execute('SELECT count(*) FROM observed_image_updates').fetchone()[0] == 0
        image = store.read_receipt(db, 'image', 'owner', 'image')
    assert base64.b64decode(image['data'][0]['b64_json']) == b'original-main'


def test_malformed_parent_state_never_proves_conversation_closed():
    facts = product_lifecycle({'state': [], 'results_saved': True,
                               'slot_held': False, 'cleanup_pending': False})
    assert facts['conversation_closed'] is False
