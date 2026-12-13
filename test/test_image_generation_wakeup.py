"""Wake admission only after a single original image result is durable."""
from services.image_task_service import ImageTaskService
from services.task_store import TaskStore
from test.test_image_thread_continuity import runtime, WHO
import pytest


def test_native_result_wakes_before_handler_download(runtime, monkeypatch):
    r = runtime
    r.submit('wake-native')
    wakes = []
    original_wake = r.admission.wake
    def wake():
        receipt = r.read('wake-native')
        if receipt.get('result_file_ids'):
            wakes.append(receipt)
        original_wake()
    monkeypatch.setattr(r.admission, 'wake', wake)
    update = r.service._update_task
    at_result = []
    def checked_update(key, **changes):
        update(key, **changes)
        if changes.get('result_file_ids'):
            at_result.append(len(wakes))
    monkeypatch.setattr(r.service, '_update_task', checked_update)
    r.state.fail_after_result = True
    r.admission.execute(r.admission.claim_next())
    assert at_result == [1]
    assert wakes
    assert wakes[0]['request_message_id'] and wakes[0]['upstream_unfinished'] is False
    assert not wakes[0].get('data')


def test_original_recovery_wakes_before_downloading(runtime, monkeypatch):
    r = runtime
    r.state.tool_leaf = True
    r.state.fail_after_send = True
    r.submit('wake-recovery')
    r.admission.execute(r.admission.claim_next())
    original = r.read('wake-recovery')
    r.state.fail_after_send = False
    wakes = []
    original_wake = r.admission.wake
    def wake():
        receipt = r.read('wake-recovery')
        if receipt.get('result_file_ids'):
            wakes.append(receipt)
        original_wake()
    monkeypatch.setattr(r.admission, 'wake', wake)
    from services.protocol import conversation
    backend = conversation.OpenAIBackendAPI
    download = backend.download_image_bytes
    def checked_download(self, urls):
        assert len(wakes) == 1, 'must wake after durable IDs and before downloading'
        return download(self, urls)
    monkeypatch.setattr(backend, 'download_image_bytes', checked_download)
    restarted = ImageTaskService(r.root / 'images.json', store=TaskStore(r.store.path), admission=r.admission)
    restarted._run_resume_poll('happy:wake-recovery', original['conversation_id'], 5, '', WHO,
                               'edit', 'gpt-image-2', False, False)
    assert len(wakes) == 1 and wakes[0]['request_message_id'] == original['request_message_id']
    assert len(r.state.sends) == 1


@pytest.mark.parametrize('change', [
    {'_expected_sends': 2, 'request_message_id': 'original', 'result_file_ids': ['file'], 'upstream_unfinished': False},
    {'request_message_id': '', 'result_file_ids': ['file'], 'upstream_unfinished': False},
    {'request_message_id': 'original', '_pending_image_result_ids': {'file_ids': ['file']}},
    {'request_message_id': 'original', 'result_file_ids': ['file'], 'upstream_unfinished': True},
])
def test_unqualified_receipts_do_not_wake(runtime, monkeypatch, change):
    r = runtime
    r.submit('unqualified')
    wakes = []
    monkeypatch.setattr(r.admission, 'wake', lambda: wakes.append(True))
    r.service._update_task('happy:unqualified', **change)
    assert not wakes


def test_failed_persistence_does_not_wake(runtime, monkeypatch):
    r = runtime
    r.submit('failed-save')
    wakes = []
    monkeypatch.setattr(r.admission, 'wake', lambda: wakes.append(True))
    def fail_save(**_kwargs):
        raise OSError('fixture disk error')
    monkeypatch.setattr(r.service, '_save_locked', fail_save)
    with pytest.raises(OSError):
        r.service._update_task('happy:failed-save', request_message_id='original',
                               result_file_ids=['file'], upstream_unfinished=False)
    assert not wakes
