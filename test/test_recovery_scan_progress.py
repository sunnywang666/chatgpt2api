"""Actual locator + SQLite receipts; upstream reads are controlled, never model POSTs."""
import copy
import hashlib
import json
from unittest import mock

import pytest

from services.conversation_binding_service import (
    ConversationBindingError, ConversationBindingService as Binding,
    RECOVERY_CONVERSATION_SCAN_FIELD as SCAN, TextRecoveryReason,
)
from services.public_chat_service import project_public_chat_receipt
from services.text_task_service import TextTaskService


class Clock:
    def __init__(self):
        self.wall, self.tick = 1000.0, 100.0
    def advance(self, value=31):
        self.wall += value
        self.tick += value


@pytest.fixture
def clock():
    c = Clock()
    with mock.patch('services.conversation_binding_service.time.time', side_effect=lambda: c.wall), \
         mock.patch('services.conversation_binding_service.time.monotonic', side_effect=lambda: c.tick):
        yield c


def receipt():
    return {'request_id': 'original', 'model': 'fixture-text', 'created_at': 1.0,
            'provider_binding_id': 'original-binding', 'provider_account_identity': 'original-account',
            'client_conversation_id': 'original-session', 'request_message_id': 'original-user',
            'request_parent_message_id': 'original-parent'}


def document(cid, match=False):
    mapping = {}
    if match:
        mapping = {
            'original-user': {'parent': 'original-parent', 'message': {
                'id': 'original-user', 'author': {'role': 'user'}}},
            'original-answer': {'parent': 'original-user', 'message': {
                'id': 'original-answer', 'author': {'role': 'assistant'},
                'status': 'finished_successfully', 'end_turn': True, 'channel': 'final',
                'content': {'content_type': 'text', 'parts': ['the original answer']}}},
        }
    return {'conversation_id': cid, 'mapping': mapping, 'current_node': 'original-answer'}


def http_error(status, retry=None):
    from utils.helper import UpstreamHTTPError
    return UpstreamHTTPError('/private?DO_NOT_STORE_URL', status, {'secret': 'DO_NOT_STORE_BODY'}, retry)


class Backend:
    def __init__(self, rows):
        self.rows = dict(rows)
        self.calls, self.pages = [], []
    def _list_recent_conversations(self, *, limit, offset, **_):
        self.pages.append(offset)
        return [{'id': k} for k in list(self.rows)[offset:offset+limit]]
    def _get_conversation(self, cid, *, timeout_secs, **_kwargs):
        self.calls.append((cid, timeout_secs))
        value = self.rows[cid]
        if callable(value):
            value = value(timeout_secs)
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)


def scan_error(backend, row):
    with pytest.raises(ConversationBindingError) as info:
        Binding._locate_text_request_conversation(backend, row)
    error = info.value
    if isinstance(error.recovery_scan, dict):
        row[SCAN] = copy.deepcopy(error.recovery_scan)
    return error


def test_bad_candidate_does_not_hide_later_match_or_count_as_absence(clock):
    row = receipt()
    backend = Backend([('bad', http_error(404)), ('match', document('match', True))])
    error = scan_error(backend, row)
    assert [c[0] for c in backend.calls] == ['bad', 'match']
    assert error.code == 'RECOVERY_READ_FAILED'
    assert row[SCAN]['matches'][0]['conversation_id'] == 'match'
    assert row[SCAN]['next_index'] == 1
    assert 'bad' in row[SCAN]['failed_reads']
    assert not error.conversation_id  # provisional match is not adopted
    assert error.recovery_reason != TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value


def test_retry_wait_does_not_revisit_completed_candidates(clock):
    row = receipt()
    backend = Backend([('bad', http_error(404)), ('match', document('match', True))])
    scan_error(backend, row)
    scan_error(backend, row)
    assert len(backend.calls) == 2
    backend.rows['bad'] = document('bad')
    clock.advance()
    scan_error(backend, row)  # persist the completed scan before exact final read
    located, doc = Binding._locate_text_request_conversation(backend, row)
    answer = Binding._read_text_request_result(backend, located, document=doc)
    assert answer['content'] == 'the original answer'
    assert located['provider_account_identity'] == 'original-account'
    assert [c[0] for c in backend.calls] == ['bad', 'match', 'bad', 'match']
    assert backend.pages == [0]


def test_timeout_consuming_window_rotates_before_persisting(clock):
    row = receipt()
    def slow(timeout):
        clock.tick += timeout
        raise TimeoutError('DO_NOT_STORE_TIMEOUT')
    backend = Backend([('slow', slow), ('later', document('later', True))])
    scan_error(backend, row)
    assert row[SCAN]['conversation_ids'] == ['later', 'slow']
    assert 'slow' in row[SCAN]['failed_reads']
    # No sleep is needed to examine the other candidate in a new short window.
    scan_error(backend, row)
    assert [c[0] for c in backend.calls] == ['slow', 'later']
    assert len(row[SCAN]['matches']) == 1


def test_each_failed_candidate_read_at_most_once_per_window(clock):
    row = receipt()
    backend = Backend([('a', http_error(404)), ('b', OSError('DO_NOT_STORE_TRANSPORT')),
                       ('c', document('c'))])
    scan_error(backend, row)
    assert [c[0] for c in backend.calls] == ['a', 'b', 'c']
    assert row[SCAN]['next_index'] == 1
    assert set(row[SCAN]['failed_reads']) == {'a', 'b'}
    scan_error(backend, row)
    assert len(backend.calls) == 3


@pytest.mark.parametrize('status,expected', [(401, 'RECOVERY_AUTH_REQUIRED'),
    (403, 'RECOVERY_AUTH_REQUIRED'), (429, 'RECOVERY_RATE_LIMITED')])
@pytest.mark.parametrize('phase', ['conversation_list', 'conversation_detail'])
def test_account_limits_and_auth_stop_scan_and_keep_typed_evidence(clock, status, expected, phase):
    row = receipt()
    backend = Backend([('bad', http_error(status, 120)), ('later', document('later', True))])
    if phase == 'conversation_list':
        backend._list_recent_conversations = mock.Mock(side_effect=http_error(status, 120))
    error = scan_error(backend, row)
    code, delay = TextTaskService._recovery_failure(error)
    assert code == expected
    assert delay == (120 if status == 429 else None)
    assert error.recovery_read_error['phase'] == phase
    assert error.recovery_read_error['http_status'] == status
    assert len(backend.calls) == (0 if phase == 'conversation_list' else 1)
    assert 'DO_NOT_STORE' not in json.dumps(error.recovery_read_error)
    assert 'DO_NOT_STORE' not in str(error)


def test_failed_candidate_can_reveal_a_second_match_not_false_unique(clock):
    row = receipt()
    backend = Backend([('temporarily-bad', http_error(503)), ('match', document('match', True))])
    scan_error(backend, row)
    backend.rows['temporarily-bad'] = document('temporarily-bad', True)
    clock.advance()
    error = scan_error(backend, row)
    assert error.code == 'CONVERSATION_BINDING_MISMATCH'
    assert not error.conversation_id


def test_schema_failure_kept_while_other_documents_are_examined(clock):
    row = receipt()
    backend = Backend([('bad', {'conversation_id': 'bad', 'mapping': 'wrong'}),
                       ('later', document('later', True))])
    error = scan_error(backend, row)
    assert [c[0] for c in backend.calls] == ['bad', 'later']
    assert error.code == 'CONVERSATION_BINDING_CONTRACT_INVALID'
    assert row[SCAN]['failed_reads']['bad']['error']['category'] == 'parse'
    assert len(row[SCAN]['matches']) == 1


def test_window_rollover_retains_failed_candidates_and_matches(clock):
    row = receipt()
    rows = [('bad', http_error(404))] + [(f'other-{i}', document(f'other-{i}')) for i in range(99)]
    rows += [('later', document('later', True))]
    backend = Backend(rows)
    scan_error(backend, row)
    for _ in range(4):
        scan_error(backend, row)
    assert row[SCAN]['next_offset'] == 100
    assert row[SCAN]['conversation_ids'] == ['bad']
    assert row[SCAN]['next_index'] == 0
    scan_error(backend, row)
    assert backend.calls[-1][0] == 'later'
    assert row[SCAN]['failed_reads']['bad']['attempts'] == 1
    assert len(row[SCAN]['matches']) == 1
    assert backend.pages == [0, 0, 20, 0, 20, 40, 20, 40, 60, 40, 60, 80, 60, 80, 100, 80]


def test_due_failed_details_do_not_starve_the_next_page(clock):
    row = receipt()
    backend = Backend([(f'bad-{i}', TimeoutError('DO_NOT_STORE_TIMEOUT')) for i in range(20)]
                      + [(f'other-{i}', document(f'other-{i}')) for i in range(20)])
    scan_error(backend, row)
    assert row[SCAN]['next_offset'] == 20
    assert len(row[SCAN]['failed_reads']) == 20
    clock.advance(31)  # Every failed detail is due again.
    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert row[SCAN]['next_offset'] == 40
    assert len(row[SCAN]['failed_reads']) == 20
    assert all(entry['attempts'] == 2 for entry in row[SCAN]['failed_reads'].values())
    assert backend.pages == [0, 0, 20, 0]
    assert row[SCAN]['coverage_complete'] is False


def test_due_failed_details_still_require_unchanged_page_anchor(clock):
    row = receipt()
    original = [(f'bad-{i}', TimeoutError('DO_NOT_STORE_TIMEOUT')) for i in range(20)]
    backend = Backend(original)
    scan_error(backend, row)
    clock.advance(31)
    backend.rows = dict([('new-head', document('new-head')), *original])
    reads_before = len(backend.calls)
    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert row[SCAN]['next_offset'] == 0
    assert row[SCAN]['restart_from_head'] is True
    assert len(backend.calls) == reads_before


def test_scan_failure_retains_only_safe_account_read_stage(clock):
    row = receipt()
    cause = TimeoutError('DO_NOT_STORE_TOKEN')
    cause._account_read_diagnostic = {
        'read_stage': 'account_wait', 'local_wait_secs': 2.5,
        'transport_elapsed_secs': 0.0, 'elapsed_secs': 2.5,
    }
    backend = Backend([('bad', cause)])
    scan_error(backend, row)
    error = row[SCAN]['failed_reads']['bad']['error']
    assert error['read_stage'] == 'account_wait'
    assert error['local_wait_secs'] == 2.5
    assert error['transport_elapsed_secs'] == 0.0
    assert 'DO_NOT_STORE' not in json.dumps(row[SCAN])


def _drift_after_local_wait(clock, row, backend):
    cause = TimeoutError('did not reach the detail endpoint')
    cause._account_read_diagnostic = {
        'read_stage': 'account_wait', 'local_wait_secs': 2.5,
        'transport_elapsed_secs': 0.0, 'elapsed_secs': 2.5,
    }
    backend.rows = {f'old-{i}': cause for i in range(20)}
    scan_error(backend, row)
    assert len(row[SCAN]['failed_reads']) == 20
    backend.rows = {'new': document('new'), **backend.rows}
    clock.advance(31)
    scan_error(backend, row)
    assert row[SCAN]['restart_from_head'] is True
    assert row[SCAN]['next_offset'] == row[SCAN]['next_index'] == 0
    assert row[SCAN]['matches'] == []


def test_drift_retries_locally_blocked_details_before_another_list_timeout(clock):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    original_list = backend._list_recent_conversations
    backend._list_recent_conversations = mock.Mock(side_effect=TimeoutError('busy list'))
    backend.rows['old-0'] = document('old-0', True)
    backend.calls.clear()
    error = scan_error(backend, row)
    assert [cid for cid, _ in backend.calls] == [f'old-{i}' for i in range(20)]
    backend._list_recent_conversations.assert_not_called()
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert not error.conversation_id and row[SCAN]['coverage_complete'] is False
    assert row[SCAN]['matches'] == [{'conversation_id': 'old-0', 'request_parent_message_id': 'original-parent'}]
    assert len(row[SCAN]['failed_reads']) == 19
    assert TextTaskService._safe_recovery_scan(row[SCAN]) == row[SCAN]

    # Finishing those 19 reads cannot by itself prove unique coverage.
    backend._list_recent_conversations = original_list
    for i in range(1, 20):
        backend.rows[f'old-{i}'] = document(f'old-{i}')
    clock.advance(61)
    scan_error(backend, row)
    assert not row[SCAN].get('failed_reads') and row[SCAN]['coverage_complete'] is False
    for _ in range(5):
        if row[SCAN]['coverage_complete']:
            break
        assert not scan_error(backend, row).conversation_id
    located, doc = Binding._locate_text_request_conversation(backend, row)
    assert located['conversation_id'] == 'old-0'
    assert Binding._read_text_request_result(backend, located, document=doc)['content'] == 'the original answer'


def test_drift_does_not_drop_cooled_candidates_when_the_new_head_is_disjoint(clock):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    for failure in row[SCAN]['failed_reads'].values():
        failure['next_at'] = clock.wall + 600
    old = copy.deepcopy(row[SCAN]['failed_reads'])
    def slow(_):
        clock.advance(20)
        return document('now-0')
    backend.rows = {f'now-{i}': document(f'now-{i}') for i in range(20)}
    backend.rows['now-0'] = slow
    backend.calls.clear()
    error = scan_error(backend, row)
    assert row[SCAN]['failed_reads'] == old
    assert not any(cid.startswith('old-') for cid, _ in backend.calls)
    assert not error.conversation_id and not row[SCAN]['coverage_complete']
    assert TextTaskService._safe_recovery_scan(row[SCAN]) == row[SCAN]
    assert Binding._validated_recovery_scan(row, Binding._recovery_scan_identity(row)) == row[SCAN]
    assert 'now-1' in row[SCAN]['conversation_ids']


def test_drift_detail_429_stops_before_next_candidate_or_list(clock):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    pages = list(backend.pages)
    backend.rows['old-0'] = http_error(429, retry=97)
    backend.calls.clear()
    error = scan_error(backend, row)
    assert TextTaskService._recovery_failure(error) == ('RECOVERY_RATE_LIMITED', 97)
    assert backend.pages == pages
    assert [cid for cid, _ in backend.calls] == ['old-0']
    assert not error.conversation_id and len(row[SCAN]['failed_reads']) == 20


def test_all_failed_windows_stay_bounded_and_never_report_no_match(clock):
    row = receipt()
    backend = Backend([(f'bad-{i}', http_error(404)) for i in range(121)])
    for _ in range(5):
        scan_error(backend, row)
    assert len(row[SCAN]['conversation_ids']) == 100
    assert len(row[SCAN]['failed_reads']) == 100
    assert row[SCAN]['coverage_complete'] is False
    assert len(backend.calls) == 100


@pytest.mark.parametrize('change', ['insert', 'delete', 'reorder'])
def test_resumed_offset_scan_requires_the_previous_page_anchor(clock, change):
    row = receipt()
    original = [(f'conversation-{index}', document(f'conversation-{index}'))
                for index in range(20)]
    backend = Backend(original)
    scan_error(backend, row)
    assert row[SCAN]['next_offset'] == 20
    assert row[SCAN]['page_anchor']['offset'] == 0

    if change == 'insert':
        backend.rows = dict([('new-head', document('new-head')), *original])
    elif change == 'delete':
        backend.rows = dict(original[1:])
    else:
        backend.rows = dict([original[1], original[0], *original[2:]])

    reads_before = len(backend.calls)
    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert error.recovery_scan['next_offset'] == 0
    assert error.recovery_scan['restart_from_head'] is True
    assert 'page_anchor' not in error.recovery_scan
    assert error.recovery_scan['coverage_complete'] is False
    assert len(backend.calls) == reads_before
    assert backend.pages == [0, 0]


def test_anchor_rate_limit_then_head_drift_keeps_the_original_scan_unknown(clock):
    row = receipt()
    original = [(f'conversation-{index}', document(f'conversation-{index}'))
                for index in range(20)]
    backend = Backend(original)
    scan_error(backend, row)
    list_recent = backend._list_recent_conversations
    backend._list_recent_conversations = mock.Mock(side_effect=http_error(429, 120))

    rate_limited = scan_error(backend, row)
    assert TextTaskService._recovery_failure(rate_limited) == ('RECOVERY_RATE_LIMITED', 120)
    assert rate_limited.recovery_read_error['phase'] == 'conversation_anchor'
    assert row[SCAN]['next_offset'] == 20
    assert row[SCAN]['page_anchor']['offset'] == 0

    backend._list_recent_conversations = list_recent
    backend.rows = dict([('new-head', document('new-head')), *original])
    reads_before = len(backend.calls)
    drift = scan_error(backend, row)
    assert drift.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert drift.recovery_scan['next_offset'] == 0
    assert drift.recovery_scan['restart_from_head'] is True
    assert drift.recovery_scan['coverage_complete'] is False
    assert len(backend.calls) == reads_before
    assert backend.pages == [0, 0]


def test_legacy_offset_progress_without_an_anchor_restarts_before_short_page(clock):
    row = receipt()
    backend = Backend([(f'conversation-{index}', document(f'conversation-{index}'))
                       for index in range(20)])
    scan_error(backend, row)
    row[SCAN].pop('page_anchor')
    pages_before = list(backend.pages)

    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert error.recovery_scan['next_offset'] == 0
    assert error.recovery_scan['restart_from_head'] is True
    assert error.recovery_scan['coverage_complete'] is False
    assert backend.pages == pages_before


def test_legacy_completed_offset_progress_without_an_anchor_restarts(clock):
    row = receipt()
    backend = Backend([(f'conversation-{index}', document(f'conversation-{index}'))
                       for index in range(20)])
    scan_error(backend, row)
    row[SCAN].update(coverage_complete=True, conversation_ids=[], next_index=0)
    row[SCAN].pop('page_anchor')
    pages_before = list(backend.pages)

    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert error.recovery_scan['next_offset'] == 0
    assert error.recovery_scan['coverage_complete'] is False
    assert error.recovery_scan['restart_from_head'] is True
    assert backend.pages == pages_before


@pytest.mark.parametrize('change', ['insert', 'delete', 'reorder'])
def test_next_page_rechecks_anchor_after_in_window_head_drift(clock, change):
    row = receipt()
    original = [(f'conversation-{index}', document(f'conversation-{index}'))
                for index in range(41)]
    backend = Backend(original)
    scan_error(backend, row)
    original_list = backend._list_recent_conversations
    drifted = False

    def list_with_drift(*, offset, **kwargs):
        nonlocal drifted
        result = original_list(offset=offset, **kwargs)
        if offset == 20 and not drifted:
            if change == 'insert':
                backend.rows = dict([('new-head', document('new-head')), *original])
            elif change == 'delete':
                backend.rows = dict(original[1:])
            else:
                backend.rows = dict([original[1], original[0], *original[2:]])
            drifted = True
        return result

    backend._list_recent_conversations = list_with_drift
    reads_before = len(backend.calls)
    error = scan_error(backend, row)
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert error.recovery_scan['next_offset'] == 0
    assert error.recovery_scan['coverage_complete'] is False
    assert error.recovery_scan['restart_from_head'] is True
    assert 'page_anchor' not in error.recovery_scan
    assert len(backend.calls) == reads_before
    assert backend.pages[-3:] == [0, 20, 0]


def test_next_page_anchor_rate_limit_after_head_drift_stays_unknown(clock):
    row = receipt()
    original = [(f'conversation-{index}', document(f'conversation-{index}'))
                for index in range(41)]
    backend = Backend(original)
    scan_error(backend, row)
    original_list = backend._list_recent_conversations
    drifted = False

    def list_with_drift_then_rate_limit(*, offset, **kwargs):
        nonlocal drifted
        if drifted and offset == 0:
            raise http_error(429, 120)
        result = original_list(offset=offset, **kwargs)
        if offset == 20:
            backend.rows = dict(original[1:])
            drifted = True
        return result

    backend._list_recent_conversations = list_with_drift_then_rate_limit
    limited = scan_error(backend, row)
    assert TextTaskService._recovery_failure(limited) == ('RECOVERY_RATE_LIMITED', 120)
    assert limited.recovery_read_error['phase'] == 'conversation_anchor'
    assert row[SCAN]['next_offset'] == 20
    assert row[SCAN]['page_anchor']['offset'] == 0
    assert row[SCAN]['coverage_complete'] is False

    backend._list_recent_conversations = original_list
    drift = scan_error(backend, row)
    assert drift.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
    assert drift.recovery_scan['next_offset'] == 0
    assert drift.recovery_scan['restart_from_head'] is True
    assert drift.recovery_scan['coverage_complete'] is False


def test_deferred_retry_honors_longer_retry_after(clock):
    row = receipt()
    backend = Backend([('bad', http_error(503, 200))])
    error = scan_error(backend, row)
    assert row[SCAN]['failed_reads']['bad']['next_at'] == 1200
    assert TextTaskService._recovery_failure(error)[1] == 200
    clock.advance(199)
    scan_error(backend, row)
    assert len(backend.calls) == 1
    clock.advance(1)
    scan_error(backend, row)
    assert len(backend.calls) == 2
    assert row[SCAN]['failed_reads']['bad']['attempts'] == 2


def test_complete_empty_search_still_reports_original_unattributable(clock):
    error = scan_error(Backend([]), receipt())
    assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_UNATTRIBUTABLE.value
    assert error.recovery_scan == {}


def test_failed_reads_cannot_inject_fields_or_claim_inspected_prefix(clock):
    row = receipt()
    backend = Backend([('bad', http_error(404)), ('checked', document('checked'))])
    scan_error(backend, row)
    state = row[SCAN]
    assert TextTaskService._safe_recovery_scan(state) == state
    for change in ['body', 'wrong_candidate', 'nonfinite', 'unchecked_ref', 'wrong_type']:
        tampered = copy.deepcopy(state)
        failure = tampered['failed_reads']['bad']
        if change == 'body':
            failure['error']['body'] = 'DO_NOT_STORE'
        elif change == 'wrong_candidate':
            tampered['failed_reads']['checked'] = tampered['failed_reads'].pop('bad')
        elif change == 'nonfinite':
            failure['next_at'] = float('nan')
        elif change == 'unchecked_ref':
            failure['error']['candidate_ref'] = 'attacker-url'
        else:
            failure['error']['category'] = []
        assert TextTaskService._safe_recovery_scan(tampered) is None
        assert Binding._validated_recovery_scan({**row, SCAN: tampered},
                                                Binding._recovery_scan_identity(row)) is None


class Queue:
    def __init__(self):
        self.calls = []
    def submit(self, function, *args):
        self.calls.append((function, args))


def stored_service(tmp_path, clock, backend):
    queue = Queue()
    def reader(row):
        located, doc = Binding._locate_text_request_conversation(backend, row)
        return Binding._read_text_request_result(backend, located, document=doc)
    service = TextTaskService(tmp_path / 'tasks.sqlite3', executor=queue,
                              recovery_reader=reader, clock=lambda: clock.wall)
    body = {'client_request_id': 'original', 'client_conversation_id': 'original-session',
            'model': 'fixture-text', 'messages': [{'role': 'user', 'content': 'immutable original input'}]}
    service.submit('owner', body)
    service._update('owner', 'original', **{k: v for k, v in receipt().items() if k != 'request_id'}, status='unknown',
                    error_code='CONVERSATION_OUTCOME_UNKNOWN', upstream_outcome='unknown')
    return service, queue, reader


@pytest.mark.parametrize("conflict", [False, True])
def test_restart_from_moved_head_checks_the_remainder_before_accepting_an_old_answer(tmp_path, clock, conflict):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    service, queue, reader = stored_service(tmp_path, clock, backend)
    service._update("owner", "original", **{SCAN: row[SCAN]})
    with service._db() as db:
        original_hash = db.execute("SELECT request_hash FROM requests").fetchone()[0]

    # Only a single old candidate can be inspected before this read deadline.
    def late_detail(timeout):
        clock.tick += timeout
        return document("old-0", True)
    backend.rows["old-0"] = late_detail
    backend.rows["new"] = document("new", conflict)
    backend.calls.clear()
    first = service.recover("owner", "original", True)
    assert first["status"] == "unknown" and first["recovery_no_result_reads"] == 0
    assert first["recovery_scan_progress"]["matches"] == 1
    assert first["recovery_scan_progress"]["window_pending"] == 19
    assert [cid for cid, _ in backend.calls] == ["old-0"]
    for i in range(20):
        backend.rows[f"old-{i}"] = document(f"old-{i}", i == 0)
    restarted = TextTaskService(service.path, executor=queue, recovery_reader=reader, clock=lambda: clock.wall)
    for _ in range(6):
        clock.advance(901)
        result = restarted.recover("owner", "original", True)
        if result.get("recovery_error_code") == "CONVERSATION_BINDING_MISMATCH" or result["status"] == "succeeded":
            break
        assert result["status"] == "unknown" and not result.get("conversation_id")
    if conflict:
        assert result["status"] == "unknown" and not result.get("conversation_id")
        assert result["recovery_error_code"] == "CONVERSATION_BINDING_MISMATCH"
    else:
        assert result["status"] == "succeeded" and result["content"] == "the original answer"
        assert result["conversation_id"] == "old-0"
    assert "new" in [cid for cid, _ in backend.calls]
    with restarted._db() as db:
        assert db.execute("SELECT request_hash FROM requests").fetchall() == [(original_hash,)]
    assert len(queue.calls) == 1  # Only the fixture's original placeholder.


def test_sqlite_restart_retains_provisional_match_errors_and_original_input_identity(tmp_path, clock):
    backend = Backend([('bad', http_error(404)), ('match', document('match', True))])
    service, queue, reader = stored_service(tmp_path, clock, backend)
    with service._db() as db:
        original_hash = db.execute('SELECT request_hash FROM requests').fetchone()[0]
    first = service.recover('owner', 'original', True)
    assert first['status'] == 'unknown' and first['recovery_no_result_reads'] == 0
    assert first['recovery_last_read_error']['http_status'] == 404
    progress = first['recovery_scan_progress']
    assert progress['list_complete'] is True and progress['window_checked'] == 1
    assert progress['window_pending'] == 1 and progress['matches'] == 1
    public = project_public_chat_receipt(first)
    assert public['recovery']['scan'] == progress
    assert public['recovery']['last_read_error']['category'] == 'http'
    for secret in ['original-account', 'original-binding', 'original-user', 'DO_NOT_STORE',
                   '"bad"', '"match"', 'immutable original input']:
        assert secret not in json.dumps(public)
    restarted = TextTaskService(service.path, executor=queue, recovery_reader=reader, clock=lambda: clock.wall)
    clock.advance()
    backend.rows['bad'] = document('bad')
    midway = restarted.recover('owner', 'original', True)
    assert midway['status'] == 'unknown'
    clock.advance()
    final = restarted.recover('owner', 'original', True)
    assert final['status'] == 'succeeded' and final['content'] == 'the original answer'
    assert final['provider_account_identity'] == 'original-account'
    assert final.get('recovery_last_read_error') is None
    with service._db() as db:
        assert db.execute('SELECT request_hash FROM requests').fetchone()[0] == original_hash
        assert db.execute('SELECT count(*) FROM requests').fetchone()[0] == 1
    assert len(queue.calls) == 1  # the original queued placeholder, never executed or resubmitted


def test_exact_parent_mismatch_persists_bounded_evidence_without_resending(tmp_path, clock):
    backend = Backend([])
    service, queue, _ = stored_service(tmp_path, clock, backend)
    service._update('owner', 'original', conversation_id='match',
                    _submission_parent_message_id='original-parent')
    doc = document('match', True)
    doc['mapping']['original-user']['parent'] = 'unexpected-parent-secret'
    doc['mapping']['original-parent'] = {'parent': None, 'message': None}
    service.recovery_reader = lambda row: Binding._read_text_request_result(
        backend, row, document=doc,
    )
    result = service.recover('owner', 'original', True)
    assert result['status'] == 'unknown'
    assert result['recovery_reason'] == TextRecoveryReason.REQUEST_PARENT_MISMATCH.value
    evidence = result['recovery_last_read_error']
    assert evidence['observed_parent_ref'] == hashlib.sha256(
        b'unexpected-parent-secret',
    ).hexdigest()[:16]
    assert evidence['expected_parent_present'] is True
    assert evidence['submission_parent_present'] is True
    with service._db() as db:
        saved = json.loads(db.execute('SELECT receipt FROM requests WHERE id=?',
                                      ('original',)).fetchone()[0])
    assert saved['recovery_last_read_error'] == evidence
    assert 'unexpected-parent-secret' not in json.dumps(saved['recovery_last_read_error'])
    assert len(queue.calls) == 1
    assert backend.calls == []


def test_wrapped_429_persists_rate_limit_and_original_id_without_more_gets(tmp_path, clock):
    backend = Backend([('bad', http_error(429, 120)), ('later', document('later', True))])
    service, queue, _ = stored_service(tmp_path, clock, backend)
    result = service.read('owner', 'original')
    assert result['recovery_error_code'] == 'RECOVERY_RATE_LIMITED'
    assert result['recovery_next_at'] == clock.wall + 120
    assert result['recovery_last_read_error']['http_status'] == 429
    service.read('owner', 'original')
    assert len(backend.calls) == 1 and len(queue.calls) == 1


def test_suppressed_recovery_is_not_reenabled_by_scan_fix(tmp_path, clock):
    backend = Backend([('match', document('match', True))])
    service, queue, _ = stored_service(tmp_path, clock, backend)
    service._update('owner', 'original', _recovery_suppressed=True)
    for _ in range(3):
        result = service.recover('owner', 'original')
        clock.advance(3600)
        assert result['status'] == 'unknown'
    assert backend.calls == [] and backend.pages == []
    with service._db() as db:
        row = json.loads(db.execute('SELECT receipt FROM requests').fetchone()[0])
        assert row['_recovery_suppressed'] is True
    assert len(queue.calls) == 1


def test_public_scan_metadata_is_derived_and_allowlisted():
    row = receipt()
    row['recovery_last_read_error'] = {'http_status': 500, 'body': 'DO_NOT_STORE'}
    row['recovery_scan_progress'] = {'raw_conversation': 'DO_NOT_STORE'}
    projected = TextTaskService._public(row)
    assert 'recovery_last_read_error' not in projected
    assert 'recovery_scan_progress' not in projected
    assert 'DO_NOT_STORE' not in json.dumps(projected)


@pytest.mark.parametrize("listed,winner", [(1, "new"), (1, "old-0"), (0, "old-0"), (1, "both")])
def test_drift_shorter_head_finishes_after_cooled_originals(tmp_path, clock, listed, winner):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    for failure in row[SCAN]["failed_reads"].values():
        failure["next_at"] = clock.wall + 600
    # Recent-list membership and direct access are independent. The old
    # candidates remain readable even though none is on the new short page.
    backend._list_recent_conversations = mock.Mock(return_value=[{"id": "new"}] * listed)
    backend.rows = {f"old-{i}": document(f"old-{i}", not i and winner in {"old-0", "both"})
                    for i in range(20)}
    backend.rows["new"] = document("new", winner in {"new", "both"})
    backend.calls.clear()
    error = scan_error(backend, row)
    assert not error.conversation_id and len(row[SCAN]["failed_reads"]) == 20
    assert [cid for cid, _ in backend.calls] == ["new"] * listed
    assert TextTaskService._safe_recovery_scan(row[SCAN]) == row[SCAN]

    service, queue, reader = stored_service(tmp_path, clock, backend)
    service._update("owner", "original", **{SCAN: row[SCAN]})
    for _ in range(6):
        clock.advance(901)
        service = TextTaskService(service.path, executor=queue, recovery_reader=reader, clock=lambda: clock.wall)
        result = service.recover("owner", "original", True)
        if result.get("recovery_error_code") == "CONVERSATION_BINDING_MISMATCH" or result["status"] == "succeeded":
            break
        assert result["status"] == "unknown" and not result.get("conversation_id")
    if winner == "both":
        assert result["status"] == "unknown" and not result.get("conversation_id")
        assert result["recovery_error_code"] == "CONVERSATION_BINDING_MISMATCH"
    else:
        assert result["status"] == "succeeded" and result["content"] == "the original answer"
        assert result["conversation_id"] == winner
        assert {cid for cid, _ in backend.calls if cid.startswith("old-")} == {f"old-{i}" for i in range(20)}
        assert backend.calls[-1][0] == winner
    assert len(queue.calls) == 1


@pytest.mark.parametrize("size", [20, 40])
def test_exact_full_page_boundary_retains_the_checked_anchor_for_final_read(clock, size):
    row = receipt()
    backend = Backend((str(i), document(str(i), i == 0)) for i in range(size))
    for _ in range(6):
        try:
            located, doc = Binding._locate_text_request_conversation(backend, row)
            break
        except ConversationBindingError as error:
            assert error.recovery_reason == TextRecoveryReason.REQUEST_CONVERSATION_SCAN_INCOMPLETE.value
            row[SCAN] = copy.deepcopy(error.recovery_scan)
            assert TextTaskService._safe_recovery_scan(row[SCAN]) == row[SCAN]
            assert Binding._validated_recovery_scan(row, Binding._recovery_scan_identity(row)) == row[SCAN]
            clock.advance()
    else:
        pytest.fail("a stable exactly full result set must reach the final detail read")
    assert located["conversation_id"] == "0" and doc == document("0", True)
    assert row[SCAN]["coverage_complete"] and row[SCAN]["next_offset"] == size
    assert row[SCAN]["page_anchor"]["offset"] == size - 20
    assert [cid for cid, _ in backend.calls] == [str(i) for i in range(size)] + ["0"]


@pytest.mark.parametrize("head", [[], [{"id": "new"}], [{"id": f"other-{i}"} for i in range(20)]])
@pytest.mark.parametrize("outage", ["rate", "timeout"])
def test_a_failed_final_detail_rechecks_list_for_competing_matches(clock, head, outage):
    row, backend = receipt(), Backend([])
    _drift_after_local_wait(clock, row, backend)
    backend._list_recent_conversations = mock.Mock(side_effect=lambda offset, limit, **_: head[offset:offset+limit])
    for i in range(20):
        backend.rows[f"old-{i}"] = document(f"old-{i}", i == 0)
        backend.rows[f"other-{i}"] = document(f"other-{i}")
    scan_error(backend, row)
    assert row[SCAN]["restart_from_head"] and len(row[SCAN]["matches"]) == 1
    backend.rows["old-0"] = http_error(429, 30) if outage == "rate" else TimeoutError("lost exact read")
    for _ in range(5):
        error = scan_error(backend, row)
        if getattr(error, "recovery_read_error", None):
            break
    assert error.recovery_read_error["phase"] == "matched_conversation"
    if outage == "rate":
        assert error.recovery_read_error["http_status"] == 429
    assert TextTaskService._safe_recovery_scan(row[SCAN]) == row[SCAN]
    assert Binding._validated_recovery_scan(row, Binding._recovery_scan_identity(row)) == row[SCAN]
    changed = [{"id": "other"}, *head]
    backend._list_recent_conversations.side_effect = lambda offset, limit, **_: changed[offset:offset+limit]
    backend.rows["other"] = document("other", True)
    backend.rows["old-0"] = document("old-0", True)
    clock.advance(31)
    conflict = scan_error(backend, row)
    assert conflict.code == "CONVERSATION_BINDING_MISMATCH" and not conflict.conversation_id
