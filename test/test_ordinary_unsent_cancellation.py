"""Trusted withdrawal of a frozen ordinary, bound, never-started listing request."""
import errno
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import ai
from services.text_task_service import TextTaskService
from test.test_reconcile_queued_successor import reconciled, row, update, cursor

URL = "/api/conversation-bindings/text-requests/queued"
SNAPSHOT = URL + "/snapshot?include_cancel_unsent_context=true"
CANCEL = URL + "/cancel-unsent"


@pytest.fixture
def ordinary(reconciled, monkeypatch):
    service, admission, _, body, sent, _ = reconciled
    identity = {"id": "owner", "role": "admin"}
    monkeypatch.setattr(ai, "text_task_service", service)
    monkeypatch.setattr(ai, "require_identity", lambda *a, **kw: identity)
    monkeypatch.setattr(ai, "trusted_source", lambda *a: "internal:listing")
    monkeypatch.setattr(ai, "is_external", lambda request: False)
    monkeypatch.setattr(ai, "require_chat_text_policy", lambda *_: None)
    app = FastAPI()
    app.include_router(ai.create_router())
    payload = {"mode": "apply", "expected_binding": cursor(body),
               "expected_request_hash": service._submission_identity("owner", body)[1],
               "reason": "independent_stage_replacement"}
    with TestClient(app) as client:
        yield client, service, admission, payload, identity
    assert sent == []


def test_snapshot_dry_run_apply_lost_reply_and_restart(ordinary, monkeypatch):
    client, service, admission, payload, _ = ordinary
    before, root = row(service, "queued"), row(service, "root")
    assert "cancel_unsent_context" not in client.get(URL + "/snapshot").json()
    context = client.get(SNAPSHOT).json()["cancel_unsent_context"]
    assert context == {"source": "internal:listing", "request_hash": payload["expected_request_hash"],
                       "expected_binding": payload["expected_binding"], "reason": payload["reason"]}
    dry = dict(payload, mode="dry-run")
    assert client.post(CANCEL, json=dry).json()["cancel_unsent"] == {**dry, "eligible": True}
    assert row(service, "queued") == before
    first = client.post(CANCEL, json=payload)
    assert first.status_code == 200
    persisted = row(service, "queued")
    assert persisted["status"] == "cancelled" and persisted["upstream_outcome"] == "not_sent"
    assert persisted["_submission_started"] is False and persisted["_input_ref"] == before["_input_ref"]
    restarted = TextTaskService(service.path, admission=admission, clock=admission.clock)
    monkeypatch.setattr(ai, "text_task_service", restarted)
    admission.clock.now += 60
    proof = client.get(SNAPSHOT).json()["cancelled_unsent"]
    assert proof == {"request_id": "queued", "source": "internal:listing", "binding": payload["expected_binding"],
                     "request_hash": payload["expected_request_hash"], "reason": payload["reason"],
                     "cancelled_at": admission.clock.now - 60, "code": "TEXT_REQUEST_CANCELLED_UNSENT",
                     "upstream_outcome": "not_sent"}
    assert first.json()["cancelled_unsent"] == proof
    assert client.post(CANCEL, json=payload).json()["cancelled_unsent"] == proof
    assert "cancelled_unsent" not in client.get(URL + "/snapshot").json()
    original = service.store.load_input(persisted["_input_ref"])
    assert restarted.submit("owner", original, source="internal:listing")["status"] == "cancelled"
    assert admission.claim_next() is None
    assert row(service, "queued") == persisted and row(service, "root") == root


@pytest.mark.parametrize("change", [
    {"_product_work_key": "pw"}, {"_product_work": {"step_ref": "step"}}, {"_work_key": "work"},
    {"_source": "other"}, {"_scheduling_owner": "other"}, {"_send_hold": True}, {"_recovery_paused": True},
    {"_submission_started": True}, {"_submission_started": 0}, {"_claim_id": "worker"},
    {"_turn_reserved": True}, {"_executing": True}, {"recovery_claim_id": "read"},
    {"_account_resource": "active"}, {"_text_account_successor": {"id": "other"}},
    {"upstream_submission_started": 1}, {"_upstream_terminal": 1}, {"request_message_id": " "},
    {"_execution_timeline": []}, {"_execution_timeline": [{"stage": "send_call_started"}]},
    {"_execution_timeline": [{"stage": "accepted"}, {"stage": "execution_claimed"}]},
    {"_send_sequence": 1}, {"send_count": 1}, {"status": "running"}, {"status": "unknown"},
    {"upstream_outcome": "unknown"}, {"content": "answer"}, {"_upstream_terminal": True},
    {"_supersedes_request_id": "root"}, {"_superseded_by_request_id": "next"}, {"_retry_unsent_of": "root"},
    {"_input_ref": "absent.json"}, {"model": "other"}, {"request_parent_message_id": "other"},
    {"_submission_parent_message_id": "other"}, {"parent_message_id": "other"},
    {"provider_account_identity": "other"}, {"_ordinary_cancelled_unsent": {}},
])
def test_change_after_preview_is_not_cancellable(ordinary, change):
    client, service, _, payload, _ = ordinary
    assert client.post(CANCEL, json=dict(payload, mode="dry-run")).status_code == 200
    update(service, "queued", **change)
    before = row(service, "queued")
    assert "cancel_unsent_context" not in client.get(SNAPSHOT).json()
    assert client.post(CANCEL, json=payload).status_code == 409
    assert row(service, "queued") == before


@pytest.mark.parametrize("key", ["expected_request_hash", "provider_binding_id", "provider_account_identity",
                                 "client_conversation_id", "conversation_id", "parent_message_id"])
def test_wrong_caller_proof_never_cancels_or_confirms(ordinary, key):
    client, service, _, payload, _ = ordinary
    bad = dict(payload, expected_request_hash="c"*64) if key == "expected_request_hash" else dict(
        payload, expected_binding={**payload["expected_binding"], key: "wrong"})
    for status in ("queued", "cancelled"):
        assert client.post(CANCEL, json=bad).status_code == 409
        assert row(service, "queued")["status"] == status
        assert client.post(CANCEL, json=payload).status_code == 200


def test_cancelled_proof_cannot_be_invented_or_rebound(ordinary):
    client, service, _, payload, _ = ordinary
    update(service, "queued", cancel_unsent_context={"forged": True}, cancelled_unsent={"forged": True})
    assert "cancel_unsent_context" not in client.get(URL + "/snapshot").json()
    assert client.post(CANCEL, json=payload).status_code == 200
    proof = row(service, "queued")["_ordinary_cancelled_unsent"]
    update(service, "queued", _ordinary_cancelled_unsent={**proof, "request_hash": "b"*64})
    assert "cancelled_unsent" not in client.get(SNAPSHOT).json()
    assert client.post(CANCEL, json=payload).status_code == 409


@pytest.mark.parametrize("case", ["user", "external", "other_source", "wrong_owner"])
def test_no_context_or_apply_outside_authority(ordinary, case, monkeypatch):
    client, service, _, payload, identity = ordinary
    if case == "user":
        identity["role"] = "user"
    elif case == "external":
        monkeypatch.setattr(ai, "is_external", lambda *_: True)
    elif case == "other_source":
        monkeypatch.setattr(ai, "trusted_source", lambda *_: "internal:other")
    else:
        identity["id"] = "other"
    before = row(service, "queued")
    assert "cancel_unsent_context" not in client.get(SNAPSHOT).json()
    assert client.post(CANCEL, json=payload).status_code == 404
    assert row(service, "queued") == before


@pytest.mark.parametrize("case", ["input", "dependent", "claim", "approval"])
def test_drift_or_claim_between_snapshot_and_apply(ordinary, case):
    client, service, admission, payload, _ = ordinary
    assert "cancel_unsent_context" in client.get(SNAPSHOT).json()
    if case == "input":
        frozen = service.store.load_input(row(service, "queued")["_input_ref"])
        frozen["messages"][0]["content"] = "changed with identical cursor"
        update(service, "queued", _input_ref=service.store.save_input(frozen))
    elif case == "dependent":
        update(service, "root", _supersedes_request_id="queued")
    elif case == "claim":
        update(service, "root", status="succeeded", upstream_outcome="completed", _upstream_terminal=True)
        claim = admission.claim_next()
        assert claim and claim.request_id == "queued"
    else:
        update(service, "queued", _product_work={"product_ref": "new", "step_ref": "adopted"})
    before = row(service, "queued")
    assert client.post(CANCEL, json=payload).status_code == 409
    assert row(service, "queued") == before


def test_concurrent_apply_and_rollback(ordinary, monkeypatch):
    client, service, admission, payload, _ = ordinary
    before = row(service, "queued")
    write = service.store.write_receipt
    def fail(*args):
        write(*args)
        raise OSError("simulated before commit")
    with monkeypatch.context() as patch:
        patch.setattr(service.store, "write_receipt", fail)
        with pytest.raises(OSError):
            service.cancel_ordinary_unsent("owner", "queued", source="internal:listing", **payload)
    assert row(service, "queued") == before
    barrier = Barrier(2)
    def apply(_):
        barrier.wait(timeout=5)
        return client.post(CANCEL, json=payload).json()["cancelled_unsent"]
    with ThreadPoolExecutor(2) as workers:
        one, two = workers.map(apply, range(2))
    assert one == two == client.get(SNAPSHOT).json()["cancelled_unsent"]
    assert admission.claim_next() is None


@pytest.mark.parametrize("change", [{"mode": "force"}, {"reason": "other"}, {"expected_request_hash": "x"},
                                    {"expected_binding": {}}, {"extra": True}])
def test_strict_wire_contract(ordinary, change):
    client, service, _, payload, _ = ordinary
    assert client.post(CANCEL, json={**payload, **change}).status_code == 422
    assert row(service, "queued")["status"] == "queued"


def test_claim_and_cancellation_are_mutually_exclusive(ordinary):
    client, service, admission, payload, _ = ordinary
    update(service, "root", status="succeeded", upstream_outcome="completed", _upstream_terminal=True)
    assert "cancel_unsent_context" in client.get(SNAPSHOT).json()
    barrier = Barrier(2)

    def compete(claim):
        barrier.wait(timeout=5)
        return admission.claim_next() if claim else client.post(CANCEL, json=payload)

    with ThreadPoolExecutor(2) as workers:
        claimed, response = workers.map(compete, (True, False))
    current = row(service, "queued")
    if claimed:
        assert claimed.request_id == "queued" and current["status"] == "running"
        assert response.status_code == 409 and "_ordinary_cancelled_unsent" not in current
    else:
        assert response.status_code == 200 and current["status"] == "cancelled"
        assert current["_ordinary_cancelled_unsent"] == response.json()["cancelled_unsent"]


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("entry", ["snapshot", "dry-run", "apply"])
def test_transient_input_read_never_rejects_or_repeats_withdrawal(ordinary, monkeypatch, committed, entry):
    client, service, admission, payload, _ = ordinary
    if committed:
        # Discard the apply response, then reopen the durable store.
        client.post(CANCEL, json=payload)
        admission.clock.now += 60
        service = TextTaskService(service.path, admission=admission, clock=admission.clock)
        monkeypatch.setattr(ai, "text_task_service", service)
    before = row(service, "queued")
    root = row(service, "root")
    assert before["status"] == ("cancelled" if committed else "queued")
    reads = []

    def unavailable(ref):
        reads.append(ref)
        raise OSError(errno.EIO, "private-input-path")

    with monkeypatch.context() as m:
        m.setattr(service.store, "load_input", unavailable)
        assert client.get(URL + "/snapshot").status_code == 200
        assert not reads
        response = (client.get(SNAPSHOT) if entry == "snapshot"
                    else client.post(CANCEL, json=dict(payload, mode=entry)))
        assert response.status_code == 503
        assert response.json() == {"detail": {"code": "CONVERSATION_READ_UNAVAILABLE"}}
        assert reads == [before["_input_ref"]]
    assert row(service, "queued") == before and row(service, "root") == root
    snapshot = client.get(SNAPSHOT).json()
    if committed:
        assert snapshot["cancelled_unsent"] == before["_ordinary_cancelled_unsent"]
        assert client.post(CANCEL, json=payload).json()["cancelled_unsent"] == snapshot["cancelled_unsent"]
        assert row(service, "queued") == before
    else:
        assert snapshot["cancel_unsent_context"]["request_hash"] == payload["expected_request_hash"]
        assert client.post(CANCEL, json=dict(payload, mode="dry-run")).json()["cancel_unsent"]["eligible"]
        assert client.post(CANCEL, json=payload).json()["cancelled_unsent"] == client.get(SNAPSHOT).json()["cancelled_unsent"]
    assert admission.claim_next() is None


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("bad", ["json", "digest", "permissions", "symlink", "work"])
def test_invalid_frozen_input_or_work_remains_ineligible(ordinary, committed, bad):
    client, service, _, payload, _ = ordinary
    if committed:
        assert client.post(CANCEL, json=payload).status_code == 200
    frozen = service.store.input_dir / row(service, "queued")["_input_ref"]
    if bad == "json":
        frozen.write_bytes(b"{")
    elif bad == "digest":
        body = service.store.load_input(frozen.name)
        body["messages"][0]["content"] = "other"
        update(service, "queued", _input_ref=service.store.save_input(body))
    elif bad == "permissions":
        frozen.chmod(0o644)
    elif bad == "symlink":
        moved = frozen.rename(frozen.with_suffix(".moved"))
        frozen.symlink_to(moved)
    else:
        update(service, "queued", _work_key="linked")
    before = row(service, "queued")
    snapshot = client.get(SNAPSHOT)
    assert snapshot.status_code == 200
    assert not {"cancel_unsent_context", "cancelled_unsent"}.intersection(snapshot.json())
    for mode in ("dry-run", "apply"):
        response = client.post(CANCEL, json=dict(payload, mode=mode))
        assert response.status_code == 409 and response.json()["detail"]["code"] == "TEXT_REQUEST_NOT_CANCELLABLE"
    assert row(service, "queued") == before


@pytest.mark.parametrize("after", [False, True])
def test_unlinked_later_turn_keeps_its_own_order_and_the_withdrawal_proof(ordinary, after):
    client, service, admission, payload, _ = ordinary
    original = service.store.load_input(row(service, "queued")["_input_ref"])
    later = {**original, "client_request_id": "later", "messages": [{"role": "user", "content": "independent"}]}
    if not after:
        service.submit("owner", later, source="internal:listing")
    proof = client.post(CANCEL, json=payload).json()["cancelled_unsent"]
    if after:
        service.submit("owner", later, source="internal:listing")
    assert row(service, "later")["status"] == "queued"
    assert admission.claim_next() is None  # original root is still unresolved
    assert client.get(SNAPSHOT).json()["cancelled_unsent"] == proof
    update(service, "root", status="succeeded", upstream_outcome="completed", _upstream_terminal=True)
    claim = admission.claim_next()
    assert claim and claim.request_id == "later"
    assert client.get(SNAPSHOT).json()["cancelled_unsent"] == proof
    assert row(service, "queued")["status"] == "cancelled"


@pytest.mark.parametrize("key", ["expected_request_hash", "provider_binding_id", "provider_account_identity",
                                 "client_conversation_id", "conversation_id", "parent_message_id"])
@pytest.mark.parametrize("committed", [False, True])
def test_known_mismatch_is_rejected_before_input_io(ordinary, monkeypatch, key, committed):
    client, service, _, payload, _ = ordinary
    if committed:
        assert client.post(CANCEL, json=payload).status_code == 200
    before = row(service, "queued")
    bad = dict(payload, expected_request_hash="0"*64) if key == "expected_request_hash" else dict(
        payload, expected_binding={**payload["expected_binding"], key: "other"})

    reads = []

    def unexpected(ref):
        reads.append(ref)
        raise OSError(errno.EIO, "unavailable")

    monkeypatch.setattr(service.store, "load_input", unexpected)
    for mode in ("dry-run", "apply"):
        assert client.post(CANCEL, json=dict(bad, mode=mode)).status_code == 409
    assert row(service, "queued") == before
    assert before["status"] == ("cancelled" if committed else "queued")
    assert not reads


def test_work_key_in_frozen_body_alone_blocks_ordinary_cancellation(ordinary):
    client, service, _, payload, _ = ordinary
    before = row(service, "queued")
    assert not before.get("_work_key")
    body = service.store.load_input(before["_input_ref"])
    body["_work_key"] = "linked"
    digest = service._submission_identity("owner", body)[1]
    with service.store.transaction() as db:
        service.store.write_receipt(db, "text", "owner", "queued",
                                    {**before, "_input_ref": service.store.save_input(body)})
        db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?", (digest, "owner", "queued"))
    assert "cancel_unsent_context" not in client.get(SNAPSHOT).json()
    assert client.post(CANCEL, json=dict(payload, expected_request_hash=digest)).status_code == 409
    assert row(service, "queued")["status"] == "queued"
