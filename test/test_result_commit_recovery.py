"""SQLite failures are local transaction outcomes, never permission to repeat the model."""
from contextlib import contextmanager
import sqlite3

import pytest

from services.request_context import current_request
from test.test_product_work_admission import image_submit, receipt, runtime, text_submit


def _io_error():
    exc = sqlite3.OperationalError("synthetic private detail")
    exc.sqlite_errorcode = sqlite3.SQLITE_IOERR_FSYNC
    exc.sqlite_errorname = "SQLITE_IOERR_FSYNC"
    return exc


def _interrupt_commit(monkeypatch, store, kind, request_id, predicate, phase):
    connect = store.connect
    faults = []

    @contextmanager
    def interrupted(**kwargs):
        hit = False
        with connect(**kwargs) as db:
            yield db
            if (not faults or phase == "persistent") and db.in_transaction:
                row = store.read_receipt(db, kind, "owner-a", request_id)
                if row and predicate(row):
                    hit = True
                    faults.append(row["_claim_id"])
                    if phase != "after":
                        db.rollback()
                        if phase == "competing":
                            with connect() as other:
                                other.execute("BEGIN IMMEDIATE")
                                other_row = store.read_receipt(other, kind, "owner-a", request_id)
                                other_row.update(status="succeeded" if kind == "text" else "success",
                                                 _executing=False, _turn_reserved=False, upstream_unfinished=False)
                                if kind == "text":
                                    other_row.update(content="verified by original read", upstream_outcome="completed")
                                else:
                                    other_row.update(data=[{"b64_json": "b3RoZXI="}], upstream_outcome="generated")
                                store.write_receipt(other, kind, "owner-a", request_id, other_row)
                        raise _io_error()
        if hit:
            # Commit completed but the caller never received its acknowledgement.
            raise _io_error()

    monkeypatch.setattr(store, "connect", interrupted)
    return faults


def _prepare(runtime, kind):
    _, _, _, admission, text, images = runtime
    sent = []

    def upstream(payload, on_cursor=None):
        context = current_request.get()
        context.before_send()
        sent.append(context.request_id)
        if kind == "text":
            return {"content": "answer"}
        return {"data": [{"b64_json": "aGVsbG8="}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "chat-saved", "_parent_message_id": "saved"}

    text.runner = images.generation_handler = upstream
    admission.register("text", lambda ctx, body: text._run(ctx.owner, ctx.request_id, body))
    admission.register("image", lambda ctx, body: images._run_task(
        ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "original", product="original")
    return sent


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("phase", ["before", "after", "competing", "persistent"])
def test_returned_result_survives_local_commit_fault_without_another_send(runtime, monkeypatch, kind, phase):
    _, _, _, admission, text, images = runtime
    sent = _prepare(runtime, kind)
    success = "succeeded" if kind == "text" else "success"
    store = (text if kind == "text" else images).store
    faults = _interrupt_commit(monkeypatch, store, kind, "original", lambda r: r["status"] == success, phase)
    claim = admission.claim_next()
    admission.execute(claim)
    row = receipt(runtime, kind, "owner-a", "original")
    assert sent == ["original"]
    assert faults and set(faults) == {claim.claim}
    if phase == "persistent":
        assert len(faults) == 2
        assert row["status"] in ("error", "unknown") and row["_submission_started"] is True
        assert not row.get("content") and not row.get("data")
    else:
        assert len(faults) == 1
        assert row["status"] == success
        if kind == "text":
            assert row["content"] == ("verified by original read" if phase == "competing" else "answer")
        else:
            assert row["data"] == [{"b64_json": "b3RoZXI=" if phase == "competing" else "aGVsbG8="}]
    assert admission.claim_next() is None
    assert sent == ["original"]


@pytest.mark.parametrize("phase", ["before", "after"])
def test_scheduler_resolves_claim_commit_by_rereading_original_without_replay(runtime, monkeypatch, phase):
    from queue import Queue
    from time import monotonic
    from utils.log import logger

    clock, _, store, admission, _, _ = runtime
    sent = _prepare(runtime, "text")
    text_submit(runtime, "independent", product="independent", owner="owner-b")
    origin = monotonic()
    admission.clock = lambda: clock.now + monotonic() - origin
    admission.CLAIM_SECONDS = 1.5
    faults = _interrupt_commit(monkeypatch, store, "text", "original",
                               lambda r: r["status"] == "running" and not r["_submission_started"], phase)
    completed, logs = Queue(), []
    execute = admission.execute

    def observe(ctx):
        execute(ctx)
        completed.put((ctx.request_id, ctx.claim))

    monkeypatch.setattr(admission, "execute", observe)
    monkeypatch.setattr(logger, "warning", logs.append)
    admission.start()
    try:
        done = dict(completed.get(timeout=12) for _ in range(2))
    finally:
        admission.stop()
    assert set(done) == {"independent", "original"} and completed.empty()
    assert len(faults) == 1 and faults[0] != done["original"]
    assert sorted(sent) == ["independent", "original"]
    assert receipt(runtime, "text", "owner-a", "original")["content"] == "answer"
    assert receipt(runtime, "text", "owner-b", "independent")["content"] == "answer"
    events = [e for e in logs if isinstance(e, dict) and e.get("event") == "task_admission_unavailable"]
    assert events == [{"event": "task_admission_unavailable", "layer": "provider", "phase": "claim",
                       "sqlite_errorcode": sqlite3.SQLITE_IOERR_FSYNC, "sqlite_errorname": "SQLITE_IOERR_FSYNC"}]
    assert "synthetic private detail" not in str(logs)


def test_sqlite_diagnostics_never_expose_unverified_names():
    from services.task_store import sqlite_diagnostics

    exc = _io_error()
    exc.sqlite_errorname = "SQLITE_IOERR_FSYNC_private"
    assert sqlite_diagnostics(exc) == {"sqlite_errorcode": sqlite3.SQLITE_IOERR_FSYNC}
    exc.sqlite_errorname = "SQLITE_BUSY"
    assert sqlite_diagnostics(exc) == {"sqlite_errorcode": sqlite3.SQLITE_IOERR_FSYNC}
    exc.sqlite_errorcode = True
    assert sqlite_diagnostics(exc) == {}
    assert sqlite_diagnostics(Exception("private")) == {}
