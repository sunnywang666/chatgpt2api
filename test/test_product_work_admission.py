"""Opt-in product parents in the existing durable PoolAdmission scheduler."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json

import pytest

from services.image_task_service import ImageTaskService
from services.product_work import ProductWorkService, record_slot, reconcile_paused_admission_slots
from services.text_task_service import TextTaskService
from services.work_lifecycle import WorkLifecycleError
from test.test_pool_admission import Clock, build

SOURCE_A = "internal:listing"
SOURCE_B = "internal:content"


@pytest.fixture
def runtime(tmp_path):
    rows = [{"access_token": f"fixture-token-{i}", "account_id": f"upstream-{i}",
             "provider_account_identity": f"account-{i}", "type": "Plus", "status": "正常",
             "quota": 99, "source_type": "web", "conversation_binding_ids": [f"binding-{i}"],
             "limits_progress": [{"feature_name": "image_gen", "remaining": 99}],
             "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
            for i in range(2)]
    (tmp_path / "accounts.json").write_text(json.dumps(rows))
    clock = Clock()
    accounts, store, admission = build(tmp_path, clock)
    text = TextTaskService(store.path, admission=admission, clock=clock)
    images = ImageTaskService(tmp_path / "images.json", store=store, admission=admission)
    return clock, accounts, store, admission, text, images



def text_submit(rt, request_id, *, owner="owner-a", source=SOURCE_A, product="product-a", step=None,
                conversation=None):
    _, _, _, _, text, _ = rt
    return text.submit(owner, {"client_request_id": request_id,
        "client_conversation_id": conversation or f"session-{request_id}", "model": "fixture-text",
        "messages": [{"role": "user", "content": "synthetic"}],
        **({"product_work": {"product_ref": product, "step_ref": step or request_id}} if product else {})}, source=source)


def image_submit(rt, request_id, *, owner="owner-a", source=SOURCE_A, product="product-a", step=None):
    _, _, _, _, _, images = rt
    return images.submit_generation({"id": owner, "role": "admin", "_trusted_source": source,
                                     "external_image_client": True}, client_task_id=request_id,
        prompt="synthetic", model="gpt-image-2", size=None,
        client_conversation_id=f"image-{request_id}",
        **({"product_work": {"product_ref": product, "step_ref": step or request_id}} if product else {}))


def receipt(rt, kind, owner, request_id):
    _, _, store, _, _, _ = rt
    with store.connect() as db:
        return store.read_receipt(db, kind, owner, request_id)


def finish(rt, kind, owner, request_id):
    clock, _, store, _, _, _ = rt
    with store.transaction() as db:
        row = store.read_receipt(db, kind, owner, request_id)
        row.update(status="success" if kind == "image" else "succeeded", _executing=False,
                   _turn_reserved=False, _attempt_finished_at=clock.now,
                   upstream_unfinished=False, upstream_outcome="completed")
        store.write_receipt(db, kind, owner, request_id, row)


def parent(rt, row):
    _, _, store, _, _, _ = rt
    with store.connect() as db:
        return store.runtime(db, row["_product_work_key"])


def test_refill_claims_independent_products_in_one_authority_read(runtime, monkeypatch):
    _, _, store, admission, _, _ = runtime
    for name, source in [("first", SOURCE_A), ("second", SOURCE_A), ("other", SOURCE_B)]:
        text_submit(runtime, name, product=name, source=source)
    plans = []
    build_snapshot = admission._snapshot

    def observe(*args, **kw):
        plans.append(True)
        return build_snapshot(*args, **kw)

    monkeypatch.setattr(admission, "_snapshot", observe)
    claims = admission.claim_ready()
    assert len(plans) == 1
    # Source rotation starts at internal:content, before internal:listing.
    assert [c.request_id for c in claims] == ["other", "first"]
    rows = [receipt(runtime, c.kind, c.owner, c.request_id) for c in claims]
    assert len({r["provider_account_identity"] for r in rows}) == 2
    assert all(parent(runtime, r)["slot_held"] for r in rows)
    assert all(r["_submission_started"] is False for r in rows)
    assert receipt(runtime, "text", "owner-a", "second")["status"] == "queued"
    assert not admission.claim_ready()
    with store.connect() as db:
        assert store.runtime(db, "fairness")["source"] == SOURCE_A
    finish(runtime, "text", "owner-a", "first")
    assert [c.request_id for c in admission.claim_ready()] == ["second"]


def _queued_product_continuation(runtime, name, account, *, product=None, client=None):
    # An original from the same product has already acquired its lifecycle
    # slot. The next saved turn must stay on its own physical Chat session.
    _, _, store, _, text, _ = runtime
    key = product or name
    seed = name + "-seed"
    text_submit(runtime, seed, product=key)
    with store.transaction() as db:
        prior = store.read_receipt(db, "text", "owner-a", seed)
        record_slot(store, db, prior)
    finish(runtime, "text", "owner-a", seed)
    session = {"provider_binding_id": f"binding-{account}", "provider_account_identity": f"account-{account}",
               "conversation_id": "conversation-" + name, "parent_message_id": "answer-" + seed}
    update_receipt(runtime, "text", "owner-a", seed, **session, content="saved", _upstream_terminal=True)
    body = {"client_request_id": name, "client_conversation_id": client or "client-" + name,
            "model": "fixture-text", "messages": [{"role": "user", "content": "synthetic"}],
            "product_work": {"product_ref": key, "step_ref": name}, **session}
    assert text.submit("owner-a", body, source=SOURCE_A)["status"] == "queued"


def test_refill_batches_only_independent_bound_continuations(runtime, monkeypatch):
    _, _, _, admission, _, _ = runtime
    for account in range(2):
        _queued_product_continuation(runtime, f"next-{account}", account)
    plans = []
    scan = admission._snapshot

    def count(*args, **kwargs):
        plans.append(True)
        return scan(*args, **kwargs)

    monkeypatch.setattr(admission, "_snapshot", count)
    claims = admission.claim_ready()
    assert len(plans) == 1
    assert {c.request_id for c in claims} == {"next-0", "next-1"}
    for claim in claims:
        index = claim.request_id[-1]
        row = receipt(runtime, "text", "owner-a", claim.request_id)
        assert row["provider_account_identity"] == "account-" + index
        assert row["provider_binding_id"] == "binding-" + index
        assert row["conversation_id"] == "conversation-" + claim.request_id
        assert row["_submission_started"] is False
        assert row["status"] == "running" and row["_claim_id"] == claim.claim
    assert not admission.claim_ready()
    for claim in claims:
        claim.before_send()
        assert receipt(runtime, "text", "owner-a", claim.request_id)["_submission_started"] is True


@pytest.mark.parametrize("boundary", ["account", "same_product", "bytes", "order", "limit"])
def test_bound_continuation_refill_respects_existing_reservation_boundaries(runtime, monkeypatch, boundary):
    _, _, _, admission, _, _ = runtime
    admission.settings = lambda: {"image_account_concurrency": 2, "codex_max_concurrency": 2,
                                  "chat_account_concurrency": 2}
    _queued_product_continuation(runtime, "one", 0)
    _queued_product_continuation(runtime, "two", 0 if boundary == "account" else 1,
                                 product="one" if boundary == "same_product" else None,
                                 client="client-one" if boundary == "order" else None)
    if boundary == "bytes":
        size = max(receipt(runtime, "text", "owner-a", key)["_input_bytes"] for key in ("one", "two"))
        monkeypatch.setattr(admission, "MAX_ACTIVE_INPUT_BYTES", size)
    claims = admission.claim_ready(limit=1 if boundary == "limit" else None)
    assert len(claims) == 1
    other = "one" if claims[0].request_id == "two" else "two"
    waiting = receipt(runtime, "text", "owner-a", other)
    assert waiting["status"] == "queued" and not waiting.get("_claim_id")
    assert not waiting.get("_submission_started")


def test_bound_refill_finishes_under_one_writer_and_rechecks_pause_before_send(runtime, tmp_path):
    from services.request_context import AdmissionLost
    from threading import Barrier
    clock, _, _, first, text, images = runtime
    for i in range(2):
        _queued_product_continuation(runtime, f"owned-{i}", i)
    _, _, second = build(tmp_path, clock)
    ready = Barrier(2)

    def reserve(scheduler):
        ready.wait(timeout=10)
        return scheduler.claim_ready()

    with ThreadPoolExecutor(max_workers=2) as workers:
        batches = list(workers.map(reserve, (first, second)))
    assert sorted(map(len, batches)) == [0, 2]
    by_id = {c.request_id: c for batch in batches for c in batch}
    assert set(by_id) == {"owned-0", "owned-1"}
    service = ProductWorkService(text, images, clock=clock)
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    service.admission_control(identity, "owned-1", True, 0)
    with pytest.raises(AdmissionLost):
        by_id["owned-1"].before_send()
    assert not receipt(runtime, "text", "owner-a", "owned-1")["_submission_started"]
    by_id["owned-0"].before_send()
    assert receipt(runtime, "text", "owner-a", "owned-0")["_submission_started"] is True


def test_bound_refill_does_not_preclaim_an_uncertain_sibling(runtime):
    for i in range(2):
        _queued_product_continuation(runtime, f"linked-{i}", i)
    update_receipt(runtime, "text", "owner-a", "linked-1", _submission_started=True)
    assert [c.request_id for c in runtime[3].claim_ready()] == ["linked-0"]
    original = receipt(runtime, "text", "owner-a", "linked-1")
    assert original["status"] == "unknown" and original.get("_submission_started") is True
    assert not original.get("_claim_id")


def test_refill_counts_aggregate_input_and_conversation_order(runtime, monkeypatch):
    _, _, _, admission, _, _ = runtime
    for name in ("1a", "1b", "2a"):
        text_submit(runtime, name, product=name, conversation=name[0])
    row = receipt(runtime, "text", "owner-a", "1a")
    monkeypatch.setattr(admission, "MAX_ACTIVE_INPUT_BYTES", row["_input_bytes"])
    assert [c.request_id for c in admission.claim_ready()] == ["1a"]
    assert not admission.claim_ready()
    monkeypatch.setattr(admission, "MAX_ACTIVE_INPUT_BYTES", 128 * 1024 * 1024)
    assert [c.request_id for c in admission.claim_ready()] == ["2a"]


def test_concurrent_product_dispatchers_never_charge_one_preparing_turn_twice(runtime, tmp_path):
    clock, _, _, first, _, _ = runtime
    _, _, other = build(tmp_path, clock)
    for name in ("one", "two", "three", "four"):
        text_submit(runtime, name, product=name)
    from threading import Barrier
    ready = Barrier(2)

    def fill(scheduler):
        ready.wait(timeout=10)
        return scheduler.claim_ready()

    with ThreadPoolExecutor(max_workers=2) as jobs:
        groups = list(jobs.map(fill, [first, other]))
    assert sorted(map(len, groups)) == [0, 2]
    claimed = [claim for group in groups for claim in group]
    assert [c.request_id for c in claimed] == ["one", "two"]
    rows = [receipt(runtime, c.kind, c.owner, c.request_id) for c in claimed]
    assert len({r["provider_account_identity"] for r in rows}) == 2
    for claim in claimed:
        claim.before_send()
    assert other.claim_ready() == ()
    finish(runtime, "text", "owner-a", "two")
    assert [c.request_id for c in other.claim_ready()] == ["three"]


def test_refill_empty_window_does_not_claim_a_product(runtime):
    _, _, _, admission, _, _ = runtime
    text_submit(runtime, "one")
    assert admission.claim_ready(limit=0) == ()
    assert receipt(runtime, "text", "owner-a", "one")["status"] == "queued"
    assert admission.claim_next().request_id == "one"


def test_refill_stop_between_launches_releases_every_unstarted_original(runtime, monkeypatch):
    _, _, _, admission, _, _ = runtime
    for name in ("one", "two", "three"):
        text_submit(runtime, name, product=name)
    claims = admission.claim_ready()
    assert len(claims) == 2
    started = []

    def start(name, handler, claim):
        if admission._stop.is_set():
            return None
        started.append(claim.request_id)
        admission._stop.set()
        return object()

    monkeypatch.setattr(admission, "_start_worker", start)
    admission._launch_claims(claims)
    assert started == ["one"]
    for name in ("two", "three"):
        row = receipt(runtime, "text", "owner-a", name)
        assert row["status"] == "queued" and not row.get("_claim_id") and not row.get("_submission_started")
    assert receipt(runtime, "text", "owner-a", "one")["status"] == "running"


def test_refill_releases_siblings_even_when_first_release_fails(runtime, monkeypatch):
    _, _, _, admission, _, _ = runtime
    for name in ("one", "two"):
        text_submit(runtime, name, product=name)
    claims = admission.claim_ready()
    assert len(claims) == 2
    release = admission._reject_before_send
    visited = []

    def fail_to_start(*args):
        raise RuntimeError("no execution thread")

    def release_one(claim, reason):
        visited.append(claim.request_id)
        if len(visited) == 1:
            raise TimeoutError("first release busy")
        return release(claim, reason)

    monkeypatch.setattr(admission, "_start_worker", fail_to_start)
    monkeypatch.setattr(admission, "_reject_before_send", release_one)
    with pytest.raises(RuntimeError, match="no execution thread"):
        admission._launch_claims(claims)
    assert visited == ["one", "two"]
    blocked = receipt(runtime, "text", "owner-a", "one")
    assert blocked["status"] == "running" and not blocked.get("_submission_started")
    released = receipt(runtime, "text", "owner-a", "two")
    assert released["status"] == "queued" and not released.get("_claim_id")
    assert not released.get("_submission_started")


def test_two_old_children_cannot_break_an_independent_product_handoff(runtime):
    # A legacy original with two conflicting children is not proof of a
    # replacement. It must neither crash planning nor stop unrelated work.
    for rid in ("retained", "retired-a", "retired-b"):
        text_submit(runtime, rid, product=rid)
        finish(runtime, "text", "owner-a", rid)
    for rid in ("retired-a", "retired-b"):
        update_receipt(runtime, "text", "owner-a", rid, _supersedes_request_id="retained")
    text_submit(runtime, "new-sibling", product="unrelated")
    assert runtime[3].claim_next().request_id == "new-sibling"


@pytest.mark.parametrize("image_first", [False, True])
def test_preparing_products_leave_only_actual_new_places(runtime, image_first):
    _, _, _, admission, _, _ = runtime
    for name in ("left", "right"):
        (image_submit if image_first else text_submit)(runtime, name, product=name)
        assert admission.claim_next().request_id == name
    (text_submit if image_first else image_submit)(runtime, "third", product="third")
    assert admission.claim_next() is None, "an in-progress product preparation already owns that account's place"
    finish(runtime, "image" if image_first else "text", "owner-a", "left")
    assert admission.claim_next().request_id == "third"


def test_queued_discovery_only_decodes_parents_needed_by_this_pass(runtime, monkeypatch):
    _, _, store, admission, _, _ = runtime
    for rid in ("first", "held", "last"):
        text_submit(runtime, rid, product=rid)
    with store.transaction() as db:
        key = store.read_receipt(db, "text", "owner-a", "held")["_product_work_key"]
        parent = store.runtime(db, key)
        store.set_runtime(db, key, {**parent, "state": "paused"})
        store.set_runtime(db, "product_work:unrelated", {"state": "archived", "marker": "unrelated-saved-parent"})
    decoded = []
    loads = json.loads

    def observe(value, *args, **kwargs):
        # Count decoded parent records, not the outer list of raw SQL rows.
        if value.startswith("{") and "unrelated-saved-parent" in value:
            decoded.append(value)
        return loads(value, *args, **kwargs)

    with store.connect() as db, monkeypatch.context() as patch:
        patch.setattr(json, "loads", observe)
        assert [r[2] for r in admission._metadata_receipts(db, ("queued",))] == ["first", "last"]
        assert not decoded
        # The actual allocation still takes the ordinary complete parent snapshot.
        from services.product_work import state_snapshot
        assert state_snapshot(store, db)["product_work:unrelated"]["state"] == "archived"
        assert len(decoded) == 1
        store.set_runtime(db, key, parent)
        assert [r[2] for r in admission._metadata_receipts(db, ("queued",))] == ["first", "held", "last"]
        assert len(decoded) == 1


def test_claim_does_not_index_missing_node_history_for_an_ordinary_product(runtime, monkeypatch):
    from services import pool_admission
    _, _, _, admission, _, _ = runtime
    text_submit(runtime, "old", product="other")
    finish(runtime, "text", "owner-a", "old")
    text_submit(runtime, "first")
    physical = pool_admission.physical_conversation_key

    def check_pending(row):
        assert row.get("request_id") != "old"
        return physical(row)

    monkeypatch.setattr(pool_admission, "physical_conversation_key", check_pending)
    monkeypatch.setattr(admission, "_missing_node_unfinished_by_conversation",
                        lambda rows: pytest.fail("no missing-node retry in this queue"))
    assert admission.claim_next().request_id == "first"


def test_parent_discovery_matches_complete_snapshot_across_large_queues(runtime):
    from services.product_work import state_snapshot
    store = runtime[2]
    with store.transaction() as db:
        for index in range(1_010):
            store.set_runtime(db, f"product_work:{index}", {"index": index, "state": "active" if index % 2 else "paused"})
        store.set_runtime(db, "work:unrelated", {"state": "active"})
        requested = {f"product_work:{i}" for i in range(1_005)} | {"work:unrelated", "product_work:gone", None}
        full = state_snapshot(store, db)
        assert len(full) == 1_010
        assert state_snapshot(store, db, keys=requested) == {k: v for k, v in full.items() if k in requested}
        assert state_snapshot(store, db, keys=set()) == {}


def held_parent(rt, kind, owner, request_id):
    _, _, store, _, _, _ = rt
    with store.transaction() as db:
        row = store.read_receipt(db, kind, owner, request_id)
        record_slot(store, db, row, True)
        store.write_receipt(db, kind, owner, request_id, row)


def rejected_without_conversation(rt, owner, request_id):
    clock, _, store, _, _, _ = rt
    with store.transaction() as db:
        row = store.read_receipt(db, "text", owner, request_id)
        row.update(status="failed", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                   _submission_started=True, _executing=False, _turn_reserved=False,
                   _attempt_finished_at=clock.now, upstream_unfinished=False,
                   original_failure_phase="stream_open", original_exception_category="http",
                   original_upstream_request_stage="conversation", original_http_status=404,
                   original_upstream_error_form="detail_text",
                   original_upstream_error={"message": "Model not found"})
        store.write_receipt(db, "text", owner, request_id, row)
        return row


def update_receipt(rt, kind, owner, request_id, **changes):
    _, _, store, _, _, _ = rt
    with store.transaction() as db:
        row = store.read_receipt(db, kind, owner, request_id)
        row.update(changes)
        store.write_receipt(db, kind, owner, request_id, row)


def test_second_connection_preserves_other_threads_sqlite_writer(runtime):
    """Opening another reader must not release our process's SQLite writer lock."""
    import subprocess
    import sys
    from services.task_store import TaskStore

    store = runtime[2]
    other = TaskStore(store.path)
    other.initialize()
    probe = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=0.1) as db:
    try:
        db.execute('BEGIN IMMEDIATE')
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
            raise
        print('busy')
    else:
        db.rollback()
        print('acquired')
"""
    def child_writer():
        return subprocess.check_output([sys.executable, "-c", probe, str(store.path)],
                                       text=True, timeout=12).strip()

    def read_other():
        with other.connect() as db:
            db.execute("SELECT 1 FROM requests LIMIT 1").fetchone()

    with store.transaction():
        assert child_writer() == "busy"
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(read_other).result(timeout=12)
        assert child_writer() == "busy"
    assert child_writer() == "acquired"
    with store.connect() as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


def test_task_database_private_creation_and_existing_file(tmp_path):
    import stat
    from services.task_store import TaskStore

    path = tmp_path / "private ?# receipt.sqlite3"
    TaskStore(path).initialize()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    TaskStore(path).initialize()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    link = tmp_path / "link.sqlite3"
    link.symlink_to(path)
    with pytest.raises(OSError):
        TaskStore(link).initialize()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("field,value", [
    ("_claim_until", "bad"), ("_claim_until", "NaN"), ("_claim_until", False),
    ("_claim_until", -1), ("_ready_at", "bad"), ("_ready_at", "inf"), ("_ready_at", -1),
])
def test_malformed_original_clock_cannot_replay_or_starve_another_account(runtime, tmp_path, kind, field, value):
    clock, _, _, admission, _, _ = runtime
    settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1, "codex_max_concurrency": 1}
    admission.settings = settings
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "original", product="first")
    update_receipt(runtime, kind, "owner-a", "original", _requested_account_identity="account-0")
    if field == "_claim_until":
        context = admission.claim_next()
        assert context and context.request_id == "original"
        context.before_send()
    update_receipt(runtime, kind, "owner-a", "original", **{field: value})
    before = receipt(runtime, kind, "owner-a", "original")
    submit(runtime, "good", owner="owner-b", product="second")
    _, _, second = build(tmp_path, clock)
    second.settings = settings
    with ThreadPoolExecutor(max_workers=2) as threads:
        claims = [c for c in threads.map(lambda worker: worker.claim_next(), (admission, second)) if c]
    assert [c.request_id for c in claims] == ["good"]
    claims[0].before_send()
    saved = receipt(runtime, kind, "owner-b", "good")
    if field == "_claim_until":
        assert saved["provider_account_identity"] == "account-1"
    after = receipt(runtime, kind, "owner-a", "original")
    for key in ("status", "_turn_reserved", "_claim_id", "_submission_started", "_account_resource",
                "_claim_until", "_ready_at", "upstream_outcome", "_product_work_key"):
        assert after.get(key) == before.get(key), key
    assert admission.claim_next() is None
    if field == "_claim_until":
        assert after["waiting"]["reasons"] == ["invalid_claim_deadline"]
        assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 0
    else:
        assert "invalid_scheduling_time" in after["waiting"]["reasons"]
    assert after["waiting"]["action"] == "check_original_receipt"


@pytest.mark.parametrize("value", [None, "bad", "NaN", "inf", True, -1])
def test_unproven_lease_cannot_authorize_a_send_or_heartbeat(runtime, value):
    from services.request_context import AdmissionLost

    admission = runtime[3]
    text_submit(runtime, "unproven")
    context = admission.claim_next()
    assert context.request_id == "unproven"
    update_receipt(runtime, "text", "owner-a", "unproven", _claim_until=value)
    with pytest.raises(AdmissionLost):
        context.before_send()
    with pytest.raises(AdmissionLost):
        admission.renew_claim(context)
    row = context.receipt()
    assert not row.get("_submission_started") and row["_claim_until"] == value
    assert admission.claim_next() is None
    assert context.receipt()["status"] == "running"


def test_legacy_numeric_times_retain_deadline_and_claim(runtime):
    admission, clock = runtime[3], runtime[0]
    text_submit(runtime, "timed")
    update_receipt(runtime, "text", "owner-a", "timed", _ready_at=str(clock.now + 1))
    assert admission.claim_next() is None
    clock.now += 1
    claim = admission.claim_next()
    update_receipt(runtime, "text", "owner-a", "timed", _claim_until=str(clock.now + 2))
    claim.before_send()
    assert claim.receipt()["_submission_started"] is True


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("deadline", ["bad", None, "NaN", True, "1030.0"])
def test_pausing_waits_for_proven_end_of_the_original_lease(runtime, kind, deadline):
    clock, _, _, admission, text, images = runtime
    service = ProductWorkService(text, images, clock=clock)
    caller = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    (text_submit if kind == "text" else image_submit)(runtime, "original", product="holding")
    claim = admission.claim_next()
    assert claim.request_id == "original"
    claim.before_send()
    update_receipt(runtime, kind, "owner-a", "original", _claim_until=deadline)
    expected = {"state": "pausing", "version": 1, "slot_held": True}
    assert service.admission_control(caller, "holding", True, 0)["admission_control"] == expected
    assert service.get(caller, "holding")["admission_control"] == expected
    text_submit(runtime, "another", owner="owner-b", product="independent")
    assert admission.claim_next().request_id == "another"
    row = receipt(runtime, kind, "owner-a", "original")
    assert row["status"] == "running" and row["_claim_until"] == deadline
    assert parent(runtime, row)["admission_control"] == expected
    assert service.get(caller, "holding")["admission_control"] == expected
    if deadline == "1030.0":
        clock.now += 31
        admission.claim_next()
        assert parent(runtime, row)["admission_control"] == {"state": "paused", "version": 1, "slot_held": False}


@pytest.mark.parametrize("drift", ["absent", "missing-key", "wrong-source", "retired-session"])
@pytest.mark.parametrize("kind", ["text", "image"])
def test_broken_product_parent_does_not_prevent_an_independent_claim(runtime, drift, kind):
    _, _, store, admission, _, _ = runtime
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "bad", product="bad")
    submit(runtime, "good", product="good")
    old = receipt(runtime, kind, "owner-a", "bad")
    key = old["_product_work_key"]
    with store.transaction() as db:
        if drift == "missing-key":
            assert old.get("_product_work")
            old.pop("_product_work_key")
            store.write_receipt(db, kind, "owner-a", "bad", old)
        elif drift == "absent":
            db.execute("DELETE FROM task_runtime WHERE name=?", (key,))
        else:
            value = store.runtime(db, key)
            if drift == "wrong-source":
                value["source"] = SOURCE_B
            else:
                value["active_session"] = {"client_conversation_id": "other-session",
                                           "provider_binding_id": "other-binding",
                                           "provider_account_identity": "other-account"}
            store.set_runtime(db, key, value)
    claim = admission.claim_next()
    assert claim and claim.request_id == "good" and claim.kind == kind
    assert admission.claim_next() is None
    blocked = receipt(runtime, kind, "owner-a", "bad")
    assert blocked["status"] == "queued" and not blocked.get("_submission_started")
    assert blocked["_input_ref"] == old["_input_ref"]
    limits = blocked["waiting"]["admission_diagnostics"]["resource_limits"]
    assert any(limit["family"] == "product_parent_state" for limit in limits)


def test_mixed_text_image_share_one_parent_and_continuation_skips_new_slot(runtime):
    text_submit(runtime, "text")
    image_submit(runtime, "image", step="image")
    first = runtime[3].claim_next()
    assert first and first.request_id == "text"
    assert parent(runtime, receipt(runtime, "text", "owner-a", "text"))["slot_held"]
    finish(runtime, "text", "owner-a", "text")
    second = runtime[3].claim_next()
    assert second and second.kind == "image" and second.request_id == "image"
    image_parent = parent(runtime, receipt(runtime, "image", "owner-a", "image"))
    assert image_parent["state"] == "active" and image_parent["slot_held"]


def test_actual_chat_capacity_is_shared_across_sources_and_claim_is_atomic(runtime):
    text_submit(runtime, "a", owner="owner-a", source=SOURCE_A, product="a")
    text_submit(runtime, "b", owner="owner-b", source=SOURCE_B, product="b")
    admission = runtime[3]
    runtime[1].update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claimed = list(pool.map(lambda _: admission.claim_next(), range(2)))
    claimed = [item for item in claimed if item is not None]
    assert len(claimed) == 1
    assert parent(runtime, receipt(runtime, "text", claimed[0].owner, claimed[0].request_id))["slot_held"]
    queued = "b" if claimed[0].request_id == "a" else "a"
    assert receipt(runtime, "text", "owner-b" if queued == "b" else "owner-a", queued)["status"] == "queued"
    assert admission.claim_next() is None


def test_admission_pause_is_cas_fenced_and_reacquires_only_via_claim(runtime):
    text_submit(runtime, "pause-me", product="paused-product")
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}

    paused = service.admission_control(identity, "paused-product", True, 0)
    assert paused["admission_control"] == {"state": "paused", "version": 1, "slot_held": False}
    assert runtime[3].claim_next() is None
    wait = receipt(runtime, "text", "owner-a", "pause-me")["waiting"]
    assert "product_admission_paused" in {limit["family"] for limit in wait["admission_diagnostics"]["resource_limits"]}
    with pytest.raises(Exception, match="PRODUCT_WORK_ADMISSION_VERSION_CONFLICT"):
        service.admission_control(identity, "paused-product", True, 0)

    resumed = service.admission_control(identity, "paused-product", False, 1)
    assert resumed["admission_control"] == {"state": "active", "version": 2, "slot_held": False}
    claimed = runtime[3].claim_next()
    assert claimed and claimed.request_id == "pause-me"
    assert parent(runtime, receipt(runtime, "text", "owner-a", "pause-me"))["admission_control"]["slot_held"]


@pytest.mark.parametrize("kind", ["text", "image"])
def test_missing_member_allows_only_unheld_admission_pause(runtime, kind):
    (text_submit if kind == "text" else image_submit)(runtime, "missing", product="missing-product")
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    with runtime[2].transaction() as db:
        if kind == "text":
            db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("owner-a", "missing"))
        else:
            db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner-a:missing",))
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.get(identity, "missing-product")
    before = service.get_admission(identity, "missing-product")
    assert before == {"protocol": "product-work-admission-v1", "product_ref": "missing-product",
                      "state": "queued", "version": 1, "admission_control": {
                          "state": "active", "version": 0, "slot_held": False},
                      "member_receipts_complete": False}
    paused = service.admission_control(identity, "missing-product", True, before["admission_control"]["version"])
    assert paused["member_receipts_complete"] is False
    assert paused["admission_control"] == {"state": "paused", "version": 1, "slot_held": False}
    assert service.get_admission(identity, "missing-product") == paused
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.admission_control(identity, "missing-product", False, 1)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_ADMISSION_VERSION_CONFLICT"):
        service.admission_control(identity, "missing-product", True, 0)
    with runtime[2].connect() as db:
        assert runtime[2].read_receipt(db, kind, "owner-a", "missing") is None


def test_missing_member_with_held_slot_or_wrong_owner_never_releases(runtime):
    text_submit(runtime, "claimed", product="claimed-product")
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    assert runtime[3].claim_next().request_id == "claimed"
    with runtime[2].transaction() as db:
        parent = runtime[2].runtime(db, receipt(runtime, "text", "owner-a", "claimed")["_product_work_key"])
        db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("owner-a", "claimed"))
    assert parent["admission_control"]["slot_held"] is True
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.admission_control(identity, "claimed-product", True, 0)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_OWNER_CONFLICT|PRODUCT_WORK_NOT_FOUND"):
        service.get_admission({**identity, "id": "other"}, "claimed-product")
    with runtime[2].connect() as db:
        saved = runtime[2].runtime(db, parent["key"])
    assert saved["admission_control"]["state"] == "active"
    assert saved["admission_control"]["slot_held"] is True


def test_admission_only_read_never_accepts_mismatched_existing_member(runtime):
    text_submit(runtime, "mismatch", product="mismatch-product")
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    update_receipt(runtime, "text", "owner-a", "mismatch", _product_work_key="other-parent")
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.get_admission(identity, "mismatch-product")
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.admission_control(identity, "mismatch-product", True, 0)


def test_pause_keeps_live_admission_until_lease_ends_then_releases(runtime):
    text_submit(runtime, "live", product="live-product")
    claimed = runtime[3].claim_next()
    assert claimed and claimed.request_id == "live"
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    pausing = service.admission_control(identity, "live-product", True, 0)
    assert pausing["admission_control"] == {"state": "pausing", "version": 1, "slot_held": True}
    with runtime[2].transaction() as db:
        current = runtime[2].read_receipt(db, "text", "owner-a", "live")
        from services.work_lifecycle import WorkLifecycleError
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_NOT_ACTIVE"):
            from services import product_work
            product_work.before_send(runtime[2], db, current)
    finish(runtime, "text", "owner-a", "live")
    # A safe GET must report the expired/finished pause as paused even before
    # a later admission transaction persists that projection.
    assert service.get(identity, "live-product")["admission_control"] == {
        "state": "paused", "version": 1, "slot_held": False}
    text_submit(runtime, "other", owner="owner-b", source=SOURCE_B, product="other-product")
    next_claim = runtime[3].claim_next()
    assert next_claim and next_claim.request_id == "other"
    assert parent(runtime, receipt(runtime, "text", "owner-a", "live"))["admission_control"] == {
        "state": "paused", "version": 1, "slot_held": False}


@pytest.mark.parametrize("kind", ["text", "image"])
def test_pausing_held_parent_keeps_slot_if_claimed_member_receipt_disappears(runtime, kind):
    (text_submit if kind == "text" else image_submit)(runtime, "vanishing", product="held-product")
    claim = runtime[3].claim_next()
    assert claim and claim.kind == kind and claim.request_id == "vanishing"
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    assert service.admission_control(identity, "held-product", True, 0)["admission_control"] == {
        "state": "pausing", "version": 1, "slot_held": True}
    with runtime[2].transaction() as db:
        if kind == "text":
            db.execute("DELETE FROM requests WHERE owner=? AND id=?", ("owner-a", "vanishing"))
        else:
            db.execute("DELETE FROM image_requests WHERE task_key=?", ("owner-a:vanishing",))
        assert reconcile_paused_admission_slots(runtime[2], db, now=runtime[0].now) == 0
    assert runtime[3].claim_next() is None
    observed = service.get_admission(identity, "held-product")
    assert observed["member_receipts_complete"] is False
    assert observed["admission_control"] == {"state": "pausing", "version": 1, "slot_held": True}


def test_pausing_held_parent_keeps_slot_if_existing_member_binding_drifts(runtime):
    text_submit(runtime, "moved", product="drifting-product")
    assert runtime[3].claim_next().request_id == "moved"
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    service.admission_control(identity, "drifting-product", True, 0)
    parent_key = receipt(runtime, "text", "owner-a", "moved")["_product_work_key"]
    update_receipt(runtime, "text", "owner-a", "moved", _product_work_key="other-parent",
                   status="failed", _claim_id=None, _executing=False, _turn_reserved=False)
    with runtime[2].transaction() as db:
        assert reconcile_paused_admission_slots(runtime[2], db, now=runtime[0].now) == 0
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_BINDING_CONFLICT"):
        service.get_admission(identity, "drifting-product")
    with runtime[2].connect() as db:
        parent = runtime[2].runtime(db, parent_key)
    assert parent["admission_control"] == {"state": "pausing", "version": 1, "slot_held": True}


def test_pausing_held_parent_releases_only_after_complete_member_receipts_end(runtime):
    text_submit(runtime, "ended", product="ending-product")
    claim = runtime[3].claim_next()
    assert claim and claim.request_id == "ended"
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    service.admission_control(identity, "ending-product", True, 0)
    finish(runtime, "text", "owner-a", "ended")
    with runtime[2].transaction() as db:
        assert reconcile_paused_admission_slots(runtime[2], db, now=runtime[0].now) == 1
    assert service.get(identity, "ending-product")["admission_control"] == {
        "state": "paused", "version": 1, "slot_held": False}


def test_resume_cannot_drop_a_live_pausing_lease_or_overadmit(runtime):
    text_submit(runtime, "a", product="product-a")
    claim_a = runtime[3].claim_next()
    assert claim_a and claim_a.request_id == "a"
    # Restrict the physical denominator to A's account.  A's admission marker
    # must remain counted while pause is still waiting for its lease to end.
    account = receipt(runtime, "text", "owner-a", "a")["provider_account_identity"]
    disabled = "fixture-token-1" if account == "account-0" else "fixture-token-0"
    runtime[1].update_account(disabled, {"managed_disabled": True}, quiet=True)
    text_submit(runtime, "b", owner="owner-b", source=SOURCE_B, product="product-b")
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    assert service.admission_control(identity, "product-a", True, 0)["admission_control"] == {
        "state": "pausing", "version": 1, "slot_held": True}
    from services.work_lifecycle import WorkLifecycleError
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_ADMISSION_PAUSING"):
        service.admission_control(identity, "product-a", False, 1)
    assert service.get(identity, "product-a")["admission_control"] == {
        "state": "pausing", "version": 1, "slot_held": True}
    assert runtime[3].resource_snapshot()["products"]["slots_held"] == 1
    assert runtime[3].claim_next() is None

    # GET projects this as paused/version 1; one matching resume CAS atomically
    # normalizes it and makes the product eligible to acquire a fresh slot.
    runtime[0].now += runtime[3].CLAIM_SECONDS + 1
    assert service.get(identity, "product-a")["admission_control"] == {
        "state": "paused", "version": 1, "slot_held": False}
    resumed = service.admission_control(identity, "product-a", False, 1)
    assert resumed["admission_control"] == {"state": "active", "version": 2, "slot_held": False}


@pytest.mark.parametrize("kind", ["text", "image"])
def test_eighteen_idle_products_do_not_block_ai_after_restart(runtime, tmp_path, kind):
    for i in range(18):
        request_id = f"saved-{i}"
        text_submit(runtime, request_id, product=f"held-{i}")
        held_parent(runtime, "text", "owner-a", request_id)
        finish(runtime, "text", "owner-a", request_id)
    old = [parent(runtime, receipt(runtime, "text", "owner-a", f"saved-{i}")) for i in range(18)]
    assert all(item["admission_control"]["slot_held"] for item in old)
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "waiting", owner="owner-b", source=SOURCE_B, product="fresh")
    update_receipt(runtime, kind, "owner-b", "waiting", waiting={"reasons": ["resource_full"]})

    _, store, admission = build(tmp_path, runtime[0])
    admission.settings = lambda: {"chat_account_concurrency": 9, "image_account_concurrency": 1,
                                  "codex_max_concurrency": 4}
    snapshot = admission.resource_snapshot()
    assert snapshot["chat_turn"]["slots_free"] == 18
    assert snapshot["products"]["slots_held"] == 18
    claim = admission.claim_next()
    assert claim and (claim.kind, claim.owner, claim.request_id) == (kind, "owner-b", "waiting")
    claim.before_send()
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 17
    with store.connect() as db:
        assert all(store.runtime(db, item["key"]) == item for item in old)
        assert not store.read_receipt(db, kind, "owner-b", "waiting").get("waiting")
    assert admission.claim_next() is None
    assert snapshot["products"]["admission_limited"] is False
    assert snapshot["products"]["slots_total"] is snapshot["products"]["slots_free"] is None


@pytest.mark.parametrize("kind,blocked", [("text", "delayed"), ("image", "delayed"),
                                          ("text", "bound_disabled"), ("text", "unknown"),
                                          ("image", "unknown"), ("text", "cooldown"),
                                          ("image", "no_image")])
def test_product_daemon_replenishes_original_queue_without_poll_or_close(runtime, kind, blocked):
    """Only release fake upstream work. Admission, saving and refilling run normally."""
    from queue import Queue
    from threading import Event
    from time import monotonic
    from services.request_context import current_request

    clock, accounts, store, admission, text, images = runtime
    admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1,
                                   "codex_max_concurrency": 1}
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "blocked", product="blocked")
    if blocked == "delayed":
        update_receipt(runtime, kind, "owner-a", "blocked", _ready_at=clock.now + 100)
    else:
        update_receipt(runtime, kind, "owner-a", "blocked", _requested_account_identity="account-0",
                       provider_account_identity="account-0", provider_binding_id="binding-0")
        if blocked == "bound_disabled":
            accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
        elif blocked == "cooldown":
            admission.pacing = lambda account, now: (
                {"next_at": now + 60, "cooldown_until": now + 60}
                if account["provider_account_identity"] == "account-0" else {"next_at": now})
        elif blocked == "no_image":
            accounts.update_account("fixture-token-0", {
                "limits_progress": [{"feature_name": "image_gen", "remaining": 0}]}, quiet=True)
        else:
            update_receipt(runtime, kind, "owner-a", "blocked", status="unknown", upstream_outcome="unknown",
                           upstream_unfinished=True, _submission_started=True, _turn_reserved=True)
    original = receipt(runtime, kind, "owner-a", "blocked")
    allowed = {"account-0", "account-1"} if blocked == "delayed" else {"account-1"}
    pending = {f"ready-{i}": Event() for i in range(5)}
    started, finished = Queue(), Queue()
    for request_id in pending:
        submit(runtime, request_id, product=request_id, owner="owner-b")

    def upstream(payload, on_cursor=None):
        context = current_request.get()
        context.before_send()
        started.put((context.request_id, context.receipt()["provider_account_identity"], monotonic()))
        assert pending[context.request_id].wait(25)
        if kind == "text":
            return {"content": "saved-" + context.request_id}
        return {"data": [{"b64_json": "aGVsbG8="}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "chat-" + context.request_id,
                "_parent_message_id": "saved-" + context.request_id}

    text.runner = images.generation_handler = upstream
    admission.register("text", lambda ctx, body: text._run(ctx.owner, ctx.request_id, body))
    admission.register("image", lambda ctx, body: images._run_task(
        ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
    execute = admission.execute

    def observe_execution(context):
        try:
            execute(context)
        finally:
            finished.put(context.request_id)

    admission.execute = observe_execution
    admission.start()
    try:
        active, sent, elapsed = {}, set(), []
        released_at = None
        for index in range(len(pending)):
            request, account, start = started.get(timeout=12)
            assert request in pending and request not in sent
            assert account in allowed and account not in active
            sent.add(request)
            active[account] = request
            if released_at is not None:
                assert start >= released_at
                elapsed.append(round(1000 * (start - released_at), 1))
            if len(active) < len(allowed):
                continue
            assert set(active) == allowed
            if index < len(pending) - 1:
                # Leave the other account busy. Its continued use must neither
                # block the next product nor let a new turn take that account.
                released_at = monotonic()
                pending[active.pop("account-1")].set()
        for request in active.values():
            pending[request].set()
        assert {finished.get(timeout=12) for _ in pending} == set(pending)
        assert started.empty() and finished.empty()
    finally:
        for gate in pending.values():
            gate.set()
        admission.stop()
    assert len(elapsed) == len(pending) - len(allowed)
    print("REFILL", kind, blocked, "ms", elapsed)
    service = ProductWorkService(text, images, clock=clock)
    caller = {"id": "owner-b", "role": "admin", "_trusted_source": SOURCE_A}
    for request in pending:
        row = receipt(runtime, kind, "owner-b", request)
        assert row["status"] == ("succeeded" if kind == "text" else "success")
        work = service.get(caller, request)
        assert work["state"] == "active" and not work["results_saved"]
        assert not work["blocked_reasons"], work["blocked_reasons"]
        assert not row.get("_executing") and not row.get("_turn_reserved")
        if kind == "image":
            closed = service.close(caller, request, results_saved=True, expected_version=work["version"])
            assert closed["results_saved"] and closed["admission_control"]["slot_held"] is False
    held = receipt(runtime, kind, "owner-a", "blocked")
    for field in ("status", "_ready_at", "provider_account_identity", "provider_binding_id", "upstream_outcome"):
        assert held.get(field) == original.get(field)


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled", "blocked_sibling"])
def test_restart_retires_only_a_saved_original_image_turn_on_confirmed_close(runtime, tmp_path, outcome):
    """Use the original saved result across a restart, without another send."""
    from services.request_context import current_request

    clock, _, store, admission, _, images = runtime
    caller = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    calls = []

    def upstream(payload):
        current_request.get().before_send()
        calls.append(payload["provider_account_identity"])
        return {"data": [{"b64_json": "aGVsbG8="}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "original-image", "_parent_message_id": "answer"}

    images.generation_handler = upstream
    admission.register("image", lambda ctx, body: images._run_task(
        ctx.owner + ":" + ctx.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
    image_submit(runtime, "saved")
    admission.execute(admission.claim_next())
    saved = receipt(runtime, "image", "owner-a", "saved")
    assert saved["status"] == "success" and not saved["_executing"] and len(calls) == 1
    # Older versions left the reservation set if no file-ID callback arrived.
    old = {**saved, "_turn_reserved": True}
    _, reopened, after_restart = build(tmp_path, clock)
    work = ProductWorkService(TextTaskService(reopened.path, admission=after_restart, clock=clock),
        ImageTaskService(tmp_path / "images.json", store=reopened, admission=after_restart), clock=clock)

    def restore(**overrides):
        with store.transaction() as db:
            store.write_receipt(db, "image", "owner-a", "saved", {**old, **overrides})

    if outcome == "blocked_sibling":
        restore()
        text_submit(runtime, "still-pending")
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
            work.close(caller, "product-a", results_saved=True)
        assert receipt(runtime, "image", "owner-a", "saved") == old, "failed close must roll back the release"
        assert receipt(runtime, "text", "owner-a", "still-pending")["status"] == "queued"
        return

    if outcome == "failed":
        restore()
        # The saved image alone does not satisfy the separate failure proof.
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_FAILURE_REQUIRED"):
            work.close(caller, "product-a", results_saved=True, outcome="failed")
        assert receipt(runtime, "image", "owner-a", "saved") == old
        text_submit(runtime, "rejected")
        update_receipt(runtime, "text", "owner-a", "rejected", status="failed",
                       upstream_outcome="not_sent", upstream_unfinished=False)
    for change in ({"status": "unknown"}, {"upstream_unfinished": True}, {"upstream_outcome": "unknown"},
                   {"_executing": True}, {"_submission_started": False}, {"_recovery_claim_id": "active"},
                   {"recovery_claim_id": "active"}, {"_recovery_paused": True}, {"_recovery_suppressed": True},
                   {"data": []}, {"data": [{"b64_json": "broken!"}]}, {"request_hash": "bad"},
                   {"_input_ref": "missing.json"}, {"_product_work": {"step_ref": "other"}},
                   {"binding_status": "unknown"}, {"parent_message_id": ""}, {"provider_binding_id": ""},
                   {"_pending_image_output": {"state": "pending"}}, {"error_code": "CONVERSATION_OUTCOME_UNKNOWN"}):
        restore(**change)
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_TURN_UNFINISHED"):
            work.close(caller, "product-a", results_saved=True, outcome=outcome)
        assert receipt(runtime, "image", "owner-a", "saved") == {**old, **change}
    restore()
    view = work.get(caller, "product-a")
    assert not view["blocked_reasons"]
    assert receipt(runtime, "image", "owner-a", "saved") == old, "GET must remain read-only"
    closed = work.close(caller, "product-a", results_saved=True, expected_version=view["version"], outcome=outcome)
    assert closed["state"] == "closing" and closed["admission_control"]["slot_held"] is False
    assert receipt(runtime, "image", "owner-a", "saved") == saved
    assert work.close(caller, "product-a", results_saved=True, outcome=outcome)["state"] == "closing"
    assert after_restart.claim_next() is None and len(calls) == 1


def test_chat_capacity_replenishes_after_turns_finish_without_product_close(runtime):
    """Three ended turns permit three new claims even before close or archive."""
    runtime[3].settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                                   "chat_account_concurrency": 12}
    jobs = [(f"product-{number}", f"owner-{number}", SOURCE_A if number % 2 else SOURCE_B)
            for number in range(28)]
    for request_id, owner, source in jobs:
        text_submit(runtime, request_id, owner=owner, source=source, product=request_id + "-product")
    claimed = [runtime[3].claim_next() for _ in range(24)]
    assert len({item.request_id for item in claimed}) == 24
    assert runtime[3].claim_next() is None
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    sources = {owner: source for _request_id, owner, source in jobs}
    for item in claimed[:3]:
        finish(runtime, "text", item.owner, item.request_id)
    replenished = [runtime[3].claim_next() for _ in range(3)]
    assert all(replenished)
    assert {item.request_id for item in replenished}.isdisjoint({item.request_id for item in claimed})
    assert runtime[3].claim_next() is None
    for item in claimed[:3]:
        # This fixture models a completed local result with no physical archive
        # target; the archive-pending close release has its own regression.
        update_receipt(runtime, "text", item.owner, item.request_id, upstream_outcome="not_sent")
        closed = service.close({"id": item.owner, "role": "admin", "_trusted_source": sources[item.owner]},
                               item.request_id + "-product")
        assert closed["admission_control"]["slot_held"] is False
    # Closing the three products cannot create more physical capacity.
    assert runtime[3].claim_next() is None


def test_restart_retains_product_admission_between_ai_steps(runtime):
    text_submit(runtime, "first", product="same-product", step="copy")
    first = runtime[3].claim_next()
    assert first and first.request_id == "first"
    finish(runtime, "text", "owner-a", "first")
    restarted = TextTaskService(runtime[2].path, admission=runtime[3], clock=runtime[0])
    restarted.submit("owner-a", {"client_request_id": "second", "client_conversation_id": "session-second",
                     "model": "fixture-text", "messages": [{"role": "user", "content": "synthetic"}],
                     "product_work": {"product_ref": "same-product", "step_ref": "image-copy"}}, source=SOURCE_A)
    assert runtime[3].resource_snapshot()["products"]["slots_held"] == 1
    second = runtime[3].claim_next()
    assert second and second.request_id == "second"


def test_ready_continuations_stay_ahead_of_fresh_products_when_cursor_favors_new(runtime):
    # Four physical Chat turns leave fresh capacity available; priority rather
    # than a full cap must still select the two retained continuations first.
    runtime[3].settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                                   "chat_account_concurrency": 2}
    text_submit(runtime, "a-seed", product="product-a")
    text_submit(runtime, "b-seed", owner="owner-b", product="product-b")
    seeded = [runtime[3].claim_next(), runtime[3].claim_next()]
    assert {item.request_id for item in seeded} == {"a-seed", "b-seed"}
    for item in seeded:
        finish(runtime, "text", item.owner, item.request_id)
    text_submit(runtime, "a-next", product="product-a", step="second")
    text_submit(runtime, "b-next", owner="owner-b", product="product-b", step="second")
    text_submit(runtime, "fresh-a", owner="owner-c", product="fresh-a")
    text_submit(runtime, "fresh-b", owner="owner-d", product="fresh-b")
    with runtime[2].transaction() as db:
        runtime[2].set_runtime(db, "fairness", {
            "source": SOURCE_A, "account": "account-0", "owners": {},
            "groups": {SOURCE_A: "workflow:product-new"}, "subgroups": {},
        })
    chosen = [runtime[3].claim_next(), runtime[3].claim_next()]
    assert {item.request_id for item in chosen} == {"a-next", "b-next"}



@pytest.mark.parametrize("last_group", ["product-continuation", "product-new", None])
def test_last_chat_turn_favors_later_continuation_over_older_fresh(runtime, last_group):
    admission = runtime[3]
    admission.settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                                   "chat_account_concurrency": 1}
    text_submit(runtime, "seed", product="continuing")
    assert admission.claim_next().request_id == "seed"
    finish(runtime, "text", "owner-a", "seed")
    text_submit(runtime, "busy", product="unrelated")
    busy = admission.claim_next()
    assert busy.request_id == "busy"
    busy.before_send()
    text_submit(runtime, "older-fresh", product="fresh")
    text_submit(runtime, "later-continuation", product="continuing", step="second")
    with runtime[2].transaction() as db:
        runtime[2].set_runtime(db, "fairness", {
            "source": SOURCE_A, "account": "account-0", "owners": {},
            "groups": {SOURCE_A: "workflow:" + last_group} if last_group else {}, "subgroups": {},
        })
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 1
    chosen = admission.claim_next()
    assert chosen and chosen.request_id == "later-continuation"
    chosen.before_send()
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 0
    assert receipt(runtime, "text", "owner-a", "older-fresh")["status"] == "queued"
    assert receipt(runtime, "text", "owner-a", "busy")["_turn_reserved"]


def test_legacy_live_claim_counts_but_paused_unknown_history_does_not(runtime):
    text_submit(runtime, "old-paused", product="old-paused")
    text_submit(runtime, "old-live", owner="owner-b", source=SOURCE_B, product="old-live")
    with runtime[2].transaction() as db:
        paused = runtime[2].read_receipt(db, "text", "owner-a", "old-paused")
        paused.update(status="unknown", upstream_outcome="unknown", _recovery_paused=True)
        runtime[2].write_receipt(db, "text", "owner-a", "old-paused", paused)
        paused_parent = runtime[2].runtime(db, paused["_product_work_key"])
        paused_parent.update(state="active", slot_held=True)
        paused_parent.pop("admission_control", None)
        runtime[2].set_runtime(db, paused_parent["key"], paused_parent)
        live = runtime[2].read_receipt(db, "text", "owner-b", "old-live")
        live.update(status="running", _claim_id="legacy-live", _claim_until=runtime[0].now + 30,
                    _executing=True, _turn_reserved=True)
        runtime[2].write_receipt(db, "text", "owner-b", "old-live", live)
        live_parent = runtime[2].runtime(db, live["_product_work_key"])
        live_parent.update(state="active", slot_held=True)
        live_parent.pop("admission_control", None)
        runtime[2].set_runtime(db, live_parent["key"], live_parent)
    assert runtime[3].resource_snapshot()["products"]["slots_held"] == 1
    runtime[0].now += 31
    assert runtime[3].resource_snapshot()["products"]["slots_held"] == 0


@pytest.mark.parametrize("claim_first", [False, True])
def test_cancel_step_and_real_admission_cannot_both_win(runtime, claim_first):
    from services.work_lifecycle import WorkLifecycleError
    clock, _, store, admission, text, images = runtime
    text_submit(runtime, "withdraw")
    service = ProductWorkService(text, images, clock=clock)
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    if claim_first:
        claim = admission.claim_next()
        assert claim and claim.request_id == "withdraw"
        original = receipt(runtime, "text", "owner-a", "withdraw")
        with pytest.raises(WorkLifecycleError, match="CANCEL_STEP_NOT_UNSENT"):
            service.cancel_step(identity, "product-a", "withdraw", 1)
        assert receipt(runtime, "text", "owner-a", "withdraw") == original
    else:
        service.cancel_step(identity, "product-a", "withdraw", 1)
        assert admission.claim_next() is None
        restarted = TextTaskService(store.path, admission=admission, clock=clock)
        result = restarted.submit("owner-a", {
            "client_request_id": "withdraw", "client_conversation_id": "session-withdraw", "model": "fixture-text",
            "messages": [{"role": "user", "content": "synthetic"}],
            "product_work": {"product_ref": "product-a", "step_ref": "withdraw"}}, source=SOURCE_A)
        assert result["status"] == "cancelled"
        assert restarted.read_snapshot("owner-a", "withdraw")["cancelled_unsent"]
        assert admission.claim_next() is None


def test_rejected_parent_releases_one_slot_without_rewriting_receipt_and_recovery_reclaims(runtime):
    _, accounts, _, admission, text, images = runtime
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    text_submit(runtime, "rejected", product="rejected-product")
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == "rejected"
    original = rejected_without_conversation(runtime, "owner-a", "rejected")
    original_parent = parent(runtime, original)
    assert original_parent["state"] == "active" and original_parent["slot_held"] is True

    text_submit(runtime, "waiting", owner="owner-b", source=SOURCE_B, product="waiting-product")
    # GET is a projection only: it reports retained parent identity without
    # releasing the historical rejection outside the normal claim transaction.
    snapshot = admission.resource_snapshot()
    assert snapshot["products"] == {"slots_total": None, "slots_held": 1, "slots_free": None,
                                    "lifecycle_slots_held": 1, "admission_limited": False,
                                    "queued_products": 1, "active_products": 1}
    assert parent(runtime, original) == original_parent

    next_claim = admission.claim_next()
    assert next_claim and next_claim.request_id == "waiting"
    assert receipt(runtime, "text", "owner-a", "rejected") == original
    released_parent = parent(runtime, original)
    assert released_parent["state"] == "queued" and released_parent["slot_held"] is False

    work = ProductWorkService(text, images, clock=lambda: runtime[0].now)
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    assert work.adopt(identity, "rejected-product", [
        {"kind": "text", "request_id": "rejected", "step_ref": "rejected"},
    ])["slot_held"] is False

    text_submit(runtime, "recovery", product="rejected-product", step="recovery")
    assert work.adopt(identity, "rejected-product", [
        {"kind": "text", "request_id": "rejected", "step_ref": "rejected"},
        {"kind": "text", "request_id": "recovery", "step_ref": "recovery"},
    ])["slot_held"] is False
    assert admission.claim_next() is None  # The only usable Chat account is occupied by "waiting".
    assert parent(runtime, receipt(runtime, "text", "owner-a", "recovery"))["slot_held"] is False

    accounts.update_account("fixture-token-1", {"managed_disabled": False, "status": "正常"}, quiet=True)
    recovery = admission.claim_next()
    assert recovery and recovery.request_id == "recovery"
    recovered_parent = parent(runtime, receipt(runtime, "text", "owner-a", "recovery"))
    assert recovered_parent["state"] == "active" and recovered_parent["slot_held"] is True


@pytest.mark.parametrize("protected", [
    "unknown", "physical", "success", "active_lease", "recovery_claim", "legacy_recovery_claim",
    "unproven_rejection", "queued_mixed",
])
def test_rejected_parent_never_releases_when_a_member_or_lease_is_protected(runtime, protected):
    text_submit(runtime, "rejected", product="protected-product")
    claimed = runtime[3].claim_next()
    assert claimed and claimed.request_id == "rejected"
    rejected_without_conversation(runtime, "owner-a", "rejected")

    if protected == "unknown":
        update_receipt(runtime, "text", "owner-a", "rejected", status="unknown", upstream_outcome="unknown")
    elif protected == "physical":
        update_receipt(runtime, "text", "owner-a", "rejected", conversation_id="physical-conversation",
                       provider_account_identity="account-0")
    elif protected == "success":
        update_receipt(runtime, "text", "owner-a", "rejected", status="succeeded", upstream_outcome="completed",
                       content="saved original result")
    elif protected == "active_lease":
        update_receipt(runtime, "text", "owner-a", "rejected", _executing=True, _turn_reserved=True)
    elif protected == "recovery_claim":
        update_receipt(runtime, "text", "owner-a", "rejected", recovery_claim_id="active-recovery")
    elif protected == "legacy_recovery_claim":
        update_receipt(runtime, "text", "owner-a", "rejected", _recovery_claim_id="active-recovery")
    elif protected == "unproven_rejection":
        update_receipt(runtime, "text", "owner-a", "rejected", original_upstream_error=None)
    else:
        text_submit(runtime, "queued-child", product="protected-product", step="recovery")
        update_receipt(runtime, "text", "owner-a", "queued-child", _ready_at=runtime[0].now + 60)

    runtime[3].claim_next()
    held = parent(runtime, receipt(runtime, "text", "owner-a", "rejected"))
    assert held["state"] == "active" and held["slot_held"] is True


def test_rejected_parent_never_releases_when_receipt_membership_is_not_bidirectional(runtime):
    text_submit(runtime, "rejected", product="protected-product")
    claimed = runtime[3].claim_next()
    assert claimed and claimed.request_id == "rejected"
    original = rejected_without_conversation(runtime, "owner-a", "rejected")
    text_submit(runtime, "unlisted", product="other-product")
    update_receipt(runtime, "text", "owner-a", "unlisted", _product_work_key=original["_product_work_key"],
                   _ready_at=runtime[0].now + 60)

    assert runtime[3].claim_next() is None
    held = parent(runtime, original)
    assert held["state"] == "active" and held["slot_held"] is True


def test_capacity_shrink_blocks_new_work_only_while_actual_chat_is_occupied(runtime):
    text_submit(runtime, "a-first", owner="owner-a", source=SOURCE_A, product="a")
    text_submit(runtime, "b-first", owner="owner-b", source=SOURCE_B, product="b")
    admission = runtime[3]
    first, second = admission.claim_next(), admission.claim_next()
    assert {first.request_id, second.request_id} == {"a-first", "b-first"}
    finish(runtime, "text", "owner-a", "a-first")
    finish(runtime, "text", "owner-b", "b-first")
    text_submit(runtime, "a-next", owner="owner-a", source=SOURCE_A, product="a")
    text_submit(runtime, "new", owner="owner-c", source=SOURCE_B, product="new")
    update_receipt(runtime, "text", "owner-c", "new", _ready_at=runtime[0].now + 60)
    # One eligible Chat account remains. Its active continuation occupies that
    # actual account capacity, independent of the two retained product parents.
    first_account = receipt(runtime, "text", "owner-a", "a-first")["provider_account_identity"]
    disabled_token = "fixture-token-1" if first_account == "account-0" else "fixture-token-0"
    runtime[1].update_account(disabled_token, {"managed_disabled": True}, quiet=True)
    continuation = admission.claim_next()
    assert continuation and continuation.request_id == "a-next"
    finish(runtime, "text", "owner-a", "a-next")
    assert receipt(runtime, "text", "owner-c", "new")["status"] == "queued"
    assert admission.claim_next() is None

    # UNKNOWN retains both original identity and its actual account occupancy;
    # removing a product-count cap must not make that account reusable.
    with runtime[2].transaction() as db:
        first_row = runtime[2].read_receipt(db, "text", "owner-a", "a-first")
        first_row.update(status="unknown", upstream_outcome="unknown", _attempt_finished_at=None)
        runtime[2].write_receipt(db, "text", "owner-a", "a-first", first_row)
    update_receipt(runtime, "text", "owner-c", "new", _ready_at=runtime[0].now)
    assert admission.claim_next() is None


def test_legacy_retained_product_history_does_not_block_a_new_product(runtime):
    """Only a live pre-marker claim counts; retained legacy history does not."""
    admission = runtime[3]
    for number in range(25):
        request_id = f"retained-{number}"
        text_submit(runtime, request_id, product=f"retained-product-{number}")
        held_parent(runtime, "text", "owner-a", request_id)
        finish(runtime, "text", "owner-a", request_id)
        with runtime[2].transaction() as db:
            row = runtime[2].read_receipt(db, "text", "owner-a", request_id)
            saved = runtime[2].runtime(db, row["_product_work_key"])
            saved.pop("admission_control", None)  # pre-marker durable parent
            runtime[2].set_runtime(db, saved["key"], saved)

    snapshot = admission.resource_snapshot()
    assert snapshot["products"]["slots_held"] == 0
    assert snapshot["products"]["lifecycle_slots_held"] == 25

    text_submit(runtime, "new-product", owner="owner-b", source=SOURCE_B, product="new-product")
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == "new-product"


def test_real_chat_account_capacity_still_queues_a_new_product(runtime):
    admission = runtime[3]
    text_submit(runtime, "first", product="first-product")
    text_submit(runtime, "second", owner="owner-b", source=SOURCE_B, product="second-product")
    text_submit(runtime, "waiting", owner="owner-c", source=SOURCE_A, product="waiting-product")

    first = admission.claim_next()
    second = admission.claim_next()
    assert {first.request_id, second.request_id} == {"first", "second"}
    assert admission.claim_next() is None
    assert receipt(runtime, "text", "owner-c", "waiting")["status"] == "queued"


def test_chat_cooldown_still_queues_a_new_product(runtime):
    _, _, _, admission, _, _ = runtime
    admission._pacing = lambda _account, now: {"next_at": now + 60, "cooldown_until": now + 60}
    text_submit(runtime, "cooling", product="cooling-product")

    assert admission.claim_next() is None
    assert receipt(runtime, "text", "owner-a", "cooling")["status"] == "queued"


def test_persisted_retry_after_blocks_normal_claim_until_exact_deadline(runtime, monkeypatch, tmp_path):
    """The scheduler consumes the durable upstream deadline, not a local 60s floor."""
    from services import account_request_pacing as pacing
    from services.account_request_pacing import AccountRequestClock
    from services.pool_admission import account_clock_key

    clock, accounts, _, admission, _, _ = runtime
    account = accounts.admission_accounts()[0]
    key = account_clock_key(account)
    path = tmp_path / "account_request_clocks" / f"{key}.json"
    path.parent.mkdir()
    monkeypatch.setattr(pacing, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pacing.time, "monotonic", clock)
    monkeypatch.setattr(pacing.time, "time", clock)
    monkeypatch.setattr(pacing.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + seconds))

    limited = type("RateLimited", (), {"status_code": 429, "headers": {"Retry-After": "6"}})()
    AccountRequestClock(key[:12], path).request(
        lambda *_args, **_kwargs: limited, "GET", "https://provider/backend-api/conversation/original")
    persisted = AccountRequestClock(key[:12], path)
    assert persisted.cooldown_until == 1006

    admission.pacing = None
    text_submit(runtime, "retry-after-six", product="cooldown-product")
    update_receipt(runtime, "text", "owner-a", "retry-after-six",
                   _requested_account_identity=account["provider_account_identity"],
                   provider_account_identity=account["provider_account_identity"],
                   provider_binding_id=account["conversation_binding_ids"][0])
    # The unaffected account remains usable while the bound account honors
    # its own upstream cooldown.
    text_submit(runtime, "independent", owner="owner-b", source=SOURCE_B, product=None)
    independent = admission.claim_next()
    assert independent and independent.request_id == "independent"
    assert independent.receipt()["provider_account_identity"] != account["provider_account_identity"]
    clock.now = 1005.999
    assert admission.claim_next() is None
    clock.now = 1006
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == "retry-after-six"


def test_same_product_conversation_members_cannot_start_concurrently(runtime):
    admission = runtime[3]
    text_submit(runtime, "first", product="one-product", step="first", conversation="same-conversation")
    text_submit(runtime, "duplicate", product="one-product", step="duplicate", conversation="same-conversation")

    first = admission.claim_next()
    assert first and first.request_id == "first"
    assert admission.claim_next() is None
    finish(runtime, "text", "owner-a", "first")
    second = admission.claim_next()
    assert second and second.request_id == "duplicate"


def test_fixed_product_lanes_rotate_with_legacy_without_idling_on_unready_continuation(runtime):
    admission = runtime[3]
    # A terminal first member retains the product slot while its ready second
    # member uses the fixed continuation lane rather than a per-product lane.
    text_submit(runtime, "seed", product="held")
    held_parent(runtime, "text", "owner-a", "seed")
    finish(runtime, "text", "owner-a", "seed")
    text_submit(runtime, "continuation", product="held")
    text_submit(runtime, "legacy-a", product=None)
    text_submit(runtime, "legacy-b", owner="owner-b", source=SOURCE_B, product=None)
    first = admission.claim_next()
    finish(runtime, "text", first.owner, first.request_id)
    second = admission.claim_next()
    finish(runtime, "text", second.owner, second.request_id)
    third = admission.claim_next()
    assert [item.request_id for item in (first, second, third)] == ["legacy-b", "legacy-a", "continuation"]
    finish(runtime, "text", third.owner, third.request_id)

    text_submit(runtime, "blocked-continuation", product="held")
    with runtime[2].transaction() as db:
        row = runtime[2].read_receipt(db, "text", "owner-a", "blocked-continuation")
        row["_ready_at"] = runtime[0].now + 100
        runtime[2].write_receipt(db, "text", "owner-a", "blocked-continuation", row)
    text_submit(runtime, "legacy-ready", product=None)
    selected = admission.claim_next()
    assert selected and selected.request_id == "legacy-ready"


def test_rejected_chat_successor_reclaims_released_product_slot(runtime):
    """The three-field Chat retry is a new product admission after release."""
    clock, _, store, admission, text, _ = runtime
    text_submit(runtime, "rejected", product="rejected-product")
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == "rejected"
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner-a", "rejected")
        retained = text.store.load_input(original["_input_ref"])
        original.update(status="failed", error_code="MODEL_NOT_FOUND", upstream_outcome="rejected",
                        _submission_started=True, _executing=False, _turn_reserved=False,
                        provider_binding_id="binding-0", provider_account_identity="account-0",
                        conversation_id=None, parent_message_id=None,
                        original_failure_phase="stream_open", original_exception_category="http",
                        original_upstream_request_stage="conversation", original_http_status=404,
                        original_upstream_error_form="detail_text",
                        original_upstream_error={"message": "Model not found"})
        original["_input_ref"] = text.store.save_input(retained)
        store.write_receipt(db, "text", "owner-a", "rejected", original)

    text_submit(runtime, "waiting", owner="owner-b", source=SOURCE_B, product="waiting-product")
    waiting = admission.claim_next()
    assert waiting and waiting.request_id == "waiting"
    released = parent(runtime, receipt(runtime, "text", "owner-a", "rejected"))
    assert released["state"] == "queued" and released["slot_held"] is False

    successor = text.submit("owner-a", {
        "client_request_id": "chat-successor", "supersedes_request_id": "rejected",
        "client_conversation_id": "session-rejected",
    }, source=SOURCE_A)
    assert successor["product_work"]["product_ref"] == "rejected-product"
    work = ProductWorkService(text, runtime[5], clock=lambda: clock.now)
    parent_after_adopt = work.adopt({"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A},
        "rejected-product", [
            {"kind": "text", "request_id": "rejected", "step_ref": "rejected"},
            {"kind": "text", "request_id": "chat-successor", "step_ref": "rejected"},
        ])
    assert parent_after_adopt["slot_held"] is False
    finish(runtime, "text", "owner-b", "waiting")
    retried = admission.claim_next()
    assert retried and retried.request_id == "chat-successor"
    reclaimed = parent(runtime, receipt(runtime, "text", "owner-a", "chat-successor"))
    assert reclaimed["state"] == "active" and reclaimed["slot_held"] is True


def seed_dependent_turn(runtime):
    text_submit(runtime, 'old', product='exact', step='old', conversation='exact-session')
    held_parent(runtime, 'text', 'owner-a', 'old')
    text_submit(runtime, 'later', product='exact', step='later', conversation='exact-session')
    for rid in ('old', 'later'):
        update_receipt(runtime, 'text', 'owner-a', rid, provider_binding_id='binding-0',
                       provider_account_identity='account-0', conversation_id='exact-physical')
    update_receipt(runtime, 'text', 'owner-a', 'old', status='failed', upstream_outcome='unknown',
                   error_code='RESULT_UNRECOVERABLE', _attempt_finished_at=900.,
                   _attempt_reason='ORIGINAL_RESULT_NO_FINAL', _submission_started=True,
                   request_message_id='original-message', _executing=False, _claim_id=None,
                   _turn_reserved=False, recovery_next_at=None)
    _, _, _, admission, text, _ = runtime
    admission.dependent_recovery = lambda owner, rid, child: text.read(owner, rid,
        _dependent_waiting_id=child)
    admission.pacing = None


@pytest.mark.parametrize("kind,field,value,paused", [
    ("text", "recovery_next_at", "damaged", False),
    ("text", "recovery_next_at", [], True),
    ("text", "recovery_next_at", "broken", True),
    ("text", "recovery_next_at", -1, False),
    ("text", "recovery_lease_until", "not-a-clock", False),
    ("text", "recovery_lease_until", "NaN", False),
    ("text", "recovery_lease_until", False, False),
    ("image", "next_poll_at", {"old": 0}, False),
    ("image", "next_poll_at", True, False),
    ("image", "next_poll_at", "-inf", False),
])
def test_bad_read_time_does_not_starve_other_originals(runtime, kind, field, value, paused):
    clock, _, store, admission, text, _ = runtime
    common = dict(upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                  _submission_started=True, _executing=False, _turn_reserved=True)
    (text_submit if kind == "text" else image_submit)(runtime, "old", product="old-product")
    update_receipt(runtime, kind, "owner-a", "old", **common, provider_binding_id="binding-0",
                   provider_account_identity="account-0", conversation_id="old-physical",
                   request_message_id="old-sent", status="unknown" if kind == "text" else "error",
                   _recovery_paused=paused, **{field: value})
    before = receipt(runtime, kind, "owner-a", "old")
    text_submit(runtime, "due", product="other-product")
    update_receipt(runtime, "text", "owner-a", "due", **common, provider_binding_id="binding-1",
                   provider_account_identity="account-1", conversation_id="due-physical",
                   request_message_id="due-sent", status="unknown", recovery_next_at=str(clock.now))
    _, _, restarted = build(store.path.parent, clock)
    reads = []
    def read_original(row):
        reads.append(row["request_message_id"])
        return {"status": "succeeded", "content": "saved answer", "binding_status": "bound",
                "conversation_id": "due-physical", "parent_message_id": "due-final"}
    worker = TextTaskService(store.path, admission=restarted, clock=clock, recovery_reader=read_original)
    worker.runner = lambda *args, **kwargs: pytest.fail("read recovery must not generate")
    restarted.recoveries["text"] = lambda owner, rid: worker.read(owner, rid, _scheduled_recovery=True)
    restarted.recoveries["image"] = lambda owner, rid: pytest.fail("image read time not proven")
    restarted.recover_one()
    assert reads == ["due-sent"]
    assert receipt(runtime, "text", "owner-a", "due")["status"] == "succeeded"
    assert receipt(runtime, kind, "owner-a", "old") == before
    from services.image_task_service import _public_task
    view = TextTaskService._public(before) if kind == "text" else _public_task(before)
    assert view["recovery_control"]["blocked_by"] == "invalid_scheduling_time"
    assert view["recovery_control"]["field"] == field
    assert view["recovery_control"]["action"] == "check_original_receipt"
    assert view.get(field) is None


def test_recovery_diagnostic_ignores_unrelated_clocks_and_settled_completion():
    from services.task_store import recovery_control
    for kind, clock in (("image", "recovery_next_at"), ("text", "next_poll_at")):
        for status in ("unknown", "succeeded"):
            assert "blocked_by" not in recovery_control(
                {clock: "old", "status": status, "_completion": {"state": "completed", "next_at": "old"}}, kind)


@pytest.mark.parametrize("kind,conflict", [
    ("text", {"_last_sent_sequence": 0}),
    ("text", {"_submission_started": None}),
    ("text", {"_execution_timeline": [{"stage": "accepted"}]}),
    ("text", {"_upstream_terminal": True}),
    ("image", {"_execution_timeline": []}),
    ("image", {"_first_qualified_image_assets_observed_at": 890.0}),
    ("text", {"_execution_timeline": [{"stage": "execution_claimed"}, {"stage": "send_guard_passed"}]}),
    ("text", {"_execution_timeline": [{"stage": "send_call_started"}]}),
    ("text", {"_submission_started": False, "content": "saved response"}),
    ("text", {"send_count": 1}),
    ("text", {"upstream_outcome": "unknown"}),
    ("image", {"upstream_submission_started": True}),
    ("image", {"result_file_ids": ["saved"]}),
    ("image", {"result_sediment_ids": ["saved"]}),
    ("image", {"_pending_image_result_ids": {"file_ids": ["waiting"]}}),
    ("image", {"_pending_image_output": {"id": "captured"}}),
    ("image", {"data": [{"b64_json": "aGVsbG8="}]}),
    ("image", {"_last_sent_sequence": 0}),
])
def test_conflicting_expired_or_requeued_claim_never_replays(runtime, kind, conflict):
    clock, _, store, admission, _, _ = runtime
    submit = text_submit if kind == "text" else image_submit
    submit(runtime, "original", product="original")
    prior = admission.claim_next()
    assert prior is not None and prior.request_id == "original"
    update_receipt(runtime, kind, "owner-a", "original", **conflict)
    original = receipt(runtime, kind, "owner-a", "original")
    text_submit(runtime, "peer", product="independent")
    clock.now += admission.CLAIM_SECONDS + 1
    _, _, restarted = build(store.path.parent, clock)
    next_claim = restarted.claim_next()
    assert next_claim is not None and next_claim.request_id == "peer"
    assert restarted.claim_next() is None
    saved = receipt(runtime, kind, "owner-a", "original")
    assert saved["status"] == ("unknown" if kind == "text" else "error")
    assert saved["error_code"] == "CONVERSATION_OUTCOME_UNKNOWN"
    for key in ("_input_ref", "_product_work_key", "request_message_id",
                "provider_binding_id", "provider_account_identity", *conflict):
        assert saved.get(key) == original.get(key), key
    from services.request_context import AdmissionLost
    with pytest.raises(AdmissionLost):
        prior.before_send()


@pytest.mark.parametrize("kind", ["text", "image"])
def test_expired_original_with_only_preparation_evidence_reuses_same_request_once(runtime, kind):
    clock, _, store, admission, _, _ = runtime
    (text_submit if kind == "text" else image_submit)(runtime, "original")
    prior = admission.claim_next()
    assert prior is not None and prior.request_id == "original"
    original = prior.receipt()
    assert original["_submission_started"] is False
    assert original["_execution_timeline"][-1]["stage"] == "execution_claimed"
    clock.now += admission.CLAIM_SECONDS + 1
    _, _, restarted = build(store.path.parent, clock)
    fresh = restarted.claim_next()
    assert fresh is not None and fresh.request_id == "original" and fresh.claim != prior.claim
    assert fresh.receipt()["_input_ref"] == original["_input_ref"]
    from services.request_context import AdmissionLost
    with pytest.raises(AdmissionLost):
        prior.before_send()
    fresh.before_send()
    clock.now += admission.CLAIM_SECONDS + 1
    assert restarted.claim_next() is None
    saved = receipt(runtime, kind, "owner-a", "original")
    assert saved["status"] == ("unknown" if kind == "text" else "error")
    assert sum(x["stage"] == "send_guard_passed" for x in saved["_execution_timeline"]) == 1


@pytest.mark.parametrize("kind,conflict", [
    ("text", {"_last_sent_sequence": 0}),
    ("text", {"_execution_timeline": [{"stage": "send_guard_passed"}]}),
    ("image", {"result_file_ids": ["captured"]}),
    ("image", {"_pending_image_output": {"id": "preserved"}}),
])
@pytest.mark.parametrize("window", ["stale_queue", "late_guard", "expired_wait"])
def test_original_send_proof_wins_over_a_stale_queue_guard_or_wait_deadline(runtime, kind, conflict, window):
    from services.request_context import AdmissionLost
    clock, _, store, worker, _, _ = runtime
    (text_submit if kind == "text" else image_submit)(runtime, "original")
    prior = worker.claim_next()
    assert prior is not None and prior.request_id == "original"
    if window == "stale_queue":
        conflict = dict(conflict, status="queued", _claim_id=None, _claim_until=None,
                        _executing=False, _turn_reserved=False)
    if window == "expired_wait":
        conflict = dict(conflict, _scheduling={"wait_deadline": "1970-01-01T00:01:00Z"})
        clock.now += worker.CLAIM_SECONDS + 1
    update_receipt(runtime, kind, "owner-a", "original", **conflict)
    if window == "late_guard":
        with pytest.raises(AdmissionLost):
            prior.before_send()
    assert worker.claim_next() is None
    saved = receipt(runtime, kind, "owner-a", "original")
    assert saved["status"] == ("unknown" if kind == "text" else "error")
    assert saved["error_code"] == "CONVERSATION_OUTCOME_UNKNOWN"
    assert saved.get("upstream_outcome") != "not_sent"
    assert saved.get("_submission_started") is False
    for field in ("_last_sent_sequence", "result_file_ids", "_pending_image_output", "_execution_timeline"):
        if field in conflict:
            assert saved[field] == conflict[field], field


def test_restart_closes_only_proven_waits_and_refills_without_original_replay(runtime):
    """Four expired UNKNOWNs with no conversation, one late answer and one deliberate hold."""
    import time
    from collections import Counter
    from services.request_context import current_request
    from services.conversation_binding_service import ConversationBindingService as Binding
    from test.test_recovery_scan_progress import Backend, document

    _, _, store, _, _, _ = runtime
    missing = {f"missing-{i}" for i in range(4)}
    originals = missing | {"late", "paused"}
    queued = {f"new-{i}" for i in range(5)}
    for rid in sorted(originals | queued):
        text_submit(runtime, rid, product=rid)
        update_receipt(runtime, "text", "owner-a", rid, provider_binding_id="binding-0",
                       provider_account_identity="account-0", _requested_account_identity="account-0")
    for rid in originals:
        sent = rid == "late"
        update_receipt(runtime, "text", "owner-a", rid, status="unknown", created_at=1.0,
                       request_message_id="original-user" if sent else "user-" + rid,
                       request_parent_message_id="original-parent", _claim_id="old-" + rid,
                       _claim_until=100.0, _executing=True, _turn_reserved=False,
                       _submission_started=sent, _recovery_paused=rid == "paused",
                       _execution_timeline=[{"stage": "execution_claimed", "at": 2.0}]
                       + ([{"stage": "send_guard_passed", "at": 3.0}] if sent else []),
                       error_code="CONVERSATION_OUTCOME_UNKNOWN", recovery_next_at=101.0)
    before = {rid: receipt(runtime, "text", "owner-a", rid) for rid in originals}
    # Jump only between idle recovery windows. Accelerating wall time 90x
    # also expired healthy 30s send leases in 333ms, while their heartbeat
    # still used a real 10s interval.
    clock = Clock()
    clock.now = 2000.0
    _, _, worker = build(store.path.parent, clock)
    worker.settings = lambda: {"chat_account_concurrency": 6, "image_account_concurrency": 1,
                               "codex_max_concurrency": 1}
    reads, sends = Counter(), []
    backend = Backend([("exact-original", document("exact-original", True))])
    def read_original(row):
        reads[row["request_id"]] += 1
        located, doc = Binding._locate_text_request_conversation(backend, row)
        return Binding._read_text_request_result(backend, located, document=doc)
    def upstream(payload, on_cursor=None):
        ctx = current_request.get()
        ctx.before_send()
        sends.append(ctx.request_id)
        # Allow another dispatch cycle while a healthy, newly sent request
        # is still running. Its real lease has not expired.
        if ctx.request_id == "new-3":
            time.sleep(2.5)
        return {"content": "completed " + ctx.request_id}
    text = TextTaskService(store.path, admission=worker, clock=clock, recovery_reader=read_original, runner=upstream)
    worker.register("text", lambda ctx, body: text._run(ctx.owner, ctx.request_id, body))
    worker.recoveries["text"] = lambda owner, rid: text.read(owner, rid, _scheduled_recovery=True)
    assert worker.resource_snapshot()["chat_turn"]["inflight"] == 6
    worker.start()
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            # The same transaction lock serializes this clock change with
            # new claims. Never drive the scheduler, touch a receipt or jump
            # across an active read or send.
            with store.transaction() as db:
                rows = {rid: store.read_receipt(db, "text", "owner-a", rid) for rid in originals | queued}
                if (all(rows[rid].get("_execution_wait_ended_at") for rid in missing)
                        and all(rows[rid]["status"] == "succeeded" for rid in queued | {"late"})):
                    break
                if not any(r["status"] == "running" or (r.get("_claim_until") or 0) > clock.now
                           or (r.get("recovery_lease_until") or 0) > clock.now for r in rows.values()):
                    due = [rows[rid].get("recovery_next_at") or clock.now for rid in missing | {"late"}
                           if rows[rid]["status"] == "unknown"]
                    if due and min(due) > clock.now:
                        clock.now = min(due)
            time.sleep(0.03)
        # The locator persists the first match and verifies it in a fresh read window.
        assert reads["late"] == 2 and set(reads) == missing | {"late"}
        assert all(reads[rid] >= 3 for rid in missing)
        assert receipt(runtime, "text", "owner-a", "paused") == before["paused"]
        late = receipt(runtime, "text", "owner-a", "late")
        assert late["status"] == "succeeded" and late["content"] == "the original answer"
        for rid in missing:
            saved = receipt(runtime, "text", "owner-a", rid)
            assert saved["upstream_outcome"] == "unknown" and saved.get("_upstream_terminal") is not True
            assert saved["recovery_reason"] == "REQUEST_CONVERSATION_UNATTRIBUTABLE"
            assert saved["_execution_wait_ended_at"] > 0 and saved["_turn_reserved"] is False
            for key in ("provider_binding_id", "provider_account_identity", "_product_work_key",
                        "request_message_id", "client_conversation_id", "_input_ref"):
                assert saved[key] == before[rid][key]
    finally:
        worker.stop()
    assert worker.resource_snapshot()["chat_turn"]["inflight"] == 1
    assert sorted(sends) == sorted(queued)
    assert all(receipt(runtime, "text", "owner-a", rid)["status"] == "succeeded" for rid in queued)


def test_scheduled_original_reads_keep_due_time_and_resume_after_restart(runtime):
    seed_dependent_turn(runtime)
    clock, _, store, admission, text, _ = runtime
    update_receipt(runtime, 'text', 'owner-a', 'old', status='unknown', error_code='CONVERSATION_OUTCOME_UNKNOWN',
                   _attempt_finished_at=None, _attempt_reason=None, recovery_next_at=clock.now + 30)
    calls = []

    def read_original(original):
        calls.append((original['request_id'], original['provider_account_identity']))
        if len(calls) == 1:
            return {'status': 'unknown'}
        return {'status': 'succeeded', 'content': 'original answer', 'binding_status': 'bound',
                'conversation_id': 'exact-physical', 'parent_message_id': 'original-final'}

    text.recovery_reader = read_original
    text.runner = lambda *args, **kwargs: pytest.fail('recovery must not generate another answer')
    admission.recoveries['text'] = lambda owner, rid: text.read(owner, rid, _scheduled_recovery=True)
    admission.recover_one()
    assert calls == []
    clock.now += 30
    admission.recover_one()
    assert calls == [('old', 'account-0')]
    original = receipt(runtime, 'text', 'owner-a', 'old')
    assert original['upstream_outcome'] == 'unknown'
    assert original['recovery_next_at'] > clock.now
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'
    admission.recover_one()
    assert len(calls) == 1
    _, _, restarted = build(store.path.parent, clock)
    restarted_text = TextTaskService(store.path, admission=restarted, clock=clock, recovery_reader=text.recovery_reader)
    restarted_text.runner = text.runner
    restarted.dependent_recovery = lambda owner, rid, child: restarted_text.read(owner, rid, _dependent_waiting_id=child)
    restarted.recoveries['text'] = lambda owner, rid: restarted_text.read(owner, rid, _scheduled_recovery=True)
    clock.now = original['recovery_next_at']
    restarted.recover_one()
    assert calls == [('old', 'account-0'), ('old', 'account-0')]
    final = receipt(runtime, 'text', 'owner-a', 'old')
    assert final['status'] == 'succeeded' and final['content'] == 'original answer'
    assert final['provider_account_identity'] == 'account-0' and final['conversation_id'] == 'exact-physical'
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'
    restarted.recover_one()
    assert len(calls) == 2
    with store.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM requests').fetchone()[0] == 2
    claim = restarted.claim_next()
    assert claim is not None
    assert claim.request_id == "later"
    assert claim.receipt()["provider_account_identity"] == "account-0"
    assert restarted.claim_next() is None


def test_unique_waiter_original_read_once(runtime, monkeypatch):
    seed_dependent_turn(runtime)
    clock, _, store, admission, text, _ = runtime
    calls=[]
    text.recovery_reader = lambda original: calls.append(original['request_id']) or {'status': 'unknown'}
    monkeypatch.setattr(admission, '_acquire_original_read', lambda *a, **k: (None, lambda: None))
    admission.recover_one()
    assert calls == ['old']
    assert receipt(runtime, 'text', 'owner-a', 'old')['_dependent_original_read']['waiting_request_id'] == 'later'
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'
    admission.recover_one()
    assert calls == ['old']


@pytest.mark.parametrize('case', ['pause','terminal','missing_account','extra','different_product','unsent_changed','unavailable_account','child_paused'])
def test_dependent_read_rechecks_and_preserves_stops(runtime, monkeypatch, case):
    seed_dependent_turn(runtime)
    if case == 'pause': update_receipt(runtime, 'text', 'owner-a', 'old', _recovery_paused=True)
    if case == 'terminal': update_receipt(runtime, 'text', 'owner-a', 'old', _upstream_terminal=True)
    if case == 'missing_account': update_receipt(runtime, 'text', 'owner-a', 'old', provider_account_identity=None)
    if case == 'different_product': update_receipt(runtime, 'text', 'owner-a', 'later', _product_work_key='other')
    if case == 'unsent_changed': update_receipt(runtime, 'text', 'owner-a', 'later', _submission_started=True)
    if case == 'child_paused': update_receipt(runtime, 'text', 'owner-a', 'later', _recovery_paused=True)
    if case == 'extra':
        text_submit(runtime, 'third', product='exact', step='third', conversation='exact-session')
        update_receipt(runtime, 'text', 'owner-a', 'third', provider_binding_id='binding-0',
                       provider_account_identity='account-0', conversation_id='exact-physical')
    _, _, _, admission, text, _ = runtime
    calls=[]
    text.recovery_reader = lambda original: calls.append(original['request_id']) or {'status': 'unknown'}
    monkeypatch.setattr(admission, '_acquire_original_read', lambda *a, **k:
                        NotImplemented if case == 'unavailable_account' else (None, lambda: None))
    admission.recover_one()
    assert calls == []
    assert '_dependent_original_read' not in receipt(runtime, 'text', 'owner-a', 'old')


def test_dependent_read_revalidates_after_permit(runtime, monkeypatch):
    seed_dependent_turn(runtime)
    _, _, _, admission, text, _ = runtime
    calls=[]
    text.recovery_reader = lambda original: calls.append(original['request_id']) or {'status': 'unknown'}
    def acquire(*args, **kwargs):
        update_receipt(runtime, 'text', 'owner-a', 'later', status='cancelled')
        return None, lambda: None
    monkeypatch.setattr(admission, '_acquire_original_read', acquire)
    admission.recover_one()
    assert calls == []
    assert '_dependent_original_read' not in receipt(runtime, 'text', 'owner-a', 'old')


def test_dependent_read_respects_real_account_permit_gate(runtime, monkeypatch):
    seed_dependent_turn(runtime)
    _, _, _, admission, text, _ = runtime
    calls=[]; permits=[]
    text.recovery_reader = lambda original: calls.append(original['request_id'])
    def deny(*args, **kwargs):
        permits.append(True)
        return False
    monkeypatch.setattr('services.account_request_pacing.reserve_account_original_read', deny)
    admission.recover_one()
    assert permits == [True]
    assert calls == []
    assert '_dependent_original_read' not in receipt(runtime, 'text', 'owner-a', 'old')


def test_dependent_claim_is_durable_and_prevents_concurrent_second_read(runtime):
    import threading
    seed_dependent_turn(runtime)
    text=runtime[4]; entered=threading.Event(); release=threading.Event(); calls=[]
    def reader(item):
        calls.append(item['request_id']); entered.set(); assert release.wait(2); return {'status':'unknown'}
    text.recovery_reader=reader
    def read():
        return text.read('owner-a', 'old', _dependent_waiting_id='later')
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(read)
        assert entered.wait(2)
        second=pool.submit(read)
        second.result(timeout=2)
        release.set()
        first.result(timeout=2)
    assert calls == ['old']
    old = receipt(runtime, 'text', 'owner-a', 'old')
    assert old['_dependent_original_read']['waiting_request_id'] == 'later'
    assert old['_attempt_finished_at'] == 900.
    assert old['recovery_next_at'] is None
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'
    text.read('owner-a', 'old', _dependent_waiting_id='later')
    assert calls == ['old']


def test_dependent_read_adopts_only_original_final_and_never_sends(runtime, monkeypatch):
    seed_dependent_turn(runtime)
    _, _, _, admission, text, _ = runtime
    calls=[]
    text.recovery_reader = lambda original: calls.append(original['request_id']) or {
        'status': 'succeeded', 'content': 'original result', 'binding_status': 'bound',
        'conversation_id': 'exact-physical', 'parent_message_id': 'original-final'}
    monkeypatch.setattr(admission, '_acquire_original_read', lambda *a, **k: (None, lambda: None))
    admission.recover_one()
    assert calls == ['old']
    original = receipt(runtime, 'text', 'owner-a', 'old')
    assert original['status'] == 'succeeded' and original['content'] == 'original result'
    assert original['parent_message_id'] == 'original-final'
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'
    assert not original.get('_completion')


def test_background_dependent_read_reserves_account_once_and_recovers_after_restart(runtime, monkeypatch):
    import threading
    seed_dependent_turn(runtime)
    clock, _, store, admission, text, _ = runtime
    finished = threading.Event()
    calls = []
    monkeypatch.setattr('services.account_request_pacing.reserve_account_original_read',
                        lambda account, *a, **k: calls.append(('reserve', account['provider_account_identity'])) or True)
    monkeypatch.setattr('services.account_request_pacing.release_account_original_read',
                        lambda *a, **k: finished.set())
    text.recovery_reader = lambda original: calls.append(('read', original['request_id'])) or {'status': 'unknown'}
    admission.recover_one(background=True)
    assert finished.wait(3)
    assert calls == [('reserve', 'account-0'), ('read', 'old')]
    _, _, restarted = build(store.path.parent, clock)
    restarted.pacing = None
    restarted.dependent_recovery = lambda *a: pytest.fail('an ended original was read twice')
    restarted.recover_one()
    assert calls == [('reserve', 'account-0'), ('read', 'old')]
    assert receipt(runtime, 'text', 'owner-a', 'later')['status'] == 'queued'


def test_dependent_poll_and_scheduler_reuse_single_text_scan(runtime, monkeypatch):
    import threading
    seed_dependent_turn(runtime)
    update_receipt(runtime, 'text', 'owner-a', 'later', waiting={'reasons':['resource_full']})
    _, _, store, admission, text, _ = runtime
    # The fake account must not inherit another test's persisted pacing clock.
    monkeypatch.setattr('services.account_request_pacing.DATA_DIR', store.path.parent)
    monkeypatch.setattr('services.account_request_pacing._clocks', {})
    scans=[]; original=store.claim_receipts
    def counted(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, 'claim_receipts', counted)
    finished=threading.Event(); reads=[]
    monkeypatch.setattr('services.account_request_pacing.reserve_account_original_read',lambda *a, **k: True)
    monkeypatch.setattr('services.account_request_pacing.release_account_original_read',lambda *a, **k: finished.set())
    text.recovery_reader = lambda original: reads.append(original['request_id']) or {
        'status':'succeeded', 'content':'original result', 'binding_status':'bound',
        'conversation_id':'exact-physical', 'parent_message_id':'original-final'}
    for _ in range(3):
        assert text.read_snapshot('owner-a','later')['status'] == 'queued'
    assert not reads
    admission.recover_one(background=True)
    assert finished.wait(3)
    assert reads == ['old']
    assert scans == [], 'must reuse already-loaded text rows and only read relevant image rows'
    assert receipt(runtime,'text','owner-a','old')['status'] == 'succeeded'
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == 'later'
    assert not receipt(runtime,'text','owner-a','later').get('waiting')
    from services.request_context import current_request
    sent=[]
    def runner(body, on_cursor):
        current_request.get().before_send()
        sent.append(body['client_request_id'])
        return {'content':'synthetic next answer'}
    text.runner = runner
    admission.register('text', lambda context, body: text._run(context.owner, context.request_id, body))
    admission.execute(claimed)
    assert sent == ['later']
    assert receipt(runtime,'text','owner-a','later')['status'] == 'succeeded'


@pytest.mark.parametrize('image_status,unfinished_flag', [
    ('queued',False), ('running',False), ('error',True), ('success',True)])
def test_dependent_scan_retains_unfinished_image_conversation_blocker(runtime, monkeypatch, image_status, unfinished_flag):
    seed_dependent_turn(runtime)
    image_submit(runtime, 'third', product='exact', step='third')
    update_receipt(runtime, 'image', 'owner-a', 'third',
                   provider_binding_id='binding-0', provider_account_identity='account-0',
                   conversation_id='exact-physical', status=image_status,
                   upstream_unfinished=unfinished_flag)
    _, _, store, admission, text, _ = runtime
    with store.connect() as db:
        assert list(store.unfinished_image_turns(db, {"unrelated"})) == []
        candidates = {"exact-physical"} | {f"unrelated-{i}" for i in range(1200)}
        rows = list(store.unfinished_image_turns(db, candidates))
        assert [entry[2] for entry in rows] == ['third']
        assert not {"content", "data"}.intersection(rows[0][3])
    calls=[]
    text.recovery_reader = lambda original: calls.append(original['request_id'])
    monkeypatch.setattr(admission, '_acquire_original_read', lambda *args, **kwargs: (None, lambda: None))
    admission.recover_one(background=False)
    assert calls == []
    assert '_dependent_original_read' not in receipt(runtime, 'text', 'owner-a', 'old')


@pytest.mark.parametrize("blocker", ["disabled", "image_quota"])
def test_unbound_work_uses_eligible_sibling_account(runtime, blocker):
    _, accounts, _, admission, _, _ = runtime
    if blocker == "disabled":
        accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
        text_submit(runtime, "movable", product="movable")
    else:
        accounts.update_account("fixture-token-0", {
            "limits_progress": [{"feature_name": "image_gen", "remaining": 0}]}, quiet=True)
        image_submit(runtime, "movable", product="movable")
    claimed = admission.claim_next()
    assert claimed and claimed.request_id == "movable"
    assert claimed.receipt()["provider_account_identity"] == "account-1"
    claimed.before_send()
    assert claimed.selected_account()["provider_account_identity"] == "account-1"


def test_invalid_count_is_not_a_capacity_refusal_after_repair(runtime, tmp_path):
    from services.first_turn_allocation import refused_before_send
    from services.pool_admission import AdmissionLost

    clock, accounts, _, admission, _, _ = runtime
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    text_submit(runtime, "original")
    original = admission.claim_next()
    assert original and original.receipt()["provider_account_identity"] == "account-0"
    admission.update_claim(original, _expected_sends="unreadable")
    with pytest.raises(AdmissionLost, match="send count"):
        original.before_send_with_marker()
    update_receipt(runtime, "text", "owner-a", "original", _expected_sends=1)
    clock.now += 2
    repaired = receipt(runtime, "text", "owner-a", "original")
    assert not refused_before_send("owner-a", "original", repaired, clock())
    assert repaired["_execution_timeline"][-1]["reason"] == "invalid_send_count"
    accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
    accounts.update_account("fixture-token-1", {"managed_disabled": False, "status": "正常"}, quiet=True)
    _, _, restored = build(tmp_path, clock)
    assert restored.claim_next() is None
    assert receipt(runtime, "text", "owner-a", "original")["provider_account_identity"] == "account-0"


def _capacity_refused_first_turn(runtime, *, native=False, bound=False):
    from services.pool_admission import PreparedCapacityBusy

    clock, accounts, _, admission, _, _ = runtime
    settings = {"image_account_concurrency": 1, "codex_max_concurrency": 1, "chat_account_concurrency": 2}
    admission.settings = lambda: dict(settings)
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    text_submit(runtime, "working", product="working")
    working = admission.claim_next()
    working.before_send()
    if native:
        from api.ai import ConversationBindingTextRequest
        body = ConversationBindingTextRequest(
            client_request_id="waiting", client_conversation_id="session-waiting", model="fixture-text",
            messages=[{"role": "user", "content": "synthetic"}],
            product_work={"product_ref": "waiting", "step_ref": "waiting"},
            **({"provider_binding_id": "binding-0", "provider_account_identity": "account-0"} if bound else {}))
        payload = body.model_dump(mode="python")
        payload.pop("supersedes_request_id", None)
        runtime[4].submit("owner-a", payload, source=SOURCE_A)
    else:
        text_submit(runtime, "waiting", product="waiting")
    waiting = admission.claim_next()
    assert waiting and waiting.request_id == "waiting"
    assert waiting.receipt()["provider_account_identity"] == "account-0"
    settings["chat_account_concurrency"] = 1
    with pytest.raises(PreparedCapacityBusy):
        waiting.before_send()
    unsent = receipt(runtime, "text", "owner-a", "waiting")
    assert unsent["status"] == "queued" and unsent["upstream_outcome"] == "not_sent"
    assert unsent["_submission_started"] is False
    assert unsent["waiting"]["reasons"] == ["chat_capacity_changed"]
    accounts.update_account("fixture-token-1", {"managed_disabled": False, "status": "正常"}, quiet=True)
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 1
    assert admission.claim_next() is None  # before the original deadline
    clock.now += 2
    return waiting, unsent


@pytest.mark.parametrize("native", [False, True])
def test_prepared_first_turn_can_refill_from_a_free_account_after_restart(runtime, tmp_path, native):
    from services.pool_admission import AdmissionLost

    waiting, original = _capacity_refused_first_turn(runtime, native=native)
    _, _, restored = build(tmp_path, runtime[0])
    restored.settings = runtime[3].settings
    replacement = restored.claim_next()
    assert replacement and replacement.request_id == waiting.request_id
    assert replacement.claim != waiting.claim
    saved = replacement.receipt()
    for key in ("request_message_id", "_input_ref", "_sequence", "_product_work_key", "client_conversation_id"):
        assert saved[key] == original[key]
    assert saved["provider_account_identity"] == "account-1"
    assert saved["provider_binding_id"] == "binding-1"
    with pytest.raises(AdmissionLost):
        waiting.before_send()
    replacement.before_send()
    assert replacement.selected_account()["provider_account_identity"] == "account-1"
    assert restored.claim_next() is None


@pytest.mark.parametrize("constraint", [
    "request", "bound_input", "cursor", "active_session", "other_member", "shared_client_session",
    "send_hold", "late_send", "original_read", "no_failure", "changed_hash", "unreadable_input",
    "continuation", "predecessor", "gallery",
])
def test_prepared_first_turn_never_moves_a_bound_uncertain_or_held_request(runtime, constraint):
    clock, _, store, admission, _, _ = runtime
    _, row = _capacity_refused_first_turn(runtime, native=True, bound=constraint == "bound_input")
    changes = {
        "request": {"_requested_account_identity": "account-0"},
        "continuation": {"_same_session_retry_of": "earlier"},
        "predecessor": {"_previous_request_id": "prior"},
        "gallery": {"_gallery_recognition": {"revision": 1}},
        "cursor": {"conversation_id": "saved", "parent_message_id": "tail"},
        "send_hold": {"_send_hold": True},
        "late_send": {"_submission_started": True, "_send_sequence": 1},
        "original_read": {"recovery_claim_id": "live", "recovery_lease_until": clock.now + 60},
        "no_failure": {"_execution_timeline": row["_execution_timeline"][:-1]},
        "unreadable_input": {"_input_ref": "0" * 32 + ".json"},
    }
    if constraint in changes:
        update_receipt(runtime, "text", "owner-a", "waiting", **changes[constraint])
    elif constraint in ("active_session", "other_member"):
        with store.transaction() as db:
            work = store.runtime(db, row["_product_work_key"])
            if constraint == "active_session":
                work["active_session"] = {"provider_account_identity": "account-0"}
            else:
                work["members"].append(dict(work["members"][0], request_id="prior", step_ref="prior"))
            store.set_runtime(db, work["key"], work)
    elif constraint == "shared_client_session":
        text_submit(runtime, "prior", product="prior", conversation=row["client_conversation_id"])
        finish(runtime, "text", "owner-a", "prior")
    elif constraint == "changed_hash":
        with store.transaction() as db:
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?", ("0" * 64, "owner-a", "waiting"))
    assert admission.claim_next() is None
    after = receipt(runtime, "text", "owner-a", "waiting")
    assert after["provider_account_identity"] == "account-0" and after["provider_binding_id"] == "binding-0"
    assert not after.get("_claim_id")
    assert after["status"] == ("unknown" if constraint == "late_send" else "queued")


def test_preparation_probe_rechecks_holds_without_blocking_another_writer(runtime, tmp_path, monkeypatch):
    from threading import Event

    clock, _, store, admission, _, _ = runtime
    _, original = _capacity_refused_first_turn(runtime, native=True)
    _, other_store, other = build(tmp_path, clock)
    other.settings = admission.settings
    entered, resume = Event(), Event()
    load = store.load_input

    def slow_input(name):
        result = load(name)
        if name == original["_input_ref"]:
            entered.set()
            assert resume.wait(8)
        return result

    monkeypatch.setattr(store, "load_input", slow_input)
    with ThreadPoolExecutor(max_workers=1) as executor:
        paused = executor.submit(admission.claim_next)
        try:
            assert entered.wait(5)
            with other_store.transaction(busy_timeout_secs=0.3) as db:
                row = other_store.read_receipt(db, "text", "owner-a", "waiting")
                row["_send_hold"] = True
                other_store.write_receipt(db, "text", "owner-a", "waiting", row)
            text_submit(runtime, "independent", product="independent")
            claim = other.claim_next()
            assert claim and claim.request_id == "independent"
            claim.before_send()
            finish(runtime, "text", "owner-a", "independent")
        finally:
            resume.set()
        assert paused.result(timeout=5) is None
    held = receipt(runtime, "text", "owner-a", "waiting")
    assert held["_send_hold"] and not held.get("_claim_id")
    assert held["provider_account_identity"] == "account-0"


def test_due_preparation_checks_rotate_past_unreadable_originals(runtime, monkeypatch):
    from services.pool_admission import PreparedCapacityBusy

    clock, accounts, store, admission, _, _ = runtime
    admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1,
                                  "codex_max_concurrency": 1}
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    for index in range(10):
        rid = f"first-{index}"
        text_submit(runtime, rid, product=rid)
        claim = admission.claim_next()
        assert claim.request_id == rid
        with pytest.raises(PreparedCapacityBusy):
            claim.expire_prepared_capacity()
    text_submit(runtime, "busy", product="busy")
    admission.claim_next().before_send()
    accounts.update_account("fixture-token-1", {"managed_disabled": False, "status": "正常"}, quiet=True)
    clock.now += 2
    loads = []
    load = store.load_input

    def incomplete_disk(name):
        if name not in loads:
            loads.append(name)
        if name in loads[:8]:
            raise OSError("private synthetic read failure")
        return load(name)

    monkeypatch.setattr(store, "load_input", incomplete_disk)
    assert admission.claim_next() is None
    assert len(loads) == 8
    available = admission.claim_next()
    assert available and available.receipt()["provider_account_identity"] == "account-1"
    assert len(loads) == 10
    available.before_send()


def test_multiple_released_chat_slots_refill_past_blocked_head(runtime):
    _, _, _, admission, _, _ = runtime
    admission.settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                                   "chat_account_concurrency": 1}
    text_submit(runtime, "blocked", product="blocked")
    update_receipt(runtime, "text", "owner-a", "blocked", _ready_at=runtime[0].now + 100)
    for index in range(6):
        text_submit(runtime, f"ready-{index}", product=f"product-{index}")
    active = [admission.claim_next(), admission.claim_next()]
    assert all(active)
    for claim in active:
        claim.before_send()
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 0
    assert admission.claim_next() is None
    selected = {claim.request_id for claim in active}
    for _ in range(4):
        released = active.pop(0)
        finish(runtime, "text", released.owner, released.request_id)
        assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 1
        claim = admission.claim_next()
        assert claim and claim.request_id not in selected and claim.request_id != "blocked"
        claim.before_send()
        selected.add(claim.request_id)
        active.append(claim)
        assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 0
    assert selected == {f"ready-{index}" for index in range(6)}
    assert receipt(runtime, "text", "owner-a", "blocked")["status"] == "queued"
    for claim in active:
        finish(runtime, "text", claim.owner, claim.request_id)
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 2
    assert admission.claim_next() is None
    runtime[0].now += 100
    assert admission.claim_next().request_id == "blocked"


@pytest.mark.parametrize("state", ["bound_disabled", "unknown"])
def test_bound_or_unknown_original_is_not_moved_while_other_work_proceeds(runtime, state):
    _, accounts, _, admission, _, _ = runtime
    text_submit(runtime, "original", product="original")
    update_receipt(runtime, "text", "owner-a", "original",
                   _requested_account_identity="account-0", provider_account_identity="account-0",
                   provider_binding_id="binding-0")
    if state == "bound_disabled":
        accounts.update_account("fixture-token-0", {"managed_disabled": True}, quiet=True)
    else:
        update_receipt(runtime, "text", "owner-a", "original", status="unknown",
                       upstream_outcome="unknown", upstream_unfinished=True,
                       _submission_started=True, _turn_reserved=True)
    original = receipt(runtime, "text", "owner-a", "original")
    text_submit(runtime, "independent", owner="owner-b", product="independent")
    claim = admission.claim_next()
    assert claim and claim.request_id == "independent"
    assert claim.receipt()["provider_account_identity"] == "account-1"
    claim.before_send()
    after = receipt(runtime, "text", "owner-a", "original")
    assert after["status"] == original["status"]
    assert after["provider_account_identity"] == "account-0"
    assert after["provider_binding_id"] == "binding-0"
    assert after.get("upstream_outcome") == original.get("upstream_outcome")
    assert admission.claim_next() is None


@pytest.mark.parametrize("marker", ["_work_key", "_product_work_key"])
@pytest.mark.parametrize("kind", ["text", "image"])
def test_bound_acceptance_checks_all_owners_without_decoding_unrelated_results(runtime, monkeypatch, marker, kind):
    _, _, store, _, text, _ = runtime
    payload = "unrelated-result-" * 4096
    with store.transaction() as db:
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("other", "old", "hash", json.dumps({
            "status": "succeeded", marker: "history", "conversation_id": "other", "content": payload})))
        store.write_receipt(db, "image", "other", "old", {
            "id": "old", "owner_id": "other", "status": "success", marker: "history",
            "conversation_id": "other", "data": [{"b64_json": payload}]})
    loads = json.loads

    def decode(raw, *args, **kwargs):
        assert payload not in raw
        return loads(raw, *args, **kwargs)

    monkeypatch.setattr("services.task_store.json.loads", decode)
    body = {"client_request_id": "first", "client_conversation_id": "session", "model": "fixture-text",
            "provider_binding_id": "binding-0", "provider_account_identity": "account-0",
            "conversation_id": "shared", "parent_message_id": "parent",
            "messages": [{"role": "user", "content": "synthetic"}]}
    assert text.submit("owner-a", body, source=SOURCE_A)["status"] == "queued"
    other = {"id": "held", "request_id": "held", "owner_id": "other", "status": "succeeded",
             "conversation_id": "shared", "provider_binding_id": "alias",
             "provider_account_identity": "account-0", marker: "held-key"}
    with store.transaction() as db:
        if kind == "text":
            db.execute("INSERT INTO requests VALUES(?,?,?,?)", ("other", "held", "hash", json.dumps(other)))
        else:
            store.write_receipt(db, "image", "other", "held", other)
        store.set_runtime(db, "held-key", {"owner": "other", "kind": kind})
    error = "PRODUCT_WORK_REQUIRED" if marker == "_product_work_key" else "WORK_OWNER_CONFLICT"
    with pytest.raises(WorkLifecycleError, match=error):
        text.submit("owner-a", dict(body, client_request_id="blocked"), source=SOURCE_A)
    assert receipt(runtime, "text", "owner-a", "blocked") is None


@pytest.mark.parametrize("end", ["next", "disconnect", "timeout", "pause", "close"])
def test_subscribed_result_keeps_one_product_turn_until_continuation_or_release(runtime, end, monkeypatch):
    from contextlib import ExitStack
    import services.task_store as store_module
    clock, _, store, admission, _, _ = runtime
    tick = [1000.]
    monkeypatch.setattr(store_module, "handoff_time", lambda: tick[0], raising=False)
    admission.settings = lambda: {"chat_account_concurrency": 1, "image_account_concurrency": 1}
    # Two genuine accounts, three products. A's saved reply must prevent C
    # taking its place while the executor is deriving A's next step.
    with ExitStack() as stack:
        stack.enter_context(store.product_changes("owner-a", SOURCE_A, lambda keys: None))
        text_submit(runtime, "first", product="a")
        first = admission.claim_next()
        first.before_send()
        account = receipt(runtime, "text", "owner-a", "first")["provider_account_identity"]
        text_submit(runtime, "second", product="b")
        second = admission.claim_next()
        second.before_send()
        text_submit(runtime, "third", product="c")
        update_receipt(runtime, "text", "owner-a", "first", content="ready")
        finish(runtime, "text", "owner-a", "first")
        assert admission.claim_next() is None
        if end == "next":
            text_submit(runtime, "next", product="a", step="copy")
        elif end == "disconnect":
            stack.close()
        elif end == "timeout":
            tick[0] += 60
            # Writing a receipt again must not extend its reservation.
            update_receipt(runtime, "text", "owner-a", "first", content="ready")
        else:
            original = receipt(runtime, "text", "owner-a", "first")
            with store.transaction() as db:
                parent_row = store.runtime(db, original["_product_work_key"])
                if end == "pause":
                    parent_row["admission_control"].update(state="paused", slot_held=False)
                else:
                    parent_row.update(state="closed", slot_held=False)
                store.set_runtime(db, parent_row["key"], parent_row)
        chosen = admission.claim_next()
        assert chosen is not None and chosen.request_id == ("next" if end == "next" else "third")
        assert chosen.receipt()["provider_account_identity"] == account


def test_resume_redelivers_a_reply_saved_during_pause_only_on_transition(runtime):
    text_submit(runtime, "delayed", product="paused-product")
    request = runtime[3].claim_next()
    assert request.request_id == "delayed"
    service = ProductWorkService(runtime[4], runtime[5], clock=runtime[0])
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    service.admission_control(identity, "paused-product", True, 0)
    finish(runtime, "text", "owner-a", "delayed")
    events = []
    with runtime[2].product_changes("owner-a", SOURCE_A, events.append):
        service.admission_control(identity, "paused-product", False, 1)
        service.admission_control(identity, "paused-product", False, 2)
    assert events == [frozenset({("text", "delayed")})]


def test_new_text_admission_notifies_the_live_subscription_while_still_queued(runtime):
    _, _, store, _, _, _ = runtime
    seen = []
    with store.product_changes("owner-a", SOURCE_A, seen.append):
        text_submit(runtime, "queued-first-turn")
        assert receipt(runtime, "text", "owner-a", "queued-first-turn")["status"] == "queued"
        assert seen == [{("text", "queued-first-turn")}]
        text_submit(runtime, "queued-first-turn")
        assert not store._local_order.turn_handoffs
    assert all(part == {("text", "queued-first-turn")} for part in seen)

def _interrupted_open(rt, **changes):
    clock, _, _, admission, _, _ = rt
    text_submit(rt, "unopened", step="direct-listing.procurement.source-facts:job:source-facts")
    prior = admission.claim_next()
    assert prior and prior.request_id == "unopened" and prior.receipt()["_submission_started"] is False
    # A local exception while preparing the conversation used to convert
    # an unissued claim into a reader looking forever for a non-existent reply.
    values = dict(status="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                  original_failure_phase="stream_open", original_exception_category="other",
                  finished_at=clock.now, upstream_unfinished=False, recovery_attempt=363,
                  recovery_error_code="RECOVERY_READ_FAILED", recovery_next_at=clock.now + 900,
                  recovery_phase="conversation_list", recovery_requires_new_conversation=True,
                  recovery_no_result_reads=1, _recovery_conversation_scan={"next_index": 18})
    update_receipt(rt, "text", "owner-a", "unopened", **{**values, **changes})
    return prior


@pytest.mark.parametrize("phase", ["stream_open", "runner"])
def test_unopened_listing_claim_reuses_the_original_once_without_waiting_for_an_answer(runtime, phase):
    from services.request_context import AdmissionLost
    clock, _, store, admission, _, _ = runtime
    old = _interrupted_open(runtime, original_failure_phase=phase)
    before = old.receipt()
    assert admission.claim_next() is None
    clock.now += admission.CLAIM_SECONDS + 1
    _, _, restarted = build(store.path.parent, clock)
    first = restarted.claim_next()
    if not first:  # A cold catalog can fill on the next ordinary scheduler pass.
        first = restarted.claim_next()
    assert first and first.request_id == old.request_id and first.claim != old.claim
    after = first.receipt()
    for key in ("_input_ref", "_product_work_key", "_product_work", "request_message_id",
                "client_conversation_id", "provider_binding_id", "provider_account_identity"):
        assert after[key] == before[key]
    assert not after.get("error_code") and not after.get("finished_at")
    assert not after.get("recovery_next_at") and not after.get("_recovery_conversation_scan")
    assert not after.get("recovery_requires_new_conversation")
    assert not after.get("recovery_attempt") and not after.get("recovery_no_result_reads")
    with pytest.raises(AdmissionLost):
        old.before_send()
    first.before_send()
    clock.now += admission.CLAIM_SECONDS + 1
    assert restarted.claim_next() is None
    saved = receipt(runtime, "text", "owner-a", old.request_id)
    assert saved["_submission_started"] is True
    assert [e["stage"] for e in saved["_execution_timeline"]].count("send_guard_passed") == 1


@pytest.mark.parametrize("conflict", [
    {"_submission_started": True}, {"_submission_started": None}, {"_last_sent_sequence": 0},
    {"_upstream_call_count": 1}, {"content": "late"}, {"_execution_timeline": []},
    {"_execution_timeline": [{"stage": "execution_claimed"}, {"stage": "first_output"}]},
    {"_recovery_paused": True}, {"_recovery_suppressed": True}, {"_paused": True},
    {"original_failure_phase": "cursor_read"}, {"recovery_claim_id": "active", "recovery_lease_until": 2e10},
    {"upstream_outcome": "unknown"}, {"_send_hold": True}, {"upstream_unfinished": True},
    {"_operation": "image"}, {"_turn_reserved": True}, {"original_exception_category": "http"},
    {"original_http_status": 409}, {"original_upstream_response_ids": ["real"]},
    {"_recovery_conversation_scan": {"matches": [{"conversation_id": "read-this"}]}},
    {"_execution_timeline": [{"stage": "execution_claimed"}, {"stage": "send_call_started"}]},
])
def test_unopened_listing_claim_does_not_restart_a_submitted_paused_or_reading_original(runtime, conflict):
    clock, _, _, admission, _, _ = runtime
    original = _interrupted_open(runtime, **conflict)
    clock.now += admission.CLAIM_SECONDS + 1
    assert admission.claim_next() is None
    assert receipt(runtime, "text", "owner-a", original.request_id)["status"] == "unknown"


def test_unopened_listing_claim_recovers_the_last_original_after_empty_reads(runtime):
    clock, _, store, admission, _, _ = runtime
    old = _interrupted_open(runtime, conversation_id="physical-chat", _executing=False,
                            recovery_reason="REQUEST_MESSAGE_NOT_FOUND", recovery_no_result_reads=3)
    clock.now += TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS + 1
    with store.transaction() as db:
        original = store.read_receipt(db, "text", "owner-a", old.request_id)
        assert TextTaskService._end_execution_wait(original, clock.now)
        assert TextTaskService._end_no_final_recovery(original, clock.now)
        store.write_receipt(db, "text", "owner-a", old.request_id, original)
    claim = admission.claim_next() or admission.claim_next()
    assert claim and claim.request_id == old.request_id
    assert claim.receipt()["_input_ref"] == original["_input_ref"]
    claim.before_send()
    assert claim.receipt()["_submission_started"] is True


def test_unopened_listing_claim_obeys_the_original_product_pause(runtime):
    clock, _, _, admission, text, image = runtime
    original = _interrupted_open(runtime)
    service = ProductWorkService(text, image, clock=clock)
    identity = {"id": "owner-a", "role": "admin", "_trusted_source": SOURCE_A}
    service.admission_control(identity, "product-a", True, 0)
    clock.now += admission.CLAIM_SECONDS + 1
    assert admission.claim_next() is None
    held = receipt(runtime, "text", "owner-a", original.request_id)
    assert held["status"] == "unknown" and held["_submission_started"] is False
    service.admission_control(identity, "product-a", False, 1)
    accepted = admission.claim_next()
    if accepted is None:
        after = receipt(runtime, "text", "owner-a", original.request_id)
        assert after["status"] == "queued"
        assert after["waiting"]["admission_diagnostics"]["account_eligibility"][0]["failed_checks"] == ["catalog_unavailable"]
        accepted = admission.claim_next()
    assert accepted and accepted.request_id == original.request_id


@pytest.mark.parametrize("send_started", [False, True])
def test_open_error_during_normal_execution_reports_the_actual_send_state(runtime, send_started):
    from services.conversation_binding_service import ConversationBindingError
    from services.request_context import current_request

    clock, _, _, admission, text, _ = runtime
    text_submit(runtime, "open-now", step="direct-listing.procurement.source-facts:job:source-facts")
    sends = []

    def interrupt(body, on_cursor):
        if send_started:
            current_request.get().before_send()
            sends.append(body["client_request_id"])
        raise ConversationBindingError("interrupted", code="CONVERSATION_OUTCOME_UNKNOWN",
                                       original_failure_phase="stream_open", original_exception_category="other")

    def answer(body, on_cursor):
        current_request.get().before_send()
        sends.append(body["client_request_id"])
        return {"content": "original answer"}

    text.runner = interrupt
    admission.register("text", lambda ctx, body: text._run(ctx.owner, ctx.request_id, body))
    admission.execute(admission.claim_next())
    original = receipt(runtime, "text", "owner-a", "open-now")
    if send_started:
        assert original["_submission_started"] and original["status"] == "unknown"
        clock.now += admission.CLAIM_SECONDS + 1
        assert admission.claim_next() is None and sends == ["open-now"]
        return
    assert original["status"] == "queued" and not original["_submission_started"]
    assert not original.get("error_code") and not original.get("finished_at")
    assert original["upstream_outcome"] == "not_sent"
    assert any(t["stage"] == "pre_submit_failure" for t in original["_execution_timeline"])
    text.runner = answer
    clock.now += 2
    retry = admission.claim_next()
    assert retry and retry.request_id == "open-now"
    admission.execute(retry)
    saved = receipt(runtime, "text", "owner-a", "open-now")
    assert saved["status"] == "succeeded" and saved["content"] == "original answer"
    assert sends == ["open-now"] and admission.claim_next() is None


def _read_only_listing_turn(rt, *, reason, phase="cursor_read", reserved=False, bound=True):
    clock, accounts, _, admission, _, _ = rt
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    text_submit(rt, "previous", product="older", conversation="old-thread")
    original = admission.claim_next()
    original.before_send()
    update_receipt(rt, "text", "owner-a", "previous", status="unknown", _executing=False,
                   upstream_unfinished=False, error_code="CONVERSATION_OUTCOME_UNKNOWN",
                   finished_at=clock.now, _turn_reserved=reserved, original_failure_phase=phase,
                   conversation_id="original-thread" if bound else None, recovery_attempt=7,
                   recovery_reason=reason, recovery_error_code="CONVERSATION_BINDING_MISMATCH" if bound else "RECOVERY_READ_FAILED",
                   recovery_phase="conversation_detail" if bound else "conversation_list",
                   recovery_next_at=clock.now+1800)
    original.record_outcome()
    text_submit(rt, "independent", product="another")
    return original


@pytest.mark.parametrize("reason,phase,reserved,bound", [
    (None, "stream_open", False, False),
    ("REQUEST_CONVERSATION_SCAN_INCOMPLETE", "stream_open", True, False),
    ("REQUEST_PARENT_MISMATCH", "cursor_read", True, True),
    ("REQUEST_BRANCH_AMBIGUOUS", "cursor_read", False, True),
])
def test_listing_lookup_after_sender_exit_leaves_room_without_replaying(runtime, reason, phase, reserved, bound):
    clock, _, store, admission, _, _ = runtime
    old = _read_only_listing_turn(runtime, reason=reason, phase=phase, reserved=reserved, bound=bound)
    # The original still occupies its conversation and a recent generation keeps its place.
    clock.now += TextTaskService.UNRECOVERABLE_MIN_AGE_SECONDS - 1
    assert admission.claim_next() is None
    before = old.receipt()
    clock.now += 2
    _, _, after_restart = build(store.path.parent, clock)
    next_turn = after_restart.claim_next()
    assert next_turn and next_turn.request_id == "independent"
    next_turn.before_send()
    assert after_restart.claim_next() is None
    after = old.receipt()
    assert after == before
    assert after["status"] == "unknown" and after["recovery_next_at"] > clock.now
    assert after_restart.resource_snapshot()["chat_turn"]["slots_free"] == 0


@pytest.mark.parametrize("conflict", [
    {"_executing": True}, {"_claim_until": 99999}, {"upstream_unfinished": True},
    {"_claim_until": "broken"}, {"_execution_timeline": []}, {"_submission_started": False},
    {"recovery_attempt": 0}, {"recovery_attempt": -1}, {"recovery_attempt": "bad"}, {"recovery_attempt": True},
    {"_recovery_suppressed": True}, {"_operation": "image"},
    {"recovery_reason": "REQUEST_RESULT_INCOMPLETE"}, {"_source": "internal:content"},
])
def test_listing_lookup_does_not_infer_sender_exit_from_age(runtime, conflict):
    clock, _, _, admission, _, _ = runtime
    old = _read_only_listing_turn(runtime, reason="REQUEST_BRANCH_AMBIGUOUS")
    update_receipt(runtime, "text", "owner-a", old.request_id, **conflict)
    clock.now += 86400
    claim = admission.claim_next()
    if conflict.get("_recovery_suppressed"):
        # Existing suppression already releases capacity. It must not wake the old request.
        assert claim and claim.request_id == "independent"
    else:
        assert claim is None
    assert old.receipt()["status"] == "unknown"


def test_old_read_keeps_the_same_conversation_in_order_and_can_finish_late(runtime):
    clock, _, _, admission, _, _ = runtime
    old = _read_only_listing_turn(runtime, reason="REQUEST_PARENT_MISMATCH", reserved=True)
    clock.now += 3600
    update_receipt(runtime, "text", "owner-a", "independent", _ready_at=clock.now + 60)
    text_submit(runtime, "same-physical", product="third")
    original = old.receipt()
    update_receipt(runtime, "text", "owner-a", "same-physical",
                   provider_binding_id=original["provider_binding_id"],
                   provider_account_identity=original["provider_account_identity"],
                   conversation_id=original["conversation_id"])
    update_receipt(runtime, "text", "owner-a", old.request_id, recovery_claim_id="read-original",
                   recovery_claimed_at=clock.now, recovery_lease_until=clock.now + 30)
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 1
    assert admission.claim_next() is None
    assert receipt(runtime, "text", "owner-a", "same-physical")["status"] == "queued"
    assert old.receipt()["recovery_claim_id"] == "read-original"
    update_receipt(runtime, "text", "owner-a", old.request_id,
                   status="succeeded", content="late response", _turn_reserved=False,
                   recovery_claim_id=None, recovery_claimed_at=None, recovery_lease_until=None,
                   _upstream_terminal=True, upstream_outcome="completed")
    assert old.receipt()["content"] == "late response"
    assert admission.resource_snapshot()["chat_turn"]["slots_free"] == 1


@pytest.mark.parametrize("case", ["paused", "still_sending", "no_exact_read", "prior_read", "resumed", "reading"])
def test_expired_listing_sender_with_a_paused_exact_lookup_never_resumes_or_blocks_other_products(runtime, case):
    clock, accounts, store, admission, _, _ = runtime
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    text_submit(runtime, "old-copy", product="previous-product", step="direct-listing.content.copy:old-copy")
    old = admission.claim_next()
    old.before_send()
    clock.now += 86400
    # Historical interrupted senders have no finish event and can retain both flags.
    # Their later exact read released local capacity before the operator paused further reads.
    update_receipt(runtime, "text", "owner-a", old.request_id,
                   status="unknown", upstream_outcome="unknown", error_code="CONVERSATION_OUTCOME_UNKNOWN",
                   conversation_id="original-conversation", request_message_id="original-message",
                   _claim_until=clock.now + 10 if case == "still_sending" else clock.now - 7200,
                   _turn_reserved=True, _executing=True, recovery_attempt=21,
                   _recovery_paused=case != "resumed", _recovery_control_updated_at=clock.now - 1800,
                   recovery_phase="read_text_result", recovery_reason="REQUEST_RESULT_INCOMPLETE",
                   _result_read_capacity_released_at=None if case == "no_exact_read" else clock.now - (
                       9000 if case == "prior_read" else 3600),
                   recovery_claim_id="reader" if case == "reading" else None,
                   recovery_lease_until=clock.now + 30 if case == "reading" else None)
    text_submit(runtime, "fresh", product="other-product")
    before = old.receipt()
    _, _, restarted = build(store.path.parent, clock)
    assert restarted.resource_snapshot()["chat_turn"]["slots_free"] == int(case == "paused")
    claimed = restarted.claim_next()
    if case == "paused":
        assert claimed and claimed.request_id == "fresh"
        claimed.before_send()
    else:
        assert claimed is None
    assert old.receipt() == before
