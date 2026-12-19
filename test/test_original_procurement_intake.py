"""A lost local write acknowledgement must never fork an upstream turn."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.ai as api
from test.test_product_work_admission import runtime, receipt as read, update_receipt, finish, parent

OWNER = "listing-owner"
SOURCE = "internal:listing"
ORIGINAL = "66c0861b-a5c9-4618-bdef-5b3e6a7c6482"
PRIOR = "fbe86bfe-42c0-4c53-b850-14e59d678a36"
JOB = "a535ac52-520c-4d56-9372-683051d5c590"
PRODUCT = "product-work-v1:" + "3" * 64
FIELD = "direct-listing.procurement.source-facts:" + JOB + ":"
FAIR = {"organization_id": "org", "subject_id": "person", "root_workflow_id": "batch"}
CURSOR = dict(provider_binding_id="binding-0", provider_account_identity="account-0",
              conversation_id="chat", parent_message_id="last-reply")


@pytest.fixture(autouse=True)
def isolated_tickets(tmp_path, monkeypatch):
    import tempfile
    folder = tmp_path.parent / (tmp_path.name+"-runtime")
    folder.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield
    for ticket in folder.glob("original-procurement-*"):
        ticket.unlink()
    folder.rmdir()


def make_turn(request_id=ORIGINAL, item="source-facts", ref=PRODUCT):
    return dict(client_request_id=request_id, client_conversation_id="direct-listing-product:" + ref,
                product_work=dict(product_ref=ref, step_ref=FIELD + item, fairness=dict(FAIR)),
                model="fixture-text", thinking_effort="standard",
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "frozen question"},
                    {"type": "text", "text": "source:1"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
                ]}])


def original(runtime, previous=False):
    clock, _, _, _, service, _ = runtime
    turn = make_turn()
    if previous:
        service.submit(OWNER, make_turn(PRIOR, "source-facts-batch:1"), source=SOURCE)
        finish(runtime, "text", OWNER, PRIOR)
        update_receipt(runtime, "text", OWNER, PRIOR, content="first answer", _submission_started=True, **CURSOR)
        with runtime[2].transaction() as db:
            key = runtime[2].read_receipt(db, "text", OWNER, PRIOR)["_product_work_key"]
            active = runtime[2].runtime(db, key)
            active.update(state="active")
            runtime[2].set_runtime(db, key, active)
        turn.update(CURSOR)
    # The real ledger has accepted a later job in this organization. A
    # freshly created or restored older database cannot supply this proof.
    clock.now += 10
    marker = make_turn("later", ref="product-work-v1:" + "a"*64)
    marker["product_work"]["step_ref"] = "other"
    service.submit(OWNER, marker, source=SOURCE)
    return {"prepared_at_ms": int((clock.now - 5) * 1000), "previous_request_id": PRIOR if previous else None, "turn": turn}


@pytest.fixture
def http(runtime, monkeypatch):
    monkeypatch.setattr(api, "require_identity", lambda token, **_: {"id": OWNER, "role": "admin"})
    monkeypatch.setattr(api, "trusted_source", lambda *_: SOURCE)
    monkeypatch.setattr(api, "is_external", lambda _: False)
    monkeypatch.setattr(api, "require_chat_text_policy", Mock())
    monkeypatch.setattr(api, "text_task_service", runtime[4])
    from services.config import config
    monkeypatch.setattr(type(config), "ai_review", property(lambda _: {"enabled": False}))
    app = FastAPI()
    app.include_router(api.create_router())
    with TestClient(app) as client:
        path = f"/api/conversation-bindings/text-requests/{ORIGINAL}"
        headers = {"authorization": "internal"}

        def invoke(body):
            return client.post(path + "/admit-original", json=body, headers=headers)

        invoke.get = lambda: client.get(path + "/original-intake", headers=headers)
        yield invoke


def approve_fixture(rt, body):
    # This test stands in for the explicit, non-HTTP historical disposition.
    # It must never be inferred by the ordinary receipt GET or submission.
    from services.original_procurement import _input_identity, arm_scope, request_proposal, review_scope
    store = rt[2]
    with store.transaction() as db:
        item = request_proposal(_input_identity(body["turn"]), body["previous_request_id"], body["prepared_at_ms"])
        scope = review_scope(store, db, OWNER, item, "later")
        arm_scope(store, db, scope)


@pytest.mark.parametrize("always", [False, True])
def test_recheck_only_if_an_unrelated_acceptance_invalidated_the_snapshot(runtime, http, monkeypatch, always):
    body = original(runtime)
    approve_fixture(runtime, body)
    service = runtime[4]
    submit = service._submit_prepared
    attempts = []

    def race(*args, **kwargs):
        if kwargs.get("_original_procurement") is not None:
            attempts.append(1)
            if len(attempts) == 1 or always:
                stamp = str(len(attempts))
                other = make_turn("other-" + stamp, ref="product-work-v1:" + stamp * 64)
                other["product_work"]["step_ref"] = "other:" + stamp
                service.submit(OWNER, other, source=SOURCE)
        return submit(*args, **kwargs)

    monkeypatch.setattr(service, "_submit_prepared", race)
    response = http(body)
    assert len(attempts) == (3 if always else 2)
    assert response.status_code == (409 if always else 200)
    assert bool(read(runtime, "text", OWNER, ORIGINAL)) is (not always)


def test_newer_unrelated_job_cannot_authorize_a_missing_original(runtime, http, monkeypatch):
    body = original(runtime)
    wake = Mock()
    monkeypatch.setattr(runtime[3], "wake", wake)
    # Simulate an older copy coming back into service with newer work.
    for timestamp in (1, body["prepared_at_ms"]):
        assert http({**body, "prepared_at_ms": timestamp}).status_code == 409
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    wake.assert_not_called()


@pytest.mark.parametrize("previous", [False, True])
def test_one_durable_original_even_for_two_lost_or_concurrent_replies(runtime, http, previous, monkeypatch):
    body = original(runtime, previous)
    approve_fixture(runtime, body)
    admission = runtime[3]
    wake = Mock()
    monkeypatch.setattr(admission, "wake", wake)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(http, [body, body]))
    assert sorted(r.status_code for r in results) == [200, 200], [r.text for r in results]
    assert all(r.json()["request_id"] == ORIGINAL for r in results)
    row = read(runtime, "text", OWNER, ORIGINAL)
    assert row["status"] == "queued" and row["_submission_started"] is False
    assert row["_source"] == SOURCE and row["_product_work"] == body["turn"]["product_work"]
    assert [x["request_id"] for x in parent(runtime, row)["members"]] == ([PRIOR] if previous else []) + [ORIGINAL]
    assert wake.call_count == 1
    # Same application envelope, same canonical identity, no second wake.
    request = api.ConversationBindingTextRequest(**body["turn"]).model_dump()
    request.pop("supersedes_request_id", None)
    assert runtime[4].submit(OWNER, request, source=SOURCE)["request_id"] == ORIGINAL
    assert wake.call_count == 1
    assert read(runtime, "text", OWNER, ORIGINAL) == row
    body["turn"]["messages"][0]["content"][0]["text"] = "changed question"
    assert http(body).status_code == 409
    assert wake.call_count == 1


@pytest.mark.parametrize("case", [
    "blank-ledger", "older-ledger", "other-owner", "other-source", "other-role", "request-id",
    "step", "fairness", "cursor", "no-cursor", "foreign-parent", "pause", "finished", "next",
    "missing-receipt", "orphan", "occupied", "reused-client", "same-step", "lost-parent",
    "later-batch", "missing-previous", "extra-directive", "untrusted-route", "empty-message",
    "receipt-roll-back", "input-roll-back", "changed-prompt", "changed-image", "active-other", "image-model",
])
def test_inconclusive_ledger_or_mutated_scope_never_enqueues(runtime, http, case, monkeypatch):
    _, _, store, admission, service, _ = runtime
    previous = case in {"fairness", "cursor", "no-cursor", "foreign-parent", "pause", "finished",
                        "next", "missing-receipt", "missing-previous", "lost-parent", "later-batch"}
    if case == "blank-ledger":
        body = dict(prepared_at_ms=990000, previous_request_id=None, turn=make_turn())
    else:
        body = original(runtime, previous)
        approve_fixture(runtime, body)
    turn = body["turn"]
    if case == "receipt-roll-back":
        with store.transaction() as db:
            store.set_runtime(db, "acceptance_sequence", 0)
    if case == "input-roll-back":
        update_receipt(runtime, "text", OWNER, "later", _input_ref="different")
    if case == "changed-prompt":
        turn["messages"][0]["content"][0]["text"] = "modified"
    if case == "changed-image":
        turn["messages"][0]["content"][2]["image_url"]["url"] += "YWJj"
    if case == "active-other":
        service.submit("another", make_turn(PRIOR), source=SOURCE)
    if case == "older-ledger":
        body["prepared_at_ms"] = 1_011_000
    if case == "other-owner":
        service.submit("other", make_turn(ORIGINAL, ref="product-work-v1:" + "b"*64), source=SOURCE)
    if case == "other-source":
        monkeypatch.setattr(api, "trusted_source", lambda *_: "internal:content")
    if case == "other-role":
        monkeypatch.setattr(api, "require_identity", lambda *_, **__: {"id": OWNER, "role": "user"})
    if case == "request-id":
        turn["client_request_id"] = PRIOR
    if case == "step":
        turn["product_work"]["step_ref"] = "direct-listing.content.copy"
    if case == "fairness":
        turn["product_work"]["fairness"]["subject_id"] = "someone-else"
    if case == "cursor":
        turn["parent_message_id"] = "different"
    if case == "no-cursor":
        turn.pop("conversation_id")
    if case == "foreign-parent":
        body["previous_request_id"] = JOB
    if case == "next":
        update_receipt(runtime, "text", OWNER, PRIOR, status="running")
    if case == "missing-previous":
        body["previous_request_id"] = None
    if case == "later-batch":
        turn["product_work"]["step_ref"] = FIELD + "source-facts-batch:4"
    if case in {"pause", "finished", "lost-parent", "missing-receipt"}:
        p = parent(runtime, read(runtime, "text", OWNER, PRIOR))
        if case == "pause":
            p["admission_control"] = dict(state="paused", version=1, slot_held=False)
        elif case == "finished":
            p["state"] = "completed"
        with store.transaction() as db:
            if case == "lost-parent":
                db.execute("DELETE FROM task_runtime WHERE name=?", (p["key"],))
            elif case == "missing-receipt":
                db.execute("DELETE FROM requests WHERE owner=? AND id=?", (OWNER, PRIOR))
            else:
                store.set_runtime(db, p["key"], p)
    if case == "occupied":
        service.submit(OWNER, make_turn(PRIOR), source=SOURCE)
    if case == "orphan":
        service.submit(OWNER, make_turn(PRIOR), source=SOURCE)
        with store.transaction() as db:
            db.execute("DELETE FROM requests WHERE id=?", (PRIOR,))
    if case == "reused-client":
        other = make_turn(PRIOR)
        other.pop("product_work")
        service.submit(OWNER, other, source=SOURCE)
    if case == "same-step":
        service.submit(OWNER, make_turn(PRIOR, ref="product-work-v1:" + "c"*64), source=SOURCE)
    if case == "image-model":
        turn["image_model"] = "unexpected"
    if case == "extra-directive":
        turn["supersedes_request_id"] = PRIOR
    if case == "untrusted-route":
        monkeypatch.setattr(api, "is_external", lambda *_: True)
    if case == "empty-message":
        turn["messages"] = [{"role": "user", "content": []}]
    monkeypatch.setattr(admission, "wake", Mock())
    assert http(body).status_code in (404, 409, 422)
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    admission.wake.assert_not_called()

def reviewed_selection(runtime, *, previous=False):
    from services.original_procurement import _input_identity, request_proposal
    from scripts.review_original_procurement import review_intake
    _, _, store, _, service, _ = runtime
    first = make_turn("earlier", ref="product-work-v1:"+"b"*64)
    first["product_work"]["step_ref"] = "earlier:1"
    service.submit(OWNER, first, source=SOURCE)
    body = original(runtime, previous)
    item = request_proposal(_input_identity(body["turn"]), body["previous_request_id"], body["prepared_at_ms"])
    request = {"owner": OWNER, "candidates": [item]}
    checked = review_intake(store.path, request)
    assert checked["count"] == 1 and checked["state"] == "inspected"
    assert not service.read_original_procurement(OWNER, ORIGINAL)
    return body, {**request, "review": checked["review"]}


@pytest.mark.parametrize("previous", [False, True])
def test_operator_review_and_explicit_wake_remain_separate(runtime, http, monkeypatch, previous):
    from scripts.review_original_procurement import review_intake
    body, selection = reviewed_selection(runtime, previous=previous)
    _, _, store, admission, service, _ = runtime
    wake = Mock()
    monkeypatch.setattr(admission, "wake", wake)
    assert http.get().status_code == 404
    assert http(body).status_code == 409
    assert review_intake(store.path, selection, apply=True) == {"state": "reviewed", "reviewed": selection["candidates"]}
    ready = http.get()
    assert ready.status_code == 200 and ready.headers.get("cache-control") == "private, no-store"
    assert ready.json() == {"request_id": ORIGINAL, "prepared_at_ms": body["prepared_at_ms"],
                            "previous_id": body["previous_request_id"], "state": "reviewed"}
    assert not service.read_original_procurement("wrong-owner", ORIGINAL)
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    wake.assert_not_called()
    assert http(body).status_code == 200
    assert wake.call_count == 1
    assert http.get().status_code == 404
    assert read(runtime, "text", OWNER, ORIGINAL)["status"] == "queued"


@pytest.mark.parametrize("fault", [
    "missing-review", "changed-selection", "foreign-owner", "duplicate", "changed-anchor",
    "gap", "wrong-order", "partial-export", "missing-file", "unlinked-input", "prior-orphan",
    "orphan-alias", "missing-path", "duplicate-submission",
])
def test_operator_refuses_to_grant_incomplete_or_conflicting_originals(runtime, fault):
    from scripts.review_original_procurement import review_intake
    from services.work_lifecycle import WorkLifecycleError
    from services.original_procurement import _scope_key
    import os
    _, _, store, _, service, _ = runtime
    body, selection = reviewed_selection(runtime)
    path = store.path
    if fault == "missing-review":
        selection.pop("review")
    if fault == "changed-selection":
        selection["candidates"][0]["input"] = "0"*64
    if fault == "foreign-owner":
        selection["owner"] = "owner-without-permission"
    if fault == "duplicate":
        selection["candidates"] *= 2
    if fault == "changed-anchor":
        update_receipt(runtime, "text", OWNER, "later", _input_ref=store.save_input(make_turn("replacement")))
    if fault == "gap":
        with store.transaction() as db:
            store.next_sequence(db)
    if fault == "wrong-order":
        update_receipt(runtime, "text", OWNER, "later", _sequence=1)
    if fault == "partial-export":
        with store.transaction() as db:
            db.execute("DELETE FROM requests WHERE owner=? AND id='earlier'", (OWNER,))
    if fault == "missing-file":
        (store.input_dir / read(runtime, "text", OWNER, "earlier")["_input_ref"]).unlink()
    if fault in {"unlinked-input", "prior-orphan", "orphan-alias"}:
        turn = body["turn"]
        if fault == "orphan-alias":
            turn["client_request_id"] = "different-request"
        orphan = store.input_dir / store.save_input(turn)
        if fault != "unlinked-input":
            os.utime(orphan, (900, 900))
    if fault == "missing-path":
        path = path.with_name("nonexistent.sqlite")
    if fault == "duplicate-submission":
        service.submit(OWNER, body["turn"], source=SOURCE)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review_intake(path, selection, apply=True)
    with store.connect() as db:
        assert store.runtime(db, _scope_key(ORIGINAL)) is None
    if fault == "missing-path":
        assert not path.exists()

@pytest.mark.parametrize("restore", ["sqlite", "sqlite-and-inputs"])
def test_restored_review_cannot_admit_a_second_upstream_execution(runtime, monkeypatch, http, tmp_path, restore):
    from scripts.review_original_procurement import review_intake
    import sqlite3
    from contextlib import closing
    import shutil
    body, selection = reviewed_selection(runtime)
    store = runtime[2]
    review_intake(store.path, selection, apply=True)
    snapshot = tmp_path / "pre.sqlite3"
    with store.connect() as live, closing(sqlite3.connect(snapshot)) as backup:
        live.backup(backup)
    shutil.copytree(store.input_dir, tmp_path / "original-inputs")
    wake = Mock()
    monkeypatch.setattr(runtime[3], "wake", wake)
    assert http(body).status_code == 200
    update_receipt(runtime, "text", OWNER, ORIGINAL, _submission_started=True, status="running")
    assert wake.call_count == 1
    with closing(sqlite3.connect(snapshot)) as backup, store.connect() as live:
        backup.backup(live)
    if restore == "sqlite-and-inputs":
        shutil.rmtree(store.input_dir)
        shutil.copytree(tmp_path / "original-inputs", store.input_dir)
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    assert http.get().status_code == 404
    assert http(body).status_code == 409
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    assert wake.call_count == 1

def put_legacy_image(runtime, created, **fields):
    store = runtime[2]
    receipt = {"owner_id": OWNER, "id": "old-photo", "created_at": created,
               "status": "success", **fields}
    with store.transaction() as db:
        store.write_receipt(db, "image", OWNER, "old-photo", receipt)


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("stamp", ["2026-09-21 02:19:49", "2026-09-21T02:19:49"])
def test_pre_sequence_image_is_old_in_every_timezone_and_does_not_block_intake(runtime, http, previous, stamp):
    from scripts.review_original_procurement import review_intake
    runtime[0].now = 1_797_638_400.0  # 2026-12-19 UTC
    put_legacy_image(runtime, stamp)
    snapshot = read(runtime, "image", OWNER, "old-photo")
    _, selection = reviewed_selection(runtime, previous=previous)
    assert http.get().status_code == 404
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    result = review_intake(runtime[2].path, selection, apply=True)
    assert result == {"state": "reviewed", "reviewed": selection["candidates"]}
    assert read(runtime, "image", OWNER, "old-photo") == snapshot
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    assert http.get().status_code == 200


@pytest.mark.parametrize(("stamp", "more"), [
    ("2026-12-19 00:00:10", {}), ("2026-12-18 23:59:58", {}),
    ("2026-12-18 00:00:04", {}), ("2026-09-21", {}), ("2026-09-31 00:00:00", {}),
    ("2026-09-21 00:00:00 trailing", {}), ("2026-09-21 00:00:00", {"_sequence": "broken"}),
    ("2026-09-21 00:00:00", {"_previous_request_id": ORIGINAL}),
    ("2026-09-21 00:00:00", {"_product_work": {"step_ref": FIELD + "source-facts"}}),
    (None, {}), (False, {}), (-1, {}),
])
def test_pre_sequence_image_is_not_evidence_when_time_or_identity_is_uncertain(runtime, stamp, more):
    from scripts.review_original_procurement import review_intake
    from services.work_lifecycle import WorkLifecycleError
    runtime[0].now = 1_797_638_400.0
    _, selection = reviewed_selection(runtime)
    put_legacy_image(runtime, stamp, **more)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review_intake(runtime[2].path, selection, apply=True)
    assert not runtime[4].read_original_procurement(OWNER, ORIGINAL)
    assert read(runtime, "text", OWNER, ORIGINAL) is None


@pytest.mark.parametrize("change", ["new", "delete", "time", "send", "binding", "between_transactions"])
def test_review_binds_nonsequenced_images_even_if_acceptance_sequence_is_unchanged(runtime, change, monkeypatch):
    import scripts.review_original_procurement as review
    from services.work_lifecycle import WorkLifecycleError
    runtime[0].now = 1_797_638_400.0
    stamp = "2026-09-21 02:19:49"
    store = runtime[2]
    if change != "new":
        put_legacy_image(runtime, stamp)
    _, selection = reviewed_selection(runtime)
    if change == "delete":
        with store.transaction() as db:
            db.execute("DELETE FROM image_requests WHERE task_key=?", (OWNER + ":old-photo",))
    elif change == "between_transactions":
        # Simulate an independent writer just before BEGIN IMMEDIATE.
        original_connect = review.sqlite3.connect
        def connect(path, *args, **kwargs):
            if isinstance(path, str) and path.endswith("?mode=rw"):
                monkeypatch.setattr(review.sqlite3, "connect", original_connect)
                put_legacy_image(runtime, stamp, upstream_submission_started=True)
            return original_connect(path, *args, **kwargs)
        monkeypatch.setattr(review.sqlite3, "connect", connect)
    elif change == "send":
        put_legacy_image(runtime, stamp, upstream_submission_started=True)
    elif change == "binding":
        put_legacy_image(runtime, stamp, provider_binding_id="changed")
    else:
        put_legacy_image(runtime, "2026-09-20 20:06:26")
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selection, apply=True)
    assert not runtime[4].read_original_procurement(OWNER, ORIGINAL)
    assert read(runtime, "text", OWNER, ORIGINAL) is None
