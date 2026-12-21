"""A lost local write acknowledgement must never fork an upstream turn."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.ai as api
from test.test_generation_completion import setup as completion_fixture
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
        invoke.series = lambda data: client.post("/api/conversation-bindings/text-sequences/procurement",
                                                  json=data, headers=headers)
        series_path = "/api/conversation-bindings/text-sequences/procurement"
        invoke.pending = lambda: client.get(series_path + "/" + ORIGINAL + "/prepared", headers=headers)
        invoke.activate = lambda proof: client.post(series_path + "/activate", json=proof, headers=headers)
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


@pytest.mark.parametrize("commit", [True, False])
def test_original_overlapping_ticket_consumption_uses_the_committed_receipt_only(
        runtime, monkeypatch, commit):
    from threading import Event
    from services import original_procurement as intake
    from services.work_lifecycle import WorkLifecycleError

    body = original(runtime)
    approve_fixture(runtime, body)
    store = runtime[4].store
    spent, observed = Event(), Event()
    spend, lookup = intake.spend_scope, store.runtime
    wake = Mock()
    monkeypatch.setattr(runtime[3], "wake", wake)

    def hold_commit(*args):
        spend(*args)
        spent.set()
        assert observed.wait(5)
        if not commit:
            raise WorkLifecycleError("PROCUREMENT_ORIGINAL_UNPROVEN")

    def observe_snapshot(db, name, default=None):
        value = lookup(db, name, default)
        if spent.is_set() and not observed.is_set() and name == intake._scope_key(ORIGINAL):
            assert value["state"] == "reviewed"
            assert not intake.live_ticket(store, value)
            observed.set()
        return value

    monkeypatch.setattr(intake, "spend_scope", hold_commit)
    monkeypatch.setattr(store, "runtime", observe_snapshot)

    def submit():
        return runtime[4].admit_original_procurement(
            OWNER, body["turn"], source=SOURCE, previous_id=body["previous_request_id"],
            prepared_at_ms=body["prepared_at_ms"])

    with ThreadPoolExecutor(2) as threads:
        first = threads.submit(submit)
        assert spent.wait(5)
        other = threads.submit(submit)
        for reply in (first, other):
            if commit:
                assert reply.result()["request_id"] == ORIGINAL
            else:
                with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
                    reply.result()
    assert observed.is_set()
    assert wake.call_count == int(commit)
    assert bool(read(runtime, "text", OWNER, ORIGINAL)) is commit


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

def three_turns():
    import json
    result = []
    for pos, rid in enumerate([ORIGINAL, PRIOR, "36a47c74-1c5c-45f3-9ebc-4f02648259fc"], 1):
        item = "source-facts" if pos == 3 else f"source-facts-batch:{pos}"
        turn = make_turn(rid, item)
        prompt = dict(task="direct_listing_procurement_fine_screen_batch" if pos == 1 else
                      "direct_listing_procurement_fine_screen_more_images", batch=pos, batchCount=3,
                      responseRule='Do not decide yet. Reply exactly with {"received":true} and wait for the remaining images.'
                      if pos < 3 else 'This is the last batch. Return the complete combined result described in the batch 1 instructions.')
        label = "source:" + str(pos)
        turn["messages"][0]["content"][1]["text"] = label
        if pos == 1:
            prompt.update(batchImageRefs=[label], instructions={"task": "direct_listing_procurement_fine_screen"})
        else:
            prompt.update(images=[{"attachmentRef": label}])
        turn["messages"][0]["content"][0]["text"] = json.dumps(prompt)
        result.append(turn)
    return result


def series_answer(rt, claim, content='{"received":true}', *, completed=True):
    claim.before_send()
    original = read(rt, "text", OWNER, claim.request_id)
    account = original["provider_account_identity"]
    number = account.rsplit("-", 1)[1]
    cursor = dict(provider_binding_id=f"binding-{number}", provider_account_identity=account,
                  conversation_id="first-chat", parent_message_id="response-" + claim.request_id)
    update_receipt(rt, "text", OWNER, claim.request_id, content=content, _upstream_terminal=completed, **cursor)
    if completed:
        finish(rt, "text", OWNER, claim.request_id)
    rt[0].now += 5
    return cursor


def test_pool_runs_all_fine_screen_turns_after_client_disconnect(runtime):
    # This is the only submission. No poll, subscription or client acknowledgement
    # takes place between turns, even when the original dispatcher is restarted.
    from test.test_pool_admission import build
    from services.text_task_service import TextTaskService
    turns = three_turns()
    first = runtime[4].submit_procurement_series(OWNER, turns, source=SOURCE)
    assert first["request_id"] == ORIGINAL
    assert read(runtime, "text", OWNER, PRIOR) is None
    claim = runtime[3].claim_next()
    assert claim.request_id == ORIGINAL
    cursor = series_answer(runtime, claim)
    runtime[0].now += 75
    _, _, restarted = build(runtime[2].path.parent, runtime[0])
    TextTaskService(runtime[2].path, admission=restarted, clock=runtime[0])
    for turn in turns[1:]:
        claim = restarted.claim_next()
        assert claim and claim.request_id == turn["client_request_id"]
        saved = read(runtime, "text", OWNER, claim.request_id)
        assert all(saved[field] == val for field, val in cursor.items())
        assert saved["_product_work"] == turn["product_work"]
        assert runtime[2].load_input(saved["_input_ref"])["messages"] == turn["messages"]
        assert restarted.claim_next() is None
        cursor = series_answer(runtime, claim, '{"received":true}' if claim.request_id == PRIOR else '{"result":"final"}')
    assert restarted.claim_next() is None
    assert [r["request_id"] for r in parent(runtime, read(runtime, "text", OWNER, ORIGINAL))["members"]] == [
        turn["client_request_id"] for turn in turns]
    assert runtime[4].submit_procurement_series(OWNER, turns, source=SOURCE)["request_id"] == ORIGINAL
    assert restarted.claim_next() is None


@pytest.mark.parametrize("content", ["", "I received it", '{"received":1}', '{"received":false}',
                                     '{"received":true,"extra":1}', '{"received":false,"received":true}',
                                     '```json\n{"received":true,"received":true}\n```',
                                     'start\n```json\n{"received":true}\n```', '<escape>{"received":true}</escape> extra',
                                     '```json\n{"received":true}\n```\n```json\n{}\n```'])
def test_pool_series_never_advances_a_malformed_receipt(runtime, content):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next(), content)
    assert runtime[3].claim_next() is None
    assert read(runtime, "text", OWNER, PRIOR) is None


@pytest.mark.parametrize("content", ['```json\n{"received":true}\n```', ' ```JSON \r\n{"received":true}\r\n ```  ',
                                     '```\n{"received":true}\n```', '<escape>\n{"received":true}\n</escape>'])
def test_pool_series_accepts_the_same_complete_ack_as_the_workbench(runtime, content):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next(), content)
    assert runtime[3].claim_next().request_id == PRIOR


def test_pool_series_only_one_next_message_under_concurrent_dispatchers(runtime):
    service = runtime[4]
    turns = three_turns()
    service.submit_procurement_series(OWNER, turns, source=SOURCE)
    series_answer(runtime, runtime[3].claim_next())
    with ThreadPoolExecutor(2) as workers:
        claims = list(workers.map(lambda _: runtime[3].claim_next(), range(2)))
    assert [c.request_id for c in claims if c] == [PRIOR]
    assert len(parent(runtime, read(runtime, "text", OWNER, ORIGINAL))["members"]) == 2




@pytest.mark.parametrize("change", ["absent", "mixed", "wrong-owner"])
def test_series_keep_legacy_work_scope_without_borrowing_a_new_callers_fairness(runtime, http, change):
    from services.work_lifecycle import WorkLifecycleError
    from services.original_procurement import validate_original
    turns = three_turns()
    for t in turns:
        t["product_work"].pop("fairness")
    # Existing missing-original recovery is not an alternative legacy authorization.
    with pytest.raises(WorkLifecycleError):
        validate_original(turns[0], ORIGINAL, None, SOURCE)
    if change == "mixed":
        turns[1]["product_work"]["fairness"] = dict(FAIR)
    if change == "wrong-owner":
        turns[-1]["product_work"]["product_ref"] = "product-work-v1:" + "9"*64
    result = http.series({"turns": turns})
    if change != "absent":
        assert result.status_code == 409
        assert runtime[3].claim_next() is None
        return
    assert result.status_code == 200
    for turn in turns:
        claim = runtime[3].claim_next()
        assert claim and claim.request_id == turn["client_request_id"]
        assert "fairness" not in claim.receipt()["_product_work"]
        series_answer(runtime, claim)
    assert runtime[3].claim_next() is None


@pytest.mark.parametrize("rival", ["other_series", "first", "next", "image", "cross_product"])
def test_prepared_series_cannot_be_overtaken_by_a_single_message_or_another_group(runtime, http, rival):
    from uuid import uuid4
    from services.work_lifecycle import WorkLifecycleError
    from test.test_product_work_admission import image_submit

    proof = http.series({"turns": three_turns(), "prepare_only": True}).json()
    if rival == "other_series":
        second = three_turns()
        for turn in second:
            turn["client_request_id"] = str(uuid4())
        assert http.series({"turns": second, "prepare_only": True}).status_code == 409
        assert http.series({"turns": second}).status_code == 409
    elif rival == "image":
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_SERIES_ACTIVE"):
            image_submit(runtime, "early-photo", owner=OWNER, source=SOURCE, product=PRODUCT)
    else:
        other = "product-work-v1:" + "a" * 64
        candidate = make_turn(str(uuid4()) if rival == "first" else PRIOR, ref=other if rival == "cross_product" else PRODUCT)
        with pytest.raises(WorkLifecycleError):
            runtime[4].submit(OWNER, candidate, source=SOURCE)
    assert runtime[3].claim_next() is None
    assert http.pending().json() == proof
    assert http.activate(proof).status_code == 200
    assert runtime[3].claim_next().request_id == ORIGINAL


@pytest.mark.parametrize("source", [SOURCE, "internal:content", None])
@pytest.mark.parametrize("step", ["first", "child", "active_child"])
def test_unrelated_text_cannot_take_a_frozen_request_id(runtime, http, source, step):
    from services.work_lifecycle import WorkLifecycleError

    proof = http.series({"turns": three_turns(), "prepare_only": True}).json()
    rid = ORIGINAL if step == "first" else PRIOR
    if step == "active_child":
        assert http.activate(proof).status_code == 200
    plain = {"client_request_id": rid, "client_conversation_id": "an-unrelated-conversation",
             "messages": [{"role": "user", "content": "separate"}], "model": "fixture-text"}
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_SERIES_CONFLICT"):
        runtime[4].submit(OWNER, plain, source=source)
    assert read(runtime, "text", OWNER, rid) is None
    # Different users' request ids remain independent, including after prepare.
    assert runtime[4].submit("other", plain, source=source)["status"] == "queued"
    assert http.activate(proof).status_code == 200
    assert read(runtime, "text", OWNER, ORIGINAL)["status"] == "queued"


def test_staged_series_survives_lost_receipts_but_does_not_send_on_prepare(runtime, http):
    turns = three_turns()
    response = http.series({"turns": turns, "prepare_only": True})
    assert response.status_code == 200, response.text
    proof = response.json()
    assert set(proof) == {"state", "product_ref", "request_ids", "activation_id"}
    assert proof["state"] == "prepared" and proof["product_ref"] == PRODUCT
    assert proof["request_ids"] == [t["client_request_id"] for t in turns]
    assert http.pending().json() == proof
    assert http.series({"turns": turns, "prepare_only": True}).json() == proof
    assert runtime[3].claim_next() is None
    assert not read(runtime, "text", OWNER, ORIGINAL)
    assert http.series({"turns": turns}).status_code == 409
    assert runtime[3].claim_next() is None
    # Both a request which never arrived and an ACK lost after commit leave
    # only the same one-use activation. An old worker cannot enqueue a copy.
    assert http.activate(proof).json()["request_id"] == ORIGINAL
    assert http.pending().status_code == 404
    assert http.activate(proof).json()["request_id"] == ORIGINAL
    assert http.series({"turns": turns, "prepare_only": True}).status_code == 409
    for turn in turns:
        claimed = runtime[3].claim_next()
        assert claimed.request_id == turn["client_request_id"]
        assert runtime[2].load_input(claimed.receipt()["_input_ref"])["messages"] == turn["messages"]
        series_answer(runtime, claimed)
    assert http.activate(proof).json()["request_id"] == ORIGINAL
    assert runtime[3].claim_next() is None


@pytest.mark.parametrize("fault", ["id", "order", "tail", "product", "extra", "user", "owner", "source",
                                   "ticket", "input", "changed", "original"])
def test_prepared_group_never_takes_an_unproven_activation(runtime, http, monkeypatch, fault):
    from services.original_procurement import _scope_key, _ticket
    turns = three_turns()
    proof = http.series({"turns": turns, "prepare_only": True}).json()
    with runtime[2].connect() as db:
        permit = runtime[2].runtime(db, _scope_key(ORIGINAL))
    if fault == "id":
        proof["activation_id"] = "1" * 32
    elif fault == "order":
        proof["request_ids"][1:] = proof["request_ids"][1:][::-1]
    elif fault == "tail":
        proof["request_ids"].pop()
    elif fault == "product":
        proof["product_ref"] = "product-work-v1:" + "1"*64
    elif fault == "extra":
        proof["turns"] = turns
    elif fault in ("user", "owner"):
        monkeypatch.setattr(api, "require_identity", lambda *_args, **_kw: (
            {"id": OWNER, "role": "user"} if fault == "user" else {"id": "another", "role": "admin"}))
        assert http.pending().status_code == 404
    elif fault == "source":
        monkeypatch.setattr(api, "trusted_source", lambda *_: "internal:copy")
    elif fault == "ticket":
        _ticket(runtime[2], permit["ticket"]).unlink()
    elif fault == "input":
        (runtime[2].input_dir / permit["inputs"][-1]).unlink()
    elif fault == "changed":
        turns[-1]["messages"][0]["content"][2]["image_url"]["url"] = "data:image/png;base64,YWJjZA=="
        assert http.series({"turns": turns, "prepare_only": True}).status_code == 409
        import json
        (runtime[2].input_dir / permit["inputs"][-1]).write_text(json.dumps(turns[-1]))
    else:
        from services.work_lifecycle import WorkLifecycleError
        with pytest.raises(WorkLifecycleError):
            runtime[4].submit(OWNER, turns[0], source=SOURCE)
        assert runtime[3].claim_next() is None
        return
    assert http.activate(proof).status_code in (404, 409, 422)
    assert not read(runtime, "text", OWNER, ORIGINAL)
    assert runtime[3].claim_next() is None


def test_restoring_prepared_input_cannot_activate_a_spent_original(runtime, http, tmp_path):
    from contextlib import closing
    import sqlite3
    turns = three_turns()
    proof = http.series({"turns": turns, "prepare_only": True}).json()
    snapshot = tmp_path / "staged.sqlite3"
    store = runtime[2]
    with store.connect() as live, closing(sqlite3.connect(snapshot)) as backup:
        live.backup(backup)
    assert http.activate(proof).status_code == 200
    assert runtime[3].claim_next().request_id == ORIGINAL
    with closing(sqlite3.connect(snapshot)) as backup, store.connect() as live:
        backup.backup(live)
    assert http.pending().status_code == 404
    assert http.activate(proof).status_code == 409
    assert http.series({"turns": turns, "prepare_only": True}).status_code == 409
    assert http.series({"turns": turns}).status_code == 409
    assert runtime[3].claim_next() is None


def test_activation_sees_the_same_receipt_when_ticket_is_spent_before_commit(runtime, http, monkeypatch):
    from threading import Event
    from services import original_procurement
    from services.listing_sequence import activate

    proof = http.series({"turns": three_turns(), "prepare_only": True}).json()
    service = runtime[4]
    store = service.store
    spent, observed = Event(), Event()
    spend, lookup = original_procurement.spend_scope, store.runtime

    def hold_commit(*args):
        spend(*args)
        spent.set()
        assert observed.wait(5)

    def observe_snapshot(db, name, default=None):
        value = lookup(db, name, default)
        if spent.is_set() and not observed.is_set() and name == original_procurement._scope_key(ORIGINAL):
            assert value["state"] == "prepared_series"
            assert not original_procurement.live_ticket(store, value)
            observed.set()
        return value

    monkeypatch.setattr(original_procurement, "spend_scope", hold_commit)
    monkeypatch.setattr(store, "runtime", observe_snapshot)
    with ThreadPoolExecutor(2) as threads:
        first = threads.submit(activate, service, OWNER, proof, SOURCE)
        assert spent.wait(5)
        other = threads.submit(activate, service, OWNER, proof, SOURCE)
        assert first.result()["request_id"] == other.result()["request_id"] == ORIGINAL
    assert observed.is_set()
    assert runtime[3].claim_next().request_id == ORIGINAL
    assert runtime[3].claim_next() is None


def test_only_one_activation_can_consume_a_prepared_group(runtime, http):
    from services.listing_sequence import activate
    turns = three_turns()
    proof = http.series({"turns": turns, "prepare_only": True}).json()
    with ThreadPoolExecutor(4) as threads:
        calls = [threads.submit(activate, runtime[4], OWNER, proof, SOURCE) for _ in range(4)]
    assert [f.result()["request_id"] for f in calls] == [ORIGINAL] * 4
    assert runtime[3].claim_next().request_id == ORIGINAL
    assert runtime[3].claim_next() is None
    with runtime[2].connect() as db:
        assert db.execute("SELECT count(*) FROM requests WHERE id=?", (ORIGINAL,)).fetchone()[0] == 1


def test_series_http_single_acceptance_persists_all_turns_and_never_echoes_private_inputs(runtime, http):
    turns = three_turns()
    response = http.series({"turns": turns})
    assert response.status_code == 200, response.text
    assert response.json()["request_id"] == ORIGINAL and not any(k.startswith("_") for k in response.json())
    assert "base64" not in response.text
    assert http.series({"turns": turns}).json()["request_id"] == ORIGINAL
    turns[-1]["messages"][0]["content"][2]["image_url"]["url"] = "data:image/png;base64,YWJk"
    assert http.series({"turns": turns}).status_code == 409
    claim = runtime[3].claim_next()
    series_answer(runtime, claim)
    assert runtime[3].claim_next().request_id == PRIOR


@pytest.mark.parametrize("bad", ["origin", "external", "company", "binding", "prior", "mixed", "model",
                                 "extra", "order", "empty", "duplicate", "total", "malformed", "cursor", "policy"])
def test_series_http_bad_plan_never_starts_an_initial_message(runtime, http, bad, monkeypatch):
    turns = three_turns()
    last = turns[-1]
    if bad == "origin":
        monkeypatch.setattr(api, "trusted_source", lambda *_: "internal:copy")
    elif bad == "external":
        monkeypatch.setattr(api, "is_external", lambda _: True)
    elif bad == "company":
        monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: {"id": OWNER, "role": "user"})
    elif bad == "binding":
        last["provider_binding_id"] = "borrowed"
    elif bad == "prior":
        last["supersedes_request_id"] = "old"
    elif bad == "mixed":
        last["product_work"]["product_ref"] = "product-work-v1:" + "b"*64
    elif bad == "model":
        last["model"] = "special"
    elif bad == "extra":
        last["messages"][0]["content"][0]["new"] = "wrong"
    elif bad == "order":
        turns.reverse()
    elif bad == "empty":
        turns = []
    elif bad == "duplicate":
        last["client_request_id"] = ORIGINAL
    elif bad == "total":
        turns.pop()
    elif bad == "malformed":
        last["messages"] = [{"role": "user", "content": [None, {}, {}]}]
    elif bad == "cursor":
        last["parent_message_id"] = "borrowed"
    elif bad == "policy":
        async def review(call, text):
            if "last batch" in text:
                raise api.HTTPException(403, detail="blocked")
        monkeypatch.setattr(api, "filter_or_log", review)
    assert http.series({"turns": turns}).status_code in (400, 403, 404, 409, 422)
    assert runtime[3].claim_next() is None
    assert not read(runtime, "text", OWNER, ORIGINAL)


def _series_controls(runtime):
    from services.product_work import ProductWorkService
    return (ProductWorkService(runtime[4], runtime[5], clock=runtime[0]),
            {"id": OWNER, "role": "admin", "_trusted_source": SOURCE})


def test_series_admission_pause_retains_answer_then_reacquires_only_on_claim(runtime):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next())
    service, caller = _series_controls(runtime)
    paused = service.admission_control(caller, PRODUCT, True, 0)["admission_control"]
    assert paused["state"] == "paused" and not paused["slot_held"]
    assert runtime[3].claim_next() is None
    assert read(runtime, "text", OWNER, PRIOR) is None
    resumed = service.admission_control(caller, PRODUCT, False, paused["version"])["admission_control"]
    assert resumed["state"] == "active" and not resumed["slot_held"]
    assert runtime[3].claim_next().request_id == PRIOR


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_series_closed_between_turns_leaves_no_ready_work(runtime, outcome):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next())
    service, caller = _series_controls(runtime)
    with runtime[2].connect() as db:
        assert db.execute("SELECT count(*) FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()[0] == 1
    view = service.close(caller, PRODUCT, outcome=outcome)
    assert view["outcome"] == outcome
    with runtime[2].connect() as db:
        assert not db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()
    assert not read(runtime, "text", OWNER, PRIOR)
    # A duplicate delayed completion also cannot re-arm a closed sequence.
    with runtime[2].transaction() as db:
        row = runtime[2].read_receipt(db, "text", OWNER, ORIGINAL)
        runtime[2].write_receipt(db, "text", OWNER, ORIGINAL, row)
    with runtime[2].connect() as db:
        assert not db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()


def test_series_sent_then_paused_before_ack_only_advances_after_resuming_same_product(runtime):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    claim = runtime[3].claim_next()
    series_answer(runtime, claim, completed=False)
    service, caller = _series_controls(runtime)
    paused = service.admission_control(caller, PRODUCT, True, 0)["admission_control"]
    assert paused["state"] == "pausing"
    update_receipt(runtime, "text", OWNER, ORIGINAL, _upstream_terminal=True)
    finish(runtime, "text", OWNER, ORIGINAL)
    assert runtime[3].claim_next() is None
    assert read(runtime, "text", OWNER, PRIOR) is None
    current = service.get_admission(caller, PRODUCT)["admission_control"]
    resumed = service.admission_control(caller, PRODUCT, False, current["version"])["admission_control"]
    assert resumed["state"] == "active"
    assert runtime[3].claim_next().request_id == PRIOR


def test_series_delayed_original_notification_cannot_displace_next_receipt(runtime):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next())
    middle = runtime[3].claim_next()
    assert middle.request_id == PRIOR
    update_receipt(runtime, "text", OWNER, ORIGINAL, _duplicate_signal=True)
    series_answer(runtime, middle)
    assert runtime[3].claim_next().request_id == three_turns()[2]["client_request_id"]


@pytest.mark.parametrize("field,value", [("_turn_reserved", True), ("_upstream_terminal", False),
    ("upstream_outcome", "unknown"), ("_recovery_claim_id", "claim"), ("recovery_claim_id", "claim"),
    ("_executing", True), ("_submission_started", False), ("_send_hold", {"reason":"manual"}),
    ("parent_message_id", ""), ("_recovery_paused", True)])
def test_series_rechecks_exact_answer_and_idle_original_before_registering_next(runtime, field, value):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next())
    update_receipt(runtime, "text", OWNER, ORIGINAL, **{field:value})
    from services.listing_sequence import advance
    advance(runtime[4])
    assert read(runtime, "text", OWNER, PRIOR) is None


def test_series_never_replays_an_ambiguous_send_and_resumes_only_with_the_original_answer(runtime):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next(), completed=False)
    update_receipt(runtime, "text", OWNER, ORIGINAL, status="unknown", _executing=False,
                   upstream_outcome="unknown", upstream_unfinished=True)
    from services.listing_sequence import advance
    for _ in range(3):
        advance(runtime[4])
    assert read(runtime, "text", OWNER, PRIOR) is None
    update_receipt(runtime, "text", OWNER, ORIGINAL, _upstream_terminal=True)
    finish(runtime, "text", OWNER, ORIGINAL)
    assert runtime[3].claim_next().request_id == PRIOR


def test_series_one_owner_between_turns_no_early_close_or_manual_interleaving(runtime):
    from services.work_lifecycle import WorkLifecycleError
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    cursor = series_answer(runtime, runtime[3].claim_next())
    service, caller = _series_controls(runtime)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_SERIES_ACTIVE"):
        service.close(caller, PRODUCT)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_SERIES_ACTIVE"):
        runtime[4].submit(OWNER, {**make_turn(PRIOR, "source-facts-batch:2"), **cursor}, source=SOURCE)
    assert read(runtime, "text", OWNER, PRIOR) is None
    assert runtime[3].claim_next().request_id == PRIOR


def _retired_series(runtime, monkeypatch):
    from services.account_service import account_service
    from services.account_exit import record_archived_work
    from services.listing_sequence import advance
    from services.model_service import model_catalog_service
    clock, accounts, store, pool, text, _ = runtime
    for key in ("text_successor_targets", "admission_accounts", "admission_transaction", "resolve_public_chat_account",
                "inspect_bound_text_model_account"):
        monkeypatch.setattr(account_service, key, getattr(accounts, key))
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", clock(), None))
    turns = three_turns()
    text.submit_procurement_series(OWNER, turns, source=SOURCE)
    original = pool.claim_next()
    cursor = series_answer(runtime, original)
    advance(text)
    receipt = read(runtime, "text", OWNER, PRIOR)
    assert receipt["status"] == "queued" and receipt["parent_message_id"] == cursor["parent_message_id"]
    old = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == cursor["provider_account_identity"])
    accounts.update_account(old["access_token"], {"status": "禁用"})
    disabled = next(a for a in accounts.admission_accounts() if a["provider_account_identity"] == old["provider_account_identity"])
    assert record_archived_work(store, disabled, archived={"first-chat"}, visible=set()) == 1
    assert accounts.delete_accounts([old["access_token"]])["removed"] == 1
    with store.transaction() as db:
        row = store.read_receipt(db, "text", OWNER, PRIOR)
        row["waiting"] = {"reasons": ["bound_account_unavailable"]}
        store.write_receipt(db, "text", OWNER, PRIOR, row)
        digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (OWNER, PRIOR)).fetchone()[0]
    offer = text.read_account_handoff(OWNER, PRIOR, source=SOURCE)
    assert offer["original_bound_model_eligibility"]["reason"] == "account_retired"
    assert len(offer["targets"]) == 1
    request = dict(mode="queued_unsent", original_input_hash=digest, client_request_id="54d8008b-ada4-4be8-a97e-b9c5cb22a573",
                   expected_product_work_version=1, target_account_ref=offer["targets"][0]["target_account_ref"],
                   product_work=turns[1]["product_work"], messages=[], context_refs=[])
    _, history = text.queued_handoff_messages(OWNER, PRIOR, request, source=SOURCE)
    target = accounts.admission_accounts()[0]["provider_account_identity"]
    monkeypatch.setattr(account_service, "create_text_conversation_binding", lambda **kw:
                        ("binding-" + target.split("-")[-1], target) if kw.get("requested_account_identity") == target else None)
    return turns, request, history


def test_pool_moves_a_queued_series_turn_and_runs_its_frozen_tail_without_workbench(runtime, monkeypatch):
    from services import listing_program as program

    turns, _, _ = _retired_series(runtime, monkeypatch)
    _, _, store, pool, text, images = runtime
    executor = pool.listing_executor = program.ListingExecutor(text, images, lambda *_: pytest.fail("no recipe needed"))
    key, = program.waiting_text_keys(store)
    assert not text.read_account_handoff(OWNER, PRIOR, source=SOURCE)["targets"]
    executor.process(key)
    old = read(runtime, "text", OWNER, PRIOR)
    assert old["status"] == "cancelled" and old["_submission_started"] is False
    job = pool.claim_next()
    assert job and job.request_id == program.retired_turn_id(PRIOR)
    child = read(runtime, "text", OWNER, job.request_id)
    assert child["_listing_first"] == turns[0]["client_request_id"]
    assert child["_listing_index"] == 1
    cursor = series_answer(runtime, job)
    last = pool.claim_next()
    assert last and last.request_id == turns[-1]["client_request_id"]
    result = read(runtime, "text", OWNER, last.request_id)
    assert result["client_conversation_id"] == child["client_conversation_id"]
    assert all(result.get(k) == value for k, value in cursor.items())
    assert text.read_account_handoff(OWNER, PRIOR, source=SOURCE)["existing"]["request_id"] == job.request_id


@pytest.mark.parametrize("damage", ["none", "original-sent", "old-key", "target", "wrong-series", "paused"])
def test_series_archived_account_exit_before_middle_send_continues_frozen_tail(runtime, monkeypatch, damage):
    turns, request, history = _retired_series(runtime, monkeypatch)
    text = runtime[4]
    for _ in range(2):
        child = text.submit_account_handoff(OWNER, PRIOR, request, source=SOURCE, filtered_messages=history)
        assert child["request_id"] == request["client_request_id"]
    original = read(runtime, "text", OWNER, PRIOR)
    assert original["status"] == "cancelled" and not original["_submission_started"]
    job = runtime[3].claim_next()
    assert job and job.request_id == request["client_request_id"]
    cursor = series_answer(runtime, job)
    child_id = request["client_request_id"]
    if damage != "none":
        if damage == "original-sent":
            update_receipt(runtime, "text", OWNER, PRIOR, _submission_started=True)
        elif damage == "old-key":
            update_receipt(runtime, "text", OWNER, PRIOR, _product_work_key="unrelated")
        elif damage == "target":
            update_receipt(runtime, "text", OWNER, child_id, provider_account_identity="unrelated")
        elif damage == "wrong-series":
            update_receipt(runtime, "text", OWNER, child_id, _listing_first="unrelated")
        else:
            update_receipt(runtime, "text", OWNER, child_id, _recovery_paused=True)
        assert runtime[3].claim_next() is None
        assert read(runtime, "text", OWNER, turns[-1]["client_request_id"]) is None
        return
    last = runtime[3].claim_next()
    assert last and last.request_id == turns[-1]["client_request_id"]
    result = read(runtime, "text", OWNER, last.request_id)
    assert result["client_conversation_id"] == child["client_conversation_id"]
    assert all(result.get(k) == value for k, value in cursor.items())
    assert runtime[3].claim_next() is None


def test_series_rolls_back_success_signal_with_the_original_answer(runtime):
    runtime[4].submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, runtime[3].claim_next(), completed=False)
    store = runtime[2]
    with pytest.raises(RuntimeError, match="rollback"):
        with store.transaction() as db:
            r = store.read_receipt(db, "text", OWNER, ORIGINAL)
            r.update(status="succeeded", _executing=False, _turn_reserved=False, _upstream_terminal=True,
                     upstream_outcome="completed", upstream_unfinished=False)
            store.write_receipt(db, "text", OWNER, ORIGINAL, r)
            assert db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()
            raise RuntimeError("rollback")
    with store.connect() as db:
        assert not db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()
    assert read(runtime, "text", OWNER, PRIOR) is None


def test_series_through_actual_admission_executor_without_client_or_next_http_call(runtime, http):
    from services.request_context import current_request

    clock, _, store, admission, text, _ = runtime
    sent = []
    turns = three_turns()

    def upstream(body, on_cursor):
        context = current_request.get()
        row = context.receipt()
        account = row["provider_account_identity"]
        binding = "binding-" + account.rsplit("-", 1)[1]
        if sent:
            assert body["provider_binding_id"] == binding
            assert body["conversation_id"] == "the-same-conversation"
            assert body["parent_message_id"] == "response-" + sent[-1]
        on_cursor({"provider_binding_id": binding, "provider_account_identity": account})
        context.before_send_with_marker()
        sent.append(context.request_id)
        return dict(content='{"received":true}' if len(sent) < 3 else '{"final":true}', _upstream_terminal=True,
                    provider_binding_id=binding, provider_account_identity=account,
                    conversation_id="the-same-conversation", parent_message_id="response-" + sent[-1])

    text.runner = upstream
    admission.register("text", lambda c, b: text._run(c.owner, c.request_id, b))
    assert http.series({"turns": turns}).status_code == 200
    for index, body in enumerate(turns):
        claim = admission.claim_next()
        assert claim and claim.request_id == body["client_request_id"], sent
        admission.execute(claim)
        r = claim.receipt()
        assert r["status"] == "succeeded", (r.get("error_code"), sent)
        assert len(sent) == index + 1
        clock.now += 15
    assert sent == [t["client_request_id"] for t in turns]
    assert admission.claim_next() is None
    with store.connect() as db:
        assert not db.execute("SELECT 1 FROM task_runtime WHERE name GLOB 'listing_series:*'").fetchone()


def test_series_runs_in_real_background_loop_while_workbench_is_offline(runtime, http):
    import threading
    from services.request_context import current_request

    clock, accounts, _, pool, text, _ = runtime
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    pool.settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                             "chat_account_concurrency": 1}
    finished = threading.Event()
    sent = []
    turns = three_turns()

    def remote(body, on_cursor):
        context = current_request.get()
        on_cursor({"provider_binding_id": "binding-0", "provider_account_identity": "account-0"})
        context.before_send_with_marker()
        sent.append(context.request_id)
        if len(sent) == 1:
            # Competing work is already queued when the first answer arrives.
            text.submit(OWNER, make_turn("competing-id", ref="product-work-v1:" + "c" * 64), source=SOURCE)
        if len(sent) == 4:
            finished.set()
        clock.now += 1
        return dict(content='{"received":true}' if context.request_id in (ORIGINAL, PRIOR) else '{"result":"complete"}',
                    _upstream_terminal=True, provider_binding_id="binding-0", provider_account_identity="account-0",
                    conversation_id="other-chat" if context.request_id == "competing-id" else "series-chat",
                    parent_message_id="reply-" + sent[-1])

    text.runner = remote
    pool.register("text", lambda c, b: text._run(c.owner, c.request_id, b))
    assert http.series({"turns": turns}).status_code == 200
    pool.start()
    try:
        assert finished.wait(8), sent
    finally:
        pool.stop(timeout=4)
    assert sent == [t["client_request_id"] for t in turns] + ["competing-id"]
    assert all(read(runtime, "text", OWNER, rid)["status"] == "succeeded" for rid in sent)


def test_series_answer_between_dispatch_read_and_writer_fences_only_its_account(runtime, monkeypatch):
    from services import listing_sequence
    clock, _, _, pool, text, _ = runtime
    pool.settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                             "chat_account_concurrency": 1}
    text.submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    old = pool.claim_next()
    assert old and old.request_id == ORIGINAL
    account = old.receipt()["provider_account_identity"]
    for letter in ("a", "b"):
        text.submit(OWNER, make_turn("competing-" + letter, ref="product-work-v1:" + letter * 64), source=SOURCE)
    advance = listing_sequence.advance
    def inject(service):
        seen = advance(service)
        assert not seen
        series_answer(runtime, old)
        clock.now += 75
        return seen
    with monkeypatch.context() as patch:
        patch.setattr(listing_sequence, "advance", inject)
        claims = pool.claim_ready()
    assert len(claims) == 1 and claims[0].request_id.startswith("competing-")
    assert claims[0].receipt()["provider_account_identity"] != account
    assert pool._event.is_set()
    next_turn = pool.claim_next()
    assert next_turn.request_id == PRIOR and next_turn.receipt()["provider_account_identity"] == account


def test_series_missing_frozen_input_releases_only_this_place_never_substitutes(runtime):
    _, accounts, store, pool, text, _ = runtime
    accounts.update_account("fixture-token-1", {"managed_disabled": True}, quiet=True)
    pool.settings = lambda: {"image_account_concurrency": 4, "codex_max_concurrency": 4,
                             "chat_account_concurrency": 1}
    text.submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, pool.claim_next())
    template = store.input_dir / read(runtime, "text", OWNER, ORIGINAL)["_listing_inputs"][0]
    # Move and restore the original private file. Recreating it with
    # Path.write_bytes would depend on the runner's umask.
    private = template.rename(template.with_suffix(".held"))
    text.submit(OWNER, make_turn("competing", ref="product-work-v1:" + "e"*64), source=SOURCE)
    assert pool.claim_next().request_id == "competing"
    assert read(runtime, "text", OWNER, PRIOR) is None
    private.rename(template)
    finish(runtime, "text", OWNER, "competing")
    assert pool.claim_next().request_id == PRIOR


def test_series_rejects_restored_template_with_insecure_permissions(runtime):
    _, _, store, pool, text, _ = runtime
    text.submit_procurement_series(OWNER, three_turns(), source=SOURCE)
    series_answer(runtime, pool.claim_next())
    template = store.input_dir / read(runtime, "text", OWNER, ORIGINAL)["_listing_inputs"][0]
    template.chmod(0o644)
    try:
        assert pool.claim_next() is None
        assert read(runtime, "text", OWNER, PRIOR) is None
    finally:
        template.chmod(0o600)
    assert pool.claim_next().request_id == PRIOR


def _other_review(runtime, *, conflicting=None):
    """Review a missing request before an unrelated product starts using the same store."""
    from scripts.review_original_procurement import review_intake
    from services.original_procurement import _input_identity, request_proposal
    body, _ = reviewed_selection(runtime)
    for rid in ("earlier", "later"):
        update_receipt(runtime, "text", OWNER, rid, status="cancelled")
    turn = make_turn("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", ref="product-work-v1:" + "f" * 64)
    turn["product_work"]["step_ref"] = FIELD.replace(JOB, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb") + "source-facts"
    if conflicting == "request":
        turn["client_request_id"] = PRIOR
    if conflicting == "step":
        turn["product_work"]["step_ref"] = FIELD + "source-facts"
    if conflicting == "product":
        turn = make_turn(turn["client_request_id"], ref=PRODUCT)
        turn["product_work"]["step_ref"] = FIELD.replace(JOB, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb") + "source-facts"
    item = request_proposal(_input_identity(turn), None, body["prepared_at_ms"])
    selection = {"owner": OWNER, "candidates": [item]}
    selection["review"] = review_intake(runtime[2].path, selection)["review"]
    return selection


@pytest.mark.parametrize("kind", ["normal", "program"])
def test_review_media_window_observes_fresh_winner_after_unrelated_input_commit(runtime, monkeypatch, kind):
    import threading
    from services import listing_program
    from services.task_store import TaskStore
    from scripts import review_original_procurement as review
    from test.test_listing_program import PLAN

    selected = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    created = threading.Event()
    save_input, inventory = TaskStore.save_input, review._inventory
    runs = []

    def save(self, *args, **kwargs):
        saved = save_input(self, *args, **kwargs)
        created.set()
        return saved

    def writer():
        if kind == "program":
            return listing_program.prepare(store, OWNER, PLAN)
        turn = make_turn("later-concurrent", ref="product-work-v1:" + "c" * 64)
        turn["product_work"]["step_ref"] = "unrelated:one"
        return service.submit(OWNER, turn, source=SOURCE)

    def new_file_before_commit(folder):
        if not runs:
            runs.append(executor.submit(writer))
            assert created.wait(5)
        return inventory(folder)

    monkeypatch.setattr(TaskStore, "save_input", save)
    monkeypatch.setattr(review, "_inventory", new_file_before_commit)
    with ThreadPoolExecutor(max_workers=1) as executor:
        page = review.review_intake(store.path, selected, media_window=[])
        runs[0].result(timeout=5)
    if kind == "program":
        assert page["state"] == "checking"
        page = review.review_intake(store.path, selected, media_window=page["checked"])
    assert page == {"state": "inspected", "count": 1, "review": selected["review"]}
    assert not service.read_original_procurement(OWNER, selected["candidates"][0]["request_id"])


def test_review_media_window_can_read_the_real_advance_after_original_template_was_consumed(runtime, monkeypatch):
    from scripts import review_original_procurement as review
    from services import listing_sequence
    from services.task_store import TaskStore

    selected = _other_review(runtime)
    store, admission, service = runtime[2:5]
    listing_sequence.submit(service, OWNER, three_turns(), SOURCE)
    claim = admission.claim_next()
    assert claim and claim.request_id == ORIGINAL
    series_answer(runtime, claim)
    template = store.input_dir / read(runtime, "text", OWNER, ORIGINAL)["_listing_inputs"][0]
    assert template.is_file()
    original = TaskStore.load_input
    advanced = []

    def load(self, name, **kwargs):
        if kwargs.get("read_json") is not None and not advanced:
            advanced.append(True)
            listing_sequence.advance(service)
            assert not template.exists()
        return original(self, name, **kwargs)

    monkeypatch.setattr(TaskStore, "load_input", load)
    page = review.review_intake(store.path, selected, media_window=[])
    assert page["state"] == "checking" and page["review"] == selected["review"] and advanced
    result = review.review_intake(store.path, selected, media_window=page["checked"])
    assert result == {"state": "inspected", "count": 1, "review": selected["review"]}


@pytest.mark.parametrize("fault", ["orphan", "missing", "target"])
def test_review_media_window_will_not_skip_evidence_after_a_move(runtime, monkeypatch, fault):
    from scripts import review_original_procurement as review
    from services import listing_sequence
    from services.task_store import TaskStore
    from services.work_lifecycle import WorkLifecycleError

    selected = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    original = selected["candidates"][0]["request_id"]
    if fault == "missing":
        listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
    inventory, read_input = review._inventory, TaskStore.load_input
    scans = []
    removed = []

    def change(folder):
        scans.append(True)
        if fault != "missing":
            store.save_input(make_turn(original if fault == "target" else "extra-unowned"))
        return inventory(folder)

    def missing(self, name, **kwargs):
        if fault == "missing" and kwargs.get("read_json") is not None and not removed:
            (store.input_dir / name).unlink()
            removed.append(name)
        return read_input(self, name, **kwargs)

    monkeypatch.setattr(review, "_inventory", change)
    monkeypatch.setattr(TaskStore, "load_input", missing)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selected, media_window=[])
    assert len(scans) == 2 and bool(removed) == (fault == "missing")
    assert not service.read_original_procurement(OWNER, original)
    scans.clear()
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selected, media_window=[], apply=True)
    assert len(scans) == 1 and not service.read_original_procurement(OWNER, original)


@pytest.mark.parametrize("kind", ["staged", "program", "used", "active"])
def test_review_media_window_reuses_only_this_selection_without_holding_the_writer(runtime, monkeypatch, kind):
    from scripts import review_original_procurement as review
    from services import listing_program, listing_sequence
    from test.test_listing_program import PLAN

    selected = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    if kind == "program":
        listing_program.prepare(store, OWNER, PLAN)
    else:
        staged = listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
        if kind != "staged":
            listing_sequence.activate(service, OWNER, staged, SOURCE)
        if kind == "used":
            series_answer(runtime, runtime[3].claim_next())
            listing_sequence.advance(service)
    request = selected["candidates"][0]["request_id"]
    selected.pop("review")
    calls = []
    real = type(store).load_input

    def observe(self, name, **kwargs):
        calls.append(name)
        return real(self, name, **kwargs)

    monkeypatch.setattr(type(store), "load_input", observe)
    page = review.review_intake(store.path, selected, media_window=[])
    assert page["state"] == "checking" and page["count"] == 1 and len(page["checked"]) == 1
    assert calls and not service.read_original_procurement(OWNER, request)
    selected["review"] = page["review"]
    calls.clear()
    proof = page["checked"]
    assert review.review_intake(store.path, selected, media_window=proof) == {
        "state": "inspected", "count": 1, "review": page["review"]}
    assert not calls
    assert review.review_intake(store.path, selected, media_window=proof, apply=True)["state"] == "reviewed"
    assert service.read_original_procurement(OWNER, request)["state"] == "reviewed"
    assert not calls


@pytest.mark.parametrize("change", ["missing", "wrong", "newer", "tamper", "orphan", "changed-order", "same-id"])
def test_review_media_window_revalidates_every_changed_input_and_never_skips_ownership(runtime, change):
    from scripts.review_original_procurement import review_intake
    from services import listing_sequence
    from services.work_lifecycle import WorkLifecycleError

    selected = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    request = selected["candidates"][0]["request_id"]
    listing_sequence.submit(service, OWNER, three_turns(), SOURCE)
    head = read(runtime, "text", OWNER, ORIGINAL)
    first = review_intake(store.path, selected, media_window=[])
    checked = first["checked"]
    name = head["_listing_inputs"][0]
    if change == "missing":
        checked = []
    elif change == "wrong":
        checked = ["a" * 64]
    elif change in ("newer", "tamper"):
        body = store.load_input(name) if change == "newer" else make_turn(request)
        (store.input_dir / store.save_input(body)).replace(store.input_dir / name)
    elif change == "orphan":
        store.save_input(make_turn(request))
    elif change == "changed-order":
        head["_listing_series"][-1][1] = "0" * 64
        update_receipt(runtime, "text", OWNER, ORIGINAL, _listing_series=head["_listing_series"])
    else:
        marker = make_turn(request, ref="product-work-v1:" + "d" * 64)
        marker["product_work"]["step_ref"] = "auxiliary"
        service.submit(OWNER, marker, source=SOURCE)
    if change in ("missing", "wrong", "newer"):
        second = review_intake(store.path, selected, media_window=checked)
        assert second["state"] == "checking" and len(second["checked"]) == 1
        assert not set(second["checked"]).intersection(checked)
        # A recent unrelated change must pass the full in-call read as well.
        assert review_intake(store.path, selected, apply=True, media_window=checked)["state"] == "reviewed"
        return
    else:
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selected, media_window=checked)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review_intake(store.path, selected, apply=True, media_window=checked)
    assert not service.read_original_procurement(OWNER, request)


@pytest.mark.parametrize("kind", ["staged", "program", "used"])
@pytest.mark.parametrize("grant", [False, True])
def test_frozen_media_read_allows_a_concurrent_sqlite_commit(runtime, monkeypatch, kind, grant):
    import sqlite3
    from scripts.review_original_procurement import review_intake
    from services import listing_program, listing_sequence
    from services.original_procurement import _scope_key
    from test.test_listing_program import PLAN

    selected = _other_review(runtime)
    store, service, pool = runtime[2], runtime[4], runtime[3]
    if kind == "program":
        listing_program.prepare(store, OWNER, PLAN)
        with store.connect() as db:
            filename = store.runtime(db, listing_program._PROGRAM + listing_program._name(OWNER, PRODUCT))["input"]
    else:
        staged = listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
        if kind == "used":
            listing_sequence.activate(service, OWNER, staged, SOURCE)
            series_answer(runtime, pool.claim_next())
            listing_sequence.advance(service)
            filename = read(runtime, "text", OWNER, PRIOR)["_input_ref"]
        else:
            with store.connect() as db:
                filename = store.runtime(db, _scope_key(ORIGINAL))["inputs"][1]
    load = type(store).load_input
    observed = []

    def concurrent(self, name, **options):
        if name == filename:
            with sqlite3.connect(store.path, timeout=0) as writer:
                writer.execute("BEGIN IMMEDIATE")
                store.set_runtime(writer, "unrelated:read-progress", {"attempt": len(observed)})
                writer.commit()
            observed.append(name)
        return load(self, name, **options)

    monkeypatch.setattr(type(store), "load_input", concurrent)
    assert review_intake(store.path, selected, apply=grant)["state"] == ("reviewed" if grant else "inspected")
    assert observed == [filename]
    assert not read(runtime, "text", OWNER, selected["candidates"][0]["request_id"])


@pytest.mark.parametrize("extra", ["none", "metadata", "extra-null", "escaped", "tail"])
def test_streamed_turn_matches_the_existing_canonical_encoder_without_changing_input(extra):
    from copy import deepcopy
    from scripts.review_original_procurement import _validated_turn_hash
    from services.receipt_inputs import text_request_hash

    turn = three_turns()[0]
    content = turn["messages"][0]["content"]
    content[0]["text"] += ' Пример 🎈\n"image_url":{"url":null}'
    content.extend([{"type": "text", "text": "第二张"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,++8="}}])
    if extra == "metadata":
        turn["product_work"]["fairness"]["details"] = {"many": [None, 12.2, b"raw", "\u0000"]}
    if extra == "extra-null":
        turn["product_work"]["fairness"]["url"] = None
    if extra == "escaped":
        content[2]["image_url"]["url"] += '"\\\t'
    if extra == "tail":
        content[4]["image_url"]["url"] += "尾"
    saved = deepcopy(turn)
    assert _validated_turn_hash(turn) == text_request_hash(turn)
    assert turn == saved


@pytest.mark.parametrize("change", ["unrelated", "same-request", "replaced-input", "changed-series", "orphan"])
@pytest.mark.parametrize("grant", [True, False])
def test_review_refreshes_after_unrelated_work_without_rehashing_the_same_images(runtime, monkeypatch, change, grant):
    import scripts.review_original_procurement as review
    from services import listing_sequence
    from services.work_lifecycle import WorkLifecycleError

    selected = _other_review(runtime)
    target = selected["candidates"][0]["request_id"]
    store, service = runtime[2], runtime[4]
    listing_sequence.submit(service, OWNER, three_turns(), SOURCE)
    frozen = read(runtime, "text", OWNER, ORIGINAL)
    canonical = review._validated_turn_hash
    calls = []

    def calculate(turn):
        calls.append(turn["client_request_id"])
        if len(calls) == 1:
            marker = make_turn(target if change == "same-request" else "other-reading",
                               ref="product-work-v1:" + "d" * 64)
            marker["product_work"]["step_ref"] = "auxiliary"
            service.submit(OWNER, marker, source=SOURCE)
            if change == "replaced-input":
                wrong = store.save_input(make_turn("other"))
                (store.input_dir / wrong).replace(store.input_dir / frozen["_listing_inputs"][0])
            if change == "changed-series":
                frozen["_listing_series"][-1][1] = "f" * 64
                update_receipt(runtime, "text", OWNER, ORIGINAL, _listing_series=frozen["_listing_series"])
            if change == "orphan":
                store.save_input(make_turn(target))
        return canonical(turn)

    monkeypatch.setattr(review, "_validated_turn_hash", calculate)
    if change == "unrelated":
        assert review.review_intake(store.path, selected, apply=grant)["state"] == ("reviewed" if grant else "inspected")
        assert calls == [turn["client_request_id"] for turn in three_turns()]
    else:
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review.review_intake(store.path, selected, apply=grant)
        assert not service.read_original_procurement(OWNER, target)
    assert calls


@pytest.mark.parametrize("change", ["same", "altered-image", "invalid-data", "not-private"])
def test_original_review_reads_large_frozen_turns_without_changing_the_accepted_images(runtime, change):
    import base64
    import json
    from scripts.review_original_procurement import review_intake
    from services import listing_sequence
    from services.task_store import _pack
    from services.work_lifecycle import WorkLifecycleError

    selection = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    turns = three_turns()
    for index, turn in enumerate(turns):
        content = turn["messages"][0]["content"]
        prompt = json.loads(content[0]["text"])
        prompt["note"] = '商品 · фото 🎈 "原图"'
        content[0]["text"] = json.dumps(prompt, ensure_ascii=False)
        content[2]["image_url"]["url"] = "data:image/jpeg;base64," + base64.b64encode(
            bytes([index]) * (256 * 1024 + index)).decode("ascii")
    listing_sequence.submit(service, OWNER, turns, SOURCE)
    head = read(runtime, "text", OWNER, ORIGINAL)
    name = head["_listing_inputs"][0]
    path = store.input_dir / name
    assert path.read_bytes().startswith(b"\x1f\x8b")
    assert store.load_input(name) == turns[1]
    if change == "same":
        assert review_intake(store.path, selection, apply=True)["reviewed"] == selection["candidates"]
    else:
        if change == "not-private":
            path.chmod(0o644)
        else:
            image = turns[1]["messages"][0]["content"][2]["image_url"]
            image["url"] = image["url"][:-4] + ("AA==" if change == "altered-image" else "%%%!")
            path.write_text(json.dumps(_pack(turns[1]), ensure_ascii=False), encoding="utf-8")
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selection, apply=True)
    assert not read(runtime, "text", OWNER, selection["candidates"][0]["request_id"])
    assert read(runtime, "text", OWNER, ORIGINAL) == head


@pytest.mark.parametrize("kind", ["staged", "registered", "activated", "program", "prefix", "completed"])
def test_later_unrelated_frozen_inputs_are_not_orphans(runtime, kind):
    from scripts.review_original_procurement import review_intake
    from services import listing_program, listing_sequence, listing_program_adoption
    from test.test_listing_program import PLAN
    from test.test_listing_program_adoption import saved_prefix
    selection = _other_review(runtime)
    store, service = runtime[2], runtime[4]
    if kind == "program":
        listing_program.prepare(store, OWNER, PLAN)
    elif kind == "completed":
        from test.test_listing_program import _finish_original_program, rules
        key = _finish_original_program(runtime)
        assert listing_program.advance_one(service, runtime[5], key, rules)
    elif kind == "prefix":
        plan, engine = saved_prefix(runtime, count=1, queued=True)
        listing_program_adoption.adopt(store, OWNER, plan, engine)
    elif kind == "registered":
        listing_sequence.submit(service, OWNER, three_turns(), SOURCE)
    else:
        staged = listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
        if kind == "activated":
            listing_sequence.activate(service, OWNER, staged, SOURCE)
    assert review_intake(store.path, selection, apply=True) == {"state": "reviewed", "reviewed": selection["candidates"]}
    assert not read(runtime, "text", OWNER, selection["candidates"][0]["request_id"])


@pytest.mark.parametrize("fault", ["ok", "two", "absent", "owner", "index", "cursor", "step", "changed-file",
                                   "late-change"])
def test_original_review_follows_consumed_templates_only_by_their_exact_committed_turn(runtime, fault, monkeypatch):
    from scripts import review_original_procurement as review
    from services import listing_sequence
    from services.work_lifecycle import WorkLifecycleError
    selection = _other_review(runtime)
    store, service, pool = runtime[2], runtime[4], runtime[3]
    staged = listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
    listing_sequence.activate(service, OWNER, staged, SOURCE)
    templates = read(runtime, "text", OWNER, ORIGINAL)["_listing_inputs"]
    series_answer(runtime, pool.claim_next())
    listing_sequence.advance(service)
    assert not (store.input_dir / templates[0]).exists()
    second = read(runtime, "text", OWNER, PRIOR)
    assert second["_listing_index"] == 1
    if fault == "two":
        series_answer(runtime, pool.claim_next())
        listing_sequence.advance(service)
        assert not (store.input_dir / templates[1]).exists()
    if fault in ("ok", "two"):
        assert review.review_intake(store.path, selection, apply=True)["state"] == "reviewed"
        return
    if fault == "absent":
        (store.input_dir / templates[1]).unlink()
    elif fault == "owner":
        update_receipt(runtime, "text", OWNER, PRIOR, _listing_first="another-first")
    elif fault == "index":
        update_receipt(runtime, "text", OWNER, PRIOR, _listing_index=True)
    elif fault == "cursor":
        update_receipt(runtime, "text", OWNER, ORIGINAL, parent_message_id="other-response")
    elif fault == "step":
        update_receipt(runtime, "text", OWNER, PRIOR, _product_work={**second["_product_work"], "step_ref": "wrong"})
    elif fault == "changed-file":
        with store.connect() as db:
            db.execute("UPDATE requests SET request_hash='stale' WHERE owner=? AND id=?", (OWNER, PRIOR))
    else:
        original = review.arm_scope
        def change(store, db, permit):
            ticket = original(store, db, permit)
            db.execute("UPDATE requests SET request_hash='stale' WHERE owner=? AND id=?", (OWNER, PRIOR))
            return ticket
        monkeypatch.setattr(review, "arm_scope", change)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selection, apply=True)
    assert not read(runtime, "text", OWNER, selection["candidates"][0]["request_id"])


@pytest.mark.parametrize("kind", ["staged", "registered", "program"])
@pytest.mark.parametrize("fault", ["request", "step", "product", "wrong-input", "unlinked", "missing"])
def test_frozen_inputs_do_not_hide_originals_or_mismatched_files(runtime, kind, fault):
    from scripts.review_original_procurement import review_intake
    from services import listing_program, listing_sequence
    from services.original_procurement import _scope_key
    from services.work_lifecycle import WorkLifecycleError
    from test.test_listing_program import PLAN
    selection = _other_review(runtime, conflicting=fault)
    store, service = runtime[2], runtime[4]
    if kind == "program":
        listing_program.prepare(store, OWNER, PLAN)
        with store.connect() as db:
            name = store.runtime(db, listing_program._PROGRAM + listing_program._name(OWNER, PRODUCT))["input"]
    elif kind == "staged":
        listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
        with store.connect() as db:
            name = store.runtime(db, _scope_key(ORIGINAL))["inputs"][1]
    else:
        listing_sequence.submit(service, OWNER, three_turns(), SOURCE)
        name = read(runtime, "text", OWNER, ORIGINAL)["_listing_inputs"][0]
    if fault == "wrong-input":
        (store.input_dir / store.save_input(make_turn("other"))).replace(store.input_dir / name)
    if fault == "unlinked":
        store.save_input(make_turn("other"))
    if fault == "missing":
        (store.input_dir / name).unlink()
    scope = _scope_key(selection["candidates"][0]["request_id"])
    with store.connect() as db:
        before = store.runtime(db, scope)
        if fault == "request" and kind in ("staged", "program"):
            assert before["state"] == ("series_child" if kind == "staged" else "program_turn")
        else:
            assert before is None
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review_intake(store.path, selection, apply=True)
    with store.connect() as db:
        assert store.runtime(db, scope) == before


def _fresh_review(tmp_path, store, selection, *, apply=False, window=False):
    """Run the installed command in a clean process, never using the live singletons from this test."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    env = {**os.environ, "HOME": str(tmp_path), "TMPDIR": tempfile.gettempdir(),
           "PROVIDER_DATA_DIR": str(tmp_path / "unrelated-data")}
    # Fail before any singleton could connect to an account, load storage
    # configuration or start polling this database.
    probe = """
import runpy, sys
for name in ("account_service", "image_task_service", "text_task_service", "config", "pool_admission"):
    sys.modules["services." + name] = None
runpy.run_module("scripts.review_original_procurement", run_name="__main__")
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe, "--database", str(store.path),
                             *(["--media-window"] if window else []), *(["--apply"] if apply else [])],
                            cwd=Path(__file__).resolve().parents[1], env=env, input=json.dumps(selection),
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr[-400:]
    assert not (tmp_path / "unrelated-data").exists()
    return json.loads(result.stdout)


def test_media_window_command_reloads_the_same_inputs_after_process_exit(runtime, tmp_path):
    from services import listing_sequence
    store, service = runtime[2], runtime[4]
    original = _other_review(runtime)
    original.pop("review")
    listing_sequence.prepare(service, OWNER, three_turns(), SOURCE)
    first = _fresh_review(tmp_path, store, {**original, "checked": []}, window=True)
    assert first["state"] == "checking" and len(first["checked"]) == 1
    assert set(first) == {"state", "count", "checked", "review"}
    recorded = dict(original, review=first["review"], checked=first["checked"])
    assert _fresh_review(tmp_path, store, recorded, window=True) == {
        "state": "inspected", "review": first["review"], "count": 1}
    assert _fresh_review(tmp_path, store, recorded, apply=True, window=True) == {
        "state": "reviewed", "reviewed": original["candidates"]}


def test_review_finishes_one_complete_group_per_elapsed_window_and_checks_a_new_owner(runtime, monkeypatch):
    import scripts.review_original_procurement as review
    from services import listing_sequence
    from types import SimpleNamespace
    from uuid import uuid4

    selected = _other_review(runtime)
    store, service = runtime[2], runtime[4]

    def queue():
        turns, ref, job = three_turns(), "product-work-v1:" + uuid4().hex * 2, str(uuid4())
        for body in turns:
            body["product_work"]["product_ref"] = ref
            body["product_work"]["step_ref"] = body["product_work"]["step_ref"].replace(JOB, job)
            body["client_conversation_id"] = "direct-listing-product:" + ref
            body["client_request_id"] = str(uuid4())
        listing_sequence.prepare(service, OWNER, turns, SOURCE)

    queue()
    queue()
    clock = iter(range(0, 2000, 50))
    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    tokens = []
    for _ in range(2):
        page = review.review_intake(store.path, selected, media_window=tokens)
        assert page["state"] == "checking" and len(page["checked"]) == 1
        tokens.extend(page["checked"])
    assert len(set(tokens)) == 2
    assert review.review_intake(store.path, selected, media_window=tokens)["state"] == "inspected"
    queue()
    assert review.review_intake(store.path, selected, media_window=tokens)["state"] == "checking"
    # Replacing or introducing work before grant must cause a physical read.
    captured = []
    checked = review._validated_turn_hash

    def record(turn):
        captured.append(turn["client_request_id"])
        return checked(turn)

    monkeypatch.setattr(review, "_validated_turn_hash", record)
    assert review.review_intake(store.path, selected, apply=True, media_window=tokens)["state"] == "reviewed"
    assert len(captured) == 3


@pytest.mark.parametrize("previous", [False, True])
def test_review_is_a_single_json_result_and_never_boots_the_pool(runtime, http, monkeypatch, tmp_path, previous):
    body, selection = reviewed_selection(runtime, previous=previous)
    store, admission = runtime[2:4]
    wake = Mock()
    monkeypatch.setattr(admission, "wake", wake)
    fresh = _fresh_review(tmp_path, store, {k: v for k, v in selection.items() if k != "review"})
    assert fresh == {"state": "inspected", "count": 1, "review": selection["review"]}
    assert http.get().status_code == 404
    assert _fresh_review(tmp_path, store, selection, apply=True) == {
        "state": "reviewed", "reviewed": selection["candidates"]}
    assert http.get().json()["state"] == "reviewed"
    assert read(runtime, "text", OWNER, ORIGINAL) is None
    wake.assert_not_called()
    assert http(body).status_code == 200
    assert http.get().status_code == 404
    assert wake.call_count == 1


def _reject_contradictory_child(store, selection, kind, owner, rid, state, child, monkeypatch, fault):
    import scripts.review_original_procurement as review
    from services.original_procurement import _scope_key
    from services.work_lifecycle import WorkLifecycleError

    def damage(db):
        if fault == "canonical-alias":
            root = store.read_receipt(db, kind, owner, rid)
            (store.input_dir / root["_completion"]["prepared_input"]).unlink()
            root["_completion"]["prepared_input"] = child["_input_ref"]
            store.write_receipt(db, kind, owner, rid, root)
        else:
            child["_completion_of"] = "unrelated-receipt"
            store.write_receipt(db, kind, owner, state["replacement_id"], child)

    if fault == "changed-after-scan":
        arm = review.arm_scope
        def change(s, db, permit):
            ticket = arm(s, db, permit)
            damage(db)
            return ticket
        monkeypatch.setattr(review, "arm_scope", change)
    else:
        with store.transaction() as db:
            damage(db)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selection, apply=True)
    with store.connect() as db:
        assert store.runtime(db, _scope_key(selection["candidates"][0]["request_id"])) is None


@pytest.mark.parametrize("stage", ["prepared", "committed", "changed", "wrong-id",
                                   "other-root", "changed-after-scan", "canonical-alias"])
def test_review_separates_text_completion_from_missing_procurement(completion_fixture, monkeypatch, stage):
    from scripts.review_original_procurement import review_intake
    from services.work_lifecycle import WorkLifecycleError
    from test.test_generation_completion import start, row

    service, admission, _ = completion_fixture
    store = service.store
    _, selection = reviewed_selection((admission.clock, None, store, admission, service.text, service.images))
    with monkeypatch.context() as hold:
        hold.setattr(service.text, "submit", Mock(side_effect=RuntimeError("registration interrupted")))
        with pytest.raises(RuntimeError, match="registration interrupted"):
            start(service)
    state = row(service)["_completion"]
    body = store.load_input(state["prepared_input"])
    if stage in ("committed", "other-root", "changed-after-scan", "canonical-alias"):
        admission.clock.now += 31
        start(service)
        child = row(service, request_id=state["replacement_id"])
        assert child["_input_ref"] != state["prepared_input"] and store.load_input(child["_input_ref"]) == body
        if stage != "committed":
            _reject_contradictory_child(store, selection, "text", "owner", "old-0", state, child, monkeypatch, stage)
            return
    if stage in ("changed", "wrong-id"):
        if stage == "changed":
            body["messages"][0]["content"] += " altered"
        else:
            body["client_request_id"] = ORIGINAL
        old = state["prepared_input"]
        with store.transaction() as db:
            receipt = store.read_receipt(db, "text", "owner", "old-0")
            receipt["_completion"]["prepared_input"] = store.save_input(body)
            store.write_receipt(db, "text", "owner", "old-0", receipt)
        (store.input_dir / old).unlink()
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selection, apply=True)
        return
    assert review_intake(store.path, selection, apply=True)["state"] == "reviewed"


@pytest.mark.parametrize("stage", ["prepared", "committed", "changed", "wrong-owner",
                                   "other-root", "changed-after-scan", "canonical-alias"])
def test_review_separates_image_quota_completion_from_missing_procurement(tmp_path, monkeypatch, stage):
    from scripts.review_original_procurement import review_intake
    from services.work_lifecycle import WorkLifecycleError
    from test.test_image_quota_successor import _quota_fixture

    text, admission, images, service, admin, *_ = _quota_fixture(tmp_path, monkeypatch, legacy_turns=0)
    store = text.store
    _, selection = reviewed_selection((admission.clock, None, store, admission, text, images))
    with monkeypatch.context() as hold:
        hold.setattr(images, "_submit", Mock(side_effect=RuntimeError("registration interrupted")))
        with pytest.raises(RuntimeError, match="registration interrupted"):
            service.quota_failover(admin, "legacy-2344", continue_on_quota=True)
    with store.connect() as db:
        root = store.read_receipt(db, "image", "admin", "legacy-2344")
    state = root["_completion"]
    body = store.load_input(state["prepared_input"])
    if stage in ("committed", "other-root", "changed-after-scan", "canonical-alias"):
        service.quota_failover(admin, "legacy-2344", continue_on_quota=True)
        with store.connect() as db:
            child = store.read_receipt(db, "image", "admin", state["replacement_id"])
        assert child["_input_ref"] != state["prepared_input"] and store.load_input(child["_input_ref"]) == body
        if stage != "committed":
            _reject_contradictory_child(store, selection, "image", "admin", "legacy-2344", state, child, monkeypatch, stage)
            return
    if stage in ("changed", "wrong-owner"):
        if stage == "changed":
            body["payload"]["prompt"] = "different"
        else:
            body["identity"]["id"] = "other"
        old = state["prepared_input"]
        state["prepared_input"] = store.save_input(body)
        with store.transaction() as db:
            store.write_receipt(db, "image", "admin", "legacy-2344", root)
        (store.input_dir / old).unlink()
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selection, apply=True)
        return
    assert review_intake(store.path, selection, apply=True)["state"] == "reviewed"


@pytest.mark.parametrize("registered", [False, True])
def test_review_verifies_an_unrelated_same_chat_image_input(completion_fixture, registered, monkeypatch):
    from scripts.review_original_procurement import review_intake
    from test.test_generation_completion import _automatic_image, patch_row, row
    service, admission, _ = completion_fixture
    clock, store = admission.clock, service.store
    rid = "image-generic"
    _automatic_image(service, clock, rid, registered=False)
    patch_row(service, "image", rid, status="error", error_code="RESULT_UNRECOVERABLE", upstream_outcome="failed",
              upstream_unfinished=False, _executing=False, _turn_reserved=False, recovery_claim_id=None,
              _completion_read_at=clock.now, _retry_cursor={"conversation_id": "original-image-generic",
                  "request_message_id": "exact-image-generic", "retry_parent_message_id": "last-saved",
                  "observed_at": clock.now},
              _completion={"state": "checking_original", "started_at": clock.now - 2000,
                           "allow_unconfirmed_retry": True, "max_extra_requests": 1, "next_at": 0})
    _, selection = reviewed_selection((clock, None, store, admission, service.text, service.images))
    with monkeypatch.context() as hold:
        hold.setattr(service.images, "_submit", Mock(side_effect=RuntimeError("registration interrupted")))
        with pytest.raises(RuntimeError, match="registration interrupted"):
            service.advance("image", "owner", rid)
    state = row(service, "image", rid)["_completion"]
    if registered:
        clock.now += 31
        service.advance("image", "owner", rid)
        assert row(service, "image", state["replacement_id"])["_input_ref"] != state["prepared_input"]
    assert review_intake(store.path, selection, apply=True)["state"] == "reviewed"


@pytest.mark.parametrize("change", ["none", "owner", "attempt", "hash", "prompt", "duplicate"])
def test_review_matches_only_one_proven_previous_quota_input(tmp_path, monkeypatch, change):
    import os
    from scripts.review_original_procurement import review_intake
    from services.work_lifecycle import WorkLifecycleError
    from test.test_image_quota_successor import _rotation

    service, admission, _, receipt, _, admin = _rotation(tmp_path, monkeypatch)
    store = service.store
    rt = (admission.clock, None, store, admission, service.text, service.images)
    _, selection = reviewed_selection(rt)
    for rid in ("earlier", "later"):
        update_receipt(rt, "text", OWNER, rid, status="cancelled")
    first = service.quota_failover(admin, "legacy-2344", continue_on_quota=True)["attempt_id"]
    old_name = receipt("legacy-2344")["_completion"]["prepared_input"]
    claim = admission.claim_next()
    assert claim and claim.request_id == first
    admission.execute(claim)
    service.process_one()
    assert receipt("legacy-2344")["_completion"]["prepared_input"] != old_name
    body = store.load_input(old_name)
    assert body == store.load_input(receipt(first)["_input_ref"])
    marker = body["payload"]["_image_quota_failover"]
    if change == "owner":
        body["identity"]["id"] = "other-owner"
    elif change == "attempt":
        marker["replacement_id"] = "other-child"
    elif change == "hash":
        marker["original_request_hash"] = "0" * 64
    elif change == "prompt":
        body["payload"]["prompt"] = "modified"
    if change != "none":
        if change != "duplicate":
            (store.input_dir / old_name).unlink()
        store.save_input(body)
    # The fixture's clock differs from the filesystem clock. All inputs
    # must be rechecked even if the review began before the first refusal.
    stamp = selection["candidates"][0]["prepared_at_ms"] / 1000 + 1
    for path in store.input_dir.glob("*.json"):
        os.utime(path, (stamp, stamp))
    if change == "none":
        assert _fresh_review(tmp_path, store, selection, apply=True)["state"] == "reviewed"
    else:
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selection, apply=True)


@pytest.mark.parametrize("damage", [None, "registered", "wrong-child", "id", "image", "product", "owner"])
def test_review_checks_retired_image_preparation_against_the_canonical_source(runtime, damage):
    from scripts.review_original_procurement import review_intake
    from services.image_task_service import _request_hash
    from services import retired_image_handoff as handoff
    from services.work_lifecycle import WorkLifecycleError

    store = runtime[2]
    _, selection = reviewed_selection(runtime)
    payload = {"prompt": "stored prompt", "_product_work": {
        "product_ref": "product-work-v1:" + "d" * 64, "step_ref": "main-image"}}
    if damage == "product":
        payload["_product_work"]["product_ref"] = selection["candidates"][0]["product_ref"]
    body = {"payload": payload, "identity": {"id": OWNER}, "mode": "generation"}
    root = {"owner_id": OWNER, "id": "queued", "_source": SOURCE, "status": "queued",
            "created_at": runtime[0].now, "_input_ref": store.save_input(body),
            "request_hash": _request_hash(body["mode"], payload)}
    prepared = handoff.prepared_body(body, root, "retired-image-" + "c" * 32)
    if damage == "id":
        prepared["payload"][handoff.FIELD]["original_id"] = "another"
    if damage == "image":
        prepared["payload"]["prompt"] = "changed"
    if damage == "owner":
        prepared["identity"]["id"] = "another"
    root[handoff.ROOT_FIELD] = {**prepared["payload"][handoff.FIELD], "prepared_input": store.save_input(prepared)}
    with store.transaction() as db:
        root["_sequence"] = store.next_sequence(db)
        if damage in ("registered", "wrong-child"):
            root[handoff.ROOT_FIELD]["registered"] = True
            marker = prepared["payload"][handoff.FIELD]
            child_id = marker["attempt_id"]
            stored = {**prepared, "mode": "edit"} if damage == "wrong-child" else prepared
            child = {"owner_id": OWNER, "id": child_id, "_source": SOURCE, "status": "queued",
                     "created_at": runtime[0].now, "_input_ref": store.save_input(stored),
                     "request_hash": _request_hash(stored["mode"], stored["payload"]),
                     handoff.FIELD: marker, "_sequence": store.next_sequence(db)}
            store.write_receipt(db, "image", OWNER, child_id, child)
        store.write_receipt(db, "image", OWNER, "queued", root)
    if damage not in (None, "registered"):
        with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
            review_intake(store.path, selection, apply=True)
    else:
        assert review_intake(store.path, selection, apply=True)["state"] == "reviewed"


def test_original_review_detects_an_input_created_after_the_ledger_scan(runtime, monkeypatch):
    import scripts.review_original_procurement as review
    from services.work_lifecycle import WorkLifecycleError
    _, selection = reviewed_selection(runtime)
    store, original = runtime[2], review.review_scope
    injected = []

    def change(*args):
        proposal = original(*args)
        if not injected:
            injected.append(store.save_input(make_turn()))
        return proposal

    monkeypatch.setattr(review, "review_scope", change)
    with pytest.raises(WorkLifecycleError, match="PROCUREMENT_ORIGINAL_UNPROVEN"):
        review.review_intake(store.path, selection, apply=True)
    assert injected and not runtime[4].read_original_procurement(OWNER, ORIGINAL)


def test_consumed_one_use_permission_preserves_the_admitted_request_in_the_program(runtime):
    from services.listing_program import _sources
    from services.listing_program_adoption import _inputs, adopt
    from services.original_procurement import _scope_key
    from test.test_listing_program import PLAN, rules
    from scripts.review_original_procurement import review_intake
    from services.original_procurement import _input_identity, request_proposal

    store, service = runtime[2], runtime[4]
    first, _ = reviewed_selection(runtime)
    turn = _inputs(PLAN, PLAN["procurement_turns"][0], rules("next", {"receipts": []})["step"],
                   _sources(PLAN["media"]), None)
    item = request_proposal(_input_identity(turn), None, first["prepared_at_ms"])
    envelope = {"owner": OWNER, "candidates": [item]}
    envelope["review"] = review_intake(store.path, envelope)["review"]
    review_intake(store.path, envelope, apply=True)
    result = service.admit_original_procurement(OWNER, turn, source=SOURCE, previous_id=None,
                                                prepared_at_ms=first["prepared_at_ms"])
    assert result["status"] == "queued"
    before = read(runtime, "text", OWNER, ORIGINAL)
    assert not service.read_original_procurement(OWNER, ORIGINAL)
    accepted = adopt(store, OWNER, PLAN, rules)
    assert accepted["adopted_first"] is True and accepted["steps"][0]["request_id"] == ORIGINAL
    assert read(runtime, "text", OWNER, ORIGINAL) == {**before, "_listing_program": ORIGINAL}
    with store.connect() as db:
        assert store.runtime(db, _scope_key(ORIGINAL)) == {"request_id": ORIGINAL, "state": "consumed"}
        assert db.execute("SELECT count(*) FROM requests WHERE id=?", (ORIGINAL,)).fetchone() == (1,)


def test_file_creation_cannot_cross_the_original_decision_commit(runtime, monkeypatch):
    import threading
    from contextlib import contextmanager
    import scripts.review_original_procurement as review
    from services.task_store import TaskStore

    _, selected = reviewed_selection(runtime)
    store = runtime[2]
    reader = TaskStore(store.path)
    gate = TaskStore.input_directory
    started, entered = threading.Event(), threading.Event()

    @contextmanager
    def guard(self, **kwargs):
        if self is reader:
            started.set()
        with gate(self, **kwargs) as directory:
            if self is reader:
                entered.set()
            if kwargs.get("review"):
                workers.append(executor.submit(reader.save_input, make_turn("concurrent")))
                assert started.wait(3) and not entered.wait(0.05)
            yield directory
            if kwargs.get("review"):
                assert not entered.is_set()

    workers = []
    monkeypatch.setattr(TaskStore, "input_directory", guard)
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert review.review_intake(store.path, selected, apply=True)["state"] == "reviewed"
        assert len(workers) == 1 and workers[0].result(timeout=3) and entered.is_set()
