"""Temporary program material is owned by exactly one acknowledged delivery."""
import os
import pytest

from services import listing_program as program
from services.work_lifecycle import WorkLifecycleError
from test import test_listing_program as listing
from test.test_original_procurement_intake import OWNER, PRODUCT, FAIR, ORIGINAL, _series_controls, series_answer
from test.test_product_work_admission import runtime, receipt, update_receipt


def prepared(rt, *, close=True):
    store = rt[2]
    token = listing.begin(rt)["activation_id"]
    for stage in listing.STEPS:
        turn = listing.next_turn(rt)
        if stage == "image":
            image = turn.request_id
            listing.image_answer(rt, turn)
        else:
            series_answer(rt, turn)
    assert listing.next_turn(rt) is None
    service, caller = _series_controls(rt)
    key = program._name(OWNER, PRODUCT)
    if close:
        program.ListingExecutor(rt[4], rt[5], None)
        with store.transaction() as db:
            parent = store.runtime(db, key)
            assert parent["state"] == "closing" and parent["archive_keys"]
            for name in parent["archive_keys"]:
                target = store.runtime(db, name)
                target["archive"]["status"] = "confirmed"
                store.set_runtime(db, name, target)
                service.archive_confirmed(db, target)
    args = dict(program_id=ORIGINAL, activation_id=token, fairness=FAIR, version=1,
                origin=dict(source_job_id=listing.JOB, source_run_id=listing.PRIOR, source_payload_hash="b" * 64),
                state="completed", originals=[listing.SHA])
    return store, service, caller, key, image, args


def release(store, args):
    from services.listing_delivery import release_material
    return release_material(store, OWNER, PRODUCT, **args)


def test_only_a_store_acknowledgment_releases_local_copies_preserving_the_original(runtime):
    store, service, caller, key, image, args = prepared(runtime)
    proof = program.certificate(store, OWNER, PRODUCT)
    unrelated = store.save_input({"keep": "unrelated"})
    executor = program.ListingExecutor(runtime[4], runtime[5], None)
    assert executor.share_one_answer()
    assert program.certificate(store, OWNER, PRODUCT) == proof
    assert program.asset_bytes(store, OWNER, PRODUCT, image) == b"output"
    assert any((store.input_dir / p).name != unrelated for p in store.input_dir.iterdir())
    result = release(store, args)
    assert result == {"program_id": ORIGINAL, "product_ref": PRODUCT, "released": True}
    assert release(store, args) == result
    assert {p.name for p in store.input_dir.iterdir()} == {unrelated}
    assert store.load_input(unrelated) == {"keep": "unrelated"}
    assert program.asset_bytes(store, OWNER, PRODUCT, image, True) == listing.IMAGE
    for operation in (lambda: program.certificate(store, OWNER, PRODUCT),
                      lambda: program.asset_bytes(store, OWNER, PRODUCT, image)):
        with pytest.raises(WorkLifecycleError, match="LISTING_PROGRAM_MATERIAL_RELEASED"):
            operation()
    with store.connect() as db:
        parent = store.runtime(db, key)
        assert parent["state"] == "completed" and not parent["slot_held"]
        for member in parent["members"]:
            row = store.read_receipt(db, member["kind"], OWNER, member["request_id"])
            if member["kind"] == "text":
                assert row["status"] == "succeeded" and not row.get("content") and row["conversation_id"]
            else:
                assert row["status"] == "success" and not any(i.get("revised_prompt") for i in row["data"])
    status = service.get(caller, PRODUCT)
    assert status["state"] == "completed" and status["blocked_reasons"] == []
    with pytest.raises(WorkLifecycleError):
        service.resume(caller, PRODUCT, 1)
    assert runtime[3].claim_next() is None
    # Delayed compaction notices must not reopen or read already removed files.
    from services.listing_media import share_saved
    assert share_saved(store, ("image", OWNER, image)) == ("not_applicable", 0)


@pytest.mark.parametrize("bad", ["activation", "program", "organization", "root", "subject", "version",
                                  "not_archived", "pending_archive", "lost_archive", "held", "late", "files", "asset", "missing", "outcome", "alias"])
def test_delivery_release_fails_closed_without_mutating_anything(runtime, bad):
    store, service, caller, key, image, args = prepared(runtime, close=bad != "not_archived")
    if bad == "activation":
        args["activation_id"] = "0" * 32
    if bad == "program":
        args["program_id"] = listing.PRIOR
    if bad in ("organization", "root", "subject"):
        field = {"organization": "organization_id", "root": "root_workflow_id", "subject": "subject_id"}[bad]
        args["fairness"] = {**FAIR, field: "other"}
    if bad == "version":
        args["version"] = 2
    if bad == "outcome":
        args["state"] = "skipped"
    if bad == "asset":
        args["originals"] = ["a" * 64]
    if bad == "missing":
        args["originals"] = []
    if bad == "held":
        with store.transaction() as db:
            parent = store.runtime(db, key)
            parent["slot_held"] = True
            store.set_runtime(db, key, parent)
    if bad in ("pending_archive", "lost_archive"):
        with store.transaction() as db:
            parent = store.runtime(db, key)
            if bad == "pending_archive":
                name = parent["archive_keys"][0]
                target = store.runtime(db, name)
                target["archive"]["status"] = "pending"
                store.set_runtime(db, name, target)
            else:
                parent["archive_keys"] = []
                store.set_runtime(db, key, parent)
    if bad == "late":
        update_receipt(runtime, "text", OWNER, ORIGINAL, _turn_reserved=True, _claim_id="pending")
    if bad in ("files", "alias"):
        with store.connect() as db:
            selected = store.runtime(db, program._PROGRAM + key)
        if bad == "files":
            path = store.input_dir / selected["input"]
            path.write_bytes(b"{}")
        else:
            os.link(store.input_dir / selected["output"], store.input_dir / "second.json")
    before = {p.name: p.read_bytes() for p in store.input_dir.iterdir()}
    saved = receipt(runtime, "text", OWNER, ORIGINAL)
    with pytest.raises((WorkLifecycleError, ValueError)):
        release(store, args)
    assert receipt(runtime, "text", OWNER, ORIGINAL) == saved
    assert before == {p.name: p.read_bytes() for p in store.input_dir.iterdir()}


def test_saved_snapshot_cannot_override_a_newer_pause(runtime):
    from services.listing_delivery import _snapshot, _save_release
    store, _, _, key, _, args = prepared(runtime)
    snapshot = _snapshot(store, OWNER, PRODUCT, args)
    saved = receipt(runtime, "text", OWNER, ORIGINAL)
    files = set(store.input_dir.iterdir())
    with store.transaction() as db:
        parent = store.runtime(db, key)
        parent["admission_control"] = {"state": "paused", "version": 9, "slot_held": False}
        store.set_runtime(db, key, parent)
    with pytest.raises(WorkLifecycleError, match="LISTING_DELIVERY_CONFLICT"):
        _save_release(store, OWNER, PRODUCT, args, snapshot)
    assert set(store.input_dir.iterdir()) == files
    assert receipt(runtime, "text", OWNER, ORIGINAL) == saved


def test_reused_filename_after_interruption_never_removes_replacement(runtime, monkeypatch):
    store, _, _, _, _, args = prepared(runtime)
    def stop(name, **kwargs):
        raise OSError(str(name))
    with monkeypatch.context() as m:
        m.setattr(os, "unlink", stop)
        with pytest.raises(OSError) as error:
            release(store, args)
    name = store.input_dir / str(error.value)
    replacement = store.input_dir / store.save_input({"unrelated": True})
    os.replace(replacement, name)
    with pytest.raises(WorkLifecycleError, match="LISTING_DELIVERY_CONFLICT"):
        release(store, args)
    assert store.load_input(name.name) == {"unrelated": True}


def test_interrupted_cleanup_recovers_by_original_acknowledgment(runtime, monkeypatch):
    store, _, _, key, image, args = prepared(runtime)
    real = os.unlink
    count = 0
    def interrupt(*a, **k):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("interrupted")
        return real(*a, **k)
    with monkeypatch.context() as m:
        m.setattr(os, "unlink", interrupt)
        with pytest.raises(OSError):
            release(store, args)
    assert program.asset_bytes(store, OWNER, PRODUCT, image, True) == listing.IMAGE
    assert release(store, args)["released"]
    assert not list(store.input_dir.iterdir())
    assert runtime[3].claim_next() is None


def test_delivery_route_is_private_and_retries_preserve_the_same_image(runtime):
    from types import SimpleNamespace
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient
    from api.listing_programs import install_listing_routes
    store, _, _, _, rid, args = prepared(runtime)
    identity = {"id": OWNER, "role": "admin"}
    router = APIRouter()
    install_listing_routes(router, SimpleNamespace(store=store, admission=SimpleNamespace(listing_executor=object())),
                           lambda *_: (identity, None))
    app = FastAPI()
    app.include_router(router)
    url = "/api/product-programs/" + PRODUCT
    headers = {"x-workbench-consumer": "listing"}
    with TestClient(app) as client:
        assert client.post(url + "/delivered", json=args).status_code == 403
        assert client.post(url + "/delivered", headers={"x-workbench-consumer":"content"}, json=args).status_code == 403
        assert client.post(url + "/delivered", headers=headers, json={**args, "path": "other"}).status_code == 422
        wrong = {**args, "origin": {**args["origin"], "source_run_id": listing.JOB}}
        assert client.post(url + "/delivered", headers=headers, json=wrong).status_code == 409
        assert client.get(url + "/result", headers=headers).status_code == 200
        for _ in range(2):
            response = client.post(url + "/delivered", headers=headers, json=args)
            assert response.status_code == 200 and response.json()["released"] is True
            assert response.headers["cache-control"] == "private, no-store"
        assert client.get(url + "/result", headers=headers).status_code == 410
        assert client.get(url + "/images/" + rid, headers=headers).status_code == 410
        assert client.get(url + "/original-images/" + rid, headers=headers).content == listing.IMAGE
        assert client.get(url + "/original-images/no-match", headers=headers).status_code == 409
        assert client.get(url, headers=headers).json()["state"] == "completed"
