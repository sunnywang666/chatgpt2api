"""Only local request copies are retired. Saved replies still drive readback."""
import os

import pytest

from services import listing_media
from services.listing_program import ListingExecutor
from test.test_listing_program_adoption import _legacy_answered_batch
from test.test_original_procurement_intake import OWNER, PRODUCT, _series_controls, series_answer
from test.test_product_work_admission import runtime, receipt, update_receipt


def _closed(rt):
    store = rt[2]
    turns = _legacy_answered_batch(rt)
    series_answer(rt, rt[3].claim_next(), '{"result":"final"}')
    rows = [receipt(rt, "text", OWNER, t["client_request_id"]) for t in turns]
    for row in rows[1:]:
        assert listing_media.share_saved(store, ("text", OWNER, row["request_id"]))[0] == "shared"
    executor = ListingExecutor(rt[4], rt[5], None)
    service, caller = _series_controls(rt)
    result = service.close(caller, PRODUCT)
    assert result["state"] == "closing"
    key = rows[0]["_product_work_key"]
    with store.connect() as db:
        parent = store.runtime(db, key)
        children = [store.runtime(db, name) for name in parent["archive_keys"]]
    assert children and not executor.share_one_answer()

    def complete(db):
        for child in children:
            child["archive"]["status"] = "confirmed"
            store.set_runtime(db, child["key"], child)
            service.archive_confirmed(db, child)

    return service, caller, executor, complete, rows, [store.input_dir / row["_input_ref"] for row in rows]


def test_completed_reply_retires_local_inputs_only_after_commit_and_preserves_original_readback(runtime):
    service, caller, executor, complete, rows, paths = _closed(runtime)
    store = runtime[2]
    with pytest.raises(RuntimeError), store.transaction() as db:
        complete(db)
        raise RuntimeError("rollback")
    assert not executor.share_one_answer()
    assert all(p.exists() for p in paths)
    master = store.input_dir / ("d"*32 + ".bin")
    master.write_bytes(b"generated-original")
    unrelated = store.input_dir / store.save_input({"private": "other task"})
    with store.transaction() as db:
        complete(db)
        assert not executor.share_one_answer()
    assert executor._has_active_answer()
    assert executor.share_one_answer() and not executor.share_one_answer()
    assert not any(p.exists() for p in paths)
    assert master.read_bytes() == b"generated-original" and unrelated.exists()
    assert [receipt(runtime, "text", OWNER, r["request_id"]) for r in rows] == rows
    assert service.close(caller, PRODUCT)["state"] == "completed"
    assert service.resume(caller, PRODUCT, 1)["version"] == 2
    assert runtime[3].claim_next() is None


@pytest.mark.parametrize("change", ["paused", "reopened", "unknown", "other", "linked", "replaced", "inflight"])
def test_retirement_rechecks_the_whole_product_before_unlinking(runtime, change):
    service, caller, executor, complete, rows, paths = _closed(runtime)
    store = runtime[2]
    with store.transaction() as db:
        complete(db)
    if change == "paused":
        with store.transaction() as db:
            parent = store.runtime(db, rows[0]["_product_work_key"])
            parent["admission_control"]["state"] = "paused"
            store.set_runtime(db, parent["key"], parent)
    elif change == "reopened":
        service.resume(caller, PRODUCT, 1)
    elif change == "linked":
        os.link(paths[-1], store.input_dir / "second")
    elif change == "replaced":
        paths[-1].write_bytes(paths[0].read_bytes())
    else:
        fields = {"unknown": {"status": "unknown"}, "other": {"_product_work_key": "elsewhere"},
                  "inflight": {"_turn_reserved": True, "_claim_id": "pending"}}[change]
        update_receipt(runtime, "text", OWNER, rows[-1]["request_id"], **fields)
    executor.share_one_answer()
    assert all(p.exists() for p in paths)


def test_program_can_still_deliver_certificate_both_images_and_all_steps_after_input_retirement(runtime):
    from test import test_listing_program as listing
    from services import listing_program

    store = runtime[2]
    listing.begin(runtime)
    for stage in listing.STEPS:
        turn = listing.next_turn(runtime)
        if stage == "image":
            image = turn.request_id
            listing.image_answer(runtime, turn)
        else:
            series_answer(runtime, turn)
    assert listing.next_turn(runtime) is None
    proof = listing_program.certificate(store, OWNER, PRODUCT)
    service, caller = _series_controls(runtime)
    executor = ListingExecutor(runtime[4], runtime[5], None)
    key = listing_program._name(OWNER, PRODUCT)
    with store.transaction() as db:
        parent = store.runtime(db, key)
        assert parent["state"] == "closing" and parent["archive_keys"]
        paths = [store.input_dir / store.read_receipt(db, m["kind"], OWNER, m["request_id"])["_input_ref"]
                 for m in parent["members"]]
        for name in parent["archive_keys"]:
            target = store.runtime(db, name)
            target["archive"]["status"] = "confirmed"
            store.set_runtime(db, name, target)
            service.archive_confirmed(db, target)
    assert executor.share_one_answer()
    assert paths and not any(p.exists() for p in paths)
    assert listing_program.certificate(store, OWNER, PRODUCT) == proof
    assert listing_program.asset_bytes(store, OWNER, PRODUCT, image) == b"output"
    assert listing_program.asset_bytes(store, OWNER, PRODUCT, image, True) == listing.IMAGE
    assert service.get(caller, PRODUCT)["state"] == "completed"
    assert runtime[3].claim_next() is None


def test_interrupted_file_removal_keeps_source_readable_and_repeated_close_only_removes_the_rest(runtime, monkeypatch):
    service, caller, executor, complete, rows, paths = _closed(runtime)
    store = runtime[2]
    with store.transaction() as db:
        complete(db)
    unlink = os.unlink

    def interrupt(name, *, dir_fd=None):
        if name == paths[1].name:
            raise OSError("disk error")
        return unlink(name, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(listing_media.os, "unlink", interrupt)
        assert executor.share_one_answer()
    assert not paths[-1].exists()
    for path, row in zip(paths[:-1], rows[:-1]):
        assert store.load_input(path.name)["client_request_id"] == row["request_id"]
    assert service.close(caller, PRODUCT)["state"] == "completed"
    assert executor.share_one_answer()
    assert not any(p.exists() for p in paths)
    assert runtime[3].claim_next() is None


def test_file_retirement_yields_on_busy_directory_and_rechecks_a_late_resume(runtime, monkeypatch):
    service, caller, executor, complete, rows, paths = _closed(runtime)
    store = runtime[2]
    with store.transaction() as db:
        complete(db)
    with store.input_directory():
        assert not executor.share_one_answer()
    assert all(p.exists() for p in paths)
    verify = listing_media._verify

    def resume(*args):
        verify(*args)
        if args[3] == rows[-1]["request_id"]:
            assert service.resume(caller, PRODUCT, 1)["state"] == "active"

    monkeypatch.setattr(listing_media, "_verify", resume)
    assert executor.share_one_answer()
    assert service.get(caller, PRODUCT)["state"] == "active"
    assert all(p.exists() for p in paths)
    assert runtime[3].claim_next() is None
