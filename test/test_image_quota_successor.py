import copy
import json
from datetime import datetime, timezone
import pytest

from services.image_quota_successor import (
    FAILURE_REASON,
    excluded_account,
    eligible_original,
    is_successor,
    prepared_payload,
    registration_successor,
)
from services.generation_completion import GenerationCompletionService
from services.work_lifecycle import WorkLifecycleService


def root():
    return {
        "request_id": "original", "request_hash": "immutable-original", "owner_id": "owner",
        "status": "error", "error_code": "NO_IMAGE_GENERATED", "upstream_outcome": "failed",
        "upstream_unfinished": False, "_authoritative_failure_reason": FAILURE_REASON,
        "_submission_started": True, "provider_binding_id": "old-binding",
        "provider_account_identity": "old-account", "client_conversation_id": "old-client",
        "conversation_id": "old-conversation", "_product_work_key": "product-work",
        "_product_work": {"product_ref": "P", "step_ref": "image"}, "_source": "internal:listing",
    }


def child(original, *, sent=False, account="new-account"):
    replacement_id = "completion-child"
    payload = prepared_payload({"prompt": "persisted prompt", "model": "gpt-image-2"}, original, replacement_id)
    result = {
        "request_id": replacement_id, "owner_id": "owner", "_completion_of": "original",
        "_image_quota_failover": payload["_image_quota_failover"], "_product_work_key": "product-work",
        "_product_work": original["_product_work"], "_source": "internal:listing",
        "_submission_started": sent,
    }
    original["_completion"] = {"quota_failover": True, "replacement_id": replacement_id,
                               "max_extra_requests": 1, "selected_id": None}
    if sent:
        result.update(provider_account_identity=account, provider_binding_id="new-binding",
                      client_conversation_id="new-client", conversation_id="new-conversation")
    return result


def test_strict_terminal_only_derives_one_unbound_portable_generate_child():
    original = root()
    assert eligible_original(original)
    payload = prepared_payload({"prompt": "persisted prompt", "provider_binding_id": "forged"}, original, "completion-child")
    assert payload["prompt"] == "persisted prompt"
    assert not {"provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"} & payload.keys()
    assert payload["_image_quota_failover"]["excluded_account_identity"] == "old-account"
    original["upstream_unfinished"] = True
    assert not eligible_original(original)


def test_only_marked_child_can_cross_account_and_never_reuse_old_account():
    original = root()
    candidate = child(original)
    assert registration_successor(original, candidate)
    assert excluded_account(candidate) == "old-account"
    assert not is_successor(original, candidate, after_send=True)
    candidate = child(original, sent=True)
    assert is_successor(original, candidate, after_send=True)
    candidate["provider_account_identity"] = "old-account"
    assert not is_successor(original, candidate, after_send=True)


def test_unknown_or_ordinary_no_image_never_gets_a_quota_successor_marker():
    original = root()
    original["_authoritative_failure_reason"] = None
    assert not eligible_original(original)
    original = root()
    original.update(status="unknown", upstream_outcome="unknown")
    assert not eligible_original(original)


def test_image_receipt_id_is_accepted_as_the_durable_request_identity():
    original = root()
    original["id"] = original.pop("request_id")
    candidate = child(original, sent=True)
    candidate["id"] = candidate.pop("request_id")
    assert is_successor(original, candidate, after_send=True)


@pytest.mark.parametrize("changed", [None, "prompt", "image", "binding", "owner", "hash"])
def test_distinct_steps_only_match_when_frozen_image_inputs_and_identity_match(changed):
    from services.image_task_service import _request_hash
    from services.product_work import _same_frozen_image_attempt_input
    from services.retired_image_handoff import preceding_unsent_image

    parent = {"owner": "owner", "key": "work", "source": "internal:listing", "product_ref": "p"}
    base = {"prompt": "original image prompt", "model": "gpt-image-2", "retain_conversation": True,
            "provider_binding_id": "binding", "provider_account_identity": "account",
            "client_conversation_id": "client", "conversation_id": "chat", "parent_message_id": "answer",
            "images": [(b"synthetic-image", "source.png", "image/png")]}
    inputs, pairs = {}, []
    for rid, step in (("failed", "image-old"), ("queued", "image-new")):
        payload = {**copy.deepcopy(base), "_product_work": {"product_ref": "p", "step_ref": step}}
        inputs[rid] = {"mode": "edit", "payload": payload, "identity": {"id": "owner", "role": "admin",
                       "_trusted_source": "internal:listing"}}
        member = {"kind": "image", "owner": "owner", "request_id": rid, "step_ref": step}
        row = {"id": rid, "owner_id": "owner", "_input_ref": rid, "_product_work_key": "work",
               "_source": "internal:listing", "_product_work": payload["_product_work"], "mode": "edit",
               "request_hash": _request_hash("edit", payload), **{key: base[key] for key in (
                   "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id")}}
        pairs.append((member, row))

    pairs[0][1].update(status="error", error_code="RESULT_UNRECOVERABLE", upstream_outcome="not_submitted",
        upstream_unfinished=False, _submission_started=False, upstream_submission_started=False,
        _executing=False, _turn_reserved=False, _claim_id="old-claim", _claim_until=10.0,
        _sequence=1, parent_message_id="answer", request_message_id="local-preparation-id", recovery_retryable=True,
        last_recovery_failure={"type": "ImageGenerationError", "phase": "prepare_conversation"},
        _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"},
                             {"stage": "task_finished", "task_status": "error", "image_count": 0}])
    pairs[1][1].update(_sequence=2, parent_message_id="answer")

    if changed == "prompt":
        inputs["queued"]["payload"]["prompt"] = "changed"
    elif changed == "image":
        inputs["queued"]["payload"]["images"] = [(b"different-image", "source.png", "image/png")]
    elif changed == "binding":
        inputs["queued"]["payload"]["provider_binding_id"] = "other"
    elif changed == "owner":
        inputs["queued"]["identity"]["id"] = "other"
    elif changed == "hash":
        pairs[1][1]["request_hash"] = "changed"

    if changed in {"prompt", "image", "binding"}:
        payload = inputs["queued"]["payload"]
        pairs[1][1]["request_hash"] = _request_hash("edit", payload)
        pairs[1][1]["provider_binding_id"] = payload["provider_binding_id"]

    class Inputs:
        def load_input(self, ref):
            return inputs[ref]

    assert pairs[0][1]["request_hash"] != pairs[1][1]["request_hash"]
    assert _same_frozen_image_attempt_input(Inputs(), parent, *pairs[0], *pairs[1]) is (changed is None)
    assert preceding_unsent_image(Inputs(), parent, *pairs[0], *pairs[1], 20.0) is (changed is None)
    if changed is None:
        for damage in ({"_claim_until": 21.0}, {"_executing": True}, {"_submission_started": True},
                       {"upstream_outcome": "unknown"}, {"_pending_image_output": ["possible"]},
                       {"_recovery_paused": True}, {"last_recovery_failure": None},
                       {"_execution_timeline": [{"stage": "execution_claimed"}, {"stage": "send_call_started"}]}):
            prior = {**pairs[0][1], **damage}
            assert not preceding_unsent_image(Inputs(), parent, pairs[0][0], prior, *pairs[1], 20.0)


def test_retired_image_uses_only_the_local_result_origin(monkeypatch):
    from types import SimpleNamespace
    from fastapi import Request
    from api import support
    from services.retired_image_handoff import (
        _ACCENT_REQUIREMENTS, _COUNT_REQUIREMENTS, _OUTPUT_REQUIREMENTS, _REQUIRED, independent_main_image,
    )
    monkeypatch.setattr(support, "config", SimpleNamespace(base_url=""))
    prompt = {"task": "ecommerce_main_image", "title": "test", "facts": {},
              "requirements": [*sorted(_REQUIRED), min(_OUTPUT_REQUIREMENTS),
                               min(_COUNT_REQUIREMENTS), min(_ACCENT_REQUIREMENTS)]}
    payload = {"prompt": json.dumps(prompt), "retain_conversation": True,
               "images": [(b"ref", "source.png", "image/png")]}
    original = {"mode": "edit", "payload": payload}
    assert independent_main_image(original)
    for host in (b"content-account-pool", b"content-account-pool:80"):
        request = Request({"type": "http", "scheme": "http", "path": "/api/image-tasks",
                           "headers": [(b"host", host)], "query_string": b""})
        payload["base_url"] = support.resolve_image_base_url(request)
        assert payload["base_url"] == "http://" + host.decode()
        assert independent_main_image(original)
    for invalid in ("http://content-account-pool.invalid", "https://content-account-pool",
                    "http://content-account-pool@invalid", "http://content-account-pool:8080",
                    "http://content-account-pool/", "http://content-account-pool?u=1",
                    "http://content-account-pool#x", "http://content-account-pool\n", True, {}):
        payload["base_url"] = invalid
        assert not independent_main_image(original)


@pytest.mark.parametrize("mode", ["resume", "repeat", "live", "output", "sent", "unknown", "paused", "other", "stopped",
                                    "observed", "newer", "capacity", "capacity-stored", "capacity-started",
                                    "capacity-prior", "capacity-output", "capacity-pause", "capacity-other",
                                    "capacity-reason", "capacity-newer", "capacity-marker", "capacity-changed",
                                    "capacity-claimed", "capacity-sent", "capacity-unknown"])
def test_pool_resumes_only_an_unsent_retired_image_upload(mode, monkeypatch, tmp_path):
    test_retired_image_source_requires_exact_original_and_proved_history(
        None, "upload-" + mode, monkeypatch, tmp_path)


@pytest.mark.parametrize("mode", ["quota", "ready", "paused", "pending", "different-image"])
def test_pool_owns_review_move_after_a_legacy_image(mode, monkeypatch, tmp_path):
    test_retired_image_source_requires_exact_original_and_proved_history(
        None, "legacy-review-pool-" + mode, monkeypatch, tmp_path)


@pytest.mark.parametrize("damage", [None, "paused", "original_sent", "old_sent", "old_live",
                                    "missing_text", "old_other_prompt", "original_hash", "old_hash", "old_step",
                                    "revision", "missing_media", "trailing_prompt", "unproved_history",
                                    "original_claim", "original_unknown", "original_pending", "original_hold",
                                    "original_binding", "original_requested_account", "duplicate_member", "context_changed",
                                    "foreign_endpoint", "unexpected_control", "unproved_message", "observed_asset"])
@pytest.mark.parametrize("terminal", ["success", "unknown", "reserved-restart", "quota-resume", "expired-reserved", "missing-child", "stopped-resume", "refused-claim", "legacy-image-quota", "legacy-image-quota-review", "legacy-image-late-review", "legacy-image-late-review-refused", "legacy-image-late-review-twice", "legacy-image-paused-queued", "legacy-image-paused-sent", "legacy-image-restart", "legacy-image-wait", "legacy-image-child-unknown", "legacy-image-tamper", "legacy-image-reappear", "legacy-image-notsent", "legacy-image-notquota", "legacy-image-unknown", "legacy-image-paused", "legacy-image-stopped", "legacy-review-handoff", "legacy-review-format", "legacy-review-fair", "legacy-review-fair-mismatch", "legacy-review-http", "legacy-review-race", "legacy-review-paused", "legacy-review-after-pause", "legacy-review-submitted", "legacy-review-unknown", "legacy-review-target", "legacy-review-identity", "legacy-review-image", "legacy-review-lineage", "legacy-review-cursor", "legacy-review-copy", "legacy-review-copy-pre", "legacy-review-empty-ref", "legacy-review-injected", "legacy-review-root", "legacy-review-recover", "legacy-review-replay"])
def test_retired_image_source_requires_exact_original_and_proved_history(damage, terminal, monkeypatch, tmp_path):
    from contextlib import contextmanager
    import sqlite3
    from services.image_task_service import _request_hash
    from services.product_work import _key
    from services.retired_image_handoff import queued_source, reserve, _REQUIRED
    from services.text_task_service import TextTaskService

    owner = "owner"
    key = _key("internal:listing", owner, "product")
    fairness = {"organization_id": "org", "subject_id": "subject", "root_workflow_id": "root"} if terminal.startswith("legacy-review-fair") else None
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE requests(owner TEXT, id TEXT, request_hash TEXT, receipt TEXT)")
    db.execute("CREATE TABLE image_requests(task_key TEXT PRIMARY KEY, receipt TEXT NOT NULL)")
    inputs, receipts, members = {}, {}, []
    authority = {"provider_binding_id": "binding", "provider_account_identity": "account",
                 "client_conversation_id": "client", "conversation_id": "chat"}
    for index in range(2):
        rid, step = f"text-{index}", ("direct-listing.content.copy:synthetic" if (terminal.startswith("legacy-review-") or (terminal == "legacy-image-quota-review" or terminal.startswith("legacy-image-late-review"))) and index == 1 else f"text-step-{index}")
        work = {"product_ref": "product", "step_ref": step, **({"fairness": fairness} if fairness else {})}
        parent_cursor = None if index == 0 else "answer-0"
        body = {"client_request_id": rid, "client_conversation_id": "client", "product_work": work,
                "parent_message_id": parent_cursor, "messages": [{"role": "user", "content": "prompt"}]}
        digest = TextTaskService._submission_identity(owner, body)[1]
        row = {"request_id": rid, "owner_id": owner, "status": "succeeded", "upstream_outcome": "completed",
               "_submission_started": True, "_source": "internal:listing", "_product_work_key": key,
               "_product_work": work, "_input_ref": rid, "_sequence": index + 1, "request_message_id": f"request-{index}",
               "parent_message_id": f"answer-{index}", "content": f"saved-{index}", **authority}
        if parent_cursor:
            row["_submission_parent_message_id"] = parent_cursor
        db.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, digest, json.dumps(row)))
        inputs[rid], receipts[("text", rid)] = body, row
        members.append({"kind": "text", "owner": owner, "request_id": rid, "step_ref": step})
    prompt = {"task": "ecommerce_main_image", "title": "synthetic", "facts": {},
              "requirements": [*sorted(_REQUIRED), "Return one finished 1152x1536 main image.",
                  "when facts explicitly contain set_count, render it as a separate designed sticker near the product, not joined to the title",
                  "add smaller theme-adaptive foreground and midground accent elements for depth; they support rather than compete with the product"]}
    base = {"prompt": json.dumps(prompt), "model": "gpt-image-2", "retain_conversation": True,
            "parent_message_id": "answer-1", "images": [(b"synthetic", "source.png", "image/png")], **authority}
    if terminal.startswith("legacy-"):
        # The live internal route saves this even when the caller omitted it.
        base["base_url"] = "http://content-account-pool"
    for index, rid in enumerate(("old", "queued")):
        step = "image-old" if index == 0 else "image-new"
        work = {"product_ref": "product", "step_ref": step, **({"fairness": fairness} if fairness else {})}
        payload = {**copy.deepcopy(base), "_product_work": work}
        row = {"id": rid, "owner_id": owner, "mode": "edit", "_source": "internal:listing",
               "model": "gpt-image-2", "upstream_model": "", "size": "", "quality": "auto",
               "_product_work_key": key, "_product_work": work, "_input_ref": rid,
               "request_hash": _request_hash("edit", payload), "parent_message_id": "answer-1",
               "_sequence": index + 3, "_submission_started": False, "_turn_reserved": False,
               "upstream_unfinished": False, "binding_status": "bound", **authority}
        if index == 0:
            row.update(status="error", error_code="RESULT_UNRECOVERABLE", upstream_outcome="not_submitted",
                       upstream_submission_started=False, _executing=False, _claim_id="expired", _claim_until=10.0,
                       request_message_id="old-preparation-message",
                       recovery_retryable=True, last_recovery_failure={"type": "ImageGenerationError",
                       "phase": "prepare_conversation"}, _execution_timeline=[{"stage": "accepted"},
                       {"stage": "execution_claimed"}, {"stage": "pre_submit_failure"},
                       {"stage": "execution_claimed"}, {"stage": "execution_claimed"},
                       {"stage": "execution_claimed"}, {"stage": "task_finished", "task_status": "error"}])
        else:
            row.update(status="queued", _execution_timeline=[{"stage": "accepted"}])
        inputs[rid] = {"mode": "edit", "identity": {"id": owner, "role": "admin",
                       "_trusted_source": "internal:listing"}, "payload": payload}
        receipts[("image", rid)] = row
        members.append({"kind": "image", "owner": owner, "request_id": rid, "step_ref": step})
        db.execute("INSERT INTO image_requests VALUES(?,?)", (f"{owner}:{rid}", json.dumps(row)))
    parent = {"key": key, "owner": owner, "source": "internal:listing", "product_ref": "product",
              "state": "active", "members": members, "results_saved": False, "archive_keys": [],
              "admission_control": {"state": "active", "version": 0, "slot_held": True},
              **({"fairness": fairness} if fairness else {})}

    if terminal == "expired-reserved": receipts[("image", "old")]["_turn_reserved"] = True
    if terminal == "refused-claim":
        import hashlib
        request_ref = hashlib.sha256((owner + ":queued").encode()).hexdigest()[:24]
        receipts[("image", "queued")].update(_executing=False, upstream_submission_started=False,
            _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"},
                {"stage": "pre_submit_failure", "phase": "before_submit", "request_ref": request_ref,
                 "error_type": "AdmissionLost", "reason": "account_unavailable"}])

    if damage == "paused": parent["admission_control"]["state"] = "paused"
    if damage == "original_sent": receipts[("image", "queued")]["_submission_started"] = True
    if damage == "original_claim": receipts[("image", "queued")]["_claim_id"] = "active"
    if damage == "original_unknown": receipts[("image", "queued")]["upstream_outcome"] = "unknown"
    if damage == "original_pending": receipts[("image", "queued")]["_pending_image_output"] = {"possible": True}
    if damage == "original_hold": receipts[("image", "queued")]["_send_hold"] = True
    if damage == "unproved_message":
        receipts[("image", "queued")].update(request_message_id="unproved", _execution_timeline=[{"stage": "accepted"}])
    if damage == "observed_asset": receipts[("image", "queued")]["_first_qualified_image_assets_observed_at"] = 2
    if damage == "original_binding": receipts[("image", "queued")]["provider_binding_id"] = "other"
    if damage == "original_requested_account": receipts[("image", "queued")]["_requested_account_identity"] = "other"
    if damage == "duplicate_member": members.insert(0, copy.deepcopy(members[0]))
    if damage == "context_changed": inputs["text-0"]["messages"][0]["content"] = "changed"
    if damage == "unproved_history":
        receipts[("image", "queued")].update(_executing=False, upstream_submission_started=False,
            _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"},
                {"stage": "pre_submit_failure", "phase": "before_submit", "request_ref": "different",
                 "error_type": "AdmissionLost", "reason": "account_unavailable"}])
    if damage == "old_sent": receipts[("image", "old")]["upstream_submission_started"] = True
    if damage == "old_live": receipts[("image", "old")]["_claim_until"] = 30.0
    if damage == "missing_text": receipts.pop(("text", "text-0"))
    if damage == "old_other_prompt":
        inputs["old"]["payload"]["prompt"] = "other"
        receipts[("image", "old")]["request_hash"] = _request_hash("edit", inputs["old"]["payload"])
    if damage == "original_hash": receipts[("image", "queued")]["request_hash"] = "wrong"
    if damage == "old_hash": receipts[("image", "old")]["request_hash"] = "wrong"
    if damage == "old_step": members[2]["step_ref"] = "image-new"
    if damage in {"revision", "missing_media", "trailing_prompt"}:
        for rid in ("old", "queued"):
            payload = inputs[rid]["payload"]
            if damage == "revision":
                revised = copy.deepcopy(prompt)
                revised["requirements"].append("Make the left item larger.")
                payload["prompt"] = json.dumps(revised)
            if damage == "missing_media": payload["images"] = []
            if damage == "trailing_prompt": payload["prompt"] += "\nRevise the previous image."
            receipts[("image", rid)]["request_hash"] = _request_hash("edit", payload)
    if damage in {"foreign_endpoint", "unexpected_control"}:
        for rid in ("old", "queued"):
            payload = inputs[rid]["payload"]
            if damage == "foreign_endpoint": payload["base_url"] = "https://forbidden.invalid"
            if damage == "unexpected_control": payload["_completion_of"] = "other"
            receipts[("image", rid)]["request_hash"] = _request_hash("edit", payload)

    class Memory:
        def runtime(self, _db, _key): return parent
        def load_input(self, ref): return inputs[ref]
        def read_receipt(self, _db, kind, _owner, rid): return receipts.get((kind, rid))
        def write_receipt(self, _db, kind, _owner, rid, row): receipts[(kind, rid)] = copy.deepcopy(row)
        def save_input(self, value):
            inputs["prepared"] = copy.deepcopy(value)
            return "prepared"
        @contextmanager
        def transaction(self):
            yield db

    store = Memory()
    result = queued_source(store, db, owner, receipts[("image", "queued")], 20.0)
    assert bool(result) is (damage is None)
    if result:
        assert result["member"]["request_id"] == "queued"
        assert [entry["content"] for entry in result["history"]] == ["prompt", "saved-0", "prompt", "saved-1"]
        import services.account_exit
        real_archived_exit = services.account_exit.archived_exit
        monkeypatch.setattr(services.account_exit, "archived_exit",
                            lambda _store, _db, receipt, **kwargs: receipt.get("provider_account_identity") == "account")
        before = copy.deepcopy(receipts[("image", "queued")])
        old_before = copy.deepcopy(receipts[("image", "old")])
        state = reserve(store, owner, "queued", 20.0)
        assert state == reserve(store, owner, "queued", 20.0)
        after = receipts[("image", "queued")]
        assert {k: v for k, v in after.items() if k != "_retired_image_reservation"} == before
        assert receipts[("image", "old")] == {**old_before, "_turn_reserved": False}
        prepared = inputs[state["prepared_input"]]["payload"]
        assert prepared["prompt"] == inputs["queued"]["payload"]["prompt"]
        assert prepared["images"] == inputs["queued"]["payload"]["images"]
        assert not any(prepared.get(k) for k in ("provider_binding_id", "provider_account_identity",
                                                  "conversation_id", "parent_message_id"))

        # Repeat against the real TaskStore schema and the real image
        # registration transaction; no upstream or rule service is started.
        from types import SimpleNamespace
        from unittest.mock import Mock
        from services.task_store import TaskStore
        from services.image_task_service import ImageTaskService
        actual = TaskStore(tmp_path / "actual.sqlite3")
        admission = SimpleNamespace(wake=Mock())
        images = ImageTaskService(tmp_path / "actual-images.json", store=actual, admission=admission)
        actual_rows = copy.deepcopy(receipts)
        actual_rows[("image", "queued")].pop("_retired_image_reservation", None)
        actual_rows[("image", "queued")]["waiting"] = {"reasons": ["bound_account_unavailable"]}
        if terminal == "expired-reserved": actual_rows[("image", "old")]["_turn_reserved"] = True
        for (_kind, rid), row in actual_rows.items():
            row["_input_ref"] = actual.save_input(inputs[rid])
        with actual.transaction() as tx:
            for (kind, rid), row in actual_rows.items():
                if kind == "text":
                    digest = TextTaskService._submission_identity(owner, inputs[rid])[1]
                    tx.execute("INSERT INTO requests VALUES(?,?,?,?)", (owner, rid, digest, json.dumps(row)))
                else:
                    actual.write_receipt(tx, kind, owner, rid, row)
            actual.set_runtime(tx, key, parent)
        from test.test_pool_admission import build, Clock
        (tmp_path / "accounts.json").write_text(json.dumps([{
            "access_token": "old-synthetic-token", "account_id": "old-account",
            "provider_account_identity": "account", "conversation_binding_ids": ["binding"],
            "type": "Plus", "status": "禁用", "quota": 99, "source_type": "web",
            "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
            "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
        }, {
            "access_token": "synthetic-token", "account_id": "other-account",
            "provider_account_identity": "other-identity", "conversation_binding_ids": ["other-binding"],
            "type": "Plus", "status": "正常", "quota": 99, "source_type": "web",
            "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
            "capacity_observed_at": datetime.now(timezone.utc).isoformat(),
        }]))
        _accounts, _other_store, pool = build(tmp_path, Clock())
        pool.store = actual
        monkeypatch.setattr(services.account_exit, "archived_exit", real_archived_exit)
        monkeypatch.setattr("services.account_service.account_service", _accounts)
        old_account = next(row for row in _accounts.admission_accounts() if row["provider_account_identity"] == "account")
        assert services.account_exit.record_archived_work(actual, old_account, archived={"chat"}, visible=set()) == 1
        assert _accounts.delete_accounts([old_account["access_token"]])["removed"] == 1
        images.admission = pool
        text_service = TextTaskService(actual.path, runner=Mock(), clock=pool.clock, admission=pool)
        completion = GenerationCompletionService(text_service, images, WorkLifecycleService(text_service, images, clock=pool.clock),
                                                  clock=pool.clock)
        if terminal == "stopped-resume":
            pool._stop.set()
            completion.process_one()
            with actual.connect() as tx:
                assert not actual.read_receipt(tx, "image", owner, "queued").get("_retired_image_reservation")
            pool._stop.clear()
        if terminal == "reserved-restart":
            reserved = reserve(actual, owner, "queued", pool.clock.now)
            assert reserved
            with actual.connect() as tx:
                assert actual.read_receipt(tx, "image", owner, reserved["attempt_id"]) is None
                pre_registration_root = actual.read_receipt(tx, "image", owner, "queued")
            from services.retired_image_handoff import read_projection
            pre_registration = read_projection(actual, owner, pre_registration_root)
            assert pre_registration["status"] == "not_started" and pre_registration["result_ready"] is False
            assert pre_registration["attempt_id"] == reserved["attempt_id"]
            assert all(value is None for value in pre_registration["attempt_authority"].values())
            completion = GenerationCompletionService(text_service, images,
                WorkLifecycleService(text_service, images, clock=pool.clock), clock=pool.clock)
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        peer_store = TaskStore(actual.path)
        peer_images = ImageTaskService(tmp_path / "peer-images.json", store=peer_store, admission=pool)
        peer_text = TextTaskService(peer_store.path, runner=Mock(), clock=pool.clock, admission=pool)
        peer_completion = GenerationCompletionService(peer_text, peer_images,
            WorkLifecycleService(peer_text, peer_images, clock=pool.clock), clock=pool.clock)
        barrier = Barrier(2)
        def poll(worker):
            barrier.wait(timeout=5)
            worker.process_one()
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(poll, (completion, peer_completion)))
        with actual.connect() as tx:
            real_state = actual.read_receipt(tx, "image", owner, "queued")["_retired_image_reservation"]
            if terminal == "reserved-restart":
                assert real_state == {**reserved, "registered": True}
            assert tx.execute("SELECT count(*) FROM image_requests WHERE json_extract(receipt, '$._retired_image_handoff.original_id')='queued'").fetchone()[0] == 1
        restarted = GenerationCompletionService(text_service, images, WorkLifecycleService(text_service, images, clock=pool.clock),
                                                 clock=pool.clock)
        restarted.process_one()  # restart/poll never allocates another child
        with actual.connect() as tx:
            original = actual.read_receipt(tx, "image", owner, "queued")
            child = actual.read_receipt(tx, "image", owner, real_state["attempt_id"])
            assert actual.read_receipt(tx, "image", owner, "old")["_turn_reserved"] is False
            assert original["status"] == "queued" and original["_submission_started"] is False
            assert child and child["status"] == "queued" and child["_submission_started"] is False
            assert child["_retired_image_handoff"]["original_id"] == "queued"
            from services.retired_image_handoff import switch_ready
            assert switch_ready(actual, tx, actual.runtime(tx, key), child, 20.0)
        from services.retired_image_handoff import read_projection
        projection = read_projection(actual, owner, original)
        assert projection["protocol"] == "image-retired-account-v1"
        assert projection["original_id"] == "queued" and projection["attempt_id"] == child["id"]
        assert projection["status"] == "queued" and projection["result_ready"] is False
        assert projection["original_authority"]["parent_message_id"] == "answer-1"
        assert all(value is None for value in projection["attempt_authority"].values())
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import api.task_results as task_results
        monkeypatch.setattr(task_results, "image_task_service", images)
        monkeypatch.setattr(task_results, "require_identity", lambda *_args, **_kwargs: {"id": owner, "role": "admin"})
        monkeypatch.setattr(task_results, "require_image_policy", lambda *_args, **_kwargs: None)
        app = FastAPI()
        app.include_router(task_results.create_router())
        with TestClient(app) as client:
            unbound_root = client.get("/api/task-results/image/queued").json()
            unbound_child = client.get("/api/task-results/image/" + child["id"]).json()
        assert unbound_root["status"] == "queued" and unbound_root["retired_image_successor"] == projection
        assert unbound_child["status"] == "queued" and unbound_child["result_ready"] is False

        sends = []
        preparations = []
        def image_handler(payload):
            from services.request_context import current_request
            preparations.append(payload["prompt"])
            context = current_request.get()
            context.before_send()
            payload["progress_callback"].record_submission_started()
            sends.append((payload["prompt"], payload["images"], payload["provider_account_identity"]))
            context.release_turn()
            return {"data": [{"b64_json": "c2F2ZWQ="}],
                    "_provider_binding_id": payload["provider_binding_id"],
                    "_provider_account_identity": payload["provider_account_identity"],
                    "_conversation_id": "new-chat", "_parent_message_id": "new-answer"}
        images.edit_handler = image_handler
        pool.register("image", lambda context, body: images._run_task(
            owner + ":" + context.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
        if terminal == "quota-resume":
            import time
            pool.clock.now = int(time.time()) + 1
            class WallClock(datetime):
                @classmethod
                def now(cls, tz=None): return cls.fromtimestamp(pool.clock.now, tz)
            monkeypatch.setattr("services.owned_accounts.datetime", WallClock)
            _accounts.update_account("synthetic-token", {"limits_progress": [{"feature_name": "image_gen", "remaining": 0}],
                "capacity_observed_at": datetime.fromtimestamp(pool.clock.now, timezone.utc).isoformat(),
                "capacity_used_since_observation": False}, quiet=True)
            assert pool.claim_next() is None
            with actual.connect() as tx:
                waiting_child = actual.read_receipt(tx, "image", owner, child["id"])
                waiting_parent = actual.runtime(tx, key)
            assert waiting_parent["admission_control"]["slot_held"] is False
            assert waiting_child["waiting"]["next_check_at"] == pool.clock.now + 1800
            pool.clock.now += 1
            _accounts.update_account("synthetic-token", {"limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
                "capacity_observed_at": datetime.fromtimestamp(pool.clock.now, timezone.utc).isoformat(),
                "capacity_used_since_observation": False}, quiet=True)
        claim = pool.claim_next()
        if not claim:
            with actual.connect() as tx:
                details = actual.read_receipt(tx, "image", owner, child["id"])
            account = _accounts.get_account("synthetic-token")
            pytest.fail(str({"waiting": details.get("waiting"), "ready": details.get("_ready_at"),
                "account": {k: account.get(k) for k in ("status", "managed_disabled", "limits_progress", "capacity_observed_at", "capacity_used_since_observation")}}))
        assert claim.request_id == child["id"]
        with TestClient(app) as client:
            bound_root = client.get("/api/task-results/image/queued").json()
            bound_child = client.get("/api/task-results/image/" + child["id"]).json()
        bound = bound_root["retired_image_successor"]
        assert bound_root["status"] == "queued" and bound["status"] == "running" and not bound["result_ready"]
        assert bound_child["status"] == "running"
        assert all(bound["attempt_authority"][k] for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id"))
        assert bound["attempt_authority"]["conversation_id"] is None and bound["attempt_authority"]["parent_message_id"] is None
        from services.request_context import AdmissionLost
        def reappear(token, identity, binding):
            with _accounts.admission_transaction():
                _accounts._accounts[token] = {**old_account, "access_token": token,
                    "provider_account_identity": identity, "conversation_binding_ids": [binding], "status": "正常"}
                _accounts._save_accounts()
        # A reference upload can happen inside the handler before before_send.
        # An old identity returning after claim must block even that preparation.
        reappear("returned-before-preparation", "account", "different-binding")
        pool.execute(claim)
        assert preparations == [] and sends == []
        with actual.connect() as tx:
            assert actual.read_receipt(tx, "image", owner, "queued")["_submission_started"] is False
            assert actual.read_receipt(tx, "image", owner, child["id"])["_submission_started"] is False
        assert _accounts.delete_accounts(["returned-before-preparation"])["removed"] == 1
        pool.clock.now += 2
        claim = pool.claim_next()
        assert claim and claim.request_id == child["id"]
        reappear("returned-identity", "account", "different-binding")
        with pytest.raises(AdmissionLost):
            claim.before_send()
        with actual.connect() as tx:
            assert actual.read_receipt(tx, "image", owner, "queued")["_submission_started"] is False
            assert actual.read_receipt(tx, "image", owner, child["id"])["_submission_started"] is False
        assert _accounts.delete_accounts(["returned-identity"])["removed"] == 1
        pool.clock.now += 2
        claim = pool.claim_next()
        assert claim and claim.request_id == child["id"]
        reappear("returned-binding", "different-identity", "binding")
        with pytest.raises(AdmissionLost):
            claim.before_send()
        assert _accounts.delete_accounts(["returned-binding"])["removed"] == 1
        pool.clock.now += 2
        claim = pool.claim_next()
        assert claim and claim.request_id == child["id"]
        with actual.transaction() as tx:
            paused_parent = actual.runtime(tx, key)
            paused_parent["admission_control"]["state"] = "paused"
            actual.set_runtime(tx, key, paused_parent)
        with pytest.raises(AdmissionLost):
            claim.before_send()
        with actual.transaction() as tx:
            paused_parent = actual.runtime(tx, key)
            paused_parent["admission_control"]["state"] = "active"
            actual.set_runtime(tx, key, paused_parent)
        pool.clock.now += 2
        claim = pool.claim_next()
        assert claim and claim.request_id == child["id"]
        with actual.transaction() as tx:
            changed = actual.read_receipt(tx, "image", owner, child["id"])
            expected_client = changed["client_conversation_id"]
            changed["client_conversation_id"] = "unrelated-client"
            actual.write_receipt(tx, "image", owner, child["id"], changed)
        with pytest.raises(AdmissionLost):
            claim.before_send()
        with actual.transaction() as tx:
            changed = actual.read_receipt(tx, "image", owner, child["id"])
            assert changed["_submission_started"] is False
            changed["client_conversation_id"] = expected_client
            actual.write_receipt(tx, "image", owner, child["id"], changed)
        pool.clock.now += 2
        claim = pool.claim_next()
        assert claim and claim.request_id == child["id"]
        if terminal.startswith("upload-"):
            from services.protocol.conversation import ImageGenerationError
            from services.task_store import proven_unsent_image_failure, original_send_uncertain

            def upload_failure(payload):
                payload["progress_callback"]("uploading")
                raise ImageGenerationError("reference upload", status_code=502,
                                           code="IMAGE_GENERATION_NOT_SUBMITTED", upstream_submitted=False)

            images.edit_handler = upload_failure
            pool.execute(claim)
            rid = child["id"]
            with actual.transaction() as tx:
                failed = actual.read_receipt(tx, "image", owner, rid)
                assert failed["last_recovery_failure"]["phase"] == "upload_image_reference"
                assert failed["status"] == "error" and not failed["_turn_reserved"]
                pool.clock.now = max(pool.clock.now, failed["_claim_until"] + 1)
                assert proven_unsent_image_failure(failed, pool.clock.now)
                if terminal == "upload-live":
                    failed["_claim_until"] = pool.clock.now + 90
                if terminal == "upload-observed":
                    failed["_first_qualified_image_assets_observed_at"] = pool.clock.now
                if terminal == "upload-newer":
                    work = actual.runtime(tx, key)
                    work["members"].append({**work["members"][-1], "request_id": "later"})
                    actual.set_runtime(tx, key, work)
                if terminal == "upload-output":
                    failed["_pending_image_output"] = ["unresolved"]
                if terminal == "upload-sent":
                    failed["_execution_timeline"].insert(-1, {"stage": "send_call_started", "at": pool.clock.now})
                if terminal == "upload-unknown":
                    failed["upstream_outcome"] = "unknown"
                if terminal == "upload-paused":
                    work = actual.runtime(tx, key)
                    work["admission_control"]["state"] = "paused"
                    actual.set_runtime(tx, key, work)
                if terminal == "upload-other":
                    failed["_retired_image_handoff"]["original_id"] = "different"
                if terminal == "upload-stopped":
                    pool._stop.set()
                actual.write_receipt(tx, "image", owner, rid, failed)
            restarted.process_one()
            completion.process_one()
            with actual.connect() as tx:
                current = actual.read_receipt(tx, "image", owner, rid)
                assert tx.execute("SELECT count(*) FROM image_requests WHERE json_type(receipt, '$._retired_image_handoff')='object'").fetchone()[0] == 1
                if terminal not in {"upload-repeat", "upload-resume"} and not terminal.startswith("upload-capacity"):
                    assert current == failed
                    return
                assert current["status"] == "queued"
                assert current["_input_ref"] == failed["_input_ref"] and current["request_hash"] == failed["request_hash"]
                assert not original_send_uncertain("image", current)
                assert not sends and current["_claim_id"] is None
            pool.clock.now += 3
            retry = pool.claim_next()
            assert retry and retry.request_id == rid
            if terminal.startswith("upload-capacity"):
                from services.pool_admission import _retain_uncertain_original

                pool._reject_before_send(retry, AdmissionLost("original Chat account capacity changed before send"))
                pool.clock.now += 2
                with actual.transaction() as tx:
                    back = actual.read_receipt(tx, "image", owner, rid)
                    assert back["status"] == "queued" and back["upstream_outcome"] == "not_sent"
                    assert back["_execution_timeline"][-1]["reason"] == "chat_capacity_changed"
                    if terminal == "upload-capacity":
                        assert not original_send_uncertain("image", back)
                    else:
                        # Recreate the prior release's automatic projection, which
                        # incorrectly counted the upload failure as a generation.
                        _retain_uncertain_original("image", owner, rid, back)
                        if terminal == "upload-capacity-started":
                            back["_submission_started"] = True
                        if terminal == "upload-capacity-prior":
                            back["_execution_timeline"].insert(1, {"stage": "send_call_started", "at": pool.clock.now})
                        if terminal == "upload-capacity-output":
                            back["result_file_ids"] = ["existing"]
                        if terminal == "upload-capacity-pause":
                            parent = actual.runtime(tx, key)
                            parent["admission_control"]["state"] = "paused"
                            actual.set_runtime(tx, key, parent)
                        if terminal == "upload-capacity-other":
                            back["_execution_timeline"][-1]["request_ref"] = "incorrect"
                        if terminal == "upload-capacity-reason":
                            back["_execution_timeline"][-1]["reason"] = "invalid_send_count"
                        if terminal == "upload-capacity-newer":
                            back["_execution_timeline"].append({"stage": "execution_claimed", "at": pool.clock.now})
                        if terminal == "upload-capacity-marker":
                            back["_execution_timeline"] = [x for x in back["_execution_timeline"]
                                                           if x["stage"] != "not_submitted_retry_queued"]
                        if terminal == "upload-capacity-changed":
                            back["last_recovery_failure"]["phase"] = "different"
                        if terminal == "upload-capacity-claimed":
                            back["_claim_id"] = "still-running"
                            back["_claim_until"] = pool.clock.now + 60
                        if terminal == "upload-capacity-sent":
                            back["_send_sequence"] = 1
                        if terminal == "upload-capacity-unknown":
                            back["waiting"] = {"reasons": ["provider_result_pending"]}
                        actual.write_receipt(tx, "image", owner, rid, back)
                restarted.process_one()
                completion.process_one()
                with actual.connect() as tx:
                    after = actual.read_receipt(tx, "image", owner, rid)
                    if terminal not in {"upload-capacity", "upload-capacity-stored"}:
                        assert after == back
                        assert not sends
                        return
                    assert after["status"] == "queued" and not original_send_uncertain("image", after)
                    assert after["_input_ref"] == failed["_input_ref"] and after["request_hash"] == failed["request_hash"]
                    assert sum(x["stage"] == "not_submitted_retry_queued" for x in after["_execution_timeline"]) == 1
                pool.clock.now += 2
                retry = pool.claim_next()
                assert retry and retry.request_id == rid
            if terminal == "upload-repeat":
                pool.execute(retry)
                pool.clock.now += 1000
                restarted.process_one()
                assert not sends and pool.claim_next() is None
                return
            images.edit_handler = image_handler
            pool.execute(retry)
            restarted.process_one()
            with actual.connect() as tx:
                done = actual.read_receipt(tx, "image", owner, rid)
                first = actual.read_receipt(tx, "image", owner, "queued")
                assert done["status"] == "success" and first["_submission_started"] is False
            assert len(sends) == 1 and pool.claim_next() is None
            assert read_projection(actual, owner, first)["result_ready"] is True
            return
        if terminal == "unknown":
            claim.before_send()
            pool.update_claim(claim, status="unknown", upstream_outcome="unknown", upstream_unfinished=True,
                              _executing=False, _turn_reserved=False)
            restarted.process_one()
            assert pool.claim_next() is None
            with actual.connect() as tx:
                unresolved = actual.read_receipt(tx, "image", owner, child["id"])
                unchanged_root = actual.read_receipt(tx, "image", owner, "queued")
                assert unresolved["status"] == "unknown" and unresolved["_submission_started"] is True
                assert unchanged_root["status"] == "queued" and unchanged_root["_submission_started"] is False
                assert tx.execute("SELECT count(*) FROM image_requests WHERE json_extract(receipt, '$._retired_image_handoff.original_id')='queued'").fetchone()[0] == 1
            unknown_projection = read_projection(actual, owner, unchanged_root)
            assert unknown_projection["status"] == "unknown" and unknown_projection["result_ready"] is False
            with TestClient(app) as client:
                unknown_root = client.get("/api/task-results/image/queued").json()
                unknown_child = client.get("/api/task-results/image/" + child["id"]).json()
            assert unknown_root["status"] == "queued" and unknown_root["retired_image_successor"] == unknown_projection
            assert unknown_child["status"] == "unknown" and not unknown_child["result_ready"]
            assert sends == []
            return
        if terminal.startswith("legacy-image-"):
            with _accounts.admission_transaction():
                _accounts._accounts["quota-token"] = {"access_token": "quota-token", "account_id": "quota-account",
                    "provider_account_identity": "quota-identity", "conversation_binding_ids": ["quota-binding"],
                    "type": "Plus", "status": "正常", "quota": 99, "source_type": "web",
                    "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
                    "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
                _accounts._save_accounts()
            def quota_refusal(context, body):
                context.before_send()
                context.release_turn()
                pool.update_claim(context, status="unknown" if terminal == "legacy-image-unknown" else "error",
                    error_code="NO_IMAGE_GENERATED", upstream_outcome="unknown" if terminal == "legacy-image-unknown" else "failed",
                    upstream_unfinished=terminal == "legacy-image-unknown", upstream_submission_started=terminal != "legacy-image-notsent",
                    _authoritative_failure_reason="other_failure" if terminal == "legacy-image-notquota" else "image_generation_quota_exhausted", conversation_id="quota-refused-chat" if context.request_id == child["id"] else "quota-refused-" + context.request_id,
                    parent_message_id="quota-refused-parent", request_message_id="quota-refused-request")
            pool.register("image", quota_refusal)
            pool.execute(claim)
            if terminal == "legacy-image-paused":
                with actual.transaction() as tx:
                    controlled = actual.runtime(tx, key)
                    controlled["admission_control"]["state"] = "paused"
                    actual.set_runtime(tx, key, controlled)
            if terminal == "legacy-image-stopped":
                pool._stop.set()
            if terminal == "legacy-image-quota":
                from services.image_quota_successor import eligible_original
                from services.retired_image_handoff import switch_ready
                from services.account_exit import covered_by_archive
                with actual.connect() as tx:
                    initial = actual.read_receipt(tx, "image", owner, child["id"])
                    original = actual.read_receipt(tx, "image", owner, "queued")
                    p = actual.runtime(tx, key)
                    assert eligible_original(initial), initial
                    assert covered_by_archive(actual, tx, original, queued_owner=owner)
                    assert switch_ready(actual, tx, p, initial, pool.clock.now, quota_chain=True)
                    assert p["state"] == "active" and p["admission_control"]["state"] == "active" and not pool._stop.is_set()
                    assert not initial.get("_listing_program") and not initial.get("_completion") and not initial.get("_completion_of")
                    projected = [r for k, o, rid, r in actual.claim_receipts(tx, statuses=("unknown", "failed", "error"), include_pending_completion=True)
                                 if k == "image" and o == owner and rid == child["id"]]
                    assert len(projected) == 1 and eligible_original(projected[0]) and projected[0].get("_retired_image_handoff")
                    completion._verified_quota_identity(tx, owner, child["id"], initial)
            if terminal == "legacy-image-restart":
                submit = images._submit
                monkeypatch.setattr(images, "_submit", lambda *_a, **_k: (_ for _ in ()).throw(OSError("synthetic interruption")))
                completion.process_one()
                with actual.connect() as tx:
                    reserved = actual.read_receipt(tx, "image", owner, child["id"])["_completion"]
                    original_quota_id = reserved["replacement_id"]
                    assert reserved["state"] == "replacement_pending" and not actual.read_receipt(tx, "image", owner, original_quota_id)
                monkeypatch.setattr(images, "_submit", submit)
                pool.clock.now += 31
                pool._stop.set()
                completion.process_one()
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, child["id"])["_completion"] == reserved
                    assert not actual.read_receipt(tx, "image", owner, original_quota_id)
                pool._stop.clear()
                completion = GenerationCompletionService(text_service, images, WorkLifecycleService(text_service, images, clock=pool.clock), clock=pool.clock)
            for _ in range(3): completion.process_one()
            with actual.connect() as tx:
                quota_root = actual.read_receipt(tx, "image", owner, child["id"])
                quota_state = quota_root.get("_completion") or {}
                quota_id = quota_state.get("replacement_id")
                if terminal not in {"legacy-image-quota", "legacy-image-quota-review", "legacy-image-late-review", "legacy-image-late-review-refused", "legacy-image-late-review-twice", "legacy-image-paused-queued", "legacy-image-paused-sent", "legacy-image-restart", "legacy-image-wait", "legacy-image-child-unknown", "legacy-image-tamper", "legacy-image-reappear"}:
                    assert not quota_id
                    return
                assert quota_id and actual.read_receipt(tx, "image", owner, quota_id), quota_state
                if terminal == "legacy-image-restart":
                    assert quota_id == original_quota_id
            pending = completion.read_quota_attempt({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, child["id"], include_history=True)
            assert pending["attempt_id"] == quota_id and pending["status"] == "queued" and not pending["result_ready"]
            if terminal in {"legacy-image-paused-queued", "legacy-image-paused-sent"}:
                if terminal == "legacy-image-paused-sent":
                    current = pool.claim_next()
                    assert current and current.request_id == quota_id
                    current.before_send()
                    pool.update_claim(current, status="unknown", upstream_outcome="unknown", upstream_unfinished=True,
                                      _executing=False, _turn_reserved=False)
                with actual.transaction() as tx:
                    controlled = actual.runtime(tx, key)
                    controlled["admission_control"]["state"] = "paused"
                    actual.set_runtime(tx, key, controlled)
                    source_before = actual.read_receipt(tx, "image", owner, "queued")
                    child_before = actual.read_receipt(tx, "image", owner, quota_id)
                projection = read_projection(actual, owner, source_before)
                assert projection and projection["attempt_id"] == child["id"] and projection["status"] == "failed"
                assert projection["result_ready"] is False
                with TestClient(app) as client:
                    owner_view = client.get("/api/task-results/image/queued")
                    assert owner_view.status_code == 200 and owner_view.json()["retired_image_successor"] == projection
                    monkeypatch.setattr(task_results, "require_identity", lambda *_a, **_k: {"id": "other-owner", "role": "admin"})
                    assert client.get("/api/task-results/image/queued").status_code == 404
                    monkeypatch.setattr(task_results, "require_identity", lambda *_a, **_k: {"id": owner, "role": "admin"})
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, "queued") == source_before
                    assert actual.read_receipt(tx, "image", owner, quota_id) == child_before
                for _ in range(3): completion.process_one()
                assert pool.claim_next() is None
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, "queued") == source_before
                    unchanged = actual.read_receipt(tx, "image", owner, quota_id)
                    assert all(unchanged.get(k) == child_before.get(k) for k in
                               ("status", "_submission_started", "upstream_submission_started", "_claim_id", "_completion_of"))
                return
            if terminal == "legacy-image-wait":
                class WallClock(datetime):
                    @classmethod
                    def now(cls, tz=None): return cls.fromtimestamp(pool.clock.now, tz)
                monkeypatch.setattr("services.owned_accounts.datetime", WallClock)
                for account in _accounts.admission_accounts():
                    _accounts.update_account(account["access_token"], {"limits_progress": [{"feature_name": "image_gen", "remaining": 0}],
                        "capacity_observed_at": datetime.fromtimestamp(pool.clock.now, timezone.utc).isoformat(),
                        "capacity_used_since_observation": False}, quiet=True)
                assert pool.claim_next() is None
                with actual.connect() as tx:
                    waiting = actual.read_receipt(tx, "image", owner, quota_id)
                    assert waiting["waiting"]["next_check_at"] == pool.clock.now + 1800
                    assert actual.runtime(tx, key)["admission_control"]["slot_held"] is False
                pool.clock.now += 60
                _accounts.update_account("quota-token", {"limits_progress": [{"feature_name": "image_gen", "remaining": 3}],
                    "capacity_observed_at": datetime.fromtimestamp(pool.clock.now, timezone.utc).isoformat(),
                    "capacity_used_since_observation": False}, quiet=True)
            intermediate_id = None
            if terminal == "legacy-image-late-review-refused":
                second = pool.claim_next()
                assert second and second.request_id == quota_id
                pool.execute(second)
                with actual.connect() as tx:
                    refused = actual.read_receipt(tx, "image", owner, quota_id)
                    assert refused["error_code"] == "NO_IMAGE_GENERATED"
                    assert refused["_authoritative_failure_reason"] == "image_generation_quota_exhausted"
                    assert refused["_submission_started"] is True and refused["upstream_submission_started"] is True
            if terminal == "legacy-image-late-review-twice":
                with _accounts.admission_transaction():
                    _accounts._accounts["third-token"] = {"access_token": "third-token", "account_id": "third-account",
                        "provider_account_identity": "third-identity", "conversation_binding_ids": ["third-binding"],
                        "type": "Plus", "status": "正常", "quota": 99, "source_type": "web",
                        "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
                        "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
                    _accounts._save_accounts()
                intermediate_id = quota_id
                second = pool.claim_next()
                assert second and second.request_id == intermediate_id
                pool.execute(second)
                for _ in range(3): completion.process_one()
                with actual.connect() as tx:
                    quota_id = actual.read_receipt(tx, "image", owner, child["id"])["_completion"]["replacement_id"]
                    assert quota_id != intermediate_id and actual.read_receipt(tx, "image", owner, quota_id)
            if terminal.startswith("legacy-image-late-review"):
                with actual.transaction() as tx:
                    late = actual.read_receipt(tx, "image", owner, child["id"])
                    late.update(status="success", data=[{"b64_json": "c2F2ZWQ="}], upstream_outcome="generated",
                                upstream_unfinished=False, upstream_submission_started=True, binding_status="bound",
                                result_file_ids=["late-image"], _executing=False, _turn_reserved=False)
                    actual.write_receipt(tx, "image", owner, child["id"], late)
                for _ in range(3): completion.process_one()
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, child["id"])["_completion"]["selected_id"] == child["id"]
                    tail = actual.read_receipt(tx, "image", owner, quota_id)
                    assert tail["error_code"] == ("NO_IMAGE_GENERATED" if terminal == "legacy-image-late-review-refused" else "COMPLETION_ORIGINAL_RECOVERED")
                    if terminal == "legacy-image-late-review-refused":
                        proof = actual.read_receipt(tx, "image", owner, child["id"])["_completion"]["retired_refusal"]
                        assert proof["attempt_id"] == quota_id and proof["request_hash"] == tail["request_hash"]
            quota_claim = None if terminal.startswith("legacy-image-late-review") else pool.claim_next()
            assert terminal.startswith("legacy-image-late-review") or quota_claim and quota_claim.request_id == quota_id
            if terminal == "legacy-image-reappear":
                reappear("returned-after-quota-claim", "account", "new-binding")
                entered = []
                pool.register("image", lambda _context, _body: entered.append(True))
                pool.execute(quota_claim)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, quota_id)["_submission_started"] is False
                assert not entered and not sends
                return
            if terminal == "legacy-image-child-unknown":
                quota_claim.before_send()
                pool.update_claim(quota_claim, status="unknown", upstream_outcome="unknown", upstream_unfinished=True,
                                  _executing=False, _turn_reserved=False)
                for _ in range(3): completion.process_one()
                with actual.transaction() as tx:
                    late = actual.read_receipt(tx, "image", owner, child["id"])
                    late.update(status="success", data=[{"b64_json": "c2F2ZWQ="}], upstream_outcome="generated",
                                upstream_unfinished=False, upstream_submission_started=True, binding_status="bound",
                                result_file_ids=["late-image"], _executing=False, _turn_reserved=False)
                    actual.write_receipt(tx, "image", owner, child["id"], late)
                for _ in range(3): completion.process_one()
                with actual.connect() as tx:
                    current_root = actual.read_receipt(tx, "image", owner, child["id"])
                    assert current_root["_completion"]["replacement_id"] == quota_id
                    assert not current_root["_completion"].get("selected_id")
                    assert actual.read_receipt(tx, "image", owner, quota_id)["status"] == "unknown"
                assert pool.claim_next() is None
                return
            if terminal == "legacy-image-tamper":
                with actual.transaction() as tx:
                    changed = actual.read_receipt(tx, "image", owner, "queued")
                    changed["_submission_started"] = True
                    actual.write_receipt(tx, "image", owner, "queued", changed)
                pool.execute(quota_claim)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "image", owner, quota_id)["_submission_started"] is False
                assert sends == []
                return
            pool.register("image", lambda context, body: images._run_task(
                owner + ":" + context.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2"))
            if quota_claim:
                pool.execute(quota_claim)
            for _ in range(3): completion.process_one()
            from services.retired_image_handoff import read_projection
            with actual.connect() as tx:
                source = actual.read_receipt(tx, "image", owner, "queued")
                quota_root = actual.read_receipt(tx, "image", owner, child["id"])
                winner = actual.read_receipt(tx, "image", owner, child["id"] if terminal.startswith("legacy-image-late-review") else quota_id)
            view = read_projection(actual, owner, source)
            assert view and view["attempt_id"] == child["id"]
            assert (view["status"], view["result_ready"]) == (("succeeded", True) if terminal.startswith("legacy-image-late-review") else ("failed", False))
            assert source["status"] == "queued" and source["_submission_started"] is False
            quota_view = completion.read_quota_attempt({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, child["id"], include_history=True)
            assert quota_view["original_id"] == child["id"] and quota_view["attempt_id"] == winner["id"]
            assert quota_view["quota_continuation"]["exhausted"][0]["attempt_id"] == child["id"]
            assert quota_view["status"] == "succeeded" and quota_view["result_ready"] and winner["status"] == "success"
            assert quota_view["quota_continuation"]["exhausted"][0]["attempt_authority"] == view["attempt_authority"]
            if terminal == "legacy-image-quota":
                from services.image_quota_successor import quota_result
                with actual.transaction() as tx:
                    inconsistent = actual.read_receipt(tx, "image", owner, quota_id)
                    inconsistent["upstream_submission_started"] = False
                    actual.write_receipt(tx, "image", owner, quota_id, inconsistent)
                with actual.connect() as tx:
                    assert quota_result(actual, tx, actual.read_receipt(tx, "image", owner, child["id"]),
                                        actual.read_receipt(tx, "image", owner, quota_id)) is None
                assert completion._quota_attempt_projection(child["id"], inconsistent, root=quota_root,
                                                            include_history=True)["status"] == "unknown"
                with actual.transaction() as tx:
                    inconsistent["upstream_submission_started"] = True
                    actual.write_receipt(tx, "image", owner, quota_id, inconsistent)
            import api.generation_completion as completion_api
            monkeypatch.setattr(completion_api, "get_generation_completion_service", lambda: completion)
            monkeypatch.setattr(completion_api, "require_identity", lambda *_a, **_k: {"id": owner, "role": "admin", "_trusted_source": "internal:listing"})
            monkeypatch.setattr(completion_api, "is_external", lambda *_a, **_k: False)
            monkeypatch.setattr(completion_api, "require_image_policy", lambda *_a, **_k: None)
            app3 = FastAPI()
            app3.include_router(task_results.create_router())
            app3.include_router(completion_api.create_router("image"))
            with TestClient(app3) as http:
                first = http.get("/api/task-results/image/queued")
                quota = http.get("/api/image-tasks/" + child["id"] + "/completion?action=quota_failover&continue_on_quota=true")
                final = http.get("/api/task-results/image/" + winner["id"])
                assert first.status_code == quota.status_code == final.status_code == 200
                assert first.json()["status"] == "queued" and first.json()["retired_image_successor"] == view
                assert quota.json() == quota_view and final.json()["status"] == "succeeded" and final.json()["result_ready"]
                assert http.get("/api/task-results/image/queued").json() == first.json()
            def review_quota(body, on_cursor):
                from services.request_context import current_request
                current_request.get().before_send()
                return {"content": "synthetic approved review", "provider_binding_id": body["provider_binding_id"],
                        "provider_account_identity": body["provider_account_identity"],
                        "conversation_id": body.get("conversation_id") or "quota-review-new-chat", "parent_message_id": "quota-review-answer"}
            text_service.runner = review_quota
            pool.register("text", lambda context, body: text_service._run(context.owner, context.request_id, body))
            text_service.submit(owner, {"client_request_id": "quota-review", "client_conversation_id": winner["client_conversation_id"],
                "provider_binding_id": winner["provider_binding_id"], "provider_account_identity": winner["provider_account_identity"],
                "conversation_id": winner["conversation_id"], "parent_message_id": winner["parent_message_id"], "model": "fixture-text",
                "messages": [{"role": "user", "content": "Review only the saved winner."}],
                "product_work": {"product_ref": "product", "step_ref": "direct-listing.content.main-image-review:quota-review"}},
                source="internal:listing")
            if terminal.startswith("legacy-image-late-review"):
                from services.retired_image_handoff import legacy_review_context, _review_image_chain_end
                with actual.transaction() as tx:
                    tail = actual.read_receipt(tx, "image", owner, quota_id)
                    if terminal == "legacy-image-late-review-refused":
                        selected_root = actual.read_receipt(tx, "image", owner, child["id"])
                        work = actual.runtime(tx, key)
                        assert _review_image_chain_end(actual, tx, work, selected_root) == quota_id
                        for key_name, bad_value in (("attempt_id", "other-request"),
                                                    ("request_hash", "other-hash"),
                                                    ("attempt_authority", {"provider_account_identity": "other-account"}),
                                                    ("exhausted_at", 0), ("restored_at", 999)):
                            altered_root = copy.deepcopy(selected_root)
                            altered_root["_completion"]["retired_refusal"][key_name] = bad_value
                            assert _review_image_chain_end(actual, tx, work, altered_root) is None
                        for field in ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                                      "conversation_id", "parent_message_id"):
                            altered_root = copy.deepcopy(selected_root)
                            altered_root["_completion"]["retired_refusal"]["attempt_authority"][field] = "other-value"
                            assert _review_image_chain_end(actual, tx, work, altered_root) is None
                        altered_root = copy.deepcopy(selected_root)
                        del altered_root["_completion"]["retired_refusal"]
                        assert _review_image_chain_end(actual, tx, work, altered_root) is None
                        changed = copy.deepcopy(tail)
                        changed["upstream_submission_started"] = False
                        actual.write_receipt(tx, "image", owner, quota_id, changed)
                        assert _review_image_chain_end(actual, tx, work, selected_root) is None
                        actual.write_receipt(tx, "image", owner, quota_id, tail)
                    changed = copy.deepcopy(tail)
                    changed.update(status="unknown", upstream_outcome="unknown")
                    actual.write_receipt(tx, "image", owner, quota_id, changed)
                    assert legacy_review_context(actual, tx, owner, actual.read_receipt(tx, "text", owner, "quota-review"),
                                                 actual.runtime(tx, key), pool.clock.now) is None
                    actual.write_receipt(tx, "image", owner, quota_id, tail)
                    if intermediate_id:
                        intermediate = actual.read_receipt(tx, "image", owner, intermediate_id)
                        changed = copy.deepcopy(intermediate)
                        changed.update(status="unknown", upstream_outcome="unknown", upstream_unfinished=True)
                        actual.write_receipt(tx, "image", owner, intermediate_id, changed)
                        assert legacy_review_context(actual, tx, owner, actual.read_receipt(tx, "text", owner, "quota-review"),
                                                     actual.runtime(tx, key), pool.clock.now) is None
                        actual.write_receipt(tx, "image", owner, intermediate_id, intermediate)
                    controlled = actual.runtime(tx, key)
                    altered = copy.deepcopy(controlled)
                    altered["members"].insert(-1, {"kind": "image", "owner": owner, "request_id": "foreign-image",
                                                   "step_ref": tail["_product_work"]["step_ref"]})
                    actual.set_runtime(tx, key, altered)
                    assert legacy_review_context(actual, tx, owner, actual.read_receipt(tx, "text", owner, "quota-review"),
                                                 altered, pool.clock.now) is None
                    actual.set_runtime(tx, key, controlled)
            if (terminal == "legacy-image-quota-review" or terminal.startswith("legacy-image-late-review")):
                from services.account_service import account_service, AccountService
                from services.model_service import model_catalog_service
                with _accounts.admission_transaction():
                    _accounts._accounts["review-target-token"] = {"access_token": "review-target-token", "account_id": "review-target",
                        "provider_account_identity": "review-target-identity", "conversation_binding_ids": ["review-target-binding"],
                        "type": "Plus", "status": "正常", "quota": 99, "source_type": "web",
                        "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
                        "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
                    _accounts._save_accounts()
                target = AccountService.pool_account_ref(next(a for a in _accounts.admission_accounts()
                    if a["provider_account_identity"] == "review-target-identity"))
                monkeypatch.setattr(account_service, "text_successor_targets", lambda model, excluded: [{"target_account_ref": target}])
                monkeypatch.setattr(account_service, "resolve_public_chat_account", _accounts.resolve_public_chat_account)
                monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda binding, identity, model:
                                    "model_quota_exhausted" if identity == winner["provider_account_identity"] else "ready")
                monkeypatch.setattr(account_service, "create_text_conversation_binding", lambda **kw: ("review-target-binding", "review-target-identity"))
                monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", pool.clock.now, None))
                offer = text_service.read_account_handoff(owner, "quota-review", source="internal:listing", for_submission=True)
                import hashlib
                with actual.connect() as tx:
                    copy_row = actual.read_receipt(tx, "text", owner, "text-1")
                    copy_hash = tx.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, "text-1")).fetchone()[0]
                wire = {"client_request_id": "quota-review-child", "original_input_hash": offer["original_input_hash"],
                    "target_account_ref": target, "messages": [], "context_refs": [{"request_id": "text-1", "input_hash": copy_hash,
                    "result_sha256": hashlib.sha256(copy_row["content"].encode()).hexdigest()}], "product_work": offer["product_work"],
                    "mode": "queued_unsent", "expected_product_work_version": offer["expected_product_work_version"]}
                _, frozen = text_service.queued_handoff_messages(owner, "quota-review", wire, source="internal:listing")
                text_service.submit_account_handoff(owner, "quota-review", wire, source="internal:listing", filtered_messages=frozen)
            review_claim = pool.claim_next()
            assert review_claim and review_claim.request_id == ("quota-review-child" if (terminal == "legacy-image-quota-review" or terminal.startswith("legacy-image-late-review")) else "quota-review")
            pool.execute(review_claim)
            if terminal.startswith("legacy-image-late-review"):
                before = read_projection(actual, owner, source)
                with actual.connect() as tx:
                    review = actual.read_receipt(tx, "text", owner, review_claim.request_id)
                for rid in ("quota-review-format-2", "quota-review-format-3"):
                    text_service.submit(owner, {"client_request_id": rid,
                        "client_conversation_id": review["client_conversation_id"],
                        "provider_binding_id": review["provider_binding_id"],
                        "provider_account_identity": review["provider_account_identity"],
                        "conversation_id": review["conversation_id"], "parent_message_id": review["parent_message_id"],
                        "model": "fixture-text", "messages": [{"role": "user", "content": "Correct only the result format."}],
                        "product_work": {"product_ref": "product", "step_ref": "direct-listing.content.main-image-review:" + rid}},
                        source="internal:listing")
                    continuation = pool.claim_next()
                    assert continuation and continuation.request_id == rid
                    pool.execute(continuation)
                    with actual.connect() as tx:
                        review = actual.read_receipt(tx, "text", owner, rid)
                        assert review["status"] == "succeeded"
                    assert read_projection(actual, owner, source) == before
            from services.product_work import ProductWorkService
            work_service = ProductWorkService(text_service, images, clock=pool.clock)
            assert work_service.close({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, "product")["state"] == "closing"
            archives = []
            def archive(owner_id, rid, desired):
                with actual.connect() as tx:
                    record = actual.read_receipt(tx, "image", owner_id, rid) or actual.read_receipt(tx, "text", owner_id, rid)
                archives.append((rid, record["conversation_id"]))
                return {"request_id": rid, "conversation_id": record["conversation_id"], "archived": desired}
            text_service.archive_product_work = images.archive_product_work = archive
            worker = WorkLifecycleService(text_service, images, clock=pool.clock)
            for _ in range(6):
                worker.process_one()
                with actual.connect() as tx:
                    closed = actual.runtime(tx, key)
                if closed["state"] == "completed": break
            assert closed["state"] == "completed"
            assert {conversation for _, conversation in archives} == ({"quota-refused-chat", "quota-review-new-chat", "quota-refused-" + intermediate_id}
                if terminal == "legacy-image-late-review-twice" else {"quota-refused-chat", "quota-review-new-chat", "quota-refused-" + quota_id}
                if terminal == "legacy-image-late-review-refused" else {"quota-refused-chat", "quota-review-new-chat"}
                if terminal.startswith("legacy-image-late-review") else {"quota-refused-chat", "new-chat", "quota-review-new-chat"}
                if terminal == "legacy-image-quota-review" else {"quota-refused-chat", "new-chat"})
            assert read_projection(actual, owner, source)["attempt_id"] == child["id"]
            return
        pool.execute(claim)
        with actual.connect() as tx:
            sent_root = actual.read_receipt(tx, "image", owner, "queued")
            sent_child = actual.read_receipt(tx, "image", owner, child["id"])
            assert sent_root["status"] == "queued" and sent_root["_submission_started"] is False
            assert sent_child["_submission_started"] is True
            assert sent_child["status"] == "success"
        assert sends == [(base["prompt"], base["images"], "other-identity")]
        assert pool.claim_next() is None
        final_projection = read_projection(actual, owner, sent_root)
        assert final_projection["status"] == "succeeded" and final_projection["result_ready"] is True
        assert final_projection["attempt_authority"]["conversation_id"] == "new-chat"
        with actual.transaction() as tx:
            contradictory = actual.read_receipt(tx, "image", owner, child["id"])
            contradictory["upstream_submission_started"] = False
            actual.write_receipt(tx, "image", owner, child["id"], contradictory)
        contradictory_view = read_projection(actual, owner, sent_root)
        assert contradictory_view["status"] == "unknown" and contradictory_view["result_ready"] is False
        with actual.transaction() as tx:
            contradictory = actual.read_receipt(tx, "image", owner, child["id"])
            contradictory["upstream_submission_started"] = True
            actual.write_receipt(tx, "image", owner, child["id"], contradictory)
        if terminal == "missing-child":
            # Synthetic storage-loss simulation: a recorded registration can
            # never recreate its now-missing child, even after a restart.
            with actual.transaction() as tx:
                tx.execute("DELETE FROM image_requests WHERE task_key=?", (owner + ":" + child["id"],))
            restarted.process_one()
            with actual.connect() as tx:
                assert actual.read_receipt(tx, "image", owner, child["id"]) is None
            assert read_projection(actual, owner, sent_root) is None
            assert pool.claim_next() is None and len(sends) == 1
            return
        with TestClient(app) as client:
            root_get = client.get("/api/task-results/image/queued")
            child_get = client.get("/api/task-results/image/" + child["id"])
        assert root_get.status_code == 200 and root_get.json()["status"] == "queued"
        assert root_get.json()["result_ready"] is False and root_get.json()["retired_image_successor"] == final_projection
        assert child_get.status_code == 200 and child_get.json()["status"] == "succeeded"
        with actual.connect() as tx:
            assert actual.read_receipt(tx, "image", owner, "queued") == sent_root
            assert actual.read_receipt(tx, "image", owner, child["id"]) == sent_child
        from services.text_task_service import TextTaskService
        def review_runner(body, on_cursor):
            from services.request_context import current_request
            current_request.get().before_send()
            return {"content": "synthetic review passed", "provider_binding_id": body["provider_binding_id"],
                    "provider_account_identity": body["provider_account_identity"],
                    "conversation_id": body.get("conversation_id") or "review-handoff-chat",
                    "parent_message_id": "review-answer-" + body["client_request_id"] if terminal == "legacy-review-format" else "review-answer"}
        text_service.runner = review_runner
        pool.register("text", lambda context, body: text_service._run(context.owner, context.request_id, body))
        review_content = [{"type": "text", "text": "Review generated main against source and fixed title"},
            {"type": "text", "text": '{"image_role":"generated_main"}'},
            {"type": "image_url", "image_url": {"url": "https://assets.example.invalid/generated.png"}},
            {"type": "text", "text": '{"image_role":"source_reference","source_image_ref":"one"}'},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,c3ludGhldGlj"}}]
        text_service.submit(owner, {"client_request_id": "review", "client_conversation_id": sent_child["client_conversation_id"],
            "provider_binding_id": sent_child["provider_binding_id"],
            "provider_account_identity": sent_child["provider_account_identity"], "conversation_id": "new-chat",
            "parent_message_id": "new-answer", "model": "fixture-text",
            "messages": [{"role": "user", "content": review_content if terminal.startswith("legacy-review-") else "review this image"}],
            "product_work": {"product_ref": "product", "step_ref": "direct-listing.content.main-image-review:review",
                             **({"fairness": fairness} if fairness else {})}},
            source="internal:listing")
        if terminal.startswith("legacy-review-"):
            from services.account_service import account_service, AccountService
            from services.model_service import model_catalog_service
            with _accounts.admission_transaction():
                _accounts._accounts["review-token"] = {"access_token": "review-token", "account_id": "review-account",
                    "provider_account_identity": "review-identity", "conversation_binding_ids": ["review-binding"],
                    "type": "Plus", "status": "正常", "quota": 99, "source_type": "web",
                    "limits_progress": [{"feature_name": "image_gen", "remaining": 9}],
                    "capacity_observed_at": datetime.now(timezone.utc).isoformat()}
                _accounts._save_accounts()
            target = AccountService.pool_account_ref(next(a for a in _accounts.admission_accounts()
                                                         if a["provider_account_identity"] == "review-identity"))
            monkeypatch.setattr(account_service, "text_successor_targets", lambda model, excluded: [{"target_account_ref": target}])
            monkeypatch.setattr(account_service, "resolve_public_chat_account", _accounts.resolve_public_chat_account)
            monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda binding, identity, model:
                                "model_quota_exhausted" if identity == "other-identity" and terminal != "legacy-review-recover" else "ready")
            monkeypatch.setattr(account_service, "create_text_conversation_binding", lambda **kw:
                                ("review-binding", "wrong-identity" if terminal == "legacy-review-identity" else "review-identity"))
            monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", pool.clock.now, None))
            retained = text_service.read_retained_input(owner, "review", source="internal:listing")
            assert retained["request_id"] == "review" and retained["input"]["parent_message_id"] == "new-answer"
            assert retained["input"]["messages"] == [{"role": "user", "content": review_content}]
            if terminal.startswith("legacy-review-pool-"):
                from services.listing_program import recover_waiting_text, retired_turn_id, waiting_text_keys
                mode = terminal.removeprefix("legacy-review-pool-")
                from services.listing_program import ListingExecutor
                monkeypatch.setattr(pool, "listing_executor", ListingExecutor(text_service, None, None))
                if mode == "ready":
                    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
                with actual.transaction() as tx:
                    image_before = actual.read_receipt(tx, "image", owner, child["id"])
                    assert image_before["status"] == "success"
                    original = actual.read_receipt(tx, "text", owner, "review")
                    original["waiting"] = {"reasons": ["bound_account_unavailable"]}
                    if mode == "pending":
                        original["_submission_started"] = True
                    actual.write_receipt(tx, "text", owner, "review", original)
                    if mode == "paused":
                        control = actual.runtime(tx, key)
                        control["admission_control"]["state"] = "paused"
                        actual.set_runtime(tx, key, control)
                    if mode == "different-image":
                        different = actual.read_receipt(tx, "image", owner, child["id"])
                        different["_retired_image_handoff"]["original_id"] = "other-image"
                        actual.write_receipt(tx, "image", owner, child["id"], different)
                if mode == "quota":
                    assert key in waiting_text_keys(actual)
                    assert text_service.read_account_handoff(owner, "review", source="internal:listing")["targets"] == []
                if mode in ("paused", "pending"):
                    assert key not in waiting_text_keys(actual)
                assert recover_waiting_text(text_service, key) is (mode == "quota")
                assert not recover_waiting_text(text_service, key)
                moved_id = retired_turn_id("review")
                with actual.connect() as tx:
                    fresh = actual.read_receipt(tx, "text", owner, "review")
                    moved = actual.read_receipt(tx, "text", owner, moved_id)
                    if mode != "quota":
                        assert fresh["status"] == "queued" and moved is None
                        return
                    assert fresh["status"] == "cancelled"
                    assert moved["_text_account_handoff"]["image_task_ids"] == [child["id"]]
                    assert [r["request_id"] for r in moved["_text_account_handoff"]["context_refs"]] == ["text-1"]
                    assert moved["_supersedes_request_id"] == "review"
                review_claim = pool.claim_next()
                assert review_claim and review_claim.request_id == moved_id
                pool.execute(review_claim)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "text", owner, moved_id)["status"] == "succeeded"
                    assert actual.read_receipt(tx, "image", owner, child["id"]) == image_before
                return
            if terminal in {"legacy-review-paused", "legacy-review-submitted", "legacy-review-unknown", "legacy-review-image", "legacy-review-lineage", "legacy-review-cursor", "legacy-review-root", "legacy-review-fair-mismatch"}:
                from services.conversation_binding_service import ConversationBindingError
                with actual.transaction() as tx:
                    if terminal == "legacy-review-paused":
                        control = actual.runtime(tx, key)
                        control["admission_control"]["state"] = "paused"
                        actual.set_runtime(tx, key, control)
                    elif terminal in {"legacy-review-image", "legacy-review-lineage"}:
                        altered = actual.read_receipt(tx, "image", owner, child["id"])
                        if terminal == "legacy-review-image":
                            altered["upstream_outcome"] = "unknown"
                        else:
                            altered["_retired_image_handoff"]["original_id"] = "foreign-original"
                        actual.write_receipt(tx, "image", owner, child["id"], altered)
                    elif terminal == "legacy-review-root":
                        altered = actual.read_receipt(tx, "image", owner, "queued")
                        altered["_submission_started"] = True
                        actual.write_receipt(tx, "image", owner, "queued", altered)
                    elif terminal == "legacy-review-fair-mismatch":
                        altered = actual.read_receipt(tx, "text", owner, "review")
                        altered["_product_work"]["fairness"]["subject_id"] = "other-subject"
                        actual.write_receipt(tx, "text", owner, "review", altered)
                    else:
                        altered = actual.read_receipt(tx, "text", owner, "review")
                        if terminal == "legacy-review-cursor":
                            altered["request_parent_message_id"] = "other-cursor"
                        else:
                            altered["_submission_started"] = True
                        if terminal == "legacy-review-unknown":
                            altered.update(status="unknown", upstream_outcome="unknown", upstream_unfinished=True)
                        actual.write_receipt(tx, "text", owner, "review", altered)
                with pytest.raises(ConversationBindingError):
                    text_service.read_account_handoff(owner, "review", source="internal:listing", for_submission=True)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "text", owner, "review-child") is None
                return
            offer = text_service.read_account_handoff(owner, "review", source="internal:listing", for_submission=True)
            assert offer["mode"] == "queued_unsent" and offer["original_status"] == "queued"
            if terminal == "legacy-review-recover":
                assert offer["original_bound_model_eligibility"]["state"] == "eligible" and offer["targets"] == []
                same = pool.claim_next()
                assert same and same.request_id == "review"
                pool.execute(same)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "text", owner, "review")["status"] == "succeeded"
                    assert actual.read_receipt(tx, "text", owner, "review-child") is None
                return
            import hashlib
            with actual.connect() as tx:
                copy_row = actual.read_receipt(tx, "text", owner, "text-1")
                copy_hash = tx.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, "text-1")).fetchone()[0]
            copy_ref = {"request_id": "text-1", "input_hash": copy_hash,
                        "result_sha256": hashlib.sha256(copy_row["content"].encode()).hexdigest()}
            wire = {"client_request_id": "review-child", "original_input_hash": offer["original_input_hash"],
                    "target_account_ref": target, "messages": [], "context_refs": [copy_ref],
                    "product_work": offer["product_work"], "mode": "queued_unsent",
                    "expected_product_work_version": offer["expected_product_work_version"]}
            from api.ai import AccountHandoffRequest
            assert AccountHandoffRequest.model_validate(wire).context_refs[0].request_id == "text-1"
            with pytest.raises(ValueError):
                AccountHandoffRequest.model_validate({**wire, "product_work": {**wire["product_work"], "step_ref": "direct-listing.content.copy:review"}})
            _, frozen_messages = text_service.queued_handoff_messages(owner, "review", wire, source="internal:listing")
            assert frozen_messages[-1] == {"role": "user", "content": review_content}
            if terminal == "legacy-review-race":
                from concurrent.futures import ThreadPoolExecutor
                def register(rid):
                    try:
                        return text_service.submit_account_handoff(owner, "review", {**wire, "client_request_id": rid},
                            source="internal:listing", filtered_messages=frozen_messages)["request_id"]
                    except (ConversationBindingError, WorkLifecycleError):
                        return None
                from services.conversation_binding_service import ConversationBindingError
                from services.work_lifecycle import WorkLifecycleError
                with ThreadPoolExecutor(max_workers=2) as workers:
                    results = list(workers.map(register, ["review-child", "review-other"]))
                assert sum(result is not None for result in results) == 1
                with actual.connect() as tx:
                    rows = tx.execute("SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._supersedes_request_id')=?",
                                      (owner, "review")).fetchall()
                assert len(rows) == 1 and rows[0][0] in results
                return
            if terminal in {"legacy-review-empty-ref", "legacy-review-injected"}:
                from services.conversation_binding_service import ConversationBindingError
                bad = {**wire, **({"context_refs": []} if terminal == "legacy-review-empty-ref" else
                                  {"messages": [{"role": "user", "content": "injected"}]})}
                with pytest.raises(ConversationBindingError):
                    text_service.submit_account_handoff(owner, "review", bad, source="internal:listing", filtered_messages=frozen_messages)
                return
            if terminal == "legacy-review-copy-pre":
                from services.conversation_binding_service import ConversationBindingError
                with actual.transaction() as tx:
                    altered = actual.read_receipt(tx, "text", owner, "text-1")
                    altered["content"] = "changed after preview"
                    actual.write_receipt(tx, "text", owner, "text-1", altered)
                with pytest.raises(ConversationBindingError):
                    text_service.submit_account_handoff(owner, "review", wire, source="internal:listing", filtered_messages=frozen_messages)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "text", owner, "review")["status"] == "queued"
                    assert actual.read_receipt(tx, "text", owner, "review-child") is None
                return
            if terminal in {"legacy-review-target", "legacy-review-identity"}:
                from services.conversation_binding_service import ConversationBindingError
                if terminal == "legacy-review-target":
                    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda binding, identity, model:
                                        "model_quota_exhausted" if identity == "other-identity" else "capability_unknown")
                with pytest.raises(ConversationBindingError):
                    text_service.submit_account_handoff(owner, "review", wire, source="internal:listing", filtered_messages=frozen_messages)
                with actual.connect() as tx:
                    assert actual.read_receipt(tx, "text", owner, "review")["status"] == "queued"
                    assert actual.read_receipt(tx, "text", owner, "review-child") is None
                return
            if terminal == "legacy-review-http":
                import api.ai as ai
                async def allow_filter(*_args, **_kwargs): return None
                monkeypatch.setattr(ai, "text_task_service", text_service)
                monkeypatch.setattr(ai, "require_identity", lambda *_args, **_kwargs: {"id": owner, "role": "admin"})
                monkeypatch.setattr(ai, "trusted_source", lambda *_args, **_kwargs: "internal:listing")
                monkeypatch.setattr(ai, "require_chat_text_policy", lambda *_args, **_kwargs: None)
                monkeypatch.setattr(ai, "is_external", lambda *_args, **_kwargs: False)
                monkeypatch.setattr(ai, "filter_or_log", allow_filter)
                app2 = FastAPI()
                app2.include_router(ai.create_router())
                with TestClient(app2) as api_client:
                    prefix = "/api/conversation-bindings/text-requests/review"
                    read = api_client.get(prefix + "/retained-input")
                    assert read.status_code == 200 and read.json()["input"]["messages"] == retained["input"]["messages"]
                    preview = api_client.get(prefix + "/account-handoff")
                    assert preview.status_code == 200 and preview.json()["mode"] == "queued_unsent"
                    submitted = api_client.post(prefix + "/account-handoff", json=wire)
                    assert submitted.status_code == 200 and submitted.json()["request_id"] == "review-child", submitted.text
            else:
                text_service.submit_account_handoff(owner, "review", wire, source="internal:listing", filtered_messages=frozen_messages)
            if terminal == "legacy-review-replay":
                text_service.submit_account_handoff(owner, "review", wire, source="internal:listing", filtered_messages=frozen_messages)
            with actual.connect() as tx:
                successor = actual.read_receipt(tx, "text", owner, "review-child")
                assert successor["_text_account_handoff"]["image_task_ids"] == [child["id"]]
                assert successor["_text_account_handoff"]["context_refs"] == [copy_ref]
                assert actual.read_receipt(tx, "text", owner, "review")["status"] == "cancelled"
        review_claim = pool.claim_next()
        assert review_claim and review_claim.request_id == ("review-child" if terminal.startswith("legacy-review-") else "review")
        if terminal in {"legacy-review-after-pause", "legacy-review-copy"}:
            with actual.transaction() as tx:
                if terminal == "legacy-review-after-pause":
                    controlled = actual.runtime(tx, key)
                    controlled["admission_control"]["state"] = "paused"
                    actual.set_runtime(tx, key, controlled)
                else:
                    altered = actual.read_receipt(tx, "text", owner, "text-1")
                    altered["content"] = "tampered copy"
                    actual.write_receipt(tx, "text", owner, "text-1", altered)
            pool.execute(review_claim)
            with actual.connect() as tx:
                assert actual.read_receipt(tx, "text", owner, "review-child")["_submission_started"] is False
            return
        pool.execute(review_claim)
        with actual.connect() as tx:
            review = actual.read_receipt(tx, "text", owner, review_claim.request_id)
            assert review["status"] == "succeeded" and review["content"] == "synthetic review passed"
        if terminal == "legacy-review-format":
            before = read_projection(actual, owner, sent_root)
            for rid in ("review-format-2", "review-format-3"):
                text_service.submit(owner, {"client_request_id": rid,
                    "client_conversation_id": review["client_conversation_id"],
                    "provider_binding_id": review["provider_binding_id"],
                    "provider_account_identity": review["provider_account_identity"],
                    "conversation_id": review["conversation_id"], "parent_message_id": review["parent_message_id"],
                    "model": "fixture-text", "messages": [{"role": "user", "content": "Correct only the result format."}],
                    "product_work": {"product_ref": "product", "step_ref": "direct-listing.content.main-image-review:" + rid}},
                    source="internal:listing")
                continuation = pool.claim_next()
                assert continuation and continuation.request_id == rid
                pool.execute(continuation)
                with actual.connect() as tx:
                    review = actual.read_receipt(tx, "text", owner, rid)
                    assert review["status"] == "succeeded"
                    assert actual.runtime(tx, key)["active_session"]["request_id"] == "review-child"
                assert read_projection(actual, owner, sent_root) == before
        from services.product_work import ProductWorkService
        lifecycle = ProductWorkService(text_service, images, clock=lambda: 1000.0)
        reappear("returned-after-success", "account", "different-binding")
        assert read_projection(actual, owner, sent_root) == final_projection
        from services.work_lifecycle import WorkLifecycleError
        with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_ARCHIVE_AUTHORITY_CHANGED"):
            lifecycle.close({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, "product")
        assert _accounts.delete_accounts(["returned-after-success"])["removed"] == 1
        closed = lifecycle.close({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, "product")
        assert closed["state"] == "closing"
        archived = []
        def archive_one(who, rid, value):
            with actual.connect() as tx:
                row = actual.read_receipt(tx, "text", who, rid) or actual.read_receipt(tx, "image", who, rid)
            archived.append((rid, value, row["conversation_id"]))
            return {"request_id": rid, "conversation_id": row["conversation_id"], "archived": value}
        text_service.archive_product_work = archive_one
        images.archive_product_work = archive_one
        archives = WorkLifecycleService(text_service, images, clock=pool.clock)
        for _ in range(5):
            archives.process_one()
            state = lifecycle.get({"id": owner, "role": "admin", "_trusted_source": "internal:listing"}, "product")
            if state["state"] == "completed":
                break
        with actual.connect() as tx:
            archive_rows = [json.loads(value) for value, in tx.execute("SELECT value FROM task_runtime WHERE name LIKE 'work:%'")]
        assert state["state"] == "completed", json.dumps([row["archive"] for row in archive_rows])
        if terminal.startswith("legacy-review-"):
            assert {(entry[0], entry[2]) for entry in archived} == {(child["id"], "new-chat"), ("review-format-3" if terminal == "legacy-review-format" else "review-child", "review-handoff-chat")}
        else:
            assert archived == [("review", True, "new-chat")]
        assert read_projection(actual, owner, sent_root) == final_projection


def _quota_fixture(tmp_path, monkeypatch, upstream_model="", *, legacy_turns=1):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import api.generation_completion as api
    from services.image_task_service import ImageTaskService
    from test.test_unknown_turn_recovery import migration

    text, admission, _backend, _legacy = migration(tmp_path, count=legacy_turns)
    accounts_path = tmp_path / "accounts.json"
    accounts = json.loads(accounts_path.read_text())
    for index, account in enumerate(accounts):
        account.update(limits_progress=[{"feature_name": "image_gen", "remaining": 9}],
                       capacity_observed_at=datetime.now(timezone.utc).isoformat())
        if index == 1:
            account["limits_progress"][0]["remaining"] = 0
    accounts_path.write_text(json.dumps(accounts))
    images = ImageTaskService(tmp_path / "images.json", admission=admission, store=text.store)
    service = GenerationCompletionService(text, images, WorkLifecycleService(text, images, clock=admission.clock),
                                          clock=admission.clock)
    admin = {"id": "admin", "role": "admin", "external_image_client": True,
             "_trusted_source": "internal:listing"}
    source = (b"\x89PNG\r\n\x1a\noriginal-main-image", "main.png", "image/png")
    mask = (b"\x89PNG\r\n\x1a\noriginal-mask", "mask.png", "image/png")
    images.submit_edit(admin, client_task_id="legacy-2344", prompt="keep this main product image",
                       model="gpt-image-2", size=None, images=[source], masks=[mask], upstream_model=upstream_model,
                       product_work={"product_ref": "P-2344", "step_ref": "main-image"})
    with text.store.transaction() as db:
        root = text.store.read_receipt(db, "image", "admin", "legacy-2344")
        root.update(retain_receipt=False, status="error", error_code="NO_IMAGE_GENERATED",
                    upstream_outcome="failed", upstream_unfinished=False, _submission_started=True,
                    _authoritative_failure_reason="image_generation_quota_exhausted",
                    provider_binding_id="binding-0", provider_account_identity="account-0",
                    client_conversation_id="old-client", conversation_id="old-conversation",
                    request_message_id="old-request")
        parent = text.store.runtime(db, root["_product_work_key"])
        parent.update(state="active", slot_held=True)
        text.store.set_runtime(db, parent["key"], parent)
        text.store.write_receipt(db, "image", "admin", "legacy-2344", root)
    monkeypatch.setattr(api, "get_generation_completion_service", lambda: service)
    from types import SimpleNamespace
    from api.company_requests import company_request_boundary
    from api.external_images import external_image_boundary
    monkeypatch.setattr("api.support.config", SimpleNamespace(auth_key="test-only-quota-admin"))
    app = FastAPI(); app.include_router(api.create_router("image")); app.include_router(api.create_router("text"))
    app.middleware("http")(external_image_boundary)
    app.middleware("http")(company_request_boundary)
    client = TestClient(app, raise_server_exceptions=False, headers={"Authorization": "Bearer test-only-quota-admin"})
    return text, admission, images, service, admin, source, mask, client


@pytest.mark.parametrize("review_retry", [False, True])
@pytest.mark.parametrize("upstream_model", ["", "gpt-5-5-extended"])
def test_legacy_admin_edit_quota_api_reuses_saved_bytes_on_new_account_then_closes_both_sessions(tmp_path, monkeypatch, review_retry, upstream_model):
    """API -> frozen edit bytes -> alternate-account admission -> close/archive."""
    import api.generation_completion as api
    from api.company_requests import PREFIX
    from api.support import require_identity
    from services.product_work import ProductWorkService

    text, admission, images, service, admin, source, mask, client = _quota_fixture(
        tmp_path, monkeypatch, upstream_model)
    accounts_path = tmp_path / "accounts.json"
    company_headers = {"X-Workbench-Company-Org": "org", "X-Workbench-Company-User": "user",
                       "X-Workbench-Expected-User": "user",
                       "X-Workbench-Company-Connector": "1f084f01-d4b2-4080-8bce-b926f31cc454"}
    path = "/api/image-tasks/legacy-2344/completion"
    for url, headers in ((PREFIX + path, company_headers), (path, {"X-Workbench-Image-Client": "1"})):
        assert client.post(url, json={"action": "quota_failover"}, headers=headers).status_code == 403
        assert client.get(url + "?action=quota_failover", headers=headers).status_code == 403
    no_child = client.get(path + "?action=quota_failover")
    assert no_child.status_code == 409 and no_child.json()["detail"]["code"] == "COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED"
    real_submit = images._submit
    rejected_submit = []
    monkeypatch.setattr(images, "_submit", lambda *_args, **_kwargs: rejected_submit.append(True))
    with text.store.connect() as db:
        baseline = copy.deepcopy(text.store.read_receipt(db, "image", "admin", "legacy-2344"))
    def rejected(**changes):
        with text.store.transaction() as db:
            text.store.write_receipt(db, "image", "admin", "legacy-2344", {**baseline, **changes})
        return client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert rejected(status="unknown", upstream_outcome="unknown").status_code == 409
    assert rejected(_authoritative_failure_reason=None).status_code == 409
    assert rejected(_source="public").status_code == 403
    assert rejected(_completion={"quota_failover": True, "replacement_id": "forged", "max_extra_requests": 1}).status_code == 409
    monkeypatch.setattr(api, "require_identity", lambda *_args, **_kwargs: {**admin, "id": "foreign"})
    assert client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"}).status_code == 404
    monkeypatch.setattr(api, "require_identity", require_identity)
    with text.store.transaction() as db:
        text.store.write_receipt(db, "image", "admin", "legacy-2344", baseline)
    with text.store.connect() as db:
        multi_input = text.store.load_input(baseline["_input_ref"])
    multi_input["payload"]["n"] = 2
    multi_ref = text.store.save_input(multi_input)
    multiple = rejected(_input_ref=multi_ref)
    assert multiple.status_code == 409
    assert multiple.json()["detail"]["code"] == "COMPLETION_SINGLE_OUTPUT_REQUIRED"
    with text.store.transaction() as db:
        text.store.write_receipt(db, "image", "admin", "legacy-2344", baseline)
    assert rejected_submit == []
    monkeypatch.setattr(images, "_submit", real_submit)
    # A process loss after the durable prepared input, before child acceptance,
    # leaves exactly one reserved ID; the repeat must submit that same input.
    monkeypatch.setattr(images, "_submit", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("interrupted")))
    interrupted = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert interrupted.status_code == 500
    with text.store.connect() as db:
        reserved = text.store.read_receipt(db, "image", "admin", "legacy-2344")["_completion"]["replacement_id"]
    monkeypatch.setattr(images, "_submit", real_submit)
    response = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert response.status_code == 200, response.text
    attempt_id = response.json()["attempt_id"]
    assert attempt_id == reserved
    assert response.json()["created"] is True and response.json()["status"] == "queued"
    assert client.post("/api/chat-requests/legacy-2344/completion", json={"action": "quota_failover"}).status_code == 400
    with text.store.connect() as db:
        child = text.store.read_receipt(db, "image", "admin", attempt_id)
        frozen = text.store.load_input(child["_input_ref"])
    assert frozen["mode"] == "edit" and frozen["payload"]["images"] == [source]
    assert frozen["payload"]["mask"] == [mask] and frozen["payload"]["n"] == 1
    assert frozen["payload"].get("upstream_model") == upstream_model
    assert not {"provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"} & frozen["payload"].keys()
    with text.store.connect() as db:
        queued_before = (copy.deepcopy(text.store.read_receipt(db, "image", "admin", "legacy-2344")),
                         copy.deepcopy(text.store.read_receipt(db, "image", "admin", attempt_id)))
    queued_read = client.get("/api/image-tasks/legacy-2344/completion?action=quota_failover")
    assert queued_read.status_code == 200 and queued_read.json()["attempt_id"] == attempt_id
    assert {k: v for k, v in response.json().items() if k not in {"created", "existing"}} == {k: v for k, v in queued_read.json().items() if k not in {"created", "existing"}}
    assert queued_read.json()["product_work"] == {"protocol": "product-work-v1", "product_ref": "P-2344", "step_ref": "main-image"}
    assert queued_read.json()["attempt_authority"] == {key: None for key in (
        "provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id")}
    with text.store.connect() as db:
        assert queued_before == (text.store.read_receipt(db, "image", "admin", "legacy-2344"),
                                 text.store.read_receipt(db, "image", "admin", attempt_id))
    def image_handler(payload):
        from services.request_context import current_request
        context = current_request.get()
        context.before_send()
        assert payload["provider_account_identity"] == "account-1"
        assert payload["prompt"] == "keep this main product image"
        assert payload["upstream_model"] == upstream_model
        assert payload["images"] == [source] and payload["mask"] == [mask]
        assert not payload.get("conversation_id")
        assert not payload.get("parent_message_id")
        context.release_turn()  # The paced upstream transport releases its request turn.
        return {"data": [{"b64_json": "c2F2ZWQ="}],
                "_provider_binding_id": payload["provider_binding_id"],
                "_provider_account_identity": payload["provider_account_identity"],
                "_conversation_id": "new-conversation", "_parent_message_id": "new-parent"}
    images.edit_handler = image_handler
    def finish(context, body):
        images._run_task("admin:" + context.request_id, body["mode"], body["payload"], body["identity"], "gpt-image-2")
    admission.register("image", finish)
    # No eligible second account initially: child remains the one queued row.
    assert admission.claim_next() is None
    accounts = json.loads(accounts_path.read_text())
    accounts[1]["limits_progress"][0]["remaining"] = 9
    accounts[1]["capacity_observed_at"] = datetime.now(timezone.utc).isoformat()
    accounts_path.write_text(json.dumps(accounts))
    context = admission.claim_next()
    assert context and context.request_id == attempt_id
    bound_read = client.get(path + "?action=quota_failover")
    assert bound_read.status_code == 200
    assert bound_read.json()["attempt_authority"]["provider_account_identity"] == "account-1"
    admission.execute(context)
    selected = service.read("image", admin, "legacy-2344")
    assert selected["selected_id"] == attempt_id
    repeated = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert repeated.status_code == 200 and repeated.json()["attempt_id"] == attempt_id
    assert repeated.json()["existing"] is True and repeated.json()["created"] is False
    assert repeated.json()["status"] == "succeeded"
    archive_tail = (_complete_unsent_review_retry(client, text, admission, attempt_id, monkeypatch)
                    if review_retry else attempt_id)
    product = ProductWorkService(text, images, clock=admission.clock)
    closed = product.close(admin, "P-2344")
    assert closed["archive"]["total"] == 2 and closed["state"] == "closing"
    closing_repeat = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert closing_repeat.status_code == 200 and closing_repeat.json()["attempt_id"] == attempt_id
    archived = []
    def archive(owner, request_id, value):
        with text.store.connect() as db:
            target = (text.store.read_receipt(db, "image", owner, request_id)
                      or text.store.read_receipt(db, "text", owner, request_id))
        archived.append((request_id, value))
        return {"request_id": request_id, "conversation_id": target["conversation_id"], "archived": value}
    images.archive_product_work = archive
    text.archive_product_work = archive
    for _ in range(8):
        service.lifecycle.process_one()
        if product.get(admin, "P-2344")["state"] == "completed":
            break
    assert {request_id for request_id, value in archived if value} == {"legacy-2344", archive_tail}
    completed = product.get(admin, "P-2344")
    assert completed["state"] == "completed" and completed["archive"] == {"total": 2, "confirmed": 2, "pending": 0}
    final_repeat = client.post("/api/image-tasks/legacy-2344/completion", json={"action": "quota_failover"})
    assert final_repeat.status_code == 200 and final_repeat.json()["attempt_id"] == attempt_id
    closed_read = client.get("/api/image-tasks/legacy-2344/completion?action=quota_failover")
    assert closed_read.status_code == 200 and closed_read.json()["attempt_authority"] == {
        "provider_binding_id": "binding-1", "provider_account_identity": "account-1",
        "client_conversation_id": closed_read.json()["attempt_authority"]["client_conversation_id"],
        "conversation_id": "new-conversation", "parent_message_id": "new-parent",
    }
    with text.store.connect() as db:
        original = text.store.read_receipt(db, "image", "admin", "legacy-2344")
    assert original["status"] == "error" and original["error_code"] == "NO_IMAGE_GENERATED"


def _complete_unsent_review_retry(client, text, admission, image_id, monkeypatch):
    from services.conversation_binding_service import ConversationBindingError, conversation_binding_service
    from services.request_context import current_request
    with text.store.connect() as db:
        image = text.store.read_receipt(db, "image", "admin", image_id)
    metadata = {"product_ref": "P-2344", "step_ref": "direct-listing.content.main-image-review:review-Q"}
    authority = {k: image[k] for k in ("provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id", "parent_message_id")}
    body = {"client_request_id": "review-Q", "model": "fixture-text", **authority,
            "messages": [{"role": "user", "content": "review the saved image"}], "product_work": metadata}
    def fail_before_send(_body, on_cursor):
        raise ConversationBindingError("fixture stale parent", code="CONVERSATION_BINDING_MISMATCH")
    text.runner = fail_before_send
    admission.register("text", lambda ctx, value: text._run(ctx.owner, ctx.request_id, value))
    text.submit("admin", body, source="internal:listing")
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == "review-Q"
    admission.execute(ctx)
    admission.clock.now += 1000  # Retire the historical lease, without clearing the failed original.
    with text.store.connect() as db:
        original = text.store.read_receipt(db, "text", "admin", "review-Q")
    assert original["upstream_outcome"] == "not_sent" and original["_submission_started"] is False
    monkeypatch.setattr(conversation_binding_service, "bound_unsent_retry_cursor", lambda _r, **_kwargs: authority)
    path = "/api/chat-requests/review-Q/completion"
    missing = client.get(path + "?action=retry")
    assert missing.status_code == 404 and missing.json()["detail"]["code"] == "TASK_ATTEMPT_NOT_FOUND"
    response = client.post(path, json={"action": "retry"})
    assert response.status_code == 200, response.text
    retry_id = response.json()["attempt_id"]
    assert client.post(path, json={"action": "retry"}).json()["attempt_id"] == retry_id
    def finish_review(value, on_cursor):
        assert value["product_work"] == metadata and value["messages"] == body["messages"]
        current_request.get().before_send()
        return {"content": "review saved", "parent_message_id": "review-final"}
    text.runner = finish_review
    ctx = admission.claim_next()
    assert ctx and ctx.request_id == retry_id
    admission.execute(ctx)
    admission.update_claim(ctx, _claim_id=None, _claim_until=0, _turn_reserved=False)
    with text.store.connect() as db:
        assert text.store.read_receipt(db, "text", "admin", "review-Q") == original
        saved = text.store.read_receipt(db, "text", "admin", retry_id)
        assert saved["status"] == "succeeded" and saved["content"] == "review saved"
    result = client.get(path + "?action=retry")
    assert result.json()["attempt_id"] == retry_id and result.json()["result_ready"] is True
    return retry_id



QUOTA_PATH = "/api/image-tasks/legacy-2344/completion"
QUOTA_START = {"action": "quota_failover", "continue_on_quota": True}
QUOTA_READ = QUOTA_PATH + "?action=quota_failover&continue_on_quota=true"


def _rotation(tmp_path, monkeypatch, *, count=3, active_session=False, legacy_turns=0, declines=1):
    import time
    text, admission, images, service, admin, source, mask, client = _quota_fixture(
        tmp_path, monkeypatch, legacy_turns=legacy_turns)
    admission.clock.now = time.time()
    admission.generation_completion = service
    accounts_path = tmp_path / "accounts.json"
    rows = json.loads(accounts_path.read_text())[:count]
    rows[0]["capacity_observed_at"] = datetime.fromtimestamp(admission.clock() - 5, timezone.utc).isoformat()
    for i in range(1, count):
        account = copy.deepcopy(rows[0])
        account.update(access_token=f"fixture-{i}", account_id=f"physical-{i}",
                       provider_account_identity=f"account-{i}", conversation_binding_ids=[f"binding-{i}"])
        if i < len(rows):
            rows[i] = account
        else:
            rows.append(account)
    accounts_path.write_text(json.dumps(rows))
    if active_session:
        with text.store.transaction() as db:
            root = text.store.read_receipt(db, "image", "admin", "legacy-2344")
            parent = text.store.runtime(db, root["_product_work_key"])
            parent["active_session"] = {"request_id": "legacy-2344", "session_epoch": 2,
                "product_version": parent.get("version", 1),
                **{k: root[k] for k in ("client_conversation_id", "provider_binding_id", "provider_account_identity")}}
            text.store.set_runtime(db, parent["key"], parent)

    def read(rid):
        with text.store.connect() as db:
            return text.store.read_receipt(db, "image", "admin", rid)

    calls = []
    def finish(context, body):
        assert body["payload"]["images"] == [source] and body["payload"]["mask"] == [mask]
        assert body["payload"]["prompt"] == "keep this main product image"
        context.before_send()
        account = read(context.request_id)["provider_account_identity"]
        calls.append((context.request_id, account))
        context.release_turn()
        common = dict(upstream_unfinished=False, conversation_id="session-" + context.request_id,
                      parent_message_id="answer-" + context.request_id, request_message_id="user-" + context.request_id)
        if len(calls) <= declines:
            admission.update_claim(context, status="error", error_code="NO_IMAGE_GENERATED",
                                   upstream_outcome="failed", _authoritative_failure_reason=FAILURE_REASON, **common)
        else:
            admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
                                   result_file_ids=["file-winner"], upstream_outcome="generated", **common)

    admission.register("image", finish)
    return service, admission, client, read, calls, admin


@pytest.mark.parametrize("active_session", [False, True])
def test_quota_pool_rotates_twice_without_another_client_request_and_archives_every_session(
        tmp_path, monkeypatch, active_session):
    import time
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=active_session)
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.text
    first_id = response.json()["attempt_id"]
    # Only the original submission is made. No GET, external retry, artificial
    # process_one, clock jump or manual scheduler tick can advance this case.
    admission.start()
    try:
        until = time.monotonic() + 8
        while time.monotonic() < until:
            if len(calls) == 2 and read(calls[1][0]).get("status") == "success" and not read(calls[1][0]).get("_executing"):
                break
            time.sleep(.025)
    finally:
        admission.stop(timeout=3)
    assert len(calls) == 2 and calls[0][0] == first_id, (calls, read("legacy-2344").get("_completion"))
    assert {a for _, a in calls} == {"account-1", "account-2"}
    second_id = calls[1][0]
    assert first_id != second_id
    assert eligible_original(read(first_id)) and eligible_original(read("legacy-2344"))
    selected = client.get(QUOTA_READ)
    assert selected.status_code == 200
    result = selected.json()
    assert result["original_id"] == "legacy-2344" and result["attempt_id"] == second_id
    assert result["status"] == "succeeded" and result["result_ready"]
    assert [x["attempt_id"] for x in result["quota_continuation"]["exhausted"]] == ["legacy-2344", first_id]
    assert result["quota_continuation"]["restored_at"] is None
    assert client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"] == second_id
    assert service.read("image", admin, "legacy-2344")["selected_id"] == second_id
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    archived = []
    def archive(owner, request_id, value):
        archived.append(request_id)
        return {"request_id": request_id, "conversation_id": read(request_id)["conversation_id"], "archived": value}
    service.images.archive_product_work = archive
    closed = product.close(admin, "P-2344")
    assert closed["archive"]["total"] == 3
    for _ in range(10):
        service.lifecycle.process_one()
        if product.get(admin, "P-2344")["state"] == "completed":
            break
    assert sorted(archived) == sorted(["legacy-2344", first_id, second_id])
    assert product.get(admin, "P-2344")["state"] == "completed"
    assert len(calls) == 2



def test_quota_wait_releases_product_and_only_reuses_an_account_with_new_capacity(tmp_path, monkeypatch):
    from services.product_work import admission_slot_held
    import time
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, count=2)
    admission.clock.now = time.time() - 3
    initial = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    assert first.request_id == initial["attempt_id"]
    admission.execute(first)
    service.process_one()
    pending = client.get(QUOTA_READ).json()
    second_id = pending["attempt_id"]
    assert second_id != first.request_id
    assert read(second_id)["_submission_started"] is False
    assert admission.claim_next() is None
    blocked_at = admission.clock()
    assert admission._quota_checks == {"account-0": blocked_at + 1800, "account-1": blocked_at + 1800}
    with service.store.connect() as db:
        waiting = service.store.read_receipt(db, "image", "admin", second_id)
        parent = service.store.runtime(db, waiting["_product_work_key"])
        assert waiting["waiting"]["action"] == "check_account_quota"
        assert not admission_slot_held(parent)
        assert parent["admission_control"]["state"] == "active"
    checks = []
    monkeypatch.setattr(admission.accounts, "refresh_image_capability", checks.append)
    admission._refresh_waiting_image_capabilities()
    for _ in range(3):
        assert admission.claim_next() is None
        assert client.get(QUOTA_READ).json()["attempt_id"] == second_id
    assert checks == [] and len(calls) == 1
    now = time.time()
    admission.clock.now = now
    admission.accounts.update_account("fixture-0", {
        "capacity_observed_at": datetime.fromtimestamp(now - .5, timezone.utc).isoformat(),
        "capacity_used_since_observation": False,
        "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    chosen = admission.claim_next()
    assert chosen is not None and chosen.request_id == second_id
    admission.execute(chosen)
    final = client.get(QUOTA_READ).json()
    assert final["quota_continuation"]["restored_at"] > blocked_at
    assert final["result_ready"] and final["attempt_id"] == second_id
    assert calls == [(first.request_id, "account-1"), (second_id, "account-0")]


@pytest.mark.parametrize("changed", [
    {"_authoritative_failure_reason": None},
    {"upstream_outcome": "unknown"},
    {"_recovery_paused": True},
    {"result_file_ids": ["late-result"]},
    {"_pending_image_output": {"ref": "pending"}},
    {"recovery_phase": "download_image_result"},
    {"_completion_of": "foreign"},
    {"request_hash": "wrong"},
    {"_submission_started": False},
])
def test_unproved_quota_failures_cannot_rotate_or_send(tmp_path, monkeypatch, changed):
    service, admission, client, read, calls, _ = _rotation(tmp_path, monkeypatch)
    result = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    admission.execute(first)
    with service.store.transaction() as db:
        row = service.store.read_receipt(db, "image", "admin", first.request_id)
        row.update(changed)
        service.store.write_receipt(db, "image", "admin", first.request_id, row)
    service.process_one()
    assert read("legacy-2344")["_completion"]["replacement_id"] == result["attempt_id"]
    assert admission.claim_next() is None
    assert calls == [(first.request_id, calls[0][1])]


def _depleted_pair(tmp_path, monkeypatch, *, legacy_turns=0):
    import time
    service, admission, client, read, calls, admin = _rotation(
        tmp_path, monkeypatch, count=2, legacy_turns=legacy_turns)
    admission.clock.now = int(time.time()) - 2
    initial = client.post(QUOTA_PATH, json=QUOTA_START).json()
    first = admission.claim_next()
    assert first.request_id == initial["attempt_id"]
    admission.execute(first)
    service.process_one()
    follow = client.get(QUOTA_READ).json()["attempt_id"]
    assert follow != first.request_id and admission.claim_next() is None
    assert len(calls) == 1
    return service, admission, client, read, calls, follow


def test_refused_image_waits_real_half_hours_across_restart_without_probe_sends(tmp_path, monkeypatch):
    from test.test_pool_admission import build
    service, admission, client, read, calls, pending = _depleted_pair(tmp_path, monkeypatch)
    clock = admission.clock
    start = clock()

    class WallClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(clock(), tz)
    monkeypatch.setattr("services.owned_accounts.datetime", WallClock)
    for i in range(2):
        admission.accounts.update_account(f"fixture-{i}", {"capacity_used_since_observation": True}, quiet=True)
    # Recreate both the schedulers and the SQLite reader. Metadata from before
    # the refusal is unusable even if it used to show a positive balance.
    clock.now += 35
    accounts, _, restarted = build(tmp_path, clock)
    assert restarted.claim_next() is None
    assert restarted._quota_checks == {"account-0": start + 1800, "account-1": start + 1800}
    checks = []
    by_ref = {accounts.pool_account_ref(row): row["access_token"]
              for row in json.loads((tmp_path / "accounts.json").read_text())}

    def refresh(ref):
        checks.append((clock() - start, by_ref[ref]))
        remaining = int(clock() - start >= 3600 and by_ref[ref] == "fixture-0")
        accounts.update_account(by_ref[ref], {
            "capacity_used_since_observation": False,
            "limits_progress": [{"feature_name": "image_gen", "remaining": remaining}],
            "capacity_observed_at": datetime.fromtimestamp(clock(), timezone.utc).isoformat()}, quiet=True)

    accounts.refresh_image_capability = refresh
    for delta in (35, 70, 1799, 1800, 1810, 1900, 3599):
        clock.now = start + delta
        restarted._refresh_waiting_image_capabilities()
        assert restarted.claim_next() is None
        assert len(checks) == (0 if delta < 1800 else 2)
        assert len(calls) == 1 and read(pending)["_submission_started"] is False
        assert client.get(QUOTA_READ).json()["attempt_id"] == pending
    clock.now = start + 3600
    assert restarted._refresh_waiting_image_capabilities()
    assert sorted(checks) == [(at, f"fixture-{i}") for at in (1800, 3600) for i in range(2)]
    choice = restarted.claim_next()
    assert choice is not None and choice.request_id == pending
    assert read(pending)["_quota_restored_at"] == start + 3600
    assert len(calls) == 1


def test_positive_refresh_does_not_displace_unknown_turn_on_same_account(tmp_path, monkeypatch):
    import time
    service, admission, client, read, calls, pending = _depleted_pair(tmp_path, monkeypatch, legacy_turns=1)
    admission.clock.now = time.time()
    admission.accounts.update_account("fixture-0", {
        "capacity_observed_at": datetime.fromtimestamp(admission.clock() - .1, timezone.utc).isoformat(),
        "capacity_used_since_observation": False,
        "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    assert admission.claim_next() is None
    assert read(pending)["waiting"]["reasons"] == ["resource_full"]
    assert len(calls) == 1
    with service.store.connect() as db:
        old = service.store.read_receipt(db, "text", "owner", "old-0")
        assert old["upstream_outcome"] == "unknown" and old["request_message_id"] == "user-0"


def _through_refusal(tmp_path, monkeypatch, *, legacy=False):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    data = {"action": "quota_failover"} if legacy else QUOTA_START
    started = client.post(QUOTA_PATH, json=data).json()
    claim = admission.claim_next()
    assert started["attempt_id"] == claim.request_id
    admission.execute(claim)
    return service, admission, client, read, calls, admin, claim.request_id


def test_quota_restart_checks_frozen_caller_and_refuses_replaced_authority(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    with service.store.transaction() as db:
        original = service.store.read_receipt(db, "image", "admin", "legacy-2344")
        saved = service.store.load_input(original["_input_ref"])
        assert saved["identity"]["role"] == "admin" and saved["identity"]["_trusted_source"] == "internal:listing"
        saved["identity"]["role"] = "user"
        original["_input_ref"] = service.store.save_input(saved)
        service.store.write_receipt(db, "image", "admin", "legacy-2344", original)
    for _ in range(3):
        service.process_one()
    state = read("legacy-2344")["_completion"]
    assert state.get("replacement_id") == first
    assert state.get("state") == "needs_attention"
    assert state.get("reason") == "COMPLETION_QUOTA_FAILOVER_NOT_AUTHORIZED"
    assert admission.claim_next() is None and len(calls) == 1
    assert client.post(QUOTA_PATH, json=QUOTA_START).status_code >= 400


def test_confirmed_quota_decline_still_retiring_is_only_read_and_can_finish(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    def set_busy(busy):
        with service.store.transaction() as db:
            row = service.store.read_receipt(db, "image", "admin", first)
            row["_executing"] = busy
            service.store.write_receipt(db, "image", "admin", first, row)
    set_busy(True)
    for _ in range(2):
        service.process_one()
        projection = client.get(QUOTA_READ).json()
        assert projection["status"] == "unknown" and "failure_reason" not in projection
        assert projection["attempt_id"] == first
    assert len(calls) == 1
    set_busy(False)
    service.process_one()
    follow = client.get(QUOTA_READ).json()
    assert follow["attempt_id"] != first
    assert follow["quota_continuation"]["exhausted"][-1]["attempt_id"] == first


def test_legacy_second_refusal_requires_explicit_upgrade_then_moves_only_once(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch, legacy=True)
    service.process_one()
    old = client.get(QUOTA_PATH + "?action=quota_failover").json()
    assert len(old) == 10 and old["attempt_id"] == first
    for _ in range(2):
        peek = client.get(QUOTA_READ).json()
        assert peek["attempt_id"] == first and peek["failure_reason"] == FAILURE_REASON
        assert "quota_continuation" not in peek
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.json()
    upgraded = response.json()
    assert [a["attempt_id"] for a in upgraded["quota_continuation"]["exhausted"]] == ["legacy-2344", first]
    for _ in range(2):
        service.process_one()
        assert client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"] == upgraded["attempt_id"]
    claim = admission.claim_next()
    assert claim.request_id == upgraded["attempt_id"]
    admission.execute(claim)
    assert len(calls) == 2 and client.get(QUOTA_READ).json()["result_ready"] is True


def test_submission_interrupt_recovers_exact_reserved_quota_attempt_without_replaying(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    register = service.images._submit
    attempts = []
    def transient(identity, **kwargs):
        attempts.append(kwargs["client_task_id"])
        if len(attempts) == 1:
            raise OSError("interrupted before image registration")
        return register(identity, **kwargs)
    monkeypatch.setattr(service.images, "_submit", transient)
    start = admission.clock()
    service.process_one()
    saved = read("legacy-2344")["_completion"]
    second = saved["replacement_id"]
    assert second != first and attempts == [second]
    assert saved["next_at"] == start + service.RECHECK_SECONDS
    assert saved["reason"] == "COMPLETION_REGISTRATION_UNAVAILABLE"
    # A reservation already owns the next turn. A viewer holding the previous
    # receipt must wait for registration, never POST a replacement or pause.
    waiting = client.get(QUOTA_READ)
    assert waiting.status_code == 409
    assert waiting.json()["detail"]["code"] == "COMPLETION_QUOTA_FAILOVER_PENDING"
    assert read("legacy-2344")["_completion"] == saved
    service.process_one()
    assert attempts == [second] and admission.claim_next() is None
    admission.clock.now = saved["next_at"]
    resumed = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    resumed.process_one()
    assert attempts == [second, second]
    assert client.get(QUOTA_READ).json()["attempt_id"] == second
    claim = admission.claim_next()
    assert claim.request_id == second
    admission.execute(claim)
    assert len(calls) == 2 and client.get(QUOTA_READ).json()["result_ready"] is True


def test_quota_registration_preserves_root_and_never_resaves_unrelated_images(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    service.images.submit_generation(admin, client_task_id="independent-image", prompt="other product",
                                     model="gpt-image-2", size=None)
    unrelated = read("independent-image")
    writes = []
    save = service.store.write_receipt

    def record(db, kind, owner, rid, receipt):
        if kind == "image":
            writes.append(rid)
        return save(db, kind, owner, rid, receipt)

    monkeypatch.setattr(service.store, "write_receipt", record)
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200, response.json()
    current = response.json()["attempt_id"]
    assert "independent-image" not in writes and read("independent-image") == unrelated
    root = read("legacy-2344")
    assert root["_completion"]["registered_id"] == current and root["_completion"]["next_at"] is None
    assert root["_attempt_reason"] == "ATTEMPT_REPLACED_NEW_ACCOUNT"
    assert not calls


def test_stale_resume_never_poisoned_another_callers_reserved_attempt(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    original_register = service.images._submit
    original_failover = service.quota_failover
    resumed, reserved, release = Event(), Event(), Event()
    def pause_before_register(identity, **params):
        reserved.set()
        assert release.wait(5)
        return original_register(identity, **params)
    def pause_old_reader(*args, **params):
        if params.get("expected_attempt") == first:
            resumed.set()
            assert reserved.wait(5)
        return original_failover(*args, **params)
    monkeypatch.setattr(service.images, "_submit", pause_before_register)
    monkeypatch.setattr(service, "quota_failover", pause_old_reader)
    with ThreadPoolExecutor(max_workers=2) as workers:
        old = workers.submit(service.process_one)
        assert resumed.wait(5)
        second = workers.submit(original_failover, admin, "legacy-2344", continue_on_quota=True)
        try:
            assert reserved.wait(5)
            old.result(timeout=5)
            state = read("legacy-2344")["_completion"]
            assert state["replacement_id"] != first and state["state"] == "replacement_pending"
        finally:
            release.set()
    result = second.result()
    state = read("legacy-2344")["_completion"]
    assert result["attempt_id"] == state["registered_id"] == state["replacement_id"]
    assert "reason" not in state and state["next_at"] is None
    assert admission.claim_next().request_id == state["registered_id"] and len(calls) == 1


def test_waiting_quota_replacement_does_not_retire_a_live_sibling(tmp_path, monkeypatch):
    from services.product_work import before_send, ensure_product_work, record_slot
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    root = read("legacy-2344")
    response = client.post(QUOTA_PATH, json=QUOTA_START)
    assert response.status_code == 200
    pending = response.json()["attempt_id"]
    key = root["_product_work_key"]
    sibling = {k: root[k] for k in ("_source", "provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id")}
    sibling.update(request_id="sibling", status="running", _turn_reserved=True, _executing=True,
                   _claim_id="live", _claim_until=admission.clock()+400,
                   _sequence=root["_sequence"]+2, model="fixture-text", _route="chat")
    with service.store.transaction() as db:
        ensure_product_work(service.store, db, "text", "admin", "sibling", sibling,
                            {"product_ref": "P-2344", "step_ref": "independent"}, source=root["_source"])
        db.execute("INSERT INTO requests (owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                   ("admin", "sibling", "fixture", json.dumps(sibling)))
        record_slot(service.store, db, sibling)
        before_send(service.store, db, sibling)
        parent = service.store.runtime(db, key)
        assert parent["active_session"]["request_id"] == "legacy-2344"
        assert parent["_quota_pending"] == pending
    assert admission.claim_next() is None and calls == []
    with service.store.transaction() as db:
        sibling.update(status="succeeded", _turn_reserved=False, _executing=False,
                       upstream_outcome="generated", upstream_unfinished=False, content="saved")
        service.store.write_receipt(db, "text", "admin", "sibling", sibling)
    claim = admission.claim_next()
    assert claim and claim.request_id == pending
    admission.execute(claim)
    with service.store.connect() as db:
        assert service.store.runtime(db, key)["active_session"]["request_id"] == pending
        assert service.store.read_receipt(db, "text", "admin", "sibling")["content"] == "saved"
    assert len(calls) == 1


def _save_late_image(service, request_id):
    with service.store.transaction() as db:
        row = service.store.read_receipt(db, "image", "admin", request_id)
        row.update(status="success", upstream_outcome="generated", upstream_unfinished=False,
                   _turn_reserved=False, _executing=False, error_code=None, binding_status="bound",
                   parent_message_id=row.get("parent_message_id") or "late-parent",
                   data=[{"b64_json": "bGF0ZQ=="}], result_file_ids=["late-file"])
        service.store.write_receipt(db, "image", "admin", request_id, row)


@pytest.mark.parametrize("which", ["original", "middle"])
@pytest.mark.parametrize("claimed", [False, True])
def test_late_quota_image_keeps_one_result_cancels_only_unsent_and_archives(tmp_path, monkeypatch, which, claimed):
    from services.product_work import ProductWorkService, current_product_session
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    first = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    selected = "legacy-2344"
    if which == "middle":
        admission.execute(admission.claim_next())
        service.process_one()
        selected = first
    pending = client.get(QUOTA_READ).json()["attempt_id"]
    claim = admission.claim_next() if claimed else None
    if claimed:
        assert claim.request_id == pending
    _save_late_image(service, selected)
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    restarted.process_one()
    assert read("legacy-2344")["_completion"].get("selected_id") == selected
    for _ in range(2):
        restarted.process_one()
        projection = client.get(QUOTA_READ)
        assert projection.status_code == 200, projection.json()
        result = projection.json()
        assert result["result_ready"] and result["attempt_id"] == selected
        retired = result["quota_continuation"]["retired"]
        assert retired["attempt_id"] == pending and retired["outcome"] == "not_sent"
        assert restarted.read("image", admin, "legacy-2344")["result"]["id"] == selected
    with service.store.connect() as db:
        parent = service.store.runtime(db, read(selected)["_product_work_key"])
        assert "_quota_pending" not in parent and current_product_session(parent, read(selected))
    assert read(pending)["upstream_outcome"] == "not_sent"
    assert read(pending)["_submission_started"] is False and admission.claim_next() is None
    assert len(calls) == int(which == "middle")
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    archived = []
    def archive(owner, rid, value):
        archived.append(rid)
        return {"request_id": rid, "conversation_id": read(rid)["conversation_id"], "archived": value}
    service.images.archive_product_work = archive
    assert product.close(admin, "P-2344")["state"] == "closing"
    for _ in range(4):
        service.lifecycle.process_one()
    assert product.get(admin, "P-2344")["state"] == "completed"
    assert set(archived) == {"legacy-2344", selected}
    assert read(selected)["result_file_ids"] == ["late-file"]


def test_late_middle_cannot_replace_started_or_completed_current_image(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    claim = admission.claim_next()
    def finish(context, body):
        context.before_send()
        calls.append((context.request_id, read(context.request_id)["provider_account_identity"]))
        _save_late_image(service, first)
        service.process_one()
        pending = client.get(QUOTA_READ)
        assert pending.status_code == 200 and pending.json()["attempt_id"] == context.request_id
        assert pending.json()["status"] == "running" and not pending.json()["result_ready"]
        original = read("legacy-2344")["_completion"]
        assert original["replacement_id"] == context.request_id and not original.get("selected_id")
        context.release_turn()
        admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
            conversation_id="current-saved", parent_message_id="latest-answer", request_message_id="latest-user",
            result_file_ids=["file-current"], upstream_outcome="generated", upstream_unfinished=False)
    admission.register("image", finish)
    admission.execute(claim)
    service.process_one()
    assert read("legacy-2344")["_completion"].get("selected_id") == claim.request_id
    view = client.get(QUOTA_READ)
    assert view.status_code == 200 and view.json()["result_ready"]
    assert view.json()["attempt_id"] == claim.request_id and read(first)["result_file_ids"] == ["late-file"]
    assert "retired" not in view.json()["quota_continuation"] and len(calls) == 2
    assert admission.claim_next() is None


def _two_refusals(tmp_path, monkeypatch, count=3):
    service, admission, client, read, calls, admin = _rotation(
        tmp_path, monkeypatch, active_session=True, count=count, declines=2)
    import time
    admission.clock.now = time.time() - 3
    first = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    admission.execute(admission.claim_next())
    service.process_one()
    second = client.get(QUOTA_READ).json()["attempt_id"]
    if count == 2:
        assert admission.claim_next() is None
        now = time.time()
        admission.clock.now = now
        admission.accounts.update_account("fixture-0", {
            "capacity_observed_at": datetime.fromtimestamp(now - .5, timezone.utc).isoformat(),
            "capacity_used_since_observation": False,
            "limits_progress": [{"feature_name": "image_gen", "remaining": 3}]}, quiet=True)
    admission.execute(admission.claim_next())
    assert eligible_original(read(second)) and len(calls) == 2
    return service, admission, client, read, calls, admin, first, second


def test_repeated_quota_refusal_proves_the_specific_refresh_even_after_rotating_away(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch, count=2)
    assert calls == [(first, "account-1"), (second, "account-0")]
    service.process_one()
    result = client.get(QUOTA_READ).json()
    original, old, recovered = result["quota_continuation"]["exhausted"]
    assert old["restored_at"] is None and original["restored_at"] is None
    assert recovered["restored_at"] == read(second)["_quota_restored_at"]
    assert original["exhausted_at"] < recovered["restored_at"] <= recovered["exhausted_at"]
    assert admission.claim_next() is None and len(calls) == 2


def test_chosen_middle_result_survives_a_second_late_result_through_close(tmp_path, monkeypatch):
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch)
    _save_late_image(service, first)
    service.process_one()
    chosen = client.get(QUOTA_READ).json()
    assert chosen["attempt_id"] == first and chosen["result_ready"]
    assert chosen["quota_continuation"]["retired"]["attempt_id"] == second
    _save_late_image(service, second)
    resumed = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    resumed.process_one()
    view = client.get(QUOTA_READ)
    assert view.status_code == 200, view.json()
    assert view.json() == chosen
    assert read(second)["status"] == "success" and resumed.read("image", admin, "legacy-2344")["result"]["id"] == first
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    assert product.close(admin, "P-2344")["archive"]["total"] == 3
    assert admission.claim_next() is None and len(calls) == 2


@pytest.mark.parametrize("already_sent", [False, True])
def test_late_selection_waits_for_sibling_in_current_session(tmp_path, monkeypatch, already_sent):
    from services.product_work import before_send, ensure_product_work, record_slot
    service, admission, client, read, calls, admin, first, second = _two_refusals(tmp_path, monkeypatch)
    current = read(second)
    sibling = {k: current[k] for k in ("_source", "provider_binding_id", "provider_account_identity",
                                      "client_conversation_id", "conversation_id")}
    sibling.update(request_id="active-sibling", status="running", _turn_reserved=True, _executing=True,
                   _claim_id="live", _claim_until=admission.clock()+400, _submission_started=already_sent,
                   _sequence=current["_sequence"]+1, model="fixture-text", _route="chat")
    with service.store.transaction() as db:
        ensure_product_work(service.store, db, "text", "admin", "active-sibling", sibling,
                            {"product_ref": "P-2344", "step_ref": "independent"}, source=current["_source"])
        db.execute("INSERT INTO requests (owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                   ("admin", "active-sibling", "fixture", json.dumps(sibling)))
        record_slot(service.store, db, sibling)
        assert service.store.runtime(db, current["_product_work_key"])["active_session"]["request_id"] == second
    _save_late_image(service, first)
    service.process_one()
    state = read("legacy-2344")["_completion"]
    assert state["state"] == "replacement_pending" and state["replacement_id"] == second and not state.get("selected_id")
    while_waiting = client.get(QUOTA_READ)
    assert while_waiting.status_code == 200
    assert while_waiting.json()["status"] == "unknown" and not while_waiting.json()["result_ready"]
    with service.store.transaction() as db:
        if not already_sent:
            before_send(service.store, db, sibling)
        sibling.update(status="succeeded", _turn_reserved=False, _executing=False,
                       upstream_outcome="generated", upstream_unfinished=False, content="saved")
        service.store.write_receipt(db, "text", "admin", "active-sibling", sibling)
    restarted = GenerationCompletionService(service.text, service.images, service.lifecycle, clock=admission.clock)
    restarted.process_one()
    assert client.get(QUOTA_READ).json()["attempt_id"] == first and len(calls) == 2
    assert admission.claim_next() is None


def test_late_middle_before_current_registration_needs_no_new_request_to_close(tmp_path, monkeypatch):
    from services.product_work import ProductWorkService
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    def unavailable(*a, **kw):
        raise OSError("local registration interrupted")
    monkeypatch.setattr(service.images, "_submit", unavailable)
    service.process_one()
    state = read("legacy-2344")["_completion"]
    assert not state.get("registered_id") and not read(state["replacement_id"])
    _save_late_image(service, first)
    service.process_one()
    settled = client.get(QUOTA_READ)
    assert settled.status_code == 200 and settled.json()["attempt_id"] == first
    product = ProductWorkService(service.text, service.images, clock=admission.clock)
    assert product.close(admin, "P-2344")["archive"]["total"] == 2
    assert len(calls) == 1 and admission.claim_next() is None


def test_malformed_quota_history_cannot_interrupt_other_products(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    with service.store.transaction() as db:
        row = read("legacy-2344")
        row["_completion"]["quota_history"][1] = {}
        service.store.write_receipt(db, "image", "admin", "legacy-2344", row)
    service.process_one()
    assert client.get(QUOTA_READ).status_code == 409
    assert len(calls) == 1


@pytest.mark.parametrize("shape", [17, "bad", {}, {"account-0": True}, {"account-0": "0"}])
def test_invalid_refusal_fact_blocks_only_its_own_attempt(tmp_path, monkeypatch, shape):
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch)
    rid = client.post(QUOTA_PATH, json=QUOTA_START).json()["attempt_id"]
    with service.store.transaction() as db:
        child = service.store.read_receipt(db,"image","admin",rid)
        child["_quota_exhausted"] = shape
        service.store.write_receipt(db,"image","admin",rid,child)
    admission.resource_snapshot()
    assert admission.claim_next() is None
    assert client.get(QUOTA_READ).status_code == 409
    assert calls == [] and read(rid)["_submission_started"] is False


def test_unretired_image_is_not_announced_as_ready(tmp_path, monkeypatch):
    service, admission, client, read, calls, admin, first = _through_refusal(tmp_path, monkeypatch)
    service.process_one()
    claim = admission.claim_next()
    inside = []
    def finish(context, body):
        context.before_send()
        admission.update_claim(context, status="success", data=[{"b64_json": "c2F2ZWQ="}],
            conversation_id="current-saved", parent_message_id="latest-answer", request_message_id="latest-user",
            result_file_ids=["file-current"], upstream_outcome="generated", upstream_unfinished=False)
        inside.append(client.get(QUOTA_READ).json())
        context.release_turn()
    admission.register("image", finish)
    admission.execute(claim)
    assert len(inside) == 1
    assert inside[0]["status"] in ("unknown", "running") and not inside[0]["result_ready"]
    assert client.get(QUOTA_READ).json()["result_ready"] is True


def test_workbench_accepts_actual_quota_receipts_including_a_late_selection(tmp_path, monkeypatch):
    """Run the real Workbench adapter on the HTTP projections saved here."""
    import os
    import subprocess
    checkout = os.getenv("WORKBENCH_CHECKOUT")
    if not checkout:
        pytest.skip("requires the paired locally built Workbench checkout")
    service, admission, client, read, calls, admin = _rotation(tmp_path, monkeypatch, active_session=True)
    queued = client.post(QUOTA_PATH, json=QUOTA_START)
    assert queued.status_code == 200
    admission.execute(admission.claim_next())
    declined = client.get(QUOTA_READ)
    assert declined.status_code == 200 and declined.json().get("failure_reason") == FAILURE_REASON
    service.process_one()
    next_turn = client.get(QUOTA_READ)
    assert next_turn.status_code == 200 and next_turn.json()["attempt_id"] != queued.json()["attempt_id"]
    _save_late_image(service, queued.json()["attempt_id"])
    service.process_one()
    chosen = client.get(QUOTA_READ)
    assert chosen.status_code == 200 and chosen.json()["result_ready"] is True
    response = subprocess.run(
        ["node", "--input-type=module", "-e", """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createChatgpt2apiContentGenerationProvider,validImageQuotaProgress}
  from './packages/content-generation-provider/dist/index.js';
const receipts = JSON.parse(readFileSync(0,'utf8'));
const query = {originalId:'legacy-2344',continueOnQuota:true,
  authority:{providerBindingId:'binding-0',providerAccountIdentity:'account-0',clientConversationId:'old-client'},
  productWork:{productRef:'P-2344',stepRef:'main-image'}};
const provider = createChatgpt2apiContentGenerationProvider({http:{async request(input){
  assert.equal(input.json?.continue_on_quota ?? input.query.continue_on_quota,
               input.method === 'POST' ? true : 'true');
  return {status:200,body:receipts.shift()};
}}});
let prior;
for (const status of ['queued','failed','queued','succeeded']) {
  const result = prior ? await provider.readImageQuotaFailover(query) : await provider.startImageQuotaFailover(query);
  assert.equal(result.outcome,'available');
  assert.equal(result.attempt.status,status);
  assert.ok(validImageQuotaProgress(result.attempt,query,prior));
  prior=result.attempt;
}
assert.equal(prior.quotaContinuation.retired.outcome,'not_sent');
assert.equal(prior.attemptId,prior.quotaContinuation.exhausted[1].attemptId);
assert.equal(receipts.length,0);
"""], input=json.dumps([r.json() for r in (queued, declined, next_turn, chosen)]),
        text=True, capture_output=True, timeout=15, cwd=checkout, env={"PATH": os.environ["PATH"], "NODE_ENV": "test"})
    assert response.returncode == 0, response.stderr[:1300]
    assert len(calls) == 1 and admission.claim_next() is None
