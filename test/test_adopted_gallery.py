"""The existing review may use one adopted answer without becoming a recognition retry."""
import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.ai as api
import services.conversation_binding_service as binding
from services.openai_backend_api import OpenAIBackendAPI
from services.product_work import ProductWorkService
from services.request_context import current_request
from services.work_lifecycle import WorkLifecycleService
from test.test_bound_text_archive import bound_chat
from test.test_reconcile_queued_successor import attempt_steps, cursor, row, stopped_attempt_pair, update


@pytest.fixture
def gallery(attempt_steps, bound_chat, monkeypatch):
    h = attempt_steps
    stopped_attempt_pair(h)
    # The actual old first receipt has no current generation lease. The
    # simulated run retains attribution for its initial claim interval.
    h.service.clock.now += h.admission.CLAIM_SECONDS + 1
    first, second = (row(h.service, rid) for rid in (h.first, h.original))
    update(h.service, h.queued, request_parent_message_id=second["request_message_id"])
    third = row(h.service, h.queued)
    h.g = "00000000-0000-4000-8000-000000000003"
    h.body = {**h.bodies[0], "client_request_id": h.g, "messages": [{"role": "user", "content": "gallery"}],
              "product_work": {"product_ref": "same-product", "step_ref": "direct-listing.gallery.review:" + h.g}}
    h.service.submit("owner", h.body, source="internal:listing")
    update(h.service, h.g, _scheduling_owner="internal:listing")
    h.proof = {"accepted_request_id": h.first, "accepted_content_sha256": hashlib.sha256(first["content"].encode()).hexdigest()}
    h.envelope = {"client_request_id": h.g, "original_request_id": h.queued, **cursor(h.body), **h.proof}
    h.url = "/api/conversation-bindings/text-requests/" + h.g + "/reconcile-queued-successor"
    monkeypatch.setattr(api, "text_task_service", h.service)
    monkeypatch.setattr(api, "require_identity", lambda *a, **kw: {"id": "owner", "role": "admin"})
    monkeypatch.setattr(api, "trusted_source", lambda *_: "internal:listing")
    app = FastAPI()
    app.include_router(api.create_router())
    h.ids = [first["request_message_id"], first["parent_message_id"], second["request_message_id"], third["request_message_id"]]

    def node(i, key):
        return {"parent": h.ids[i - 1] if i else "parent", "children": h.ids[i + 1:i + 2], "message": {
            "author": {"role": "assistant" if i == 1 else "user"}, "status": "finished_successfully",
            "id": key, "end_turn": i == 1, "content": {"content_type": "text", "parts": ["answer" if i == 1 else "user"]}}}
    h.doc = {"conversation_id": "conversation", "is_archived": False, "current_node": h.ids[-1],
             "mapping": {key: node(i, key) for i, key in enumerate(h.ids)}}
    h.tail = h.ids[-1]
    h.review_visible = True
    h.reads, h.sends = [], []
    h.preflight = h.local = lambda: None
    bound_chat.accounts.get_bound_account_identity.return_value = "account"

    def read(backend, cid, **kw):
        h.reads.append(cid)
        return deepcopy(h.doc)

    def events(backend, **kwargs):
        assert kwargs["parent_message_id"] == h.tail and kwargs["messages"] == h.body["messages"]
        payload = backend._conversation_payload(kwargs["messages"], "fixture-text", "UTC",
                                                conversation_id="conversation", parent_message_id=h.tail)
        assert payload["messages"][-1]["id"] == backend.text_request_message_id
        h.preflight()
        backend.text_pre_send_check(None)
        h.local()
        current_request.get().before_send()
        user = backend.text_request_message_id
        h.sends.append(user)
        mapping = h.doc["mapping"]
        mapping[h.tail]["children"] = [user]
        mapping[user] = {"parent": h.tail, "children": [], "message": {
            **payload["messages"][-1], "status": "finished_successfully"}}
        h.doc["current_node"] = user
        if h.review_visible:
            mapping[user]["children"] = ["gallery-answer"]
            mapping["gallery-answer"] = {"parent": user, "children": [], "message": {
                "id": "gallery-answer", "author": {"role": "assistant"}, "status": "finished_successfully",
                "end_turn": True, "content": {"content_type": "text", "parts": ["review"]}}}
            h.doc["current_node"] = "gallery-answer"
        yield {"type": "conversation.delta", "conversation_id": "conversation", "delta": "review"}

    class OfflineBackend(binding.OpenAIBackendAPI, OpenAIBackendAPI):
        _get_conversation = read

    monkeypatch.setattr(binding, "OpenAIBackendAPI", OfflineBackend)
    monkeypatch.setattr(binding, "conversation_events", events)
    h.service.runner = bound_chat.service.complete_text
    h.ident = {"id": "owner", "role": "admin", "_trusted_source": "internal:listing"}
    h.product = ProductWorkService(h.service, SimpleNamespace(archive_product_work=lambda *_: None), clock=h.service.clock)
    with TestClient(app) as h.client:
        yield h


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_existing_review_only(gallery, monkeypatch):
    h = gallery
    assert h.admission.claim_next() is None
    previous = [row(h.service, k) for k in (h.first, h.original, h.queued)]
    before = row(h.service, h.g)
    expected = {"request_id": h.g, "original_request_id": h.queued, "type": "queued_successor_reconciliation",
                "eligible": True, "reconciled": False, "dry_run": True}
    assert h.client.post(h.url, json=h.envelope).json() == expected
    assert before == row(h.service, h.g)
    applied = {**h.envelope, "dry_run": False}
    assert h.client.post(h.url, json=applied).json() == {**expected, "dry_run": False, "reconciled": True}
    assert h.client.post(h.url, json=applied).json() == {**expected, "dry_run": False, "reconciled": True}
    context = h.admission.claim_next()
    assert context and context.request_id == h.g
    h.admission.execute(context)
    after = row(h.service, h.g)
    assert h.sends == [before["request_message_id"]], (h.reads, after.get("error_code"), after.get("status"))
    assert after["status"] == "succeeded" and after["_input_ref"] == before["_input_ref"]
    assert h.reads == ["conversation"] * 3 and "_supersedes_request_id" not in after
    assert after["content"] == "review" and after["parent_message_id"] == "gallery-answer"
    assert h.client.post(h.url, json=applied).json() == {**expected, "dry_run": False, "reconciled": True}
    assert h.admission.claim_next() is None
    assert [row(h.service, k) for k in (h.first, h.original, h.queued)] == previous
    assert h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")["state"] == "closing"
    archived = []
    monkeypatch.setattr("services.text_task_service.conversation_binding_service.set_archived",
                        lambda r, state: archived.append((r["request_id"], state)))
    lifecycle = WorkLifecycleService(h.service, SimpleNamespace(archive_product_work=lambda *_: None), clock=h.service.clock)
    assert lifecycle.process_one()
    assert archived == [(h.g, True)]
    assert h.product.get(h.ident, "same-product")["state"] == "completed"


def peer(h):
    other = "other"
    body = {**h.body, "client_request_id": other, "product_work": {"product_ref": "same-product", "step_ref": "another"}}
    h.service.submit("owner", body, source="internal:listing")
    return other


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["hash", "wrong_id", "wrong_cursor", "half", "ordinary", "mix", "held", "paused",
                                  "unlinked", "read_busy", "wrong_parent", "other_pending", "no_input", "no_stages",
                                  "no_history", "late", "changed_account", "changed_work", "hold_five",
                                  "recovery_pause", "inactive", "expired", "no_deadline", "bad_deadline", "claimed_g"])
def test_registration_keeps_originals(gallery, case):
    h = gallery
    call = {**h.envelope, "dry_run": False}
    if case == "hash":
        call["accepted_content_sha256"] = "0" * 64
    if case == "wrong_id":
        call["accepted_request_id"] = h.original
    if case == "wrong_cursor":
        call["conversation_id"] = "other"
    if case == "half":
        call.pop("accepted_content_sha256")
    if case == "ordinary":
        call.pop("accepted_content_sha256")
        call.pop("accepted_request_id")
    if case == "mix":
        call.update(continue_after_no_final=True, reconcile_attempt_step=True)
    if case == "held":
        update(h.service, h.g, _send_hold=True)
    if case == "paused":
        h.product.admission_control(h.ident, "same-product", True, 0)
    if case == "recovery_pause":
        update(h.service, h.original, _recovery_paused=True)
    if case == "inactive":
        key = row(h.service, h.g)["_product_work_key"]
        with h.service.store.transaction() as db:
            parent = h.service.store.runtime(db, key)
            h.service.store.set_runtime(db, key, {**parent, "state": "closing"})
    if case in ("expired", "no_deadline", "bad_deadline"):
        until = {"expired": h.service._now(), "no_deadline": None, "bad_deadline": "1200"}[case]
        update(h.service, h.original, recovery_claim_id="reader", recovery_lease_until=until)
    if case == "claimed_g":
        update(h.service, h.g, _execution_timeline=[{"stage": "accepted"}, {"stage": "execution_claimed"}])
    if case == "unlinked":
        update(h.service, h.queued, _supersedes_request_id=None)
    if case == "read_busy":
        update(h.service, h.queued, recovery_claim_id="reader", recovery_lease_until=1200)
    if case == "wrong_parent":
        update(h.service, h.queued, request_parent_message_id=h.ids[1])
    if case == "other_pending":
        peer(h)
    if case == "no_input":
        update(h.service, h.g, _input_ref="gone")
    if case == "no_stages":
        update(h.service, h.original, _execution_timeline=[])
    if case == "no_history":
        update(h.service, h.queued, _input_ref="gone")
    if case == "late":
        update(h.service, h.original, status="succeeded", content="late", upstream_outcome="completed")
    if case == "changed_account":
        update(h.service, h.g, provider_account_identity="other")
    if case == "changed_work":
        update(h.service, h.g, _product_work_key="other")
    if case == "hold_five":
        update(h.service, h.queued, status="queued", _send_hold=True, _submission_started=False, _supersedes_request_id=None)
    before = [row(h.service, k) for k in (h.first, h.original, h.queued, h.g)]
    for dry in (True, False):
        response = h.client.post(h.url, json={**call, "dry_run": dry})
        expected = ((503, "CHAT_SUPERSEDE_READ_UNAVAILABLE") if case == "read_busy"
                    else (409, "CHAT_QUEUED_SUCCESSOR_CONFLICT") if case == "ordinary"
                    else (409, "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"))
        assert (response.status_code, response.json()["detail"]["code"]) == expected
    assert [row(h.service, k) for k in (h.first, h.original, h.queued, h.g)] == before
    assert not h.reads and not h.sends


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["other_pending", "late", "read_busy", "held", "paused", "lost_proof", "direct", "wrong_submission", "wrong_parent",
                                  "second_branch", "first_branch", "third_answer", "missing", "active", "switched",
                                  "changed", "first_changed", "outgoing_present", "duplicate", "archived", "wrong_conversation"])
def test_last_guard(gallery, case):
    h = gallery
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).status_code == 200
    context = h.admission.claim_next()
    assert context and context.request_id == h.g
    m = h.doc["mapping"]

    def mutate():
        if case in ("second_branch", "first_branch", "third_answer"):
            parent = h.ids[{"first_branch": 1, "second_branch": 2, "third_answer": 3}[case]]
            m[parent]["children"].append("late")
            m["late"] = {"parent": parent, "message": {"id": "late", "author": {"role": "assistant"},
                         "end_turn": True, "status": "finished_successfully", "content": {"content_type": "text", "parts": ["late"]}}}
        if case == "archived":
            h.doc["is_archived"] = True
        if case == "wrong_conversation":
            h.doc["conversation_id"] = "other"
        if case == "missing":
            del m[h.ids[2]]
        if case == "active":
            m[h.ids[-1]]["message"]["status"] = "in_progress"
        if case == "switched":
            h.doc["current_node"] = h.ids[2]
        if case == "changed":
            m[h.ids[2]]["message"]["content"]["parts"] = ["changed"]
        if case == "first_changed":
            m[h.ids[1]]["message"]["content"]["parts"] = ["changed"]
        if case == "outgoing_present":
            m[row(h.service, h.g)["request_message_id"]] = {}
        if case == "duplicate":
            m["alias"] = deepcopy(m[h.ids[2]])

    def local():
        if case == "other_pending":
            peer(h)
        if case == "late":
            update(h.service, h.queued, status="succeeded", content="late", upstream_outcome="completed")
        if case == "read_busy":
            update(h.service, h.original, recovery_claim_id="reader", recovery_lease_until=1200)
        if case == "held":
            update(h.service, h.g, _send_hold=True)
        if case == "paused":
            h.product.admission_control(h.ident, "same-product", True, 0)
        if case == "wrong_submission":
            update(h.service, h.g, _submission_parent_message_id="other")
        if case == "wrong_parent":
            update(h.service, h.g, request_parent_message_id="other")
        if case == "lost_proof":
            update(h.service, h.g, _gallery_recognition=None)
    h.preflight, h.local = mutate, local
    if case == "direct":
        def bypass(body, on_cursor):
            current_request.get().before_send()
            h.sends.append("bypass")
        h.service.runner = bypass
    h.admission.execute(context)
    assert not h.sends and not row(h.service, h.g)["_submission_started"]
    if case != "direct":
        assert h.reads == ["conversation", "conversation"]


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_saved_review_releases_next_only_after_completion(gallery):
    h = gallery
    applied = {**h.envelope, "dry_run": False}
    assert h.client.post(h.url, json=applied).status_code == 200
    assert h.client.post(h.url, json={**applied, "accepted_content_sha256": "a" * 64}).status_code == 409
    h.admission.execute(h.admission.claim_next())
    assert len(h.sends) == 1
    next_body = {**h.body, "parent_message_id": "gallery-answer", "client_request_id": "next",
                 "product_work": {"product_ref": "same-product", "step_ref": "copy"}}
    h.service.submit("owner", next_body, source="internal:listing")
    assert h.admission.claim_next().request_id == "next"
    assert all(row(h.service, k)["upstream_outcome"] == "unknown" for k in (h.original, h.queued))


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_lost_ack_during_sent_wait_never_wakes_or_replaces(gallery, monkeypatch):
    h = gallery
    call = {**h.envelope, "dry_run": False}
    assert h.client.post(h.url, json=call).status_code == 200
    context = h.admission.claim_next()
    real = binding.conversation_events
    acknowledgements = []

    def events(backend, **kwargs):
        for event in real(backend, **kwargs):
            assert row(h.service, h.g)["_submission_started"] is True
            acknowledgements.append(h.client.post(h.url, json=call).status_code)
            yield event
    monkeypatch.setattr(binding, "conversation_events", events)
    h.admission.execute(context)
    assert acknowledgements == [200] and len(h.sends) == 1
    assert row(h.service, h.g)["status"] == "succeeded"


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["no_accept", "no_message", "unexpired_generation", "unexpired_read", "later_control", "wrong_anchor"])
def test_incomplete_historical_evidence(gallery, case):
    h = gallery
    if case == "no_accept":
        update(h.service, h.g, _execution_timeline=[])
    if case == "no_message":
        update(h.service, h.queued, request_message_id=None)
    if case == "unexpired_generation":
        update(h.service, h.first, _claim_until=1200)
    if case == "unexpired_read":
        update(h.service, h.queued, recovery_lease_until=1200)
    if case == "later_control":
        update(h.service, h.original, _recovery_suppressed=True)
    if case == "wrong_anchor":
        update(h.service, h.queued, _submission_parent_message_id="wrong")
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).status_code == (503 if case == "unexpired_read" else 409)
    assert not h.sends and not h.reads


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("change", [None, "tool2", "tool3"])
def test_both_completed_tool_segments_checked_again(gallery, change):
    h = gallery
    mapping = h.doc["mapping"]
    for i in (2, 3):
        user, assistant, tool = h.ids[i], f"code{i}", f"tool{i}"
        mapping[user]["children"] = [assistant]
        mapping[assistant] = {"parent": user, "children": [tool], "message": {
            "id": assistant, "author": {"role": "assistant"}, "status": "finished_successfully",
            "end_turn": False, "channel": "analysis", "content": {"content_type": "code", "text": "code"}}}
        mapping[tool] = {"parent": assistant, "children": h.ids[i + 1:i + 2], "message": {
            "id": tool, "author": {"role": "tool"}, "status": "finished_successfully",
            "end_turn": False, "content": {"content_type": "text", "parts": ["done"]}}}
    update(h.service, h.queued, request_parent_message_id="tool2")
    mapping[h.ids[3]]["parent"] = "tool2"
    h.doc["current_node"] = h.tail = "tool3"
    if change:
        def mutate():
            mapping[change]["message"]["content"]["parts"] = ["changed"]
        h.preflight = mutate
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).status_code == 200
    h.admission.execute(h.admission.claim_next())
    assert h.reads == ["conversation"] * (2 if change else 3)
    assert len(h.sends) == (0 if change else 1)
    assert row(h.service, h.g)["_submission_started"] is (change is None)


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("old", ["original", "queued"])
def test_late_answer_before_claim_keeps_queued_review(gallery, old):
    h = gallery
    call = {**h.envelope, "dry_run": False}
    assert h.client.post(h.url, json=call).status_code == 200
    update(h.service, getattr(h, old), status="succeeded", content="late", upstream_outcome="completed")
    assert h.admission.claim_next() is None
    assert h.client.post(h.url, json=call).status_code == 409
    assert row(h.service, h.g)["status"] == "queued" and not h.sends and not h.reads


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["registered", "no_sent_cursor", "other_pending", "late", "read_lease"])
def test_close_rechecks_ownership_and_saved_review(gallery, case):
    from services.work_lifecycle import WorkLifecycleError

    h = gallery
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).status_code == 200
    if case != "registered":
        h.admission.execute(h.admission.claim_next())
        assert row(h.service, h.g)["status"] == "succeeded"
    if case == "no_sent_cursor":
        update(h.service, h.g, _submission_parent_message_id=None)
    if case == "other_pending":
        peer(h)
    if case == "late":
        update(h.service, h.original, status="succeeded", content="late", upstream_outcome="completed")
    if case == "read_lease":
        update(h.service, h.queued, recovery_lease_until=1200)
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_"):
        h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")
    assert h.product.get(h.ident, "same-product")["state"] == "active"
    assert len(h.sends) == (0 if case == "registered" else 1)


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_stream_without_saved_review_cannot_release_or_resend(gallery):
    from services.work_lifecycle import WorkLifecycleError

    h = gallery
    h.review_visible = False
    call = {**h.envelope, "dry_run": False}
    assert h.client.post(h.url, json=call).status_code == 200
    h.admission.execute(h.admission.claim_next())
    review = row(h.service, h.g)
    assert review["_submission_started"] and review["status"] == "unknown"
    assert "upstream_outcome" not in review
    assert not review.get("content") and len(h.sends) == 1
    assert h.client.post(h.url, json=call).json()["reconciled"] is True
    assert h.admission.claim_next() is None
    with pytest.raises(WorkLifecycleError, match="PRODUCT_WORK_"):
        h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")
    assert len(h.sends) == 1 and row(h.service, h.g) == review


def reject_registered_review(h, monkeypatch, case, wrong, cancel):
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).status_code == 200
    conflict = h.client.post(h.url, json=wrong)
    assert conflict.status_code == 409 and conflict.json()["detail"]["code"] == "CHAT_QUEUED_SUCCESSOR_CONFLICT"
    claim = h.admission.claim_next()
    assert claim and claim.request_id == h.g

    def unavailable(*args, **kwargs):
        raise TimeoutError("local fixture")

    def preflight():
        if case == "read_2":
            monkeypatch.setattr(binding.OpenAIBackendAPI, "_get_conversation", unavailable)
        else:
            parent = h.ids[2]
            h.doc["mapping"][parent]["children"].append("fork")
            h.doc["mapping"]["fork"] = {"parent": parent, "children": [], "message": {
                "id": "fork", "author": {"role": "assistant"}, "end_turn": True,
                "status": "finished_successfully", "content": {"content_type": "text", "parts": ["late"]}}}

    if case == "read_1":
        monkeypatch.setattr(binding.OpenAIBackendAPI, "_get_conversation", unavailable)
    else:
        h.preflight = preflight
    h.admission.execute(claim)
    assert not h.sends and row(h.service, h.g)["_submission_started"] is False
    transient = case.startswith("read_")
    error = {"read_1": "CHAT_ARCHIVE_RESTORE_UNCONFIRMED", "read_2": "CHAT_SUPERSEDE_READ_UNAVAILABLE"}.get(
        case, "CHAT_SUPERSEDE_CURSOR_CHANGED")
    result = h.client.get("/api/task-results/text/" + h.g).json()
    snapshot = h.client.get(h.url.rsplit("/", 1)[0] + "/snapshot").json()
    assert result["status"] == ("queued" if transient else "failed") and not result["result_ready"]
    for item in (snapshot, result["receipt"]):
        assert item["upstream_outcome"] == "not_sent" and item["error_code"] == error
    withdrawn = h.client.post("/api/product-works/cancel-step", json=cancel)
    assert withdrawn.status_code == 409 and withdrawn.json()["detail"]["code"] == "PRODUCT_WORK_CANCEL_STEP_NOT_UNSENT"
    if transient:
        assert h.client.post(h.url, json=h.envelope).json()["reconciled"] is True
    else:
        assert h.reads == ["conversation"] * 2
        preview = h.client.post(h.url, json=h.envelope)
        assert preview.status_code == 409 and preview.json()["detail"]["code"] == "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["fork", "read_1", "read_2", "old", "pending", "lease", "late_B", "late_C"])
def test_registered_review_preflight_and_failed_close(gallery, monkeypatch, case):
    import api.product_works as works
    import api.task_results as results

    h = gallery
    monkeypatch.setattr(works, "get_product_work_service", lambda: h.product)
    monkeypatch.setattr(works, "require_identity", api.require_identity)
    monkeypatch.setattr(works, "trusted_source", api.trusted_source)
    monkeypatch.setattr(results, "require_identity", api.require_identity)
    monkeypatch.setattr(results, "text_task_service", h.service)
    h.client.app.include_router(works.create_router())
    h.client.app.include_router(results.create_router())
    prior = [row(h.service, rid) for rid in (h.first, h.original, h.queued)]
    product = {"product_ref": "same-product", "expected_version": h.product.get(h.ident, "same-product")["version"]}
    close = {**product, "results_saved": True, "outcome": "failed"}
    cancel = {**product, "request_id": h.g}
    wrong = {**h.envelope, "accepted_content_sha256": "0" * 64}
    if case == "old":
        preview = h.client.post(h.url, json=wrong)
        assert preview.status_code == 409 and preview.json()["detail"]["code"] == "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"
        assert not h.reads and not h.sends
        proof = h.client.post("/api/product-works/cancel-step", json=cancel).json()["cancelled_unsent"]
        assert proof["request_id"] == h.g and proof["upstream_outcome"] == "not_sent"
        assert h.service.read_snapshot("owner", h.g)["cancelled_unsent"] == proof
    else:
        reject_registered_review(h, monkeypatch, case, wrong, cancel)
        if case == "pending":
            peer(h)
        if case == "lease":
            update(h.service, h.original, recovery_claim_id="reader", recovery_lease_until=1200)
        if case in ("late_B", "late_C"):
            late = h.original if case == "late_B" else h.queued
            update(h.service, late, status="succeeded", content="late", upstream_outcome="completed")
        if case == "late_C":
            # The original B already has its own proved, now successful C successor.
            with h.service.store.connect() as db:
                parent = h.product._load(db, h.ident, "same-product")
                assert h.product._no_final_successor_waivers(db, parent, h.product._members(db, parent)) == {h.original}
            prior[2] = row(h.service, h.queued)
            assert prior[2]["content"] == "late"
        elif case != "fork":
            refused = h.client.post("/api/product-works/close", json=close)
            assert refused.status_code == 409, refused.json()
            assert h.product.get(h.ident, "same-product")["state"] == "active"
            assert refused.json()["detail"]["code"] == "PRODUCT_WORK_TURN_UNFINISHED"
            if case == "late_B":
                assert row(h.service, late)["content"] == "late"
            return
    assert h.client.post("/api/product-works/close", json=close).json()["state"] == "closing"
    archived = []
    monkeypatch.setattr("services.text_task_service.conversation_binding_service.set_archived",
                        lambda r, state: archived.append((r["request_id"], state)))
    lifecycle = WorkLifecycleService(h.service, SimpleNamespace(archive_product_work=lambda *_: None), clock=h.service.clock)
    assert lifecycle.process_one() and h.product.get(h.ident, "same-product")["state"] == "failed"
    assert archived == [(h.queued if case == "old" else h.g, True)]
    assert not h.sends and [row(h.service, rid) for rid in (h.first, h.original, h.queued)] == prior


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("case", ["wrong_parent", "busy", "busy_A", "busy_B", "busy_wrong_parent", "missing_parent", "locked"])
def test_gallery_retry_only_on_db_or_reader_contention(gallery, monkeypatch, case):
    from contextlib import nullcontext

    h = gallery
    if "wrong_parent" in case:
        update(h.service, h.queued, request_parent_message_id=h.ids[1])
    if case == "missing_parent":
        update(h.service, h.queued, request_parent_message_id=None)
    reader = {"busy_A": h.first, "busy_B": h.original}.get(case, h.queued)
    if case.startswith("busy"):
        update(h.service, reader, recovery_claim_id="reader", recovery_lease_until=1200)
    before = row(h.service, h.g)
    with monkeypatch.context() as patch:
        if case == "locked":
            connect = h.service.store.connect
            patch.setattr(h.service, "_db", lambda: connect(busy_timeout_secs=0.01))
        with h.service.store.transaction() if case == "locked" else nullcontext():
            for dry in ([False] if case == "locked" else [True, False]):
                response = h.client.post(h.url, json={**h.envelope, "dry_run": dry})
                expected = ((503, "CHAT_SUPERSEDE_READ_UNAVAILABLE") if case.startswith("busy") or case == "locked"
                            else (409, "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"))
                assert (response.status_code, response.json()["detail"]["code"]) == expected
    assert row(h.service, h.g) == before
    if case.startswith("busy"):
        update(h.service, reader, recovery_claim_id=None, recovery_lease_until=None)
    if case in {"busy", "busy_A", "busy_B", "locked"}:
        assert h.client.post(h.url, json=h.envelope).json()["reconciled"] is False
        assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).json()["reconciled"] is True
        assert h.client.post(h.url, json=h.envelope).json()["reconciled"] is True
        assert not h.sends and not h.reads
        h.admission.execute(h.admission.claim_next())
        assert h.sends == [before["request_message_id"]] and h.admission.claim_next() is None
    else:
        assert h.client.post(h.url, json=h.envelope).status_code == 409
        assert not h.sends and not h.reads


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("target", ["original", "queued", "g"], ids=["B", "C", "G"])
@pytest.mark.parametrize("fault", ["io", "format", "changed", "not_object"])
def test_gallery_frozen_input_failure(gallery, monkeypatch, target, fault):
    from services.product_work import gallery_recognition_chain

    h = gallery
    ids = (h.first, h.original, h.queued, h.g)
    before = {rid: row(h.service, rid) for rid in ids}
    refs = [before[rid]["_input_ref"] for rid in ids[1:]]
    affected = before[getattr(h, target)]["_input_ref"]
    load = h.service.store.load_input
    reads = []

    def unavailable(ref):
        reads.append(ref)
        if ref != affected:
            return load(ref)
        if fault == "io":
            raise OSError("temporarily unreadable")
        if fault == "format":
            raise ValueError("invalid durable input")
        if fault == "not_object":
            return []
        return {**load(ref), "messages": []}

    with monkeypatch.context() as patch:
        patch.setattr(h.service.store, "load_input", unavailable)
        results = []
        for dry in (True, False):
            reads.clear()
            response = h.client.post(h.url, json={**h.envelope, "dry_run": dry})
            results.append((response.status_code, response.json()["detail"]["code"]))
            assert reads == refs[:len(reads)] and affected in reads
        expected = ((503, "CHAT_SUPERSEDE_READ_UNAVAILABLE") if fault == "io"
                    else (409, "CHAT_QUEUED_SUCCESSOR_NOT_RECONCILABLE"))
        assert results == [expected, expected]
        proof = {**h.proof, "original_request_id": h.queued}
        with h.service._db() as db:
            assert gallery_recognition_chain(h.service.store, db, "owner",
                    {**before[h.g], "_gallery_recognition": proof}, h.service._now()) is None
    assert {rid: row(h.service, rid) for rid in ids} == before
    assert not h.sends and not h.reads
    if fault == "io":
        assert h.client.post(h.url, json=h.envelope).json()["reconciled"] is False
        assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).json()["reconciled"] is True
        assert h.client.post(h.url, json=h.envelope).json()["reconciled"] is True
        h.admission.execute(h.admission.claim_next())
        assert h.sends == [before[h.g]["request_message_id"]] and h.admission.claim_next() is None


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("phase", ["first", "second", "fork"])
def test_registered_gallery_pre_send_refusal_projection(gallery, monkeypatch, phase):
    import api.task_results as results
    from services.text_account_handoff import resumable_failed_handoff

    h = gallery
    monkeypatch.setattr(results, "require_identity", api.require_identity)
    monkeypatch.setattr(results, "text_task_service", h.service)
    h.client.app.include_router(results.create_router())
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).json()["reconciled"]
    claim = h.admission.claim_next()
    assert claim and claim.request_id == h.g
    if phase == "first":
        h.doc["current_node"] = h.ids[2]
    elif phase == "second":
        h.preflight = lambda: h.doc.update(current_node=h.ids[2])
    else:
        h.preflight = lambda: h.doc["mapping"][h.ids[1]]["children"].append("other")
    h.admission.execute(claim)
    g = row(h.service, h.g)
    assert g["status"] == "failed" and g["error_code"] == "CHAT_SUPERSEDE_CURSOR_CHANGED"
    assert len(h.reads) == (1 if phase == "first" else 2) and not h.sends
    task = h.client.get("/api/task-results/text/" + h.g).json()
    snapshot = h.client.get(h.url.rsplit("/", 1)[0] + "/snapshot").json()
    assert task["status"] == "failed" and not task["result_ready"]
    for view in (task["receipt"], snapshot):
        assert view["upstream_outcome"] == view["execution"]["send_state"] == "not_sent"
        assert view.get("upstream_submission_started") is False
        assert not {"_gallery_recognition", "accepted_request_id", "accepted_content_sha256",
                    "bound_successor_resume_retryable", "handoff_unsent_resume_eligible"}.intersection(view)
    assert "upstream_submission_started" not in results._text_projection(g)[0]
    assert not h.service._invalid_image_input_successor_source(g)
    assert not h.service._known_unsent_binding_retry_source(g, h.service._now())
    assert not h.service._known_unsent_category_successor(g, h.service._now())
    assert not h.service._known_unsent_incomplete_successor(g, h.service._now())
    assert not h.service._known_unsent_no_final_successor(g, h.service._now())
    assert not resumable_failed_handoff(g, h.service._now())
    assert h.client.get(h.url.rsplit("/", 1)[0] + "/account-handoff").status_code == 409
    assert h.admission.claim_next() is None and row(h.service, h.g) == g and not h.sends

    proof, timeline = g["_gallery_recognition"], g["_execution_timeline"]
    for missing in ("_gallery_recognition", "_submission_started", "_executing", "_turn_reserved",
                    "_product_work_key", "_input_ref", "request_message_id", "_execution_timeline", "finished_at"):
        assert "upstream_submission_started" not in h.service._public(
            {key: value for key, value in g.items() if key != missing} | {"upstream_submission_started": False})
    for change in (
        {"_gallery_recognition": {}}, {"_gallery_recognition": {**proof, "extra": 1}},
        {"_gallery_recognition": {**proof, "accepted_content_sha256": "x" * 64}},
        {"_gallery_recognition": {**proof, "accepted_request_id": h.g}},
        {"_gallery_recognition": {**proof, "original_request_id": h.first}},
        {"_gallery_recognition": {**proof, "original_request_id": ""}},
        {"_product_work": {**g["_product_work"], "step_ref": "direct-listing.gallery.review:other"}},
        {"_source": "external"}, {"_scheduling_owner": "other"}, {"_route": "codex"}, {"_operation": "image"},
        {"_supersedes_request_id": h.queued}, {"_submission_started": True}, {"_last_sent_sequence": 0},
        {"_send_sequence": 1}, {"send_count": 1}, {"upstream_submission_started": True},
        {"upstream_submission_started": 1}, {"upstream_unfinished": "true"},
        {"upstream_submission_started": 0}, {"upstream_unfinished": 0},
        {"_send_sequence": False}, {"_send_sequence": "0"}, {"_send_sequence": -1},
        {"_same_session_retry_of": h.first}, {"_forward": True},
        {"_turn_reserved": True}, {"_executing": True}, {"_claim_id": "writer"}, {"_claim_until": 1200},
        {"recovery_claim_id": "reader"}, {"_recovery_claim_id": "reader"},
        {"recovery_lease_until": 1200}, {"_recovery_claim_until": 1200},
        {"_recovery_paused": True}, {"_send_hold": True}, {"_upstream_terminal": True},
        {"upstream_unfinished": True}, {"upstream_outcome": "unknown"}, {"status": "queued"},
        {"_completion": {"active": True}}, {"_attempt_finished_at": 900}, {"_retry_cursor": {"id": "old"}},
        {"content": ""}, {"result": {}}, {"data": []}, {"original_http_status": 200},
        {"_execution_timeline": []}, {"_execution_timeline": timeline + [{"stage": "send_guard_passed"}]},
        {"_execution_timeline": timeline + [{"stage": "response_headers_received"}]},
    ):
        assert "upstream_submission_started" not in h.service._public(
            {**g, "upstream_submission_started": False, **change}), change

    # Slot zero is not a recorded send. A sent slot zero (_last_sent_sequence) is rejected above.
    for flags in ({}, {"upstream_unfinished": False, "upstream_submission_started": False}):
        assert h.service._public({**g, "_send_sequence": 0, **flags}).get("upstream_submission_started") is False


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_ordinary_gallery_cursor_refusal_keeps_bound_input(gallery):
    h = gallery
    # This original never went through reconciliation. Only its ordinary bound cursor is evidence.
    update(h.service, h.g, status="failed", error_code="CHAT_SUPERSEDE_CURSOR_CHANGED",
           upstream_outcome="not_sent", request_parent_message_id=h.body["parent_message_id"])
    g = row(h.service, h.g)
    assert "_gallery_recognition" not in g
    digest = h.service._submission_identity("owner", h.body)[1]
    assert h.service._bound_workbench_retained_input("owner", h.g, digest, g, h.body)
    prefix = h.url.rsplit("/", 1)[0]
    response = h.client.get(prefix + "/retained-input")
    assert response.status_code == 200
    assert response.json()["input"] == h.body and response.json()["input_hash"] == digest
    assert "upstream_submission_started" not in h.service._public(g)
    assert h.client.get(prefix + "/account-handoff").status_code == 409
    assert row(h.service, h.g) == g and not h.reads and not h.sends


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("phase", ["first", "second"])
def test_registered_gallery_retained_input(gallery, phase, monkeypatch):
    from services.product_work import gallery_recognition_chain

    h = gallery
    store = h.service.store
    path = h.url.rsplit("/", 1)[0] + "/retained-input"
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).json()["reconciled"]
    claim = h.admission.claim_next()
    if phase == "first":
        h.doc["current_node"] = h.ids[2]
    else:
        h.preflight = lambda: h.doc.update(current_node=h.ids[2])
    h.admission.execute(claim)
    original = {rid: row(h.service, rid) for rid in (h.first, h.original, h.queued, h.g)}
    g = original[h.g]
    assert g["error_code"] == "CHAT_SUPERSEDE_CURSOR_CHANGED" and not h.sends
    assert g["request_parent_message_id"] == (h.ids[1] if phase == "first" else h.ids[3])
    assert g["parent_message_id"] == h.body["parent_message_id"] == h.ids[1]
    count = len(h.reads)
    digest = h.service._submission_identity("owner", h.body)[1]
    expected = {"protocol": "task-input-v1", "kind": "text", "request_id": h.g,
                "input_hash": digest, "input": h.body}
    response = h.client.get(path)
    assert response.json() == expected and response.headers["cache-control"] == "private, no-store"
    with monkeypatch.context() as scoped:
        scoped.setattr(api, "require_identity", lambda *a, **kw: {"id": "owner", "role": "user"})
        assert h.client.get(path).status_code == 404
        scoped.setattr(api, "require_identity", lambda *a, **kw: {"id": "foreign", "role": "admin"})
        assert h.client.get(path).status_code == 404
    with store.connect() as db:
        assert not gallery_recognition_chain(store, db, "owner", g, h.service._now(), acknowledge=True)
    assert h.service._bound_workbench_retained_input("owner", h.g, digest, g, h.body) is (phase == "first")

    def denied():
        response = h.client.get(path)
        assert response.status_code == 409
        assert response.json() == {"detail": {"code": "CHAT_WORKBENCH_DERIVED_INPUT_UNAVAILABLE"}}

    proof = g["_gallery_recognition"]
    # Loss of the entire key is indistinguishable from an ordinary receipt. It cannot
    # justify a prepared parent different from the frozen one, or grant a new send.
    unmarked = {k: v for k, v in g.items() if k != "_gallery_recognition"}
    with store.transaction() as db:
        store.write_receipt(db, "text", "owner", h.g, unmarked)
    if phase == "first":
        assert h.client.get(path).json() == expected
    else:
        denied()
    assert "upstream_submission_started" not in h.service._public(unmarked)
    assert h.client.get(h.url.rsplit("/", 1)[0] + "/account-handoff").status_code == 409
    assert row(h.service, h.g) == unmarked and h.admission.claim_next() is None
    with store.transaction() as db:
        store.write_receipt(db, "text", "owner", h.g, g)
    for rid, change in (
        (h.g, {"_gallery_recognition": None}), (h.g, {"_gallery_recognition": {}}),
        (h.g, {"_gallery_recognition": False}), (h.g, {"_gallery_recognition": "invalid"}),
        (h.g, {"_gallery_recognition": {**proof, "accepted_content_sha256": "0" * 64}}),
        (h.g, {"_gallery_recognition": {**proof, "original_request_id": h.original}}),
        (h.g, {"request_parent_message_id": h.ids[2], "_submission_parent_message_id": h.ids[2]}),
        (h.g, {"request_parent_message_id": "other"}), (h.g, {"_submission_parent_message_id": "other"}),
        (h.g, {"parent_message_id": "other"}), (h.g, {"_input_ref": original[h.first]["_input_ref"]}),
        (h.g, {"provider_account_identity": "other"}), (h.g, {"conversation_id": "other"}),
        (h.g, {"model": "other"}), (h.g, {"_expected_sends": 2}), (h.g, {"send_count": 1}),
        (h.g, {"_last_sent_sequence": 0}), (h.g, {"_submission_started": True}),
        (h.g, {"_claim_id": "writer", "_claim_until": h.service._now() + 1}),
        (h.g, {"_text_account_handoff": {"mode": "unavailable_new_session"}}),
        (h.g, {"_send_hold": {"active": True}}), (h.g, {"_expected_sends": True}),
        (h.first, {"content": "different"}), (h.first, {"parent_message_id": "other"}),
        (h.first, {"_input_ref": g["_input_ref"]}), (h.queued, {"send_count": 2}),
        (h.original, {"send_count": 2}), (h.queued, {"status": "succeeded", "content": "late"}),
        *((rid, {"recovery_claim_id": "reader", "recovery_lease_until": h.service._now() + 1})
          for rid in original),
    ):
        update(h.service, rid, **change)
        denied()
        with store.transaction() as db:
            store.write_receipt(db, "text", "owner", rid, original[rid])
    for rid in (h.first, h.g):
        with store.transaction() as db:
            args = "owner", rid
            old_hash = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", args).fetchone()[0]
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?", ("0" * 64, *args))
        denied()
        with store.transaction() as db:
            db.execute("UPDATE requests SET request_hash=? WHERE owner=? AND id=?", (old_hash, *args))
    assert h.client.get(path).json() == expected
    assert {rid: row(h.service, rid) for rid in original} == original
    assert len(h.reads) == count and not h.sends and h.admission.claim_next() is None
    h.product.admission_control(h.ident, "same-product", True, 0)
    denied()
