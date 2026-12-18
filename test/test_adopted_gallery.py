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
        return deepcopy(h.sessions[cid] if getattr(h, "sessions", None) and cid in h.sessions else h.doc)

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
            transaction = h.service.store.transaction
            patch.setattr(h.service.store, "transaction", lambda: transaction(busy_timeout_secs=0.01))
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
    # No ready account directory in this fixture. Never infer a permanent branch rejection.
    response = h.client.get(h.url.rsplit("/", 1)[0] + "/account-handoff")
    assert response.status_code == 503 and response.json()["detail"]["code"] == "CHAT_SUPERSEDE_READ_UNAVAILABLE"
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


def refused_gallery(h, phase):
    assert h.client.post(h.url, json={**h.envelope, "dry_run": False}).json()["reconciled"]
    claim = h.admission.claim_next()
    if phase == "first":
        h.doc["current_node"] = h.ids[2]
    else:
        h.preflight = lambda: h.doc.update(current_node=h.ids[2])
    h.admission.execute(claim)
    g = row(h.service, h.g)
    assert not h.sends and g["error_code"] == "CHAT_SUPERSEDE_CURSOR_CHANGED"
    return h.url.rsplit("/", 1)[0], g


def late_answer(doc, user, answer):
    mapping = doc["mapping"]
    mapping[user]["children"] = [answer]
    mapping[answer] = {"parent": user, "children": [], "message": {
        "id": answer, "author": {"role": "assistant"}, "status": "finished_successfully",
        "end_turn": True, "content": {"content_type": "text", "parts": [answer]}}}
    doc["current_node"] = answer


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("phase", ["first", "second"])
@pytest.mark.parametrize("both", [False, True])
def test_retained_after_original_recovery(gallery, monkeypatch, phase, both):
    from services.product_work import gallery_recognition_chain, _failed_reconciled_no_final_waivers

    h = gallery
    prefix, g = refused_gallery(h, phase)
    path = prefix + "/retained-input"
    before = h.client.get(path)
    assert before.status_code == 200
    first = row(h.service, h.first)
    doc = deepcopy(h.doc)
    monkeypatch.setattr(h.service, "recovery_reader", lambda r:
                        binding.ConversationBindingService._read_text_request_result(None, r, document=doc))

    def recover(rid):
        assert h.client.post(prefix.rsplit("/", 1)[0] + "/" + rid + "/recover", json={}).status_code == 200
        receipt = row(h.service, rid)
        assert receipt["status"] == "succeeded" and receipt["_turn_end_evidence"]
        return receipt

    if both:
        # B can be observed on a branch without C. This alone cannot vouch for C.
        del doc["mapping"][h.ids[3]]
        late_answer(doc, h.ids[2], "B-final")
        recover(h.original)
        assert h.client.get(path).status_code == 409
        doc = deepcopy(h.doc)
    late_answer(doc, h.ids[3], "C-final")
    c = recover(h.queued)
    assert h.client.get(path).json() == before.json()
    assert row(h.service, h.first) == first and row(h.service, h.g) == g
    store = h.service.store
    with store.connect() as db:
        parent = store.runtime(db, g["_product_work_key"])
        members = [(m, store.read_receipt(db, "text", "owner", m["request_id"])) for m in parent["members"]]
        assert not _failed_reconciled_no_final_waivers(store, db, parent, members, h.service._now())
        assert not gallery_recognition_chain(store, db, "owner", g, h.service._now())
    for rid in ([h.original, h.queued] if both else [h.queued]):
        saved = row(h.service, rid)
        end = saved["_turn_end_evidence"]
        for fields in ({"_turn_end_evidence": None}, {"_turn_end_evidence": {**end, "conversation_id": "other"}},
                       {"_turn_end_evidence": {**end, "request_message_id": "other"}},
                       {"_turn_end_evidence": {**end, "final_message_id": "other"}},
                       {"_execution_timeline": []}, {"_last_sent_sequence": None}, {"send_count": 2},
                       {"upstream_unfinished": True}, {"request_parent_message_id": "wrong"},
                       {"_attempt_reason": None}, {"_executing": True}, {"recovery_claim_id": "reader"},
                       {"_input_ref": g["_input_ref"]}, {"model": "wrong"}):
            update(h.service, rid, **fields)
            assert h.client.get(path).status_code == 409, tuple(fields)
            with store.transaction() as db:
                store.write_receipt(db, "text", "owner", rid, saved)
    assert row(h.service, h.queued) == c and not h.sends


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("phase", ["first", "second"])
def test_gallery_handoff_preview_only(gallery, phase, monkeypatch):
    from services import text_account_handoff as handoff
    h = gallery
    prefix, g = refused_gallery(h, phase)
    url = prefix + "/account-handoff"
    ids = (h.first, h.original, h.queued, h.g)
    saved = [row(h.service, rid) for rid in ids]
    parent = h.product.get(h.ident, "same-product")
    accounts = binding.account_service
    accounts.inspect_bound_chat_for_watch.return_value = {"reason": "ready", "revision": "v1"}
    accounts._bound_chat_token_for_watch.return_value = "fixture-token"
    eligibility = {"state": "eligible", "reason": "listed", "observed_at": 1000}
    monkeypatch.setattr(handoff, "original_bound_model_eligibility", lambda r: eligibility)
    monkeypatch.setattr(handoff, "original_account_target", lambda r: "car_0123456789abcdef")
    assert h.client.get(url).status_code == 200  # B is idle. Its old branch does not own the new session.
    user, anchor, b, c = h.ids
    h.doc["current_node"] = c
    pristine = deepcopy(h.doc)
    count = len(h.reads)
    response = h.client.get(url)
    assert response.status_code == 200, response.json()
    assert len(h.reads) == count + 1 and response.headers["cache-control"] == "private, no-store"
    data = response.json()
    assert data["protocol"] == "text-account-handoff-v1" and data["mode"] == "unavailable_new_session"
    assert data["original_request_id"] == h.g and data["original_status"] == "failed"
    assert data["original_input_hash"] == h.service._submission_identity("owner", h.body)[1]
    assert data["product_work"] == h.body["product_work"] and data["model"] == h.body["model"]
    assert data["expected_product_work_version"] == parent["version"]
    assert data["existing"] is data["active_session"] is None
    assert data["targets"] == [{"target_account_ref": "car_0123456789abcdef", "eligibility": "eligible", "observed_at": 1000}]
    assert "_gallery_recognition" not in response.text and "messages" not in response.text
    with h.service.store.connect() as db:
        with pytest.raises(binding.ConversationBindingError):
            handoff.source(h.service.store, db, "owner", h.g, h.service._now(), mode=handoff.UNAVAILABLE_SESSION_MODE)
    gid = g["request_message_id"]
    for change in ("missing", "parent", "A_body", "A_parent", "archived", "live", "dangling", "alias",
                   "g_user", "g_answer", "g_active", "c_active", "duplicate", "fork", "unlinked"):
        h.doc = deepcopy(pristine)
        m = h.doc["mapping"]
        if change == "missing":
            del m[c]
            m[b]["children"] = []
            h.doc["current_node"] = b
        elif change == "parent":
            m[c]["parent"] = anchor
        elif change == "A_body":
            m[anchor]["message"]["content"]["parts"] = ["wrong"]
        elif change == "A_parent":
            m[user]["parent"] = "wrong"
        elif change == "archived":
            h.doc["is_archived"] = True
        elif change == "live":
            m[user]["message"]["status"] = "pending"
        elif change == "dangling":
            m[user]["children"].append(gid)
        elif change in ("alias", "duplicate"):
            m["alias"] = deepcopy(m[user])
            m["alias"]["message"]["id"] = gid if change == "alias" else b
        elif change in ("g_user", "g_answer", "g_active"):
            m[gid] = deepcopy(m[c])
            m[gid]["message"]["id"] = gid
            m[gid]["parent"] = c
            m[c]["children"] = [gid]
            h.doc["current_node"] = gid
            if change != "g_user":
                late_answer(h.doc, gid, "G-answer")
                if change == "g_active":
                    m["G-answer"]["message"]["status"] = "in_progress"
        elif change == "c_active":
            late_answer(h.doc, c, "pending")
            m["pending"]["message"]["status"] = "in_progress"
        elif change == "fork":
            late_answer(h.doc, b, "B-final")
            m[b]["children"].append(c)
        else:
            m["outside"] = deepcopy(m[user])
            m["outside"]["message"].update(id="outside", status="in_progress")
        response = h.client.get(url)
        if change in ("missing", "parent", "A_parent", "A_body", "fork", "archived"):
            assert response.status_code == 200 and response.json() == data, change
            continue
        if change in ("live", "c_active", "unlinked"):
            status, code = 503, "CHAT_SUPERSEDE_READ_UNAVAILABLE"
        elif change in ("g_user", "g_answer", "g_active"):
            status, code = 409, "CHAT_GALLERY_SOURCE_MESSAGE_PRESENT"
        else:
            status, code = 409, "CHAT_GALLERY_SOURCE_MESSAGE_AMBIGUOUS"
        assert (response.status_code, response.json()["detail"]["code"]) == (status, code), change
    h.doc = deepcopy(pristine)
    late_answer(h.doc, c, "C-final")
    assert h.client.get(url).json() == data
    assert [row(h.service, rid) for rid in ids] == saved and h.product.get(h.ident, "same-product") == parent
    h.doc = pristine
    count = len(h.reads)
    for rid, fields in ((h.g, {"_gallery_recognition": None}), (h.g, {"send_count": 1}),
                        (h.g, {"content": "saved"}), (h.g, {"_submission_started": True}),
                        (h.queued, {"_executing": True}), (h.original, {"_send_hold": True}),
                        (h.first, {"content": "changed"}), (h.queued, {"request_parent_message_id": anchor})):
        update(h.service, rid, **fields)
        assert h.client.get(url).status_code == 409, tuple(fields)
        with h.service.store.transaction() as db:
            h.service.store.write_receipt(db, "text", "owner", rid, saved[ids.index(rid)])
    eligibility["state"] = "unknown"
    assert h.client.get(url).status_code == 503
    eligibility["state"] = "eligible"
    accounts._bound_chat_token_for_watch.return_value = None
    assert h.client.get(url).status_code == 503
    accounts._bound_chat_token_for_watch.return_value = "fixture-token"
    assert len(h.reads) == count
    accounts.inspect_bound_chat_for_watch.side_effect = [
        {"reason": "ready", "revision": "v1"}, {"reason": "ready", "revision": "v2"}]
    assert h.client.get(url).status_code == 503
    accounts.inspect_bound_chat_for_watch.side_effect = binding.ConversationBindingError("not ready")
    assert h.client.get(url).status_code == 503
    accounts.inspect_bound_chat_for_watch.side_effect = None
    with monkeypatch.context() as patch:
        def unreadable(*args, **kwargs):
            raise OSError("read failed")
        patch.setattr(binding.OpenAIBackendAPI, "_get_conversation", unreadable)
        assert h.client.get(url).status_code == 503
    assert h.client.get(url).json() == data
    for incomplete in ({}, {"mapping": {}}, {**pristine, "current_node": "not-loaded"}):
        h.doc = incomplete
        assert h.client.get(url).status_code == 503
    h.doc = pristine
    # A real pause may arrive while the upstream detail is being read.
    def pause(*args, **kwargs):
        h.product.admission_control(h.ident, "same-product", True, 0)
        return deepcopy(h.doc)
    monkeypatch.setattr(binding.OpenAIBackendAPI, "_get_conversation", pause)
    assert h.client.get(url).status_code == 409
    assert h.product.get(h.ident, "same-product")["admission_control"]["state"] == "paused"
    assert not h.sends


@pytest.fixture
def gallery_switch(gallery, monkeypatch, request):
    from services.account_service import account_service
    from services.model_service import model_catalog_service
    h = gallery
    prefix, _ = refused_gallery(h, getattr(request, "param", "second"))
    h.doc["current_node"] = h.ids[3]
    h.preflight = lambda: None
    h.path = prefix + "/account-handoff"
    h.child = "00000000-0000-4000-8000-000000000004"
    h.sessions = {}
    h.created = []
    accounts = h.admission.accounts
    monkeypatch.setattr(account_service, "admission_accounts", accounts.admission_accounts)
    monkeypatch.setattr(account_service, "resolve_public_chat_account", accounts.resolve_public_chat_account)
    monkeypatch.setattr(account_service, "inspect_bound_text_model_account", lambda *_: "ready")
    monkeypatch.setattr(model_catalog_service, "inspect_prepared_bound_model", lambda *_: ("listed", 1000, None))
    def create(**kw):
        assert kw == {"requested_account_identity": "account", "text_model": "fixture-text"}
        h.created.append(kw)
        return "binding", "account"
    monkeypatch.setattr(account_service, "create_text_conversation_binding", create)
    binding.account_service.inspect_bound_chat_for_watch.return_value = {"reason": "ready", "revision": "v1"}
    binding.account_service._bound_chat_token_for_watch.return_value = "fixture-token"
    async def offline(*args, **kwargs):
        pass
    monkeypatch.setattr(api, "filter_or_log", offline)
    h.prep = h.client.get(h.path).json()
    first = row(h.service, h.first)
    with h.service.store.connect() as db:
        digest = db.execute("SELECT request_hash FROM requests WHERE id=?", (h.first,)).fetchone()[0]
    h.payload = dict(client_request_id=h.child, original_input_hash=h.prep["original_input_hash"],
        mode="unavailable_new_session", expected_product_work_version=h.prep["expected_product_work_version"],
        product_work=dict(product_ref="same-product", step_ref="direct-listing.gallery.review:" + h.child),
        target_account_ref=h.prep["targets"][0]["target_account_ref"], thinking_effort="standard",
        context_refs=[dict(request_id=h.first, input_hash=digest, result_sha256=h.proof["accepted_content_sha256"])],
        messages=[*h.body["messages"], {"role": "assistant", "content": first["content"]},
                  {"role": "user", "content": "Continue this product's current gallery review in this new session using the source material above."}])
    def events(backend, **kwargs):
        assert kwargs["messages"] == h.payload["messages"] and not kwargs.get("conversation_id")
        wire = backend._conversation_payload(kwargs["messages"], "fixture-text", "UTC")
        h.preflight()
        backend.text_pre_send_check(None)
        h.local()
        current_request.get().before_send()
        h.sends.append(h.child)
        mid = backend.text_request_message_id
        cid = "new-chat" if not h.sessions else "next-chat"
        h.new = h.sessions[cid] = {"conversation_id": cid, "current_node": mid, "is_archived": False, "mapping": {
            mid: {"parent": backend.text_request_parent_message_id, "children": [],
                  "message": {**wire["messages"][-1], "status": "finished_successfully"}}}}
        if getattr(h, "stop_child", False):
            yield {"type": "conversation.delta", "conversation_id": cid, "delta": ""}
            raise TimeoutError("synthetic disconnect after submission")
        late_answer(h.new, mid, "new-answer")
        yield {"type": "conversation.delta", "conversation_id": cid, "delta": "review"}
    monkeypatch.setattr(binding, "conversation_events", events)
    h.submit = lambda: h.client.post(h.path, json=h.payload)
    return h


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_gallery_switch_rechecks_original_before_binding(gallery_switch):
    h = gallery_switch
    gid = row(h.service, h.g)["request_message_id"]
    original = deepcopy(h.doc)
    for case, status, code in (
        ("present", 409, "CHAT_GALLERY_SOURCE_MESSAGE_PRESENT"),
        ("alias", 409, "CHAT_GALLERY_SOURCE_MESSAGE_AMBIGUOUS"),
        ("active", 503, "CHAT_SUPERSEDE_READ_UNAVAILABLE"),
        ("unreadable", 503, "CHAT_SUPERSEDE_READ_UNAVAILABLE"),
        ("incomplete", 503, "CHAT_SUPERSEDE_READ_UNAVAILABLE"),
        ("busy", 503, "CHAT_SUPERSEDE_READ_UNAVAILABLE"),
    ):
        h.doc = deepcopy(original)
        h.doc["is_archived"] = True
        node = h.doc["mapping"][h.ids[3]]
        if case == "present":
            node["children"] = [gid]
            h.doc["mapping"][gid] = {"parent": h.ids[3], "children": [], "message": {
                "id": gid, "author": {"role": "user"}, "status": "finished_successfully"}}
            h.doc["current_node"] = gid
        elif case == "alias":
            node["id"] = gid
        elif case == "incomplete":
            h.doc["mapping"]["partial"] = {"parent": h.ids[3]}
        else:
            node["message"]["status"] = {"active": "running", "busy": " In_Progress "}.get(case, "")
        response = h.submit()
        assert (response.status_code, response.json().get("detail", {}).get("code")) == (status, code), case
        assert not h.created and not h.sends
    h.doc = original
    assert h.submit().status_code == 200 and len(h.created) == 1


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("old_branch", ["unchanged", "changed", "missing", "archived"])
def test_verified_gallery_switch(gallery_switch, monkeypatch, old_branch):
    from services.work_lifecycle import WorkLifecycleError
    h = gallery_switch
    originals = [row(h.service, k) for k in (h.first, h.original, h.queued, h.g)]
    if old_branch == "archived":
        h.doc["is_archived"] = True
    elif old_branch == "changed":
        h.doc["mapping"][h.ids[3]]["parent"] = h.ids[1]
    elif old_branch == "missing":
        h.doc["mapping"].pop(h.ids[3])
        h.doc["mapping"][h.ids[2]]["children"] = []
        h.doc["current_node"] = h.ids[2]
    accepted = h.submit()
    assert accepted.status_code == 200, accepted.json()
    assert not accepted.json()["existing"] and accepted.json()["request_id"] == h.child
    readback = h.client.get(h.path).json()
    assert readback["existing"]["request_id"] == h.child and not readback["targets"]
    assert h.submit().json()["existing"] is True and len(h.created) == 1
    assert h.client.post(h.path, json={**h.payload, "client_request_id": "another"}).status_code == 409
    assert not h.sends
    claim = h.admission.claim_next()
    assert claim and claim.request_id == h.child
    h.admission.execute(claim)
    result = row(h.service, h.child)
    assert result["status"] == "succeeded", (result.get("error_code"), h.sends)
    assert h.sends == [h.child] and h.admission.claim_next() is None
    assert h.client.get(h.path).json()["existing"]["status"] == "succeeded"
    assert h.submit().json()["existing"] is True and len(h.created) == 1
    archives = []
    def patch(backend, url, **kw):
        assert kw["json"] == {"is_archived": True}
        cid = url.split("/")[-1]
        archives.append(cid)
        doc = h.doc if cid == "conversation" else h.new
        doc["is_archived"] = True
        if cid == "conversation":
            raise TimeoutError("synthetic lost archive acknowledgement")
        return SimpleNamespace(status_code=200)
    monkeypatch.setattr(binding.OpenAIBackendAPI, "patch", patch)
    with pytest.raises(WorkLifecycleError):
        h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")
    archive = lambda: h.product.archive_retired_session(h.ident, "same-product", h.g,
                                                        h.payload["expected_product_work_version"])
    prior = deepcopy(h.doc)
    late_answer(h.doc, h.doc["current_node"], "pending")
    h.doc["mapping"]["pending"]["message"]["status"] = "in_progress"
    assert archive()["retired_sessions"][0]["archive_status"] == "pending" and not archives
    h.doc = deepcopy(prior)
    gid = row(h.service, h.g)["request_message_id"]
    h.doc["mapping"][gid] = {"parent": h.doc["current_node"], "children": [], "message": {
        "id": gid, "author": {"role": "user"}, "status": "finished_successfully"}}
    assert archive()["retired_sessions"][0]["archive_status"] == "pending" and not archives
    h.doc = prior
    if old_branch != "archived":
        assert archive()["retired_sessions"][0]["archive_status"] == "pending"
        assert archives == ["conversation"]
    for _ in range(2):
        view = archive()
        assert view["retired_sessions"] == [{"request_id": h.g, "archive_status": "confirmed"}]
    expected = [] if old_branch == "archived" else ["conversation"]
    assert archives == expected
    assert h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")["state"] == "closing"
    lifecycle = WorkLifecycleService(h.service, SimpleNamespace(archive_product_work=lambda *_: None), clock=h.service.clock)
    assert lifecycle.process_one()
    closed = h.product.get(h.ident, "same-product")
    assert closed["state"] == "completed" and closed["blocked_reasons"] == []
    assert archives == expected + ["new-chat"]
    assert [row(h.service, k) for k in (h.first, h.original, h.queued, h.g)] == originals


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
def test_gallery_switch_frozen_request(gallery_switch):
    h = gallery_switch
    for change in ("id", "input", "result", "empty", "extra", "G", "A", "user", "duplicate", "version", "target"):
        wrong = deepcopy(h.payload)
        ref = wrong["context_refs"][0]
        if change in ("id", "input", "result"):
            ref[{"id": "request_id", "input": "input_hash", "result": "result_sha256"}[change]] = (
                h.original if change == "id" else "0" * 64)
        elif change == "empty":
            wrong["context_refs"] = []
        elif change == "extra":
            wrong["context_refs"].append(ref)
        elif change == "version":
            wrong["expected_product_work_version"] += 1
        elif change == "target":
            wrong["target_account_ref"] = "car_" + "b" * 43
        elif change == "duplicate":
            wrong["messages"].insert(-1, wrong["messages"][-2])
        else:
            wrong["messages"][{"G": 0, "A": 1, "user": 2}[change]]["content"] += "!"
        response = h.client.post(h.path, json=wrong)
        assert response.status_code == 409, (change, response.status_code)
        assert not h.created and not h.sends
    collision = deepcopy(h.payload)
    collision["client_request_id"] = h.first
    collision["product_work"]["step_ref"] = "direct-listing.gallery.review:" + h.first
    assert h.client.post(h.path, json=collision).status_code == 409 and not h.created
    assert h.submit().status_code == 200
    h.payload["messages"][-2]["content"] += "!"
    assert h.submit().status_code == 409
    assert not h.sends and len(h.created) == 1


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("change", ["G_answer", "active", "wrong_chat", "lease", "pause", "A_drift", "G_sent"])
def test_gallery_switch_guards(gallery_switch, change):
    h = gallery_switch
    assert h.submit().status_code == 200
    claim = h.admission.claim_next()
    assert claim and claim.request_id == h.child
    def mutate():
        if change == "G_answer":
            gid = row(h.service, h.g)["request_message_id"]
            m = h.doc["mapping"]
            m[gid] = deepcopy(m[h.ids[3]])
            m[gid]["message"]["id"] = gid
            m[gid]["parent"] = h.ids[3]
            m[h.ids[3]]["children"] = [gid]
            late_answer(h.doc, gid, "G-final")
        elif change == "active":
            late_answer(h.doc, h.ids[3], "pending")
            h.doc["mapping"]["pending"]["message"]["status"] = "in_progress"
        elif change == "wrong_chat":
            h.doc["conversation_id"] = "foreign"
        elif change == "lease":
            update(h.service, h.queued, recovery_claim_id="reader", recovery_lease_until=h.service._now()+90)
        elif change == "pause":
            h.product.admission_control(h.ident, "same-product", True, 0)
        elif change == "A_drift":
            update(h.service, h.first, content="changed")
        else:
            update(h.service, h.g, _submission_started=True, send_count=1)
        h.mutated = True
    if change in {"G_answer", "active", "wrong_chat"}:
        h.preflight = mutate
    else:
        h.local = mutate
    h.admission.execute(claim)
    assert h.mutated and not h.sends and not row(h.service, h.child)["_submission_started"]


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("exhausted", [False, True, "read_back"])
def test_gallery_switch_second_inherits_answer_once(gallery_switch, monkeypatch, exhausted):
    h = gallery_switch
    assert h.submit().status_code == 200
    h.stop_child = True
    h.admission.execute(h.admission.claim_next())
    child = row(h.service, h.child)
    assert h.sends == [h.child] and child["status"] == "unknown", child.get("error_code")
    h.service.clock.now += h.admission.CLAIM_SECONDS + 1
    assert h.client.get(h.path.replace(h.g, h.child)).status_code == 409

    def stop_child():
        if exhausted == "read_back":
            h.service.recovery_reader = lambda r: binding.ConversationBindingService._read_text_request_result(
                None, r, document=h.sessions[r["conversation_id"]])
            h.service.recover("owner", h.child, explicit_ended_recheck=True)
            return
        # Legacy fixture: a stop marker alone does not prove the observed branch.
        update(h.service, h.child, _attempt_reason="ORIGINAL_RESULT_NO_FINAL",
               error_code="CONVERSATION_OUTCOME_UNKNOWN", recovery_attempt=3,
               _result_last_checked_at=h.service._now(), _turn_reserved=False, _claim_id=None, _claim_until=None,
               _attempt_finished_at=h.service._now(), recovery_next_at=None)
    stop_child()
    if exhausted == "read_back":
        assert h.client.get(h.path).json()["existing"]["redo_sends_upper_bound"] == 1
    path = h.path.replace(h.g, h.child)
    reply = h.client.get(path)
    assert reply.status_code == 200, reply.json()
    prep = reply.json()
    retained = h.client.get(path.replace("account-handoff", "retained-input"))
    assert retained.status_code == 200 and retained.json()["input"]["messages"] == h.payload["messages"]
    h.child = "00000000-0000-4000-8000-000000000005"
    h.payload.update(client_request_id=h.child, original_input_hash=prep["original_input_hash"],
                     expected_product_work_version=prep["expected_product_work_version"])
    h.payload["product_work"]["step_ref"] = "direct-listing.gallery.review:" + h.child
    h.path = path
    messages = h.payload["messages"]
    messages.extend(deepcopy(messages[-2:]))
    assert h.submit().status_code == 409
    messages.pop(-2)
    response = h.submit()
    assert response.status_code == 200, response.json()
    assert h.submit().json()["existing"] and len(h.created) == 2
    assert sum(m["role"] == "assistant" for m in messages) == 1
    h.stop_child = bool(exhausted)
    claim = h.admission.claim_next()
    assert claim and claim.request_id == h.child
    h.admission.execute(claim)
    final = row(h.service, h.child)
    assert len(h.sends) == 2 and len(set(h.sends)) == 2
    if exhausted:
        assert final["status"] == "unknown"
        h.service.clock.now += h.admission.CLAIM_SECONDS + 1
        stop_child()
        assert h.client.get(h.path.replace(h.sends[0], h.child)).status_code == 409
        assert len(h.created) == 2 and h.admission.claim_next() is None
        from services.work_lifecycle import WorkLifecycleError
        with pytest.raises(WorkLifecycleError):
            h.product.close(h.ident, "same-product", results_saved=True, outcome="failed")
        if exhausted is True:
            assert "redo_sends_upper_bound" not in h.client.get(h.path).json()["existing"]
            with pytest.raises(WorkLifecycleError):
                h.product.archive_retired_session(h.ident, "same-product", h.g, h.payload["expected_product_work_version"])
            return
        assert h.client.get(h.path).json()["existing"]["redo_sends_upper_bound"] == 2
        from services.text_account_handoff import exhausted_listing_handoff_failure
        store = h.service.store
        with store.transaction() as db:
            parent = store.runtime(db, final["_product_work_key"])
            def chain():
                return exhausted_listing_handoff_failure(store, db, parent, h.service._now())
            assert chain() == (h.g, *h.sends)
            for rid in h.sends:
                original = store.read_receipt(db, "text", "owner", rid)
                for change in (dict(recovery_reason=None), dict(_result_last_checked_at=None),
                               dict(recovery_claim_id="reader", recovery_lease_until=h.service._now() + 30),
                               dict(_recovery_paused=True), dict(_submission_started=False),
                               dict(upstream_unfinished=True), dict(send_count=2), dict(send_count=0),
                               dict(status="succeeded", content="late"), dict(provider_account_identity="other"),
                               dict(conversation_id="conversation")):
                    store.write_receipt(db, "text", "owner", rid, {**original, **change})
                    assert not chain(), change
                store.write_receipt(db, "text", "owner", rid, original)
        import api.task_results as results
        monkeypatch.setattr(results, "require_identity", api.require_identity)
        monkeypatch.setattr(results, "text_task_service", h.service)
        h.client.app.include_router(results.create_router())
        for rid in h.sends:
            path = h.path.replace(h.sends[0], rid).replace("account-handoff", "snapshot")
            for r in (h.client.get(path).json(), h.client.get("/api/task-results/text/" + rid).json()["receipt"]):
                assert r["status"] == "unknown" and r["recovery_automatic_stopped"]
                assert r["recovery_stop_reason"] == "ORIGINAL_RESULT_NO_FINAL"
    else:
        assert final["status"] == "succeeded", (final.get("error_code"), final.get("status"), len(h.sends))
    assert h.client.get(h.path).json()["existing"]["request_id"] == h.child
    archived = []
    def patch(backend, url, **kw):
        cid = url.split("/")[-1]
        archived.append(cid)
        (h.doc if cid == "conversation" else h.sessions[cid])["is_archived"] = True
        return SimpleNamespace(status_code=200)
    monkeypatch.setattr(binding.OpenAIBackendAPI, "patch", patch)
    for rid in (h.g, h.sends[0]):
        if exhausted and rid == h.sends[0]:
            saved = deepcopy(h.sessions["new-chat"])
            late_answer(h.sessions["new-chat"], saved["current_node"], "late")
            pending = h.product.archive_retired_session(h.ident, "same-product", rid, h.payload["expected_product_work_version"])
            assert {"request_id": rid, "archive_status": "pending",
                    "archive_error_code": "CHAT_SUPERSEDE_CURSOR_CHANGED"} in pending["retired_sessions"]
            assert archived == ["conversation"]
            h.sessions["new-chat"] = saved
        view = h.product.archive_retired_session(h.ident, "same-product", rid, h.payload["expected_product_work_version"])
        assert {"request_id": rid, "archive_status": "confirmed"} in view["retired_sessions"], view["retired_sessions"]
    outcome = "failed" if exhausted else "completed"
    if exhausted:
        with pytest.raises(WorkLifecycleError):
            h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")
    assert h.product.close(h.ident, "same-product", results_saved=True, outcome=outcome)["state"] == "closing"
    lifecycle = WorkLifecycleService(h.service, SimpleNamespace(archive_product_work=lambda *_: None), clock=h.service.clock)
    if exhausted:
        saved = deepcopy(h.sessions["next-chat"])
        late_answer(h.sessions["next-chat"], saved["current_node"], "stream")
        h.sessions["next-chat"]["mapping"]["stream"]["message"].update(status="in_progress", end_turn=False)
        assert lifecycle.process_one()
        assert archived == ["conversation", "new-chat"]
        waiting = h.product.get(h.ident, "same-product")
        assert waiting["state"] == "closing" and waiting["slot_held"] and waiting["cleanup_pending"]
        h.sessions["next-chat"] = saved
        h.service.clock.now += 301
    assert lifecycle.process_one()
    from api import product_works
    monkeypatch.setattr(product_works, "require_identity", api.require_identity)
    monkeypatch.setattr(product_works, "trusted_source", api.trusted_source)
    monkeypatch.setattr(product_works, "get_product_work_service", lambda: h.product)
    h.client.app.include_router(product_works.create_router())
    def read_closed():
        result = h.client.get("/api/product-works", params={"product_ref": "same-product"})
        assert result.status_code == 200
        return result.json()
    closed = read_closed()
    assert closed["state"] == outcome and not closed["slot_held"] and not closed["cleanup_pending"]
    assert closed["archive"] == {"total": 1, "confirmed": 1, "pending": 0}
    assert closed["results_saved"] and closed["blocked_reasons"] == []
    with h.service.store.transaction() as db:
        parent = h.service.store.runtime(db, final["_product_work_key"])
        key, = parent["archive_keys"]
        saved = h.service.store.runtime(db, key)
        h.service.store.set_runtime(db, key, {**saved, "last_request_id": h.sends[0]})
    assert "PRODUCT_WORK_TURN_UNFINISHED" in read_closed()["blocked_reasons"]
    with h.service.store.transaction() as db:
        h.service.store.set_runtime(db, key, saved)
        h.service.store.set_runtime(db, parent["key"], {**parent, "results_saved": False})
    assert "PRODUCT_WORK_TURN_UNFINISHED" in read_closed()["blocked_reasons"]
    with h.service.store.transaction() as db:
        h.service.store.set_runtime(db, parent["key"], parent)
    assert read_closed()["blocked_reasons"] == []
    assert archived == ["conversation", "new-chat", "next-chat"]
    if exhausted:
        assert all(row(h.service, rid)["status"] == "unknown" for rid in h.sends)
        assert len(h.sends) == 2 and h.admission.claim_next() is None
        previous = row(h.service, h.sends[0])
        for change in (dict(recovery_reason=None), dict(_supersedes_request_id="other"),
                       dict(provider_account_identity="different"), dict(_recovery_paused=True)):
            update(h.service, h.sends[0], **change)
            assert "PRODUCT_WORK_TURN_UNFINISHED" in read_closed()["blocked_reasons"]
            update(h.service, h.sends[0], **{key: previous.get(key) for key in change})
        assert read_closed()["blocked_reasons"] == []


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("change", ["answer", "pause", "lease", "A_digest"])
def test_gallery_switch_source_changes_while_binding(gallery_switch, monkeypatch, change):
    from services.account_service import account_service
    h = gallery_switch
    def bind(**kw):
        if change == "answer":
            update(h.service, h.g, status="succeeded", content="G late", upstream_outcome="completed",
                   _submission_started=True, _upstream_terminal=True)
        elif change == "pause":
            h.product.admission_control(h.ident, "same-product", True, 0)
        elif change == "lease":
            update(h.service, h.queued, recovery_claim_id="reader", recovery_lease_until=h.service._now()+90)
        else:
            update(h.service, h.first, content="changed")
        h.created.append(kw)
        return "binding", "account"
    monkeypatch.setattr(account_service, "create_text_conversation_binding", bind)
    assert h.submit().status_code == 409 and len(h.created) == 1
    view = h.product.get(h.ident, "same-product")
    assert not view.get("active_session") and len(view["members"]) == 4 and not h.sends
    if change == "answer":
        assert row(h.service, h.g)["content"] == "G late"


def _original_gallery_branch(h, monkeypatch):
    from api import task_results
    prefix, g = refused_gallery(h, "first")
    assert g.get("_submission_parent_message_id") is None and g["request_parent_message_id"] == h.ids[1]
    accounts = binding.account_service
    accounts.inspect_bound_chat_for_watch.return_value = {"reason": "ready", "revision": "v1"}
    accounts._bound_chat_token_for_watch.return_value = "fixture-token"
    monkeypatch.setattr(task_results, "require_identity", api.require_identity)
    monkeypatch.setattr(task_results, "text_task_service", h.service)
    h.client.app.include_router(task_results.create_router())
    key, anchor = g["request_message_id"], h.ids[1]
    mapping = h.doc["mapping"]
    mapping[anchor]["children"].append(key)
    mapping[key] = {"parent": anchor, "children": [], "message": {
        "id": key, "author": {"role": "user"}, "status": "finished_successfully",
        "content": {"content_type": "text", "parts": ["gallery"]}}}
    late_answer(h.doc, key, "original-G-answer")

    def recover():
        response = h.client.post(prefix + "/recover", json={})
        assert response.status_code == 200
        return response.json()

    def query():
        return h.client.get("/api/task-results/text/" + h.g).json()
    return g, prefix, recover, query


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("fault", ["first", "later", "persistent", "changed", "invalid", "missing", "throttled",
                                   "pre_http", "wrong_account", "persistent_after_active", "not_received"])
def test_gallery_original_interrupted(gallery, monkeypatch, fault):
    h = gallery
    g, _, recover, query = _original_gallery_branch(h, monkeypatch)
    clock = h.service.clock
    answer = h.doc["mapping"]["original-G-answer"]["message"]
    h.admission.recoveries["text"] = lambda owner, rid: h.service.read(owner, rid, _scheduled_recovery=True)
    prior = fault in ("later", "changed", "persistent_after_active")
    if prior:
        answer.update(status="in_progress", end_turn=False)
        recover()
        observed = row(h.service, h.g)
        assert observed["recovery_next_at"] == clock.now + 30
        clock.now += 30
        answer.update(status="finished_successfully", end_turn=True)
    get = binding.OpenAIBackendAPI._get_conversation
    attempts = []
    def interrupt(backend, cid, **kw):
        assert cid == g["conversation_id"]
        attempts.append(clock.now)
        if fault == "pre_http":
            raise binding.AccountRequestDeadlineExceeded()
        if fault == "wrong_account":
            binding.account_service.inspect_bound_chat_for_watch.return_value = {"reason": "ready", "revision": "v2"}
        if fault == "invalid":
            raise ValueError("not a readable mapping")
        if fault == "missing":
            raise binding.UpstreamHTTPError("fixture", 404, {})
        if fault == "throttled" and len(attempts) == 1:
            raise binding.UpstreamHTTPError("fixture", 429, {}, retry_after=80)
        if len(attempts) == 1 or fault.startswith("persistent"):
            raise TimeoutError("sensitive upstream detail")
        return get(backend, cid, **kw)
    monkeypatch.setattr(binding.OpenAIBackendAPI, "_get_conversation", interrupt)
    if fault == "not_received":
        clock.now += 900
        h.admission.recover_one()
        assert query()["status"] == "failed" and not attempts and row(h.service, h.g) == g
        return
    if prior:
        h.admission.recover_one()
    else:
        recover()
    pending = row(h.service, h.g)
    assert len(attempts) == 1 and not h.sends
    if fault in ("invalid", "missing", "pre_http", "wrong_account"):
        assert pending == g
        return
    delay = 80 if fault == "throttled" else 60 if prior else 30
    assert pending.get("recovery_next_at") == clock.now + delay
    assert pending["recovery_attempt"] == (2 if prior else 1)
    assert not h.service._public_not_submitted(pending)
    assert "sensitive upstream detail" not in str(pending)
    for field in ("_original_result_observation", "_result_last_checked_at", "_result_no_progress_reads",
                  "_result_last_progress_at", "_result_observation_started_at", "recovery_reason"):
        assert pending.get(field) == (observed if prior else g).get(field)
    for _ in range(8):
        assert query()["status"] == "failed"
    clock.now += delay - 1
    h.admission.recover_one()
    assert len(attempts) == 1
    clock.now += 1
    if fault == "changed":
        del h.doc["mapping"]["original-G-answer"]
        late_answer(h.doc, g["request_message_id"], "different")
    h.admission.recover_one()
    saved = row(h.service, h.g)
    assert len(attempts) == 2 and not h.sends
    if fault.startswith("persistent"):
        for delay in ((120, 240, 300, 300) if prior else (60, 120, 240, 300, 300)):
            assert saved["recovery_next_at"] == clock.now + delay
            clock.now += delay
            h.admission.recover_one()
            saved = row(h.service, h.g)
        assert saved.get("_original_result_observation") == (observed if prior else g).get("_original_result_observation")
        assert not saved.get("_result_no_progress_reads")
    if fault == "changed" or fault.startswith("persistent"):
        assert saved["status"] == "failed" and not saved.get("recovery_next_at")
        assert not h.service._public_not_submitted(saved)
        clock.now += 900
        h.admission.recover_one()
        assert row(h.service, h.g) == saved and not h.sends
        return
    assert saved["status"] == "succeeded" and saved["content"] == "original-G-answer"
    assert not saved.get("recovery_last_read_error") and not saved.get("recovery_next_at")


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("delivery", ["direct", "delayed", "stalled", "changed"])
def test_original_gallery_recovery(gallery, monkeypatch, delivery):
    h = gallery
    g, prefix, recover, query = _original_gallery_branch(h, monkeypatch)
    accounts = binding.account_service
    key, anchor = g["request_message_id"], h.ids[1]
    pristine = deepcopy(h.doc)
    preserved = [row(h.service, rid) for rid in (h.first, h.original, h.queued)]
    reads = len(h.reads)
    assert query()["status"] == "failed" and len(h.reads) == reads
    assert h.service.read("owner", h.g)["status"] == "failed" and len(h.reads) == reads
    invalid = ("missing", "wrong_parent", "alias", "unproven", "peer_active", "fork", "wrong_user",
               "wrong_account", "wrong_conversation", "wrong_message", "wrong_answer", "detached",
               "two_parents", "two_answer_parents", "phantom_child", "A_drift")
    for change in invalid if delivery in ("direct", "delayed") else ():
        h.doc = deepcopy(pristine)
        m = h.doc["mapping"]
        if delivery == "delayed":
            m["original-G-answer"]["message"].update(end_turn=False, status="in_progress")
        if change == "missing":
            del m[key]
        elif change == "wrong_parent":
            m[key]["parent"] = h.ids[3]
            m[anchor]["children"].remove(key)
            m[h.ids[3]]["children"].append(key)
        elif change == "alias":
            m["other"] = deepcopy(m[key])
        elif change == "unproven":
            m["original-G-answer"]["message"].update(end_turn=False, status="in_progress")
            m["original-G-answer"]["message"].pop("end_turn")
        elif change == "peer_active":
            m[h.ids[3]]["message"]["status"] = "running"
        elif change == "fork":
            late_answer(h.doc, key, "another")
            m[key]["children"].append("original-G-answer")
        elif change == "wrong_user":
            m[key]["message"]["content"]["parts"][-1] = "different"
        elif change == "wrong_account":
            accounts.inspect_bound_chat_for_watch.return_value = {"reason": "unavailable"}
        elif change == "wrong_conversation":
            h.doc["conversation_id"] = "different"
        elif change == "wrong_message":
            m[key]["message"]["id"] = "different"
        elif change == "wrong_answer":
            m["other"] = deepcopy(m["original-G-answer"])
        elif change == "two_parents":
            m[h.ids[3]]["children"].append(key)
        elif change == "two_answer_parents":
            m[h.ids[3]]["children"].append("original-G-answer")
        elif change == "phantom_child":
            m[key]["children"].append("missing-answer")
        elif change == "A_drift":
            m[anchor]["message"]["content"]["parts"] = ["changed"]
        else:
            m[anchor]["children"].remove(key)
        assert recover()["status"] == "failed", change
        assert row(h.service, h.g) == g and not h.sends
        accounts.inspect_bound_chat_for_watch.return_value = {"reason": "ready", "revision": "v1"}
    h.doc = pristine
    if delivery != "direct":
        answer = h.doc["mapping"]["original-G-answer"]["message"]
        answer.update(end_turn=False, status="in_progress")
        h.admission.recoveries["text"] = lambda owner, rid: h.service.read(owner, rid, _scheduled_recovery=True)
        recover()
        pending = row(h.service, h.g)
        clock = h.service.clock
        assert pending.get("recovery_next_at") == clock.now + 30
        assert not h.service._public_not_submitted(pending)
        assert pending["_submission_started"] is False and not h.sends
        reads = len(h.reads)
        for _ in range(8):
            assert query()["status"] == "failed"
            h.service.read("owner", h.g)
        recover()
        h.admission.recover_one()
        assert len(h.reads) == reads and not h.sends
        if delivery == "stalled":
            for delay in (30, 60, 120, 240, 300, 300):
                assert row(h.service, h.g)["recovery_next_at"] == clock.now + delay
                clock.now += delay
                h.admission.recover_one()
            stopped = row(h.service, h.g)
            assert not stopped.get("recovery_next_at") and not stopped.get("content")
            assert not h.service._public_not_submitted(stopped)
            clock.now += 900
            h.admission.recover_one()
            assert row(h.service, h.g) == stopped and not h.sends
            recover()
            assert row(h.service, h.g) == stopped and not h.sends
            answer.update(end_turn=True, status="finished_successfully")
            assert recover()["status"] == "succeeded" and not h.sends
            return
        clock.now += 30
        if delivery == "changed":
            del h.doc["mapping"]["original-G-answer"]
            late_answer(h.doc, key, "another-answer")
            h.admission.recover_one()
            assert not row(h.service, h.g).get("content") and not h.sends
            assert not h.service._public_not_submitted(row(h.service, h.g))
            return
        h.product.admission_control(h.ident, "same-product", True, 0)
        h.admission.recover_one()
        assert row(h.service, h.g) == pending and len(h.reads) == reads
        h.product.admission_control(h.ident, "same-product", False, 1)
        from threading import Event
        answered = Event()
        def scheduled(owner, rid):
            h.service.read(owner, rid, _scheduled_recovery=True)
            if rid == h.g:
                answered.set()
        h.admission.recoveries["text"] = scheduled
        answer.update(end_turn=True, status="finished_successfully")
        h.admission.recover_one(background=True)
        assert answered.wait(5)
        assert query()["status"] == "succeeded"
    assert recover()["status"] == "succeeded"
    saved = row(h.service, h.g)
    assert saved["content"] == "original-G-answer" and saved["request_message_id"] == key
    assert saved["request_parent_message_id"] == anchor and saved["parent_message_id"] == "original-G-answer"
    assert saved["_submission_started"] is False and saved.get("_last_sent_sequence") is None
    reads = len(h.reads)
    assert query()["status"] == recover()["status"] == "succeeded" and len(h.reads) == reads
    assert row(h.service, h.g) == saved
    handoff = h.client.get(prefix + "/account-handoff").json()
    assert handoff["original_status"] == "succeeded" and not handoff.get("existing")
    assert [row(h.service, rid) for rid in (h.first, h.original, h.queued)] == preserved
    assert not h.sends and h.admission.claim_next() is None
    archived = []
    def patch(backend, url, **kw):
        archived.append(url.split("/")[-1])
        h.doc["is_archived"] = True
        return SimpleNamespace(status_code=200)
    monkeypatch.setattr(binding.OpenAIBackendAPI, "patch", patch)
    assert h.product.close(h.ident, "same-product", results_saved=True, outcome="completed")["state"] == "closing"
    assert WorkLifecycleService(h.service, None, clock=h.service.clock).process_one()
    closed = h.product.get(h.ident, "same-product")
    assert closed["state"] == "completed" and not closed["slot_held"] and not closed["blocked_reasons"]
    assert archived == ["conversation"] and not h.sends


@pytest.mark.parametrize("attempt_steps", ["gallery"], indirect=True)
@pytest.mark.parametrize("gallery_switch", ["first"], indirect=True)
@pytest.mark.parametrize("winner", ["original", "handoff", "pause"])
def test_gallery_recovery_registration_race(gallery_switch, monkeypatch, winner):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from services.account_service import account_service

    h = gallery_switch
    g = row(h.service, h.g)
    key, anchor = g["request_message_id"], h.ids[1]
    waiting, release = Event(), Event()
    create = account_service.create_text_conversation_binding
    def hold(**kw):
        waiting.set()
        assert release.wait(12)
        return create(**kw)
    monkeypatch.setattr(account_service, "create_text_conversation_binding", hold)
    read = h.service.recovery_reader
    def race(target):
        verified = read(target)
        assert verified["status"] == "succeeded"
        if winner == "handoff":
            release.set()
            assert pending.result(timeout=10).status_code == 200
        if winner == "pause":
            h.product.admission_control(h.ident, "same-product", True, 0)
        return verified
    monkeypatch.setattr(h.service, "recovery_reader", race)
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(h.submit)
        try:
            assert waiting.wait(10)
            m = h.doc["mapping"]
            m[anchor]["children"].append(key)
            m[key] = {"parent": anchor, "children": [], "message": {
                "id": key, "author": {"role": "user"}, "status": "finished_successfully",
                "content": {"content_type": "text", "parts": ["gallery"]}}}
            late_answer(h.doc, key, "original-G-answer")
            result = h.client.post(h.path.replace("account-handoff", "recover"), json={})
            assert result.status_code == 200
        finally:
            release.set()
        ack = pending.result(timeout=10)
    assert not h.sends and not h.sessions
    if winner == "original":
        assert ack.status_code == 409 and result.json()["status"] == "succeeded"
        assert row(h.service, h.g)["content"] == "original-G-answer"
    else:
        assert ack.status_code == (200 if winner == "handoff" else 409)
        assert result.json()["status"] == "failed" and row(h.service, h.g) == g
    with h.service.store.connect() as db:
        assert bool(h.service.store.read_receipt(db, "text", "owner", h.child)) == (winner == "handoff")
