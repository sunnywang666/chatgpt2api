"""An unsent request used the first cursor after two owned reviews had completed."""
from contextlib import nullcontext
from copy import deepcopy
import json
import hashlib
from unittest.mock import Mock

import pytest

from services.conversation_binding_service import ConversationBindingError, ConversationBindingService
from services.request_context import current_request
from test.test_unsent_bound_retry import retry, read


@pytest.fixture
def chain(retry, monkeypatch):
    import services.conversation_binding_service as binding

    service, admission, store, clock, original_body, envelope, _, _, _ = retry
    original = read(service, "P")
    nodes = [
        ("root", "user", "text", True, "source"),
        ("A", "assistant", "text", True, "first review"),
        ("G1-user", "user", "multimodal_text", False, "second review request"),
        ("thinking", "assistant", "thoughts", False, ""),
        ("recap", "assistant", "reasoning_recap", False, ""),
        ("B", "assistant", "text", True, "second review result"),
        ("G2-user", "user", "multimodal_text", False, "third review request"),
        ("recap2", "assistant", "reasoning_recap", False, ""),
        ("C", "assistant", "text", True, "third review result"),
    ]
    document = {"conversation_id": "conversation-0", "is_archived": False, "current_node": "C", "mapping": {}}
    for i, (node, role, kind, end, text) in enumerate(nodes):
        document["mapping"][node] = {
            "parent": nodes[i - 1][0] if i else None,
            "children": [nodes[i + 1][0]] if i + 1 < len(nodes) else [],
            "message": {"id": node, "author": {"role": role},
                        "status": "in_progress" if node == "thinking" else "finished_successfully",
                        "end_turn": end, "content": {"content_type": kind, "parts": [text]}},
        }
    with store.transaction() as db:
        parent = store.runtime(db, original["_product_work_key"])
        for rid, start, end, text in [("G1", "A", "B", "second review result"),
                                      ("G2", "B", "C", "third review result")]:
            row = {**original, "request_id": rid, "request_message_id": rid + "-user",
                   "request_parent_message_id": start, "parent_message_id": end,
                   "status": "succeeded", "error_code": None, "content": text,
                   "created_at": original["created_at"] - 2,
                   "finished_at": original["created_at"] - 1,
                   "_submission_started": True, "_executing": False, "_turn_reserved": False,
                   "_product_work": {**original["_product_work"], "step_ref": "review:" + rid}}
            db.execute("INSERT INTO requests(owner,id,request_hash,receipt) VALUES(?,?,?,?)",
                       ("owner", rid, "fixture-" + rid, json.dumps(row)))
            parent["members"].append({"kind": "text", "owner": "owner", "request_id": rid,
                                      "step_ref": "review:" + rid})
        store.set_runtime(db, original["_product_work_key"], parent)

    reads, sent = [], []
    class Backend:
        def __init__(self, **_kwargs):
            pass
        def _get_conversation(self, conversation_id, **_kwargs):
            assert conversation_id == "conversation-0"
            reads.append(conversation_id)
            return deepcopy(document)
        def close(self):
            pass

    accounts = Mock()
    accounts.get_bound_account_identity.return_value = "account-0"
    accounts.get_bound_text_access_token.return_value = "isolated-token"
    accounts.conversation_binding_lock.side_effect = lambda *_: nullcontext()
    monkeypatch.setattr(binding, "account_service", accounts)
    monkeypatch.setattr(binding, "OpenAIBackendAPI", Backend)
    before_send = []
    def events(backend, **kwargs):
        backend.text_pre_send_check(None)
        for callback in before_send:
            callback()
        current_request.get().before_send()
        sent.append(deepcopy(kwargs))
        yield {"type": "conversation.delta", "conversation_id": "conversation-0", "delta": "category result"}
    monkeypatch.setattr(binding, "conversation_events", events)
    monkeypatch.setattr(ConversationBindingService, "_read_text_request_result", staticmethod(
        lambda *_args, **_kwargs: {"status": "succeeded", "content": "category result",
                                  "parent_message_id": "category-final", "_upstream_terminal": True}))
    service.runner = ConversationBindingService().complete_text
    return service, admission, store, original, original_body, document, reads, sent, before_send


@pytest.mark.parametrize("retry", ["direct-listing.generic.recovery:P"], indirect=True)
@pytest.mark.parametrize("entry", ["completion", "seven_fields"])
def test_owned_completed_reviews_continue_once_without_rewriting_original(chain, entry):
    service, admission, store, original, body, _doc, reads, sends, _ = chain
    if entry == "completion":
        result = service.retry_bound_attempt("owner", "P")
        child_id = result["attempt"]["request_id"]
    else:
        child_id = "N"
        service.submit("owner", {"retry_unsent_request_id": "P", "client_request_id": child_id,
                                **{k: body[k] for k in ("provider_binding_id", "provider_account_identity",
                                                       "client_conversation_id", "conversation_id")},
                                "parent_message_id": "C"}, source="internal:listing")
    context = admission.claim_next()
    assert context and context.request_id == child_id
    admission.execute(context)
    child = read(service, child_id)
    assert child["status"] == "succeeded", child.get("error_code")
    assert child["content"] == "category result"
    assert len(sends) == 1 and sends[0]["messages"] == body["messages"]
    assert sends[0]["parent_message_id"] == "C"
    assert child["_product_work"]["step_ref"] == body["product_work"]["step_ref"]
    assert read(service, "P") == original
    repeated = service.retry_bound_attempt("owner", "P")
    assert repeated["existing"] and repeated["result_ready"]
    assert repeated["attempt"]["request_id"] == child_id and len(sends) == 1
    assert len(reads) == (3 if entry == "completion" else 2)


@pytest.mark.parametrize("change", [
    {"status": "unknown"}, {"_source": "foreign"}, {"provider_account_identity": "foreign"},
    {"client_conversation_id": "foreign"}, {"conversation_id": "foreign"},
    {"_turn_reserved": True}, {"_executing": True}, {"_submission_started": False},
    {"finished_at": 2001}, {"content": "different answer"}, {"request_parent_message_id": "wrong"},
    {"_product_work_key": "foreign"}, {"_recovery_paused": True},
    {"recovery_claim_id": "active-read"}, {"_recovery_claim_id": "active-read"},
    {"request_id": "wrong-id"},
    {"_product_work": {"product_ref": "product-0", "step_ref": "review:G1", "fairness": {"foreign": True}}},
])
def test_unknown_foreign_changed_or_later_turn_cannot_authorize_retry(chain, change):
    service, _admission, store, original, *_ = chain
    with store.transaction() as db:
        row = store.read_receipt(db, "text", "owner", "G1")
        row.update(change)
        store.write_receipt(db, "text", "owner", "G1", row)
    with pytest.raises(ConversationBindingError) as error:
        service.retry_bound_attempt("owner", "P")
    assert error.value.code == "CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3
    assert read(service, "P") == original


@pytest.mark.parametrize("drift", ["hidden_branch", "foreign_user", "original_found", "wrong_conversation",
                                 "analysis_final", "extra_final", "extra_final_after", "unknown_intermediate_status"])
def test_upstream_branch_changes_are_not_accepted(chain, drift):
    service, _, _, original, _, doc, _, sends, _ = chain
    if drift == "hidden_branch":
        doc["mapping"]["hidden"] = {"parent": "B", "children": [], "message": {"id": "hidden"}}
    elif drift == "foreign_user":
        doc["mapping"]["thinking"]["message"]["author"] = {"role": "user"}
    elif drift == "original_found":
        doc["mapping"][original["request_message_id"]] = {"parent": "C", "children": []}
    elif drift == "analysis_final":
        doc["mapping"]["C"]["message"]["channel"] = "analysis"
    elif drift == "extra_final":
        doc["mapping"]["thinking"]["message"].update(
            channel="final", status="finished_successfully", end_turn=True,
            content={"content_type": "text", "parts": ["another final"]})
    elif drift == "extra_final_after":
        doc["mapping"]["D"] = deepcopy(doc["mapping"]["C"])
        doc["mapping"]["D"].update(parent="C", children=[])
        doc["mapping"]["D"]["message"].update(id="D")
        doc["mapping"]["C"]["children"] = ["D"]
        doc["current_node"] = "D"
    elif drift == "unknown_intermediate_status":
        doc["mapping"]["thinking"]["message"]["status"] = "unknown"
    else:
        doc["conversation_id"] = "foreign"
    with pytest.raises(ConversationBindingError):
        service.retry_bound_attempt("owner", "P")
    assert sends == []


@pytest.mark.parametrize("state", ["paused", "pausing"])
def test_paused_product_cannot_supply_completed_turn_permission(chain, state):
    service, _, store, original, *_ = chain
    with store.transaction() as db:
        parent = store.runtime(db, original["_product_work_key"])
        parent["admission_control"] = {"state": state, "version": 1, "slot_held": False}
        store.set_runtime(db, original["_product_work_key"], parent)
    assert service._unsent_retry_completed_turns("owner", original) == []
    with pytest.raises(ConversationBindingError):
        service.retry_bound_attempt("owner", "P")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3


@pytest.mark.parametrize("mutation", ["original_step", "member_owner", "parent_fairness", "duplicate_member"])
def test_exact_product_membership_required(chain, mutation):
    service, _, store, original, *_ = chain
    with store.transaction() as db:
        parent = store.runtime(db, original["_product_work_key"])
        if mutation == "original_step":
            parent["members"][0]["step_ref"] = "different"
        elif mutation == "member_owner":
            parent["members"][1]["owner"] = "different"
        elif mutation == "parent_fairness":
            parent["fairness"] = {"foreign": True}
        else:
            parent["members"].append(deepcopy(parent["members"][1]))
        store.set_runtime(db, original["_product_work_key"], parent)
    with pytest.raises(ConversationBindingError):
        service.retry_bound_attempt("owner", "P")


def test_adding_only_child_does_not_invalidate_a_large_existing_product(chain):
    service, admission, store, original, _, _, _, sends, _ = chain
    with store.transaction() as db:
        parent = store.runtime(db, original["_product_work_key"])
        for index in range(61):
            parent["members"].append({"kind": "image", "owner": "owner", "request_id": f"old-{index}",
                                      "step_ref": f"old-{index}"})
        assert len(parent["members"]) == 64
        store.set_runtime(db, original["_product_work_key"], parent)
    result = service.retry_bound_attempt("owner", "P")
    child_id = result["attempt"]["request_id"]
    with store.connect() as db:
        assert len(store.runtime(db, original["_product_work_key"])["members"]) == 65
    # Missing old image fixtures are irrelevant to this read-only proof. Do
    # not use them to claim a real ProductWork admission/close has succeeded.
    turns = service._unsent_retry_completed_turns("owner", original)
    assert {t["request_id"] for t in turns} == {"G1", "G2"}
    assert read(service, child_id)["status"] == "queued" and sends == []


@pytest.mark.parametrize("changes", [{"status": "unknown"}, {"recovery_claim_id": "new-read"},
                                    {"_product_work": {"product_ref": "product-0", "step_ref": "different"}}])
def test_completed_member_changed_after_preflight_blocks_final_send(chain, changes):
    service, admission, store, original, _, _, _, sends, before_send = chain
    def change():
        with store.transaction() as db:
            row = store.read_receipt(db, "text", "owner", "G2")
            row.update(changes)
            store.write_receipt(db, "text", "owner", "G2", row)
    before_send.append(change)
    child_id = service.retry_bound_attempt("owner", "P")["attempt"]["request_id"]
    context = admission.claim_next()
    assert context and context.request_id == child_id
    admission.execute(context)
    assert sends == []
    assert read(service, child_id)["_submission_started"] is False
    assert read(service, "P") == original


@pytest.mark.parametrize("mutation", ["malformed_pause", "missing_donor_step"])
def test_malformed_owned_turn_permission_is_rejected(chain, mutation):
    service, _, store, original, *_ = chain
    with store.transaction() as db:
        parent = store.runtime(db, original["_product_work_key"])
        if mutation == "malformed_pause":
            parent["admission_control"] = {"state": "paused"}
        else:
            member = next(m for m in parent["members"] if m["request_id"] == "G1")
            member.pop("step_ref")
            row = store.read_receipt(db, "text", "owner", "G1")
            row["_product_work"].pop("step_ref")
            store.write_receipt(db, "text", "owner", "G1", row)
        store.set_runtime(db, original["_product_work_key"], parent)
    with pytest.raises(ConversationBindingError):
        service.retry_bound_attempt("owner", "P")


@pytest.mark.parametrize("retry", ["direct-listing.generic.recovery:P"], indirect=True)
def test_readonly_old_cursor_then_original_completion_api_selects_current_cursor(chain, monkeypatch):
    """The caller sends only the original ID; a receipt GET never refreshes its parent."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import api.generation_completion as completion_api
    import api.task_results as results_api
    import api.external_images as external_api
    from services.generation_completion import GenerationCompletionService
    from services.product_work import _key

    service, admission, store, original, body, _doc, reads, sends, _ = chain
    # Use the actual trusted admin route and its owner-scoped SQL checks.
    with store.transaction() as db:
        old_key = original["_product_work_key"]
        key = _key(original["_source"], "admin", original["_product_work"]["product_ref"])
        parent = store.runtime(db, old_key)
        parent.update(key=key, owner="admin")
        for member in parent["members"]:
            member["owner"] = "admin"
        store.set_runtime(db, key, parent)
        for rid in ("P", "G1", "G2"):
            row = store.read_receipt(db, "text", "owner", rid)
            row["_product_work_key"] = key
            db.execute("UPDATE requests SET owner='admin' WHERE owner='owner' AND id=?", (rid,))
            store.write_receipt(db, "text", "admin", rid, row)
        db.execute("UPDATE requests SET request_hash=? WHERE owner='admin' AND id='P'",
                   (service._submission_identity("admin", body)[1],))
        original = store.read_receipt(db, "text", "admin", "P")
    completion = GenerationCompletionService(service, Mock(), Mock())
    authenticate = lambda *_args, **_kwargs: {"id": "admin", "role": "admin"}
    for module in (completion_api, results_api, external_api):
        monkeypatch.setattr(module, "require_identity", authenticate)
    monkeypatch.setattr(completion_api, "get_generation_completion_service", lambda: completion)
    monkeypatch.setattr(results_api, "text_task_service", service)
    for module in (completion_api, results_api):
        monkeypatch.setattr(module, "require_chat_text_policy", lambda *_args, **_kwargs: None)
    app = FastAPI()
    app.middleware("http")(external_api.external_image_boundary)
    app.include_router(results_api.create_router())
    app.include_router(completion_api.create_router("text"))
    client = TestClient(app)
    stored = client.get("/api/task-results/text/P")
    assert stored.status_code == 200, stored.text
    assert stored.json()["receipt"]["parent_message_id"] == "A"
    assert reads == [] and sends == []
    missing = client.get("/api/chat-requests/P/completion?action=retry")
    assert missing.status_code == 404
    assert missing.json() == {"detail": {"code": "TASK_ATTEMPT_NOT_FOUND"}}
    assert reads == [] and sends == []
    created = client.post("/api/chat-requests/P/completion", json={"action": "retry"})
    assert created.status_code == 200, created.text
    selected = created.json()
    assert selected["protocol"] == "task-attempt-v1" and selected["original_id"] == "P"
    assert selected["created"] and not selected["existing"]
    assert set(selected) == {"protocol", "kind", "original_id", "attempt_id", "status",
                             "result_ready", "existing", "created"}
    child_id = selected["attempt_id"]
    child_receipt = client.get("/api/task-results/text/" + child_id)
    assert child_receipt.status_code == 200, child_receipt.text
    child_fields = child_receipt.json()["receipt"]
    assert child_fields["retry_unsent_request_id"] == "P"
    assert child_fields["parent_message_id"] == "C"
    assert child_fields["product_work"] == {"protocol": "product-work-v1", **body["product_work"]}
    for key in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"):
        assert child_fields[key] == original[key]
    adopted = client.get("/api/chat-requests/P/completion?action=retry")
    assert adopted.status_code == 200, adopted.text
    assert adopted.json()["attempt_id"] == child_id and adopted.json()["existing"]
    assert len(reads) == 1 and sends == []
    context = admission.claim_next()
    assert context and context.request_id == child_id
    admission.execute(context)
    result = client.get("/api/task-results/text/" + child_id)
    assert result.status_code == 200, result.text
    assert result.json()["result_ready"] and result.json()["result"]["content"] == "category result"
    assert len(sends) == 1 and sends[0]["parent_message_id"] == "C"
    assert sends[0]["messages"] == body["messages"]
    repeated = client.post("/api/chat-requests/P/completion", json={"action": "retry"})
    assert repeated.status_code == 200, repeated.text
    assert repeated.json()["attempt_id"] == child_id and repeated.json()["result_ready"]
    assert repeated.json()["existing"] and not repeated.json()["created"] and len(sends) == 1
    with store.connect() as db:
        assert store.read_receipt(db, "text", "admin", "P") == original


@pytest.mark.parametrize("failure,expected", [
    ("deadline", "CHAT_BOUND_RETRY_READ_UNAVAILABLE"),
    ("connection", "CHAT_BOUND_RETRY_READ_UNAVAILABLE"),
    ("curl", "CHAT_BOUND_RETRY_READ_UNAVAILABLE"),
    (429, "CHAT_BOUND_RETRY_READ_UNAVAILABLE"),
    (502, "CHAT_BOUND_RETRY_READ_UNAVAILABLE"),
    (403, "CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"),
    (404, "CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"),
    ("malformed", "CHAT_BOUND_RETRY_CURSOR_UNAVAILABLE"),
])
def test_retry_cursor_read_failure_is_not_a_structural_refusal(chain, monkeypatch, failure, expected):
    import services.conversation_binding_service as binding
    from services.account_request_pacing import AccountRequestDeadlineExceeded
    from curl_cffi.requests.exceptions import RequestException
    from utils.helper import UpstreamHTTPError

    service, _, store, original, _, _, _, sends, _ = chain
    errors = {"deadline": AccountRequestDeadlineExceeded("fixture read wait"),
              "connection": ConnectionError("fixture connection"),
              "curl": RequestException("fixture transport"),
              "malformed": ValueError("fixture invalid response")}
    exc = UpstreamHTTPError("fixture GET", failure, {}) if isinstance(failure, int) else errors[failure]
    logged = []
    monkeypatch.setattr(binding.logger, "warning", logged.append)
    def fail_read(*_args, **_kwargs):
        raise exc
    monkeypatch.setattr(binding.OpenAIBackendAPI, "_get_conversation", fail_read)
    with pytest.raises(ConversationBindingError) as error:
        service.retry_bound_attempt("owner", "P")
    assert error.value.code == expected
    assert len(logged) == 1
    diagnostic = logged[0]
    assert diagnostic["phase"] == "cursor_read" and diagnostic["retry_step"] == "conversation_read"
    assert diagnostic["request_ref"] == hashlib.sha256(b"owner:P").hexdigest()[:24]
    assert diagnostic["elapsed_secs"] >= 0
    assert diagnostic.get("http_status") == (failure if isinstance(failure, int) else None)
    assert "fixture" not in json.dumps(diagnostic) and "isolated-token" not in json.dumps(diagnostic)
    assert sends == [] and read(service, "P") == original
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3


@pytest.mark.parametrize("phase", ["token", "lock"])
def test_retry_cursor_pre_read_deadline_keeps_temporary_failure(chain, monkeypatch, phase):
    import services.conversation_binding_service as binding
    from services.account_request_pacing import AccountRequestDeadlineExceeded

    service, _, store, original, _, _, reads, sends, _ = chain
    logged = []
    monkeypatch.setattr(binding.logger, "warning", logged.append)
    def deadline(*_args, **_kwargs):
        raise AccountRequestDeadlineExceeded("fixture pre-read deadline")
    if phase == "token":
        monkeypatch.setattr(binding.account_service, "get_bound_text_access_token", deadline)
    else:
        monkeypatch.setattr(binding, "bounded_lock", deadline)
    with pytest.raises(ConversationBindingError) as error:
        service.retry_bound_attempt("owner", "P")
    assert error.value.code == "CHAT_BOUND_RETRY_READ_UNAVAILABLE"
    assert len(logged) == 1
    assert logged[0]["retry_step"] == ("token" if phase == "token" else "conversation_lock")
    assert logged[0]["error_type"] == "AccountRequestDeadlineExceeded"
    assert reads == [] and sends == [] and read(service, "P") == original
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 3
