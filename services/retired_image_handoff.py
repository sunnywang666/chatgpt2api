"""Narrow proofs for an image waiting on an explicitly archived account.

These predicates do not allocate a successor or authorize a send.  Callers
must additionally verify account withdrawal and the current ProductWork under
the receipt writer and account authority locks.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import uuid
from contextlib import ExitStack

PROTOCOL = "image-retired-account-v1"
FIELD = "_retired_image_handoff"
ROOT_FIELD = "_retired_image_reservation"


def prepared_body(body, original, attempt_id):
    """Derive the only permitted replacement without altering prompt/media."""
    result = copy.deepcopy(body)
    payload = result["payload"]
    for field in ("provider_binding_id", "provider_account_identity", "client_conversation_id",
                  "conversation_id", "parent_message_id", "_requested_account_ref", "_requested_account_identity"):
        payload.pop(field, None)
    client_digest = hashlib.sha256((original["id"] + "\0" + attempt_id).encode()).hexdigest()
    payload["client_conversation_id"] = "retired-image:" + client_digest
    payload[FIELD] = {"protocol": PROTOCOL, "original_id": original["id"],
                      "attempt_id": attempt_id, "request_hash": original["request_hash"]}
    return result

_REQUIREMENTS = frozenset({
    "preserve the complete input product identity and observed features without invention",
    "Render title exactly as the title field, in Russian, fully legible, and as the sole large main-image heading. Do not omit it, translate it, abbreviate it, replace it, or add other headline text.",
    "sale_spec is the sole quantity and composition target",
    "Arrange all included items so each can be counted. Do not use a partial sample, cropped or hidden items, or a quantity badge in place of showing the complete contents.",
    "product is fully visible and not oversized",
    "large centered designed title in the upper 10-24 percent of the frame",
    "render sale_spec.item_count as a separate designed sticker near the product, not joined to the title",
    "when facts explicitly contain set_count, render it as a separate designed sticker near the product, not joined to the title",
    "use a theme-adaptive softly blurred background",
    "add smaller theme-adaptive foreground and midground accents for depth; use clearly non-product decorations that cannot be mistaken for additional included items",
    "add smaller theme-adaptive foreground and midground accent elements for depth; they support rather than compete with the product",
    "Leave generous clear background in the bottom-left corner for the brand watermark added after generation. Keep products, text, brand marks, badges, measurement lines, icons, and decorative accents out of that corner. Do not draw a logo, placeholder, border, or safe-zone label there.",
    "render a dimension only when facts explicitly provide full_product_height; then use one top-to-bottom measurement line and no label plate",
    "never infer a product-height measurement from package dimensions",
    "Before returning the image, check the visible count of every component and the total against sale_spec, and check that the quantity badge agrees. Correct any mismatch in the image.",
    "Before returning, visually check that the shown product is the supplied product, the complete customer-delivery quantity/composition is correct, and the title is exact and fully readable.",
    "Return one finished 1152x1536 main image.",
    "Return one finished portrait main image at an exact 3:4 aspect ratio. 1152x1536 is the intended design canvas; retain the generator's native 3:4 canvas rather than cropping or stretching it.",
})
_SALE_INSTRUCTIONS = frozenset({
    "Depict the complete contents of one purchased unit: exactly sale_spec.item_count items in total, with every component in sale_spec.composition shown in its specified count and identity. Use the references for appearance, not to re-decide what is included or how many items are sold. Do not omit, add, substitute, or merge components.",
    "Render exactly sale_spec.quantity, sale_spec.unit, sale_spec.item_count, and sale_spec.composition for one customer delivery. Do not re-evaluate the quantity from the attached references.",
    "Render exactly the confirmed sale_spec.sale_count for one customer delivery. Do not re-evaluate the quantity from the attached references.",
})
_REQUIRED = frozenset({
    "preserve the complete input product identity and observed features without invention",
    "Render title exactly as the title field, in Russian, fully legible, and as the sole large main-image heading. Do not omit it, translate it, abbreviate it, replace it, or add other headline text.",
    "product is fully visible and not oversized",
    "large centered designed title in the upper 10-24 percent of the frame",
    "use a theme-adaptive softly blurred background",
    "render a dimension only when facts explicitly provide full_product_height; then use one top-to-bottom measurement line and no label plate",
    "never infer a product-height measurement from package dimensions",
    "Before returning, visually check that the shown product is the supplied product, the complete customer-delivery quantity/composition is correct, and the title is exact and fully readable.",
})
_OUTPUT_REQUIREMENTS = frozenset({
    "Return one finished 1152x1536 main image.",
    "Return one finished portrait main image at an exact 3:4 aspect ratio. 1152x1536 is the intended design canvas; retain the generator's native 3:4 canvas rather than cropping or stretching it.",
})
_COUNT_REQUIREMENTS = frozenset({
    "render sale_spec.item_count as a separate designed sticker near the product, not joined to the title",
    "when facts explicitly contain set_count, render it as a separate designed sticker near the product, not joined to the title",
})
_ACCENT_REQUIREMENTS = frozenset({
    "add smaller theme-adaptive foreground and midground accents for depth; use clearly non-product decorations that cannot be mistaken for additional included items",
    "add smaller theme-adaptive foreground and midground accent elements for depth; they support rather than compete with the product",
})


def _visual_facts(facts):
    """Allow the Workbench rendering-facts envelope, never free instructions."""
    if not isinstance(facts, dict):
        return False
    if "source_variants" in facts:
        if (set(facts) - {"product_family", "source_variants"}
                or not isinstance(facts["source_variants"], list) or not facts["source_variants"]
                or not all(isinstance(item, dict) and "product_family" not in item and "source_variants" not in item
                           and _visual_facts(item)
                           for item in facts["source_variants"])):
            return False
    elif set(facts) - {"product_family", "operator_confirmed", "set_count", "full_product_height", "source_attributes"}:
        return False
    if "product_family" in facts and (not isinstance(facts["product_family"], str) or not facts["product_family"].strip()):
        return False
    if "operator_confirmed" in facts:
        item = facts["operator_confirmed"]
        if (not isinstance(item, dict) or set(item) != {"material"}
                or not isinstance(item["material"], str) or not item["material"].strip()):
            return False
    for key in ("set_count", "full_product_height"):
        if key in facts and (facts[key] is None or isinstance(facts[key], (dict, list, bool))):
            return False
    if "source_attributes" in facts:
        items = facts["source_attributes"]
        if not isinstance(items, list):
            return False
        for item in items:
            if (not isinstance(item, dict) or set(item) - {"name", "value", "unit"}
                    or not isinstance(item.get("name"), str) or not item["name"].strip()
                    or "value" not in item or isinstance(item["value"], (dict, bool))
                    or item["value"] is None or ("unit" in item and not isinstance(item["unit"], str))):
                return False
            values = item["value"] if isinstance(item["value"], list) else [item["value"]]
            if not values or any(not isinstance(value, (str, int, float)) or isinstance(value, bool) for value in values):
                return False
    return True


def independent_main_image(body):
    """Accept only the frozen, self-contained Workbench main-image brief."""
    if not isinstance(body, dict) or body.get("mode") != "edit":
        return False
    payload = body.get("payload")
    if not isinstance(payload, dict):
        return False
    if (set(payload) - {"prompt", "images", "mask", "model", "n", "size", "quality", "response_format",
            "base_url", "provider_binding_id", "provider_account_identity", "client_conversation_id",
            "conversation_id", "parent_message_id", "retain_conversation", "upstream_model",
            "_product_work", "_requested_account_ref"}
            # The internal image route freezes its own result URL using the
            # Host header. Accept only the exact Compose service origin, with
            # or without its default port, never an arbitrary caller URL.
            or payload.get("base_url") not in (None, "", "http://content-account-pool", "http://content-account-pool:80")
            or payload.get("retain_conversation") is not True
            or not isinstance(payload.get("response_format", "url"), str)
            or payload.get("response_format", "url") not in {"url", "b64_json"}):
        return False
    images = payload.get("images")
    if (not isinstance(images, list) or not images
            or any(not isinstance(item, tuple) or len(item) != 3
                   or not isinstance(item[0], bytes) or not item[0] for item in images)
            or type(payload.get("n", 1)) is not int or payload.get("n", 1) != 1
            or any(payload.get(k) for k in ("mask", "image_thread_id", "edit_source_task_id", "edit_source_index"))):
        return False
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def invalid_constant(_value):
        raise ValueError("non-finite JSON number")
    try:
        prompt = json.loads(payload.get("prompt"), object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except (TypeError, ValueError, RecursionError):
        return False
    if (not isinstance(prompt, dict) or set(prompt) - {"task", "title", "facts", "requirements",
            "sale_spec", "sale_spec_instruction"}
            or prompt.get("task") != "ecommerce_main_image"
            or not isinstance(prompt.get("title"), str) or not prompt["title"].strip()
            or not _visual_facts(prompt.get("facts"))
            or not isinstance(prompt.get("requirements"), list) or not prompt["requirements"]
            or any(not isinstance(s, str) or not s.strip() for s in prompt["requirements"])
            or ("sale_spec" in prompt) != ("sale_spec_instruction" in prompt)):
        return False
    if "sale_spec" in prompt and (not isinstance(prompt["sale_spec"], dict)
            or not isinstance(prompt["sale_spec_instruction"], str)
            or prompt["sale_spec_instruction"] not in _SALE_INSTRUCTIONS):
        return False
    # A correction or new, unreviewed instruction might depend on a prior
    # conversation. Unknown variants remain queued for explicit review.
    requirements = prompt["requirements"]
    if (any(s not in _REQUIREMENTS for s in requirements)
            or len(requirements) != len(set(requirements))
            or not _REQUIRED.issubset(requirements)
            or len(set(requirements) & _OUTPUT_REQUIREMENTS) != 1
            or len(set(requirements) & _COUNT_REQUIREMENTS) != 1
            or len(set(requirements) & _ACCENT_REQUIREMENTS) != 1):
        return False
    return True


def _review_image_chain_end(store, db, parent, image):
    """Locate the last physical member; only proved quota tails may be skipped."""
    from services.image_quota_successor import _preserved_refusal, unsent_attempt
    state = (image or {}).get("_completion") or {}
    history = state.get("quota_history")
    if not history:
        return image.get("id") if image else None
    try:
        ids = [item["attempt_id"] for item in history] + [state["replacement_id"]]
        winner = state["selected_id"]
        members = parent["members"]
        expected = [{"kind": "image", "owner": parent["owner"], "request_id": rid,
                     "step_ref": image["_product_work"]["step_ref"]} for rid in ids]
        first = members.index(expected[0])
        if (ids[0] != image["id"] or len(ids) != len(set(ids)) or winner not in ids
                or members[first:first + len(ids)] != expected):
            return None
        for i in range(ids.index(winner) + 1, len(ids)):
            row = store.read_receipt(db, "image", parent["owner"], ids[i])
            if not row:
                return None
            if i < len(history):
                if not _preserved_refusal(row, history[i], for_result=True):
                    return None
            elif not (unsent_attempt(row) and row.get("error_code") == "COMPLETION_ORIGINAL_RECOVERED"):
                # The selected older image may have arrived after the last
                # child actually sent and definitively exhausted its quota.
                # Only the exact saved refusal may retire that sent child.
                if (row.get("upstream_submission_started") is not True
                        or not _preserved_refusal(row, state["retired_refusal"], for_result=True)):
                    return None
        return ids[-1]
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None


def _legacy_review_handoff_preserves_image(store, db, parent, image_id):
    """Recognize only a committed same-step withdrawal after this image."""
    from services.product_work import _cancelled_unsent_step
    from services.text_account_handoff import FIELD as TEXT_FIELD, QUEUED_MODE, order_link, review_handoff
    if parent.get("_listing_program"):
        return False
    active, members, retired = parent.get("active_session"), parent.get("members"), parent.get("retired_sessions")
    if not isinstance(active, dict) or not isinstance(members, list) or not isinstance(retired, list):
        return False
    image = store.read_receipt(db, "image", parent["owner"], image_id)
    quota_state = (image or {}).get("_completion") or {}
    winner_id = quota_state.get("selected_id") if quota_state.get("quota_history") else image_id
    if not isinstance(winner_id, str) or not winner_id:
        return False
    end_id = _review_image_chain_end(store, db, parent, image)
    if not isinstance(end_id, str) or not end_id:
        return False
    indices = [i for i, m in enumerate(members) if isinstance(m, dict) and m.get("kind") == "image" and m.get("request_id") == end_id]
    if len(indices) != 1 or indices[0] + 2 >= len(members):
        return False
    old_member, new_member = members[indices[0] + 1:indices[0] + 3]
    if (not isinstance(old_member, dict) or not isinstance(new_member, dict)
            or old_member.get("kind") != "text" or new_member != {**old_member, "request_id": active.get("request_id")}
            or old_member.get("owner") != parent.get("owner")):
        return False
    image = store.read_receipt(db, "image", parent["owner"], winner_id)
    old = store.read_receipt(db, "text", parent["owner"], old_member.get("request_id"))
    child = store.read_receipt(db, "text", parent["owner"], new_member.get("request_id"))
    marker = (child or {}).get(TEXT_FIELD)
    return bool(image and old and child and review_handoff(old) and not old.get("_listing_program")
        and type(image.get("_sequence")) is int and type(old.get("_sequence")) is int
        and type(child.get("_sequence")) is int and image["_sequence"] < old["_sequence"] < child["_sequence"]
        and _cancelled_unsent_step(store, db, parent, old_member, old)
        and isinstance(marker, dict) and marker.get("mode") == QUEUED_MODE
        and marker.get("image_task_ids") == [winner_id] and order_link(old, child)
        and marker.get("expected_product_work_version") == parent.get("version", 1)
        and db.execute("SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._supersedes_request_id')=?",
                       (parent["owner"], old["request_id"])).fetchall() == [(child["request_id"],)]
        and active.get("product_version") == parent.get("version", 1)
        and all(active.get(k) == child.get(k) for k in ("client_conversation_id", "provider_binding_id", "provider_account_identity"))
        and all(old.get(k) == image.get(k) for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id", "parent_message_id"))
        and sum(isinstance(r, dict) and r.get("request_id") == old["request_id"]
                and r.get("client_conversation_id") == image.get("client_conversation_id")
                and r.get("archive_status") in {"pending", "confirmed"} for r in retired) == 1)


def _review_handoff_preserves_image(store, db, parent, image_id):
    """Accept only the registered unsent review successor of this saved image."""
    from services.product_work import (_cancelled_unsent_step, _cancel_unsent_eligible, _CANCELLED_UNSENT_STEP,
                                       _input_matches_cancelled_member, _metadata)
    from services.text_account_handoff import FIELD, QUEUED_MODE, order_link
    from services.listing_program import _PROGRAM, _program_members
    from services.text_task_service import TextTaskService
    if not parent.get("_listing_program"):
        return _legacy_review_handoff_preserves_image(store, db, parent, image_id)
    active = parent.get("active_session")
    state = store.runtime(db, _PROGRAM + parent["key"])
    turns = state.get("turns") if isinstance(state, dict) else None
    if (not isinstance(active, dict) or not isinstance(turns, list) or len(turns) < 2
            or any(not isinstance(turn, dict) for turn in turns)
            or state.get("id") != parent.get("_listing_program") or state.get("owner") != parent.get("owner")
            or parent.get("members") != _program_members(state)):
        return False
    indices = [i for i, turn in enumerate(turns) if turn.get("retired_image_id") == image_id]
    if len(indices) != 1 or indices[0] + 1 >= len(turns):
        return False
    image_turn, review_turn = turns[indices[0]:indices[0] + 2]
    ids = review_turn.get("quota_ids")
    if (image_turn.get("kind") != "image" or review_turn.get("kind") != "text"
            or not isinstance(ids, list) or len(ids) < 2 or ids[0] != review_turn.get("rid")
            or len(set(ids)) != len(ids) or active.get("request_id") != ids[-1]):
        return False
    image = store.read_receipt(db, "image", parent["owner"], image_id)
    proof_image_id = image_id
    if image and image_turn.get("quota_ids"):
        quota_ids = image_turn["quota_ids"]
        selected = (image.get("_completion") or {}).get("selected_id")
        if (not isinstance(quota_ids, list) or not quota_ids or quota_ids[0] != image_id
                or selected not in quota_ids or image_turn.get("winner_id") != selected):
            return False
        proof_image_id = selected
        image = store.read_receipt(db, "image", parent["owner"], selected)
    old = store.read_receipt(db, "text", parent["owner"], ids[0])
    member = {"kind": "text", "owner": parent["owner"], "request_id": ids[0], "step_ref": review_turn.get("step_ref")}
    retired = parent.get("retired_sessions")
    if (not image or not old or image.get("_listing_program") != state.get("id")
            or old.get("_listing_program") != state.get("id")
            or active.get("product_version") != parent.get("version", 1)
            or not _cancelled_unsent_step(store, db, parent, member, old)
            or not isinstance(retired, list) or sum(isinstance(row, dict) and row.get("request_id") == ids[0]
                and row.get("client_conversation_id") == image.get("client_conversation_id")
                and row.get("archive_status") in {"pending", "confirmed"} for row in retired) != 1
            or any(old.get(k) != image.get(k) for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id", "conversation_id"))
            or old.get("parent_message_id") != image.get("parent_message_id")):
        return False
    try:
        from services.listing_program import _digest
        previous = old
        for index, request_id in enumerate(ids[1:], 1):
            child = store.read_receipt(db, "text", parent["owner"], request_id)
            marker = (child or {}).get(FIELD)
            if (not child or child.get("_listing_program") != state.get("id")
                    or not isinstance(marker, dict) or marker.get("mode") != QUEUED_MODE
                    or marker.get("original_request_id") != ids[index - 1] or marker.get("child_request_id") != request_id
                    or not isinstance(marker.get("image_task_ids"), list) or marker["image_task_ids"].count(proof_image_id) != 1
                    or marker.get("expected_product_work_version") != parent.get("version", 1)
                    or db.execute("SELECT id FROM requests WHERE owner=? AND json_extract(receipt,'$._supersedes_request_id')=?",
                                  (parent["owner"], ids[index - 1])).fetchall() != [(request_id,)]
                    or not order_link(previous, child)):
                return False
            if index < len(ids) - 1:
                # The ordinary cancellation validator would recurse through
                # the complete program. Check its exact frozen local evidence
                # here; the actual handoff validates the full source again.
                proof = child.get(_CANCELLED_UNSENT_STEP)
                if (not isinstance(proof, dict) or set(proof) != {"parent_key", "parent_version", "request_hash", "cancelled_at"}
                        or type(proof.get("cancelled_at")) not in (int, float) or not math.isfinite(proof["cancelled_at"])):
                    return False
                digest = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (parent["owner"], request_id)).fetchone()
                body = store.load_input(child["_input_ref"])
                restored = dict(child)
                restored.pop(_CANCELLED_UNSENT_STEP, None)
                restored.pop("error_code", None)
                restored["status"] = "queued"
                child_member = {**member, "request_id": request_id}
                if (child.get("status") != "cancelled" or child.get("error_code") != "PRODUCT_WORK_STEP_CANCELLED"
                        or child.get("upstream_outcome") != "not_sent" or child.get("upstream_unfinished") is not False
                        or child.get("conversation_id") or child.get("parent_message_id")
                        or sum(isinstance(row, dict) and row.get("request_id") == request_id
                               and row.get("client_conversation_id") == child.get("client_conversation_id")
                               and row.get("archive_status") == "cursor_unavailable" for row in retired) != 1
                        or child.get("_product_work") != _metadata(parent, review_turn.get("step_ref"))
                        or proof.get("parent_key") != parent["key"] or proof.get("parent_version") != parent.get("version", 1)
                        or not digest or proof.get("request_hash") != digest[0]
                        or TextTaskService._submission_identity(parent["owner"], body) != (request_id, digest[0])
                        or not _input_matches_cancelled_member(store, parent["owner"], child_member, child, digest[0], body=body)
                        or not _cancel_unsent_eligible(restored, program_handoff=True)):
                    return False
            previous = child
        if any(active.get(k) != previous.get(k) for k in ("client_conversation_id", "provider_binding_id", "provider_account_identity")):
            return False
        descriptor = store.load_input(review_turn["descriptor"])
        return descriptor.get("stage") == "image_review" and _digest(descriptor) == review_turn["descriptor_digest"]
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def queued_source(store, db, owner, original, now, *, attempt_id=None, switched=False, read_only=False, quota_chain=False):
    """Read and validate a queued original and its same-chat saved context.

    This proof alone never grants withdrawal, registers an attempt, or sends.
    The caller must verify archived_exit with the account lock held through the
    writer commit, and must repeat all proofs before the irreversible send.
    """
    from services.image_task_service import _request_hash
    from services.product_work import (_key, _metadata, _saved_current_session_result,
                                       admission_control, current_product_session)
    from services.first_turn_allocation import refused_claim_history
    from services.task_store import _has_send_evidence
    from services.text_account_handoff import _context
    from services.conversation_binding_service import ConversationBindingError

    if not isinstance(original, dict):
        return None
    rid, metadata = original.get("id"), original.get("_product_work")
    refused = bool(isinstance(rid, str) and original.get("_executing") is False
                   and original.get("upstream_submission_started") is False
                   and refused_claim_history(owner, rid, original))
    if (not isinstance(rid, str) or not rid or not isinstance(metadata, dict)
            or original.get("owner_id") != owner or original.get("_source") != "internal:listing"
            or original.get("status") != "queued" or original.get("binding_status") != "bound"
            or original.get("_submission_started") is not False or original.get("_turn_reserved") is not False
            or original.get("_executing") not in (None, False)
            or original.get("upstream_submission_started") not in (None, False)
            or original.get("upstream_unfinished") not in (None, False)
            or original.get("_claim_id") is not None or original.get("_claim_until") not in (None, 0)
            or original.get("_requested_account_identity") not in (None, original.get("provider_account_identity"))
            or original.get("error_code") == "CONVERSATION_OUTCOME_UNKNOWN"
            or any(original.get(k) for k in ("_send_hold", "_recovery_paused", "_recovery_suppressed",
                "_completion", "_completion_of", "recovery_claim_id", "_recovery_claim_id",
                "recovery_lease_until", "_recovery_claim_until", "result_file_ids", "result_sediment_ids",
                "_pending_image_result_ids", "_pending_image_output", "_first_qualified_image_assets_observed_at"))
            or ((original.get("request_message_id") or original.get("_request_message_id")) and not refused)
            or original.get("data") not in (None, [])
            or not isinstance(original.get("_execution_timeline"), list)
            or not (len(original["_execution_timeline"]) == 1
                    and isinstance(original["_execution_timeline"][0], dict)
                    and original["_execution_timeline"][0].get("stage") == "accepted"
                    or refused)
            or _has_send_evidence(original, image_preparation=True)
            or not all(isinstance(original.get(k), str) and original[k] for k in (
                "_input_ref", "request_hash", "provider_binding_id", "provider_account_identity",
                "client_conversation_id", "conversation_id", "parent_message_id"))):
        return None
    try:
        key = _key("internal:listing", owner, metadata["product_ref"])
        parent = store.runtime(db, key)
        if (not isinstance(parent, dict) or original.get("_product_work_key") != key
                or parent.get("key") != key or parent.get("owner") != owner
                or parent.get("source") != "internal:listing"
                or parent.get("product_ref") != metadata["product_ref"]
                or metadata != _metadata(parent, metadata["step_ref"])
                or (not switched and (parent.get("state") not in {"queued", "active"}
                    or parent.get("results_saved") or parent.get("outcome") or parent.get("cleanup_pending")))
                or (switched and (parent.get("state") not in {"active", "closing", "completed"}
                    or parent.get("outcome") not in (None, "completed")))
                or (not read_only and admission_control(parent)["state"] != "active")
                or (not switched and not current_product_session(parent, original))):
            return None
        if switched:
            active = parent.get("active_session")
            retired = parent.get("retired_sessions")
            quota_active = False
            if quota_chain and isinstance(active, dict) and attempt_id:
                first = store.read_receipt(db, "image", owner, attempt_id)
                completion = (first or {}).get("_completion") or {}
                history = completion.get("quota_history")
                quota_active = bool(isinstance(history, list) and history and all(isinstance(x, dict) for x in history)
                    and history[0].get("attempt_id") == attempt_id and completion.get("quota_failover") is True
                    and active.get("request_id") in {x.get("attempt_id") for x in history} | {completion.get("replacement_id")})
            if (not attempt_id or not isinstance(active, dict)
                    or active.get("request_id") != attempt_id and not quota_active
                       and not _review_handoff_preserves_image(store, db, parent, attempt_id)
                    or not isinstance(retired, list) or sum(isinstance(row, dict)
                        and row.get("request_id") == rid and row.get("archive_status") == "confirmed"
                        and row.get("client_conversation_id") == original.get("client_conversation_id")
                        for row in retired) != 1):
                return None
        member = {"kind": "image", "owner": owner, "request_id": rid, "step_ref": metadata["step_ref"]}
        members = parent.get("members")
        if not isinstance(members, list) or not members or members.count(member) != 1:
            return None
        if attempt_id is None:
            if members[-1] != member:
                return None
            history_members = members[:-1]
        else:
            child_member = {**member, "request_id": attempt_id}
            index = members.index(member)
            if (index + 1 >= len(members) or members[index + 1] != child_member
                    or members.count(child_member) != 1
                    or not switched and index + 2 != len(members)
                    or not quota_chain and any(isinstance(m, dict) and m.get("step_ref") == member["step_ref"]
                                               for m in members[index + 2:])):
                return None
            history_members = members[:index]
        body = store.load_input(original["_input_ref"])
        payload = body["payload"]
        if (body["mode"] != original.get("mode")
                or not independent_main_image(body)
                or str(body["identity"]["id"]) != owner or payload.get("_product_work") != metadata
                or body["identity"].get("role") != "admin"
                or body["identity"].get("_trusted_source") != "internal:listing"
                or _request_hash(body["mode"], payload) != original["request_hash"]
                or any(payload.get(k) != original[k] for k in ("provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id", "parent_message_id"))):
            return None
        refs, text_rows, last, seen, last_sequence = [], [], None, set(), 0
        for previous_member in history_members:
            if (not isinstance(previous_member, dict) or previous_member.get("owner") != owner
                    or previous_member.get("kind") not in {"text", "image"}):
                return None
            ref = (previous_member["kind"], previous_member.get("request_id"))
            if ref in seen or not ref[1]:
                return None
            seen.add(ref)
            prior = store.read_receipt(db, previous_member["kind"], owner, previous_member.get("request_id"))
            if (not prior or prior.get("_product_work_key") != key
                    or type(prior.get("_sequence")) is not int or prior["_sequence"] <= last_sequence
                    or type(original.get("_sequence")) is not int or prior["_sequence"] >= original["_sequence"]):
                return None
            last_sequence = prior["_sequence"]
            if previous_member["kind"] == "image":
                if (not last or not preceding_unsent_image(store, parent, previous_member, prior, member, original, now)):
                    return None
                continue
            if (not _saved_current_session_result(prior) or prior.get("_recovery_paused")
                    or (prior.get("_product_work") or {}).get("step_ref") != previous_member.get("step_ref")
                    or any(prior.get(k) != original[k] for k in ("provider_binding_id", "provider_account_identity",
                        "client_conversation_id", "conversation_id"))):
                return None
            row = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?",
                             (owner, previous_member["request_id"])).fetchone()
            if not row:
                return None
            refs.append({"request_id": previous_member["request_id"], "input_hash": row[0],
                         "result_sha256": hashlib.sha256(prior["content"].encode()).hexdigest()})
            text_rows.append(prior)
            last = prior
        if not last or len(refs) > 64 or last.get("parent_message_id") != original["parent_message_id"]:
            return None
        history = []
        for start in range(0, len(refs), 8):
            _context(store, db, owner, parent, refs[start:start + 8])
        cursor = None
        for prior in text_rows:
            retained = store.load_input(prior["_input_ref"])
            if (not isinstance(retained.get("messages"), list) or not retained["messages"]
                    or (retained.get("parent_message_id") or None) != cursor):
                return None
            history.extend(retained["messages"])
            history.append({"role": "assistant", "content": prior["content"]})
            cursor = prior["parent_message_id"]
        return {"parent": parent, "member": member, "input": body, "history": history, "context_refs": refs}
    except (ConversationBindingError, AttributeError, KeyError, TypeError, ValueError, OSError):
        return None


def legacy_review_context(store, db, owner, old, parent, now, *, child_id=None):
    """Rebuild one frozen legacy review after its one proved retired image."""
    from services.product_work import (_metadata, _cancel_unsent_eligible, _cancelled_unsent_step,
                                       admission_control)
    from services.task_store import _send_hold_eligible
    from services.text_task_service import TextTaskService
    from services.text_account_handoff import review_handoff
    try:
        members = parent.get("members")
        metadata = old.get("_product_work")
        if (parent.get("_listing_program") or old.get("_listing_program") or not review_handoff(old)
                or old.get("_source") != "internal:listing"
                or old.get("_product_work_key") != parent.get("key") or parent.get("owner") != owner
                or parent.get("source") != "internal:listing" or not isinstance(metadata, dict)
                or metadata != _metadata(parent, metadata.get("step_ref"))
                or (not child_id and (parent.get("state") not in {"queued", "active"}
                    or parent.get("results_saved") or parent.get("outcome") or parent.get("cleanup_pending")))
                or (child_id and parent.get("state") not in {"active", "closing", "completed"})
                or admission_control(parent)["state"] != "active" or not isinstance(members, list)):
            return None
        member = {"kind": "text", "owner": owner, "request_id": old["request_id"], "step_ref": metadata["step_ref"]}
        if members.count(member) != 1:
            return None
        index = members.index(member)
        if index < 2 or (not child_id and index != len(members) - 1):
            return None
        image_member = members[index - 1]
        if image_member.get("kind") != "image" or image_member.get("owner") != owner:
            return None
        image = store.read_receipt(db, "image", owner, image_member.get("request_id"))
        quota_root_id = (image or {}).get("_completion_of")
        quota_root = store.read_receipt(db, "image", owner, quota_root_id) if isinstance(quota_root_id, str) else None
        if quota_root:
            from services.image_quota_successor import quota_result
            quota = quota_result(store, db, quota_root, image)
            if not quota or _review_image_chain_end(store, db, parent, quota_root) != image.get("id"):
                return None
            image = quota[1]
        retired_child = quota_root or image
        marker = (retired_child or {}).get(FIELD)
        root = store.read_receipt(db, "image", owner, marker.get("original_id")) if isinstance(marker, dict) else None
        if (not image or not root or not quota_root and members[index - 2] != {**image_member, "request_id": root.get("id")}
                or root.get("id") not in resolved_originals(store, db, parent, retired_child, now)
                or type(image.get("_sequence")) is not int or type(old.get("_sequence")) is not int
                or old["_sequence"] <= image["_sequence"]
                or any(old.get(k) != image.get(k) for k in ("provider_binding_id", "provider_account_identity",
                    "client_conversation_id", "conversation_id", "parent_message_id"))):
            return None
        if child_id:
            if (index + 1 >= len(members) or members[index + 1] != {**member, "request_id": child_id}
                    or not _cancelled_unsent_step(store, db, parent, member, old)):
                return None
        elif (old.get("status") != "queued" or not _send_hold_eligible(old)
              or not _cancel_unsent_eligible(old)):
            return None
        saved = db.execute("SELECT request_hash FROM requests WHERE owner=? AND id=?", (owner, old["request_id"])).fetchone()
        body = store.load_input(old["_input_ref"])
        if (not saved or not TextTaskService._bound_workbench_retained_input(owner, old["request_id"], saved[0], old, body)
                or body.get("product_work") != metadata or body.get("model") != old.get("model")
                or body.get("parent_message_id") != image.get("parent_message_id")
                or not isinstance(body.get("messages"), list) or not body["messages"]):
            return None
        source = queued_source(store, db, owner, root, now, attempt_id=retired_child["id"], switched=True,
                               read_only=bool(child_id), quota_chain=bool(quota_root))
        refs = (source or {}).get("context_refs")
        origins = [i for i, m in enumerate(members) if isinstance(m, dict) and m.get("kind") == "image" and m.get("request_id") == root["id"]]
        if len(origins) != 1:
            return None
        prior = members[:origins[0]]
        texts = [m for m in prior if isinstance(m, dict) and m.get("kind") == "text"]
        if (not source or not isinstance(refs, list) or not 1 <= len(refs) <= 8 or not texts
                or not str(texts[-1].get("step_ref", "")).startswith("direct-listing.content.copy:")):
            return None
        copy = store.read_receipt(db, "text", owner, refs[-1]["request_id"])
        copy_input = store.load_input(copy["_input_ref"])
        if not isinstance(copy_input.get("messages"), list) or not copy_input["messages"]:
            return None
        return {"messages": copy_input["messages"] + [{"role": "assistant", "content": copy["content"]}] + body["messages"], "context_refs": refs[-1:],
                "image_task_ids": [image["id"]], "thinking_effort": body.get("thinking_effort")}
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return None


def reserve(store, owner, request_id, now):
    """Freeze one original and reserve one child under the writer lock.

    Reservation is deliberately separate from registration so a restart can
    recover the same child ID.  Callers must not expose this until claim and
    send fencing is installed.
    """
    from services.account_exit import archived_exit

    with ExitStack() as authority, store.transaction() as db:
        original = store.read_receipt(db, "image", owner, request_id)
        proof = queued_source(store, db, owner, original, now)
        if not proof or not archived_exit(store, db, original, commit=authority, queued_owner=owner):
            return None
        existing = original.get(ROOT_FIELD)
        if existing:
            return existing if (isinstance(existing, dict) and existing.get("protocol") == PROTOCOL
                and existing.get("original_id") == request_id
                and existing.get("request_hash") == original["request_hash"]
                and isinstance(existing.get("attempt_id"), str) and existing["attempt_id"]
                and isinstance(existing.get("prepared_input"), str) and existing["prepared_input"]) else None
        # The normal startup/sender retirement may not yet have cleared an
        # expired preparation reservation on an earlier failed image. Use the
        # same strict proof in this transaction; keep its original receipt,
        # identity, claim and send facts, clearing only that retired turn.
        from services.task_store import retire_unsent_image_failure
        for member in proof["parent"]["members"][:-1]:
            if member.get("kind") != "image":
                continue
            prior = store.read_receipt(db, "image", owner, member["request_id"])
            if prior.get("_turn_reserved") is True:
                if not retire_unsent_image_failure(prior, now):
                    return None
                store.write_receipt(db, "image", owner, member["request_id"], prior)
        attempt_id = "retired-image-" + uuid.uuid4().hex
        body = prepared_body(proof["input"], original, attempt_id)
        payload = body["payload"]
        state = {**payload[FIELD], "prepared_input": store.save_input(body)}
        original[ROOT_FIELD] = state
        store.write_receipt(db, "image", owner, request_id, original)
        return state


def attach(store, db, owner, task, payload, authority, now):
    """Accept only the reserved exact child, while holding account authority."""
    from services.account_exit import archived_exit
    marker = payload.get(FIELD)
    if not isinstance(marker, dict) or set(marker) != {"protocol", "original_id", "attempt_id", "request_hash"}:
        raise ValueError("RETIRED_IMAGE_PROOF_INVALID")
    original = store.read_receipt(db, "image", owner, marker.get("original_id"))
    state = (original or {}).get(ROOT_FIELD)
    if (not isinstance(state, dict) or marker != {k: state.get(k) for k in marker}
            or marker.get("protocol") != PROTOCOL or marker.get("attempt_id") != task.get("id")
            or state.get("registered") is not None
            or task.get("owner_id") != owner or task.get("_source") != "internal:listing"
            or marker.get("request_hash") != (original or {}).get("request_hash")
            or not queued_source(store, db, owner, original, now)
            or not archived_exit(store, db, original, commit=authority, queued_owner=owner)):
        raise ValueError("RETIRED_IMAGE_PROOF_INVALID")
    try:
        prepared = store.load_input(state["prepared_input"])
        if (prepared != prepared_body(store.load_input(original["_input_ref"]), original, task["id"])
                or prepared["payload"] != payload or prepared["mode"] != task.get("mode")
                or str(prepared["identity"]["id"]) != owner):
            raise ValueError("RETIRED_IMAGE_PROOF_INVALID")
    except (KeyError, TypeError, OSError):
        raise ValueError("RETIRED_IMAGE_PROOF_INVALID") from None
    task[FIELD] = copy.deepcopy(marker)
    state["registered"] = True
    store.write_receipt(db, "image", owner, original["id"], original)
    return original


def registration_successor(original, child):
    marker = (child or {}).get(FIELD)
    state = (original or {}).get(ROOT_FIELD)
    return bool(isinstance(marker, dict) and isinstance(state, dict)
        and state.get("registered") is True
        and marker == {k: state.get(k) for k in ("protocol", "original_id", "attempt_id", "request_hash")}
        and marker.get("protocol") == PROTOCOL and marker.get("original_id") == original.get("id")
        and marker.get("attempt_id") == child.get("id") and marker.get("request_hash") == original.get("request_hash")
        and all(child.get(k) == original.get(k) for k in ("owner_id", "_source", "_product_work_key", "_product_work")))


def _child_identity(original, child, prepared):
    payload = prepared.get("payload") if isinstance(prepared, dict) else None
    if not isinstance(payload, dict) or not registration_successor(original, child):
        return False
    binding, identity = child.get("provider_binding_id"), child.get("provider_account_identity")
    if (child.get("client_conversation_id") != payload.get("client_conversation_id")
            or not child.get("client_conversation_id")
            or child["client_conversation_id"] == original.get("client_conversation_id")
            or bool(binding) != bool(identity)
            or binding and binding == original.get("provider_binding_id")
            or identity and identity == original.get("provider_account_identity")
            or any(child.get(k) for k in ("_requested_account_ref", "_requested_account_identity"))
            or any(child.get(k) != original.get(k) for k in ("mode", "model", "upstream_model", "size", "quality"))):
        return False
    return True


def switch_ready(store, db, parent, child, now, *, quota_chain=False, read_only=False):
    from services.image_task_service import _request_hash
    from services.product_work import _claims
    marker = child.get(FIELD) if isinstance(child, dict) else None
    original = store.read_receipt(db, "image", parent.get("owner"), marker.get("original_id")) if isinstance(marker, dict) else None
    switched = parent.get("_retired_image_pending") is None
    if (not registration_successor(original, child)
            or not switched and parent.get("_retired_image_pending") != child.get("id")
            or not queued_source(store, db, parent["owner"], original, now, attempt_id=child["id"], switched=switched,
                                 quota_chain=quota_chain, read_only=read_only)):
        return False
    original_index = next((i for i, m in enumerate(parent["members"])
                           if m.get("kind") == "image" and m.get("request_id") == original["id"]), None)
    if original_index is None:
        return False
    for member in parent["members"][:original_index]:
        row = store.read_receipt(db, member["kind"], parent["owner"], member["request_id"])
        if not row or _claims(row):
            return False
    try:
        prepared = store.load_input(original[ROOT_FIELD]["prepared_input"])
        actual = store.load_input(child["_input_ref"])
        return bool(_child_identity(original, child, prepared)
                    and actual == prepared == prepared_body(store.load_input(original["_input_ref"]), original, child["id"])
                    and child.get("request_hash") == _request_hash(actual["mode"], actual["payload"]))
    except (KeyError, TypeError, ValueError, OSError):
        return False


def resolved_originals(store, db, parent, child, now):
    """Resolve only the saved child's exact never-sent image predecessors."""
    from services.account_exit import covered_by_archive
    from services.image_quota_successor import saved_quota_result
    from services.image_result import saved_images_available
    from services.image_storage_service import image_storage_service

    marker = child.get(FIELD) if isinstance(child, dict) else None
    original = store.read_receipt(db, "image", parent.get("owner"), marker.get("original_id")) if isinstance(marker, dict) else None
    if not original or not covered_by_archive(store, db, original, queued_owner=parent["owner"]):
        return set()
    quota = (child.get("_completion") or {}).get("quota_history")
    if quota:
        from services.image_quota_successor import quota_result
        current_id = child["_completion"].get("replacement_id")
        current = store.read_receipt(db, "image", parent["owner"], current_id) if isinstance(current_id, str) else None
        result = quota_result(store, db, child, current)
        winner = result[1] if result else None
    else:
        winner = child if switch_ready(store, db, parent, child, now) else None
    if (not saved_quota_result(winner) or winner.get("upstream_submission_started") is not True
            or not saved_images_available(winner, exists=image_storage_service.has_local)):
        return set()
    members = parent["members"]
    index = next((i for i, member in enumerate(members)
                  if member.get("kind") == "image" and member.get("request_id") == original["id"]), None)
    if index is None:
        return set()
    return {original["id"], *(member["request_id"] for member in members[:index] if member.get("kind") == "image")}


def pending_original(store, db, parent, child, now):
    """A proved unsent root does not occupy a second depleted product slot."""
    from services.account_exit import covered_by_archive
    from services.product_work import _claims
    marker = child.get(FIELD) if isinstance(child, dict) else None
    original = store.read_receipt(db, "image", parent.get("owner"), marker.get("original_id")) if isinstance(marker, dict) else None
    if (not original or child.get("status") != "queued" or child.get("_submission_started") is not False
            or _claims(child) or child.get("upstream_unfinished") or child.get("upstream_outcome") == "unknown"
            or not covered_by_archive(store, db, original, queued_owner=parent["owner"])
            or not switch_ready(store, db, parent, child, now)):
        return None
    return original["id"]


def pending_quota_original(store, db, parent, child):
    """Release only a depleted unsent quota child of this proved image."""
    from services.account_exit import covered_by_archive
    from services.image_quota_successor import confirmed_history, unsent_attempt
    if (not isinstance(child, dict) or child.get("status") != "queued" or not unsent_attempt(child)
            or not child.get("_image_quota_failover")):
        return None
    root_id = child.get("_completion_of")
    root = store.read_receipt(db, "image", parent["owner"], root_id) if isinstance(root_id, str) else None
    marker = (root or {}).get(FIELD)
    original = store.read_receipt(db, "image", parent["owner"], marker.get("original_id")) if isinstance(marker, dict) else None
    if (not root or not original or not covered_by_archive(store, db, original, queued_owner=parent["owner"])
            or not confirmed_history(store, db, root, current=child)):
        return None
    return original["id"]


def read_projection(store, owner, observed):
    """Read the reserved child without registering, claiming or recovering it."""
    from services.account_exit import covered_by_archive
    from services.image_quota_successor import attempt_authority, saved_quota_result
    from services.image_result import saved_images_available
    from services.image_storage_service import image_storage_service
    from services.image_task_service import _request_hash
    from services.product_work import _metadata

    rid = observed.get("id") if isinstance(observed, dict) else None
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN DEFERRED")
        original = store.read_receipt(db, "image", owner, rid)
        state = (original or {}).get(ROOT_FIELD)
        if (not isinstance(state, dict) or not isinstance(original, dict)
                or any(original.get(k) != observed.get(k) for k in ("id", "owner_id", "request_hash",
                    "provider_binding_id", "provider_account_identity", "client_conversation_id",
                    "conversation_id", "parent_message_id"))
                or original.get("owner_id") != owner or original.get("_source") != "internal:listing"
                or original.get("status") != "queued" or original.get("_submission_started") is not False
                or original.get("upstream_submission_started") is True or original.get("_claim_id") is not None
                or state.get("protocol") != PROTOCOL or state.get("original_id") != rid
                or state.get("request_hash") != original.get("request_hash")
                or not isinstance(state.get("attempt_id"), str) or not state["attempt_id"]
                or not covered_by_archive(store, db, original, queued_owner=owner)):
            return None
        child = store.read_receipt(db, "image", owner, state["attempt_id"])
        parent = store.runtime(db, original.get("_product_work_key", ""))
        metadata = original.get("_product_work")
        if not isinstance(parent, dict) or not isinstance(metadata, dict):
            return None
        try:
            if child is None:
                if (state.get("registered") is not None
                        or not queued_source(store, db, owner, original, time.time(), read_only=True)):
                    return None
                body = store.load_input(original["_input_ref"])
                prepared = store.load_input(state["prepared_input"])
                if prepared != prepared_body(body, original, state["attempt_id"]):
                    return None
                return {"protocol": PROTOCOL, "original_id": rid, "attempt_id": state["attempt_id"],
                        "original_authority": attempt_authority(original),
                        "attempt_authority": {key: None for key in attempt_authority({})},
                        "product_work": {"protocol": "product-work-v1", **metadata},
                        "status": "not_started", "result_ready": False}
            if state.get("registered") is not True:
                return None
            members = parent["members"]
            root_member = {"kind": "image", "owner": owner, "request_id": rid, "step_ref": metadata["step_ref"]}
            child_member = {**root_member, "request_id": state["attempt_id"]}
            index = members.index(root_member)
            if (parent.get("owner") != owner or parent.get("key") != original.get("_product_work_key")
                    or parent.get("source") != "internal:listing" or metadata != _metadata(parent, metadata["step_ref"])
                    or members.count(root_member) != 1 or index + 1 >= len(members)
                    or members[index + 1] != child_member or members.count(child_member) != 1
                    or not registration_successor(original, child)):
                return None
            switched = parent.get("_retired_image_pending") is None
            quota_verified = False
            quota_state = child.get("_completion") or {}
            if quota_state.get("quota_history"):
                from services.image_quota_successor import confirmed_history
                quota_id = quota_state.get("replacement_id")
                quota_child = store.read_receipt(db, "image", owner, quota_id) if isinstance(quota_id, str) else None
                quota_verified = bool(confirmed_history(store, db, child, current=quota_child,
                    registering=quota_child is None and not quota_state.get("registered_id"), for_result=True,
                    read_only=bool(quota_child and quota_state.get("registered_id") == quota_id)))
                if not quota_verified:
                    return None
            if (not switched and parent.get("_retired_image_pending") != child["id"]
                    or not queued_source(store, db, owner, original, time.time(),
                                         attempt_id=child["id"], switched=switched, read_only=True,
                                         quota_chain=quota_verified)):
                return None
            body = store.load_input(original["_input_ref"])
            prepared = store.load_input(state["prepared_input"])
            actual = store.load_input(child["_input_ref"])
            if (not _child_identity(original, child, prepared) or not independent_main_image(body)
                    or _request_hash(body["mode"], body["payload"]) != original["request_hash"]
                    or actual != prepared or prepared != prepared_body(body, original, child["id"])
                    or _request_hash(actual["mode"], actual["payload"]) != child["request_hash"]):
                return None
        except (KeyError, ValueError, TypeError, OSError):
            return None
        status = {"success": "succeeded", "error": "failed"}.get(child.get("status"), child.get("status"))
        if child.get("upstream_outcome") == "unknown":
            status = "unknown"
        if status == "succeeded" and child.get("upstream_submission_started") is not True:
            status = "unknown"
        if status not in {"not_started", "queued", "running", "succeeded", "failed", "unknown"}:
            status = "unknown"
        authority = attempt_authority(child)
        if not all(authority.get(k) for k in ("provider_binding_id", "provider_account_identity", "client_conversation_id")):
            authority = {key: None for key in authority}
        ready = bool(status == "succeeded" and saved_quota_result(child)
                     and (not quota_state.get("quota_history") or quota_state.get("selected_id") == child["id"])
                     and saved_images_available(child, exists=image_storage_service.has_local))
        return {"protocol": PROTOCOL, "original_id": rid, "attempt_id": child["id"],
                "original_authority": attempt_authority(original), "attempt_authority": authority,
                "product_work": {"protocol": "product-work-v1", **metadata}, "status": status,
                "result_ready": ready}


def preceding_unsent_image(store, parent, previous_member, previous, member, original, now):
    """Prove a distinct earlier local image failure is not a physical turn.

    This does not infer anything from an expired lease alone: the normal
    pre-send retirement proof still has to pass on a private copy.  A prior
    retirement may already have cleared the turn reservation, so either
    explicit boolean reservation state is acceptable without mutating it.
    """
    from services.product_work import _same_frozen_image_attempt_input
    from services.task_store import retire_unsent_image_failure

    if (not isinstance(previous, dict) or not isinstance(original, dict)
            or not isinstance(previous_member, dict) or not isinstance(member, dict)
            or previous_member.get("kind") != "image" or member.get("kind") != "image"
            or not previous_member.get("step_ref") or not member.get("step_ref")
            or previous_member["step_ref"] == member["step_ref"]
            or not previous_member.get("request_id") or not member.get("request_id")
            or previous_member["request_id"] == member["request_id"]
            or previous.get("_turn_reserved") not in (True, False)
            or type(previous.get("_turn_reserved")) is not bool
            or type(previous.get("_sequence")) is not int
            or type(original.get("_sequence")) is not int
            or not 0 < previous["_sequence"] < original["_sequence"]
            or not previous.get("parent_message_id")
            or previous.get("parent_message_id") != original.get("parent_message_id")):
        return False
    probe = copy.deepcopy(previous)
    probe["_turn_reserved"] = True
    try:
        identities = [store.load_input(row["_input_ref"])["identity"] for row in (previous, original)]
        if any(not isinstance(identity, dict) or identity.get("role") != "admin"
               or identity.get("_trusted_source") != "internal:listing"
               for identity in identities):
            return False
        return bool(retire_unsent_image_failure(probe, now)
                    and _same_frozen_image_attempt_input(store, parent, previous_member,
                                                         previous, member, original))
    except (KeyError, TypeError, ValueError, OSError):
        return False
