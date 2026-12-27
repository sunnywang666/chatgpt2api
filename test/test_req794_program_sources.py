import base64
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest

from services import listing_program


def test_continuation_decodes_only_referenced_sources_and_reuses_them():
    blobs = [b"first image", b"second image", b"unused image"]
    images = [dict(sourceImageRef=f"image-{i}", url=f"url-{i}",
                   sha256=hashlib.sha256(blob).hexdigest(),
                   data="data:image/png;base64," + base64.b64encode(blob).decode())
              for i, blob in enumerate(blobs)]
    listing_program._sources(images)  # creation validates every image
    with patch.object(listing_program, "_picture", wraps=listing_program._picture) as decode:
        sources = listing_program._sources(images, lazy=True)
        step = {"images": [{k: images[1][k] for k in ("sourceImageRef", "url", "sha256")}]}
        assert listing_program._attachments(step, sources) == [("image-1", "image/png", blobs[1])]
        assert listing_program._attachments(step, sources) == [("image-1", "image/png", blobs[1])]
        assert decode.call_count == 1
        assert sources[("image-0", "url-0")][1] is None


def test_continuation_rejects_a_referenced_image_with_wrong_digest():
    image = dict(sourceImageRef="one", url="url", sha256="0" * 64,
                 data="data:image/png;base64," + base64.b64encode(b"image").decode())
    sources = listing_program._sources([image], lazy=True)
    with pytest.raises(listing_program.WorkLifecycleError, match="LISTING_INPUT_IMAGE_MISMATCH"):
        listing_program._attachments({"images": [{k: image[k] for k in ("sourceImageRef", "url", "sha256")}]}, sources)


@pytest.mark.parametrize("operation", ["verify", "restore"])
def test_offline_listing_receipt_needs_no_queue_or_account_store(operation):
    # A recovery disk may have just the exported receipt and stdlib tools.
    image = "data:image/png;base64,YWJj"
    original = {"media": [{"data": image}], "product_ref": "产品-9", "program_id": "plan"}
    digest = hashlib.sha256(json.dumps(original, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    assert listing_program._digest(original) == digest
    body = {"client_request_id": "step", "product_work": {"product_ref": "产品-9"},
            "messages": [{"content": [{"type": "image_url", "image_url": {"url": image}}]}]}
    unavailable = {"services." + name: None for name in
                   ("listing_program", "task_store", "product_work", "account_service", "work_lifecycle")}
    with patch.dict(sys.modules, unavailable):
        scope = runpy.run_path(str(Path(__file__).resolve().parents[1] / "services" / "receipt_inputs.py"))
        if operation == "verify":
            assert scope["listing_pictures"](original, "plan", digest) == ("产品-9", [image])
            with pytest.raises(ValueError):
                scope["listing_pictures"](original, "plan", "0" * 64)
            return
        request_hash = scope["text_request_hash"](body)
        envelope = scope["pack_answered_pictures"](original, ("plan", "disk", digest), body, "text", request_hash)
        assert envelope[0] == "listing_step" and image not in json.dumps(envelope)
        restore = scope["restore_listing_step"]
        assert restore(envelope[1], lambda _: original, scope["unpack_input"], len(image)) == body
        with pytest.raises(ValueError):
            restore(envelope[1], lambda _: original, scope["unpack_input"], len(image) - 1)
        with pytest.raises(ValueError):
            restore(envelope[1], lambda _: dict(original, product_ref="other"), scope["unpack_input"], len(image))


def test_packed_inputs_keep_the_existing_on_disk_format():
    from services import receipt_inputs as codec, task_store

    value = {"images": [(bytearray(b"abc"), "name", "image/png")], "flag": True, "key": None}
    saved = ["dict", [["images", ["list", [["tuple", [["bytes", "YWJj"], ["scalar", "name"],
                                                      ["scalar", "image/png"]]]]]],
                      ["flag", ["scalar", True]], ["key", ["scalar", None]]]]
    assert codec.pack_input(value) == task_store._pack(value) == saved
    assert codec.unpack_input(saved) == task_store._unpack(saved) == value
    for invalid in (["bytes", "invalid base64!"], ["scalar", {}], ["unknown", ""]):
        with pytest.raises(ValueError):
            codec.unpack_input(invalid)
