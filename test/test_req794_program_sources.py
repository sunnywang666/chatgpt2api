import base64
import hashlib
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
