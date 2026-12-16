from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.image_tasks as image_api
from api.company_requests import allowed_route
from services.image_task_service import ImageTaskService, _request_hash
from services.image_thread import ImageThreadError


OWNER = {"id": "owner", "name": "test", "role": "admin", "_trusted_source": "internal:listing"}
TASK_ID = "original-image-2"
SOURCE = "internal:listing"


class ImageRetainedSummaryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.service = ImageTaskService(self.root / "images.json", admission=object())
        self.payload = {
            "prompt": "edit the source image", "images": [(b"source-image", "source.png", "image/png")],
            "mask": [(b"mask-image", "mask.png", "image/png")], "model": "gpt-image-2",
            "upstream_model": "gpt-5-6-instant", "size": "1152x1536", "quality": "high",
            "provider_binding_id": "binding", "provider_account_identity": "account",
            "client_conversation_id": "client", "conversation_id": "conversation",
            "parent_message_id": "original-parent", "retain_conversation": True,
            "_product_work": {"product_ref": "product", "step_ref": "image:2", "fairness": {"key": "value"}},
        }
        self.input_ref = self.service.store.save_input({
            "payload": self.payload, "identity": OWNER, "mode": "edit",
        })
        self.receipt = {
            "id": TASK_ID, "owner_id": OWNER["id"], "status": "success", "mode": "edit",
            "_source": SOURCE, "_product_work": self.payload["_product_work"],
            "_input_ref": self.input_ref, "request_hash": _request_hash("edit", self.payload),
            "provider_binding_id": "binding", "provider_account_identity": "account",
            "client_conversation_id": "client", "conversation_id": "conversation",
            "parent_message_id": "result-parent", "data": [{"b64_json": base64.b64encode(b"generated-image").decode()}],
            "created_at": "2026-12-09 00:00:00", "upstream_submission_started": True,
        }
        self.save_receipt()

    def save_receipt(self):
        with self.service.store.transaction() as db:
            self.service.store.write_receipt(db, "image", OWNER["id"], TASK_ID, self.receipt)

    def test_exact_digest_and_original_cursor_without_bytes_or_prompt(self):
        with mock.patch.object(self.service, "_run_task", side_effect=AssertionError("send")):
            summary = self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
        self.assertEqual(summary["protocol"], "image-retained-summary-v1")
        self.assertEqual(summary["request_hash"], _request_hash("edit", self.payload))
        self.assertEqual(summary["submitted_cursor"]["parent_message_id"], "original-parent")
        self.assertEqual(summary["source_image_sha256"], [hashlib.sha256(b"source-image").hexdigest()])
        self.assertEqual(summary["mask_sha256"], [hashlib.sha256(b"mask-image").hexdigest()])
        self.assertEqual(summary["original_media_sha256"], [hashlib.sha256(b"generated-image").hexdigest()])
        encoded = json.dumps(summary)
        for secret in ("edit the source image", "source-image", "mask-image", "generated-image", self.input_ref):
            self.assertNotIn(secret, encoded)

    def test_owner_source_hash_and_input_fail_closed(self):
        with self.assertRaises(ImageThreadError) as foreign:
            self.service.read_retained_summary({**OWNER, "id": "foreign"}, TASK_ID, source=SOURCE)
        self.assertEqual(foreign.exception.status, 404)
        with self.assertRaises(ImageThreadError):
            self.service.read_retained_summary(OWNER, TASK_ID, source="internal:content")
        for change in ({"request_hash": "wrong"}, {"_source": "other"}, {"owner_id": "foreign"},
                       {"_product_work": {"product_ref": "other", "step_ref": "image:2"}},
                       {"id": "other"}):
            with self.subTest(change=change):
                original = dict(self.receipt)
                self.receipt.update(change)
                self.save_receipt()
                with self.assertRaises(ImageThreadError):
                    self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
                self.receipt = original
                self.save_receipt()
        (self.service.store.input_dir / self.input_ref).unlink()
        with self.assertRaises(ImageThreadError) as missing:
            self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
        self.assertEqual(missing.exception.code, "IMAGE_RETAINED_INPUT_UNAVAILABLE")
        (self.service.store.input_dir / self.input_ref).write_text("{broken", encoding="utf-8")
        with self.assertRaises(ImageThreadError) as damaged:
            self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
        self.assertEqual(damaged.exception.code, "IMAGE_RETAINED_INPUT_UNAVAILABLE")

    def test_success_media_url_uses_local_file_only(self):
        file = self.root / "stored.png"
        file.write_bytes(b"local-image")
        self.receipt["data"] = [{"url": "https://example.test/images/stored.png"}]
        self.save_receipt()
        with (mock.patch("services.image_storage_service._local_image_path", return_value=file),
              mock.patch("services.image_storage_service.image_storage_service.get_bytes",
                         side_effect=AssertionError("remote or fallback read"))):
            summary = self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
        self.assertEqual(summary["original_media_sha256"], [hashlib.sha256(b"local-image").hexdigest()])
        file.unlink()
        with mock.patch("services.image_storage_service._local_image_path", return_value=file):
            with self.assertRaises(ImageThreadError) as unavailable:
                self.service.read_retained_summary(OWNER, TASK_ID, source=SOURCE)
        self.assertEqual(unavailable.exception.code, "IMAGE_RETAINED_RESULT_UNAVAILABLE")

    def test_default_hash_rejects_truncation_and_opt_in_reads_only_the_indexed_replica(self):
        from services.image_storage_service import image_storage_service
        file = self.root / "stored.png"
        file.write_bytes(b"partial")
        self.receipt["data"] = [{"url": "https://example.test/images/stored.png"}]
        self.save_receipt()
        original = b"full-saved-image"
        index = {"stored.png": {"size": len(original), "webdav": True}}
        app = FastAPI()
        with (mock.patch.object(image_api, "image_task_service", self.service),
              mock.patch.object(image_api, "require_identity", return_value=OWNER),
              mock.patch("services.image_storage_service._local_image_path", return_value=file),
              mock.patch.object(image_storage_service, "_current_index", return_value=index),
              mock.patch.object(image_storage_service, "settings", return_value={}),
              mock.patch("services.image_storage_service.WebDAVClient") as remote):
            app.include_router(image_api.create_router())
            client = TestClient(app)
            url = f"/api/image-tasks/{TASK_ID}/retained-summary"
            opt_in = url + "?verify_saved_replica=true"
            headers = {"x-workbench-consumer": "listing"}
            self.assertEqual(client.get(opt_in).status_code, 404)
            self.assertEqual(client.get(opt_in, headers={**headers, "x-workbench-image-client": "1"}).status_code, 404)
            local = client.get(url, headers=headers)
            self.assertEqual(local.status_code, 409)
            self.assertEqual(local.json()["detail"]["code"], "IMAGE_RETAINED_RESULT_UNAVAILABLE")
            remote.assert_not_called()
            remote.return_value.get.return_value = original
            for state in ("truncated", "remote-only"):
                if state == "remote-only":
                    file.unlink()
                read = client.get(opt_in, headers=headers)
                self.assertEqual(read.status_code, 200, read.text)
                self.assertEqual(read.json()["original_media_sha256"], [hashlib.sha256(original).hexdigest()])
                self.assertNotIn("example.test", read.text)
                remote.return_value.get.assert_called_with("stored.png")
            self.assertFalse(file.exists())
            # Historical indexes may have no length. Equal length is not
            # proof of identity either. Both GETs must be able to reach the
            # indexed original, without changing normal readers or the file.
            media_url = f"/api/image-tasks/{TASK_ID}/images/0"
            verified_headers = {**headers, "x-workbench-verify-saved-replica": "1"}
            for meta, wrong in [({"webdav": True}, b"bad"), ({"webdav": True, "size": len(original)}, b"X" * len(original))]:
                file.write_bytes(wrong)
                index["stored.png"] = meta
                remote.reset_mock()
                self.assertEqual(client.get(url, headers=headers).json()["original_media_sha256"],
                                 [hashlib.sha256(wrong).hexdigest()])
                self.assertEqual(client.get(media_url, headers=headers).content, wrong)
                remote.assert_not_called()
                self.assertEqual(client.get(opt_in, headers=headers).json()["original_media_sha256"],
                                 [hashlib.sha256(original).hexdigest()])
                self.assertEqual(client.get(media_url, headers=verified_headers).content, original)
                self.assertEqual(client.get(media_url, headers={"x-workbench-verify-saved-replica": "1"}).status_code, 404)
                self.assertEqual(remote.return_value.get.call_count, 2)
                self.assertEqual(file.read_bytes(), wrong)
            file.unlink()
            remote.return_value.get.return_value = b"incomplete"
            self.assertEqual(client.get(opt_in, headers=headers).status_code, 409)
            remote.reset_mock()
            index["stored.png"] = {"size": len(original), "webdav": False}
            self.assertEqual(client.get(opt_in, headers=headers).status_code, 409)
            index["stored.png"] = {"size": "invalid", "webdav": True}
            self.assertEqual(client.get(opt_in, headers=headers).status_code, 409)
            remote.assert_not_called()

    def test_http_only_trusted_listing_admin_not_company_or_public(self):
        self.assertFalse(allowed_route("GET", f"/api/image-tasks/{TASK_ID}/retained-summary"))
        app = FastAPI()
        with (mock.patch.object(image_api, "image_task_service", self.service),
              mock.patch.object(image_api, "require_identity", return_value=OWNER)):
            app.include_router(image_api.create_router())
            client = TestClient(app)
            url = f"/api/image-tasks/{TASK_ID}/retained-summary"
            good = client.get(url, headers={"x-workbench-consumer": "listing"})
            self.assertEqual(good.status_code, 200, good.text)
            self.assertEqual(good.json()["request_id"], TASK_ID)
            self.assertEqual(good.headers["Cache-Control"], "private, no-store")
            self.assertEqual(client.get(url).status_code, 404)
            self.assertEqual(client.get(url, headers={"x-workbench-consumer": "listing",
                                                      "x-workbench-image-client": "1"}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
