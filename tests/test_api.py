import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from app.core.config import settings
from app.main import app, parse_allowed_origins
from app.services.recognition import LABELS


def _encode_multipart(field_name: str, filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----SignVisionTestBoundary7d9f"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


async def _call_asgi(method: str, path: str, body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent_body = False
    status_code = 500
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, response_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            response_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, response_headers, b"".join(chunks)


def request(method: str, path: str, body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    status, resp_headers, raw = asyncio.run(_call_asgi(method, path, body=body, headers=headers))
    payload = json.loads(raw.decode("utf-8")) if raw else None
    return status, resp_headers, payload


def _make_png_bytes(size: tuple[int, int] = (32, 32), mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color=128 if mode == "L" else (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


class BackendAPITests(unittest.TestCase):
    def test_root_endpoint(self):
        status, _, data = request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(data, {"message": "Welcome to SignVision AI API", "status": "running"})

    def test_health_endpoint(self):
        status, _, data = request("GET", "/api/v1/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["version"], settings.app_version)

    def test_list_classes(self):
        status, _, data = request("GET", "/api/v1/recognition/classes")
        self.assertEqual(status, 200)
        classes = data["classes"]
        self.assertEqual(len(classes), 24)
        self.assertEqual([c["id"] for c in classes], list(range(24)))
        labels = [c["label"] for c in classes]
        self.assertNotIn("J", labels)
        self.assertNotIn("Z", labels)
        self.assertEqual(labels, LABELS)

    def test_upload_valid_png(self):
        png = _make_png_bytes((48, 36))
        body, content_type = _encode_multipart("file", "hand.png", "image/png", png)
        status, _, data = request(
            "POST",
            "/api/v1/recognition/upload",
            body=body,
            headers=[(b"content-type", content_type.encode("utf-8"))],
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["filename"], "hand.png")
        self.assertEqual(data["width"], 48)
        self.assertEqual(data["height"], 36)

    def test_upload_rejects_invalid_content_type(self):
        body, content_type = _encode_multipart("file", "note.txt", "text/plain", b"hello")
        status, _, data = request(
            "POST",
            "/api/v1/recognition/upload",
            body=body,
            headers=[(b"content-type", content_type.encode("utf-8"))],
        )
        self.assertEqual(status, 400)
        self.assertIn("JPG, PNG, or WebP", data["detail"])

    def test_upload_rejects_empty_file(self):
        body, content_type = _encode_multipart("file", "empty.png", "image/png", b"")
        status, _, data = request(
            "POST",
            "/api/v1/recognition/upload",
            body=body,
            headers=[(b"content-type", content_type.encode("utf-8"))],
        )
        self.assertEqual(status, 400)
        self.assertIn("empty", data["detail"].lower())

    def test_upload_rejects_corrupted_image(self):
        body, content_type = _encode_multipart("file", "bad.png", "image/png", b"not-a-real-png")
        status, _, data = request(
            "POST",
            "/api/v1/recognition/upload",
            body=body,
            headers=[(b"content-type", content_type.encode("utf-8"))],
        )
        self.assertEqual(status, 400)
        self.assertIn("Invalid or corrupted", data["detail"])

    def test_upload_rejects_oversized_file(self):
        oversized = b"0" * (5 * 1024 * 1024 + 1)
        body, content_type = _encode_multipart("file", "big.png", "image/png", oversized)
        status, _, data = request(
            "POST",
            "/api/v1/recognition/upload",
            body=body,
            headers=[(b"content-type", content_type.encode("utf-8"))],
        )
        self.assertEqual(status, 413)
        self.assertIn("5 MB", data["detail"])

    def test_predict_missing_model_returns_503_with_model_path_hint(self):
        png = _make_png_bytes((28, 28), mode="L")
        body, content_type = _encode_multipart("file", "sign.png", "image/png", png)
        with patch.object(settings, "model_path", "/nonexistent/signvision_cnn.pt"):
            status, _, data = request(
                "POST",
                "/api/v1/recognition/predict",
                body=body,
                headers=[(b"content-type", content_type.encode("utf-8"))],
            )
        self.assertEqual(status, 503)
        self.assertIn("MODEL_PATH", data["detail"])
        self.assertNotIn("SIGNVISION_MODEL_PATH", data["detail"])

    def test_predict_with_valid_checkpoint(self):
        import torch
        from app.services.recognition import SignCNN

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_cnn.pt"
            model = SignCNN.create()
            torch.save(model.state_dict(), ckpt_path)

            png = _make_png_bytes((64, 64), mode="RGBA")
            body, content_type = _encode_multipart("file", "sign.png", "image/png", png)
            with patch.object(settings, "model_path", str(ckpt_path)):
                status, _, data = request(
                    "POST",
                    "/api/v1/recognition/predict",
                    body=body,
                    headers=[(b"content-type", content_type.encode("utf-8"))],
                )

        self.assertEqual(status, 200)
        self.assertTrue(data["success"])
        self.assertIn(data["label"], LABELS)
        self.assertEqual(data["label"], LABELS[data["class_id"]])
        self.assertGreaterEqual(data["confidence"], 0.0)
        self.assertLessEqual(data["confidence"], 1.0)

    def test_parse_allowed_origins_normalizes_and_deduplicates(self):
        origins = parse_allowed_origins("https://signvesion.vercel.app/, http://localhost:3000")
        self.assertEqual(
            origins,
            [
                "https://signvesion.vercel.app",
                "http://localhost:3000",
                "http://127.0.0.1:3000",
            ],
        )

    def test_cors_allows_localhost_origin(self):
        status, headers, _ = request(
            "GET",
            "/api/v1/health",
            headers=[(b"origin", b"http://localhost:3000")],
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("access-control-allow-origin"), "http://localhost:3000")


if __name__ == "__main__":
    unittest.main()
