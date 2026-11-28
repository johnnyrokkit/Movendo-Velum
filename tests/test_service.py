"""Run with: BLUR_TOKEN=test python -m pytest tests (needs the two ONNX files in models/ and httpx)."""
import io
import os

os.environ.setdefault("BLUR_TOKEN", "test")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from velum.app import app  # noqa: E402
from velum.detect import Box, blur, nms, usable  # noqa: E402

client = TestClient(app)
AUTH = {"Authorization": "Bearer test"}


def jpeg(size=(640, 480), colour=(120, 130, 140)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, format="JPEG")
    return out.getvalue()


def test_no_token_is_refused_and_returns_no_image():
    r = client.post("/blur", content=jpeg())
    assert r.status_code == 401 and not r.headers.get("content-type", "").startswith("image/")


def test_not_a_photo_is_a_failure_never_a_pass():
    r = client.post("/blur", content=b"not an image", headers=AUTH)
    assert r.status_code == 422


def test_a_plain_photo_comes_back_as_a_jpeg_with_no_metadata():
    r = client.post("/blur", content=jpeg(), headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-blur-plates"] == "0" and r.headers["x-blur-faces"] == "0"
    assert not Image.open(io.BytesIO(r.content)).getexif()


def test_a_box_too_large_to_trust_is_dropped_not_blurred():
    assert not usable(Box("face", 0.9, 0, 0, 600, 400), 640, 480)
    assert usable(Box("plate", 0.9, 10, 10, 110, 40), 640, 480)


def test_blur_changes_only_the_box_and_overlaps_are_merged():
    image = Image.effect_noise((200, 200), 80).convert("RGB")
    out = blur(image, [Box("plate", 0.9, 50, 50, 100, 80)])
    assert out.getpixel((5, 5)) == image.getpixel((5, 5))
    assert out.crop((55, 55, 95, 75)).tobytes() != image.crop((55, 55, 95, 75)).tobytes()
    assert len(nms([Box("plate", 0.9, 0, 0, 10, 10), Box("plate", 0.8, 1, 1, 10, 10)])) == 1
