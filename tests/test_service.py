"""Run with: BLUR_TOKEN=test python -m pytest tests (needs models/plates.onnx and httpx).

The default mode is plates only: models/faces.onnx is not needed and is never opened. BLUR_FACES=true runs the same
tests with faces on, and then needs that file too.
"""
import io
import os

os.environ.setdefault("BLUR_TOKEN", "test")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from velum import app as service  # noqa: E402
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


def test_plates_only_is_the_default_and_loads_no_face_model():
    if os.environ.get("BLUR_FACES") == "true":
        assert service.MODE == "plates+faces" and service.faces is not None
        return
    assert service.MODE == "plates" and service.faces is None
    r = client.post("/blur", content=jpeg(), headers=AUTH)
    assert r.headers["x-blur-mode"] == "plates" and r.headers["x-blur-faces"] == "0"


def test_every_answer_says_where_the_source_is():
    r = client.post("/blur", content=jpeg(), headers=AUTH)
    assert r.headers["x-velum-source"].startswith("https://")
    health = client.get("/health").json()
    assert health["source"] == r.headers["x-velum-source"] and health["mode"] == service.MODE
    assert client.get("/source", follow_redirects=False).headers["location"] == health["source"]
