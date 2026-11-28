"""The HTTP service. One job: a photo in, the same photo back with number plates blurred.

Plates only by default. Faces are blurred as well only when BLUR_FACES is exactly "true", and only then is the face
model loaded: with it off the service starts and runs with no models/faces.onnx on disk (see the README, Status).

POST /blur   body: the image bytes (JPEG, PNG or WebP). Header: Authorization: Bearer <BLUR_TOKEN>.
             200: a JPEG with no metadata. Headers: X-Blur-Plates, X-Blur-Faces (always present; 0 in plates-only
             mode), X-Blur-Dropped (boxes too large to trust), X-Blur-Mode ("plates" or "plates+faces") and
             X-Velum-Source (where this service's source code is; AGPL section 13).
             Any failure is a non-200 answer and NO image: the caller must then hold the photo for a person to look at.
GET  /health 200 once the models in use are loaded: {"ok", "mode", "source"}.
GET  /source the same address, as a redirect, for anyone who uses the service over a network.

Nothing is stored, logged or sent anywhere: the photo lives in memory for the length of the request.
"""
from __future__ import annotations

import hmac
import io
import os

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse

from .detect import Detector, blur, open_upright, usable

MODELS = os.environ.get("BLUR_MODELS", "models")
TOKEN = os.environ.get("BLUR_TOKEN", "")
MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 60_000_000
FACES_ON = os.environ.get("BLUR_FACES", "") == "true"
MODE = "plates+faces" if FACES_ON else "plates"
# Where the source of THIS running service is. A changed copy must point at its own source (AGPL section 13).
SOURCE = os.environ.get("VELUM_SOURCE_URL", "").strip() or "https://github.com/johnnyrokkit/Movendo-Velum"

app = FastAPI(title="movendo-velum", docs_url=None, redoc_url=None, openapi_url=None)
plates = Detector(os.path.join(MODELS, "plates.onnx"), {0: "plate"}, float(os.environ.get("BLUR_PLATE_THRESHOLD", "0.4")))
faces = Detector(os.path.join(MODELS, "faces.onnx"), {0: "face"}, float(os.environ.get("BLUR_FACE_THRESHOLD", "0.5"))) if FACES_ON else None


@app.get("/health")
def health() -> dict:
    return {"ok": True, "mode": MODE, "source": SOURCE}


@app.get("/source")
def source() -> RedirectResponse:
    return RedirectResponse(SOURCE, status_code=302)


@app.post("/blur")
async def blur_photo(request: Request) -> Response:
    given = request.headers.get("authorization", "")
    if not TOKEN or not hmac.compare_digest(given, f"Bearer {TOKEN}"):
        raise HTTPException(status_code=401, detail="unauthorized")
    data = await request.body()
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="too_large")
    try:
        image = open_upright(data)
    except Exception:
        raise HTTPException(status_code=422, detail="not_a_photo")
    if image.width * image.height > MAX_PIXELS:
        raise HTTPException(status_code=413, detail="too_many_pixels")
    found = plates.run(image) + (faces.run(image) if faces else [])
    keep = [b for b in found if usable(b, image.width, image.height)]
    out = io.BytesIO()
    blur(image, keep).save(out, format="JPEG", quality=90)  # a fresh encode: no EXIF, no location data
    return Response(
        content=out.getvalue(),
        media_type="image/jpeg",
        headers={
            "X-Blur-Plates": str(sum(1 for b in keep if b.kind == "plate")),
            "X-Blur-Faces": str(sum(1 for b in keep if b.kind == "face")),
            "X-Blur-Dropped": str(len(found) - len(keep)),
            "X-Blur-Mode": MODE,
            "X-Velum-Source": SOURCE,
            "Cache-Control": "no-store",
        },
    )
