"""Fetch the plate model at start, when it is not already on disk.

No model weights are in this repository (see ATTRIBUTION.md). A copy built straight from the repository therefore has
no models/plates.onnx, and this step fetches it before the service starts:

  VELUM_PLATES_URL     an https address the file can be downloaded from (for example a signed address of a private
                       storage object). Kept private by whoever runs the service; never logged.
  VELUM_PLATES_SHA256  the SHA-256 the file must have. Required with the address: a file that does not match is
                       deleted and the service does not start.

A file already at BLUR_MODELS/plates.onnx (a volume, or an image built with the model inside) is used as it is, and is
checked against VELUM_PLATES_SHA256 when that is set. With no file and no address this exits with a plain message, so
the service never starts without a model. Standard library only.
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request

MAX_BYTES = 400 * 1024 * 1024
CHUNK = 1024 * 1024


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def ensure(models: str, url: str, want: str, opener=urllib.request.urlopen) -> str:
    """Make sure models/plates.onnx is there and right. Returns one plain line; raises SystemExit with one otherwise."""
    want = want.strip().lower()
    path = os.path.join(models, "plates.onnx")
    if os.path.isfile(path):
        if want and sha256_of(path) != want:
            raise SystemExit("velum: models/plates.onnx is on disk but does not match VELUM_PLATES_SHA256.")
        return "velum: plate model already on disk."
    if not url:
        raise SystemExit("velum: no plate model. Put plates.onnx in the models folder, or set VELUM_PLATES_URL and VELUM_PLATES_SHA256.")
    if not url.lower().startswith("https://"):
        raise SystemExit("velum: VELUM_PLATES_URL must be an https address.")
    if len(want) != 64:
        raise SystemExit("velum: VELUM_PLATES_SHA256 is required with VELUM_PLATES_URL.")
    os.makedirs(models, exist_ok=True)
    part = path + ".part"
    h = hashlib.sha256()
    size = 0
    try:
        with opener(url, timeout=120) as res, open(part, "wb") as out:
            for block in iter(lambda: res.read(CHUNK), b""):
                size += len(block)
                if size > MAX_BYTES:
                    raise SystemExit("velum: the plate model download is larger than expected; stopped.")
                h.update(block)
                out.write(block)
        if h.hexdigest() != want:
            raise SystemExit("velum: the downloaded plate model does not match VELUM_PLATES_SHA256; not used.")
        os.replace(part, path)
    except SystemExit:
        raise
    except Exception as err:  # the address is never printed: it may carry a signature
        raise SystemExit(f"velum: the plate model could not be downloaded ({type(err).__name__}).")
    finally:
        if os.path.exists(part):
            os.remove(part)
    return f"velum: plate model downloaded and checked ({size // (1024 * 1024)} MB)."


if __name__ == "__main__":
    print(ensure(os.environ.get("BLUR_MODELS", "models"), os.environ.get("VELUM_PLATES_URL", "").strip(), os.environ.get("VELUM_PLATES_SHA256", "")), file=sys.stderr)
