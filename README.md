# Movendo Velum

Velum is Latin for a veil. Repository: `movendo-velum`.

A small service that blurs number plates and faces in a photograph of a car. A photo goes in; the same photo comes
back with plates and faces blurred and all metadata removed. It runs on CPU, stores nothing and calls nothing else.

It is published separately from the Movendo site because it is built on AGPL-licensed work (see Licence).

## Status: not for production yet

The detection works (see Results). The rights to two sets of model weights are **not settled**, so the weights are
not in this repository and the service must not be deployed for public use until they are:

| Part | Source | Stated licence | Open question |
|---|---|---|---|
| Plate model | [varungupta31/dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer), `best.pt` | Code MIT. **No licence stated for the weights.** Trained with Ultralytics YOLOv8 on Open Images V7. | The author's licence for the weights, and commercial use. |
| Face model | [akanametov/yolo-face](https://github.com/akanametov/yolo-face), `yolov8m-face.pt` | Repository GPL-3.0. Trained on WIDER FACE. | Whether WIDER FACE's terms allow a commercial product. |
| Training library | [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | None while this module stays AGPL and public. |

## Results

24 real car photographs, CPU only (4 cores), about 1.9 seconds a photo:

- Number plates on the main car: 16 of 16 caught. Nearly every background plate caught.
- Faces: most faces in a crowd caught, down to small ones; side-on and hidden faces are missed.
- Wrong blurs: small ones on 2 of 24 photos (a fog light, a show placard).

These were tidy, Commons-style photographs. It has not been measured on photos straight from a phone.
**It will miss some plates and faces.** A person should still look before a photo is published.

## Use

```
POST /blur      body: image bytes (JPEG, PNG or WebP)      Authorization: Bearer $BLUR_TOKEN
  200  image/jpeg, with X-Blur-Plates, X-Blur-Faces, X-Blur-Dropped
  401 / 413 / 422 / 5xx  no image
GET  /health
```

**Any answer other than 200 means the photo was not made safe.** The caller must hold it for a person, never
publish the original. A detection larger than 12% of the photo is treated as a mistake: it is not blurred and is
counted in `X-Blur-Dropped`.

Settings: `BLUR_TOKEN` (required; with none set every request is refused), `BLUR_PLATE_THRESHOLD` (0.4),
`BLUR_FACE_THRESHOLD` (0.5), `BLUR_MODELS` (folder holding `plates.onnx` and `faces.onnx`), `PORT`.

Run it on a private network, reachable only by the service that calls it.

## Models

The published weights are PyTorch pickles, a format that can run code when loaded. The service never loads one.
`scripts/convert.py` checks each file's SHA-256 against the recorded value, loads it once and writes ONNX to
`models/`. The service image installs only `requirements.txt` (onnxruntime, numpy, Pillow, FastAPI): about 200 MB,
plus about 270 MB of models.

```
pip install -r requirements-convert.txt
python scripts/convert.py path/to/best.pt path/to/yolov8m-face.pt
docker build -t movendo-velum .
```

## Tests

```
pip install -r requirements.txt pytest httpx
BLUR_TOKEN=test python -m pytest tests
```

## Credits

- Plate model: Varun Gupta, dashcam_anonymizer. Training images: Google Open Images V7.
- Face model: akanametov, yolo-face. Training images: WIDER FACE (Multimedia Laboratory, The Chinese University of Hong Kong).
- YOLOv8: Ultralytics.
- ONNX Runtime (MIT), NumPy (BSD), Pillow (MIT-CMU), FastAPI (MIT).

## Licence

GNU Affero General Public License v3.0 (see `LICENSE`). If you run a changed version of this service for others to
use over a network, the AGPL asks you to offer them your source.
