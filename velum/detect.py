"""Plate and face detection with ONNX models exported from YOLOv8, and the blur itself.

Runs on CPU with onnxruntime, numpy and Pillow only. No model file in the pickle (.pt) format is ever loaded here:
scripts/convert.py turns the published weights into ONNX once, and the service loads only those.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps

SIZE = 1280  # the square the models were exported at


@dataclass(frozen=True)
class Box:
    kind: str  # "plate" or "face"
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class Detector:
    """One exported YOLOv8 model. `classes` maps a class index to "plate" / "face"; other classes are ignored."""

    def __init__(self, path: str, classes: dict[int, str], threshold: float):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 0
        self.session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.classes = classes
        self.threshold = threshold

    def run(self, image: Image.Image) -> list[Box]:
        w, h = image.size
        scale = min(SIZE / w, SIZE / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
        left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
        canvas.paste(image.resize((nw, nh), Image.BILINEAR), (left, top))
        blob = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input: blob})[0][0]  # (4 + classes, N)
        boxes: list[Box] = []
        for index, kind in self.classes.items():
            scores = out[4 + index]
            keep = np.nonzero(scores >= self.threshold)[0]
            for i in keep:
                cx, cy, bw, bh = out[0:4, i]
                boxes.append(Box(kind, float(scores[i]), (cx - bw / 2 - left) / scale, (cy - bh / 2 - top) / scale, (cx + bw / 2 - left) / scale, (cy + bh / 2 - top) / scale))
        return nms(boxes)


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def nms(boxes: list[Box], limit: float = 0.45) -> list[Box]:
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda x: -x.score):
        if all(iou(b, k) <= limit for k in kept):
            kept.append(b)
    return kept


# A box bigger than this share of the photo is not a plate or a face in a car photograph: it is a mistake, and blurring
# it would spoil the photo. It is dropped and reported, never blurred.
MAX_SHARE = {"plate": 0.12, "face": 0.12}
PAD = 0.12  # each box is grown by this share of its size before blurring, so an edge of a plate is never left sharp


def usable(box: Box, width: int, height: int) -> bool:
    share = max(0.0, box.x2 - box.x1) * max(0.0, box.y2 - box.y1) / float(width * height)
    return 0 < share <= MAX_SHARE[box.kind]


def open_upright(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB")


def blur(image: Image.Image, boxes: list[Box]) -> Image.Image:
    out = image.copy()
    w, h = out.size
    for b in boxes:
        px, py = (b.x2 - b.x1) * PAD, (b.y2 - b.y1) * PAD
        x1, y1 = max(0, int(b.x1 - px)), max(0, int(b.y1 - py))
        x2, y2 = min(w, int(b.x2 + px) + 1), min(h, int(b.y2 + py) + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        region = out.crop((x1, y1, x2, y2))
        radius = max(6, int(max(x2 - x1, y2 - y1) / 4))
        out.paste(region.filter(ImageFilter.GaussianBlur(radius)), (x1, y1))
    return out
