"""YOLO26 (end-to-end head, no NMS step) on ONNX Runtime."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ring_detector.config import Settings
from ring_detector.vision.frames import Image
from ring_detector.vision.onnx import ModelMissing, open_model

MODEL = "yolo26s.onnx"
SIZE = 640
# The COCO classes that mean something outside a house. The rest (chairs, clocks) is noise here.
# https://docs.ultralytics.com/datasets/detect/coco/
LABELS = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    28: "suitcase",
    **dict.fromkeys(range(14, 24), "animal"),
}
VEHICLES = {"car", "truck", "bus"}
MIN_BOX = 8  # pixels a side; a smaller box is noise
SAME_BOX_IOU = 0.7  # overlap at which two boxes are one object


@dataclass
class Box:
    label: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int

    def crop(self, image: Image) -> Image:
        return image[self.y1 : self.y2, self.x1 : self.x2]


def iou(a: Box, b: Box) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    area = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1)
    return w * h / (area - w * h)


def drop_doubles(boxes: list[Box]) -> list[Box]:
    """The model sometimes boxes one object twice, for example as car and as truck."""
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        same = [k for k in kept if (k.label in VEHICLES) == (box.label in VEHICLES)]
        if all(iou(box, k) < SAME_BOX_IOU for k in same):
            kept.append(box)
    return kept


class Detector:
    def __init__(self, settings: Settings) -> None:
        self._session = open_model(settings, MODEL)
        # Exporters also write the raw (84, 8400) head; those numbers would pass for boxes.
        shape = self._session.get_outputs()[0].shape
        if len(shape) != 3 or shape[2] != 6:
            raise ModelMissing(f"{MODEL} has output {shape}; delete it and fetch it again")
        self._threshold = settings.detector_threshold

    def detect(self, image: Image) -> list[Box]:
        h, w = image.shape[:2]
        ratio = SIZE / max(h, w)
        nh, nw = round(h * ratio), round(w * ratio)
        top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(
            image, (nw, nh), interpolation=cv2.INTER_AREA
        )
        batch = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = np.asarray(self._session.run(None, {"images": batch})[0])[0]
        boxes = []
        for x1, y1, x2, y2, score, cls in rows[rows[:, 4] >= self._threshold]:
            label = LABELS.get(int(cls))
            xs = np.clip((np.array([x1, x2]) - left) / ratio, 0, w).astype(int)
            ys = np.clip((np.array([y1, y2]) - top) / ratio, 0, h).astype(int)
            if label and xs[1] - xs[0] >= MIN_BOX and ys[1] - ys[0] >= MIN_BOX:
                boxes.append(
                    Box(label, float(score), int(xs[0]), int(ys[0]), int(xs[1]), int(ys[1]))
                )
        return drop_doubles(boxes)
