"""Faces of known people: SCRFD finds, ArcFace compares. Off unless FACE_RECOGNITION=true."""

from __future__ import annotations

import numpy as np

from ring_detector.config import Settings
from ring_detector.vision import face_utils as fu
from ring_detector.vision.frames import Image
from ring_detector.vision.onnx import open_model

MIN_FACE = 40  # pixels, the shorter side of the face
DETECTOR_MODEL = "scrfd_10g_bnkps.onnx"
RECOGNIZER_MODEL = "arcface_w600k_r50.onnx"
FACE_FOUND = 0.5  # SCRFD's score for a face


class FaceReader:
    def __init__(self, settings: Settings) -> None:
        self._detector = open_model(settings, DETECTOR_MODEL)
        self._recognizer = open_model(settings, RECOGNIZER_MODEL)
        self._outputs = [o.name for o in self._detector.get_outputs()]

    def embed(self, person: Image) -> np.ndarray | None:
        """The unit face vector of the largest face in a person crop, or None."""
        blob, scale = fu.preprocess_scrfd(person, fu.INPUT_SIZE)
        raw = self._detector.run(None, {fu.SCRFD_INPUT_NAME: blob})
        boxes, _, landmarks = fu.decode_scrfd_outputs(
            dict(zip(self._outputs, raw, strict=True)), scale, det_thresh=FACE_FOUND
        )
        if not len(boxes):
            return None
        sizes = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        best = int(sizes.argmax())
        if sizes[best] < MIN_FACE:
            return None
        aligned = fu.align_faces_batch(person, landmarks[best : best + 1])
        return fu.run_arcface(self._recognizer, aligned).reshape(-1)
