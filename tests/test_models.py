"""The real models on a picture drawn here. Skipped when models/ is empty."""

from __future__ import annotations

import numpy as np
import pytest

from ring_detector.config import get_settings
from ring_detector.vision import clip, detector, faces
from ring_detector.vision import face_utils as fu
from ring_detector.vision.clip import ImageEncoder, TextEncoder, softmax_first

settings = get_settings()
NAMES = [
    detector.MODEL,
    clip.VISION_MODEL,
    clip.TEXT_MODEL,
    clip.TOKENIZER,
    "scrfd_10g_bnkps.onnx",
    "arcface_w600k_r50.onnx",
]
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not all((settings.models_dir / n).is_file() for n in NAMES), reason="models not downloaded"
    ),
]


def test_an_empty_picture_has_nothing_in_it() -> None:
    assert detector.Detector(settings).detect(np.full((720, 1280, 3), 90, np.uint8)) == []


def test_pictures_and_words_share_a_space() -> None:
    red, blue = np.zeros((2, 224, 224, 3), np.uint8)
    red[:], blue[:] = (0, 0, 220), (220, 0, 0)
    pictures = ImageEncoder(settings).encode([red, blue])
    words = TextEncoder(settings).encode(["a plain red picture", "a plain blue picture"])
    assert np.allclose(np.linalg.norm(pictures, axis=1), 1, atol=1e-5)
    assert softmax_first(pictures[0], words) > 0.8
    assert softmax_first(pictures[1], words) < 0.2


def test_the_real_face_detector_has_the_outputs_the_code_reads() -> None:
    reader = faces.FaceReader(settings)
    expected = [name for names in fu._STRIDE_MAP.values() for name in names]
    assert sorted(reader._outputs) == sorted(expected)
    assert reader.embed(np.full((480, 240, 3), 90, np.uint8)) is None


def test_the_real_face_recogniser_gives_a_unit_vector() -> None:
    vectors = fu.run_arcface(
        faces.FaceReader(settings)._recognizer, np.zeros((1, 112, 112, 3), np.uint8)
    )
    assert vectors.shape == (1, 512)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
