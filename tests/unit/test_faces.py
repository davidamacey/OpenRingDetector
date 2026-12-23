"""The face pipeline: the arithmetic on fixed numbers, then the real models if they are there."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ring_detector.config import get_settings
from ring_detector.services.analysis import Analyzer, Found, Known, KnownPerson, Seen
from ring_detector.vision import face_utils as fu
from ring_detector.vision import faces
from ring_detector.vision.clip import unit
from ring_detector.vision.detector import Box

MODELS = ("scrfd_10g_bnkps.onnx", "arcface_w600k_r50.onnx")
OUTPUTS = [name for names in fu._STRIDE_MAP.values() for name in names]
RNG = np.random.default_rng(11)


def scrfd_outputs(*hits: tuple[int, int, float, float]) -> dict[str, np.ndarray]:
    """What SCRFD returns, silent except for (column, row, score, half size) hits at stride 32.

    A hit's box reaches `half size` input pixels each way from its anchor, and the five landmarks
    are the ArcFace reference, centred on the anchor and scaled to the box.
    """
    out = {}
    for stride, (score, box, kps) in fu._STRIDE_MAP.items():
        n = (fu.INPUT_SIZE // stride) ** 2 * fu.NUM_ANCHORS
        out[score] = np.zeros((1, n, 1), np.float32)
        out[box] = np.zeros((1, n, 4), np.float32)
        out[kps] = np.zeros((1, n, 10), np.float32)
    score, box, kps = fu._STRIDE_MAP[32]
    for column, row, value, half in hits:
        i = (row * (fu.INPUT_SIZE // 32) + column) * fu.NUM_ANCHORS
        out[score][0, i] = value
        out[box][0, i] = half / 32
        points = (fu.ARCFACE_REF - fu.ARCFACE_SIZE / 2) * (2 * half / fu.ARCFACE_SIZE)
        out[kps][0, i] = (points / 32).ravel()
    return out


def test_an_anchor_decodes_to_its_box_and_landmarks_in_picture_pixels() -> None:
    # The anchor of column 5, row 3 is at (160, 96); the picture was shrunk to half.
    boxes, scores, landmarks = fu.decode_scrfd_outputs(scrfd_outputs((5, 3, 0.9, 64)), 0.5)
    np.testing.assert_allclose(boxes, [[192, 64, 448, 320]])
    np.testing.assert_allclose(scores, [0.9])
    np.testing.assert_allclose(landmarks[0, 2], [320.058, 227.970], atol=0.01)  # the nose


def test_overlapping_anchors_are_one_face_and_weak_ones_none() -> None:
    hits = scrfd_outputs((5, 5, 0.7, 64), (6, 5, 0.9, 64), (15, 15, 0.8, 32), (1, 15, 0.4, 32))
    boxes, scores, _ = fu.decode_scrfd_outputs(hits, 1.0)
    np.testing.assert_allclose(scores, [0.9, 0.8])
    np.testing.assert_allclose(boxes[0], [128, 96, 256, 224])
    assert not len(fu.decode_scrfd_outputs(scrfd_outputs(), 1.0)[0])


def test_the_picture_is_fitted_to_the_input_as_rgb() -> None:
    picture = np.zeros((320, 160, 3), np.uint8)
    picture[:] = (255, 0, 0)  # blue
    blob, scale = fu.preprocess_scrfd(picture)
    assert blob.shape == (1, 3, 640, 640)
    assert scale == 2.0
    np.testing.assert_allclose(blob[0, :, 0, 0], np.array([-127.5, -127.5, 127.5]) / 128)
    np.testing.assert_allclose(blob[0, :, 0, 320], -127.5 / 128)  # the padding


def test_alignment_puts_turned_landmarks_on_the_reference() -> None:
    angle = np.radians(20)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    seen = fu.ARCFACE_REF @ turn.T * 2.5 + [90, 40]
    matrix = fu._umeyama(seen, fu.ARCFACE_REF)
    np.testing.assert_allclose(seen @ matrix[:, :2].T + matrix[:, 2], fu.ARCFACE_REF, atol=1e-8)

    picture = np.zeros((400, 400, 3), np.uint8)
    x, y = np.round(seen[2]).astype(int)
    picture[y - 4 : y + 5, x - 4 : x + 5] = 255  # a dot on the nose
    aligned = fu.align_face(picture, seen)
    nose_x, nose_y = np.round(fu.ARCFACE_REF[2]).astype(int)
    assert aligned.shape == (112, 112, 3)
    assert aligned[nose_y, nose_x].min() > 200
    assert aligned[10, 10].max() == 0


class Model:
    """Stands in for an ONNX session: fixed outputs, and remembers what it was given."""

    def __init__(self, names: list[str], values: list[np.ndarray]) -> None:
        self.names, self.values, self.given = names, values, np.empty(0)

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=n) for n in self.names]

    def run(self, _: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        (self.given,) = feed.values()
        return self.values


def reader(monkeypatch: pytest.MonkeyPatch, *hits: tuple[int, int, float, float]) -> tuple:
    outputs = scrfd_outputs(*hits)
    detector = Model(OUTPUTS, [outputs[n] for n in OUTPUTS])
    recognizer = Model(["out"], [np.full((1, 512), 3.0, np.float32)])
    monkeypatch.setattr(
        faces, "open_model", lambda _, name: detector if name == MODELS[0] else recognizer
    )
    return faces.FaceReader(get_settings()), recognizer


def test_the_largest_face_becomes_a_unit_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    person = np.zeros((640, 640, 3), np.uint8)
    person[260:380, 260:380] = 255  # where the larger face is
    face_reader, recognizer = reader(monkeypatch, (10, 10, 0.6, 64), (3, 3, 0.9, 24))
    vector = face_reader.embed(person)
    assert vector is not None
    np.testing.assert_allclose(vector, np.full(512, 1 / np.sqrt(512)), rtol=1e-6)
    assert recognizer.given.shape == (1, 3, 112, 112)
    assert recognizer.given[0, :, 56, 56].min() > 0.9


def test_no_face_or_a_tiny_one_gives_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    person = np.zeros((640, 640, 3), np.uint8)
    for hits in ((), ((3, 3, 0.9, faces.MIN_FACE / 2 - 1),)):
        face_reader, _ = reader(monkeypatch, *hits)
        assert face_reader.embed(person) is None


def test_a_face_goes_to_the_nearest_known_person_above_the_threshold() -> None:
    ann, bob = unit(RNG.normal(size=512)), unit(RNG.normal(size=512))
    analyzer = Analyzer.__new__(Analyzer)  # no models: recognising only compares vectors
    analyzer._settings = get_settings().model_copy(update={"face_threshold": 0.5})
    seen = [
        Found(Box("person", 0.9, 0, 0, 1, 1), "person", 0.9, ann, face=face)
        for face in (unit(ann + 0.6 * bob), unit(bob + 0.6 * ann), unit(RNG.normal(size=512)))
    ]
    known = Known(people=[KnownPerson(1, ann[None]), KnownPerson(2, np.stack([bob, -ann]))])
    analyzer._recognize([Seen(0, np.zeros((1, 1, 3), np.uint8), ann, seen)], known)
    assert [f.subject_id for f in seen] == [1, 2, None]


def real_reader() -> faces.FaceReader:
    settings = get_settings()
    if not all((settings.models_dir / n).is_file() for n in MODELS):
        pytest.skip("face models not downloaded")
    return faces.FaceReader(settings)


@pytest.mark.models
def test_the_real_detector_has_the_outputs_the_code_reads() -> None:
    real = real_reader()
    assert sorted(real._outputs) == sorted(OUTPUTS)
    assert real.embed(np.full((480, 240, 3), 90, np.uint8)) is None


@pytest.mark.models
@pytest.mark.xfail(
    raises=ValueError,
    strict=True,
    reason="bug: ARCFACE_INPUT_NAME is 'input', the model's input is 'input.1'",
)
def test_the_real_recogniser_gives_a_unit_vector() -> None:
    face = np.zeros((1, 112, 112, 3), np.uint8)
    vectors = fu.run_arcface(real_reader()._recognizer, face)
    assert vectors.shape == (1, 512)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
