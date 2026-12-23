"""Stage times: per clip, and over the last clips."""

from __future__ import annotations

import numpy as np

from ring_detector.config import Settings
from ring_detector.services.analysis import Analyzer, Known
from ring_detector.services.timing import Lately, Stopwatch
from ring_detector.vision.detector import Box
from ring_detector.vision.frames import ClipFrames


def test_a_stage_entered_twice_adds_up() -> None:
    watch = Stopwatch()
    for _ in range(2):
        with watch.stage("faces"):
            pass
    assert list(watch.ms) == ["faces"]
    assert watch.ms["faces"] >= 0


def test_only_the_last_clips_count() -> None:
    lately = Lately(window=3)
    for ms in (1000.0, 10.0, 20.0, 30.0):
        lately.clip({"detect": ms}, plates_tried=2, plates_read=1)
    summary = lately.summary()
    assert summary["stages"]["detect"] == {"median_ms": 20.0, "p90_ms": 28.0, "clips": 3}
    assert summary["plates"] == {"clips": 3, "tried": 6, "read": 3}
    assert summary["window"] == 3


def test_descriptions_are_counted_apart_from_the_clips() -> None:
    lately = Lately()
    lately.clip({"detect": 5.0}, plates_tried=0, plates_read=0)
    summary = lately.described(2500.0)
    assert summary["stages"]["describe"]["clips"] == 1
    assert summary["plates"]["clips"] == 1


def test_the_analyzer_times_each_stage_it_runs() -> None:
    class Boxes:
        def detect(self, image: np.ndarray) -> list[Box]:
            return [Box("car", 0.9, 0, 0, 300, 200)]

    class Vectors:
        def encode(self, images: list[np.ndarray]) -> np.ndarray:
            return np.ones((len(images), 512), np.float32) / np.sqrt(512)

    class Plates:
        def read(self, crop: np.ndarray) -> str | None:
            return None

    analyzer = object.__new__(Analyzer)
    fakes = {"_detector": Boxes(), "_images": Vectors(), "_plates": Plates()}
    analyzer.__dict__.update(_settings=Settings(face_recognition=False), **fakes)
    image = np.zeros((400, 600, 3), np.uint8)
    found = analyzer.clip(ClipFrames(2.0, [(0.0, image), (1.0, image)], decode_ms=12.5), Known())
    assert list(found.stages_ms) == ["decode", "detect", "embed", "plates", "match"]
    assert found.stages_ms["decode"] == 12.5
    assert (found.plates_tried, found.plates_read) == (2, 0)
