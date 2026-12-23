from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ring_detector.api.app import create_app
from ring_detector.api.deps import get_archive, text_encoder
from ring_detector.config import Settings, get_settings
from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.services.analysis import Analysis, Found, Seen
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive
from ring_detector.vision.clip import unit
from ring_detector.vision.detector import Box
from ring_detector.vision.subjects import color_histogram

pytestmark = pytest.mark.db


NIGHT = "a photo of a driveway at night"


class Words:
    """Stands in for the CLIP text model: every text gets its own fixed direction."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([direction(t) for t in texts])


def direction(name: str) -> np.ndarray:
    return unit(np.random.default_rng(sum(map(ord, name)) * 7919).normal(size=512))


def vehicle(kind: str = "alfa", subject: int | None = None, x: int = 100) -> Found:
    bgr = (20, 20, 200) if kind == "alfa" else (200, 60, 20)
    noise = np.random.default_rng(x).normal(size=512) * 0.01
    return Found(
        Box("car", 0.9, x, 100, x + 200, 220),
        "car",
        0.9,
        unit(direction(kind) + noise),
        color_histogram(np.full((60, 90, 3), bgr, np.uint8)),
        subject_id=subject,
        subject_score=1.0 if subject else None,
    )


def thing(label: str, score: float = 0.9) -> Found:
    return Found(Box(label, score, 400, 100, 500, 300), label, score, direction(label))


def clip(*per_frame: list[Found], scene: str = NIGHT) -> Analysis:
    image = np.zeros((400, 800, 3), np.uint8)
    return Analysis(
        30.0, [Seen(i * 5.0, image, direction(scene), found) for i, found in enumerate(per_frame)]
    )


@pytest.fixture
def config(tmp_path: Path, database: None) -> Settings:
    return get_settings().model_copy(
        update={"archive_dir": tmp_path, "ntfy_url": "http://ntfy.test/ring"}
    )


@pytest.fixture
def archive(config: Settings) -> Archive:
    return Archive(config)


@pytest.fixture
def pipeline(config: Settings, archive: Archive) -> Pipeline:
    return Pipeline(config, archive)


@pytest.fixture
def happen(pipeline: Pipeline) -> Callable[..., Event]:
    """Stores an event `minutes` from an hour and a half ago, or from `at`, with this analysis."""

    def _happen(
        db: Session,
        minutes: float,
        analysis: Analysis,
        days_ago: int = 0,
        at: datetime | None = None,
    ) -> Event:
        camera = ev.upsert_camera(db, 1, "Porch")
        start = at or datetime.now(UTC) - timedelta(minutes=170, days=days_ago)
        event = Event(camera=camera, kind="motion", occurred_at=start + timedelta(minutes=minutes))
        db.add(event)
        db.flush()
        pipeline.record(db, event, analysis, Words())  # type: ignore[arg-type]
        db.flush()
        return event

    return _happen


@pytest.fixture
def client(config: Settings, archive: Archive) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides |= {
        get_settings: lambda: config,
        get_archive: lambda: archive,
        text_encoder: lambda: Words,
    }
    with TestClient(app, base_url="http://ring.test") as c:
        yield c
