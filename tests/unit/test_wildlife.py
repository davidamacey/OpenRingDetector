"""The wildlife log and the snow pictures: the parts that need no database."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from ring_detector.db.models import WILD_LABELS, Watch
from ring_detector.services import snow, wildlife
from ring_detector.services.analysis import WILD

HOUSE = ZoneInfo("America/New_York")


def test_the_index_and_the_queries_name_the_wild_animals() -> None:
    assert set(WILD_LABELS) == WILD
    migration = Path("alembic/versions/0112_wildlife.py").read_text(encoding="utf-8")
    listed = re.search(r"labels \?\| ARRAY\[([^\]]+)\]", migration)
    assert listed
    assert set(re.findall(r"'(\w+)'", listed[1])) == set(WILD_LABELS)


def test_a_window_of_months_is_midnight_at_the_house() -> None:
    since, until = wildlife.window(date(2026, 2, 1), 3, HOUSE)
    assert since == datetime(2025, 12, 1, 5, tzinfo=UTC)
    assert until == datetime(2026, 3, 1, 5, tzinfo=UTC)


def row(month: str, label: str, clips: int, score: float) -> SimpleNamespace:
    return SimpleNamespace(
        month=month,
        label=label,
        clips=clips,
        uuid=uuid4(),
        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
        score=score,
        frame=None,
        has_clip=True,
        has_poster=True,
    )


def test_rows_become_months_with_bears_and_deer_first() -> None:
    rows = [
        row("2026-11", "fox", 9, 0.9),
        row("2026-11", "deer", 2, 0.8),
        row("2026-11", "deer", 2, 0.7),
        row("2026-11", "bear", 1, 0.6),
        row("2026-10", "raccoon", 1, 0.5),
        row("2026-10", "turkey", 4, 0.5),
    ]
    months = wildlife.months(rows)
    assert [m.month for m in months] == ["2026-11", "2026-10"]
    assert [s.label for s in months[0].species] == ["bear", "deer", "fox"]
    assert [s.label for s in months[1].species] == ["turkey", "raccoon"]
    deer = months[0].species[1]
    assert (deer.clips, [s.score for s in deer.best]) == (2, [0.8, 0.7])


@pytest.mark.parametrize(
    ("kind", "name", "prompt", "expected"),
    [
        ("scene", "Snow on the ground", "a photo of a yard", True),
        ("scene", "Winter", "a photo of a driveway covered in snow", True),
        ("scene", "Standing water", "a photo of a flooded yard", False),
        ("object", "Snow plough", "a photo of a snow plough", False),
    ],
)
def test_the_snow_watch_is_the_scene_that_says_snow(
    kind: str, name: str, prompt: str, expected: bool
) -> None:
    assert snow.is_snow(Watch(name=name, kind=kind, prompt=prompt)) is expected


@pytest.mark.parametrize(
    ("at", "hour", "day"),
    [
        (datetime(2026, 12, 22, 11, 59, tzinfo=UTC), 7, None),  # 6:59 at the house
        (datetime(2026, 12, 22, 12, 0, tzinfo=UTC), 7, date(2026, 12, 22)),
        (datetime(2026, 12, 22, 14, 59, tzinfo=UTC), 7, date(2026, 12, 22)),
        (datetime(2026, 12, 22, 15, 0, tzinfo=UTC), 7, None),
    ],
)
def test_the_morning_is_three_hours_from_the_set_one(
    at: datetime, hour: int, day: date | None
) -> None:
    assert snow.morning(at, HOUSE, hour) == day


def test_the_line_says_what_is_on_the_ground_and_when_it_was_seen() -> None:
    now = datetime(2026, 12, 22, 14, 0, tzinfo=UTC)
    today = datetime(2026, 12, 22, 12, 2, tzinfo=UTC)
    before = datetime(2026, 12, 21, 12, 2, tzinfo=UTC)
    assert snow.line(False, False, None, now, HOUSE) == (
        "Snow is not watched: the snow alert is off or missing."
    )
    assert snow.line(True, False, today, now, HOUSE) == "No snow on the ground."
    assert snow.line(True, True, None, now, HOUSE) == "Snow on the ground."
    assert snow.line(True, True, today, now, HOUSE) == (
        "Snow on the ground, pictured at 7:02 AM today."
    )
    assert snow.line(True, True, before, now, HOUSE) == (
        "Snow on the ground, last pictured Mon 21 Dec at 7:02 AM."
    )
