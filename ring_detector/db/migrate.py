"""Brings the database to the current schema and adds the starter watches."""

from __future__ import annotations

import logging
from pathlib import Path

from alembic.config import Config
from sqlalchemy import inspect, select, text

from alembic import command
from ring_detector.db.models import Watch
from ring_detector.db.session import get_engine, session_scope

log = logging.getLogger(__name__)

NO_SNOW = ["a photo of a yard and driveway with no snow", "a photo of a driveway at night"]
STARTER_WATCHES = [
    Watch(name="Bear", kind="object", label="bear", threshold=0.4, priority="urgent"),
    Watch(
        name="Snow on the ground",
        kind="scene",
        prompt="a photo of a yard and driveway covered in snow",
        contrast=NO_SNOW,
        threshold=0.4,
        cooldown_minutes=720,
    ),
    Watch(name="Accident or damage", kind="incident", priority="urgent", cooldown_minutes=5),
    Watch(name="Doorbell", kind="ding", priority="high", cooldown_minutes=1),
    Watch(name="Deer", kind="object", label="deer", threshold=0.5, enabled=False),
    Watch(name="Person", kind="object", label="person", threshold=0.6, enabled=False),
]


def _set_v2_aside() -> None:
    """v2 used some of the same table names: move its tables to the schema `v2`, drop nothing."""
    with get_engine().begin() as conn:
        tables = inspect(conn).get_table_names()
        if "visit_events" not in tables:
            return
        log.warning("Found a v2 database: moving its tables to the schema v2")
        conn.execute(text("CREATE SCHEMA v2"))
        for table in tables:
            quoted = conn.dialect.identifier_preparer.quote(table)
            conn.execute(text(f"ALTER TABLE public.{quoted} SET SCHEMA v2"))


def migrate() -> None:
    _set_v2_aside()
    command.upgrade(Config(str(Path(__file__).parents[2] / "alembic.ini")), "head")
    add_starter_watches()


def add_starter_watches() -> None:
    with session_scope() as db:
        if db.scalar(select(Watch.id).limit(1)) is None:
            db.add_all([Watch(**_values(w)) for w in STARTER_WATCHES])


def _values(watch: Watch) -> dict[str, object]:
    return {k: v for k, v in vars(watch).items() if not k.startswith("_")}
