"""Database tests run on a throwaway database next to the one DB_* points at."""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping

import psycopg
import pytest

from ring_detector.config import Settings

# How the database tests find their server.
_KEPT = {"DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD", "DB_NAME"}


def clear_settings(environ: MutableMapping[str, str]) -> None:
    """Drops every variable that would set a setting, in any case, as `Settings` reads them."""
    settings = {name.upper() for name in Settings.model_fields} - _KEPT
    for name in [n for n in environ if n.upper() in settings]:
        del environ[name]


# Neither the owner's .env nor the shell decides how a test ends.
Settings.model_config["env_file"] = None
clear_settings(os.environ)
os.environ.update(TIMEZONE="America/New_York", PUBLIC_URL="http://ring.test")

# Two checkouts can test at once on one server when each sets its own name.
TEST_DB = os.environ.get("TEST_DB_NAME", "ring_pytest")


def pytest_configure() -> None:
    # Any spelling: one left behind would send the tests to the live database.
    real = {os.environ.pop(n) for n in [n for n in os.environ if n.upper() == "DB_NAME"]}
    os.environ.setdefault("REAL_DB_NAME", real.pop() if real else "ring")
    os.environ["DB_NAME"] = TEST_DB


def refuse_live_database() -> None:
    """The tests drop `TEST_DB` with all its data, so it has to be a name only tests use."""
    real = os.environ.get("REAL_DB_NAME", "ring")
    named_for_tests = re.fullmatch(r"\w+_(pytest|ci|test)", TEST_DB.lower(), re.ASCII)
    if not named_for_tests or TEST_DB.lower() == real.lower():
        raise RuntimeError(
            f"TEST_DB_NAME={TEST_DB!r} would be dropped. It has to end in _pytest, _ci or _test "
            f"and differ from the real database, {real!r}."
        )


def recreate_database() -> None:
    from ring_detector.config import get_settings
    from ring_detector.db.session import get_engine

    refuse_live_database()
    get_engine().dispose()
    s = get_settings()
    with psycopg.connect(
        host=s.db_host,
        port=s.db_port,
        user=s.db_user,
        password=s.db_password.get_secret_value(),
        dbname="postgres",
        autocommit=True,
        connect_timeout=3,
    ) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {TEST_DB}")


@pytest.fixture(scope="session")
def _database() -> None:
    try:
        recreate_database()
    except psycopg.OperationalError as err:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"no test database: {err}")
    from ring_detector.db.migrate import migrate

    migrate()


@pytest.fixture
def database(_database: None) -> None:
    """An empty, migrated database with the starter watches."""
    from sqlalchemy import text

    from ring_detector.db.migrate import add_starter_watches
    from ring_detector.db.models import Base
    from ring_detector.db.session import get_engine

    names = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with get_engine().begin() as conn:
        conn.execute(text(f"TRUNCATE {names} RESTART IDENTITY CASCADE"))
    add_starter_watches()
