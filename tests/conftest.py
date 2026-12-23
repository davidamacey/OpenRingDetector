"""Database tests run on a throwaway database next to the one DB_* points at."""

from __future__ import annotations

import os

import psycopg
import pytest

from ring_detector.config import Settings

# The owner's .env must not decide how a test ends.
Settings.model_config["env_file"] = None
for name in (
    "API_TOKEN",
    "READ_TOKEN",
    "NTFY_URL",
    "NTFY_TOKEN",
    "NTFY_BASE_URL",
    "ALLOWED_HOSTS",
    "SMTP_HOST",
    "VLM_URL",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "LLM_PROVIDER",
):
    os.environ.pop(name, None)
os.environ.update(TIMEZONE="America/New_York", PUBLIC_URL="http://ring.test")

# Two checkouts can test at once on one server when each sets its own name.
TEST_DB = os.environ.get("TEST_DB_NAME", "ring_pytest")


def pytest_configure() -> None:
    os.environ["REAL_DB_NAME"] = os.environ.get("DB_NAME", "ring")
    os.environ["DB_NAME"] = TEST_DB


def recreate_database() -> None:
    from ring_detector.config import get_settings
    from ring_detector.db.session import get_engine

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
