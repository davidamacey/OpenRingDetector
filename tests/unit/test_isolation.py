"""The suite cannot reach the live database, or be steered by the developer's shell."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest

from tests import conftest

ROOT = Path(__file__).parents[2]


class Server:
    """Stands in for `psycopg.connect`, and keeps the statements it is given."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def __call__(self, **_: Any) -> Server:
        return self

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, statement: str) -> None:
        self.statements.append(statement)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    server = Server()
    monkeypatch.setattr(psycopg, "connect", server)
    return server


@pytest.mark.parametrize(
    ("test_db", "real_db"),
    [
        ("ring", "ring"),
        ("ring_test", "ring_test"),
        ("Ring_CI", "ring_ci"),
        ("ring_live", "ring"),
        ("postgres", "ring"),
        ("ring_pytest2", "ring"),
        ("x; DROP DATABASE ring; --_test", "ring"),
    ],
)
def test_a_database_that_may_be_live_is_not_dropped(
    server: Server, monkeypatch: pytest.MonkeyPatch, test_db: str, real_db: str
) -> None:
    monkeypatch.setattr(conftest, "TEST_DB", test_db)
    monkeypatch.setenv("REAL_DB_NAME", real_db)
    with pytest.raises(RuntimeError, match="TEST_DB_NAME"):
        conftest.recreate_database()
    assert server.statements == []


@pytest.mark.parametrize("test_db", ["ring_pytest", "ring_ci", "ring_wave_test"])
def test_a_database_for_tests_is_made_again(
    server: Server, monkeypatch: pytest.MonkeyPatch, test_db: str
) -> None:
    monkeypatch.setattr(conftest, "TEST_DB", test_db)
    monkeypatch.setenv("REAL_DB_NAME", "ring")
    conftest.recreate_database()
    assert server.statements == [
        f"DROP DATABASE IF EXISTS {test_db} WITH (FORCE)",
        f"CREATE DATABASE {test_db}",
    ]


def test_settings_in_the_shell_do_not_reach_the_tests() -> None:
    script = (
        "import tests.conftest as c\n"
        "c.pytest_configure()\n"
        "from ring_detector.config import Settings\n"
        "s = Settings()\n"
        "print((s.ring_camera_name, s.max_frames, s.face_recognition, s.db_port, s.db_name))"
    )
    shell = {
        "RING_CAMERA_NAME": "Porch",
        "MAX_FRAMES": "99",
        "face_recognition": "true",  # the settings read a name in any case
        "db_name": "ring",
        "DB_PORT": "1234",  # how the database tests find their server
    }
    env = {k: v for k, v in os.environ.items() if k not in ("DB_NAME", "REAL_DB_NAME")}
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**env, **shell, "TEST_DB_NAME": "ring_pytest"},
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stdout.strip() == "('', 12, False, 1234, 'ring_pytest')"
