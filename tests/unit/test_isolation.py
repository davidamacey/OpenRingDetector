"""The suite cannot drop the live database."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest

from tests import conftest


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
