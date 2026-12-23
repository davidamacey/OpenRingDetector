"""The owner's choice of describing models, stored over the .env defaults."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import SecretStr

from ring_detector.config import Settings
from ring_detector.db import llm
from ring_detector.db.session import session_scope
from ring_detector.services import describe, describers

pytestmark = pytest.mark.db

ALL = ["local", "claude", "openai"]


@pytest.fixture
def env(config: Settings) -> Settings:
    config.vlm_url, config.vlm_model = "http://llm.test/v1", "small"
    config.anthropic_api_key = SecretStr("sk-ant-secret")
    return config


def chosen(settings: Settings) -> list[tuple[str, bool, str, str]]:
    with session_scope() as db:
        return [(c.name, c.enabled, c.model, c.url) for c in describers.choices(db, settings)]


def save(settings: Settings, *given: dict[str, object]) -> None:
    with session_scope() as db:
        describers.save(db, settings, list(given))


def test_with_nothing_stored_the_env_decides(env: Settings) -> None:
    assert chosen(env) == [
        ("local", True, "small", "http://llm.test/v1"),
        ("claude", True, "claude-haiku-5-5", ""),
        ("openai", True, "gpt-6-luna", ""),
    ]


def test_the_stored_order_and_choices_win_and_empty_keeps_the_env(env: Settings) -> None:
    save(
        env,
        {"name": "claude", "enabled": True, "model": "claude-sonnet-5-6"},
        {"name": "openai", "enabled": False, "model": ""},
        {"name": "local", "enabled": True, "model": "", "url": "http://glimmer.test/v1"},
    )
    assert chosen(env) == [
        ("claude", True, "claude-sonnet-5-6", ""),
        ("openai", False, "gpt-6-luna", ""),
        ("local", True, "small", "http://glimmer.test/v1"),
    ]
    # A model left as .env's is not stored, so a later .env change still counts.
    env.vlm_model = "bigger"
    assert chosen(env)[2][2] == "bigger"
    with session_scope() as db:
        assert [c.model for c in describers.ready(db, env)] == ["claude-sonnet-5-6", "bigger"]


def test_how_a_try_went_is_kept_without_changing_a_choice(env: Settings) -> None:
    at = datetime(2026, 12, 22, 9, tzinfo=UTC)
    with session_scope() as db:
        llm.record(db, "local", at, 0, "Nothing answers at that address")
        llm.record(db, "claude", at, 850)
    assert [(name, on) for name, on, _, _ in chosen(env)] == [(n, True) for n in ALL]
    with session_scope() as db:
        shown, _ = describers.view(db, env)
    local, claude, openai = shown
    assert (local.last_error, local.last_error_at, local.last_ok_at) == (
        "Nothing answers at that address",
        at,
        None,
    )
    assert (claude.last_ok_at, claude.last_latency_ms) == (at, 850)
    assert (claude.set_up, claude.key_set, openai.set_up, openai.key_set) == (
        True,
        True,
        False,
        False,
    )
    assert "Anthropic" in claude.sends
    assert "own network" in local.sends


def test_the_worker_reads_the_choices_again_after_a_while(
    env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(describers.time, "monotonic", lambda: clock[0])
    chain = describers.Chain(env)
    first = chain()
    assert [p.kind for p in first] == ["local", "claude"]
    save(
        env,
        {"name": "claude", "enabled": True, "model": ""},
        {"name": "local", "enabled": False, "model": ""},
        {"name": "openai", "enabled": True, "model": ""},
    )
    assert chain() is first  # within the cache
    clock[0] += describers.CACHE_S
    assert [p.kind for p in chain()] == ["claude"]
    clock[0] += describers.CACHE_S
    assert chain() == chain()  # unchanged choices keep their clients


def test_a_test_is_one_quick_request_with_the_made_up_picture(
    env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[describe.Choice] = []
    timeouts: list[float | None] = []

    class Fine:
        kind, name = "local", "small"

        def describe(self, sheet: bytes, notes: str) -> describe.Description:
            assert sheet == describe.test_picture()
            return describe.Description(summary="A gradient.", incident="none", incident_reason="")

    def build(settings: Settings, choice: describe.Choice, timeout_s: float | None = None) -> Fine:
        sent.append(choice)
        timeouts.append(timeout_s)
        return Fine()

    monkeypatch.setattr(describe, "build", build)
    tried = describers.try_one(env, "local")
    assert (tried.ok, tried.summary, tried.error) == (True, "A gradient.", None)
    assert timeouts == [describers.TEST_TIMEOUT_S]
    with session_scope() as db:
        assert llm.stored(db)["local"].last_ok_at is not None
    with pytest.raises(describers.NotSetUp, match="OPENAI_API_KEY"):
        describers.try_one(env, "openai")
