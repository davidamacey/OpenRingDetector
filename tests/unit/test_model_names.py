"""The app names where a model runs, never the model itself (the How it works page may)."""

from __future__ import annotations

import pytest

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.services import describers, status
from ring_detector.services.describe import Choice
from ring_detector.services.explain import writer_label

CHOICES = [
    Choice("local", True, "gemma-local-12b", "http://models.test/v1"),
    Choice("claude", True, "claude-haiku-4-5"),
]


@pytest.mark.parametrize(
    ("model", "said"),
    [
        ("gemma-local-12b", "Your own model server"),
        ("claude-haiku-4-5", "Anthropic's servers"),
        ("a-model-taken-off-the-list", "A model no longer set"),
    ],
)
def test_a_clip_says_where_its_description_was_written(model: str, said: str) -> None:
    assert writer_label(model, CHOICES) == said


def test_the_setup_checklist_names_the_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(describers, "ready", lambda db, settings: CHOICES)
    monkeypatch.setattr(alerts, "get_state", lambda db, key: None)
    check = status._descriptions(None, Settings())
    assert check.detail == "Local model then Claude"
