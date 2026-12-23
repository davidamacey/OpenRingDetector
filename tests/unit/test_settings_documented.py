"""Every setting the code reads can be found by an owner: in `.env.example` and in the docs site."""

from __future__ import annotations

import re
from pathlib import Path

from ring_detector.config import Settings

# Docker Compose sets these itself, so an owner of the compose install never does.
SET_BY_COMPOSE = {
    "DB_HOST",
    "DB_PORT",
    "RING_TOKEN_PATH",
    "RING_FCM_CREDENTIALS_PATH",
    "NTFY_URL",
    "ONNX_DEVICE",
    "ARCHIVE_DIR",
    "MODELS_DIR",
}
NAMES = {field.upper() for field in Settings.model_fields}


def test_the_compose_set_names_are_settings() -> None:
    assert not SET_BY_COMPOSE - NAMES


def test_every_setting_is_in_the_example() -> None:
    # A commented line (the tuning tiers) counts.
    text = Path(".env.example").read_text(encoding="utf-8")
    shown = set(re.findall(r"^#? ?([A-Z0-9_]+)=", text, re.MULTILINE))
    assert not NAMES - SET_BY_COMPOSE - shown


def test_every_setting_is_on_the_settings_page() -> None:
    # In backticks: a row of a table, or the list of what Compose sets.
    text = Path("docs-site/docs/configuration/settings.md").read_text(encoding="utf-8")
    shown = set(re.findall(r"`([A-Z0-9_]+)[`=]", text))
    assert not NAMES - SET_BY_COMPOSE - shown
