"""Every setting the code reads can be found by an owner: in `.env.example` and in the README."""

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


def test_every_setting_is_in_the_readme() -> None:
    # In backticks: a row of a Settings table, or the step that explains it.
    text = Path("README.md").read_text(encoding="utf-8")
    shown = set(re.findall(r"`([A-Z0-9_]+)[`=]", text))
    assert not NAMES - SET_BY_COMPOSE - shown
