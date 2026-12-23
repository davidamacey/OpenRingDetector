"""What a new owner meets first: .env, the folders and the checklist."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import yaml

from ring_detector.config import Settings
from ring_detector.services import status
from ring_detector.services.storage import NotWritable, need_folders


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)


def test_every_setting_that_compose_reads_is_in_the_example() -> None:
    read = {
        name
        for file in Path().glob("docker-compose*.yml")
        for name in re.findall(r"(?<!\$)\$\{(\w+)", file.read_text())
    }
    shown = set(re.findall(r"^#? ?([A-Z_]+)=", Path(".env.example").read_text(), re.MULTILINE))
    assert read - shown == set()


def test_a_topic_anyone_can_guess_is_not_done() -> None:
    assert status._notifications(settings()).state == "todo"
    guess = status._notifications(settings(ntfy_url="http://ntfy/ring_cam"))
    assert (guess.state, "NTFY_TOPIC" in guess.help) == ("todo", True)
    assert "openssl rand -hex 16" in guess.help
    reachable = settings(ntfy_url="http://ntfy/k3v9x2", ntfy_base_url="https://ntfy.example")
    assert status._notifications(reachable).state == "ok"


@pytest.mark.parametrize(
    ("publish", "base", "state"),
    [
        ("http://ntfy/k3v9x2", "", "todo"),
        ("http://ntfy/k3v9x2", "http://localhost:9552", "todo"),
        ("http://ntfy/k3v9x2", "https://127.0.0.1:9552", "todo"),
        ("http://ntfy/k3v9x2", "http://192.0.2.7:9552", "todo"),
        ("http://ntfy/k3v9x2", "https://ntfy.example", "ok"),
        ("https://ntfy.sh/k3v9x2", "", "ok"),
        ("https://ntfy.sh/k3v9x2", "http://localhost:9552", "ok"),  # left from .env.example
        ("http://ntfy.example/k3v9x2", "", "todo"),
    ],
)
def test_alerts_that_only_work_at_home_are_said(publish: str, base: str, state: str) -> None:
    check = status._notifications(settings(ntfy_url=publish, ntfy_base_url=base))
    assert check.state == state
    assert ("NTFY_BASE_URL" in check.help) == (state == "todo")


def test_the_shared_server_needs_a_publish_token() -> None:
    values = {
        "ntfy_url": "http://homelab-ntfy/k3v9x2-ring",
        "ntfy_base_url": "https://ntfy.example",
    }
    without = status._notifications(settings(**values))
    assert (without.state, "NTFY_TOKEN" in without.help) == ("todo", True)
    assert status._notifications(settings(**values, ntfy_token="tk_example")).state == "ok"


def test_the_shared_overlay_leaves_the_bundled_ntfy_off() -> None:
    shared = yaml.safe_load(Path("docker-compose.ntfy-shared.yml").read_text())
    assert shared["services"]["ntfy"]["profiles"] == ["bundled-ntfy"]
    for service in ("worker", "api"):
        assert shared["services"][service]["networks"] == ["default", "shared_ntfy"]
    assert shared["networks"]["shared_ntfy"] == {
        "external": True,
        "name": "${SHARED_NTFY_NETWORK:-homelab_ntfy}",
    }


def test_the_bundled_ntfy_keeps_messages_as_long_as_their_pictures() -> None:
    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["ntfy"]["environment"]
    assert env["NTFY_CACHE_DURATION"] == env["NTFY_ATTACHMENT_EXPIRY_DURATION"] == "72h"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_folder_that_docker_made_for_root_is_explained(tmp_path: Path) -> None:
    need_folders(tmp_path / "new")
    (tmp_path / "root").mkdir(mode=0o555)
    with pytest.raises(NotWritable, match="chown"):
        need_folders(tmp_path / "root")


def test_no_password_or_token_works_unless_the_owner_set_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    fresh = settings()
    assert fresh.db_password.get_secret_value() == ""
    assert (fresh.api_token, fresh.read_token, fresh.smtp_password) == (None, None, None)
    for name in ("DB_PASSWORD", "API_TOKEN", "READ_TOKEN", "NTFY_TOPIC", "NTFY_TOKEN"):
        assert re.search(rf"^{name}=$", Path(".env.example").read_text(), re.MULTILINE), name


def test_no_model_provider_is_asked_and_no_face_is_read_unless_set_up() -> None:
    fresh = settings()
    assert not fresh.face_recognition
    assert (fresh.llm_provider, fresh.vlm_url) == ("", "")
    assert (fresh.anthropic_api_key, fresh.openai_api_key, fresh.vlm_api_key) == (None, None, None)


def test_the_bundled_ntfy_sends_nothing_to_ntfy_sh_unless_asked() -> None:
    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["ntfy"]["environment"]
    assert env["NTFY_UPSTREAM_BASE_URL"] == "${NTFY_UPSTREAM_BASE_URL:-}"


def test_the_published_overlay_is_the_default_and_stays_last() -> None:
    example = Path(".env.example").read_text()
    lines = re.findall(r"^(#? ?)COMPOSE_FILE=(\S+)$", example, re.MULTILINE)
    assert lines[0] == ("", "docker-compose.yml:docker-compose.prod.yml")
    assert [value for _, value in lines if not value.endswith(":docker-compose.prod.yml")] == []
