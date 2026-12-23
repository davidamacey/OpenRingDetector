"""What a new owner meets first: .env, the folders and the checklist."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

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
    assert status._notifications(settings(ntfy_url="http://ntfy/k3v9x2")).state == "ok"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_folder_that_docker_made_for_root_is_explained(tmp_path: Path) -> None:
    need_folders(tmp_path / "new")
    (tmp_path / "root").mkdir(mode=0o555)
    with pytest.raises(NotWritable, match="chown"):
        need_folders(tmp_path / "root")
