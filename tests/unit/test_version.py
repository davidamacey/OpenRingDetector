"""The version is written in several places; VERSION is the one they follow."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import ring_detector

ROOT = Path(__file__).resolve().parents[2]


def test_every_written_version_matches_the_version_file() -> None:
    version = (ROOT / "VERSION").read_text().strip()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    frontend = json.loads((ROOT / "frontend" / "package.json").read_text())
    lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text())
    docs = json.loads((ROOT / "docs-site" / "package.json").read_text())
    docs_lock = json.loads((ROOT / "docs-site" / "package-lock.json").read_text())

    assert {
        "pyproject.toml": project["version"],
        "ring_detector/__init__.py": ring_detector.__version__,
        "frontend/package.json": frontend["version"],
        "frontend/package-lock.json": lock["packages"][""]["version"],
        "docs-site/package.json": docs["version"],
        "docs-site/package-lock.json": docs_lock["packages"][""]["version"],
    } == dict.fromkeys(
        [
            "pyproject.toml",
            "ring_detector/__init__.py",
            "frontend/package.json",
            "frontend/package-lock.json",
            "docs-site/package.json",
            "docs-site/package-lock.json",
        ],
        version,
    )


def test_the_installer_and_the_readme_name_this_release() -> None:
    version = (ROOT / "VERSION").read_text().strip()
    installer = (ROOT / "setup-openringdetector.sh").read_text()
    assert f'OPENRINGDETECTOR_VERSION="{version}"' in installer
    for page in (
        "README.md",
        "docs-site/docs/getting-started/install.md",
        "docs-site/docs/operations/upgrading.md",
    ):
        text = (ROOT / page).read_text()
        urls = re.findall(r"OpenRingDetector/([^/\s]+)/setup-openringdetector\.sh", text)
        assert urls, page
        assert set(urls) == {f"v{version}"}, page
