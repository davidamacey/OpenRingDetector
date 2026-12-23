"""The images: pinned bases, non-root, only what runs, and the release gate that checks them."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
# Their stage `runtime` is what runs.
APP_DOCKERFILES = ("Dockerfile", "frontend/Dockerfile")
# No USER: the PostgreSQL entrypoint starts as root to own the data folder, then drops to postgres.
# The config scan's DS-0002 allowlist line is for this one file.
ROOT_DOCKERFILE = "docker/postgres/Dockerfile"


def stages(dockerfile: str) -> list[tuple[str, str, list[str]]]:
    """(base image, stage name, instructions) of each stage, with ARG defaults filled into FROM."""
    text = re.sub(r"\\\n", " ", (ROOT / dockerfile).read_text())
    args: dict[str, str] = {}
    found: list[tuple[str, str, list[str]]] = []
    for line in text.splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        keyword = words[0].upper()
        if keyword == "ARG" and not found and "=" in words[1]:
            name, value = words[1].split("=", 1)
            args[name] = value
        elif keyword == "FROM":
            image = re.sub(r"\$\{(\w+)\}", lambda m: args[m[1]], words[1])
            found.append((image, words[3] if len(words) > 3 else "", []))
        elif found:
            found[-1][2].append(line.strip())
    return found


def test_every_dockerfile_is_covered_here() -> None:
    found = {
        str(path.relative_to(ROOT))
        for pattern in ("Dockerfile*", "frontend/Dockerfile*", "docker/*/Dockerfile*")
        for path in ROOT.glob(pattern)
    }
    assert found == {*APP_DOCKERFILES, ROOT_DOCKERFILE}


@pytest.mark.parametrize("dockerfile", [*APP_DOCKERFILES, ROOT_DOCKERFILE])
def test_every_base_image_is_pinned_by_digest(dockerfile: str) -> None:
    names: set[str] = set()
    for image, name, _ in stages(dockerfile):
        assert image in names or re.search(r"@sha256:[0-9a-f]{64}$", image), image
        names.add(name)


@pytest.mark.parametrize("dockerfile", APP_DOCKERFILES)
def test_the_runtime_stage_is_the_default_and_runs_as_a_user(dockerfile: str) -> None:
    found = stages(dockerfile)
    assert found[-1][1] == "runtime"  # `docker build` without --target takes the last stage
    users = [line.split()[1] for line in found[-1][2] if line.startswith("USER ")]
    assert users
    assert users[-1].split(":")[0] not in ("root", "0")


@pytest.mark.parametrize("dockerfile", APP_DOCKERFILES)
def test_nothing_is_installed_with_pip_in_the_runtime_stage(dockerfile: str) -> None:
    (runtime,) = [lines for _, name, lines in stages(dockerfile) if name == "runtime"]
    assert [line for line in runtime if re.search(r"\bpip3? install\b", line)] == []


def test_compose_pins_what_it_pulls_and_versions_what_it_builds() -> None:
    built: list[str] = []
    pulled: list[str] = []
    for file in ROOT.glob("docker-compose*.yml"):
        services = yaml.safe_load(file.read_text())["services"].values()
        for service in services:
            if image := service.get("image"):
                # `<<: *app` carries `build` into the services that share the app image.
                (built if "build" in service else pulled).append(image)
    assert built
    assert pulled
    assert [image for image in pulled if "@sha256:" not in image] == []
    assert [image for image in built if image.split(":")[-1] in (image, "latest")] == []


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def run_script(script: str, *args: str, path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(ROOT / "scripts/release" / script), *args],
        cwd=ROOT,
        env=os.environ | {"PATH": f"{path}{os.pathsep}{os.environ['PATH']}"} | env,
        capture_output=True,
        text=True,
        check=False,
    )


def gate(tmp_path: Path, mode: str, status: int = 0) -> tuple[int, list[str]]:
    """The gate's exit code and the arguments it gave to a trivy that ends with `status`."""
    executable(
        tmp_path / "trivy",
        f'#!/bin/bash\nprintf \'%s\\n\' "$@" > "{tmp_path}/args"\nexit {status}\n',
    )
    result = run_script("trivy_gate.sh", mode, ".", path=tmp_path)
    return result.returncode, (tmp_path / "args").read_text().splitlines()


def test_the_config_scan_gets_no_option_that_trivy_config_rejects(tmp_path: Path) -> None:
    code, args = gate(tmp_path, "config")
    assert (code, args[0]) == (0, "config")
    assert "--no-progress" not in args
    assert "--scanners" not in args


def test_the_fs_scan_reads_the_locks_and_skips_other_checkouts(tmp_path: Path) -> None:
    _, args = gate(tmp_path, "fs")
    assert args[args.index("--file-patterns") + 1] == r"pip:requirements.*\.lock"
    assert {".claude", ".venv", "frontend/node_modules"} <= set(args)


@pytest.mark.parametrize(("trivy_status", "code"), [(10, 1), (1, 2)])
def test_a_scan_that_did_not_run_differs_from_findings(
    tmp_path: Path, trivy_status: int, code: int
) -> None:
    assert gate(tmp_path, "image", trivy_status)[0] == code
