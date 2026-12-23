"""The images: pinned bases, non-root, only what runs, and the release gate that checks them."""

from __future__ import annotations

import os
import re
import shutil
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


class ComposeLoader(yaml.SafeLoader):
    """Compose's `!reset` tag: the overlay takes a key of the base file away."""


ComposeLoader.add_constructor("!reset", lambda loader, node: "!reset")


def services(file: str) -> dict[str, dict[str, str]]:
    loaded: dict[str, dict[str, dict[str, str]]] = yaml.load(  # a SafeLoader
        (ROOT / file).read_text(), Loader=ComposeLoader
    )
    return loaded["services"]


def published(name: str) -> str:
    return f"davidamacey/openringdetector-{name}:${{IMAGE_TAG:-latest}}"


# The services that run an image of this repository, and which.
OWN = {"db": "postgres", "migrate": "app", "worker": "app", "api": "app", "web": "web"}


def test_compose_builds_the_published_names_and_never_pulls_over_a_build() -> None:
    base = services("docker-compose.yml")
    assert {name for name, service in base.items() if "build" in service} == set(OWN)
    for name, image in OWN.items():
        assert (base[name]["image"], base[name]["pull_policy"]) == (published(image), "never"), name
    assert services("docker-compose.gpu.yml")["worker"]["image"] == published("gpu")


def test_the_published_overlay_pulls_every_image_of_this_repository() -> None:
    overlay = services("docker-compose.prod.yml")
    assert overlay == {name: {"build": "!reset", "pull_policy": "missing"} for name in OWN}


def test_compose_pins_what_it_pulls_from_others() -> None:
    others = [
        image
        for file in ROOT.glob("docker-compose*.yml")
        for service in services(file.name).values()
        if (image := service.get("image")) and not image.startswith("davidamacey/")
    ]
    assert others
    assert [image for image in others if "@sha256:" not in image] == []


def test_the_model_export_runs_a_pinned_image_on_checked_weights() -> None:
    script = (ROOT / "scripts/download_models.sh").read_text()
    assert re.findall(r"ultralytics/ultralytics:[\w.-]+(?!@sha256:)[\s\"']", script) == []
    assert re.search(r"ultralytics/ultralytics:[\w.-]+@sha256:[0-9a-f]{64}", script)
    assert re.search(r"fetch yolo26s\.pt [^\n]*[0-9a-f]{64}|yolo_sha=[0-9a-f]{64}", script)
    assert "/work/yolo26s.pt:ro" in script


# `docker run --rm --pull never --entrypoint sh IMAGE -c SCRIPT`; a folder stands in for the image.
FAKE_DOCKER = """#!/bin/bash
[[ "$3 $4" == "--pull never" ]] || exit 64
[[ "${@: -3:1}" == missing:latest ]] && exit 125
script="${!#}"
PATH="$FAKE_IMAGE/bin" exec /bin/sh -c "${script//\\/app/$FAKE_IMAGE\\/app}"
"""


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


def check_contents(
    tmp_path: Path,
    files: tuple[str, ...],
    packages: tuple[str, ...] = ("fastapi",),
    image: str = "some:latest",
) -> subprocess.CompletedProcess[str]:
    """Run the content check on an image holding `files` under /app and `packages`."""
    root = tmp_path / "image"
    (root / "bin").mkdir(parents=True)
    find = shutil.which("find")
    assert find
    (root / "bin" / "find").symlink_to(find)
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    listing = "".join(f"echo 'pkg {package}'\n" for package in packages)
    executable(root / "bin" / "python", f"#!/bin/sh\n{listing}")
    executable(tmp_path / "host" / "docker", FAKE_DOCKER)
    return run_script(
        "check_image_contents.sh", image, path=tmp_path / "host", FAKE_IMAGE=str(root)
    )


def test_an_image_with_only_what_runs_passes(tmp_path: Path) -> None:
    result = check_contents(
        tmp_path,
        files=("app/ring_detector/cli.py", "app/alembic.ini"),
        packages=("fastapi", "mypy-extensions"),
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path", ["app/tests/test_x.py", "app/ring_detector/tests/__init__.py"])
def test_tests_in_the_image_fail_it(tmp_path: Path, path: str) -> None:
    result = check_contents(tmp_path, files=(path,))
    assert result.returncode == 1, result.stderr
    assert "tests" in result.stderr


@pytest.mark.parametrize("package", ["pytest", "ruff", "mypy", "pre_commit"])
def test_a_development_tool_in_the_image_fails_it(tmp_path: Path, package: str) -> None:
    result = check_contents(tmp_path, files=("app/alembic.ini",), packages=(package,))
    assert result.returncode == 1, result.stderr
    assert package.replace("_", "-") in result.stderr


@pytest.mark.parametrize(
    ("image", "files", "packages"),
    [
        ("missing:latest", ("app/alembic.ini",), ("fastapi",)),
        ("some:latest", (), ("fastapi",)),  # no /app
        ("some:latest", ("app/alembic.ini",), ()),  # nothing listed
    ],
)
def test_an_image_that_cannot_be_inspected_is_not_reported_clean(
    tmp_path: Path, image: str, files: tuple[str, ...], packages: tuple[str, ...]
) -> None:
    result = check_contents(tmp_path, files=files, packages=packages, image=image)
    assert result.returncode == 2, result.stderr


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
