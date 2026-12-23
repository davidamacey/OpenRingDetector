"""The shell scripts, run for real with `docker`, `curl`, `sha256sum` and `trivy` faked."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
FAKEBIN = Path(__file__).parent / "fakebin"
PAYLOAD = "what a model file holds"
MODELS = ("clip_vision_int8.onnx", "clip_text_int8.onnx", "clip_tokenizer.json", "yolo26s.onnx")
LAUNCHER = "openringdetector.sh"
INSTALLER = "setup-openringdetector.sh"
FILES = (
    LAUNCHER,
    INSTALLER,
    ".env.example",
    "docker-compose.yml",
    "scripts/download_models.sh",
    "scripts/build-push.sh",
    "scripts/common.sh",
    "scripts/release/check_image_contents.sh",
    "scripts/release/trivy-allowlist.txt",
    "scripts/release/trivy_gate.sh",
    "VERSION",
)


class Checkout:
    """A copy of what the scripts use: they work in their own folder, so the repo's never runs."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "checkout"
        for name in FILES:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        self.log = tmp / "calls.log"
        self.log.touch()
        self.env = {
            "PATH": f"{FAKEBIN}:/usr/bin:/bin",
            "HOME": str(tmp),
            "TMPDIR": str(tmp),
            "DOCKER_HOST": "unix:///nowhere",  # should a real docker ever be found
            "FAKE_LOG": str(self.log),
            "FAKE_PAYLOAD": PAYLOAD,
        }
        for tool in ("docker", "curl", "sha256sum", "trivy"):
            assert shutil.which(tool, path=self.env["PATH"]) == str(FAKEBIN / tool)

    def run(
        self, *command: str | Path, stdin: str = "", **env: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(part) for part in command],
            cwd=self.tmp,
            input=stdin,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def ring(self, *command: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
        result = self.run(self.root / LAUNCHER, *command, stdin=stdin)
        assert result.returncode == 0, result.stderr
        return result

    def configure(self, *lines: str) -> None:
        self.ring("setup")  # makes .env from the example
        with (self.root / ".env").open("a") as env:
            env.writelines(f"{line}\n" for line in lines)

    def calls(self, tool: str) -> list[str]:
        return [line for line in self.log.read_text().splitlines() if line.startswith(f"{tool} ")]


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


def assert_models(folder: Path) -> None:
    for name in MODELS:
        assert (folder / name).read_text() == PAYLOAD, name


def test_the_first_setup_makes_env_and_stops(checkout: Checkout) -> None:
    checkout.ring("setup")
    example = (checkout.root / ".env.example").read_bytes()
    assert example
    assert (checkout.root / ".env").read_bytes() == example
    assert checkout.log.read_text() == ""
    assert not (checkout.root / "models").exists()


def test_the_next_setup_makes_the_folders_fetches_the_models_and_builds(
    checkout: Checkout,
) -> None:
    checkout.configure()
    checkout.ring("setup")
    assert (checkout.root / "archive").is_dir()
    assert (checkout.root / "tokens").is_dir()
    assert_models(checkout.root / "models")
    docker = checkout.calls("docker")
    assert docker[0].startswith("docker run ")
    assert docker[-1] == "docker compose build"


@pytest.mark.parametrize("quote", ["", '"', "'"], ids=["bare", "double", "single"])
def test_setup_puts_the_models_where_env_says(checkout: Checkout, quote: str) -> None:
    elsewhere = checkout.tmp / "elsewhere"
    checkout.configure(f"MODELS_DIR={quote}{elsewhere}{quote}")
    checkout.ring("setup")
    assert_models(elsewhere)
    assert not (checkout.root / "models").exists()
    fetched = checkout.calls("curl")
    assert "have  clip_vision_int8.onnx" in checkout.ring("setup").stdout  # its checksum passes
    assert checkout.calls("curl") == fetched


def test_a_models_folder_named_in_the_shell_wins_over_env(checkout: Checkout) -> None:
    checkout.configure(f"MODELS_DIR={checkout.tmp / 'from-env'}")
    shell = checkout.tmp / "from-shell"  # compose mounts this one, so the models belong there
    result = checkout.run(checkout.root / LAUNCHER, "setup", MODELS_DIR=str(shell))
    assert result.returncode == 0, result.stderr
    assert_models(shell)


@pytest.mark.parametrize(
    "command", ["login", "start", "restart", "update", "backup", "restore", "uninstall"]
)
def test_nothing_runs_without_env(checkout: Checkout, command: str) -> None:
    result = checkout.run(checkout.root / LAUNCHER, command)
    assert result.returncode != 0
    assert "./openringdetector.sh setup" in result.stderr
    assert checkout.log.read_text() == ""


def test_login_and_start_run_compose(checkout: Checkout) -> None:
    checkout.configure("WEB_PORT='8088'")
    checkout.ring("login")
    assert (checkout.root / "tokens").is_dir()
    started = checkout.ring("start")
    assert checkout.calls("docker") == [
        "docker compose run --rm --no-deps worker auth",
        "docker compose up -d",
    ]
    assert "http://localhost:8088\n" in started.stdout


def test_a_backup_is_the_database_dump_and_only_the_owner_reads_it(checkout: Checkout) -> None:
    checkout.configure()
    checkout.ring("backup")
    (dump,) = (checkout.root / "backups").iterdir()
    assert dump.suffix == ".dump"
    assert dump.read_text() == PAYLOAD
    assert dump.stat().st_mode & 0o077 == 0


def test_a_failed_backup_leaves_no_file(checkout: Checkout) -> None:
    checkout.configure()
    result = checkout.run(checkout.root / LAUNCHER, "backup", FAKE_FAIL="pg_dump")
    assert result.returncode != 0
    assert list((checkout.root / "backups").iterdir()) == []


@pytest.mark.parametrize("command", ["restore", "uninstall"])
def test_what_destroys_data_wants_a_yes(checkout: Checkout, command: str) -> None:
    checkout.configure()
    (checkout.tmp / "old.dump").write_text(PAYLOAD)
    result = checkout.run(checkout.root / LAUNCHER, command, "old.dump", stdin="y\n")
    assert result.returncode != 0
    assert "Nothing changed" in result.stderr
    assert checkout.calls("docker") == []


def test_restore_replaces_the_database_and_starts_the_app_again(checkout: Checkout) -> None:
    checkout.configure()
    (checkout.tmp / "old.dump").write_text(PAYLOAD)  # named from where the owner stands
    checkout.ring("restore", "old.dump", stdin="yes\n")
    calls = checkout.calls("docker")
    steps = ("stop worker api", "pg_restore --list", "dropdb", "--exit-on-error")
    order = [next(i for i, call in enumerate(calls) if step in call) for step in steps]
    assert order == sorted(order)
    assert calls[-1] == "docker compose up -d"


def test_a_failed_restore_leaves_the_app_stopped(checkout: Checkout) -> None:
    checkout.configure()
    (checkout.tmp / "old.dump").write_text(PAYLOAD)
    result = checkout.run(
        checkout.root / LAUNCHER, "restore", "old.dump", stdin="yes\n", FAKE_FAIL="--exit-on-error"
    )
    assert result.returncode != 0
    assert "docker compose up -d" not in checkout.calls("docker")


def test_an_unreadable_backup_is_refused_before_anything_is_dropped(checkout: Checkout) -> None:
    checkout.configure()
    (checkout.tmp / "old.dump").write_text("not a dump")
    result = checkout.run(
        checkout.root / LAUNCHER, "restore", "old.dump", stdin="yes\n", FAKE_FAIL="--list"
    )
    assert result.returncode != 0
    assert not any("dropdb" in call for call in checkout.calls("docker"))


def test_uninstall_removes_containers_images_and_volumes_but_keeps_the_files(
    checkout: Checkout,
) -> None:
    checkout.configure()
    checkout.ring("setup")
    checkout.ring("uninstall", stdin="yes\n")
    assert checkout.calls("docker")[-1] == "docker compose down -v --rmi all"
    assert (checkout.root / ".env").is_file()
    assert_models(checkout.root / "models")


def env_of(root: Path) -> dict[str, str]:
    lines = (root / ".env").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def test_install_in_a_clone_makes_secrets_builds_and_starts(checkout: Checkout) -> None:
    result = checkout.run(checkout.root / INSTALLER)
    assert result.returncode == 0, result.stderr
    env = env_of(checkout.root)
    for name, length in (("DB_PASSWORD", 48), ("API_TOKEN", 48), ("NTFY_TOPIC", 32)):
        assert re.fullmatch(f"[0-9a-f]{{{length}}}", env[name]), name
        assert env[name] not in result.stdout, "a secret was printed"
    assert (checkout.root / ".env").stat().st_mode & 0o077 == 0
    calls = checkout.calls("docker")
    assert "docker compose build" in calls
    assert calls[-1] == "docker compose up -d"
    assert_models(checkout.root / "models")


def test_install_keeps_an_env_that_is_there(checkout: Checkout) -> None:
    mine = "DB_PASSWORD=mine\nAPI_TOKEN=\n"
    (checkout.root / ".env").write_text(mine)
    result = checkout.run(checkout.root / INSTALLER)
    assert result.returncode == 0, result.stderr
    assert (checkout.root / ".env").read_text() == mine


def test_the_one_line_install_clones_first(checkout: Checkout) -> None:
    result = checkout.run(
        "bash",
        stdin=(checkout.root / INSTALLER).read_text(),
        FAKE_REPO=str(checkout.root),
    )
    assert result.returncode == 0, result.stderr
    (clone,) = checkout.calls("git")
    assert clone.startswith("git clone --branch main https://github.com/")
    assert env_of(checkout.tmp / "openringdetector")["DB_PASSWORD"]


def test_install_stops_when_docker_cannot_be_reached(checkout: Checkout) -> None:
    result = checkout.run(checkout.root / INSTALLER, FAKE_FAIL="info")
    assert result.returncode != 0
    assert "Docker" in result.stderr
    assert not (checkout.root / ".env").exists()


def test_a_download_with_the_wrong_checksum_is_thrown_away(checkout: Checkout) -> None:
    result = checkout.run(
        "bash", checkout.root / "scripts/download_models.sh", FAKE_DOWNLOAD="not the model"
    )
    assert result.returncode != 0
    assert "checksum" in result.stderr
    assert checkout.calls("curl")
    assert list((checkout.root / "models").iterdir()) == []  # no model and no .part
    assert checkout.calls("docker") == []


@pytest.mark.parametrize(
    ("line", "code"),
    [("CVE-2025-0001", 2), ("CVE-2025-0001 #", 2), ("CVE-2025-0001 # not reachable here", 0)],
    ids=["no-reason", "empty-reason", "reason"],
)
def test_the_scan_gate_wants_a_reason_for_every_exception(
    checkout: Checkout, line: str, code: int
) -> None:
    allowlist = checkout.tmp / "allowlist.txt"
    allowlist.write_text(f"# a comment\n\n{line}\n")
    gate = ROOT / "scripts/release/trivy_gate.sh"
    result = checkout.run("bash", gate, "--allowlist", allowlist, "image", "some:image")
    assert result.returncode == code, result.stderr
    assert bool(checkout.calls("trivy")) == (code == 0)
    assert ("reason" in result.stderr) == (code == 2)


IMAGES = ("app", "gpu", "web", "postgres")
BUILD_PUSH = "scripts/build-push.sh"


def release_tags(name: str, version: str) -> list[str]:
    image = f"davidamacey/openringdetector-{name}"
    return [f"{image}:{version}", f"{image}:latest"]


def built(checkout: Checkout) -> list[str]:
    return [call for call in checkout.calls("docker") if call.startswith("docker build ")]


def pushed(checkout: Checkout) -> list[str]:
    calls = checkout.calls("docker")
    return [call.split()[-1] for call in calls if call.startswith("docker push ")]


def test_build_push_builds_scans_and_then_pushes_the_four_images(checkout: Checkout) -> None:
    result = checkout.run(checkout.root / BUILD_PUSH)
    assert result.returncode == 0, result.stderr
    version = (ROOT / "VERSION").read_text().strip()
    builds = built(checkout)
    assert len(builds) == len(IMAGES)
    for name, call in zip(IMAGES, builds, strict=True):
        assert all(f"--tag {tag} " in call for tag in release_tags(name, version)), call
    scans = [call.split()[-1] for call in checkout.calls("trivy")]
    assert scans == [release_tags(name, version)[0] for name in IMAGES]
    assert pushed(checkout) == [tag for name in IMAGES for tag in release_tags(name, version)]
    calls = checkout.calls("docker")
    first_push = next(i for i, call in enumerate(calls) if call.startswith("docker push "))
    assert all(calls.index(call) < first_push for call in builds)
    assert sum("--pull never" in call for call in calls) == 2  # what app and gpu hold


def test_the_gpu_image_is_built_as_compose_builds_it(checkout: Checkout) -> None:
    result = checkout.run(checkout.root / BUILD_PUSH, "--only", "gpu", "--no-push")
    assert result.returncode == 0, result.stderr
    overlay = (ROOT / "docker-compose.gpu.yml").read_text()
    runtime = re.search(r'ORT: "([^"]+)"', overlay)
    assert runtime
    assert f"--build-arg ORT={runtime[1]} " in built(checkout)[0]


@pytest.mark.parametrize("finding", ["openringdetector-app:", "openringdetector-postgres:"])
def test_nothing_is_pushed_unless_every_image_passes_the_scan(
    checkout: Checkout, finding: str
) -> None:
    result = checkout.run(checkout.root / BUILD_PUSH, FAKE_FINDING=finding)
    assert result.returncode != 0
    assert built(checkout)
    assert pushed(checkout) == []


def test_build_push_takes_one_image_a_version_and_no_push(checkout: Checkout) -> None:
    result = checkout.run(
        checkout.root / BUILD_PUSH, "--only", "web", "--version=9.8.7", "--no-push"
    )
    assert result.returncode == 0, result.stderr
    (call,) = built(checkout)
    assert all(f"--tag {tag} " in call for tag in release_tags("web", "9.8.7"))
    assert pushed(checkout) == []


@pytest.mark.parametrize("args", [("--only", "nginx"), ("--only",), ("--all",)])
def test_build_push_refuses_what_it_does_not_know_before_building(
    checkout: Checkout, args: tuple[str, ...]
) -> None:
    result = checkout.run(checkout.root / BUILD_PUSH, *args)
    assert result.returncode != 0
    assert "ERROR" in result.stderr
    assert checkout.calls("docker") == []
