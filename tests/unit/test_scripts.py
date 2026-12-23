"""The shell scripts, run for real with `docker`, `curl`, `sha256sum` and `trivy` faked."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
FAKEBIN = Path(__file__).parent / "fakebin"
PAYLOAD = "what a model file holds"
MODELS = ("clip_vision_int8.onnx", "clip_text_int8.onnx", "clip_tokenizer.json", "yolo26s.onnx")


class Checkout:
    """A copy of what `./ring` uses: it works in its own folder, so the repo's is never run."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "checkout"
        for name in ("ring", ".env.example", "docker-compose.yml", "scripts/download_models.sh"):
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

    def run(self, *command: str | Path, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(part) for part in command],
            cwd=self.tmp,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def ring(self, command: str) -> subprocess.CompletedProcess[str]:
        result = self.run(self.root / "ring", command)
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
    result = checkout.run(checkout.root / "ring", "setup", MODELS_DIR=str(shell))
    assert result.returncode == 0, result.stderr
    assert_models(shell)


@pytest.mark.parametrize("command", ["login", "start", "restart", "update"])
def test_nothing_runs_without_env(checkout: Checkout, command: str) -> None:
    result = checkout.run(checkout.root / "ring", command)
    assert result.returncode != 0
    assert "./ring setup" in result.stderr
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
