#!/usr/bin/env python3
"""Per-function complexity (C901 above 15) and broad-except (BLE001) per file may not grow.

Ruff runs with ``--isolated`` so a per-file ignore cannot hide a finding, and it runs from the project
venv (``.venv/bin/ruff``, ``venv/bin/ruff``, else ``ruff`` on PATH) so the version is the pinned one.
Keys: ``path::function`` (value = McCabe score) and ``path`` (value = broad handlers). Set the limit in
``guards.toml`` under ``[ruff_ratchet] max_complexity``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from _baseline import Spec, run, tracked

CHUNK = 400


def ruff_bin(root: Path) -> str | None:
    for cand in (root / ".venv/bin/ruff", root / "venv/bin/ruff"):
        if cand.exists():
            return str(cand)
    return shutil.which("ruff")


def ruff_json(binary: str, root: Path, select: str, extra: list[str], files: list[str]) -> list[dict]:
    out: list[dict] = []
    for i in range(0, len(files), CHUNK):
        cmd = [binary, "check", "--isolated", "--select", select, "--output-format", "json", "--no-cache"]
        proc = subprocess.run(
            [*cmd, *extra, "--", *files[i : i + CHUNK]], cwd=root, capture_output=True, text=True, check=False
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip() or "ruff failed")
        out += json.loads(proc.stdout or "[]")
    return out


def scan(root: Path, cfg: dict):
    files = [f for f in tracked(root, cfg) if f.endswith(".py")]
    complexity: dict[str, int] = {}
    broad: dict[str, int] = {}
    if not files:
        return {"complexity": complexity, "broad_except": broad}, []
    binary = ruff_bin(root)
    if binary is None:
        sys.stderr.write("ERROR: ruff not found (install it in .venv)\n")
        raise SystemExit(2)
    limit = cfg.get("ruff_ratchet", {}).get("max_complexity", 15)
    try:
        cplx = ruff_json(binary, root, "C901", ["--config", f"lint.mccabe.max-complexity={limit}"], files)
        bles = ruff_json(binary, root, "BLE001,S110,S112", [], files)
    except (RuntimeError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        raise SystemExit(2) from exc
    seen: dict[str, int] = {}
    for item in cplx:
        rel = str(Path(item["filename"]).resolve().relative_to(root.resolve()))
        match = re.match(r"`([^`]+)` is too complex \((\d+) >", item["message"])
        if not match:
            continue
        key = f"{rel}::{match.group(1)}"
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}#{seen[key]}"
        complexity[key] = int(match.group(2))
    for item in bles:
        rel = str(Path(item["filename"]).resolve().relative_to(root.resolve()))
        broad[rel] = broad.get(rel, 0) + 1
    return {"complexity": complexity, "broad_except": broad}, []


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("complexity", "CC"), Spec("broad_except", "handler(s)")], scan))
