"""Shared core of the ratchet guards: tracked files, config, baselines, the CLI.

A baseline file holds the violations that existed when a guard landed. Each line is
``key<TAB>value<TAB>reason``; ``value`` is an integer (a line count, a score, a count). A guard fails when

* a violation is not in the baseline (new debt),
* a violation's value grew past its recorded value (the debt got worse),
* a recorded value is higher than reality (loosened: run ``--tighten``), or
* a baseline entry has no violation left (stale: run ``--tighten``).

So a baseline can only shrink. ``--tighten`` lowers values and drops stale lines; it never adds a
line and never raises a value. ``--init-baseline`` writes today's findings once, on adoption.

Config (optional): ``scripts/guards/guards.toml``. ``[scope] exclude = ["^vendor/"]`` lists path
regexes that every guard skips; a guard may read its own table (``[file_size]``).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

GUARD_DIR = "scripts/guards"
ADOPTED_REASON = "adopted: existed when the guard landed; fix and run --tighten"


@dataclass(frozen=True)
class Spec:
    """One baseline: ``name`` is the file stem under ``scripts/guards/baselines/``."""

    name: str
    unit: str


@dataclass(frozen=True)
class Entry:
    value: int
    reason: str


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        sys.stderr.write("ERROR: not inside a git repository\n")
        raise SystemExit(2)
    return Path(out.stdout.strip())


def load_config(root: Path) -> dict:
    path = root / GUARD_DIR / "guards.toml"
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def tracked(root: Path, cfg: dict | None = None) -> list[str]:
    """Tracked files that exist on disk and are not excluded by ``[scope] exclude``."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout.decode(
        "utf-8", "surrogateescape"
    )
    skip = [re.compile(p) for p in ((cfg or {}).get("scope", {}).get("exclude", []))]
    files = []
    for rel in out.split("\0"):
        if not rel or any(rx.search(rel) for rx in skip):
            continue
        if (root / rel).is_file():
            files.append(rel)
    return files


def read_text(root: Path, rel: str) -> str | None:
    """File text, or None when it is binary or unreadable (the caller decides what that means)."""
    try:
        return (root / rel).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def load(path: Path) -> dict[str, Entry]:
    """Parse a baseline; a missing file is empty. Raises ValueError on a bad line."""
    if not path.exists():
        return {}
    entries: dict[str, Entry] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 3 or not parts[0] or not parts[2].strip():
            raise ValueError(f'{path}:{lineno}: expected "key<TAB>value<TAB>reason": {raw!r}')
        try:
            value = int(parts[1])
        except ValueError:
            raise ValueError(f"{path}:{lineno}: value must be an integer: {parts[1]!r}") from None
        if parts[0] in entries:
            raise ValueError(f"{path}:{lineno}: duplicate key {parts[0]!r}")
        entries[parts[0]] = Entry(value, parts[2].strip())
    return entries


def compare(current: dict[str, int], baseline: dict[str, Entry], unit: str) -> list[str]:
    errors = []
    for key in sorted(current):
        value = current[key]
        if key not in baseline:
            errors.append(f"{key}: {value} {unit} (new violation, not in the baseline)")
        elif value > baseline[key].value:
            errors.append(f"{key}: {value} {unit} grew past the baseline {baseline[key].value}")
        elif value < baseline[key].value:
            errors.append(
                f"{key}: {value} {unit} is below the baseline {baseline[key].value}; "
                "lower it (run the guard with --tighten)"
            )
    errors.extend(
        f"{key}: stale baseline entry, no violation left (delete the line or run --tighten)"
        for key in sorted(baseline)
        if key not in current
    )
    return errors


def tighten(path: Path, current: dict[str, int], baseline: dict[str, Entry]) -> int:
    changed = 0
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split("\t")
        if len(parts) == 3 and parts[0] in baseline:
            key = parts[0]
            if key not in current:
                changed += 1
                continue
            if current[key] < baseline[key].value:
                parts[1] = str(current[key])
                raw = "\t".join(parts)
                changed += 1
        lines.append(raw)
    path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return changed


def init_baseline(path: Path, current: dict[str, int]) -> None:
    header = "# key<TAB>value<TAB>reason. May only shrink: fix, then run the guard with --tighten.\n"
    body = "".join(f"{k}\t{v}\t{ADOPTED_REASON}\n" for k, v in sorted(current.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + body, encoding="utf-8")


def run(
    doc: str,
    specs: list[Spec],
    scan: Callable[[Path, dict], tuple[dict[str, dict[str, int]], list[str]]],
    argv: list[str] | None = None,
) -> int:
    """The shared ``main``. ``scan(root, cfg)`` returns ``({spec name: {key: value}}, broken files)``."""
    parser = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    parser.add_argument("--root", type=Path, default=None, help="repository root (default: git)")
    parser.add_argument("--baseline-dir", type=Path, default=None, help="default: scripts/guards/baselines")
    parser.add_argument("--tighten", action="store_true", help="lower values, drop stale lines")
    parser.add_argument("--init-baseline", action="store_true", help="write today's findings (adoption)")
    parser.add_argument("--empty", action="store_true", help="ignore the baselines (audit the true state)")
    args = parser.parse_args(argv)

    root = args.root or repo_root()
    cfg = load_config(root)
    base_dir = args.baseline_dir or root / GUARD_DIR / "baselines"
    found, broken = scan(root, cfg)
    errors = [f"{rel}: could not be read or parsed (a guard that cannot scan fails closed)" for rel in broken]

    for spec in specs:
        path = base_dir / f"{spec.name}.txt"
        current = found.get(spec.name, {})
        if args.init_baseline:
            if load(path):
                errors.append(f"{path}: not empty; --init-baseline only writes a new baseline")
            else:
                init_baseline(path, current)
                sys.stderr.write(f"{spec.name}: baseline written, {len(current)} line(s)\n")
            continue
        try:
            baseline = {} if args.empty else load(path)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        spec_errors = compare(current, baseline, spec.unit)
        if args.tighten and not args.empty:
            changed = tighten(path, current, baseline) if path.exists() else 0
            sys.stderr.write(f"{spec.name}: tightened {changed} line(s)\n")
            spec_errors = [e for e in spec_errors if "new violation" in e or "grew past" in e]
        errors += [f"[{spec.name}] {e}" for e in spec_errors]
    if errors:
        sys.stderr.write(f"ERROR: {doc.strip().splitlines()[0]}\n")
        for e in errors:
            sys.stderr.write(f"  {e}\n")
        return 1
    return 0


def matches(rx: re.Pattern[str], rel: str) -> bool:
    return rx.search(rel) is not None
