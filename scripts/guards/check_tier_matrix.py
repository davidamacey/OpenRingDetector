#!/usr/bin/env python3
"""Every test file and pytest marker belongs to a tier of ``scripts/guards/tiers.toml``.

A tier names what runs it and what it needs, so a test with no tier is a failure and not a silent
omission. Checks (no baseline; fix the file):

* every tracked test file matches a ``paths`` glob of some tier;
* every ``paths`` glob matches at least one tracked file (a stale glob fails);
* every tier has a non-empty ``description``, ``runs`` and a ``needs`` list;
* every marker registered in ``[tool.pytest.ini_options] markers`` of ``pyproject.toml`` is named by a
  tier's ``markers`` list, and every tier marker is registered.

Glob rules: ``**`` crosses directories, ``*`` does not. Pass ``--ids FILE`` to also require that every
pytest node id listed in FILE (from ``pytest --collect-only -q``) lies under some tier path.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

from _baseline import load_config, repo_root, tracked

TEST_CODE = re.compile(r"\.(py|rs|go|ts|tsx|js|jsx|mjs|java|kt|swift|sh|bats)$")
TEST_PATH = re.compile(r"(^|/)([Tt]ests?|__tests__|e2e|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$")


def glob_re(pattern: str) -> re.Pattern[str]:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(f"^{out}$")


def registered_markers(root: Path) -> set[str]:
    path = root / "pyproject.toml"
    if not path.exists():
        return set()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw = data.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("markers", [])
    return {m.split(":")[0].strip() for m in raw if m.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--ids", type=Path, default=None)
    args = parser.parse_args()
    root = repo_root()
    files = tracked(root, load_config(root))
    tests = [f for f in files if TEST_PATH.search(f) and TEST_CODE.search(f)]
    matrix = root / "scripts/guards/tiers.toml"
    if not matrix.exists():
        if tests:
            sys.stderr.write("ERROR: scripts/guards/tiers.toml is missing but the repo has tests\n")
            return 1
        return 0
    tiers = tomllib.loads(matrix.read_text(encoding="utf-8")).get("tier", {})
    errors: list[str] = []
    globs: dict[str, list[re.Pattern[str]]] = {}
    tier_markers: set[str] = set()
    for name, tier in tiers.items():
        for field in ("description", "runs"):
            if not str(tier.get(field, "")).strip():
                errors.append(f"tier {name}: `{field}` is empty (say what runs it)")
        if "needs" not in tier:
            errors.append(f"tier {name}: no `needs` list (use [] when it needs nothing)")
        globs[name] = [glob_re(p) for p in tier.get("paths", [])]
        tier_markers |= set(tier.get("markers", []))
        for pattern, rx in zip(tier.get("paths", []), globs[name]):
            if not any(rx.match(f) for f in files):
                errors.append(f"tier {name}: path {pattern!r} matches no tracked file (stale)")
    errors += [
        f"{t}: test file belongs to no tier"
        for t in tests
        if not any(rx.match(t) for rxs in globs.values() for rx in rxs)
    ]
    marks = registered_markers(root)
    errors += [
        f"marker {m!r} is registered in pyproject.toml but no tier names it" for m in sorted(marks - tier_markers)
    ]
    errors += [f"tier marker {m!r} is not registered in pyproject.toml" for m in sorted(tier_markers - marks)]
    if args.ids:
        for line in args.ids.read_text(encoding="utf-8").splitlines():
            path = line.split("::")[0].strip()
            if "::" in line and not any(rx.match(path) for rxs in globs.values() for rx in rxs):
                errors.append(f"{line.strip()}: collected test belongs to no tier")
    if errors:
        sys.stderr.write("ERROR: the tier matrix does not cover the tests\n")
        sys.stderr.writelines(f"  {e}\n" for e in sorted(set(errors)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
