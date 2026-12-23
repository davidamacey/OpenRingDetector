#!/usr/bin/env python3
"""Docs name only links, environment variables and routes that exist.

Over every tracked Markdown file (scope with ``--docs PATH ...``):

* a relative link or image target resolves to a tracked file or directory (anchors are not checked);
* an environment variable in backticks that starts with a configured prefix (``--env-prefix APP_``,
  repeatable, or ``[docs_vs_code] env_prefixes`` in ``guards.toml``) is read by some non-Markdown file;
* a route in backticks such as ``GET /items/{id}`` or ``/items`` exists in the OpenAPI file given by
  ``--openapi PATH`` (JSON) when that option is set, or is a whole-segment prefix of one (``/v1``
  naming a group of routes). ``[docs_vs_code] route_prefixes`` (for example ``["/api", "/v1"]``)
  limits which backticked paths count as routes, so a container path such as ``/models`` is not one.

Links that resolve into a directory listed in ``[docs_vs_code] out_of_scope`` (path prefixes such as
``docs/archive/``, for example an archive that is not kept in the repo) are not checked.

Plan and history files (``docs/design/``, ``CHANGELOG.md``) may name things they will add; their links are still
checked. Names outside those scopes that no code reads are errors. Exit 1 on any problem.

A route that is real but not in the OpenAPI file (the Swagger page) is listed in
``baselines/docs_routes.txt`` as ``<doc>::<route>``, its count and why. The list only shrinks.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from _baseline import GUARD_DIR, compare, load, load_config, read_text, repo_root, tracked

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^(```|~~~)")
PLANS = re.compile(r"(^|/)(design|plans?|research|releases?)/|(^|/)CHANGELOG\.md$")
ROUTE = re.compile(r"`(?:(GET|POST|PUT|PATCH|DELETE)\s+)?(/[A-Za-z0-9_\-./{}]*)`")


def doc_lines(text: str) -> Iterator[tuple[int, str, bool]]:
    fenced = False
    for n, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        yield n, line, fenced


def openapi_paths(path: Path) -> set[str]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    return {re.sub(r"\{[^}]*\}", "{}", p) for p in spec.get("paths", {})}


def missing_routes(line: str, routes: set[str], prefixes: tuple[str, ...]) -> list[str]:
    """Backticked routes on the line that are neither an OpenAPI path nor a prefix of one."""
    out = []
    for _method, route in ROUTE.findall(line):
        if prefixes and not any(route == p or route.startswith(p.rstrip("/") + "/") for p in prefixes):
            continue
        shape = re.sub(r"\{[^}]*\}", "{}", route.rstrip("/") or "/")
        if shape not in routes and not any(r.startswith(shape + "/") for r in routes):
            out.append(route)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--docs", nargs="*", default=None, help="Markdown files or directories")
    parser.add_argument("--env-prefix", action="append", default=None)
    parser.add_argument("--openapi", type=Path, default=None)
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config(root)
    out_of_scope = tuple(p.rstrip("/") + "/" for p in cfg.get("docs_vs_code", {}).get("out_of_scope", []))
    prefixes = args.env_prefix or cfg.get("docs_vs_code", {}).get("env_prefixes", [])
    files = tracked(root, cfg)
    # The scope says which files are scanned; a link may point at any tracked file.
    every = tracked(root)
    tracked_set = set(every)
    dirs = {p for f in every for p in map(str, Path(f).parents)}
    scope = [Path(d) for d in (args.docs or [])]
    docs = [
        f
        for f in files
        if f.endswith(".md") and (not scope or any(Path(f) == s or s in Path(f).parents for s in scope))
    ]
    code = "\n".join(t for f in files if not f.endswith(".md") and (t := read_text(root, f)))
    routes = openapi_paths(args.openapi) if args.openapi else None
    route_prefixes = tuple(cfg.get("docs_vs_code", {}).get("route_prefixes", []))
    alternatives = "|".join(map(re.escape, prefixes))
    env_rx = re.compile(rf"`((?:{alternatives})[A-Z0-9_]+)`") if prefixes else None
    errors: list[str] = []
    unknown: dict[str, int] = {}
    for rel in docs:
        text = read_text(root, rel)
        if text is None:
            errors.append(f"{rel}: cannot be read")
            continue
        plan = bool(PLANS.search(rel))
        for n, line, fenced in doc_lines(text):
            if not fenced:
                for target in LINK.findall(line):
                    target = target.split("#")[0]
                    if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("/"):
                        continue
                    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(rel), target))
                    if (resolved + "/").startswith(out_of_scope):
                        continue
                    if resolved not in tracked_set and resolved.rstrip("/") not in dirs:
                        errors.append(f"{rel}:{n}: link {target!r} does not resolve")
            if plan or fenced:
                continue
            if env_rx:
                errors += [
                    f"{rel}:{n}: {var} is read by no code"
                    for var in env_rx.findall(line)
                    if not re.search(rf"\b{re.escape(var)}\b", code)
                ]
            if routes is not None:
                for route in missing_routes(line, routes, route_prefixes):
                    unknown[f"{rel}::{route}"] = unknown.get(f"{rel}::{route}", 0) + 1
    if routes is not None:
        baseline = load(root / GUARD_DIR / "baselines" / "docs_routes.txt")
        # With --docs only some files are read, so only their entries can be judged.
        baseline = {k: v for k, v in baseline.items() if not scope or k.split("::")[0] in docs}
        errors += compare(unknown, baseline, "mention(s) of a route that is not in the OpenAPI file")
    if errors:
        sys.stderr.write("ERROR: docs name something the code does not have\n")
        sys.stderr.writelines(f"  {e}\n" for e in errors)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
