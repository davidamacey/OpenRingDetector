#!/usr/bin/env python3
"""A comment that cites a repo file cites one that exists.

A comment such as "see docs/design/plan.md" goes stale when the document is renamed or removed, and then points
a reader at nothing. This reads the comment text of Rust, TypeScript, JavaScript, Svelte, Python, shell, YAML
and TOML files and fails on a cited path that starts with one of the configured top-level directories and is
not a tracked file, looked up from the repo root and from every directory above the citing file. Globs,
``<placeholders>`` and URLs are not paths and are skipped.

Config (``scripts/guards/guards.toml``)::

    [cited_paths]
    roots = ["docs", "scripts"]          # top-level directories whose files may be cited (default shown)
    out_of_scope = ["docs/archive/"]     # cited paths under these prefixes are not checked

Findings live in ``baselines/cited_paths.txt`` and can only shrink.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from _baseline import Spec, read_text, run, tracked

SOURCE = re.compile(r"\.(rs|ts|mjs|js|svelte|py|sh|ya?ml|toml)$")
COMMENT = re.compile(r"(?://[/!]?|#|<!--|/\*|\*)\s*(.*)")
DEFAULT_ROOTS = ["docs", "scripts"]
EXTENSIONS = "py|sh|md|mdx|mjs|yml|yaml|json|toml|ts|js|svelte|rs|txt|csv|tsv"


def citation_pattern(roots: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(map(re.escape, roots))
    return re.compile(rf"(?<![\w/.\-:~<>{{}}$*])((?:{alternatives})/[\w./\-]*[\w\-]\.(?:{EXTENSIONS}))\b")


def comment_text(line: str) -> str | None:
    """The comment part of a source line, or None when the line has none."""
    stripped = line.strip()
    if stripped.startswith(("//", "#", "*", "/*", "<!--")):
        m = COMMENT.match(stripped)
        return m.group(1) if m else None
    for marker in (" // ", " # "):
        if marker in line:
            return line.split(marker, 1)[1]
    return None


def cited_exists(exists: set[str], rel: str, cited: str) -> bool:
    bases = ["", *(f"{p}/" for p in map(str, Path(rel).parents) if p != ".")]
    return any(f"{b}{cited}" in exists for b in bases)


def scan(root: Path, cfg: dict[str, Any]) -> tuple[dict[str, dict[str, int]], list[str]]:
    section = cfg.get("cited_paths", {})
    citation = citation_pattern(section.get("roots", DEFAULT_ROOTS))
    skip = tuple(section.get("out_of_scope", []))
    files = tracked(root, cfg)
    # The scope says which files are scanned; a citation may point at any tracked file.
    exists = set(tracked(root))
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in files:
        if not SOURCE.search(rel):
            continue
        text = read_text(root, rel)
        if text is None:
            broken.append(rel)
            continue
        hits = 0
        for line in text.splitlines():
            comment = comment_text(line)
            if not comment:
                continue
            hits += sum(
                1
                for cited in citation.findall(comment)
                if not cited_exists(exists, rel, cited) and not cited.startswith(skip)
            )
        if hits:
            found[rel] = hits
    return {"cited_paths": found}, broken


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("cited_paths", "missing citation(s)")], scan))
