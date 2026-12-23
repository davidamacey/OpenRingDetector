#!/usr/bin/env python3
"""Suppression comments per file may not grow (noqa, type ignore, eslint-disable, svelte-ignore, allow).

A suppression silences a rule. Each one needs a reason in words, and the count only falls. Counted per
file: Python noqa, type-ignore and nosec comments; TypeScript, JavaScript and Svelte
``eslint-disable`` ``@ts-ignore`` ``@ts-expect-error`` ``svelte-ignore``; Rust ``#[allow(``; shell
``# shellcheck disable``. Rust ``#[expect(lint, reason = "...")]`` is the allowed form and is not counted.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from _baseline import Spec, read_text, run, tracked

RULES = [
    (re.compile(r"\.pyi?$"), re.compile(r"#\s*(noqa|type:\s*ignore|pyright:\s*ignore|nosec)\b")),
    (
        re.compile(r"\.(ts|tsx|js|jsx|mjs|svelte)$"),
        re.compile(r"eslint-disable|@ts-ignore|@ts-expect-error|svelte-ignore|@ts-nocheck"),
    ),
    (re.compile(r"\.rs$"), re.compile(r"#!?\[allow\(")),
    (re.compile(r"\.sh$"), re.compile(r"#\s*shellcheck\s+disable")),
]


def scan(root: Path, cfg: dict):
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in tracked(root, cfg):
        pattern = next((rx for ext, rx in RULES if ext.search(rel)), None)
        if pattern is None:
            continue
        text = read_text(root, rel)
        if text is None:
            broken.append(rel)
            continue
        hits = sum(1 for line in text.splitlines() if pattern.search(line))
        if hits:
            found[rel] = hits
    return {"suppressions": found}, broken


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("suppressions", "suppression(s)")], scan))
