#!/usr/bin/env python3
"""Skipped, ignored and expected-fail tests only fall in number.

Counted per file: Python ``skip`` ``skipif`` ``xfail`` ``pytest.skip(`` ``unittest.skip``; Rust
``#[ignore]``; TypeScript and JavaScript ``.skip(`` ``xit(`` ``xdescribe(`` ``.todo(``. A skip that fires on
every host is a deleted test. A bug you cannot fix now is a tracked issue, not a silent skip.

Comments, doc comments and string contents are blanked before matching, so a marker that is only named in prose
does not count. Rust ``#[ignore]`` is counted in every ``.rs`` file, including inline ``#[cfg(test)]`` modules
in ``src/``, not only in test directories.
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path
from typing import Any

from _baseline import Spec, read_text, run, tracked

TEST_PATH = re.compile(r"(^|/)([Tt]ests?|__tests__|e2e|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$")
RULES = [
    (
        re.compile(r"\.py$"),
        re.compile(r"mark\.(skip|skipif|xfail)\b|pytest\.(skip|xfail)\(|unittest\.(skip|expectedFailure)"),
    ),
    (re.compile(r"\.rs$"), re.compile(r"#\[ignore\b")),
    (re.compile(r"\.(ts|tsx|js|jsx|mjs)$"), re.compile(r"\.skip\(|\bxit\(|\bxdescribe\(|\.todo\(")),
]


def blank_c_style(src: str) -> str:
    """Blank ``//`` and ``/* */`` comments (nested allowed) and double-quoted string contents; keep offsets."""
    out = list(src)
    n = len(src)
    i = 0

    def wipe(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        two = src[i : i + 2]
        if two == "//":
            j = src.find("\n", i)
            j = n if j == -1 else j
            wipe(i, j)
            i = j
        elif two == "/*":
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            wipe(i, j)
            i = j
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            wipe(i + 1, j)
            i = j + 1
        else:
            i += 1
    return "".join(out)


def blank_python(src: str) -> str:
    """Drop comments and string contents (docstrings included) so only code tokens remain."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src
    lines = src.splitlines(keepends=True)
    grid = [list(line) for line in lines]
    for tok in tokens:
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            continue
        (r0, c0), (r1, c1) = tok.start, tok.end
        for r in range(r0 - 1, r1):
            lo = c0 if r == r0 - 1 else 0
            hi = c1 if r == r1 - 1 else len(grid[r])
            for c in range(lo, min(hi, len(grid[r]))):
                if grid[r][c] != "\n":
                    grid[r][c] = " "
    return "".join("".join(row) for row in grid)


def code_only(rel: str, text: str) -> str:
    return blank_python(text) if rel.endswith(".py") else blank_c_style(text)


def scan(root: Path, cfg: dict[str, Any]) -> tuple[dict[str, dict[str, int]], list[str]]:
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in tracked(root, cfg):
        pattern = next((rx for ext, rx in RULES if ext.search(rel)), None)
        if pattern is None or not (TEST_PATH.search(rel) or rel.endswith(".rs")):
            continue
        text = read_text(root, rel)
        if text is None:
            broken.append(rel)
            continue
        hits = sum(1 for line in code_only(rel, text).splitlines() if pattern.search(line))
        if hits:
            found[rel] = hits
    return {"test_skips": found}, broken


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("test_skips", "skip(s)")], scan))
