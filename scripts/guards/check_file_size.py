#!/usr/bin/env python3
"""File size by concern: warn from 700 lines, fail over 1000 (code) or 1500 (tests); instruction files over 400.

Split an oversize file along its responsibilities, moving code verbatim first. Never collapse lines or
delete comments to get under the cap. A cohesive file over the cap may keep a baseline line whose
reason starts with ``cohesive:``. Scripts and shell are out of scope by default. Override the numbers
in ``scripts/guards/guards.toml`` under ``[file_size]`` (``warn``, ``code_max``, ``test_max``,
``instruction_max``, ``out_of_scope`` regexes).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from _baseline import Spec, read_text, run, tracked

CODE_EXT = re.compile(r"\.(py|ts|tsx|js|jsx|svelte|rs|go|java|kt|swift|c|cc|cpp|h|hpp)$")
TEST_PATH = re.compile(r"(^|/)([Tt]ests?|__tests__|e2e|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$")
INSTRUCTION = re.compile(r"(^|/)(CLAUDE|AGENTS)\.md$")
OUT_OF_SCOPE = [r"(^|/)scripts/", r"\.sh$"]


def scan(root: Path, cfg: dict):
    c = cfg.get("file_size", {})
    warn, code_max = c.get("warn", 700), c.get("code_max", 1000)
    test_max, instr_max = c.get("test_max", 1500), c.get("instruction_max", 400)
    skip = [re.compile(p) for p in c.get("out_of_scope", OUT_OF_SCOPE)]
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in tracked(root, cfg):
        is_instr = bool(INSTRUCTION.search(rel))
        if not (is_instr or CODE_EXT.search(rel)) or any(rx.search(rel) for rx in skip):
            continue
        text = read_text(root, rel)
        if text is None:
            broken.append(rel)
            continue
        lines = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
        cap = instr_max if is_instr else test_max if TEST_PATH.search(rel) else code_max
        if lines > cap:
            found[rel] = lines
        elif lines > warn and not is_instr:
            sys.stderr.write(f"warning: {rel} has {lines} lines (warn from {warn}); split by concern\n")
    return {"file_size": found}, broken


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("file_size", "lines")], scan))
