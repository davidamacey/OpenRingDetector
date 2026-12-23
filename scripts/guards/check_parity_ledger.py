#!/usr/bin/env python3
"""A deleted or renamed test needs a row in the parity ledger.

Compares the test ids of every changed test file at ``--base`` with the same files at the head and fails
for an id that is gone and has no ledger row. Test ids: Python ``path::Class.test_name``, Rust
``path::fn_name`` after ``#[test]``, TypeScript and JavaScript ``path::title`` of ``it(`` and ``test(``.

Ledger: ``tests/parity/ledger/*.tsv`` (or ``Tests/``, whichever test folder the repo has), one row per line, ``<test id><TAB><replacement id or reason>``;
``#`` lines are comments. The ledger is read at the head, so the commit that deletes a test carries its row.

Modes: default is the staged change against HEAD (the commit hook). In CI use
``--base origin/main --head HEAD``. Exits at once when no test file changed.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

from _baseline import repo_root

TEST_PATH = re.compile(r"(^|/)([Tt]ests?|__tests__|e2e|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$")
RUST_TEST = re.compile(r"#\[(?:tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:async\s+)?fn\s+(\w+)")
JS_TEST = re.compile(r"""\b(?:it|test)\(\s*(['"`])(.+?)\1""")


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def blob(root: Path, ref: str | None, rel: str) -> str | None:
    """File text at ``ref`` (None means the index); None when the file is absent there."""
    out = git(root, "show", f"{ref}:{rel}" if ref else f":{rel}")
    return out.stdout if out.returncode == 0 else None


def python_ids(rel: str, text: str) -> set[str]:
    ids: set[str] = set()

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                walk(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                ids.add(f"{rel}::{prefix}{node.name}")

    walk(ast.parse(text).body, "")
    return ids


def test_ids(rel: str, text: str) -> set[str]:
    if rel.endswith(".py"):
        return python_ids(rel, text)
    if rel.endswith(".rs"):
        return {f"{rel}::{m}" for m in RUST_TEST.findall(text)}
    if re.search(r"\.(ts|tsx|js|jsx|mjs)$", rel):
        return {f"{rel}::{m[1]}" for m in JS_TEST.findall(text)}
    return set()


def ledger_ids(root: Path, head: str | None) -> set[str]:
    listing = git(root, "ls-tree", "-r", "--name-only", head) if head else git(root, "ls-files")
    ids: set[str] = set()
    for rel in listing.stdout.splitlines():
        if re.search(r"(^|/)parity/ledger/[^/]+\.tsv$", rel):
            for line in (blob(root, head, rel) or "").splitlines():
                if line.strip() and not line.startswith("#"):
                    ids.add(line.split("\t")[0])
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--head", default=None, help="a ref; default is the index (staged change)")
    args = parser.parse_args()
    root = repo_root()
    diff = git(root, "diff", "--no-renames", "--name-only", args.base, *([args.head] if args.head else ["--cached"]))
    if diff.returncode != 0:
        sys.stderr.write(f"ERROR: git diff failed: {diff.stderr.strip()}\n")
        return 2
    changed = [f for f in diff.stdout.splitlines() if TEST_PATH.search(f)]
    if not changed:
        return 0
    ledger = ledger_ids(root, args.head)
    errors = []
    for rel in changed:
        old = blob(root, args.base, rel)
        if old is None:
            continue
        new = blob(root, args.head, rel)
        try:
            gone = test_ids(rel, old) - (test_ids(rel, new) if new is not None else set())
        except SyntaxError:
            errors.append(f"{rel}: does not parse at the head or base (fails closed)")
            continue
        errors += [
            f"{tid}: test removed or renamed with no row in <tests folder>/parity/ledger/*.tsv"
            for tid in sorted(gone)
            if tid not in ledger
        ]
    if errors:
        sys.stderr.write("ERROR: a deleted or renamed test needs a parity ledger row\n")
        sys.stderr.writelines(f"  {e}\n" for e in errors)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
