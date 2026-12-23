#!/usr/bin/env python3
"""A Python test has an assertion and no early return.

A test function (name starts with ``test``) in a test file must contain an ``assert`` statement, a call to
``pytest.raises`` / ``pytest.warns`` / ``pytest.fail`` / ``pytest.approx``, or a call whose name contains
``assert`` (``self.assertEqual``, ``mock.assert_called_once``, ``_assert_valid``). A ``return`` directly in a
test body is an early exit that skips the checks. Keys: ``path::name::no-assert`` and
``path::name::early-return``. Parametrized and async tests count the same. Fixtures are skipped.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Any

from _baseline import Spec, read_text, run, tracked

TEST_FILE = re.compile(r"(^|/)[Tt]ests?/.*\.py$|(^|/)test_[^/]*\.py$|_test\.py$")
RAISERS = {"raises", "warns", "fail", "approx", "deprecated_call"}


def call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def is_fixture(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any("fixture" in ast.unparse(d) for d in fn.decorator_list)


def has_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            name = call_name(node)
            if name in RAISERS or "assert" in name.lower():
                return True
    return False


def own_returns(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def scan(root: Path, cfg: dict[str, Any]) -> tuple[dict[str, dict[str, int]], list[str]]:
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in tracked(root, cfg):
        if not TEST_FILE.search(rel):
            continue
        text = read_text(root, rel)
        try:
            tree = ast.parse(text or "")
        except SyntaxError:
            broken.append(rel)
            continue
        if text is None:
            broken.append(rel)
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                if is_fixture(node):
                    continue
                if not has_assertion(node):
                    found[f"{rel}::{node.name}::no-assert"] = 1
                if own_returns(node):
                    found[f"{rel}::{node.name}::early-return"] = 1
    return {"test_assertions": found}, broken


if __name__ == "__main__":
    sys.exit(run(__doc__, [Spec("test_assertions", "violation(s)")], scan))
