"""The two checks of the claude-setup migration template that `test_schema.py` does not hold.

Both only read the revision files. The database checks (one head, `alembic check`, down and up
again) are in `test_schema.py`.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

pytestmark = pytest.mark.db

# pgvector is a library the baseline needs for its column type, not application code.
ALLOWED_IMPORT_ROOTS = {"alembic", "sqlalchemy", "pgvector", *sys.stdlib_module_names}
NAMED_OPS = {
    "create_check_constraint",
    "create_unique_constraint",
    "create_foreign_key",
    "create_primary_key",
    "create_index",
}
NAMED_SA = {
    "CheckConstraint",
    "UniqueConstraint",
    "ForeignKeyConstraint",
    "PrimaryKeyConstraint",
    "Index",
}


def revision_files() -> list[Path]:
    versions = Path(ScriptDirectory.from_config(Config("alembic.ini")).versions)
    return sorted(p for p in versions.glob("*.py") if p.name != "__init__.py")


def bare(node: ast.expr) -> bool:
    """A name written out, also as an f-string, and so not passed through `op.f()`."""
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def test_revisions_import_no_application_code() -> None:
    offenders = []
    for path in revision_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            roots = []
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            offenders += [
                f"{path.name}: imports {r}" for r in roots if r not in ALLOWED_IMPORT_ROOTS
            ]
    assert not offenders, offenders


def test_explicit_names_use_op_f() -> None:
    offenders = []
    for path in revision_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            attr = func.attr if isinstance(func, ast.Attribute) else ""
            if attr in NAMED_OPS and node.args and bare(node.args[0]):
                offenders.append(f"{path.name}:{node.lineno}: {attr} name; wrap it in op.f()")
            if attr in NAMED_SA:
                offenders += [
                    f"{path.name}:{node.lineno}: {attr}(name=...); wrap it in op.f()"
                    for kw in node.keywords
                    if kw.arg == "name" and bare(kw.value)
                ]
    assert not offenders, offenders
