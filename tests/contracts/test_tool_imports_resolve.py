# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Every static ``invariant_kernel`` import outside ``src/`` must resolve.

GPU tools import package symbols lazily, inside the function that runs on the
device, so a removed symbol stays invisible to CPU collection until a real
qualification run reaches it. This walks the source statically instead.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

from _shared.repo_ast_cache import (
    REPO_ROOT as ROOT,
    iter_repo_python_files,
    parse_ast_cached,
    read_text_cached,
)


SRC = ROOT / "src"
SCANNED = ("tools", "tests", "entry")


@functools.lru_cache(maxsize=None)
def _module_path(module: str) -> Path | None:
    base = SRC / module.replace(".", "/")
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    # A directory without ``__init__.py`` is a namespace package.
    return base if base.is_dir() else None


@functools.lru_cache(maxsize=None)
def _defined_names(path: Path) -> frozenset[str] | None:
    """Top-level names bound by ``path``; ``None`` if it resolves lazily."""

    names: set[str] = set()
    if path.is_dir():
        package_dir = path
    else:
        tree = parse_ast_cached(path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if node.name == "__getattr__":
                    return None
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update(
                    (alias.asname or alias.name).split(".")[0] for alias in node.names
                )
            else:
                for child in ast.walk(node):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                        names.add(child.id)
        if path.name != "__init__.py":
            return frozenset(names)
        package_dir = path.parent
    names.update(
        child.stem if child.suffix == ".py" else child.name
        for child in package_dir.iterdir()
        if child.suffix == ".py" or child.is_dir()
    )
    return frozenset(names)


def _iter_import_nodes(tree: ast.Module):
    """Yield every ``Import`` / ``ImportFrom`` statement in ``tree`` without walking expressions."""
    stack: list[list[ast.stmt]] = [tree.body]
    while stack:
        for stmt in stack.pop():
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                yield stmt
                continue
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if sub:
                    stack.append(sub)
            handlers = getattr(stmt, "handlers", None)
            if handlers:
                for handler in handlers:
                    if handler.body:
                        stack.append(handler.body)
            cases = getattr(stmt, "cases", None)
            if cases:
                for case in cases:
                    if case.body:
                        stack.append(case.body)


def _unresolved(path: Path) -> list[str]:
    if "invariant_kernel" not in read_text_cached(path):
        return []
    problems = []
    for node in _iter_import_nodes(parse_ast_cached(path)):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if not node.module.startswith("invariant_kernel"):
                continue
            module_path = _module_path(node.module)
            if module_path is None:
                problems.append(f"{node.lineno}: no module {node.module}")
                continue
            names = _defined_names(module_path)
            if names is None:
                continue
            problems.extend(
                f"{node.lineno}: {node.module} has no {alias.name}"
                for alias in node.names
                if alias.name != "*" and alias.name not in names
            )
        elif isinstance(node, ast.Import):
            problems.extend(
                f"{node.lineno}: no module {alias.name}"
                for alias in node.names
                if alias.name.startswith("invariant_kernel")
                and _module_path(alias.name) is None
            )
    return problems


def _assert_directory_static_imports_resolve(directory: str) -> None:
    files = iter_repo_python_files(ROOT / directory)
    assert files, f"Expected Python files under {directory}/"
    failures: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        for problem in _unresolved(path):
            failures.append(f"{rel}:{problem}")
    assert not failures, (
        f"{len(failures)} unresolved static invariant_kernel import(s) under {directory}/:\n  "
        + "\n  ".join(failures)
    )


def test_tools_static_imports_resolve() -> None:
    _assert_directory_static_imports_resolve("tools")


def test_tests_static_imports_resolve() -> None:
    _assert_directory_static_imports_resolve("tests")


def test_entry_static_imports_resolve() -> None:
    _assert_directory_static_imports_resolve("entry")
