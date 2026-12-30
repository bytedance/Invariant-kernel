# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared dynamic architecture reachability edges for static AST contract gates."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path
import re

ARCH_PROFILES_PKG = "invariant_kernel.kernels.common.arch_profiles"
_CONV_PREFIX_RE = re.compile(r"^_?sm\d+_(.+)$")
_CONV_SUFFIX_RE = re.compile(r"^(.+)_sm\d+$")


def find_sm100_hardcodes_in_source(source: str, rel_path: str) -> list[str]:
    """Scan Python source for hardcoded ``sm_100a`` literals or ``(10, 0)`` capability compares."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "sm_100a" or "--gpu-arch sm_100a" in node.value or "--gpu-arch=sm_100a" in node.value:
                hits.append(f"{rel_path}:{node.lineno}: hardcoded sm_100a")
        elif isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                if (
                    isinstance(side, ast.Tuple)
                    and len(side.elts) == 2
                    and all(isinstance(e, ast.Constant) for e in side.elts)
                    and (side.elts[0].value, side.elts[1].value) == (10, 0)
                ):
                    hits.append(f"{rel_path}:{node.lineno}: hardcoded (10, 0) capability compare")
    return hits


def find_sm100_hardcodes_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for SM100-only hardcodes."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_sm100_hardcodes_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


def _is_sm103_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id == "is_sm103") or (
        isinstance(fn, ast.Attribute) and fn.attr == "is_sm103"
    )


def _cond_is_sm103_true(test: ast.AST) -> bool:
    """Return True if ``test`` is ``is_sm103(...)`` or a conjunction containing ``is_sm103(...)``."""
    if _is_sm103_call(test):
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_cond_is_sm103_true(v) for v in test.values)
    return False


def _cond_is_sm103_false(test: ast.AST) -> bool:
    """Return True if ``test`` is ``not is_sm103(...)`` (negative SM103 guard)."""
    return isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_sm103_call(test.operand)


def _body_always_exits(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise)) for s in stmts)


def _expr_gets_bf16_gemm_nt(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Attribute) and expr.attr == "bf16_gemm_nt":
        return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Name) and "bf16_gemm_nt" in fn.id:
            return True
        if isinstance(fn, ast.Attribute) and "bf16_gemm_nt" in fn.attr:
            return True
    return False


def _is_bf16_gemm_nt_call(call: ast.Call, bound_names: set[str]) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr == "bf16_gemm_nt":
        return True
    if isinstance(fn, ast.Name) and fn.id in bound_names:
        return True
    if isinstance(fn, ast.Call) and _expr_gets_bf16_gemm_nt(fn):
        return True
    return False


def find_unguarded_bf16_gemm_nt_in_source(source: str, rel_path: str) -> list[str]:
    """Find calls to DeepGEMM ``bf16_gemm_nt`` not guarded away from SM103 via ``is_sm103(...)``."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []

    def _check_expr(expr: ast.AST | None, *, excluded: bool, bound_names: set[str]) -> None:
        if excluded or expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and _is_bf16_gemm_nt_call(sub, bound_names):
                hits.append(f"{rel_path}:{sub.lineno}: unguarded bf16_gemm_nt call")

    def _scan_stmts(stmts: list[ast.stmt], *, sm103_excluded: bool, bound_names: set[str]) -> None:
        excluded = sm103_excluded
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and _expr_gets_bf16_gemm_nt(stmt.value):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        bound_names.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and _expr_gets_bf16_gemm_nt(stmt.value):
                if isinstance(stmt.target, ast.Name):
                    bound_names.add(stmt.target.id)

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_stmts(stmt.body, sm103_excluded=False, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.ClassDef):
                _scan_stmts(stmt.body, sm103_excluded=False, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.If):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                if _cond_is_sm103_true(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=False, bound_names=bound_names)
                    # Only bare `is_sm103(...)` guarantees else is non-SM103; conjunctions like
                    # `a and is_sm103(...)` could enter else when `a` is False on SM103 unless body exits.
                    else_excl = _is_sm103_call(stmt.test) or excluded
                    _scan_stmts(stmt.orelse, sm103_excluded=else_excl, bound_names=bound_names)
                    if _body_always_exits(stmt.body):
                        excluded = True
                elif _cond_is_sm103_false(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=True, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                else:
                    _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _check_expr(item.context_expr, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.iter, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.While):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.Try):
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                for h in stmt.handlers:
                    _scan_stmts(h.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.finalbody, sm103_excluded=excluded, bound_names=bound_names)
                continue

            _check_expr(stmt, excluded=excluded, bound_names=bound_names)

    _scan_stmts(tree.body, sm103_excluded=False, bound_names=set())
    return hits


def find_unguarded_bf16_gemm_nt_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for unguarded ``bf16_gemm_nt`` calls."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_unguarded_bf16_gemm_nt_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


def iter_dynamic_arch_edges(
    known_modules: Iterable[str],
    *,
    get_source: Callable[[str], str] | None = None,
    require_resolve_backend: bool = True,
) -> list[tuple[str, str]]:
    """Return ``(parent_mod, child_mod)`` edges for self-registered arch plugins and routed backends.

    Covers:
    1. ``arch_profiles`` -> ``arch_profiles.sm*`` (discovered via ``pkgutil.iter_modules``).
    2. ``<pkg>.<op>`` -> ``<pkg>.<op>_sm<XX>`` / legacy ``<pkg>.sm<XX>_<op>`` (loaded via
       ``resolve_backend``). When ``require_resolve_backend=True`` and ``get_source`` is provided,
       the edge is only emitted if ``<pkg>.<op>`` actually references ``resolve_backend``.
    """
    mod_set = set(known_modules)
    edges: list[tuple[str, str]] = []

    if ARCH_PROFILES_PKG in mod_set:
        prefix = f"{ARCH_PROFILES_PKG}.sm"
        for mod in sorted(mod_set):
            if mod.startswith(prefix):
                edges.append((ARCH_PROFILES_PKG, mod))

    for mod in sorted(mod_set):
        if "." not in mod:
            continue
        pkg, leaf = mod.rsplit(".", 1)
        match = _CONV_SUFFIX_RE.match(leaf) or _CONV_PREFIX_RE.match(leaf)
        if not match:
            continue
        parent_op = f"{pkg}.{match.group(1)}"
        if parent_op not in mod_set or parent_op == mod:
            continue
        if require_resolve_backend and get_source is not None:
            if "resolve_backend" not in get_source(parent_op):
                continue
        edges.append((parent_op, mod))

    return edges
