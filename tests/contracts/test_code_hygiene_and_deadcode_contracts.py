# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Zero-allowlist AST contract guardrails for layer hygiene, PTX SSoT, shims, and dead code.

All core AST scanners accept an in-memory file mapping so the exact same detectors
run on both synthetic negative-control self-tests and the live repository tree:

- **Hard Gate A (Layer Violation Guard):** ``src/invariant_kernel/integrations/``
  forbids device kernels (``@cute.kernel``, ``@cute.jit``, ``@dsl_user_op``,
  ``@triton.autotune`` hard-enforced in default ``--contract``; ``@triton.jit``
  zero-backlog closure enforced under ``@pytest.mark.full``).
- **Hard Gate B (PTX Single Source of Truth & Zero Pure Re-Export Shims):**
  - B1: ``@dsl_user_op`` primitives under ``src/invariant_kernel/kernels/`` must not
    be duplicated across ``>= 2`` files or redefined outside ``kernels/common/cute_ptx_*.py``
    (zero-backlog closure under ``@pytest.mark.full``).
  - B2: Non-``__init__.py`` modules under ``src/invariant_kernel/`` must not be pure
    re-export shims (hard-enforced in default ``--contract``).
- **Hard Gate C (Always-False Dead Switches & Unreachable Orphan Modules):**
  - C1: Unmutated module-level ``_CONST = False`` and unpatched trivial
    ``def foo() -> bool: return False`` used in ``if``/``IfExp`` branches, ignoring
    test-only monkeypatches (hard-enforced in default ``--contract``).
  - C2: Every non-``__init__.py`` module under ``src/invariant_kernel/`` must be
    transitively reachable from non-test roots (``pyproject.toml``, ``entry/``,
    ``configs/``, ``tools/``) AND strictly reachable from runtime-only roots
    (``pyproject.toml`` ``[project.entry-points]``, ``entry/``, ``configs/``,
    ``src/invariant_kernel/__init__.py``) without relying on zero-caller
    private/local functions (hard-enforced in default ``--contract``).
  - C3: Top-level explicit imports in ``src/invariant_kernel/`` must be acyclic
    (zero Tarjan SCCs with ``size >= 2``; hard-enforced in default ``--contract``).
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
import functools
from pathlib import Path
import re
import tomllib

import pytest

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_files,
    iter_repo_python_files,
    load_repo_python_sources,
    parse_ast_or_none,
    read_text_cached,
)

SRC_PKG_ROOT = REPO_ROOT / "src" / "invariant_kernel"
INTEGRATIONS_ROOT = SRC_PKG_ROOT / "integrations"
KERNELS_ROOT = SRC_PKG_ROOT / "kernels"

_SKIP_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".venv"})
_DEAD_CODE_OK_MARKER = "dead-code-ok:"
_REF_TEXT_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".toml", ".json", ".sh", ".cfg", ".ini"})
_DOTTED_MOD_RE = re.compile(r"\binvariant_kernel(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
_PATH_MOD_RE = re.compile(r"invariant_kernel/[A-Za-z0-9_/]+\.py")

STRICT_INTEGRATION_KERNEL_KINDS: frozenset[str] = frozenset(
    {
        "cute.kernel",
        "cute.jit",
        "dsl_user_op",
        "triton.autotune",
    }
)
ALL_INTEGRATION_KERNEL_KINDS: frozenset[str] = STRICT_INTEGRATION_KERNEL_KINDS | {"triton.jit"}


# ============================================================================
# Shared AST & Repository File Helpers
# ============================================================================


def _is_vendored_rel(rel_posix: str) -> bool:
    """Exclude vendored upstream FLA third-party reference code from repo-owned rules."""
    return (
        rel_posix.startswith("kernels/gdn/fla/")
        or rel_posix.startswith("src/invariant_kernel/kernels/gdn/fla/")
        or "/kernels/gdn/fla/" in rel_posix
    )


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _line_has_dead_code_ok(lines: list[str], lineno: int) -> bool:
    if 1 <= lineno <= len(lines):
        return _DEAD_CODE_OK_MARKER in lines[lineno - 1]
    return False


def _dotted_chain(node: ast.AST) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    return None


def _build_import_alias_map(tree: ast.Module) -> dict[str, str]:
    """Map imported local names to their canonical dotted import paths within one module."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                target = alias.name if alias.asname else alias.name.split(".", 1)[0]
                aliases[local] = target
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                aliases[local] = f"{mod}.{alias.name}" if mod else alias.name
    return aliases


def _resolve_decorator_canonical(dec: ast.expr, alias_map: Mapping[str, str]) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    chain = _dotted_chain(target)
    if chain is None:
        return ""
    base, *rest = chain
    expanded = alias_map.get(base, base)
    return ".".join((expanded, *rest)) if rest else expanded


def _classify_device_kernel_decorator(canonical: str) -> str | None:
    if not canonical:
        return None
    if canonical == "triton.jit" or canonical.endswith(".triton.jit"):
        return "triton.jit"
    if canonical == "triton.autotune" or canonical.endswith(".triton.autotune"):
        return "triton.autotune"
    if canonical == "cute.kernel" or canonical.endswith(".cute.kernel"):
        return "cute.kernel"
    if canonical == "cute.jit" or canonical.endswith(".cute.jit"):
        return "cute.jit"
    if canonical == "dsl_user_op" or canonical.endswith(".dsl_user_op"):
        return "dsl_user_op"
    return None


def _parse_source(rel_path: str, source: str, *, repo_path: Path | None = None) -> ast.Module | None:
    if repo_path is not None:
        return parse_ast_or_none(repo_path)
    try:
        return ast.parse(source, filename=rel_path)
    except SyntaxError:
        return None


def _resolve_relative_import(module_path: str, level: int, target_module: str | None) -> str:
    """Resolve an ``ast.ImportFrom`` given the importing file's dotted module name."""
    if level == 0:
        return target_module or ""
    # For a package __init__.py ("pkg.sub"), level=1 stays in "pkg.sub".
    # For a regular module ("pkg.sub.mod"), package is "pkg.sub".
    pkg_parts = module_path.split(".")
    ascend = level - 1
    if ascend > len(pkg_parts):
        return target_module or ""
    base = pkg_parts[: len(pkg_parts) - ascend]
    if target_module:
        base.extend(target_module.split("."))
    return ".".join(base)


def _package_name_for_rel_py(rel_posix: str) -> str | None:
    """Return the package dotted path for ``src/invariant_kernel/.../*.py``."""
    prefix = "src/"
    if not rel_posix.startswith(prefix) or not rel_posix.endswith(".py"):
        return None
    inner = rel_posix[len(prefix) :]
    parts = inner.split("/")
    # Drop filename to obtain package directory parts.
    return ".".join(parts[:-1])


def _module_name_for_rel_py(rel_posix: str) -> str | None:
    """Return dotted module name for ``src/invariant_kernel/.../*.py``."""
    prefix = "src/"
    if not rel_posix.startswith(prefix) or not rel_posix.endswith(".py"):
        return None
    inner = rel_posix[len(prefix) : -3]
    parts = inner.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _iter_repo_py(root: Path) -> tuple[Path, ...]:
    return iter_repo_python_files(root, skip_dirs=_SKIP_DIR_NAMES)


@functools.lru_cache(maxsize=None)
def _load_repo_py_sources(root: Path) -> dict[str, tuple[str, Path]]:
    return load_repo_python_sources(root, relative_to=REPO_ROOT, skip_dirs=_SKIP_DIR_NAMES)


# ============================================================================
# Hard Gate A — Layer Violation Guard (integrations/ forbids device kernels)
# ============================================================================


def find_integration_kernel_violations(
    files: Mapping[str, str],
    *,
    forbidden_kinds: frozenset[str] = ALL_INTEGRATION_KERNEL_KINDS,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Scan ``integrations/**/*.py`` for forbidden device-kernel decorators."""
    violations: list[str] = []
    for rel_path in sorted(files):
        source = files[rel_path]
        if (
            "triton" not in source
            and "cute" not in source
            and "dsl_user_op" not in source
            and "jit" not in source
            and "autotune" not in source
        ):
            continue
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        alias_map = _build_import_alias_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for dec in node.decorator_list:
                canonical = _resolve_decorator_canonical(dec, alias_map)
                kind = _classify_device_kernel_decorator(canonical)
                if kind is not None and kind in forbidden_kinds:
                    violations.append(
                        f"{rel_path}:{node.lineno}: `@{kind}` on `{node.name}` "
                        "(device kernels belong under src/invariant_kernel/kernels/)"
                    )
    return violations


# ============================================================================
# Hard Gate B1 — @dsl_user_op Single Source of Truth
# ============================================================================


def _is_canonical_ptx_common_path(rel_path: str) -> bool:
    name = Path(rel_path).name
    return (
        (
            rel_path.startswith("src/invariant_kernel/kernels/common/")
            or rel_path.startswith("kernels/common/")
            or rel_path.startswith("common/")
        )
        and name.startswith("cute_ptx_")
        and name.endswith(".py")
    )


def find_duplicate_dsl_user_ops(
    files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Find ``@dsl_user_op`` functions defined in >= 2 files or shadowed outside ``cute_ptx_*.py``."""
    defs_by_name: dict[str, dict[str, int]] = defaultdict(dict)
    for rel_path in sorted(files):
        if _is_vendored_rel(rel_path):
            continue
        source = files[rel_path]
        if "dsl_user_op" not in source:
            continue
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        alias_map = _build_import_alias_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                canonical = _resolve_decorator_canonical(dec, alias_map)
                if _classify_device_kernel_decorator(canonical) == "dsl_user_op":
                    defs_by_name[node.name].setdefault(rel_path, node.lineno)
                    break

    violations: list[str] = []
    for op_name in sorted(defs_by_name):
        file_lines = defs_by_name[op_name]
        if len(file_lines) < 2:
            continue
        canonical_files = sorted(f for f in file_lines if _is_canonical_ptx_common_path(f))
        locs = ", ".join(f"{f}:{ln}" for f, ln in sorted(file_lines.items()))
        if canonical_files:
            violations.append(
                f"`@dsl_user_op {op_name}` duplicated outside canonical `{canonical_files[0]}`: [{locs}]"
            )
        else:
            violations.append(
                f"`@dsl_user_op {op_name}` defined in {len(file_lines)} kernel files "
                f"(consolidate into kernels/common/cute_ptx_*.py): [{locs}]"
            )
    return violations


# ============================================================================
# Hard Gate B2 — Zero Pure Re-Export Shims Outside __init__.py
# ============================================================================


def find_pure_reexport_shims(
    files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Flag non-``__init__.py`` modules containing only docstrings, imports, aliases, and ``__all__``."""
    violations: list[str] = []
    for rel_path in sorted(files):
        if Path(rel_path).name == "__init__.py" or _is_vendored_rel(rel_path):
            continue
        source = files[rel_path]
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        imported_names: set[str] = set()
        has_non_shim_stmt = False
        has_real_import = False
        for stmt in tree.body:
            if _is_docstring_expr(stmt):
                continue
            if isinstance(stmt, ast.Import):
                has_real_import = True
                for alias in stmt.names:
                    imported_names.add((alias.asname or alias.name).split(".", 1)[0])
                continue
            if isinstance(stmt, ast.ImportFrom):
                if stmt.module != "__future__":
                    has_real_import = True
                for alias in stmt.names:
                    if alias.name != "*":
                        imported_names.add(alias.asname or alias.name)
                continue
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    target_name = stmt.targets[0].id
                    if target_name == "__all__":
                        continue
                    if isinstance(stmt.value, ast.Name) and stmt.value.id in imported_names:
                        imported_names.add(target_name)
                        continue
                has_non_shim_stmt = True
                break
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "__all__"
            ):
                continue
            has_non_shim_stmt = True
            break

        if not has_non_shim_stmt:
            kind = "pure re-export shim" if has_real_import else "empty non-__init__.py module"
            violations.append(
                f"{rel_path}: {kind} (hard-switch callers to canonical module and delete)"
            )
    return violations


# ============================================================================
# Hard Gate C1 — Always-False Dead Feature Switches
# ============================================================================


def _collect_repo_patch_targets(
    all_py_files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> tuple[set[str], set[str]]:
    """Return ``(mutated_attr_names, dotted_patch_strings)`` across all scanned Python files."""
    mutated_attrs: set[str] = set()
    dotted_patches: set[str] = set()
    for rel_path, source in all_py_files.items():
        has_patch_api = (
            "setattr" in source
            or "monkeypatch" in source
            or "patch" in source
        )
        if "=" not in source and not has_patch_api:
            continue
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute):
                        mutated_attrs.add(target.attr)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Attribute) and node.value is not None:
                    mutated_attrs.add(node.target.attr)
            elif isinstance(node, ast.Call):
                fn = node.func
                is_setattr = (
                    (isinstance(fn, ast.Name) and fn.id == "setattr")
                    or (isinstance(fn, ast.Attribute) and fn.attr == "setattr")
                )
                is_patch_object = isinstance(fn, ast.Attribute) and fn.attr == "object"
                if is_setattr or is_patch_object:
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    ):
                        mutated_attrs.add(node.args[1].value)
                    if (
                        len(node.args) >= 1
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        dotted_patches.add(node.args[0].value)
                elif (
                    (isinstance(fn, ast.Name) and fn.id == "patch")
                    or (isinstance(fn, ast.Attribute) and fn.attr == "patch")
                ):
                    if (
                        node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        dotted_patches.add(node.args[0].value)
            elif has_patch_api and isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Supports @pytest.mark.parametrize("invariant_kernel.x.y.fn", ...) + monkeypatch.setattr(target, ...)
                if node.value.startswith("invariant_kernel.") and " " not in node.value:
                    dotted_patches.add(node.value)
    return mutated_attrs, dotted_patches


def _is_trivial_false_function(stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if a top-level function unconditionally returns literal ``False``."""
    if stmt.decorator_list:
        return False
    # Must be callable with 0 required arguments.
    pos_args = len(stmt.args.posonlyargs) + len(stmt.args.args)
    if pos_args > len(stmt.args.defaults):
        return False
    if any(default is None for default in stmt.args.kw_defaults):
        return False
    body = stmt.body[1:] if stmt.body and _is_docstring_expr(stmt.body[0]) else stmt.body
    return (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        and isinstance(body[0].value, ast.Constant)
        and body[0].value.value is False
    )


def _is_module_const_mutated_locally(tree: ast.Module, name: str) -> bool:
    top_assigns = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    top_assigns += 1
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
            top_assigns += 1
        elif isinstance(stmt, (ast.If, ast.Try, ast.With, ast.For, ast.AsyncFor, ast.AsyncWith, ast.While)):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and t.id == name:
                            return True
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.target.id == name:
                    return True
    if top_assigns > 1:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Global) and name in node.names:
            return True
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Name) and node.value.func.id == "globals":
                if isinstance(node.slice, ast.Constant) and node.slice.value == name:
                    return True
    return False


def _collect_local_bound_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    bound: set[str] = set()
    for arg in (
        *fn.args.posonlyargs,
        *fn.args.args,
        *fn.args.kwonlyargs,
        *([fn.args.vararg] if fn.args.vararg else ()),
        *([fn.args.kwarg] if fn.args.kwarg else ()),
    ):
        bound.add(arg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    return bound


def _iter_if_tests_with_shadowing(
    tree: ast.Module,
) -> list[tuple[ast.expr, int, frozenset[str]]]:
    """Return ``(test_expr, lineno, shadowed_local_names)`` for every ``if`` / ``IfExp``."""
    results: list[tuple[ast.expr, int, frozenset[str]]] = []

    def _visit(node: ast.AST, shadowed: frozenset[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_shadowed = shadowed | _collect_local_bound_names(node)
            for child in ast.iter_child_nodes(node):
                _visit(child, next_shadowed)
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            results.append((node.test, node.lineno, shadowed))
        for child in ast.iter_child_nodes(node):
            _visit(child, shadowed)

    _visit(tree, frozenset())
    return results


def find_always_false_dead_switches(
    src_files: Mapping[str, str],
    *,
    all_repo_py_files: Mapping[str, str] | None = None,
    repo_paths: Mapping[str, Path] | None = None,
    include_tests: bool = False,
) -> list[str]:
    """Detect unmutated ``CONST = False`` and unpatched ``def foo() -> bool: return False`` used in ``if`` branches."""
    raw_repo_py = all_repo_py_files if all_repo_py_files is not None else src_files
    if include_tests:
        repo_py = raw_repo_py
    else:
        repo_py = {rel: txt for rel, txt in raw_repo_py.items() if not rel.startswith("tests/")}
    mutated_attrs, dotted_patches = _collect_repo_patch_targets(repo_py, repo_paths=repo_paths)

    # Pass 1: collect candidate unmutated module-level False constants and trivial-False functions.
    # Keyed by (module_dotted_name, symbol_name) -> (rel_path, lineno, kind)
    false_consts: dict[tuple[str, str], tuple[str, int]] = {}
    false_funcs: dict[tuple[str, str], tuple[str, int]] = {}
    parsed_src: dict[str, tuple[ast.Module, list[str], str]] = {}

    for rel_path in sorted(src_files):
        if _is_vendored_rel(rel_path):
            continue
        source = src_files[rel_path]
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        lines = source.splitlines()
        mod_name = _module_name_for_rel_py(rel_path) or rel_path
        parsed_src[rel_path] = (tree, lines, mod_name)

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Constant) and stmt.value.value is False:
                    for target in stmt.targets:
                        if not isinstance(target, ast.Name):
                            continue
                        name = target.id
                        if _line_has_dead_code_ok(lines, stmt.lineno):
                            continue
                        if (
                            name in mutated_attrs
                            or f"{mod_name}.{name}" in dotted_patches
                            or _is_module_const_mutated_locally(tree, name)
                        ):
                            continue
                        false_consts[(mod_name, name)] = (rel_path, stmt.lineno)
            elif isinstance(stmt, ast.AnnAssign):
                if (
                    stmt.value is not None
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is False
                    and isinstance(stmt.target, ast.Name)
                ):
                    name = stmt.target.id
                    if _line_has_dead_code_ok(lines, stmt.lineno):
                        continue
                    if (
                        name in mutated_attrs
                        or f"{mod_name}.{name}" in dotted_patches
                        or _is_module_const_mutated_locally(tree, name)
                    ):
                        continue
                    false_consts[(mod_name, name)] = (rel_path, stmt.lineno)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not _is_trivial_false_function(stmt):
                    continue
                if _line_has_dead_code_ok(lines, stmt.lineno) or _line_has_dead_code_ok(
                    lines, stmt.body[-1].lineno
                ):
                    continue
                if stmt.name in mutated_attrs or f"{mod_name}.{stmt.name}" in dotted_patches:
                    continue
                false_funcs[(mod_name, stmt.name)] = (rel_path, stmt.lineno)

    if not false_consts and not false_funcs:
        return []

    const_names = {name for _, name in false_consts}
    func_names = {name for _, name in false_funcs}
    used_const_sites: dict[tuple[str, str], list[str]] = defaultdict(list)
    used_func_sites: dict[tuple[str, str], list[str]] = defaultdict(list)

    # Pass 2: scan `if` / `IfExp` conditions across all src/ modules.
    for rel_path, (tree, lines, mod_name) in parsed_src.items():
        pkg_name = _package_name_for_rel_py(rel_path) or ""
        # Build local symbol -> (target_module, target_symbol) and local module alias -> target_module
        sym_imports: dict[str, tuple[str, str]] = {}
        mod_imports: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".", 1)[0]
                    mod_imports[local] = alias.name if alias.asname else alias.name.split(".", 1)[0]
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_relative_import(pkg_name, node.level, node.module)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    sym_imports[local] = (resolved, alias.name)
                    mod_imports[local] = f"{resolved}.{alias.name}" if resolved else alias.name

        for test_expr, if_lineno, shadowed in _iter_if_tests_with_shadowing(tree):
            if _line_has_dead_code_ok(lines, if_lineno):
                continue
            for sub in ast.walk(test_expr):
                # 1) Constant reference inside condition
                if isinstance(sub, ast.Name) and sub.id not in shadowed:
                    if (mod_name, sub.id) in false_consts:
                        used_const_sites[(mod_name, sub.id)].append(f"{rel_path}:{if_lineno}")
                    elif sub.id in sym_imports and sym_imports[sub.id] in false_consts:
                        used_const_sites[sym_imports[sub.id]].append(f"{rel_path}:{if_lineno}")
                elif isinstance(sub, ast.Attribute) and sub.attr in const_names:
                    chain = _dotted_chain(sub.value)
                    if chain is not None:
                        base_mod = mod_imports.get(chain[0], chain[0])
                        full_mod = ".".join((base_mod, *chain[1:])) if len(chain) > 1 else base_mod
                        if (full_mod, sub.attr) in false_consts:
                            used_const_sites[(full_mod, sub.attr)].append(f"{rel_path}:{if_lineno}")
                # 2) Function call inside condition
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    if isinstance(fn, ast.Name) and fn.id not in shadowed:
                        if (mod_name, fn.id) in false_funcs:
                            used_func_sites[(mod_name, fn.id)].append(f"{rel_path}:{if_lineno}")
                        elif fn.id in sym_imports and sym_imports[fn.id] in false_funcs:
                            used_func_sites[sym_imports[fn.id]].append(f"{rel_path}:{if_lineno}")
                    elif isinstance(fn, ast.Attribute) and fn.attr in func_names:
                        chain = _dotted_chain(fn.value)
                        if chain is not None:
                            base_mod = mod_imports.get(chain[0], chain[0])
                            full_mod = ".".join((base_mod, *chain[1:])) if len(chain) > 1 else base_mod
                            if (full_mod, fn.attr) in false_funcs:
                                used_func_sites[(full_mod, fn.attr)].append(f"{rel_path}:{if_lineno}")

    violations: list[str] = []
    for key in sorted(used_const_sites):
        def_path, def_line = false_consts[key]
        sites = sorted(set(used_const_sites[key]))
        violations.append(
            f"{def_path}:{def_line}: always-False constant `{key[1]} = False` "
            f"used in branch(es) {sites}"
        )
    for key in sorted(used_func_sites):
        def_path, def_line = false_funcs[key]
        sites = sorted(set(used_func_sites[key]))
        violations.append(
            f"{def_path}:{def_line}: always-False predicate `def {key[1]}() -> False` "
            f"used in branch(es) {sites}"
        )
    return violations


# ============================================================================
# Hard Gate C2 — Orphan .py Modules Under src/invariant_kernel/
# ============================================================================


def find_orphan_src_modules(
    all_files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
    include_tests: bool = False,
) -> list[str]:
    """Build a directed import/reference graph and flag ``src/invariant_kernel/`` modules unreachable from non-test roots."""
    all_src_mods: dict[str, str] = {}
    candidate_mods: dict[str, str] = {}
    dead_ok_mods: set[str] = set()
    for rel_path in sorted(all_files):
        if (
            not rel_path.startswith("src/invariant_kernel/")
            or not rel_path.endswith(".py")
            or _is_vendored_rel(rel_path)
        ):
            continue
        mod_name = _module_name_for_rel_py(rel_path)
        if not mod_name:
            continue
        all_src_mods[mod_name] = rel_path
        if _DEAD_CODE_OK_MARKER in all_files[rel_path]:
            dead_ok_mods.add(mod_name)
        elif Path(rel_path).name != "__init__.py":
            candidate_mods[mod_name] = rel_path

    if not candidate_mods:
        return []

    def _extract_refs(rel_path: str, source: str, self_mod: str | None) -> set[str]:
        refs: set[str] = set()

        def _record_text_refs(text: str) -> None:
            if "invariant_kernel" not in text:
                return
            for match in _DOTTED_MOD_RE.findall(text):
                parts = match.split(".")
                for end in range(len(parts), 1, -1):
                    cand = ".".join(parts[:end])
                    if cand in all_src_mods and cand != self_mod:
                        refs.add(cand)
            for match in _PATH_MOD_RE.findall(text):
                cand = match[:-3].replace("/", ".")
                if cand in all_src_mods and cand != self_mod:
                    refs.add(cand)

        if rel_path.endswith(".py"):
            tree = _parse_source(
                rel_path,
                source,
                repo_path=repo_paths.get(rel_path) if repo_paths else None,
            )
            if tree is None:
                return refs
            pkg_name = _package_name_for_rel_py(rel_path) or ""
            doc_const_ids: set[int] = set()
            has_pkg_literal = "invariant_kernel" in source
            for node in ast.walk(tree):
                node_type = type(node)
                if node_type is ast.Import:
                    for alias in node.names:
                        parts = alias.name.split(".")
                        for end in range(len(parts), 1, -1):
                            cand = ".".join(parts[:end])
                            if cand in all_src_mods and cand != self_mod:
                                refs.add(cand)
                elif node_type is ast.ImportFrom:
                    resolved = _resolve_relative_import(pkg_name, node.level, node.module)
                    if resolved:
                        parts = resolved.split(".")
                        for end in range(len(parts), 1, -1):
                            cand = ".".join(parts[:end])
                            if cand in all_src_mods and cand != self_mod:
                                refs.add(cand)
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        cand = f"{resolved}.{alias.name}" if resolved else alias.name
                        if cand in all_src_mods and cand != self_mod:
                            refs.add(cand)
                elif has_pkg_literal:
                    if node_type in (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef):
                        if node.body and _is_docstring_expr(node.body[0]):
                            doc_const_ids.add(id(node.body[0].value))
                    elif (
                        node_type is ast.Constant
                        and isinstance(node.value, str)
                        and id(node) not in doc_const_ids
                    ):
                        _record_text_refs(node.value)
        else:
            _record_text_refs(source)
        return refs

    edges: dict[str, set[str]] = defaultdict(set)
    roots: set[str] = set(dead_ok_mods)

    for rel_path, source in sorted(all_files.items()):
        if not include_tests and rel_path.startswith("tests/"):
            continue
        in_src = rel_path.startswith("src/invariant_kernel/")
        if not in_src and "invariant_kernel" not in source:
            continue
        self_mod = _module_name_for_rel_py(rel_path) if in_src and rel_path.endswith(".py") else None
        refs = _extract_refs(rel_path, source, self_mod)
        if in_src:
            if self_mod:
                edges[self_mod].update(refs)
        else:
            roots.update(refs)

    # Self-registered architecture profile plugins and convention-routed <op>_sm<XX> / sm<XX>_<op> backends.
    arch_profiles_pkg = "invariant_kernel.kernels.common.arch_profiles"
    conv_prefix_re = re.compile(r"^sm\d+_(.+)$")
    conv_suffix_re = re.compile(r"^(.+)_sm\d+$")
    if arch_profiles_pkg in all_src_mods:
        prefix = f"{arch_profiles_pkg}.sm"
        for mod_name in all_src_mods:
            if mod_name.startswith(prefix):
                edges[arch_profiles_pkg].add(mod_name)
    for mod_name in all_src_mods:
        if "." not in mod_name:
            continue
        pkg, leaf = mod_name.rsplit(".", 1)
        m = conv_suffix_re.match(leaf) or conv_prefix_re.match(leaf)
        if m:
            parent_op = f"{pkg}.{m.group(1)}"
            if parent_op in all_src_mods and parent_op != mod_name:
                parent_src = all_files.get(all_src_mods[parent_op], "")
                if "resolve_backend" in parent_src:
                    edges[parent_op].add(mod_name)

    visited: set[str] = set()
    queue: deque[str] = deque()

    def _enqueue_with_ancestors(mod_name: str) -> None:
        parts = mod_name.split(".")
        for end in range(len(parts), 0, -1):
            ancestor = ".".join(parts[:end])
            if ancestor in all_src_mods and ancestor not in visited:
                visited.add(ancestor)
                queue.append(ancestor)

    for root_mod in sorted(roots):
        _enqueue_with_ancestors(root_mod)

    while queue:
        current = queue.popleft()
        for target in edges.get(current, ()):
            _enqueue_with_ancestors(target)

    unreachable = sorted(set(candidate_mods) - visited)
    return [
        f"{candidate_mods[mod]} (`{mod}`): unreachable from non-test roots (pyproject.toml, entry/, configs/, tools/)"
        for mod in unreachable
    ]


# ============================================================================
# Hard Gate C2 (Strict Runtime-Only) & C3 (Top-Level Import Acyclicity / SCC)
# ============================================================================


def _iter_top_level_import_stmts(stmts: list[ast.stmt]) -> Iterator[ast.Import | ast.ImportFrom]:
    """Yield module-top-level imports executed at import time (skipping ``TYPE_CHECKING``, defs, classes)."""
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt
        elif isinstance(stmt, ast.If):
            test = stmt.test
            is_type_checking = (
                (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
                or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
            )
            if not is_type_checking:
                yield from _iter_top_level_import_stmts(stmt.body)
            yield from _iter_top_level_import_stmts(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _iter_top_level_import_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_top_level_import_stmts(handler.body)
            yield from _iter_top_level_import_stmts(stmt.orelse)
            yield from _iter_top_level_import_stmts(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.For)):
            yield from _iter_top_level_import_stmts(stmt.body)
            yield from _iter_top_level_import_stmts(stmt.orelse)


def find_top_level_import_cycles(
    src_files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[list[str]]:
    """Return sorted Tarjan SCCs (``size >= 2``) over top-level explicit AST imports in ``src/``."""
    all_mods: dict[str, str] = {}
    for rel_path in sorted(src_files):
        if (
            not rel_path.startswith("src/invariant_kernel/")
            or not rel_path.endswith(".py")
            or _is_vendored_rel(rel_path)
        ):
            continue
        mod = _module_name_for_rel_py(rel_path)
        if mod:
            all_mods[mod] = rel_path

    graph: dict[str, set[str]] = defaultdict(set)
    for mod, rel_path in all_mods.items():
        tree = _parse_source(
            rel_path,
            src_files[rel_path],
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        pkg = _package_name_for_rel_py(rel_path) or ""
        for node in _iter_top_level_import_stmts(tree.body):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    for end in range(len(parts), 1, -1):
                        cand = ".".join(parts[:end])
                        if cand in all_mods and cand != mod:
                            graph[mod].add(cand)
                            break
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_relative_import(pkg, node.level, node.module)
                for alias in node.names:
                    if alias.name == "*":
                        if resolved in all_mods and resolved != mod:
                            graph[mod].add(resolved)
                        continue
                    cand = f"{resolved}.{alias.name}" if resolved else alias.name
                    if cand in all_mods:
                        if cand != mod:
                            graph[mod].add(cand)
                    elif resolved in all_mods and resolved != mod:
                        graph[mod].add(resolved)

    # Iterative Tarjan strongly-connected components algorithm.
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in sorted(all_mods):
        if start in indices:
            continue
        call_stack: list[tuple[str, list[str], int]] = []
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack.append((start, sorted(graph.get(start, ())), 0))

        while call_stack:
            v, neighbors, idx = call_stack[-1]
            if idx < len(neighbors):
                call_stack[-1] = (v, neighbors, idx + 1)
                w = neighbors[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(graph.get(w, ())), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2:
                        sccs.append(sorted(comp))
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    return sorted(sccs)


def _is_private_or_local_fn(kind: str, name: str, fn_depth: int) -> bool:
    is_dunder = name.startswith("__") and name.endswith("__")
    if kind == "method":
        return name.startswith("_") and not is_dunder
    if fn_depth > 0:
        return True
    return name.startswith("_") and not is_dunder


def find_runtime_unreachable_src_modules(
    all_files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Verify strict runtime-only reachability (excluding ``tools/`` & ``tests/``) and flag dead-function-masked modules."""
    all_src_mods: dict[str, str] = {}
    candidate_mods: dict[str, str] = {}
    dead_ok_mods: set[str] = set()
    for rel_path in sorted(all_files):
        if (
            not rel_path.startswith("src/invariant_kernel/")
            or not rel_path.endswith(".py")
            or _is_vendored_rel(rel_path)
        ):
            continue
        mod_name = _module_name_for_rel_py(rel_path)
        if not mod_name:
            continue
        all_src_mods[mod_name] = rel_path
        if _DEAD_CODE_OK_MARKER in all_files[rel_path]:
            dead_ok_mods.add(mod_name)
        elif Path(rel_path).name != "__init__.py":
            candidate_mods[mod_name] = rel_path

    if not candidate_mods:
        return []

    def _extract_text_refs(text: str, self_mod: str | None) -> set[str]:
        refs: set[str] = set()
        if "invariant_kernel" not in text:
            return refs
        for match in _DOTTED_MOD_RE.findall(text):
            parts = match.split(".")
            for end in range(len(parts), 1, -1):
                cand = ".".join(parts[:end])
                if cand in all_src_mods and cand != self_mod:
                    refs.add(cand)
        for match in _PATH_MOD_RE.findall(text):
            cand = match[:-3].replace("/", ".")
            if cand in all_src_mods and cand != self_mod:
                refs.add(cand)
        return refs

    # 1. Runtime-only roots: pyproject.toml [project.entry-points], entry/, configs/, src/__init__.py
    roots: set[str] = set(dead_ok_mods)
    if "invariant_kernel" in all_src_mods:
        roots.add("invariant_kernel")

    if "pyproject.toml" in all_files:
        try:
            pyproj = tomllib.loads(all_files["pyproject.toml"])
        except tomllib.TOMLDecodeError:
            pyproj = {}
        entry_points = pyproj.get("project", {}).get("entry-points", {})
        if isinstance(entry_points, Mapping):
            for group in entry_points.values():
                if isinstance(group, Mapping):
                    for target in group.values():
                        roots.update(_extract_text_refs(str(target), None))

    # 2. Parse src/ + entry/ Python files once to collect symbol reference sites and ASTs.
    parsed_py: dict[str, ast.Module] = {}
    symbol_refs: dict[str, set[tuple[str, int]]] = defaultdict(set)

    for rel_path, source in sorted(all_files.items()):
        if not rel_path.endswith(".py"):
            if rel_path.startswith(("entry/", "configs/")):
                roots.update(_extract_text_refs(source, None))
            continue
        is_src = rel_path.startswith("src/invariant_kernel/") and not _is_vendored_rel(rel_path)
        is_entry = rel_path.startswith("entry/")
        is_config = rel_path.startswith("configs/")
        if not (is_src or is_entry or is_config):
            continue
        tree = _parse_source(
            rel_path,
            source,
            repo_path=repo_paths.get(rel_path) if repo_paths else None,
        )
        if tree is None:
            continue
        if is_src or is_entry:
            parsed_py[rel_path] = tree
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    symbol_refs[node.id].add((rel_path, node.lineno))
                elif isinstance(node, ast.Attribute):
                    symbol_refs[node.attr].add((rel_path, node.lineno))
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name != "*":
                            symbol_refs[alias.name].add((rel_path, node.lineno))
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value.isidentifier()
                ):
                    symbol_refs[node.value].add((rel_path, node.lineno))
        if is_entry or is_config:
            doc_ids: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.body and _is_docstring_expr(node.body[0]):
                        doc_ids.add(id(node.body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        for end in range(len(parts), 1, -1):
                            cand = ".".join(parts[:end])
                            if cand in all_src_mods:
                                roots.add(cand)
                elif isinstance(node, ast.ImportFrom):
                    resolved = node.module or ""
                    if resolved:
                        parts = resolved.split(".")
                        for end in range(len(parts), 1, -1):
                            cand = ".".join(parts[:end])
                            if cand in all_src_mods:
                                roots.add(cand)
                    for alias in node.names:
                        if alias.name != "*":
                            cand = f"{resolved}.{alias.name}" if resolved else alias.name
                            if cand in all_src_mods:
                                roots.add(cand)
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in doc_ids
                ):
                    roots.update(_extract_text_refs(node.value, None))

    # 3. Extract src/ -> src/ edges, pruning import sites exclusively inside zero-caller private/local functions.
    live_edges: dict[str, set[str]] = defaultdict(set)
    dead_masked_sites: dict[str, list[str]] = defaultdict(list)

    for rel_path, tree in parsed_py.items():
        if not rel_path.startswith("src/invariant_kernel/"):
            continue
        self_mod = _module_name_for_rel_py(rel_path)
        if not self_mod:
            continue
        pkg_name = _package_name_for_rel_py(rel_path) or ""
        doc_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and _is_docstring_expr(node.body[0]):
                    doc_ids.add(id(node.body[0].value))

        def _visit(
            node: ast.AST,
            scope_stack: tuple[tuple[str, str, int, int, bool], ...],
            direct_in_class: bool,
        ) -> None:
            if isinstance(node, ast.ClassDef):
                frame = (
                    "class",
                    node.name,
                    node.lineno,
                    node.end_lineno or node.lineno,
                    bool(node.decorator_list),
                )
                for stmt in node.body:
                    _visit(stmt, scope_stack + (frame,), True)
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if direct_in_class else "func"
                frame = (
                    kind,
                    node.name,
                    node.lineno,
                    node.end_lineno or node.lineno,
                    bool(node.decorator_list),
                )
                for stmt in node.body:
                    _visit(stmt, scope_stack + (frame,), False)
                return

            targets: set[str] = set()
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    for end in range(len(parts), 1, -1):
                        cand = ".".join(parts[:end])
                        if cand in all_src_mods and cand != self_mod:
                            targets.add(cand)
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_relative_import(pkg_name, node.level, node.module)
                if resolved:
                    parts = resolved.split(".")
                    for end in range(len(parts), 1, -1):
                        cand = ".".join(parts[:end])
                        if cand in all_src_mods and cand != self_mod:
                            targets.add(cand)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    cand = f"{resolved}.{alias.name}" if resolved else alias.name
                    if cand in all_src_mods and cand != self_mod:
                        targets.add(cand)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
            ):
                targets.update(_extract_text_refs(node.value, self_mod))

            if targets:
                fn_depth = 0
                dead_enclosing: list[str] = []
                for kind, fn_name, start_ln, end_ln, has_dec in scope_stack:
                    if kind in ("func", "method"):
                        if _is_private_or_local_fn(kind, fn_name, fn_depth) and not has_dec:
                            has_external_caller = any(
                                not (r == rel_path and start_ln <= ln <= end_ln)
                                for r, ln in symbol_refs.get(fn_name, ())
                            )
                            if not has_external_caller:
                                dead_enclosing.append(f"{rel_path}:{start_ln}:{fn_name}")
                        fn_depth += 1
                for target in targets:
                    if dead_enclosing:
                        dead_masked_sites[target].extend(dead_enclosing)
                    else:
                        live_edges[self_mod].add(target)
                return

            for child in ast.iter_child_nodes(node):
                _visit(child, scope_stack, False)

        for stmt in tree.body:
            _visit(stmt, (), False)

    # Self-registered architecture profile plugins and convention-routed <op>_sm<XX> / sm<XX>_<op> backends.
    arch_profiles_pkg = "invariant_kernel.kernels.common.arch_profiles"
    conv_prefix_re = re.compile(r"^sm\d+_(.+)$")
    conv_suffix_re = re.compile(r"^(.+)_sm\d+$")
    if arch_profiles_pkg in all_src_mods:
        prefix = f"{arch_profiles_pkg}.sm"
        for mod_name in all_src_mods:
            if mod_name.startswith(prefix):
                live_edges[arch_profiles_pkg].add(mod_name)
    for mod_name in all_src_mods:
        if "." not in mod_name:
            continue
        pkg, leaf = mod_name.rsplit(".", 1)
        m = conv_suffix_re.match(leaf) or conv_prefix_re.match(leaf)
        if m:
            parent_op = f"{pkg}.{m.group(1)}"
            if parent_op in all_src_mods and parent_op != mod_name:
                parent_src = all_files.get(all_src_mods[parent_op], "")
                if "resolve_backend" in parent_src:
                    live_edges[parent_op].add(mod_name)

    # 4. Strict runtime BFS from runtime-only roots over live edges.
    visited: set[str] = set()
    queue: deque[str] = deque()

    def _enqueue_with_ancestors(mod_name: str) -> None:
        parts = mod_name.split(".")
        for end in range(len(parts), 0, -1):
            ancestor = ".".join(parts[:end])
            if ancestor in all_src_mods and ancestor not in visited:
                visited.add(ancestor)
                queue.append(ancestor)

    for root_mod in sorted(roots):
        _enqueue_with_ancestors(root_mod)

    while queue:
        current = queue.popleft()
        for target in live_edges.get(current, ()):
            _enqueue_with_ancestors(target)

    unreachable = sorted(set(candidate_mods) - visited)
    violations: list[str] = []
    for mod in unreachable:
        masked = sorted(set(dead_masked_sites.get(mod, ())))
        if masked:
            violations.append(
                f"{candidate_mods[mod]} (`{mod}`): imported in src/ exclusively inside zero-caller "
                f"private/local function(s) {masked}"
            )
        else:
            violations.append(
                f"{candidate_mods[mod]} (`{mod}`): unreachable from runtime-only roots "
                "(pyproject.toml [project.entry-points], entry/, configs/, src/__init__.py)"
            )
    return violations


@functools.lru_cache(maxsize=1)
def _load_repo_reference_files() -> tuple[dict[str, str], dict[str, Path]]:
    texts: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for root_name in ("src", "tools", "entry", "tests", "configs"):
        root_dir = REPO_ROOT / root_name
        if not root_dir.is_dir():
            continue
        for file_path in iter_repo_files(
            root_dir,
            suffixes=_REF_TEXT_SUFFIXES,
            skip_dirs=_SKIP_DIR_NAMES,
        ):
            try:
                if file_path.stat().st_size > 2_000_000:
                    continue
            except OSError:
                continue
            rel = file_path.relative_to(REPO_ROOT).as_posix()
            texts[rel] = read_text_cached(file_path)
            paths[rel] = file_path
    pyproject = REPO_ROOT / "pyproject.toml"
    if pyproject.is_file():
        texts["pyproject.toml"] = read_text_cached(pyproject)
        paths["pyproject.toml"] = pyproject
    return texts, paths


# ============================================================================
# Test Suite — Gate A: Layer Violation Guard
# ============================================================================


class TestGateALayerViolationGuard:
    def test_synthetic_negative_control_catches_all_device_kernel_decorators(self) -> None:
        bad_files = {
            "src/invariant_kernel/integrations/vllm/bad_triton.py": (
                "import triton\n"
                "from triton import jit as tjit\n"
                "@triton.jit(do_not_specialize=['m'])\n"
                "def k1(x): pass\n"
                "@tjit\n"
                "def k2(x): pass\n"
                "@triton.autotune(configs=[], key=['m'])\n"
                "def k3(x): pass\n"
            ),
            "src/invariant_kernel/integrations/transformers/bad_cute.py": (
                "import cutlass.cute as cute\n"
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@cute.kernel\n"
                "class K:\n"
                "    pass\n"
                "@cute.jit\n"
                "def launch(): pass\n"
                "@dsl_user_op\n"
                "def ptx_op(): pass\n"
            ),
        }
        hits = find_integration_kernel_violations(bad_files, forbidden_kinds=ALL_INTEGRATION_KERNEL_KINDS)
        assert len(hits) == 6, hits
        for expected in ("@triton.jit", "@triton.autotune", "@cute.kernel", "@cute.jit", "@dsl_user_op"):
            assert any(expected in h for h in hits), f"missing {expected} in {hits}"

        strict_hits = find_integration_kernel_violations(
            bad_files, forbidden_kinds=STRICT_INTEGRATION_KERNEL_KINDS
        )
        assert len(strict_hits) == 4, strict_hits
        assert all("@triton.jit" not in h for h in strict_hits)

    def test_synthetic_positive_control_allows_clean_integration_decorators(self) -> None:
        clean_files = {
            "src/invariant_kernel/integrations/vllm/clean_mod.py": (
                "from dataclasses import dataclass\n"
                "import functools\n"
                "import torch\n"
                "from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_forward\n"
                "@dataclass(frozen=True)\n"
                "class Cfg:\n"
                "    eps: float = 1e-6\n"
                "@functools.lru_cache(maxsize=8)\n"
                "def cached(n: int) -> int:\n"
                "    return n\n"
                "@torch.no_grad()\n"
                "def run(x, w):\n"
                "    return sm100_rms_norm_forward(x, w)\n"
            ),
        }
        assert find_integration_kernel_violations(clean_files) == []

    def test_integrations_forbid_cute_dsl_and_triton_autotune_kernels(self) -> None:
        """Hard Gate A (strict default): integrations/ forbids @cute.kernel/@cute.jit/@dsl_user_op/@triton.autotune."""
        loaded = _load_repo_py_sources(INTEGRATIONS_ROOT)
        files = {rel: src for rel, (src, _) in loaded.items()}
        paths = {rel: p for rel, (_, p) in loaded.items()}
        violations = find_integration_kernel_violations(
            files,
            forbidden_kinds=STRICT_INTEGRATION_KERNEL_KINDS,
            repo_paths=paths,
        )
        assert not violations, (
            "Gate A layer violation: CuTe/DSL/autotune kernel(s) defined inside "
            "src/invariant_kernel/integrations/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    @pytest.mark.full
    def test_integrations_forbid_triton_jit_kernels_zero_backlog(self) -> None:
        """Hard Gate A zero-backlog closure: integrations/ must contain zero @triton.jit kernels."""
        loaded = _load_repo_py_sources(INTEGRATIONS_ROOT)
        files = {rel: src for rel, (src, _) in loaded.items()}
        paths = {rel: p for rel, (_, p) in loaded.items()}
        violations = find_integration_kernel_violations(
            files,
            forbidden_kinds=frozenset({"triton.jit"}),
            repo_paths=paths,
        )
        assert not violations, (
            f"Gate A zero-backlog closure incomplete: {len(violations)} @triton.jit kernel(s) remain "
            "inside src/invariant_kernel/integrations/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


# ============================================================================
# Test Suite — Gate B: PTX Single Source of Truth & Zero Pure Re-Export Shims
# ============================================================================


class TestGateBPtxSingleSourceAndZeroShims:
    def test_synthetic_b1_catches_duplicate_dsl_user_op_and_allows_shared_import(self) -> None:
        bad_pair = {
            "src/invariant_kernel/kernels/common/cute_ptx_math.py": (
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@dsl_user_op\n"
                "def _ldmatrix_x4(ptr): pass\n"
            ),
            "src/invariant_kernel/kernels/qwen35/linear.py": (
                "from cutlass.cutlass_dsl import dsl_user_op as op\n"
                "@op\n"
                "def _ldmatrix_x4(ptr): pass\n"
            ),
            "src/invariant_kernel/kernels/gemma4/moe/router.py": (
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@dsl_user_op\n"
                "def _custom_dup(x): pass\n"
            ),
            "src/invariant_kernel/kernels/qwen38/qsa/op.py": (
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@dsl_user_op\n"
                "def _custom_dup(x): pass\n"
            ),
        }
        hits = find_duplicate_dsl_user_ops(bad_pair)
        assert len(hits) == 2, hits
        assert any("_ldmatrix_x4" in h and "cute_ptx_math.py" in h for h in hits)
        assert any("_custom_dup" in h for h in hits)

        clean_pair = {
            "src/invariant_kernel/kernels/common/cute_ptx_math.py": (
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@dsl_user_op\n"
                "def _ldmatrix_x4(ptr): pass\n"
            ),
            "src/invariant_kernel/kernels/qwen35/linear.py": (
                "from invariant_kernel.kernels.common.cute_ptx_math import _ldmatrix_x4\n"
                "from cutlass.cutlass_dsl import dsl_user_op\n"
                "@dsl_user_op\n"
                "def _qwen35_only_op(x): return _ldmatrix_x4(x)\n"
            ),
        }
        assert find_duplicate_dsl_user_ops(clean_pair) == []

    def test_synthetic_b2_catches_reexport_shims_and_allows_init_and_real_modules(self) -> None:
        synthetic = {
            "src/invariant_kernel/pkg/__init__.py": (
                '"""Package init."""\n'
                "from .real import foo\n"
                "__all__ = ['foo']\n"
            ),
            "src/invariant_kernel/pkg/pure_shim.py": (
                '"""Compat shim."""\n'
                "from __future__ import annotations\n"
                "from .real import foo\n"
                "__all__ = ['foo']\n"
            ),
            "src/invariant_kernel/pkg/alias_shim.py": (
                "from .real import foo\n"
                "_foo = foo\n"
                "__all__ = ['foo', '_foo']\n"
            ),
            "src/invariant_kernel/pkg/real.py": (
                "CONST = 512\n"
                "def foo(x: int) -> int:\n"
                "    return x + CONST\n"
            ),
            "src/invariant_kernel/pkg/constants_only.py": (
                "REGION_SIZE = 512\n"
            ),
        }
        hits = find_pure_reexport_shims(synthetic)
        assert len(hits) == 2, hits
        assert any("pure_shim.py" in h for h in hits)
        assert any("alias_shim.py" in h for h in hits)
        assert not any("__init__.py" in h or "real.py" in h or "constants_only.py" in h for h in hits)

    def test_no_pure_reexport_shims_outside_init(self) -> None:
        """Hard Gate B2 (strict default): zero pure re-export shims under src/invariant_kernel/."""
        loaded = _load_repo_py_sources(SRC_PKG_ROOT)
        files = {rel: src for rel, (src, _) in loaded.items()}
        paths = {rel: p for rel, (_, p) in loaded.items()}
        violations = find_pure_reexport_shims(files, repo_paths=paths)
        assert not violations, (
            "Gate B2 violation: pure re-export shim(s) found outside __init__.py:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    @pytest.mark.full
    def test_dsl_user_op_single_source_of_truth_zero_backlog(self) -> None:
        """Hard Gate B1 zero-backlog closure: zero duplicated @dsl_user_op definitions under kernels/."""
        loaded = _load_repo_py_sources(KERNELS_ROOT)
        files = {rel: src for rel, (src, _) in loaded.items()}
        paths = {rel: p for rel, (_, p) in loaded.items()}
        violations = find_duplicate_dsl_user_ops(files, repo_paths=paths)
        assert not violations, (
            f"Gate B1 zero-backlog closure incomplete: {len(violations)} duplicated @dsl_user_op "
            "primitive(s) remain under src/invariant_kernel/kernels/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


# ============================================================================
# Test Suite — Gate C: Always-False Dead Switches & Orphan Modules
# ============================================================================


class TestGateCDeadSwitchesAndOrphanModules:
    def test_synthetic_c1_catches_dead_switches_and_ignores_mutated_or_patched_flags(self) -> None:
        src_files = {
            "src/invariant_kernel/mod_dead.py": (
                "_DEAD_CONST = False\n"
                "_MUTATED = False\n"
                "_OK_OPT_OUT = False  # dead-code-ok: intentional compile flag\n"
                "def _dead_pred() -> bool:\n"
                '    """Always false."""\n'
                "    return False\n"
                "def _patched_pred() -> bool:\n"
                "    return False\n"
                "class Base:\n"
                "    def supports_feature(self) -> bool:\n"
                "        return False\n"
                "def enable() -> None:\n"
                "    global _MUTATED\n"
                "    _MUTATED = True\n"
                "def run(cond: bool, _DEAD_CONST_SHADOW: bool = False) -> int:\n"
                "    if cond and _DEAD_CONST:\n"
                "        return 1\n"
                "    if _MUTATED:\n"
                "        return 2\n"
                "    if _OK_OPT_OUT:\n"
                "        return 3\n"
                "    if _dead_pred():\n"
                "        return 4\n"
                "    if _patched_pred():\n"
                "        return 5\n"
                "    return 0\n"
            ),
            "src/invariant_kernel/mod_caller.py": (
                "from invariant_kernel.mod_dead import _dead_pred as dp\n"
                "def f():\n"
                "    return 1 if dp() else 0\n"
            ),
        }
        all_files = {
            **src_files,
            "src/invariant_kernel/runtime_hook.py": (
                "def install_hook():\n"
                "    import invariant_kernel.mod_dead as mod_dead\n"
                "    setattr(mod_dead, '_patched_pred', lambda: True)\n"
            ),
            "tests/test_mod.py": (
                "def test_zombie_patch_does_not_immunize_dead_const(monkeypatch):\n"
                '    monkeypatch.setattr("invariant_kernel.mod_dead._DEAD_CONST", True)\n'
            ),
        }
        hits = find_always_false_dead_switches(src_files, all_repo_py_files=all_files)
        assert len(hits) == 2, hits
        assert any("_DEAD_CONST" in h for h in hits)
        assert any("_dead_pred" in h and "mod_caller.py" in h for h in hits)
        assert not any("_MUTATED" in h or "_OK_OPT_OUT" in h or "_patched_pred" in h for h in hits)

    def test_synthetic_c2_catches_orphan_module_and_accepts_imports_entrypoints_and_markers(self) -> None:
        synthetic = {
            "src/invariant_kernel/__init__.py": "from .live_rel import x\n",
            "src/invariant_kernel/live_rel.py": "x = 1\n",
            "src/invariant_kernel/live_entry.py": "def register(): pass\n",
            "src/invariant_kernel/live_opt_out.py": "# dead-code-ok: dynamic hook\nVAL = 1\n",
            "src/invariant_kernel/orphan_mod.py": (
                '"""Self-referencing docstring invariant_kernel.orphan_mod."""\n'
                "import invariant_kernel.orphan_mod\n"
                "DEAD = 42\n"
            ),
            "src/invariant_kernel/test_only_zombie.py": (
                '"""Mentions invariant_kernel.orphan_mod only in docstring."""\n'
                "from invariant_kernel.live_rel import x\n"
            ),
            "src/invariant_kernel/dead_cluster_a.py": (
                "from .dead_cluster_b import B\n"
                "A = B + 1\n"
            ),
            "src/invariant_kernel/dead_cluster_b.py": (
                "from .dead_cluster_a import A\n"
                "B = A + 1\n"
            ),
            "pyproject.toml": (
                '[project.entry-points."vllm.general_plugins"]\n'
                'p = "invariant_kernel.live_entry:register"\n'
            ),
            "tests/test_live.py": (
                "import invariant_kernel.test_only_zombie\n"
                "import invariant_kernel.dead_cluster_a\n"
            ),
        }
        hits = find_orphan_src_modules(synthetic)
        assert len(hits) == 4, hits
        for expected in (
            "src/invariant_kernel/orphan_mod.py",
            "src/invariant_kernel/test_only_zombie.py",
            "src/invariant_kernel/dead_cluster_a.py",
            "src/invariant_kernel/dead_cluster_b.py",
        ):
            assert any(expected in h for h in hits), f"missing {expected} in {hits}"

    def test_no_orphan_src_modules(self) -> None:
        """Hard Gate C2 (strict default): every non-__init__.py module under src/invariant_kernel/ is reachable from non-test roots."""
        texts, paths = _load_repo_reference_files()
        orphans = find_orphan_src_modules(texts, repo_paths=paths)
        assert not orphans, (
            f"Gate C2 violation: {len(orphans)} unreachable/orphan module(s) under src/invariant_kernel/ "
            "(excluding tests/ references):\n"
            + "\n".join(f"  - {o}" for o in orphans)
        )

    def test_synthetic_c2_strict_runtime_reachability_and_dead_function_masking(self) -> None:
        """Negative & positive controls for runtime-only roots and dead-function-masked modules."""
        synthetic = {
            "src/invariant_kernel/__init__.py": "from .live_core import run\n",
            "src/invariant_kernel/live_core.py": (
                "def _called_helper():\n"
                "    from .live_via_called_priv import ok\n"
                "    return ok\n"
                "def _dead_private_fn():\n"
                "    from .dead_masked import combine\n"
                "    return combine\n"
                "def build_cls():\n"
                "    class _Hook:\n"
                "        def custom_sampler(self):\n"
                "            from .live_via_nested_method import wrap\n"
                "            return wrap\n"
                "    return _Hook\n"
                "def run():\n"
                "    return _called_helper(), build_cls()\n"
            ),
            "src/invariant_kernel/live_via_called_priv.py": "ok = 1\n",
            "src/invariant_kernel/live_via_nested_method.py": "wrap = 2\n",
            "src/invariant_kernel/live_entrypoint.py": "def register(): pass\n",
            "src/invariant_kernel/tool_only_orphan.py": "TOOL_ONLY = 1\n",
            "src/invariant_kernel/dead_masked.py": (
                "from .dead_transitive import helper\n"
                "def combine(): return helper()\n"
            ),
            "src/invariant_kernel/dead_transitive.py": "def helper(): return 0\n",
            "tools/precompile_kernels.py": "import invariant_kernel.tool_only_orphan\nimport invariant_kernel.dead_masked\n",
            "pyproject.toml": (
                '[project.entry-points."vllm.general_plugins"]\n'
                'p = "invariant_kernel.live_entrypoint:register"\n'
            ),
        }
        hits = find_runtime_unreachable_src_modules(synthetic)
        assert len(hits) == 3, hits
        assert any("tool_only_orphan.py" in h and "runtime-only roots" in h for h in hits), hits
        assert any("dead_masked.py" in h and "_dead_private_fn" in h for h in hits), hits
        assert any("dead_transitive.py" in h for h in hits), hits
        assert not any(
            h.startswith(f"src/invariant_kernel/{ok}")
            for ok in ("live_core.py", "live_via_called_priv.py", "live_via_nested_method.py", "live_entrypoint.py")
            for h in hits
        ), hits

    def test_no_runtime_unreachable_or_dead_function_masked_src_modules(self) -> None:
        """Hard Gate C2 (strict runtime-only): zero orphan or zero-caller-function-masked src/ modules."""
        texts, paths = _load_repo_reference_files()
        violations = find_runtime_unreachable_src_modules(texts, repo_paths=paths)
        assert not violations, (
            f"Gate C2 strict runtime reachability violation ({len(violations)} module(s), "
            "excluding tools/ and tests/ roots):\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_synthetic_c3_tarjan_scc_catches_top_level_cycles_and_allows_deferred_imports(self) -> None:
        """Negative & positive controls for Tarjan SCC top-level import acyclicity."""
        cyclic = {
            "src/invariant_kernel/pkg/__init__.py": "from .init_child import X\nCONST = 1\n",
            "src/invariant_kernel/pkg/init_child.py": "from . import CONST\nX = CONST\n",
            "src/invariant_kernel/pkg/a.py": "from .b import B\nA = B\n",
            "src/invariant_kernel/pkg/b.py": "from .c import C\nB = C\n",
            "src/invariant_kernel/pkg/c.py": "from .a import A\nC = A\n",
            "src/invariant_kernel/pkg/deferred_1.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from .deferred_2 import D2\n"
                "def f():\n"
                "    from .deferred_2 import D2\n"
                "    return D2\n"
            ),
            "src/invariant_kernel/pkg/deferred_2.py": (
                "from .deferred_1 import f\n"
                "D2 = f\n"
            ),
            "src/invariant_kernel/sub/__init__.py": "from .leaf import VAL\n",
            "src/invariant_kernel/sub/common.py": "BASE = 1\n",
            "src/invariant_kernel/sub/leaf.py": "from . import common\nVAL = common.BASE\n",
        }
        cycles = find_top_level_import_cycles(cyclic)
        assert cycles == [
            ["invariant_kernel.pkg", "invariant_kernel.pkg.init_child"],
            [
                "invariant_kernel.pkg.a",
                "invariant_kernel.pkg.b",
                "invariant_kernel.pkg.c",
            ],
        ], cycles

    def test_src_top_level_imports_are_acyclic(self) -> None:
        """Hard Gate C3: top-level explicit AST imports across src/invariant_kernel/ must have 0 SCC cycles."""
        src_loaded = _load_repo_py_sources(SRC_PKG_ROOT)
        src_files = {rel: src for rel, (src, _) in src_loaded.items()}
        src_paths = {rel: p for rel, (_, p) in src_loaded.items()}
        cycles = find_top_level_import_cycles(src_files, repo_paths=src_paths)
        assert not cycles, (
            f"Gate C3 violation: {len(cycles)} top-level circular import SCC(s) in src/invariant_kernel/:\n"
            + "\n".join(f"  - {' <-> '.join(c)}" for c in cycles)
        )

    def test_no_always_false_dead_switches_zero_backlog(self) -> None:
        """Hard Gate C1 (strict default): zero always-False dead switches in src/invariant_kernel/."""
        src_loaded = _load_repo_py_sources(SRC_PKG_ROOT)
        src_files = {rel: src for rel, (src, _) in src_loaded.items()}
        all_texts, all_paths = _load_repo_reference_files()
        all_py = {rel: txt for rel, txt in all_texts.items() if rel.endswith(".py")}
        violations = find_always_false_dead_switches(
            src_files,
            all_repo_py_files=all_py,
            repo_paths=all_paths,
        )
        assert not violations, (
            f"Gate C1 violation: {len(violations)} always-False dead switch(es) "
            "remain in src/invariant_kernel/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


# ---------------------------------------------------------------------------
# Universal Integration Hardcoded Head/Dim & Benchmark Hygiene Contracts
# ---------------------------------------------------------------------------

_HEAD_DIM_READ_ATTRS: frozenset[str] = frozenset(
    {
        "num_k_heads",
        "num_v_heads",
        "num_heads",
        "num_attention_heads",
        "num_key_value_heads",
    }
)


def find_hardcoded_head_dims_in_dynamic_view_functions(
    tree: ast.Module,
    rel_path: str,
) -> list[str]:
    """Flag literal head counts or hidden sizes in ``.view()``/``.reshape()`` when head attrs are read."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_src = ast.unparse(node)
        if not any(attr in func_src for attr in _HEAD_DIM_READ_ATTRS):
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in ("view", "reshape")
            ):
                bad_lits = [
                    arg.value
                    for arg in sub.args
                    if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, int)
                    and not isinstance(arg.value, bool)
                    and arg.value >= 16
                    and arg.value not in (64, 128, 256, 512)
                ]
                if bad_lits:
                    violations.append(
                        f"{rel_path}:{sub.lineno} ({node.name}): `.{sub.func.attr}(...)` "
                        f"hardcodes dimension/head literal {bad_lits} while function already reads num_*_heads"
                    )
    return violations


def test_integrations_no_hardcoded_head_dims_when_reading_num_heads() -> None:
    """Integrations reading dynamic ``num_*_heads`` must not hardcode head counts or ``H*D`` in ``view``/``reshape``."""
    violations: list[str] = []
    for py_path in iter_repo_python_files(INTEGRATIONS_ROOT):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = parse_ast_or_none(py_path)
        if tree is not None:
            violations.extend(find_hardcoded_head_dims_in_dynamic_view_functions(tree, rel))
    assert not violations, (
        "Hardcoded head/hidden literal(s) in dynamic integration view/reshape:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )

    bad_src = """
def _forward(self, z_raw, core):
    hv = int(getattr(self, "num_v_heads", 32))
    z = z_raw.view(-1, 32, 128)
    return core.view(-1, 4096)
"""
    good_src = """
def _forward(self, z_raw, core):
    hv = int(getattr(self, "num_v_heads", 32))
    z = z_raw.view(-1, hv, 128)
    return core.view(-1, hv * 128)
"""
    assert len(find_hardcoded_head_dims_in_dynamic_view_functions(ast.parse(bad_src), "syn.py")) == 2
    assert find_hardcoded_head_dims_in_dynamic_view_functions(ast.parse(good_src), "syn.py") == []


def test_kernel_benchmark_adapters_use_shared_memory_probe_and_no_dead_keys() -> None:
    """Benchmark adapters must use ``measurement.probe_call_memory`` and avoid dead ``in_place_outputs`` keys."""
    kbench_root = REPO_ROOT / "tools" / "kernel_benchmark"
    assert kbench_root.is_dir(), "Missing tools/kernel_benchmark/"
    violations: list[str] = []
    for py_path in iter_repo_python_files(kbench_root):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        text = read_text_cached(py_path)
        if '"in_place_outputs"' in text or "'in_place_outputs'" in text:
            violations.append(f"{rel}: dead metadata key `in_place_outputs` must be removed")
        if rel != "tools/kernel_benchmark/measurement.py" and "max_memory_allocated" in text:
            tree = parse_ast_or_none(py_path)
            if tree is not None:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "max_memory_allocated"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: direct `max_memory_allocated()` outside `measurement.py`; "
                            "reuse `measurement.probe_call_memory(...)`"
                        )
    assert not violations, (
        "Kernel benchmark hygiene violation(s):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )
