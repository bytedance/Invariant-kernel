# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared dynamic architecture reachability edges for static AST contract gates."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path
import re

ARCH_PROFILES_PKG = "invariant_kernel.kernels.common.arch_profiles"
_CONV_PREFIX_RE = re.compile(r"^sm\d+_(.+)$")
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
