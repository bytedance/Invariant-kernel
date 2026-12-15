# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Hot-path hygiene contract suite (Layer 1 AST gates + Layer 2 GPU runtime matrix).

Layer 1a (CPU, always runs under ``pytest --contract``):
    Walks ``src/invariant_kernel/kernels/**/*.py`` and
    ``src/invariant_kernel/integrations/vllm/**/*.py`` via
    ``tests._abi.ast_walkers.parse_ast`` and fails on any unannotated host-sync
    or implicit sync trigger inside hot-path functions unless that line or an
    enclosing block header carries ``# host-sync-ok: <reason>``.

Layer 1b (CPU, always runs under ``pytest --contract``):
    Walks ``src/invariant_kernel/kernels/**/*.py`` and requires any module
    calling ``dist.all_gather*``, ``dist.all_to_all*``, or ``dist.all_reduce``
    to also reference ``_symmetric_memory`` / ``symm_mem`` or carry an explicit
    ``# p2p-exempt: <reason>`` annotation.

Layer 1c (CPU, always runs under ``pytest --contract``):
    Bans raw ``.multi_processor_count`` accesses and literal ``148`` SM counts
    across ``src/invariant_kernel/kernels/`` (outside ``kernels/common/arch.py``)
    with a monotonic ratchet on unmigrated legacy sites.

Layer 1d (CPU, always runs under ``pytest --contract``):
    Bans shape-keyed ``_plans`` / ``OrderedDict`` caches across
    ``src/invariant_kernel/integrations/vllm/`` unless explicitly annotated
    with ``# shape-cache-ok: <reason>``.

Layer 1e (CPU, always runs under ``pytest --contract``):
    Ensures ``kernels/gemma4/swa/backward_cute.py`` and FA4 backward callers
    never pass ``deterministic=False``.

Layer 2 (SM100 GPU, skipped cleanly on CPU via ``require_sm100``):
    Drives ``KERNEL_CONTRACT_REGISTRY`` through ``assert_zero_host_sync`` and
    ``assert_cuda_graph_changed_input_0ulp`` across core SM100 kernels
    (``common/rms_norm``, ``common/moe/sm100_swiglu``, ``gemma4/swa`` fwd+bwd,
    ``qwen38/qsa`` decode, ``gdn/cute_decode_fused``) and verifies runtime
    negative controls under ``torch.cuda.set_sync_debug_mode("error")``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import pytest
import torch

from _abi.ast_walkers import parse_ast as _parse_ast
from _shared.cuda import require_sm100
from _shared.loaders import REPO_ROOT
from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
)

__all__ = [
    "KERNEL_CONTRACT_REGISTRY",
    "KernelContractSpec",
    "assert_cuda_graph_changed_input_0ulp",
    "assert_zero_host_sync",
    "find_bare_distributed_collectives",
    "find_bare_distributed_collectives_in_source",
    "find_fa4_determinism_violations",
    "find_fa4_determinism_violations_in_source",
    "find_shape_cache_violations",
    "find_shape_cache_violations_in_source",
    "find_sm_count_violations",
    "find_sm_count_violations_in_source",
    "find_unannotated_host_syncs",
    "find_unannotated_host_syncs_in_source",
]

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"
VLLM_ROOT = SRC_ROOT / "integrations" / "vllm"

SKIP_REASON_SM100 = "Hotpath GPU hygiene contracts require SM100/B200"

_EXACT_HOTPATH_NAMES: frozenset[str] = frozenset(
    {
        "forward",
        "run",
        "decode",
        "prefill",
        "preprocess_state",
        "dispatch",
        "combine",
        "sample",
        "execute_model",
    }
)
_EXPLICIT_SYNC_ATTRS: frozenset[str] = frozenset({"cpu", "tolist", "item", "numpy"})
_IMPLICIT_SYNC_ATTRS: frozenset[str] = frozenset({"nonzero", "unique"})
_SCALAR_CAST_FUNCS: frozenset[str] = frozenset({"int", "float", "bool"})
_NUMPY_RECEIVER_NAMES: frozenset[str] = frozenset({"np", "numpy"})

_HOST_SYNC_OK_RE = re.compile(r"#\s*host-sync-ok:\s*\S+")
_P2P_EXEMPT_RE = re.compile(r"#\s*p2p-exempt:\s*\S+")
_DISTRIBUTED_COLLECTIVE_PREFIXES = ("all_gather", "all_to_all")
_DISTRIBUTED_COLLECTIVE_EXACT: frozenset[str] = frozenset({"all_reduce"})
_P2P_IDENTIFIERS: frozenset[str] = frozenset({"_symmetric_memory", "symm_mem"})


@dataclass(frozen=True)
class HotpathSyncViolation:
    """An unannotated explicit or implicit host-sync call in a hot-path function."""

    file: str
    lineno: int
    function: str
    call: str
    line_text: str


@dataclass(frozen=True)
class DistributedCollectiveViolation:
    """A bare distributed collective call lacking P2P symmetric-memory or exemption."""

    file: str
    lineno: int
    call: str
    line_text: str


def _is_hotpath_function_name(name: str) -> bool:
    return (
        name in _EXACT_HOTPATH_NAMES
        or name.startswith("_forward")
        or name.endswith(("_forward", "_decode", "_run", "_prefill", "_varlen", "_decode_step"))
        or "_forward" in name
    )


def _collect_hotpath_function_names(tree: ast.Module) -> set[str]:
    """Propagate hot-path status across intra-file calls (``fn()``, ``self.fn()``, ``cls.fn()``)."""
    funcs_by_name: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs_by_name.setdefault(node.name, []).append(node)

    visited = {name for name in funcs_by_name if _is_hotpath_function_name(name)}
    queue = list(visited)
    while queue:
        cur = queue.pop()
        for fn_node in funcs_by_name.get(cur, ()):
            for sub in ast.walk(fn_node):
                if not isinstance(sub, ast.Call):
                    continue
                callee: str | None = None
                if isinstance(sub.func, ast.Name):
                    callee = sub.func.id
                elif (
                    isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in ("self", "cls")
                ):
                    callee = sub.func.attr
                if callee and callee in funcs_by_name and callee not in visited:
                    visited.add(callee)
                    queue.append(callee)
    return visited


def _is_collective_attr(attr: str) -> bool:
    return attr in _DISTRIBUTED_COLLECTIVE_EXACT or attr.startswith(
        _DISTRIBUTED_COLLECTIVE_PREFIXES
    )


def _line_matches_tag(
    lines: list[str],
    candidate_linenos: set[int],
    pattern: re.Pattern[str],
) -> bool:
    for lineno in candidate_linenos:
        if 1 <= lineno <= len(lines) and pattern.search(lines[lineno - 1]):
            return True
    return False


def _header_lines_for_stmt(stmt: ast.stmt) -> set[int]:
    """Return the header line(s) of a compound statement before its body."""
    body = getattr(stmt, "body", None)
    if isinstance(body, list) and body:
        first_body = body[0].lineno
        if first_body > stmt.lineno:
            return set(range(stmt.lineno, first_body))
    return {stmt.lineno}


def _find_keyword_header_line(
    lines: list[str],
    before_lineno: int,
    keyword: str,
    min_lineno: int,
) -> set[int]:
    """Locate the ``else:`` or ``finally:`` header line preceding a branch body."""
    for lineno in range(before_lineno - 1, max(0, min_lineno - 1), -1):
        stripped = lines[lineno - 1].lstrip()
        if stripped.startswith(f"{keyword}:"):
            return {lineno}
    return set()


def _is_host_subscript_target(target: ast.AST) -> bool:
    """Return True for known CPU-only / metadata subscripts like ``x.shape[0]``."""
    if isinstance(target, ast.Attribute):
        if target.attr in ("shape", "stride"):
            return True
        if target.attr.endswith(("_cpu", "_np")):
            return True
    if isinstance(target, ast.Name) and target.id.endswith(("_cpu", "_np")):
        return True
    return False


def _collect_torch_imports(
    tree: ast.Module,
) -> tuple[set[str], set[str], set[str]]:
    """Collect local aliases for ``torch.cuda``, ``torch``, and direct sync helpers."""
    torch_names: set[str] = {"torch"}
    cuda_names: set[str] = set()
    direct_sync_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                if alias.name == "torch":
                    torch_names.add(local)
                elif alias.name == "torch.cuda":
                    cuda_names.add(alias.asname or "torch.cuda")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == "torch":
                    if alias.name == "cuda":
                        cuda_names.add(local)
                    elif alias.name in _IMPLICIT_SYNC_ATTRS:
                        direct_sync_names.add(local)
                elif mod == "torch.cuda" and alias.name == "synchronize":
                    direct_sync_names.add(local)
    return torch_names, cuda_names, direct_sync_names


def _classify_host_sync_call(
    node: ast.Call,
    torch_names: set[str],
    cuda_names: set[str],
    direct_sync_names: set[str],
) -> str | None:
    """Return a short label if ``node`` is an explicit or implicit host-sync call."""
    fn = node.func
    if isinstance(fn, ast.Attribute):
        if fn.attr in _EXPLICIT_SYNC_ATTRS:
            return f".{fn.attr}()"
        if fn.attr in _IMPLICIT_SYNC_ATTRS:
            if (
                isinstance(fn.value, ast.Name)
                and fn.value.id in _NUMPY_RECEIVER_NAMES
            ):
                return None
            if isinstance(fn.value, ast.Name) and fn.value.id in torch_names:
                return f"torch.{fn.attr}()"
            return f".{fn.attr}()"
        if fn.attr == "synchronize":
            if (
                isinstance(fn.value, ast.Attribute)
                and isinstance(fn.value.value, ast.Name)
                and fn.value.value.id in torch_names
                and fn.value.attr == "cuda"
            ):
                return "torch.cuda.synchronize()"
            if isinstance(fn.value, ast.Name) and fn.value.id in cuda_names:
                return f"{fn.value.id}.synchronize()"
            return ".synchronize()"
    elif isinstance(fn, ast.Name):
        if fn.id in direct_sync_names:
            return f"{fn.id}()"
        if (
            fn.id in _SCALAR_CAST_FUNCS
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Subscript)
            and not _is_host_subscript_target(node.args[0].value)
        ):
            return f"{fn.id}(tensor[...])"
    return None


class _HotpathSyncVisitor(ast.NodeVisitor):
    """AST visitor collecting unannotated host-sync calls inside hot-path functions."""

    def __init__(self, tree: ast.Module, lines: list[str], filename: str) -> None:
        self.lines = lines
        self.filename = filename
        self.torch_names, self.cuda_names, self.direct_sync_names = (
            _collect_torch_imports(tree)
        )
        self.hotpath_fn_names = _collect_hotpath_function_names(tree)
        self.fn_stack: list[str] = []
        self.block_header_stack: list[set[int]] = []
        self.violations: list[HotpathSyncViolation] = []

    def _in_hot_path(self) -> bool:
        return any(name in self.hotpath_fn_names for name in self.fn_stack)

    def _active_block_headers(self) -> set[int]:
        headers: set[int] = set()
        for entry in self.block_header_stack:
            headers |= entry
        return headers

    def _visit_stmt_list(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        self.fn_stack.append(node.name)
        self._visit_stmt_list(node.body)
        self.fn_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        self._visit_stmt_list(node.body)
        self.block_header_stack.pop()
        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                self.visit(node.orelse[0])
            else:
                else_lines = _find_keyword_header_line(
                    self.lines,
                    node.orelse[0].lineno,
                    "else",
                    node.lineno,
                )
                self.block_header_stack.append(else_lines)
                self._visit_stmt_list(node.orelse)
                self.block_header_stack.pop()

    def _visit_compound(self, node: ast.stmt, header_lines: set[int]) -> None:
        self.block_header_stack.append(header_lines)
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        self.block_header_stack.pop()

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        self._visit_stmt_list(node.body)
        self.block_header_stack.pop()

    visit_AsyncWith = visit_With

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        self._visit_stmt_list(node.body)
        self.block_header_stack.pop()
        if node.orelse:
            else_lines = _find_keyword_header_line(
                self.lines,
                node.orelse[0].lineno,
                "else",
                node.lineno,
            )
            self.block_header_stack.append(else_lines)
            self._visit_stmt_list(node.orelse)
            self.block_header_stack.pop()

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        self._visit_stmt_list(node.body)
        self.block_header_stack.pop()
        if node.orelse:
            else_lines = _find_keyword_header_line(
                self.lines,
                node.orelse[0].lineno,
                "else",
                node.lineno,
            )
            self.block_header_stack.append(else_lines)
            self._visit_stmt_list(node.orelse)
            self.block_header_stack.pop()

    def visit_Try(self, node: ast.Try) -> None:
        self.block_header_stack.append(_header_lines_for_stmt(node))
        self._visit_stmt_list(node.body)
        self.block_header_stack.pop()
        for handler in node.handlers:
            self.block_header_stack.append(_header_lines_for_stmt(handler))
            self._visit_stmt_list(handler.body)
            self.block_header_stack.pop()
        if node.orelse:
            else_lines = _find_keyword_header_line(
                self.lines,
                node.orelse[0].lineno,
                "else",
                node.lineno,
            )
            self.block_header_stack.append(else_lines)
            self._visit_stmt_list(node.orelse)
            self.block_header_stack.pop()
        if node.finalbody:
            finally_lines = _find_keyword_header_line(
                self.lines,
                node.finalbody[0].lineno,
                "finally",
                node.lineno,
            )
            self.block_header_stack.append(finally_lines)
            self._visit_stmt_list(node.finalbody)
            self.block_header_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if self._in_hot_path():
            label = _classify_host_sync_call(
                node,
                self.torch_names,
                self.cuda_names,
                self.direct_sync_names,
            )
            if label is not None:
                end_lineno = getattr(node, "end_lineno", None) or node.lineno
                call_lines = set(range(node.lineno, end_lineno + 1))
                candidate_lines = call_lines | self._active_block_headers()
                if not _line_matches_tag(self.lines, candidate_lines, _HOST_SYNC_OK_RE):
                    line_text = (
                        self.lines[node.lineno - 1].strip()
                        if 1 <= node.lineno <= len(self.lines)
                        else ""
                    )
                    self.violations.append(
                        HotpathSyncViolation(
                            file=self.filename,
                            lineno=node.lineno,
                            function=".".join(self.fn_stack),
                            call=label,
                            line_text=line_text,
                        )
                    )
        self.generic_visit(node)


def find_unannotated_host_syncs_in_source(
    source: str,
    filename: str = "<memory>",
    *,
    tree: ast.Module | None = None,
) -> list[HotpathSyncViolation]:
    """Return unannotated hot-path host-sync calls found in Python ``source``."""
    parsed = tree if tree is not None else ast.parse(source, filename=filename)
    lines = source.splitlines()
    visitor = _HotpathSyncVisitor(parsed, lines, filename)
    visitor.visit(parsed)
    return visitor.violations


def find_unannotated_host_syncs(path: Path) -> list[HotpathSyncViolation]:
    """Parse ``path`` via ``tests._abi.ast_walkers.parse_ast`` and audit hot paths."""
    source = path.read_text(encoding="utf-8")
    tree = _parse_ast(path)
    rel = (
        str(path.relative_to(REPO_ROOT))
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )
    return find_unannotated_host_syncs_in_source(source, rel, tree=tree)


def _collect_distributed_bindings(tree: ast.Module) -> tuple[set[str], set[str], bool]:
    """Return ``(dist_aliases, direct_collectives, has_p2p_ref)`` for a module."""
    dist_aliases: set[str] = {"dist"}
    direct_collectives: set[str] = set()
    has_p2p_ref = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "torch.distributed":
                    dist_aliases.add(alias.asname or "torch.distributed")
                if any(tok in alias.name for tok in _P2P_IDENTIFIERS) or (
                    alias.asname and any(tok in alias.asname for tok in _P2P_IDENTIFIERS)
                ):
                    has_p2p_ref = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in _P2P_IDENTIFIERS):
                has_p2p_ref = True
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == "torch" and alias.name == "distributed":
                    dist_aliases.add(local)
                elif mod == "torch.distributed":
                    if _is_collective_attr(alias.name):
                        direct_collectives.add(local)
                    if any(tok in alias.name for tok in _P2P_IDENTIFIERS):
                        has_p2p_ref = True
                if any(tok in local for tok in _P2P_IDENTIFIERS):
                    has_p2p_ref = True
        elif isinstance(node, ast.Attribute):
            if any(tok in node.attr for tok in _P2P_IDENTIFIERS):
                has_p2p_ref = True
        elif isinstance(node, ast.Name):
            if any(tok in node.id for tok in _P2P_IDENTIFIERS):
                has_p2p_ref = True
    return dist_aliases, direct_collectives, has_p2p_ref


class _DistributedCollectiveVisitor(ast.NodeVisitor):
    """AST visitor locating bare ``dist.all_*`` collective calls without P2P exemption."""

    def __init__(
        self,
        lines: list[str],
        filename: str,
        dist_aliases: set[str],
        direct_collectives: set[str],
    ) -> None:
        self.lines = lines
        self.filename = filename
        self.dist_aliases = dist_aliases
        self.direct_collectives = direct_collectives
        self.block_header_stack: list[set[int]] = []
        self.violations: list[DistributedCollectiveViolation] = []
        self._module_header_exempt = _line_matches_tag(
            lines, set(range(1, min(len(lines), 30) + 1)), _P2P_EXEMPT_RE
        )

    def _active_block_headers(self) -> set[int]:
        headers: set[int] = set()
        for entry in self.block_header_stack:
            headers |= entry
        return headers

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        for stmt in node.body:
            self.visit(stmt)
        self.block_header_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        for stmt in node.body:
            self.visit(stmt)
        self.block_header_stack.pop()

    visit_AsyncWith = visit_With

    def visit_Call(self, node: ast.Call) -> None:
        label: str | None = None
        fn = node.func
        if isinstance(fn, ast.Attribute) and _is_collective_attr(fn.attr):
            if isinstance(fn.value, ast.Name) and fn.value.id in self.dist_aliases:
                label = f"{fn.value.id}.{fn.attr}()"
            elif (
                isinstance(fn.value, ast.Attribute)
                and isinstance(fn.value.value, ast.Name)
                and fn.value.value.id == "torch"
                and fn.value.attr == "distributed"
            ):
                label = f"torch.distributed.{fn.attr}()"
        elif isinstance(fn, ast.Name) and fn.id in self.direct_collectives:
            label = f"{fn.id}()"

        if label is not None and not self._module_header_exempt:
            end_lineno = getattr(node, "end_lineno", None) or node.lineno
            candidate_lines = set(range(node.lineno, end_lineno + 1)) | self._active_block_headers()
            if not _line_matches_tag(self.lines, candidate_lines, _P2P_EXEMPT_RE):
                line_text = (
                    self.lines[node.lineno - 1].strip()
                    if 1 <= node.lineno <= len(self.lines)
                    else ""
                )
                self.violations.append(
                    DistributedCollectiveViolation(
                        file=self.filename,
                        lineno=node.lineno,
                        call=label,
                        line_text=line_text,
                    )
                )
        self.generic_visit(node)


def find_bare_distributed_collectives_in_source(
    source: str,
    filename: str = "<memory>",
    *,
    tree: ast.Module | None = None,
) -> list[DistributedCollectiveViolation]:
    """Return bare ``dist.all_*`` calls in ``source`` lacking P2P or ``# p2p-exempt``."""
    parsed = tree if tree is not None else ast.parse(source, filename=filename)
    dist_aliases, direct_collectives, has_p2p_ref = _collect_distributed_bindings(parsed)
    if has_p2p_ref:
        return []
    lines = source.splitlines()
    visitor = _DistributedCollectiveVisitor(
        lines, filename, dist_aliases, direct_collectives
    )
    visitor.visit(parsed)
    return visitor.violations


def find_bare_distributed_collectives(path: Path) -> list[DistributedCollectiveViolation]:
    """Parse ``path`` via ``tests._abi.ast_walkers.parse_ast`` and check P2P presence."""
    source = path.read_text(encoding="utf-8")
    tree = _parse_ast(path)
    rel = (
        str(path.relative_to(REPO_ROOT))
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )
    return find_bare_distributed_collectives_in_source(source, rel, tree=tree)


# ---------------------------------------------------------------------------
# Layer 1a — Zero Unannotated Host-Sync AST Gate (CPU)
# ---------------------------------------------------------------------------


def test_no_unannotated_host_syncs_in_hot_paths() -> None:
    """Every host-sync or implicit sync in kernel/vLLM hot paths must be annotated."""
    violations: list[HotpathSyncViolation] = []
    for root in (KERNELS_ROOT, VLLM_ROOT):
        for py_path in sorted(root.rglob("*.py")):
            violations.extend(find_unannotated_host_syncs(py_path))
    assert not violations, (
        "Unannotated host-sync call(s) found in hot-path functions:\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} in {v.function} ({v.call}): {v.line_text}"
            for v in violations
        )
    )


def test_host_sync_ast_gate_negative_controls() -> None:
    """Synthetic negative controls prove Layer 1a catches explicit & implicit syncs."""
    bad_source = """
import torch

def forward(x, t, idx):
    a = x.cpu()
    b = x.tolist()
    c = x.item()
    d = x.numpy()
    torch.cuda.synchronize()
    e = t.nonzero()
    f = torch.nonzero(t)
    g = torch.unique(t)
    h = int(t[0])
    i = float(t[0])
    j = bool(t[0])
    return a, b, c, d, e, f, g, h, i, j

def my_decode(x):
    return x.cpu()

def execute_model(x):
    return x.item()
"""
    violations = find_unannotated_host_syncs_in_source(bad_source, "dummy_hotpath.py")
    caught = {(v.function, v.call) for v in violations}
    assert ("forward", ".cpu()") in caught
    assert ("forward", ".tolist()") in caught
    assert ("forward", ".item()") in caught
    assert ("forward", ".numpy()") in caught
    assert ("forward", "torch.cuda.synchronize()") in caught
    assert ("forward", ".nonzero()") in caught
    assert ("forward", "torch.nonzero()") in caught
    assert ("forward", "torch.unique()") in caught
    assert ("forward", "int(tensor[...])") in caught
    assert ("forward", "float(tensor[...])") in caught
    assert ("forward", "bool(tensor[...])") in caught
    assert ("my_decode", ".cpu()") in caught
    assert ("execute_model", ".item()") in caught

    # Verify enclosing block header and inline annotations work, while empty reason fails.
    mixed_source = """
def forward(x, t, fallback):
    ok_inline = x.cpu()  # host-sync-ok: intentional offline test hook
    if fallback:  # host-sync-ok: non-graph fallback branch
        ok_block = t.tolist()
    bad_empty_reason = x.item()  # host-sync-ok:
    ok_shape = int(x.shape[0])
    return ok_inline, ok_block, bad_empty_reason, ok_shape
"""
    mixed_violations = find_unannotated_host_syncs_in_source(mixed_source, "mixed.py")
    assert len(mixed_violations) == 1
    assert mixed_violations[0].call == ".item()"
    assert mixed_violations[0].lineno == 6

    # Verify intra-file call-graph propagation catches private helpers reachable from hot paths.
    callee_source = """
def _build_meta(cu):
    return cu.cpu().tolist()

class Foo:
    def _helper(self, t):
        return t.item()

    def forward(self, t):
        return self._helper(t)

def foo_prefill_varlen(cu):
    return _build_meta(cu)

def safe_prefill_varlen(cu):
    return _exempt_helper(cu)

def _exempt_helper(cu):
    return cu.tolist()  # host-sync-ok: intentional offline fallback
"""
    callee_violations = find_unannotated_host_syncs_in_source(callee_source, "callee_hotpath.py")
    callee_caught = {(v.function, v.call) for v in callee_violations}
    assert ("_build_meta", ".cpu()") in callee_caught
    assert ("_build_meta", ".tolist()") in callee_caught
    assert ("_helper", ".item()") in callee_caught
    assert all(v.function != "_exempt_helper" for v in callee_violations)


# ---------------------------------------------------------------------------
# Layer 1b — Distributed P2P Fast-Path AST Gate (CPU)
# ---------------------------------------------------------------------------


def test_kernels_distributed_collectives_require_p2p_or_exemption() -> None:
    """Production kernel modules using NCCL collectives must also wire P2P symm_mem or exempt."""
    violations: list[DistributedCollectiveViolation] = []
    for py_path in sorted(KERNELS_ROOT.rglob("*.py")):
        if py_path.name.startswith("test_") or py_path.name.endswith("_test.py"):
            continue
        violations.extend(find_bare_distributed_collectives(py_path))
    assert not violations, (
        "Production kernel module(s) invoke dist.all_gather*/all_to_all*/all_reduce "
        "without _symmetric_memory / symm_mem or `# p2p-exempt: <reason>`:\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} ({v.call}): {v.line_text}" for v in violations
        )
    )


def test_distributed_p2p_ast_gate_negative_controls() -> None:
    """Synthetic negative control proves Layer 1b catches bare dist.all_gather_into_tensor."""
    bare_nccl = """
import torch.distributed as dist

def allgather_tokens(out, inp, group):
    dist.all_gather_into_tensor(out, inp, group=group)
    return out
"""
    violations = find_bare_distributed_collectives_in_source(bare_nccl, "bare_ep.py")
    assert len(violations) == 1
    assert violations[0].call == "dist.all_gather_into_tensor()"

    p2p_wired = """
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

def allgather_tokens(out, inp, group, use_p2p):
    if use_p2p:
        return symm_mem.rendezvous(out, group)
    dist.all_gather_into_tensor(out, inp, group=group)
    return out
"""
    assert find_bare_distributed_collectives_in_source(p2p_wired, "p2p_ep.py") == []

    exempt_control = """
import torch.distributed as dist

def handshake(peers, local, group):
    dist.all_gather_object(peers, local, group=group)  # p2p-exempt: cold init handshake
"""
    assert find_bare_distributed_collectives_in_source(exempt_control, "init.py") == []


# ---------------------------------------------------------------------------
# Layer 2 — GPU Runtime Zero-Sync & CUDA Graph Changed-Input 0-ULP Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_rms_norm_zero_host_sync_and_cudagraph_0ulp() -> None:
    """Verify Layer 2 runtime helpers pass on SM100 RMSNorm forward."""
    require_sm100(SKIP_REASON_SM100)
    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_forward

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2026)
    x_a = torch.randn((128, 2048), device=device, dtype=torch.bfloat16, generator=gen)
    w_a = torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=gen)
    x_b = torch.randn((128, 2048), device=device, dtype=torch.bfloat16, generator=gen)
    w_b = torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=gen)

    out = assert_zero_host_sync(sm100_rms_norm_forward, x_a, w_a)
    assert out.shape == x_a.shape and out.dtype == torch.bfloat16

    assert_cuda_graph_changed_input_0ulp(
        sm100_rms_norm_forward,
        (x_a, w_a),
        (x_b, w_b),
        label="sm100_rms_norm_forward",
    )


@pytest.mark.gpu
@pytest.mark.sm100
def test_assert_zero_host_sync_runtime_negative_controls() -> None:
    """Verify torch.cuda.set_sync_debug_mode('error') catches explicit & implicit syncs."""
    require_sm100(SKIP_REASON_SM100)

    device = torch.device("cuda")
    vec = torch.tensor([0, 1, 0, 2], device=device, dtype=torch.int32)
    scalar = torch.tensor(1, device=device, dtype=torch.int64)
    py_list = ["a", "b", "c"]

    with pytest.raises(RuntimeError):
        assert_zero_host_sync(lambda t: t.cpu(), vec, warmup=0)

    with pytest.raises(RuntimeError):
        assert_zero_host_sync(lambda t: t.nonzero(), vec, warmup=0)

    with pytest.raises(RuntimeError):
        assert_zero_host_sync(lambda s: int(s), scalar, warmup=0)

    with pytest.raises(RuntimeError):
        assert_zero_host_sync(lambda s: bool(s), scalar, warmup=0)

    with pytest.raises(RuntimeError):
        assert_zero_host_sync(lambda s: py_list[s], scalar, warmup=0)


# ---------------------------------------------------------------------------
# Layer 1c — Raw multi_processor_count & Literal 148 SM Count AST Gate (CPU)
# ---------------------------------------------------------------------------

_SM_COUNT_OK_RE = re.compile(r"#\s*sm-count-ok:\s*\S+")
_SM_IDENT_RE = re.compile(r"(?:^|_)(?:sm|sms|sm_count|num_sms|cta|ctas)(?:$|_)", re.IGNORECASE)
_ARCH_REL_PATH = "src/invariant_kernel/kernels/common/arch.py"
_LEGACY_LITERAL_148_SM_COUNTS: dict[str, int] = {
    "src/invariant_kernel/kernels/gdn/sm100_backward.py": 2,
}


@dataclass(frozen=True)
class SmCountViolation:
    """A raw ``.multi_processor_count`` access or hardcoded literal ``148`` SM count."""

    file: str
    lineno: int
    kind: str
    detail: str
    line_text: str


def _is_int_148(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 148


def _is_sm_name(name: str) -> bool:
    if _SM_IDENT_RE.search(name):
        return True
    lower = name.lower()
    return "sm_count" in lower or "num_sms" in lower or "sm_cta" in lower


def _target_has_sm_name(target: ast.AST) -> bool:
    if isinstance(target, ast.Name):
        return _is_sm_name(target.id)
    if isinstance(target, ast.Attribute):
        return _is_sm_name(target.attr)
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_target_has_sm_name(elt) for elt in target.elts)
    return False


class _SmCountVisitor(ast.NodeVisitor):
    """AST visitor catching raw ``.multi_processor_count`` and literal ``148`` SM counts."""

    def __init__(self, lines: list[str], filename: str) -> None:
        self.lines = lines
        self.filename = filename
        self.violations: list[SmCountViolation] = []
        self._seen: set[tuple[int, str]] = set()

    def _add(self, lineno: int, kind: str, detail: str, *, allow_tag: bool = False) -> None:
        if allow_tag and _line_matches_tag(self.lines, {lineno}, _SM_COUNT_OK_RE):
            return
        key = (lineno, kind)
        if key in self._seen:
            return
        self._seen.add(key)
        line_text = (
            self.lines[lineno - 1].strip()
            if 1 <= lineno <= len(self.lines)
            else ""
        )
        self.violations.append(
            SmCountViolation(
                file=self.filename,
                lineno=lineno,
                kind=kind,
                detail=detail,
                line_text=line_text,
            )
        )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "multi_processor_count":
            self._add(node.lineno, "raw_multi_processor_count", ".multi_processor_count")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if _is_int_148(node.value) and any(_target_has_sm_name(t) for t in node.targets):
            self._add(node.value.lineno, "literal_148_sm_count", "sm=148", allow_tag=True)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and _is_int_148(node.value) and _target_has_sm_name(node.target):
            self._add(node.value.lineno, "literal_148_sm_count", "sm=148", allow_tag=True)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        args = node.args
        pos_args = list(args.posonlyargs) + list(args.args)
        for arg, default in zip(pos_args[len(pos_args) - len(args.defaults) :], args.defaults, strict=True):
            if _is_int_148(default) and _is_sm_name(arg.arg):
                self._add(default.lineno, "literal_148_sm_count", f"{arg.arg}=148", allow_tag=True)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            if default is not None and _is_int_148(default) and _is_sm_name(arg.arg):
                self._add(default.lineno, "literal_148_sm_count", f"{arg.arg}=148", allow_tag=True)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Compare(self, node: ast.Compare) -> None:
        for expr in (node.left, *node.comparators):
            if _is_int_148(expr):
                self._add(expr.lineno, "literal_148_sm_count", "cmp_148", allow_tag=True)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, ast.Or):
            for val in node.values[1:]:
                if _is_int_148(val):
                    self._add(val.lineno, "literal_148_sm_count", "or_148", allow_tag=True)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        fn = node.func
        if (
            isinstance(fn, ast.Name)
            and fn.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "multi_processor_count"
        ):
            self._add(node.lineno, "raw_multi_processor_count", "getattr(..., 'multi_processor_count')")
        if isinstance(fn, ast.Name) and fn.id in {"min", "max"}:
            for arg in node.args:
                if _is_int_148(arg):
                    self._add(arg.lineno, "literal_148_sm_count", f"{fn.id}(..., 148)", allow_tag=True)
        self.generic_visit(node)


def find_sm_count_violations_in_source(
    source: str,
    filename: str = "<memory>",
    *,
    tree: ast.Module | None = None,
) -> list[SmCountViolation]:
    """Return raw ``.multi_processor_count`` or literal ``148`` SM-count violations."""
    parsed = tree if tree is not None else ast.parse(source, filename=filename)
    visitor = _SmCountVisitor(source.splitlines(), filename)
    visitor.visit(parsed)
    return visitor.violations


def find_sm_count_violations(path: Path) -> list[SmCountViolation]:
    """Parse ``path`` via ``tests._abi.ast_walkers.parse_ast`` and audit SM-count usage."""
    rel = (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )
    if rel == _ARCH_REL_PATH:
        return []
    source = path.read_text(encoding="utf-8")
    tree = _parse_ast(path)
    return find_sm_count_violations_in_source(source, rel, tree=tree)


def test_kernels_use_arch_sm_count_and_ban_new_literal_148() -> None:
    """Ban raw .multi_processor_count and any new literal 148 SM counts in kernels/."""
    raw_hits: list[SmCountViolation] = []
    lit_by_file: dict[str, list[SmCountViolation]] = {}

    for py_path in sorted(KERNELS_ROOT.rglob("*.py")):
        if py_path.name.startswith("test_") or py_path.name.endswith("_test.py"):
            continue
        for v in find_sm_count_violations(py_path):
            if v.kind == "raw_multi_processor_count":
                raw_hits.append(v)
            else:
                lit_by_file.setdefault(v.file, []).append(v)

    assert not raw_hits, (
        "Use invariant_kernel.kernels.common.arch.sm_count(device) instead of raw "
        ".multi_processor_count:\n"
        + "\n".join(f"  {v.file}:{v.lineno} ({v.detail}): {v.line_text}" for v in raw_hits)
    )

    unexpected_148: list[SmCountViolation] = []
    for file_rel, items in sorted(lit_by_file.items()):
        allowed_max = _LEGACY_LITERAL_148_SM_COUNTS.get(file_rel, 0)
        if len(items) > allowed_max:
            unexpected_148.extend(items[allowed_max:] if allowed_max else items)

    assert not unexpected_148, (
        "Literal 148 SM count(s) found outside kernels/common/arch.py (use arch.sm_count()):\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} ({v.detail}): {v.line_text}" for v in unexpected_148
        )
    )


def test_sm_count_ast_gate_negative_controls() -> None:
    """Synthetic negative controls prove Layer 1c catches raw multi_processor_count & 148 SM counts."""
    bad_source = """
import torch

def get_sms(device, grid):
    a = torch.cuda.get_device_properties(device).multi_processor_count
    b = getattr(torch.cuda.get_device_properties(device), "multi_processor_count")
    sm_count = 148
    NUM_SMS = 148
    if grid >= 148:
        c = min(grid, 148)
    d = _arch_sm_count(device) or 148
    head_dim = 148
    ok_exempt_sms = 148  # sm-count-ok: test calibration constant
    bad_empty_sms = 148  # sm-count-ok:
    return a, b, sm_count, NUM_SMS, c, d, head_dim, ok_exempt_sms, bad_empty_sms

def plan(sm_count: int = 148):
    return sm_count
"""
    # Check non-SM assignment vs SM-named assignment + comparison + or + default.
    violations = find_sm_count_violations_in_source(bad_source, "dummy_sm.py")
    details = {(v.lineno, v.kind, v.detail) for v in violations}
    assert (5, "raw_multi_processor_count", ".multi_processor_count") in details
    assert (6, "raw_multi_processor_count", "getattr(..., 'multi_processor_count')") in details
    assert (7, "literal_148_sm_count", "sm=148") in details
    assert (8, "literal_148_sm_count", "sm=148") in details
    assert (9, "literal_148_sm_count", "cmp_148") in details
    assert (10, "literal_148_sm_count", "min(..., 148)") in details
    assert (11, "literal_148_sm_count", "or_148") in details
    assert (14, "literal_148_sm_count", "sm=148") in details
    assert (17, "literal_148_sm_count", "sm_count=148") in details
    assert all(v.lineno not in {12, 13} for v in violations)


# ---------------------------------------------------------------------------
# Layer 1d — Shape-Keyed _plans / OrderedDict Cache AST Gate (CPU)
# ---------------------------------------------------------------------------

_SHAPE_CACHE_OK_RE = re.compile(r"#\s*shape-cache-ok:\s*\S+")
_FORBIDDEN_PLAN_CACHE_NAMES: frozenset[str] = frozenset(
    {"_plans", "_plan_cache", "_plans_cache", "shape_plans"}
)


@dataclass(frozen=True)
class ShapeCacheViolation:
    """A shape-keyed ``_plans`` or ``OrderedDict`` cache in vLLM integrations."""

    file: str
    lineno: int
    kind: str
    line_text: str


class _ShapeCacheVisitor(ast.NodeVisitor):
    """AST visitor catching unannotated ``_plans`` / ``OrderedDict`` caches."""

    def __init__(self, lines: list[str], filename: str) -> None:
        self.lines = lines
        self.filename = filename
        self.block_header_stack: list[set[int]] = []
        self.violations: list[ShapeCacheViolation] = []
        self._seen: set[tuple[int, str]] = set()

    def _active_headers(self) -> set[int]:
        headers: set[int] = set()
        for entry in self.block_header_stack:
            headers |= entry
        return headers

    def _record(self, lineno: int, kind: str) -> None:
        candidate_lines = {lineno} | self._active_headers()
        if _line_matches_tag(self.lines, candidate_lines, _SHAPE_CACHE_OK_RE):
            return
        key = (lineno, kind)
        if key in self._seen:
            return
        self._seen.add(key)
        line_text = (
            self.lines[lineno - 1].strip()
            if 1 <= lineno <= len(self.lines)
            else ""
        )
        self.violations.append(
            ShapeCacheViolation(
                file=self.filename,
                lineno=lineno,
                kind=kind,
                line_text=line_text,
            )
        )

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        for stmt in node.body:
            self.visit(stmt)
        self.block_header_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        self.block_header_stack.append(_header_lines_for_stmt(node))
        for stmt in node.body:
            self.visit(stmt)
        self.block_header_stack.pop()

    visit_AsyncWith = visit_With

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "OrderedDict":
                self._record(node.lineno, "OrderedDict")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "OrderedDict":
            self._record(node.lineno, "OrderedDict")
        elif node.attr in _FORBIDDEN_PLAN_CACHE_NAMES:
            self._record(node.lineno, node.attr)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "OrderedDict":
            self._record(node.lineno, "OrderedDict")
        elif node.id in _FORBIDDEN_PLAN_CACHE_NAMES:
            self._record(node.lineno, node.id)
        self.generic_visit(node)


def find_shape_cache_violations_in_source(
    source: str,
    filename: str = "<memory>",
    *,
    tree: ast.Module | None = None,
) -> list[ShapeCacheViolation]:
    """Return unannotated ``_plans`` / ``OrderedDict`` usages in ``source``."""
    parsed = tree if tree is not None else ast.parse(source, filename=filename)
    visitor = _ShapeCacheVisitor(source.splitlines(), filename)
    visitor.visit(parsed)
    return visitor.violations


def find_shape_cache_violations(path: Path) -> list[ShapeCacheViolation]:
    """Parse ``path`` via ``tests._abi.ast_walkers.parse_ast`` and check shape caches."""
    source = path.read_text(encoding="utf-8")
    tree = _parse_ast(path)
    rel = (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )
    return find_shape_cache_violations_in_source(source, rel, tree=tree)


def test_vllm_no_shape_keyed_plans_or_ordered_dict_caches() -> None:
    """Ban shape-keyed _plans / OrderedDict caches across src/invariant_kernel/integrations/vllm/."""
    violations: list[ShapeCacheViolation] = []
    for py_path in sorted(VLLM_ROOT.rglob("*.py")):
        violations.extend(find_shape_cache_violations(py_path))
    assert not violations, (
        "Shape-keyed _plans or OrderedDict cache(s) found in vLLM integrations "
        "(use stateless plan/execute or annotate `# shape-cache-ok: <reason>`):\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} ({v.kind}): {v.line_text}" for v in violations
        )
    )


def test_shape_cache_ast_gate_negative_controls() -> None:
    """Synthetic negative controls prove Layer 1d catches _plans & OrderedDict caches."""
    bad_source = """
from collections import OrderedDict

class BadFrontend:
    def __init__(self):
        self._plans = OrderedDict()
        self._plan_cache = {}
        self._ok = OrderedDict()  # shape-cache-ok: cold static non-shape registry
        self._bad_empty = {}
        self._plans_bad = OrderedDict()  # shape-cache-ok:
"""
    violations = find_shape_cache_violations_in_source(bad_source, "dummy_vllm.py")
    caught = {(v.lineno, v.kind) for v in violations}
    assert (2, "OrderedDict") in caught
    assert (6, "_plans") in caught
    assert (6, "OrderedDict") in caught
    assert (7, "_plan_cache") in caught
    assert (10, "OrderedDict") in caught
    assert all(v.lineno != 8 for v in violations)


# ---------------------------------------------------------------------------
# Layer 1e — FA4 Backward deterministic=True AST Gate (CPU)
# ---------------------------------------------------------------------------

_FA4_BWD_FUNCS: frozenset[str] = frozenset(
    {"_flash_attn_bwd", "flash_attn_bwd", "_get_bwd_inputs"}
)
_LEGACY_NON_DETERMINISTIC_FA4_BWD_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Native FA4 VJP parity oracle in Qwen3.5 full attention (outside kernels/).
        "src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py",
    }
)


@dataclass(frozen=True)
class Fa4DeterminismViolation:
    """An FA4 backward call passing ``deterministic=False`` or omitting ``deterministic=True``."""

    file: str
    lineno: int
    call: str
    reason: str
    line_text: str


def find_fa4_determinism_violations_in_source(
    source: str,
    filename: str = "<memory>",
    *,
    require_explicit_true: bool = False,
    tree: ast.Module | None = None,
) -> list[Fa4DeterminismViolation]:
    """Check FA4 backward calls in ``source`` never pass ``deterministic=False``."""
    parsed = tree if tree is not None else ast.parse(source, filename=filename)
    lines = source.splitlines()
    violations: list[Fa4DeterminismViolation] = []

    for node in ast.walk(parsed):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        call_name = (
            fn.attr
            if isinstance(fn, ast.Attribute)
            else (fn.id if isinstance(fn, ast.Name) else None)
        )
        if call_name not in _FA4_BWD_FUNCS:
            continue
        det_kw = next((kw for kw in node.keywords if kw.arg == "deterministic"), None)
        line_text = (
            lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(lines) else ""
        )
        if det_kw is None:
            if require_explicit_true:
                violations.append(
                    Fa4DeterminismViolation(
                        file=filename,
                        lineno=node.lineno,
                        call=call_name,
                        reason="missing explicit deterministic=True",
                        line_text=line_text,
                    )
                )
        elif not (isinstance(det_kw.value, ast.Constant) and det_kw.value.value is True):
            violations.append(
                Fa4DeterminismViolation(
                    file=filename,
                    lineno=node.lineno,
                    call=call_name,
                    reason=f"deterministic={ast.unparse(det_kw.value)}",
                    line_text=line_text,
                )
            )
    return violations


def find_fa4_determinism_violations(
    path: Path,
    *,
    require_explicit_true: bool = False,
) -> list[Fa4DeterminismViolation]:
    """Parse ``path`` via ``tests._abi.ast_walkers.parse_ast`` and audit FA4 determinism."""
    source = path.read_text(encoding="utf-8")
    tree = _parse_ast(path)
    rel = (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )
    return find_fa4_determinism_violations_in_source(
        source,
        rel,
        require_explicit_true=require_explicit_true,
        tree=tree,
    )


def test_fa4_backward_never_passes_deterministic_false() -> None:
    """FA4 SWA backward and all kernel FA4 backward callers must keep deterministic=True."""
    swa_bwd = KERNELS_ROOT / "gemma4" / "swa" / "backward_cute.py"
    assert swa_bwd.is_file()
    swa_violations = find_fa4_determinism_violations(swa_bwd, require_explicit_true=True)
    assert not swa_violations, f"FA4 SWA backward determinism violation: {swa_violations}"

    kernel_violations: list[Fa4DeterminismViolation] = []
    for py_path in sorted(KERNELS_ROOT.rglob("*.py")):
        kernel_violations.extend(
            find_fa4_determinism_violations(py_path, require_explicit_true=True)
        )
    assert not kernel_violations, (
        "Kernel FA4 backward caller(s) missing deterministic=True:\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} {v.call} ({v.reason}): {v.line_text}"
            for v in kernel_violations
        )
    )

    repo_violations: list[Fa4DeterminismViolation] = []
    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if rel in _LEGACY_NON_DETERMINISTIC_FA4_BWD_ALLOWLIST:
            continue
        repo_violations.extend(
            find_fa4_determinism_violations(py_path, require_explicit_true=False)
        )
    assert not repo_violations, (
        "FA4 backward caller(s) passed deterministic=False:\n"
        + "\n".join(
            f"  {v.file}:{v.lineno} {v.call} ({v.reason}): {v.line_text}"
            for v in repo_violations
        )
    )


def test_fa4_backward_deterministic_ast_gate_negative_controls() -> None:
    """Synthetic negative controls prove Layer 1e catches deterministic=False & missing flag."""
    bad_source = """
def bwd(fa4, qb, kb, vb, ob, dob, lseb):
    cfg = fa4._get_bwd_inputs(arch=100, deterministic=False)
    fa4._flash_attn_bwd(qb, kb, vb, ob, dob, lseb, deterministic=False)
    fa4._flash_attn_bwd(qb, kb, vb, ob, dob, lseb)
"""
    strict_hits = find_fa4_determinism_violations_in_source(
        bad_source, "bad_bwd.py", require_explicit_true=True
    )
    assert [(v.lineno, v.call, v.reason) for v in strict_hits] == [
        (3, "_get_bwd_inputs", "deterministic=False"),
        (4, "_flash_attn_bwd", "deterministic=False"),
        (5, "_flash_attn_bwd", "missing explicit deterministic=True"),
    ]
    relaxed_hits = find_fa4_determinism_violations_in_source(
        bad_source, "bad_bwd.py", require_explicit_true=False
    )
    assert [(v.lineno, v.call, v.reason) for v in relaxed_hits] == [
        (3, "_get_bwd_inputs", "deterministic=False"),
        (4, "_flash_attn_bwd", "deterministic=False"),
    ]


# ---------------------------------------------------------------------------
# Layer 2b — Declarative KERNEL_CONTRACT_REGISTRY (SM100 Zero-Sync & CUDAGraph)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelContractSpec:
    """Declarative SM100 runtime hygiene & CUDA-Graph 0-ULP contract entry."""

    name: str
    module: str
    make_fixture: Callable[[torch.device], tuple[Callable[..., Any], Any, Any]]
    supports_zero_host_sync: bool = True
    supports_cudagraph_0ulp: bool = True


def _fixture_common_rms_norm(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_forward

    gen_a = torch.Generator(device=device).manual_seed(2026)
    gen_b = torch.Generator(device=device).manual_seed(2027)
    inputs_a = (
        torch.randn((128, 2048), device=device, dtype=torch.bfloat16, generator=gen_a),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=gen_a),
    )
    inputs_b = (
        torch.randn((128, 2048), device=device, dtype=torch.bfloat16, generator=gen_b),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=gen_b),
    )
    return sm100_rms_norm_forward, inputs_a, inputs_b


def _fixture_common_moe_swiglu(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_swiglu_moe_forward

    m, experts, top_k, hidden, inter = 8, 16, 8, 512, 128

    def _make_pair(seed: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        w13 = (torch.randn((experts, 2 * inter, hidden), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
        w2 = (torch.randn((experts, hidden, inter), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
        ids = torch.randint(0, experts, (m, top_k), generator=gen, dtype=torch.int32).to(device)
        ids[0, -1] = -1
        wts = torch.softmax(torch.randn((m, top_k), generator=gen, dtype=torch.float32), dim=-1).to(device)
        return x, w13, w2, wts, ids

    return sm100_swiglu_moe_forward, _make_pair(3101), _make_pair(3102)


def _fixture_gemma4_swa_fwd(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.gemma4.swa.fa4 import gemma4_swa_fa4_contiguous_forward

    seq_len = 193

    def _make_pair(seed: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = (torch.randn((1, 16, seq_len, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
        k = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        return q, k, v

    return gemma4_swa_fa4_contiguous_forward, _make_pair(4101), _make_pair(4102)


def _fixture_gemma4_swa_bwd(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.gemma4.swa.backward_cute import gemma4_swa_backward_cute
    from invariant_kernel.kernels.gemma4.swa.fa4 import gemma4_swa_fa4_contiguous_forward

    seq_len = 1153

    def _make_pair(seed: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = (torch.randn((1, 16, seq_len, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
        k = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        do = (torch.randn((1, 16, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        o, lse = gemma4_swa_fa4_contiguous_forward(q, k, v)
        return q, k, v, o, lse, do

    return gemma4_swa_backward_cute, _make_pair(4201), _make_pair(4202)


def _fixture_qwen38_qsa_decode(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import try_qwen38_qsa_cute_paged_forward

    batch, kv_len, page_size = 4, 193, 64
    pages_per_req = (kv_len + page_size - 1) // page_size
    num_pages = batch * pages_per_req + 2

    def _make_pair(seed: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        gate = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 1.2).bfloat16().to(device)
        k_cache = (torch.randn((num_pages, page_size, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        v_cache = (torch.randn((num_pages, page_size, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        routes = torch.full((batch, 2051), -1, dtype=torch.int32, device=device)
        routes[:, :kv_len] = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
        bt = torch.randperm(batch * pages_per_req, generator=gen, dtype=torch.int32).view(batch, pages_per_req).to(device)
        t2r = torch.arange(batch, dtype=torch.int32, device=device)
        return q, k_cache, v_cache, routes, bt, t2r, gate

    def _run(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        routes: torch.Tensor,
        bt: torch.Tensor,
        t2r: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        ok = try_qwen38_qsa_cute_paged_forward(
            q, k_cache, v_cache, routes, bt, t2r, out, gate=gate
        )
        assert ok is True
        return out

    return _run, _make_pair(5101), _make_pair(5102)


def _fixture_gdn_cute_decode_fused(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.gdn.cute_decode_fused import maybe_cute_decode_fused

    n_reqs, h, hv, k_dim, v_dim, chunk_size = 4, 4, 8, 128, 128, 64

    def _make_pair(seed: int, pos_val: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        y = (torch.randn((n_reqs, 2 * h * k_dim + hv * v_dim), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a = (torch.randn((n_reqs, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        b = (torch.randn((n_reqs, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a_log = (-0.5 - torch.rand((hv,), generator=gen, dtype=torch.float32)).to(device)
        dt_bias = (torch.randn((hv,), generator=gen, dtype=torch.float32) * 0.1).to(device)
        ssm_state = (torch.randn((n_reqs + 2, hv, v_dim, k_dim), generator=gen, dtype=torch.float32) * 0.1).to(device)
        state_idx = torch.arange(n_reqs, dtype=torch.int32, device=device)
        rows = torch.arange(n_reqs, dtype=torch.int64, device=device)
        pos = torch.full((n_reqs,), pos_val, dtype=torch.int64, device=device)
        k_buf = (torch.randn((n_reqs, chunk_size, h, k_dim), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        v_buf = (torch.randn((n_reqs, chunk_size, hv, v_dim), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        g_buf = (torch.randn((n_reqs, chunk_size, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        b_buf = (torch.randn((n_reqs, chunk_size, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        return (
            y, a, b, a_log, dt_bias, ssm_state, state_idx, rows,
            pos, k_buf, v_buf, g_buf, b_buf,
        )

    def _run(
        y: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state_init: torch.Tensor,
        state_idx: torch.Tensor,
        rows: torch.Tensor,
        pos_init: torch.Tensor,
        k_buf_init: torch.Tensor,
        v_buf_init: torch.Tensor,
        g_buf_init: torch.Tensor,
        b_buf_init: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # Clone in-place mutated state/CPR buffers so changed-input CUDA Graph replay stays pure.
        ssm_state = ssm_state_init.clone()
        pos = pos_init.clone()
        k_buf = k_buf_init.clone()
        v_buf = v_buf_init.clone()
        g_buf = g_buf_init.clone()
        b_buf = b_buf_init.clone()
        out = maybe_cute_decode_fused(
            y,
            a,
            b,
            a_log,
            dt_bias,
            ssm_state=ssm_state,
            state_indices=state_idx,
            rows=rows,
            pos=pos,
            k_buf=k_buf,
            v_buf=v_buf,
            g_buf=g_buf,
            b_buf=b_buf,
        )
        assert out is not None
        return out, ssm_state, pos, k_buf, v_buf, g_buf, b_buf

    return _run, _make_pair(6101, 5), _make_pair(6102, 11)


def _fixture_gdn_causal_wy_decode(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.gdn.causal_wy_decode import (
        CausalWyDecodeState,
        causal_wy_decode_step,
    )

    n_reqs, hk, hv, head_dim = 4, 4, 8, 128
    max_slots = n_reqs + 2

    def _make_pair(seed: int, pos_val: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        y = (torch.randn((n_reqs, 2 * hk * head_dim + hv * head_dim), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a = (torch.randn((n_reqs, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        b = (torch.randn((n_reqs, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a_log = torch.log(torch.empty(hv, dtype=torch.float32).uniform_(1.0, 16.0, generator=gen)).to(device)
        dt = torch.exp(torch.empty(hv, dtype=torch.float32).uniform_(-6.9, -2.3, generator=gen))
        dt_bias = (dt + torch.log(-torch.expm1(-dt))).bfloat16().to(device)
        state = CausalWyDecodeState.allocate(max_slots, hk, hv, device)
        state.H_pool.copy_((torch.randn(state.H_pool.shape, generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device))
        state.k_buf.copy_((torch.randn(state.k_buf.shape, generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device))
        state.vb_buf.copy_((torch.randn(state.vb_buf.shape, generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device))
        state.d_buf.copy_((torch.randn(state.d_buf.shape, generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device))
        state.E_pool.copy_((torch.randn(state.E_pool.shape, generator=gen, dtype=torch.float32) * 0.1).to(device))
        state.pos[:n_reqs].fill_(pos_val)
        tail_rows = torch.arange(n_reqs, dtype=torch.int64, device=device)
        state_rows = torch.arange(n_reqs, dtype=torch.int32, device=device)
        return (
            y, a, b, a_log, dt_bias, tail_rows, state_rows,
            state.H_pool, state.k_buf, state.vb_buf, state.d_buf,
            state.T_diag, state.T_top32, state.nL_bot, state.sch16,
            state.g_buf, state.b_buf, state.E_pool, state.pos,
        )

    def _run(
        y: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        tail_rows: torch.Tensor,
        state_rows: torch.Tensor,
        h_pool_init: torch.Tensor,
        k_buf_init: torch.Tensor,
        vb_buf_init: torch.Tensor,
        d_buf_init: torch.Tensor,
        t_diag_init: torch.Tensor,
        t_top32_init: torch.Tensor,
        nl_bot_init: torch.Tensor,
        sch16_init: torch.Tensor,
        g_buf_init: torch.Tensor,
        b_buf_init: torch.Tensor,
        e_pool_init: torch.Tensor,
        pos_init: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h_pool = h_pool_init.clone()
        k_buf = k_buf_init.clone()
        vb_buf = vb_buf_init.clone()
        d_buf = d_buf_init.clone()
        t_diag = t_diag_init.clone()
        t_top32 = t_top32_init.clone()
        nl_bot = nl_bot_init.clone()
        sch16 = sch16_init.clone()
        g_buf = g_buf_init.clone()
        b_buf = b_buf_init.clone()
        e_pool = e_pool_init.clone()
        pos = pos_init.clone()
        state = CausalWyDecodeState(
            H_pool=h_pool,
            k_buf=k_buf,
            vb_buf=vb_buf,
            d_buf=d_buf,
            T_diag=t_diag,
            T_top32=t_top32,
            nL_bot=nl_bot,
            sch16=sch16,
            g_buf=g_buf,
            b_buf=b_buf,
            E_pool=e_pool,
            pos=pos,
        )
        out = causal_wy_decode_step(
            y,
            a,
            b,
            a_log,
            dt_bias,
            state=state,
            e_pool=e_pool,
            tail_rows=tail_rows,
            state_rows=state_rows,
            pos_table=pos,
            advance_pos=True,
        )
        return out, e_pool, pos, h_pool, k_buf, vb_buf

    return _run, _make_pair(6201, 5), _make_pair(6202, 11)


def _fixture_gdn_causal_wy_prefill(
    device: torch.device,
) -> tuple[Callable[..., Any], Any, Any]:
    from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_varlen

    hk, hv, head_dim = 4, 8, 128
    lens_host = [128, 65]
    total_tokens = sum(lens_host)

    def _make_pair(seed: int) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        y = (torch.randn((total_tokens, 2 * hk * head_dim + hv * head_dim), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a = (torch.randn((total_tokens, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        b = (torch.randn((total_tokens, hv), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        a_log = torch.log(torch.empty(hv, dtype=torch.float32).uniform_(1.0, 16.0, generator=gen)).to(device)
        dt = torch.exp(torch.empty(hv, dtype=torch.float32).uniform_(-6.9, -2.3, generator=gen))
        dt_bias = (dt + torch.log(-torch.expm1(-dt))).bfloat16().to(device)
        cu_seqlens = torch.tensor([0, 128, 193], dtype=torch.int32, device=device)
        chunk_indices = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.int32, device=device)
        chunk_offsets = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        return y, a, b, a_log, dt_bias, cu_seqlens, chunk_indices, chunk_offsets

    def _run(
        y: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        cu_seqlens: torch.Tensor,
        chunk_indices: torch.Tensor,
        chunk_offsets: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = causal_wy_prefill_varlen(
            y=y,
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            Hk=hk,
            Hv=hv,
            lens_host=lens_host,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        return out

    return _run, _make_pair(6301), _make_pair(6302)


KERNEL_CONTRACT_REGISTRY: tuple[KernelContractSpec, ...] = (
    KernelContractSpec(
        name="common/rms_norm",
        module="invariant_kernel.kernels.common.rms_norm",
        make_fixture=_fixture_common_rms_norm,
    ),
    KernelContractSpec(
        name="common/moe/sm100_swiglu",
        module="invariant_kernel.kernels.common.moe.sm100_swiglu",
        make_fixture=_fixture_common_moe_swiglu,
    ),
    KernelContractSpec(
        name="gemma4/swa_fwd",
        module="invariant_kernel.kernels.gemma4.swa.fa4",
        make_fixture=_fixture_gemma4_swa_fwd,
    ),
    KernelContractSpec(
        name="gemma4/swa_bwd",
        module="invariant_kernel.kernels.gemma4.swa.backward_cute",
        make_fixture=_fixture_gemma4_swa_bwd,
    ),
    KernelContractSpec(
        name="qwen38/qsa_decode",
        module="invariant_kernel.kernels.qwen38.qsa.cute_fwd",
        make_fixture=_fixture_qwen38_qsa_decode,
    ),
    KernelContractSpec(
        name="gdn/cute_decode_fused",
        module="invariant_kernel.kernels.gdn.cute_decode_fused",
        make_fixture=_fixture_gdn_cute_decode_fused,
    ),
    KernelContractSpec(
        name="gdn/causal_wy_decode",
        module="invariant_kernel.kernels.gdn.causal_wy_decode",
        make_fixture=_fixture_gdn_causal_wy_decode,
    ),
    KernelContractSpec(
        name="gdn/causal_wy_prefill",
        module="invariant_kernel.kernels.gdn.causal_wy_prefill",
        make_fixture=_fixture_gdn_causal_wy_prefill,
    ),
)


def test_kernel_contract_registry_schema_and_coverage() -> None:
    """CPU contract: KERNEL_CONTRACT_REGISTRY covers all core SM100 kernels cleanly."""
    assert KERNEL_CONTRACT_REGISTRY
    names = [spec.name for spec in KERNEL_CONTRACT_REGISTRY]
    assert len(names) == len(set(names)), f"Duplicate registry names: {names}"
    required = {
        "common/rms_norm",
        "common/moe/sm100_swiglu",
        "gemma4/swa_fwd",
        "gemma4/swa_bwd",
        "qwen38/qsa_decode",
        "gdn/cute_decode_fused",
        "gdn/causal_wy_decode",
        "gdn/causal_wy_prefill",
    }
    assert required <= set(names)
    for spec in KERNEL_CONTRACT_REGISTRY:
        assert spec.module.startswith("invariant_kernel.kernels.")
        mod_path = REPO_ROOT / "src" / Path(*spec.module.split(".")).with_suffix(".py")
        assert mod_path.is_file(), f"Missing kernel module for {spec.name}: {mod_path}"
        assert callable(spec.make_fixture)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("spec", KERNEL_CONTRACT_REGISTRY, ids=lambda s: s.name)
def test_kernel_contract_registry_zero_host_sync(spec: KernelContractSpec) -> None:
    """Every registered SM100 kernel must execute with zero host-device syncs."""
    require_sm100(SKIP_REASON_SM100)
    if not spec.supports_zero_host_sync:
        pytest.skip(SKIP_REASON_SM100)
    fn, inputs_a, _ = spec.make_fixture(torch.device("cuda"))
    out = assert_zero_host_sync(fn, *inputs_a)
    assert out is not None


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("spec", KERNEL_CONTRACT_REGISTRY, ids=lambda s: s.name)
def test_kernel_contract_registry_cudagraph_changed_input_0ulp(
    spec: KernelContractSpec,
) -> None:
    """Every registered SM100 kernel must replay at 0-ULP on changed CUDA Graph inputs."""
    require_sm100(SKIP_REASON_SM100)
    if not spec.supports_cudagraph_0ulp:
        pytest.skip(SKIP_REASON_SM100)
    fn, inputs_a, inputs_b = spec.make_fixture(torch.device("cuda"))
    assert_cuda_graph_changed_input_0ulp(fn, inputs_a, inputs_b, label=spec.name)
