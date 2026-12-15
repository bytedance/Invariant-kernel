# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fast CPU AST and unit guardrails enforcing lessons learned across SM100 kernels.

Runs strictly on CPU in < 1 second with zero skips under ``pytest --contract``:
1. ``data_ptr()`` alignment guards never fall back to a no-op ``.contiguous()`` without ``.clone()``.
2. SM100 CuTe ``fence_view_async_tmem_load()`` follows ``cute.copy`` (or a local ``t2r`` copy helper)
   and precedes ``consumer_release()``.
3. SM100 768-thread CTA warp-specialized ``setmaxregister_{increase,decrease}`` budgets stay within
   the ``61,440`` (``768 * 80``) hardware register pool.
4. ``@triton.jit`` kernels never chain 2D-to-0D ``tl.sum(tl.sum(x, 1), 0)`` reductions on
   unreshaped tensors (preventing Triton SM100 ``TritonNvidiaGPUOptimizeTMemLayoutsPass`` crashes).
5. Runtime tensor functions defining nested ``@cute.kernel`` / ``@cute.jit`` closures check their
   compile cache with an early return before the nested ``def`` (preventing multi-GiB frame cycles).
6. L2 spec validation: ``_LeanSpec`` and ``_QuackSpec`` reject invalid 2-CTA ``tile_n`` values
   (such as ``48``) while accepting ``16`` and ``32``.
7. Synthetic negative-control self-tests proving each of the 5 AST finders catches its target bug.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path
import re

import pytest

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_files as _rglob_sorted,
    parse_ast_cached as _parse_ast,
    read_lines_cached as _read_lines,
    read_text_cached as _read_text,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"

MAX_768_CTA_REGISTER_POOL = 768 * 80  # 61,440 registers on SM100
_CUTE_CLOSURE_OK_RE = re.compile(r"#\s*cute-closure-ok:\s*\S+")

# Pre-existing legacy sites discovered while introducing strict AST guardrails (frozen ceilings so
# zero new regressions can enter; shrink or remove entries as the underlying kernels are updated
# and re-qualified on GPU).
_LEGACY_BITAND_CONTIGUOUS_GUARD_CEILINGS: dict[tuple[str, str], int] = {
    ("src/invariant_kernel/kernels/gemma4/swa/backward_cute.py", "_as_aligned_bshd"): 1,
    ("src/invariant_kernel/kernels/gemma4/swa/backward_cute.py", "_as_aligned_lse"): 1,
    ("src/invariant_kernel/kernels/qwen38/qsa/qk_gate_sm100.py", "run_qwen38_qsa_qk_gate_sm100"): 2,
}

_LEGACY_TMEM_FENCE_ORDER_CEILINGS: dict[tuple[str, str], int] = {
    ("src/invariant_kernel/kernels/common/fa4/decode_sm100_base.py", "_softmax_step"): 1,
    ("src/invariant_kernel/kernels/common/fa4/decode_sm100_base.py", "_fold_split_step"): 1,
    ("src/invariant_kernel/kernels/common/fa4/decode_sm100_base.py", "_store_partial_step"): 1,
    ("src/invariant_kernel/kernels/common/fa4/decode_sm100_base.py", "kernel"): 3,
    ("src/invariant_kernel/kernels/gemma4/attention/fa4/decode_sm100.py", "kernel"): 3,
}

# Pure compile-key type tokens that cannot hold runtime torch.Tensor objects.
_SCALAR_ANNOTATION_ROOTS: frozenset[str] = frozenset(
    {
        "int",
        "bool",
        "float",
        "str",
        "bytes",
        "None",
        "tuple",
        "list",
        "frozenset",
        "set",
        "Literal",
        "Optional",
        "Sequence",
        "Mapping",
        "dtype",
        "torch.dtype",
    }
)


def _attr_chain(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _expr_key(node: ast.AST) -> str:
    chain = _attr_chain(node)
    return chain if chain is not None else ast.unparse(node)


# ---------------------------------------------------------------------------
# Guardrail 1: data_ptr() alignment guard never falls back to no-op .contiguous()
# ---------------------------------------------------------------------------


def _extract_data_ptr_alignment_targets(
    expr: ast.expr,
    *,
    include_bitand: bool = True,
) -> tuple[set[str], set[str]]:
    """Return ``(mod_targets, bitand_targets)`` checked for ``data_ptr()`` alignment in ``expr``."""
    mod_targets: set[str] = set()
    bitand_targets: set[str] = set()
    for sub in ast.walk(expr):
        if not isinstance(sub, ast.BinOp):
            continue
        is_mod = isinstance(sub.op, ast.Mod)
        is_bitand = include_bitand and isinstance(sub.op, ast.BitAnd)
        if not (is_mod or is_bitand):
            continue
        left = sub.left
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Attribute)
            and left.func.attr == "data_ptr"
            and not left.args
            and not left.keywords
        ):
            target = _expr_key(left.func.value)
            if is_mod:
                mod_targets.add(target)
            else:
                bitand_targets.add(target)
    return mod_targets, bitand_targets


def _branch_method_targets(nodes: ast.AST | list[ast.stmt], method_name: str) -> set[str]:
    roots = nodes if isinstance(nodes, list) else [nodes]
    targets: set[str] = set()
    for root in roots:
        for sub in ast.walk(root):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == method_name
            ):
                targets.add(_expr_key(sub.func.value))
    return targets


def find_noop_contiguous_alignment_guards(
    tree: ast.Module,
    rel_path: str,
    *,
    include_bitand: bool = True,
) -> list[tuple[str, str, int, str]]:
    """Find ``If`` / ``IfExp`` alignment guards whose fallback calls ``.contiguous()`` without ``.clone()``.

    Returns tuples ``(rel_path, fn_name, lineno, detail)``.
    """
    violations: list[tuple[str, str, int, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._fn_stack: list[str] = []

        def _current_fn(self) -> str:
            return self._fn_stack[-1] if self._fn_stack else "<module>"

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._fn_stack.append(node.name)
            self.generic_visit(node)
            self._fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._fn_stack.append(node.name)
            self.generic_visit(node)
            self._fn_stack.pop()

        def _check_branch(
            self,
            branch: ast.AST | list[ast.stmt],
            branch_label: str,
            lineno: int,
            mod_targets: set[str],
            bitand_targets: set[str],
        ) -> None:
            checked = mod_targets | bitand_targets
            if not checked:
                return
            contig_targets = _branch_method_targets(branch, "contiguous")
            overlap = sorted(checked & contig_targets)
            if not overlap:
                return
            clone_targets = _branch_method_targets(branch, "clone")
            missing_clone = [t for t in overlap if t not in clone_targets]
            if missing_clone:
                op_kind = "%" if any(t in mod_targets for t in missing_clone) else "&"
                violations.append(
                    (
                        rel_path,
                        self._current_fn(),
                        lineno,
                        f"{rel_path}:{lineno} ({self._current_fn()}): alignment guard ({op_kind}) on "
                        f"{', '.join(missing_clone)} falls back to `.contiguous()` without `.clone()` "
                        f"in `{branch_label}` (no-op for contiguous-but-unaligned views)",
                    )
                )

        def visit_IfExp(self, node: ast.IfExp) -> None:
            mod_t, bitand_t = _extract_data_ptr_alignment_targets(
                node.test, include_bitand=include_bitand
            )
            if mod_t or bitand_t:
                self._check_branch(node.body, "IfExp.body", node.lineno, mod_t, bitand_t)
                self._check_branch(node.orelse, "IfExp.orelse", node.lineno, mod_t, bitand_t)
            self.generic_visit(node)

        def visit_If(self, node: ast.If) -> None:
            mod_t, bitand_t = _extract_data_ptr_alignment_targets(
                node.test, include_bitand=include_bitand
            )
            if mod_t or bitand_t:
                self._check_branch(node.body, "If.body", node.lineno, mod_t, bitand_t)
                # Do not treat a chained `elif` (`orelse == [ast.If]`) as this `if`'s fallback.
                if node.orelse and not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
                    self._check_branch(node.orelse, "If.orelse", node.lineno, mod_t, bitand_t)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


# ---------------------------------------------------------------------------
# Guardrail 2: SM100 CuTe fence_view_async_tmem_load() ordering
# ---------------------------------------------------------------------------


def _is_fence_tmem_load_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    return chain is not None and (
        chain == "fence_view_async_tmem_load" or chain.endswith(".fence_view_async_tmem_load")
    )


def _is_cute_copy_call(node: ast.AST, copy_wrappers: frozenset[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    if chain is None:
        return False
    if chain == "cute.copy" or chain.endswith(".cute.copy"):
        return True
    if chain.startswith("self.") and chain.split(".", 1)[1] in copy_wrappers:
        return True
    return False


def _is_consumer_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    return chain is not None and chain.endswith(".consumer_wait")


def _is_consumer_release_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _attr_chain(node.func)
    return chain is not None and (
        chain.endswith(".consumer_release") or chain.endswith(".consumer_release_w_index")
    )


def _collect_t2r_copy_wrappers(tree: ast.Module) -> frozenset[str]:
    """Return method names defined in ``tree`` whose bodies invoke ``cute.copy``."""
    wrappers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if any(
                isinstance(sub, ast.Call)
                and ((_attr_chain(sub.func) or "").endswith("cute.copy"))
                for sub in ast.walk(node)
            ):
                wrappers.add(node.name)
    return frozenset(wrappers)


def find_tmem_load_fence_order_violations(
    tree: ast.Module,
    rel_path: str,
) -> list[tuple[str, str, int, str]]:
    """Verify every ``fence_view_async_tmem_load()`` follows a TMEM copy and precedes ``consumer_release``."""
    violations: list[tuple[str, str, int, str]] = []
    copy_wrappers = _collect_t2r_copy_wrappers(tree)

    def _walk_block(
        stmts: list[ast.stmt],
        fn_name: str,
        seen_copy: bool,
        released_after_copy: bool,
    ) -> tuple[bool, bool]:
        cur_copy = seen_copy
        cur_rel_after_copy = released_after_copy
        for stmt in stmts:
            is_direct_fence = isinstance(stmt, ast.Expr) and _is_fence_tmem_load_call(stmt.value)
            if is_direct_fence:
                if not cur_copy:
                    reason = (
                        "consumer_release() was called after cute.copy() and BEFORE "
                        "fence_view_async_tmem_load()"
                        if cur_rel_after_copy
                        else "fence_view_async_tmem_load() appears before any cute.copy() from TMEM"
                    )
                    violations.append(
                        (
                            rel_path,
                            fn_name,
                            stmt.lineno,
                            f"{rel_path}:{stmt.lineno} ({fn_name}): {reason}",
                        )
                    )
                cur_copy = False
                cur_rel_after_copy = False
                continue

            # Compound statements: propagate current state into child blocks, then update state
            # conservatively from calls inside the statement.
            if isinstance(stmt, ast.If):
                b_copy, b_rel = _walk_block(stmt.body, fn_name, cur_copy, cur_rel_after_copy)
                if stmt.orelse:
                    e_copy, e_rel = _walk_block(stmt.orelse, fn_name, cur_copy, cur_rel_after_copy)
                    cur_copy = b_copy or e_copy
                    cur_rel_after_copy = (b_rel or e_rel) and not cur_copy
                else:
                    cur_copy = cur_copy or b_copy
                    cur_rel_after_copy = b_rel and not cur_copy
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                end_copy, end_rel = _walk_block(stmt.body, fn_name, cur_copy, cur_rel_after_copy)
                if hasattr(stmt, "orelse") and stmt.orelse:
                    end_copy, end_rel = _walk_block(stmt.orelse, fn_name, end_copy, end_rel)
                cur_copy, cur_rel_after_copy = end_copy, end_rel
                continue

            if isinstance(stmt, ast.Try):
                _walk_block(stmt.body, fn_name, cur_copy, cur_rel_after_copy)
                for handler in stmt.handlers:
                    _walk_block(handler.body, fn_name, cur_copy, cur_rel_after_copy)
                if stmt.orelse:
                    _walk_block(stmt.orelse, fn_name, cur_copy, cur_rel_after_copy)
                if stmt.finalbody:
                    _walk_block(stmt.finalbody, fn_name, cur_copy, cur_rel_after_copy)
                continue

            # Simple statement: inspect calls in source order.
            calls = sorted(
                (n for n in ast.walk(stmt) if isinstance(n, ast.Call)),
                key=lambda c: (c.lineno, c.col_offset),
            )
            for call in calls:
                if _is_consumer_wait_call(call):
                    cur_copy = False
                    cur_rel_after_copy = False
                elif _is_cute_copy_call(call, copy_wrappers):
                    cur_copy = True
                    cur_rel_after_copy = False
                elif _is_consumer_release_call(call):
                    cur_rel_after_copy = cur_copy
                    cur_copy = False
        return cur_copy, cur_rel_after_copy

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if any(_is_fence_tmem_load_call(n) for n in ast.walk(node)):
                _walk_block(node.body, node.name, seen_copy=False, released_after_copy=False)

    return violations


# ---------------------------------------------------------------------------
# Guardrail 3: SM100 768-thread CTA register pool <= 61,440 (768 * 80)
# ---------------------------------------------------------------------------


def _eval_static_value(
    node: ast.AST | None,
    int_env: dict[str, int],
    seq_env: dict[str, tuple[int, ...]],
) -> int | tuple[int, ...] | None:
    """Safely constant-fold integer and warp-tuple expressions from AST."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id in int_env:
            return int_env[node.id]
        if node.id in seq_env:
            return seq_env[node.id]
        return None
    if isinstance(node, ast.Attribute):
        chain = _attr_chain(node)
        if chain in ("cute.arch.WARP_SIZE", "WARP_SIZE"):
            return 32
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            if node.attr in int_env:
                return int_env[node.attr]
            if node.attr in seq_env:
                return seq_env[node.attr]
        if chain and chain in int_env:
            return int_env[chain]
        return None
    if isinstance(node, ast.UnaryOp):
        val = _eval_static_value(node.operand, int_env, seq_env)
        if not isinstance(val, int):
            return None
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_static_value(node.left, int_env, seq_env)
        right = _eval_static_value(node.right, int_env, seq_env)
        if isinstance(left, tuple) and isinstance(right, tuple) and isinstance(node.op, ast.Add):
            return left + right
        if not isinstance(left, int) or not isinstance(right, int):
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.LShift):
            return left << right
        if isinstance(node.op, ast.RShift):
            return left >> right
        return None
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        elems: list[int] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                val = _eval_static_value(elt.value, int_env, seq_env)
                if isinstance(val, tuple):
                    elems.extend(val)
                else:
                    return None
            else:
                val = _eval_static_value(elt, int_env, seq_env)
                if isinstance(val, int):
                    elems.append(val)
                else:
                    return None
        return tuple(elems)
    if isinstance(node, ast.Call):
        fn = _attr_chain(node.func)
        if fn == "int" and len(node.args) == 1:
            val = _eval_static_value(node.args[0], int_env, seq_env)
            return val if isinstance(val, int) else None
        if fn == "len" and len(node.args) == 1:
            val = _eval_static_value(node.args[0], int_env, seq_env)
            return len(val) if isinstance(val, tuple) else None
        if fn == "range" and 1 <= len(node.args) <= 3:
            r_args: list[int] = []
            for a in node.args:
                v = _eval_static_value(a, int_env, seq_env)
                if not isinstance(v, int):
                    return None
                r_args.append(v)
            return tuple(range(*r_args))
        if fn in ("tuple", "list", "set", "frozenset") and len(node.args) == 1:
            val = _eval_static_value(node.args[0], int_env, seq_env)
            return val if isinstance(val, tuple) else None
        if fn == "sum" and len(node.args) == 1:
            val = _eval_static_value(node.args[0], int_env, seq_env)
            return sum(val) if isinstance(val, tuple) else None
    return None


def _eval_int(
    node: ast.AST | None,
    int_env: dict[str, int],
    seq_env: dict[str, tuple[int, ...]],
) -> int | None:
    val = _eval_static_value(node, int_env, seq_env)
    return val if isinstance(val, int) else None


def _collect_env_from_stmts(
    stmts: list[ast.stmt],
    int_env: dict[str, int],
    seq_env: dict[str, tuple[int, ...]],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            name: str | None = None
            if isinstance(target, ast.Name):
                name = target.id
            elif (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                name = target.attr
            if name is not None:
                val = _eval_static_value(stmt.value, int_env, seq_env)
                if isinstance(val, int):
                    int_env[name] = val
                elif isinstance(val, tuple):
                    seq_env[name] = val
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target = stmt.target
            name = None
            if isinstance(target, ast.Name):
                name = target.id
            elif (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                name = target.attr
            if name is not None:
                val = _eval_static_value(stmt.value, int_env, seq_env)
                if isinstance(val, int):
                    int_env[name] = val
                elif isinstance(val, tuple):
                    seq_env[name] = val


def _extract_launch_block_threads(
    scope: ast.AST,
    int_env: dict[str, int],
    seq_env: dict[str, tuple[int, ...]],
) -> set[int]:
    """Return statically resolved thread counts from ``.launch(..., block=...)`` calls."""
    counts: set[int] = set()
    for node in ast.walk(scope):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg != "block":
                continue
            val = _eval_static_value(kw.value, int_env, seq_env)
            if isinstance(val, int):
                counts.add(val)
            elif isinstance(val, tuple) and val:
                prod = 1
                for dim in val:
                    prod *= dim
                counts.add(prod)
    return counts


def _setmaxregister_calls(stmts: list[ast.stmt]) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                chain = _attr_chain(sub.func) or ""
                if chain.endswith(("setmaxregister_increase", "setmaxregister_decrease")):
                    calls.append(sub)
    return calls


def _match_warps_for_test(
    test: ast.expr,
    remaining: set[int],
    int_env: dict[str, int],
    seq_env: dict[str, tuple[int, ...]],
) -> set[int] | None:
    """Resolve which warp IDs in ``remaining`` (0..23) satisfy a warp/thread dispatch test."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        matched: set[int] = set()
        for val in test.values:
            sub = _match_warps_for_test(val, remaining, int_env, seq_env)
            if sub is None:
                return None
            matched |= sub
        return matched
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        matched_and: set[int] = set(remaining)
        for val in test.values:
            sub = _match_warps_for_test(val, matched_and, int_env, seq_env)
            if sub is None:
                return None
            matched_and &= sub
        return matched_and

    if not isinstance(test, ast.Compare):
        return None

    # Handle chained comparisons like `16 <= warp_idx < 20` or `512 <= tidx < 640`.
    operands = [test.left, *test.comparators]
    ops = test.ops

    def _var_kind(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name):
            low = expr.id.lower()
            if low in ("warp_idx", "warp_id", "wid", "warp"):
                return "warp"
            if low in ("tidx", "tid", "thread_idx"):
                return "thread"
            if low in ("wg_idx", "wg_id", "warpgroup_idx", "warpgroup_id", "wg"):
                return "wg"
        return None

    def _eval_cmp(lhs_val: int, op: ast.cmpop, rhs_val: int) -> bool:
        if isinstance(op, ast.Lt):
            return lhs_val < rhs_val
        if isinstance(op, ast.LtE):
            return lhs_val <= rhs_val
        if isinstance(op, ast.Gt):
            return lhs_val > rhs_val
        if isinstance(op, ast.GtE):
            return lhs_val >= rhs_val
        if isinstance(op, ast.Eq):
            return lhs_val == rhs_val
        if isinstance(op, ast.NotEq):
            return lhs_val != rhs_val
        return False

    # Membership test: `warp_idx in self.load_warp_ids` / `warp_idx in (0, 1, 2, 3)`.
    if len(ops) == 1 and isinstance(ops[0], ast.In):
        kind = _var_kind(operands[0])
        rhs = _eval_static_value(operands[1], int_env, seq_env)
        if kind == "warp" and isinstance(rhs, tuple):
            return {w for w in remaining if w in rhs}
        if kind == "wg" and isinstance(rhs, tuple):
            return {w for w in remaining if (w // 4) in rhs}
        return None

    # Numeric comparison(s) against warp_idx / tidx / wg_idx.
    var_positions = [(i, _var_kind(opnd)) for i, opnd in enumerate(operands) if _var_kind(opnd)]
    if len(var_positions) != 1:
        return None
    var_pos, kind = var_positions[0]
    const_vals: dict[int, int] = {}
    for i, opnd in enumerate(operands):
        if i == var_pos:
            continue
        v = _eval_int(opnd, int_env, seq_env)
        if v is None:
            return None
        const_vals[i] = v

    matched_warps: set[int] = set()
    for w in remaining:
        probe_val = w if kind == "warp" else (w // 4 if kind == "wg" else w * 32)
        ok = True
        for i, op in enumerate(ops):
            lhs_v = probe_val if i == var_pos else const_vals[i]
            rhs_v = probe_val if (i + 1) == var_pos else const_vals[i + 1]
            if not _eval_cmp(lhs_v, op, rhs_v):
                ok = False
                break
        if ok:
            matched_warps.add(w)
    return matched_warps


def _check_768_register_budget_in_scope(
    scope: ast.AST,
    scope_name: str,
    scope_lineno: int,
    rel_path: str,
    module_int_env: dict[str, int],
    module_seq_env: dict[str, tuple[int, ...]],
) -> list[str]:
    all_reg_calls = [
        n
        for n in ast.walk(scope)
        if isinstance(n, ast.Call)
        and (_attr_chain(n.func) or "").endswith(("setmaxregister_increase", "setmaxregister_decrease"))
    ]
    if not all_reg_calls:
        return []

    int_env = dict(module_int_env)
    seq_env = dict(module_seq_env)
    if isinstance(scope, ast.ClassDef):
        _collect_env_from_stmts(scope.body, int_env, seq_env)
        for item in scope.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                # Bind integer default parameter values from __init__.
                pos_args = item.args.args
                defaults = item.args.defaults
                for arg, default in zip(pos_args[len(pos_args) - len(defaults) :], defaults):
                    val = _eval_static_value(default, int_env, seq_env)
                    if isinstance(val, int):
                        int_env[arg.arg] = val
                for arg, default in zip(item.args.kwonlyargs, item.args.kw_defaults):
                    if default is not None:
                        val = _eval_static_value(default, int_env, seq_env)
                        if isinstance(val, int):
                            int_env[arg.arg] = val
                _collect_env_from_stmts(item.body, int_env, seq_env)
    elif isinstance(scope, ast.FunctionDef):
        _collect_env_from_stmts(scope.body, int_env, seq_env)

    # Detect whether this scope configures a 768-thread (24-warp) CTA.
    cta_threads_candidates: set[int] = _extract_launch_block_threads(scope, int_env, seq_env)
    for key in ("threads_per_cta", "num_threads", "CTA_THREADS", "THREADS_PER_CTA"):
        if key in int_env:
            cta_threads_candidates.add(int_env[key])
    if 768 not in cta_threads_candidates:
        return []

    # Inspect every top-level warp-specialization `if/elif/else` chain containing setmaxregister calls.
    violations: list[str] = []
    seen_chains: set[int] = set()
    for node in ast.walk(scope):
        if not isinstance(node, ast.If) or id(node) in seen_chains:
            continue
        # Flatten the if/elif/else chain.
        branches: list[tuple[ast.expr | None, list[ast.stmt]]] = []
        cur: ast.If | None = node
        while cur is not None:
            seen_chains.add(id(cur))
            branches.append((cur.test, cur.body))
            if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                cur = cur.orelse[0]
            else:
                if cur.orelse:
                    branches.append((None, cur.orelse))
                cur = None

        # Only evaluate chains where at least two branches set registers.
        branches_with_regs = sum(1 for _, body in branches if _setmaxregister_calls(body))
        if branches_with_regs < 2:
            continue

        remaining_warps: set[int] = set(range(24))
        weighted_regs = 0
        breakdown: list[str] = []
        resolved_all = True
        for test_expr, body in branches:
            if test_expr is None:
                matched = set(remaining_warps)
            else:
                matched_opt = _match_warps_for_test(test_expr, remaining_warps, int_env, seq_env)
                if matched_opt is None:
                    resolved_all = False
                    break
                matched = matched_opt
            remaining_warps -= matched
            reg_calls = _setmaxregister_calls(body)
            if not reg_calls:
                continue
            reg_vals = [
                _eval_int(c.args[0], int_env, seq_env)
                for c in reg_calls
                if c.args
            ]
            if any(v is None for v in reg_vals):
                resolved_all = False
                break
            max_reg = max(v for v in reg_vals if v is not None)
            thr = len(matched) * 32
            weighted_regs += thr * max_reg
            breakdown.append(f"{thr}*{max_reg}")

        if resolved_all and weighted_regs > MAX_768_CTA_REGISTER_POOL:
            violations.append(
                f"{rel_path}:{scope_lineno} ({scope_name}): 768-thread CTA register budget "
                f"{' + '.join(breakdown)} = {weighted_regs} exceeds SM100 pool limit "
                f"{MAX_768_CTA_REGISTER_POOL} (768 * 80; deadlocks setmaxregister)"
            )
    return violations


def find_768_cta_register_pool_violations(tree: ast.Module, rel_path: str) -> list[str]:
    """Find 768-thread SM100 CuTe kernels whose static register budget exceeds ``61,440``."""
    module_int_env: dict[str, int] = {}
    module_seq_env: dict[str, tuple[int, ...]] = {}
    _collect_env_from_stmts(tree.body, module_int_env, module_seq_env)

    violations: list[str] = []
    # Check classes first, then module-level functions (for non-class @cute.kernel definitions).
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            violations.extend(
                _check_768_register_budget_in_scope(
                    node, node.name, node.lineno, rel_path, module_int_env, module_seq_env
                )
            )
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            # Avoid double-reporting functions whose only setmaxregister is inside a nested ClassDef.
            has_nested_cls = any(isinstance(sub, ast.ClassDef) for sub in stmt.body)
            if not has_nested_cls:
                violations.extend(
                    _check_768_register_budget_in_scope(
                        stmt, stmt.name, stmt.lineno, rel_path, module_int_env, module_seq_env
                    )
                )
    return violations


# ---------------------------------------------------------------------------
# Guardrail 4: @triton.jit no chained 2D tl.sum(tl.sum(x, 1), 0) TMEM crash
# ---------------------------------------------------------------------------


def _is_triton_jit_function(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        chain = _attr_chain(target) or ""
        if chain in ("jit", "triton.jit") or chain.endswith(".triton.jit"):
            return True
    return False


def _tl_sum_axis(call: ast.Call) -> int | None:
    chain = _attr_chain(call.func)
    if chain not in ("tl.sum", "triton.language.sum"):
        return None
    axis_node: ast.expr | None = None
    if len(call.args) >= 2:
        axis_node = call.args[1]
    else:
        for kw in call.keywords:
            if kw.arg == "axis":
                axis_node = kw.value
                break
    if (
        isinstance(axis_node, ast.Constant)
        and isinstance(axis_node.value, int)
        and not isinstance(axis_node.value, bool)
    ):
        return int(axis_node.value)
    return None


def _is_tl_sum_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _attr_chain(node.func) in (
        "tl.sum",
        "triton.language.sum",
    )


def _is_tl_reshape_expr(expr: ast.expr, reshaped_vars: set[str]) -> bool:
    if isinstance(expr, ast.Call) and _attr_chain(expr.func) in (
        "tl.reshape",
        "triton.language.reshape",
    ):
        return True
    if isinstance(expr, ast.Name) and expr.id in reshaped_vars:
        return True
    return False


def _is_chained_2d_triton_sum_axes(inner_ax: int | None, outer_ax: int | None) -> bool:
    """Return True for chained 2D->0D Triton reductions (``outer_ax == 0`` with inner 0/1, or 0->1)."""
    return (outer_ax == 0 and inner_ax in (0, 1)) or (outer_ax == 1 and inner_ax == 0)


def find_chained_2d_triton_sum_violations(tree: ast.Module, rel_path: str) -> list[str]:
    """Ban ``tl.sum(tl.sum(x, 0|1), 0)`` (or ``0 -> 1``) in ``@triton.jit`` unless inner uses ``tl.reshape``."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or not _is_triton_jit_function(node):
            continue

        # Track local variables directly produced by `tl.reshape(...)` or 1D `tl.sum(..., axis=0/1)`.
        reshaped_vars: set[str] = set()
        sum1d_vars: dict[str, tuple[int, int]] = {}  # var -> (lineno, axis)
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Assign)
                and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Name)
            ):
                var = sub.targets[0].id
                if isinstance(sub.value, ast.Call):
                    if _attr_chain(sub.value.func) in ("tl.reshape", "triton.language.reshape"):
                        reshaped_vars.add(var)
                    elif _is_tl_sum_call(sub.value) and sub.value.args:
                        ax = _tl_sum_axis(sub.value)
                        if ax in (0, 1) and not _is_tl_reshape_expr(sub.value.args[0], reshaped_vars):
                            sum1d_vars[var] = (sub.lineno, ax)

        for sub in ast.walk(node):
            if not _is_tl_sum_call(sub) or not sub.args:
                continue
            outer_ax = _tl_sum_axis(sub)
            if outer_ax not in (0, 1):
                continue
            inner = sub.args[0]
            # Pattern A: direct nested `tl.sum(tl.sum(x, 0|1), 0)` or `tl.sum(tl.sum(x, 0), 1)`.
            if _is_tl_sum_call(inner) and inner.args:
                inner_ax = _tl_sum_axis(inner)
                if _is_chained_2d_triton_sum_axes(inner_ax, outer_ax):
                    if not _is_tl_reshape_expr(inner.args[0], reshaped_vars):
                        violations.append(
                            f"{rel_path}:{sub.lineno} ({node.name}): chained 2D reduction "
                            f"`{ast.unparse(sub)}` crashes Triton SM100 TMEM layout pass "
                            "(use a single `tl.sum(x)` or an explicit `tl.reshape(...)` tree)"
                        )
            # Pattern B: two-statement chain `s = tl.sum(x, 0|1); total = tl.sum(s, 0)`.
            elif isinstance(inner, ast.Name) and inner.id in sum1d_vars:
                def_line, inner_ax = sum1d_vars[inner.id]
                if def_line < sub.lineno and _is_chained_2d_triton_sum_axes(inner_ax, outer_ax):
                    violations.append(
                        f"{rel_path}:{sub.lineno} ({node.name}): chained two-step 2D reduction "
                        f"`{inner.id}` (axis={inner_ax} at L{def_line}) -> `{ast.unparse(sub)}` "
                        "crashes Triton SM100 TMEM layout pass (use a single `tl.sum(x)`)"
                    )
    return violations


# ---------------------------------------------------------------------------
# Guardrail 5: Nested @cute.kernel / @cute.jit closures guarded by cache lookup
# ---------------------------------------------------------------------------


def _is_cute_jit_or_kernel_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    chain = _attr_chain(target)
    return chain in ("cute.kernel", "cute.jit")


def _annotation_is_pure_compile_key(ann: ast.expr | None) -> bool:
    """Return True only when ``ann`` explicitly proves a non-tensor compile-key parameter."""
    if ann is None:
        return False
    if isinstance(ann, ast.Constant):
        if ann.value is None:
            return True
        if isinstance(ann.value, str):
            # String forward reference: reject any Tensor/Any/object reference.
            if any(bad in ann.value for bad in ("Tensor", "Any", "object")):
                return False
            return True
        return False
    if isinstance(ann, (ast.Name, ast.Attribute)):
        chain = _attr_chain(ann) or ""
        if "Tensor" in chain or chain in ("Any", "object"):
            return False
        return chain in _SCALAR_ANNOTATION_ROOTS or chain.endswith(("Spec", "Config", "Layout", "Mode"))
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _annotation_is_pure_compile_key(ann.left) and _annotation_is_pure_compile_key(ann.right)
    if isinstance(ann, ast.Subscript):
        base_ok = _annotation_is_pure_compile_key(ann.value)
        if not base_ok:
            return False
        sl = ann.slice
        if isinstance(sl, ast.Tuple):
            return all(
                (isinstance(e, ast.Constant) and e.value is Ellipsis)
                or _annotation_is_pure_compile_key(e)
                for e in sl.elts
            )
        return _annotation_is_pure_compile_key(sl)
    return False


def _is_pure_compile_only_helper(fn: ast.FunctionDef) -> bool:
    """Return True if ``fn`` takes zero runtime tensor inputs (0 params or strictly compile-key typed)."""
    all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    if all_args and all_args[0].arg in ("self", "cls"):
        all_args = all_args[1:]
    if fn.args.vararg is not None or fn.args.kwarg is not None:
        return False
    if not all_args:
        return True
    return all(_annotation_is_pure_compile_key(arg.annotation) for arg in all_args)


def _has_pre_def_cache_guard(pre_stmts: list[ast.stmt]) -> bool:
    """Return True if ``pre_stmts`` performs a cache lookup + early return (or AOT cache loader)."""
    has_cache_lookup = False
    has_early_return = False
    for stmt in pre_stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                chain = _attr_chain(sub.func) or ""
                if (
                    chain.endswith((".get", "load_or_compile_cute_aot", "_compiled_cache"))
                    or "cache" in chain.lower()
                ):
                    has_cache_lookup = True
            elif isinstance(sub, ast.Compare):
                if any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                    for cmp in sub.comparators:
                        if "cache" in (_expr_key(cmp)).lower():
                            has_cache_lookup = True
            elif isinstance(sub, ast.Name) and "cache" in sub.id.lower():
                has_cache_lookup = True
        if isinstance(stmt, ast.If) and any(isinstance(s, ast.Return) for s in ast.walk(stmt)):
            has_early_return = True
        elif isinstance(stmt, ast.With) and any(
            isinstance(s, ast.If) and any(isinstance(r, ast.Return) for r in ast.walk(s))
            for s in stmt.body
        ):
            has_early_return = True
    return has_cache_lookup and has_early_return


def find_unguarded_nested_cute_closures(
    tree: ast.Module,
    lines: tuple[str, ...],
    rel_path: str,
) -> list[str]:
    """Find runtime functions defining nested ``@cute.kernel``/``@cute.jit`` before a cache check."""
    violations: list[str] = []

    def _has_ok_comment(lineno: int) -> bool:
        if 1 <= lineno <= len(lines) and _CUTE_CLOSURE_OK_RE.search(lines[lineno - 1]):
            return True
        if 2 <= lineno <= len(lines) and _CUTE_CLOSURE_OK_RE.search(lines[lineno - 2]):
            return True
        return False

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._fn_stack: list[ast.FunctionDef] = []
            self._checked_outers: set[tuple[str, int]] = set()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            is_cute = any(_is_cute_jit_or_kernel_decorator(d) for d in node.decorator_list)
            if is_cute and self._fn_stack:
                outer = self._fn_stack[0]
                key = (outer.name, outer.lineno)
                if key not in self._checked_outers:
                    self._checked_outers.add(key)
                    if not (
                        _has_ok_comment(outer.lineno)
                        or _has_ok_comment(node.lineno)
                        or _is_pure_compile_only_helper(outer)
                    ):
                        # Collect outer statements strictly before the statement containing `node`.
                        pre_stmts: list[ast.stmt] = []
                        for st in outer.body:
                            if st.lineno <= node.lineno <= (st.end_lineno or st.lineno):
                                break
                            pre_stmts.append(st)
                        if not _has_pre_def_cache_guard(pre_stmts):
                            violations.append(
                                f"{rel_path}:{node.lineno} (`{outer.name}` -> nested `{node.name}`): "
                                "nested `@cute.kernel`/`@cute.jit` defined before compile-cache "
                                "lookup + early return (leaks runtime GPU tensors via decorator "
                                "closure/frame cycles; fast-path cache hit before nested `def`)"
                            )
            self._fn_stack.append(node)
            self.generic_visit(node)
            self._fn_stack.pop()

    _Visitor().visit(tree)
    return violations


# ---------------------------------------------------------------------------
# Repository-wide contract tests
# ---------------------------------------------------------------------------


def test_contiguous_alignment_guard_never_uses_noop_contiguous() -> None:
    """Alignment guards checking ``data_ptr()`` must never fall back to no-op ``.contiguous()`` without ``.clone()``."""
    counts: dict[tuple[str, str], int] = {}
    unexpected: list[str] = []
    for py_path in _rglob_sorted(SRC_ROOT, "*.py"):
        text = _read_text(py_path)
        if "data_ptr(" not in text or ".contiguous(" not in text:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        for rel_p, fn_name, _lineno, detail in find_noop_contiguous_alignment_guards(
            _parse_ast(py_path), rel
        ):
            key = (rel_p, fn_name)
            counts[key] = counts.get(key, 0) + 1
            ceiling = _LEGACY_BITAND_CONTIGUOUS_GUARD_CEILINGS.get(key, 0)
            if "(%)" in detail or counts[key] > ceiling:
                unexpected.append(detail)

    assert not unexpected, (
        "No-op `.contiguous()` fallback in `data_ptr()` alignment guard(s):\n"
        + "\n".join(f"  - {v}" for v in unexpected)
    )


def test_cute_tmem_load_fence_after_copy_before_release() -> None:
    """SM100 CuTe ``fence_view_async_tmem_load()`` must follow TMEM ``cute.copy`` and precede ``consumer_release``."""
    counts: dict[tuple[str, str], int] = {}
    unexpected: list[str] = []
    for py_path in _rglob_sorted(KERNELS_ROOT, "*.py"):
        if "fence_view_async_tmem_load" not in _read_text(py_path):
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        for rel_p, fn_name, _lineno, detail in find_tmem_load_fence_order_violations(
            _parse_ast(py_path), rel
        ):
            key = (rel_p, fn_name)
            counts[key] = counts.get(key, 0) + 1
            ceiling = _LEGACY_TMEM_FENCE_ORDER_CEILINGS.get(key, 0)
            if counts[key] > ceiling:
                unexpected.append(detail)

    assert not unexpected, (
        "Invalid SM100 TMEM load fence ordering (`fence_view_async_tmem_load` must follow "
        "`cute.copy` and precede `consumer_release`):\n"
        + "\n".join(f"  - {v}" for v in unexpected)
    )


def test_cute_768_thread_cta_register_pool_within_61440() -> None:
    """SM100 768-thread warp-specialized CTAs must budget weighted registers <= ``61,440`` (``768 * 80``)."""
    violations: list[str] = []
    for py_path in _rglob_sorted(KERNELS_ROOT, "*.py"):
        if "setmaxregister" not in _read_text(py_path):
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(find_768_cta_register_pool_violations(_parse_ast(py_path), rel))

    assert not violations, (
        "SM100 768-thread CTA register budget exceeds 61,440 (`768 * 80`):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_triton_jit_no_chained_2d_sum_tmem_crash() -> None:
    """``@triton.jit`` kernels must not chain 2D ``tl.sum(tl.sum(x, 1), 0)`` without explicit ``tl.reshape``."""
    violations: list[str] = []
    for py_path in _rglob_sorted(SRC_ROOT, "*.py"):
        text = _read_text(py_path)
        if "tl.sum(" not in text or "jit" not in text:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(find_chained_2d_triton_sum_violations(_parse_ast(py_path), rel))

    assert not violations, (
        "Chained 2D `tl.sum` reduction(s) crashing Triton SM100 TMEM layout pass:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


_NESTED_CUTE_PREFILTER_RE = re.compile(r"^[ \t]+@cute\.(?:kernel|jit)\b", re.MULTILINE)


def test_nested_cute_jit_closure_guarded_by_cache_lookup() -> None:
    """Runtime functions defining nested ``@cute.kernel``/``@cute.jit`` must check cache before the nested ``def``."""
    violations: list[str] = []
    for py_path in _rglob_sorted(KERNELS_ROOT, "*.py"):
        text = _read_text(py_path)
        if not _NESTED_CUTE_PREFILTER_RE.search(text):
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            find_unguarded_nested_cute_closures(_parse_ast(py_path), _read_lines(py_path), rel)
        )

    assert not violations, (
        "Unguarded nested `@cute.kernel`/`@cute.jit` closure(s) risking GPU tensor leaks:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


# ---------------------------------------------------------------------------
# L2 Runtime Spec Validation (SM100 2-CTA MMA tile_n)
# ---------------------------------------------------------------------------


def test_lean_and_quack_spec_reject_invalid_2cta_tile_n() -> None:
    """``_LeanSpec`` and ``_QuackSpec`` must reject 2-CTA ``tile_n=48`` while allowing ``16`` and ``32``."""
    from invariant_kernel.kernels.common.linear.sm100_core import _LeanSpec, _QuackSpec

    with pytest.raises(ValueError, match="2-CTA MMA"):
        _LeanSpec((128, 48, 128), (2, 1))
    with pytest.raises(ValueError, match="2-CTA MMA"):
        _LeanSpec((128, 80, 128), (2, 1))
    with pytest.raises(ValueError, match="2-CTA MMA"):
        _QuackSpec(128, 48, 2, 1)
    with pytest.raises(ValueError, match="2-CTA MMA"):
        _QuackSpec(128, 80, 2, 1)

    lean_16 = _LeanSpec((128, 16, 128), (2, 1))
    lean_32 = _LeanSpec((128, 32, 128), (2, 1))
    lean_1cta_48 = _LeanSpec((64, 48, 128), (1, 1))
    assert lean_16.mma_tiler_mnk[1] == 16
    assert lean_32.mma_tiler_mnk[1] == 32
    assert lean_1cta_48.mma_tiler_mnk[1] == 48

    quack_16 = _QuackSpec(128, 16, 2, 1)
    quack_32 = _QuackSpec(128, 32, 2, 1)
    quack_1cta_48 = _QuackSpec(128, 48, 1, 1)
    assert quack_16.tile_n == 16
    assert quack_32.tile_n == 32
    assert quack_1cta_48.tile_n == 48


# ---------------------------------------------------------------------------
# Synthetic negative-control self-tests for all 5 AST finders
# ---------------------------------------------------------------------------


class TestLessonGuardrailNegativeControls:
    def test_negative_control_contiguous_alignment_guard(self) -> None:
        bad_ifexp_mod = """
def bad(dy):
    return dy if (dy.is_contiguous() and dy.data_ptr() % 16 == 0) else dy.contiguous()
"""
        bad_ifexp_rev = """
def bad_rev(dy):
    return dy.contiguous() if (not dy.is_contiguous() or dy.data_ptr() % 16 != 0) else dy
"""
        bad_if_stmt = """
def bad_if(x):
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        x = x.contiguous()
    return x
"""
        bad_ifexp_bitand = """
def bad_and(w):
    return w if w.is_contiguous() and (w.data_ptr() & 15) == 0 else w.contiguous()
"""
        good_code = """
def good(dy, w):
    dy_c = (
        dy
        if (dy.is_contiguous() and dy.stride(0) % 8 == 0 and dy.data_ptr() % 16 == 0)
        else (dy.clone() if dy.is_contiguous() else dy.contiguous())
    )
    if not w.is_contiguous() or w.data_ptr() % 16 != 0:
        w = w.contiguous()
        if w.data_ptr() % 16 != 0:
            w = w.clone()
    if dy_c.data_ptr() % 16 != 0:
        return None
    return dy_c, w
"""
        assert len(find_noop_contiguous_alignment_guards(ast.parse(bad_ifexp_mod), "syn.py")) == 1
        assert len(find_noop_contiguous_alignment_guards(ast.parse(bad_ifexp_rev), "syn.py")) == 1
        assert len(find_noop_contiguous_alignment_guards(ast.parse(bad_if_stmt), "syn.py")) == 1
        assert len(find_noop_contiguous_alignment_guards(ast.parse(bad_ifexp_bitand), "syn.py")) == 1
        assert find_noop_contiguous_alignment_guards(ast.parse(good_code), "syn.py") == []

    def test_negative_control_cute_tmem_load_fence_order(self) -> None:
        bad_fence_before_copy = """
def kernel():
    s_pipe.consumer_wait(s_st)
    cute.arch.fence_view_async_tmem_load()
    cute.copy(thr_ld_s, tS, rS)
    s_pipe.consumer_release(s_st)
"""
        bad_release_before_fence = """
def kernel():
    o_pipe.consumer_wait(o_st)
    cute.copy(thr_ld_o, tO, rO)
    o_pipe.consumer_release(o_st)
    cute.arch.fence_view_async_tmem_load()
"""
        bad_post_loop_release = """
def kernel(cond):
    o_pipe.consumer_wait(o_st)
    for i in range(2):
        if cond:
            cute.copy(thr_ld_o, tO, rO)
        o_pipe.consumer_release(o_st)
    cute.arch.fence_view_async_tmem_load()
"""
        good_code = """
class GoodKernel:
    def t2r_half(self, src):
        cute.copy(thr_t2r, src, dst)
        return dst

    def kernel(self, cond):
        s_pipe.consumer_wait(s_st)
        if cond:
            cute.copy(thr_ld_s0, tS0, rS)
        else:
            cute.copy(thr_ld_s1, tS1, rS)
        cute.arch.fence_view_async_tmem_load()
        s_pipe.consumer_release(s_st)

        o_pipe.consumer_wait(o_st)
        r = self.t2r_half(tO)
        cute.arch.fence_view_async_tmem_load()
        o_pipe.consumer_release(o_st)

        cute.copy(thr_ld_o, tO, rO)
        if cond:
            cute.arch.fence_view_async_tmem_load()
            o_pipe.consumer_release_w_index(0)

        o_pipe.consumer_wait(o_st)
        for i in range(2):
            cute.copy(thr_ld_o, tO, rO)
        cute.arch.fence_view_async_tmem_load()
        o_pipe.consumer_release(o_st)
"""
        assert len(find_tmem_load_fence_order_violations(ast.parse(bad_fence_before_copy), "syn.py")) == 1
        rel_hits = find_tmem_load_fence_order_violations(ast.parse(bad_release_before_fence), "syn.py")
        assert len(rel_hits) == 1
        assert "consumer_release()" in rel_hits[0][3]
        loop_rel_hits = find_tmem_load_fence_order_violations(ast.parse(bad_post_loop_release), "syn.py")
        assert len(loop_rel_hits) == 1
        assert "consumer_release()" in loop_rel_hits[0][3]
        assert find_tmem_load_fence_order_violations(ast.parse(good_code), "syn.py") == []

    def test_negative_control_cute_768_thread_register_pool(self) -> None:
        bad_768_literal = """
class Bad768:
    def __init__(self):
        self.threads_per_cta = 768
        self.num_regs_load = 64
        self.num_regs_compute = 184
        self.num_regs_other = 72

    def kernel(self):
        if warp_idx < 16:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
        elif warp_idx < 20:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
"""
        bad_768_warps = """
class Bad768WarpIds:
    def __init__(self):
        self.load_warp_ids = tuple(range(16))
        self.compute_warp_ids = (16, 17, 18, 19)
        self.threads_per_cta = 24 * 32
        self.num_regs_load = 56
        self.num_regs_compute = 192
        self.num_regs_other = 80

    def kernel(self):
        if warp_idx in self.load_warp_ids:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
        elif warp_idx in self.compute_warp_ids:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
"""
        good_768 = """
class Good768:
    def __init__(self):
        self.threads_per_cta = 512 + 128 + 128
        self.num_regs_load = 56
        self.num_regs_compute = 184
        self.num_regs_other = 72

    def kernel(self):
        if tidx < 512:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
        elif tidx < 640:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
        else:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
"""
        good_512 = """
class Good512:
    def __init__(self):
        self.threads_per_cta = 512

    def kernel(self):
        if warp_idx < 4:
            cute.arch.setmaxregister_increase(160)
        elif warp_idx < 8:
            cute.arch.setmaxregister_increase(160)
        elif warp_idx < 12:
            cute.arch.setmaxregister_decrease(96)
        else:
            cute.arch.setmaxregister_decrease(88)
"""
        v1 = find_768_cta_register_pool_violations(ast.parse(bad_768_literal), "syn.py")
        assert len(v1) == 1 and "65536" in v1[0]
        v2 = find_768_cta_register_pool_violations(ast.parse(bad_768_warps), "syn.py")
        assert len(v2) == 1 and "63488" in v2[0]
        assert find_768_cta_register_pool_violations(ast.parse(good_768), "syn.py") == []
        assert find_768_cta_register_pool_violations(ast.parse(good_512), "syn.py") == []

    def test_negative_control_triton_chained_2d_sum(self) -> None:
        bad_nested = """
@triton.jit
def bad_k(x):
    return tl.sum(tl.sum(x, 1), 0)
"""
        bad_kw = """
@triton.jit
def bad_kw_k(x):
    return tl.sum(tl.sum(x, axis=1), axis=0)
"""
        bad_nested_ax0 = """
@triton.jit
def bad_ax0_k(x):
    return tl.sum(tl.sum(x, 0), 0)
"""
        bad_two_step = """
@triton.jit
def bad_two_step_k(x):
    row_s = tl.sum(x, 1)
    return tl.sum(row_s, 0)
"""
        bad_two_step_ax0 = """
@triton.jit
def bad_two_step_ax0_k(x):
    col_s = tl.sum(x, 0)
    return tl.sum(col_s, 0)
"""
        good_triton = """
@triton.jit
def good_k(v, x, x3d):
    a = tl.sum(tl.sum(tl.reshape(v, (8, 256)), 1), 0)
    b = tl.sum(x)
    c = tl.sum(tl.sum(x3d, axis=2), axis=1)
    return a + b + c
"""
        assert len(find_chained_2d_triton_sum_violations(ast.parse(bad_nested), "syn.py")) == 1
        assert len(find_chained_2d_triton_sum_violations(ast.parse(bad_kw), "syn.py")) == 1
        assert len(find_chained_2d_triton_sum_violations(ast.parse(bad_nested_ax0), "syn.py")) == 1
        assert len(find_chained_2d_triton_sum_violations(ast.parse(bad_two_step), "syn.py")) == 1
        assert len(find_chained_2d_triton_sum_violations(ast.parse(bad_two_step_ax0), "syn.py")) == 1
        assert find_chained_2d_triton_sum_violations(ast.parse(good_triton), "syn.py") == []

    def test_negative_control_nested_cute_jit_closure_cache_guard(self) -> None:
        bad_after_def = """
def run_gdn(q: torch.Tensor, k: torch.Tensor, out: torch.Tensor):
    @cute.kernel
    def _kernel(qt, kt, ot):
        pass

    compiled = cache.get("compiled")
    if compiled is not None:
        return compiled(q, k, out)
"""
        bad_unannotated = """
def run_unannotated(q, out):
    @cute.jit
    def _launch(qt, ot):
        pass

    if "k" in _CACHE:
        return _CACHE["k"](q, out)
"""
        good_code = """
def run_good(q: torch.Tensor, out: torch.Tensor):
    compiled = cache.get("compiled")
    if compiled is not None:
        compiled(q, out)
        return out

    @cute.kernel
    def _kernel(qt, ot):
        pass

def _build_class_only() -> type:
    class _K:
        @cute.kernel
        def kernel(self):
            pass
    return _K

def _compile_config_only(tile_m: int, use_pdl: bool) -> Any:
    @cute.jit
    def _launch():
        pass
    return _launch

def run_explicit_ok(q: torch.Tensor):  # cute-closure-ok: unit-test exemption
    @cute.kernel
    def _kernel(qt):
        pass
"""
        assert (
            len(
                find_unguarded_nested_cute_closures(
                    ast.parse(bad_after_def), tuple(bad_after_def.splitlines()), "syn.py"
                )
            )
            == 1
        )
        assert (
            len(
                find_unguarded_nested_cute_closures(
                    ast.parse(bad_unannotated), tuple(bad_unannotated.splitlines()), "syn.py"
                )
            )
            == 1
        )
        assert (
            find_unguarded_nested_cute_closures(
                ast.parse(good_code), tuple(good_code.splitlines()), "syn.py"
            )
            == []
        )


# ---------------------------------------------------------------------------
# Guardrail 6: autograd.Function.backward CUDA primary context bind before Driver API queries
# ---------------------------------------------------------------------------

_AUTOG_DRIVER_API_CALLEES: tuple[str, ...] = (
    "HardwareInfo",
    "quack_gemm",
    "gemm_act",
    "gemm_dact",
    "deep_gemm",
    "sm100_fp8_",
    "sm100_gdn_",
    "cute_bwd",
    "cuDevice",
    "cuModule",
)


def _calls_driver_or_cute_bwd(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        callee = _attr_chain(sub.func)
        if callee and any(tok in callee for tok in _AUTOG_DRIVER_API_CALLEES):
            return True
    return False


def _has_cuda_device_bind(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        callee = _attr_chain(sub.func)
        if callee and (callee.endswith("cuda.set_device") or callee.endswith("cuda.device")):
            return True
    return False


def find_unguarded_autograd_driver_backward_violations(
    tree: ast.Module, rel_path: str
) -> list[str]:
    """Return violations where ``autograd.Function.backward`` queries CUDA Driver/QuACK without binding context."""
    top_fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    violations: list[str] = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        if not any("Function" in (_attr_chain(b) or "") for b in cls.bases):
            continue
        for item in cls.body:
            if not isinstance(item, ast.FunctionDef) or item.name != "backward":
                continue
            direct = _calls_driver_or_cute_bwd(item)
            called = [
                sub.func.id
                for sub in ast.walk(item)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in top_fns
            ]
            via_helpers = [c for c in called if _calls_driver_or_cute_bwd(top_fns[c])]
            if not (direct or via_helpers):
                continue
            if _has_cuda_device_bind(item) or (
                bool(via_helpers)
                and not direct
                and all(_has_cuda_device_bind(top_fns[c]) for c in via_helpers)
            ):
                continue
            violations.append(
                f"{rel_path}:{item.lineno}: {cls.name}.backward invokes QuACK/CUTLASS/Driver API "
                "without binding CUDA primary context (`torch.cuda.set_device` or `with torch.cuda.device(...)`)"
            )
    return violations


class TestAutogradBackwardCudaContextContract:
    def test_all_autograd_driver_backwards_bind_cuda_context(self) -> None:
        """All ``autograd.Function.backward`` invoking Driver/QuACK/CuTe bwd must bind CUDA primary context."""
        violations: list[str] = []
        for py_path in _rglob_sorted(SRC_ROOT, "*.py"):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                find_unguarded_autograd_driver_backward_violations(_parse_ast(py_path), rel)
            )
        assert not violations, (
            "Unguarded autograd.Function.backward Driver/QuACK/CuTe calls:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_fp8_kernels_no_bare_set_device_outside_autograd_backward(self) -> None:
        """Public FP8 entrypoints must use ``with torch.cuda.device(...)`` rather than bare ``set_device``."""
        violations: list[str] = []
        for py_path in _rglob_sorted(KERNELS_ROOT, "*.py"):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            if "/fp8/" not in rel and "fp8" not in py_path.name:
                continue
            tree = _parse_ast(py_path)
            allowed_lines: set[int] = set()
            for cls in ast.walk(tree):
                if isinstance(cls, ast.ClassDef) and any("Function" in (_attr_chain(b) or "") for b in cls.bases):
                    for item in cls.body:
                        if isinstance(item, ast.FunctionDef) and item.name == "backward":
                            for sub in ast.walk(item):
                                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "set_device":
                                    allowed_lines.add(sub.lineno)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "set_device"
                    and node.lineno not in allowed_lines
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: bare `torch.cuda.set_device(...)` outside autograd.Function.backward"
                    )
        assert not violations, (
            "Bare torch.cuda.set_device(...) outside autograd.Function.backward in FP8 kernels:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_negative_control_autograd_backward_cuda_context_guard(self) -> None:
        bad_direct = """
class BadDirect(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        quack_gemm(grad)
        return grad
"""
        bad_helper = """
def _helper_bwd(grad):
    return HardwareInfo().get()

class BadHelper(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        _helper_bwd(grad)
        return grad
"""
        good_direct = """
class GoodDirect(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        if grad.is_cuda:
            torch.cuda.set_device(grad.device)
        HardwareInfo().get()
        return grad
"""
        good_helper = """
def _helper_bound(grad):
    with torch.cuda.device(grad.device):
        sm100_gdn_native_mixed_vjp(grad)

class GoodHelper(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad):
        _helper_bound(grad)
        return grad
"""
        assert len(find_unguarded_autograd_driver_backward_violations(ast.parse(bad_direct), "syn.py")) == 1
        assert len(find_unguarded_autograd_driver_backward_violations(ast.parse(bad_helper), "syn.py")) == 1
        assert find_unguarded_autograd_driver_backward_violations(ast.parse(good_direct), "syn.py") == []
        assert find_unguarded_autograd_driver_backward_violations(ast.parse(good_helper), "syn.py") == []
