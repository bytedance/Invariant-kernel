# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Universal SM100 CuTe DSL static AST guardrails.

Runs strictly on CPU in < 1 second with zero skips under ``pytest --contract``:
- Forbids non-zero TMEM column offsets inside ``cute.recast_ptr(...)`` for
  ``tcgen05`` TS-MMA operand ``A`` fragments across ``src/invariant_kernel/kernels/``,
  preventing CuTe DSL's ``recast_iter`` / ``make_fragment_A`` lowering from
  mis-scaling or dropping non-zero 32-bit TMEM offsets when recasting to 16-bit
  matrix operands (with negative and positive self-tests).
"""

from __future__ import annotations

import ast

import pytest

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_python_files,
    parse_ast_cached,
    read_text_cached,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"

_SF_DTYPE_TOKENS: tuple[str, ...] = (
    "sf_dtype",
    "Float8E8M0",
    "Float8E8M0FNU",
)


def _is_cute_recast_ptr_call(node: ast.Call) -> bool:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr == "recast_ptr":
        return True
    if isinstance(fn, ast.Name) and fn.id == "recast_ptr":
        return True
    return False


def _collect_class_zero_attrs(cls_node: ast.ClassDef) -> set[str]:
    """Return ``self.<attr>`` names statically bound to integer ``0`` inside ``__init__``."""
    zero_attrs: set[str] = set()
    nonzero_attrs: set[str] = set()
    for item in cls_node.body:
        if not isinstance(item, ast.FunctionDef) or item.name != "__init__":
            continue
        for sub in ast.walk(item):
            if not isinstance(sub, ast.Assign):
                continue
            is_zero = (
                isinstance(sub.value, ast.Constant)
                and sub.value.value == 0
                and not isinstance(sub.value.value, bool)
            )
            for tgt in sub.targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    if is_zero:
                        zero_attrs.add(tgt.attr)
                    else:
                        nonzero_attrs.add(tgt.attr)
    return zero_attrs - nonzero_attrs


def _expr_is_zero(node: ast.AST, zero_attrs: set[str]) -> bool:
    if isinstance(node, ast.Constant) and node.value == 0 and not isinstance(node.value, bool):
        return True
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr in zero_attrs
    ):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"Int32", "Int64", "Uint32"}
        and len(node.args) == 1
        and _expr_is_zero(node.args[0], zero_attrs)
    ):
        return True
    return False


def _expr_is_tmem_ptr(node: ast.AST, tmem_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in tmem_vars or "tmem" in node.id.lower()
    if isinstance(node, ast.Attribute):
        return "tmem" in node.attr.lower()
    return False


def _extract_recast_dtype_str(call: ast.Call) -> str:
    for kw in call.keywords:
        if kw.arg == "dtype":
            return ast.unparse(kw.value)
    if len(call.args) >= 3:
        return ast.unparse(call.args[2])
    return ""


def _scan_tmem_recast_ptr_violations(tree: ast.Module, rel_path: str) -> list[str]:
    """Detect ``cute.recast_ptr(<tmem_ptr> +/- <nonzero>, dtype=<non-SF>)`` for TS-MMA.

    CuTe DSL's ``recast_iter`` / ``make_fragment_A`` lowering drops or mis-scales non-zero
    32-bit TMEM column offsets when recasting to 16-bit matrix operands (e.g. ``BFloat16``).
    Scale-factor recasts (``sf_dtype`` / ``Float8E8M0*``) and TMEM tensors exclusively fed
    to ``tcgen05.make_s2t_copy`` (never ``make_fragment_A``) are explicitly permitted.
    """
    violations: list[str] = []

    def _inspect_fn(fn_node: ast.FunctionDef, zero_attrs: set[str]) -> None:
        # 1. Track local variables bound from `*.retrieve_ptr(...)` as TMEM base pointers.
        tmem_vars: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                val_fn = sub.value.func
                if isinstance(val_fn, ast.Attribute) and val_fn.attr == "retrieve_ptr":
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            tmem_vars.add(tgt.id)

        # 2. Index variables passed to `make_fragment_A` vs `make_s2t_copy` (via local_tile).
        frag_a_vars: set[str] = set()
        s2t_vars: set[str] = set()
        tile_aliases: dict[str, set[str]] = {}
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                call_src = ast.unparse(sub.value.func)
                if "local_tile" in call_src or "filter_zeros" in call_src:
                    used_names = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            tile_aliases.setdefault(tgt.id, set()).update(used_names)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr == "make_fragment_A":
                    for arg in sub.args:
                        frag_a_vars.update(n.id for n in ast.walk(arg) if isinstance(n, ast.Name))
                elif sub.func.attr == "make_s2t_copy":
                    for arg in sub.args:
                        names = {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)}
                        s2t_vars.update(names)
                        for nm in list(names):
                            s2t_vars.update(tile_aliases.get(nm, set()))

        # Map each `cute.recast_ptr` call inside an assignment to its assigned variable name(s).
        recast_assign_targets: dict[int, set[str]] = {}
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign):
                tgt_names = {t.id for t in sub.targets if isinstance(t, ast.Name)}
                if tgt_names:
                    for inner in ast.walk(sub.value):
                        if isinstance(inner, ast.Call) and _is_cute_recast_ptr_call(inner):
                            recast_assign_targets.setdefault(id(inner), set()).update(tgt_names)

        # 3. Inspect every `cute.recast_ptr(...)` call in this function.
        for sub in ast.walk(fn_node):
            if not (isinstance(sub, ast.Call) and _is_cute_recast_ptr_call(sub)):
                continue
            if not sub.args:
                continue
            ptr_arg = sub.args[0]
            if not isinstance(ptr_arg, ast.BinOp) or not isinstance(ptr_arg.op, (ast.Add, ast.Sub)):
                continue
            left_is_tmem = _expr_is_tmem_ptr(ptr_arg.left, tmem_vars)
            right_is_tmem = _expr_is_tmem_ptr(ptr_arg.right, tmem_vars)
            if not (left_is_tmem or right_is_tmem):
                continue
            offset_expr = ptr_arg.right if left_is_tmem else ptr_arg.left
            if _expr_is_zero(offset_expr, zero_attrs):
                continue

            dtype_str = _extract_recast_dtype_str(sub)
            if any(tok in dtype_str for tok in _SF_DTYPE_TOKENS):
                continue

            assigned = recast_assign_targets.get(id(sub), set())
            if assigned and assigned.issubset(s2t_vars) and not (assigned & frag_a_vars):
                continue

            violations.append(
                f"{rel_path}:{sub.lineno}:{fn_node.name}: non-zero TMEM offset inside "
                f"cute.recast_ptr({ast.unparse(ptr_arg)}, dtype={dtype_str or '?'}); "
                "place S0 at TMEM col 0, call cute.recast_ptr(tmem_ptr, dtype=...) at offset 0, "
                "and apply post-recast iterator offsets after make_fragment_A"
            )

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._zero_stack: list[set[str]] = [set()]

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._zero_stack.append(_collect_class_zero_attrs(node))
            self.generic_visit(node)
            self._zero_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            _inspect_fn(node, self._zero_stack[-1])
            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


@pytest.mark.contract
def test_tmem_recast_ptr_nonzero_offset_ts_mma_guard() -> None:
    """Forbid non-zero TMEM column offsets inside ``cute.recast_ptr`` for ``tcgen05`` TS-MMA."""
    violations: list[str] = []
    for py_path in iter_repo_python_files(KERNELS_ROOT):
        text = read_text_cached(py_path, errors="ignore")
        if "recast_ptr" not in text:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_scan_tmem_recast_ptr_violations(parse_ast_cached(py_path), rel))

    assert not violations, (
        "Non-zero TMEM offset inside cute.recast_ptr() risks mis-scaling/dropping TMEM columns "
        "in tcgen05 TS-MMA:\n" + "\n".join(f"  - {v}" for v in violations)
    )


@pytest.mark.contract
def test_tmem_recast_ptr_guard_negative_and_positive_controls() -> None:
    """Synthetic self-tests proving the TMEM ``recast_ptr`` guard catches real bugs without false positives."""
    bad_literal = """
class _BadPrefill:
    def kernel(self, tmem, thr_pv, tP_layout):
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tP = cute.make_tensor(cute.recast_ptr(tmem_ptr + 256, dtype=BFloat16), tP_layout.outer)
        tOrP = thr_pv.make_fragment_A(tP)
"""
    hits = _scan_tmem_recast_ptr_violations(ast.parse(bad_literal), "synthetic_bad_literal.py")
    assert len(hits) == 1 and "tmem_ptr + 256" in hits[0]

    bad_attr = """
class _BadAttrOffset:
    def __init__(self):
        self.tmem_s_off = 128

    def kernel(self, tmem, thr_pv, tP_layout):
        base = tmem.retrieve_ptr(Float32)
        tP = cute.make_tensor(cute.recast_ptr(base + self.tmem_s_off, dtype=cutlass.BFloat16), tP_layout)
        tOrP = thr_pv.make_fragment_A(tP)
"""
    hits_attr = _scan_tmem_recast_ptr_violations(ast.parse(bad_attr), "synthetic_bad_attr.py")
    assert len(hits_attr) == 1 and "base + self.tmem_s_off" in hits_attr[0]

    good_offset_zero_and_sf = """
class _GoodPrefillAndFp8:
    def __init__(self):
        self.tmem_P0_offset = 0

    def kernel(self, tmem, thr_pv, tP_layout, tSfa_layout, cp_atom):
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tP0 = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=BFloat16), tP_layout.outer)
        tP_zero = cute.make_tensor(cute.recast_ptr(tmem_ptr + self.tmem_P0_offset, dtype=BFloat16), tP_layout.outer)
        tOrP_0a = thr_pv.make_fragment_A(tP0)[None, None, None, 0]
        tOrP_1a = cute.make_tensor(tOrP_0a.iterator + 256, tOrP_0a.layout)
        tSFA = cute.make_tensor(cute.recast_ptr(tmem_ptr + 256, dtype=self.sf_dtype), tSfa_layout)
        tQr = cute.make_tensor(cute.recast_ptr(tmem_ptr + 384, dtype=self.dtype), tP_layout)
        t_tile = cute.filter_zeros(cute.local_tile(tQr, (128, 16), (0, 0)))
        s2t = tcgen05.make_s2t_copy(cp_atom, t_tile)
"""
    assert _scan_tmem_recast_ptr_violations(ast.parse(good_offset_zero_and_sf), "synthetic_good.py") == []
