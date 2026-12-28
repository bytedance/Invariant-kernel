# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU-only anti-regression guards for Nov 22-24 SM100 kernel, vLLM V2, and 512K optimizations.

Locks the structural invariants introduced by the pre-release Nov 22-24 optimization series (plus Stage-5
consolidation cleanups) via static AST inspection, signature binding, and zero-GPU
CPU/meta-tensor checks so subtle races, deadlocks, 512K int32 overflows, dynamic-shape
JIT regressions, and CPU hot-path regressions cannot silently re-enter the codebase.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import re

import numpy as np
import pytest
import torch


from _shared.repo_ast_cache import (
    REPO_ROOT,
    parse_ast_cached as _parse_ast,
    read_text_cached as _read_text,
)


def _parse_module(rel_path: str) -> tuple[Path, str, ast.Module]:
    path = REPO_ROOT / rel_path
    return path, _read_text(path), _parse_ast(path)


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name!r} not found")


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _call_attr_chain(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _is_attr_call(node: ast.AST, suffix: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    chain = _call_attr_chain(node.func)
    return chain == suffix or (chain is not None and chain.endswith(f".{suffix}"))


def _stmt_contains_call(stmt: ast.AST, suffix: str) -> bool:
    return any(_is_attr_call(n, suffix) for n in ast.walk(stmt))


# ---------------------------------------------------------------------------
# 1. Gemma 4 SWA SM100 decode odd-first_tile_g WAR barrier, decode.cu & LBNHC
# ---------------------------------------------------------------------------


def test_gemma4_swa_sm100_decode_odd_first_tile_war_barrier() -> None:
    """All 3 Gemma 4 SM100 SWA decode classes must synchronize wg0_bar after odd-ft _softmax_step_32t(True, 32)."""
    _, _, tree = _parse_module("src/invariant_kernel/kernels/gemma4/swa/decode_sm100.py")

    def _is_odd_ft_softmax_stmt(stmt: ast.AST) -> bool:
        expr = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else None
        return (
            isinstance(expr, ast.Call)
            and _call_attr_chain(expr.func) == "self._softmax_step_32t"
            and len(expr.args) >= 2
            and isinstance(expr.args[0], ast.Constant)
            and expr.args[0].value is True
            and isinstance(expr.args[1], ast.Constant)
            and expr.args[1].value == 32
        )

    classes = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }

    def _resolve_methods(cls_name: str) -> dict[str, ast.FunctionDef]:
        """Resolve method table across the class and its AST base classes (MRO-aware)."""
        methods: dict[str, ast.FunctionDef] = {}
        visited: set[str] = set()

        def _visit(name: str) -> None:
            if name in visited or name not in classes:
                return
            visited.add(name)
            cls_node = classes[name]
            for base in cls_node.bases:
                if isinstance(base, ast.Name):
                    _visit(base.id)
            for item in cls_node.body:
                if isinstance(item, ast.FunctionDef):
                    methods[item.name] = item

        _visit(cls_name)
        return methods

    def _collect_reachable_methods(
        methods: dict[str, ast.FunctionDef], entry_names: list[str]
    ) -> list[ast.FunctionDef]:
        seen: set[str] = set()
        queue = list(entry_names)
        out: list[ast.FunctionDef] = []
        while queue:
            mname = queue.pop()
            if mname in seen or mname not in methods:
                continue
            seen.add(mname)
            fn = methods[mname]
            out.append(fn)
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Call):
                    chain = _call_attr_chain(sub.func)
                    if chain and chain.startswith("self."):
                        callee = chain.split(".", 1)[1]
                        if callee in methods and callee not in seen:
                            queue.append(callee)
        return out

    # 1. Global guard: zero unguarded odd-ft _softmax_step_32t(True, 32) anywhere in decode_sm100.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for branch in (node.body, node.orelse):
                for idx, stmt in enumerate(branch):
                    if _is_odd_ft_softmax_stmt(stmt):
                        after_stmts = branch[idx + 1 :]
                        assert any(
                            isinstance(s, ast.Expr)
                            and _is_attr_call(s.value, "wg0_bar.arrive_and_wait")
                            for s in after_stmts
                        ), (
                            f"Unguarded odd-first_tile_g self._softmax_step_32t(True, 32, ...) "
                            f"missing wg0_bar.arrive_and_wait() at line {stmt.lineno}"
                        )

    # 2. Per-class MRO + call-graph guard: every decode class's @cute.kernel must reach a guarded odd-ft branch.
    for cls_name in ("_DecodeSwaSm100", "_DecodeSwaSm100Persist", "_DecodeSwaSm100Cluster"):
        assert cls_name in classes, f"Class {cls_name!r} not found"
        methods = _resolve_methods(cls_name)
        kernel_entries = [
            name
            for name, fn in methods.items()
            if any(_call_attr_chain(d) == "cute.kernel" for d in fn.decorator_list)
        ]
        assert kernel_entries, f"{cls_name}: missing @cute.kernel entry method"
        reachable = _collect_reachable_methods(methods, kernel_entries)
        checked_branches = 0
        for fn in reachable:
            for node in ast.walk(fn):
                if not isinstance(node, ast.If) or not node.orelse:
                    continue
                softmax_indices = [
                    idx for idx, stmt in enumerate(node.orelse) if _is_odd_ft_softmax_stmt(stmt)
                ]
                if not softmax_indices:
                    continue
                checked_branches += 1
                after_stmts = node.orelse[softmax_indices[-1] + 1 :]
                has_bar_after = any(
                    isinstance(stmt, ast.Expr) and _is_attr_call(stmt.value, "wg0_bar.arrive_and_wait")
                    for stmt in after_stmts
                )
                assert has_bar_after, (
                    f"{cls_name} ({fn.name}): missing wg0_bar.arrive_and_wait() after odd-first_tile_g "
                    f"self._softmax_step_32t(True, 32, ...) at line {node.lineno}"
                )
        assert checked_branches >= 1, (
            f"{cls_name}: expected at least one reachable odd-first_tile_g else branch calling "
            "_softmax_step_32t(True, 32, ...)"
        )


def test_gemma4_fa4_decode_cu_unconditional_syncthreads_and_lbnhc_strides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """decode.cu phase_merge_fast_cpasync3_w4_s32 needs unconditional __syncthreads; decode_sm100 accepts LBNHC."""
    cu_path = REPO_ROOT / "src/invariant_kernel/kernels/gemma4/attention/fa4/decode.cu"
    cu_text = cu_path.read_text(encoding="utf-8")
    start = cu_text.index("void phase_merge_fast_cpasync3_w4_s32(")
    next_global = cu_text.find("__global__", start + 1)
    fn_body = cu_text[start:next_global] if next_global != -1 else cu_text[start:]

    assert "if (n_sub > 1) __syncthreads();" not in fn_body, (
        "Conditional `if (n_sub > 1) __syncthreads();` skips CTA barrier when splits <= 128"
    )
    post_nsub2 = re.search(
        r"if\s*\(\s*n_sub\s*==\s*2\s*\)\s*\{.*?\n\s*\}\s*\n\s*__syncthreads\(\);",
        fn_body,
        flags=re.DOTALL,
    )
    assert post_nsub2 is not None, (
        "Expected unconditional __syncthreads(); after `if (n_sub == 2)` wait block in "
        "phase_merge_fast_cpasync3_w4_s32"
    )

    _, dec_src, dec_tree = _parse_module(
        "src/invariant_kernel/kernels/gemma4/attention/fa4/decode_sm100.py"
    )
    elig_fn = _find_function(dec_tree, "is_sm100_decode_eligible")
    elig_src = ast.get_source_segment(dec_src, elig_fn) or ""
    assert "k.stride(1)" not in elig_src and "k.stride(2)" not in elig_src, (
        "is_sm100_decode_eligible must accept dynamic LBNHC KV outer strides instead of hardcoding NHD"
    )
    assert "stride(-1) != 1" in elig_src and "% 8" in elig_src

    # Functional check: vLLM 0.32 LBNHC KV views with non-contiguous outer strides are eligible.
    from invariant_kernel.kernels.gemma4.attention.fa4 import decode_sm100 as g4_dec_mod

    monkeypatch.setattr(g4_dec_mod, "sm_capability", lambda _dev=None: (10, 0))
    q = torch.empty((4, 1, 16, 512), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    # LBNHC-like backing: [blocks=4, page=32, layers=2, kv_heads=2, D=512] -> stride(1)=2048, stride(0)=65536.
    k_lbnhc = torch.empty((4, 32, 2, 2, 512), dtype=torch.bfloat16)[:, :, 0, :, :]
    v_lbnhc = torch.empty((4, 32, 2, 2, 512), dtype=torch.bfloat16)[:, :, 1, :, :]
    pt = torch.zeros((4, 2), dtype=torch.int32)
    assert g4_dec_mod.is_sm100_decode_eligible(q, k_lbnhc, v_lbnhc, out, pt, 512, 32, False, True)


# ---------------------------------------------------------------------------
# 2. Qwen3.8 dist_p2p collective-invariant dispatch, capture guard & arch dedup
# ---------------------------------------------------------------------------


def test_dist_p2p_collective_invariant_protocol_and_ring_guards() -> None:
    """p2p_allreduce_into must never branch protocol on rank-local data_ptr(); ensure_layout must guard capture & sync."""
    _, _, tree = _parse_module("src/invariant_kernel/kernels/common/dist_p2p.py")

    fn = _find_function(tree, "p2p_allreduce_into")
    ar_ifs = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        and any(_is_attr_call(n, "_get_sm100_p2p_allreduce_runner") for n in ast.walk(node))
    ]
    assert len(ar_ifs) == 1, "Expected single SM100 P2P AllReduce fast-path branch in p2p_allreduce_into"
    ar_if = ar_ifs[0]

    # Condition MUST be collective-invariant (no rank-local data_ptr alignment check).
    cond_data_ptr = [
        n for n in ast.walk(ar_if.test) if isinstance(n, ast.Attribute) and n.attr == "data_ptr"
    ]
    assert not cond_data_ptr, (
        "p2p_allreduce_into protocol selection must NEVER depend on rank-local data_ptr() "
        "(can diverge across ranks and deadlock)"
    )

    # Inside the chosen protocol branch, local staging handles unaligned pointers and sets active device.
    body_data_ptr = [
        n
        for stmt in ar_if.body
        for n in ast.walk(stmt)
        if isinstance(n, ast.Attribute) and n.attr == "data_ptr"
    ]
    assert len(body_data_ptr) >= 2, (
        "p2p_allreduce_into fast path must locally stage unaligned inp_1d / out_1d inside the branch"
    )
    set_dev_lines = [
        n.lineno
        for stmt in ar_if.body
        for n in ast.walk(stmt)
        if _is_attr_call(n, "torch.cuda.set_device")
    ]
    runner_lines = [
        n.lineno
        for stmt in ar_if.body
        for n in ast.walk(stmt)
        if _is_attr_call(n, "_get_sm100_p2p_allreduce_runner")
    ]
    assert set_dev_lines and min(set_dev_lines) < min(runner_lines), (
        "p2p_allreduce_into must ensure torch.cuda.set_device(...) before calling _get_sm100_p2p_allreduce_runner"
    )

    # SymmSlotRing.ensure_layout must reject CUDA Graph capture and run pre/post-zero barriers.
    ring_cls = _find_class(tree, "SymmSlotRing")
    ensure_fn = _find_function(ring_cls, "ensure_layout")
    has_capture_guard = any(
        _is_attr_call(n, "torch.cuda.is_current_stream_capturing") for n in ast.walk(ensure_fn)
    )
    assert has_capture_guard, (
        "SymmSlotRing.ensure_layout must guard against rebuilding symmetric ring during CUDA Graph capture"
    )
    barrier_calls = [
        n
        for n in ast.walk(ensure_fn)
        if _is_attr_call(n, "pool.barrier")
    ]
    zero_calls = [
        n for n in ast.walk(ensure_fn) if _is_attr_call(n, "zero_")
    ]
    assert len(barrier_calls) >= 2 and zero_calls, (
        "SymmSlotRing.ensure_layout must synchronize across ranks before & after zeroing signal pads"
    )


def test_qwen38_linear_configs_compile_and_unaligned_clone_guard() -> None:
    """_maybe_run_qwen38_sm100_linear must skip torch.compile tracing and .clone() unaligned contiguous slices."""
    _, _, tree = _parse_module(
        "src/invariant_kernel/integrations/vllm/qwen3_8/linear_configs.py"
    )
    fn = _find_function(tree, "_maybe_run_qwen38_sm100_linear")
    has_compiling_guard = any(
        _is_attr_call(n, "torch.compiler.is_compiling") for n in ast.walk(fn)
    )
    assert has_compiling_guard, (
        "_maybe_run_qwen38_sm100_linear must bail out when torch.compiler.is_compiling() is True"
    )

    unaligned_ifs = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        and any(isinstance(n, ast.Attribute) and n.attr == "data_ptr" for n in ast.walk(node.test))
    ]
    assert unaligned_ifs, "Expected alignment check on x_2d in _maybe_run_qwen38_sm100_linear"
    assert any(
        _is_attr_call(n, "x_2d.clone")
        for node in unaligned_ifs
        for stmt in node.body
        for n in ast.walk(stmt)
    ), (
        "Contiguous-but-unaligned x_2d must be reallocated with x_2d.clone() "
        "(.contiguous() is a no-op on contiguous unaligned slices)"
    )


def test_no_duplicate_is_sm100_cached_helpers_and_arch_cache_transparency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-module _is_sm100_cached/_check_sm100_cached duplicates stay retired; arch.sm_capability respects monkeypatches."""
    checked_paths = (
        "src/invariant_kernel/kernels/common/dist_p2p.py",
        "src/invariant_kernel/kernels/common/linear/tp_tree.py",
        "src/invariant_kernel/kernels/common/fp8/quant.py",
        "src/invariant_kernel/kernels/common/fp8/moe.py",
        "src/invariant_kernel/kernels/qwen35/moe_fp8.py",
        "src/invariant_kernel/integrations/vllm/symm_p2p.py",
        "src/invariant_kernel/integrations/vllm/qwen3_8/linear_configs.py",
    )
    for rel_path in checked_paths:
        _, _, tree = _parse_module(rel_path)
        fn_names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        assert (
            "_is_sm100_cached" not in fn_names
            and "_check_sm100_cached" not in fn_names
            and "_is_sm100_fast" not in fn_names
        ), (
            f"{rel_path}: duplicate SM100 capability cache helper found; reuse kernels/common/arch.py:is_sm100"
        )

    from invariant_kernel.kernels.common import arch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0))
    assert arch.sm_capability(torch.device("cuda:0")) == (10, 0)
    assert arch.is_sm100(torch.device("cuda:0")) is True
    assert arch.is_sm100(torch.device("cuda:0")) is True  # hit fast path

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    assert arch.sm_capability(torch.device("cuda:0")) == (9, 0)
    assert arch.is_sm100(torch.device("cuda:0")) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0))
    assert arch.is_sm100(torch.device("cuda:0")) is True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert arch.is_sm100(torch.device("cuda:0")) is False


# ---------------------------------------------------------------------------
# 3. Qwen3.5 512K FA4 L2-thrash guard, output_gate chunking & 512K Int64 fixes
# ---------------------------------------------------------------------------


def test_qwen35_512k_fa4_l2_thrash_and_output_gate_chunking() -> None:
    """Qwen3.5 virtual split uses SingleTileLPTScheduler (is_persistent=False, swizzle=1) and chunks output_gate."""
    _, _, tree = _parse_module("src/invariant_kernel/kernels/qwen35/fa4/runtime.py")
    instantiations = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_attr_chain(node.func) == "FixedRegionForwardSm100"
    ]
    assert len(instantiations) >= 4, "Expected varlen and dense FixedRegionForwardSm100 call sites"

    two_cta_count = 0
    for call in instantiations:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "is_persistent" in kw and isinstance(kw["is_persistent"], ast.Constant), (
            f"FixedRegionForwardSm100 at line {call.lineno} must explicitly pass is_persistent=False"
        )
        assert kw["is_persistent"].value is False, (
            f"FixedRegionForwardSm100 at line {call.lineno} regressed to is_persistent=True "
            "(causes 512K L2 head-flip thrashing)"
        )
        if (
            "use_2cta_instrs" in kw
            and isinstance(kw["use_2cta_instrs"], ast.Constant)
            and kw["use_2cta_instrs"].value is True
        ):
            two_cta_count += 1
            for reg_key, expected in (
                ("virtual_softmax_regs", 120),
                ("virtual_correction_regs", 184),
                ("virtual_other_regs", 24),
                ("virtual_g_smem_cols", 0),
                ("dual_correction", True),
                ("sm_stats_ping_pong", True),
            ):
                assert reg_key in kw and isinstance(kw[reg_key], ast.Constant), (
                    f"2-CTA FixedRegionForwardSm100 at line {call.lineno} missing {reg_key}={expected}"
                )
                assert kw[reg_key].value == expected, (
                    f"2-CTA FixedRegionForwardSm100 at line {call.lineno} has "
                    f"{reg_key}={kw[reg_key].value}, expected {expected}"
                )
    assert two_cta_count >= 2

    # Confirm upstream SingleTileLPTScheduler sets swizzle=1 once one KV head exceeds L2 (~50 MiB).
    from flash_attn.cute.tile_scheduler import SingleTileLPTScheduler

    lpt_src = inspect.getsource(SingleTileLPTScheduler.Params.create)
    assert "size_l2 < size_one_head" in lpt_src and "1 if size_l2 < size_one_head" in lpt_src

    # Verify exact 512K (2**31 elements) splits into two 16B-aligned <= 2**30 chunks on meta tensors.
    from invariant_kernel.kernels.qwen35.fa4.runtime import (
        _OUTPUT_GATE_MAX_CHUNK_ELEMS,
        _output_gate_chunks,
    )

    assert _OUTPUT_GATE_MAX_CHUNK_ELEMS == (1 << 30)
    t_512k = torch.empty((524288, 16, 256), dtype=torch.bfloat16, device="meta")
    g_512k = torch.empty_like(t_512k)
    o_512k = torch.empty_like(t_512k)
    chunks_512k = _output_gate_chunks(t_512k, g_512k, o_512k)
    assert len(chunks_512k) == 2
    assert sum(c[0].numel() for c in chunks_512k) == 524288 * 16 * 256
    assert all(0 < c[0].numel() <= (1 << 30) and c[0].numel() % 8 == 0 for c in chunks_512k)

    t_256k = torch.empty((262144, 16, 256), dtype=torch.bfloat16, device="meta")
    chunks_256k = _output_gate_chunks(t_256k, torch.empty_like(t_256k), torch.empty_like(t_256k))
    assert len(chunks_256k) == 1


def test_512k_int64_indexing_fixes_gemma4_and_qwen38() -> None:
    """Int64 coordinate/stride guards in shared FA4 producer and Qwen3.8 QSA backward."""
    _, fa4_src, fa4_tree = _parse_module(
        "src/invariant_kernel/kernels/common/fa4/producer.py"
    )
    vrt_fn = _find_function(fa4_tree, "_virtual_row_tensor")
    vrt_src = ast.get_source_segment(fa4_src, vrt_fn) or ""
    assert "Int64(row)" in vrt_src and "Int64(col_offset)" in vrt_src

    _, qsa_src, qsa_tree = _parse_module(
        "src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py"
    )
    assert qsa_src.count("Int64(q_row_stride)") >= 3, (
        "QsaBackwardSm100D256 must widen q_row_stride to Int64 for mOut, mdO_odo, and mdQ_zero"
    )
    ws_fn = _find_function(qsa_tree, "get_workspace_tensors")
    ws_src = ast.get_source_segment(qsa_src, ws_fn) or ""
    assert "Int64(self.acc_kv_dim)" in ws_src


# ---------------------------------------------------------------------------
# 4. Qwen3.8 QSA v0.32 BLNHC + async cp.async + do_not_specialize + precompile
# ---------------------------------------------------------------------------


def test_qwen38_qsa_blnhc_valid_count_and_async_cp_async_guards() -> None:
    """QSA SM100 decode/prefill/split submodules keep runtime BLNHC strides, valid_count, async cp.async & complete _AOT_SOURCES."""
    _, _, decode_tree = _parse_module("src/invariant_kernel/kernels/qwen38/qsa/_cute_decode.py")
    _, _, prefill_tree = _parse_module("src/invariant_kernel/kernels/qwen38/qsa/_cute_prefill.py")
    _, _, split_tree = _parse_module("src/invariant_kernel/kernels/qwen38/qsa/_cute_split_merge.py")
    _, _, fwd_tree = _parse_module("src/invariant_kernel/kernels/qwen38/qsa/cute_fwd.py")
    required_params = {"page_size", "block_stride_tokens", "kv_row_stride", "has_valid_count"}

    for cls_name in ("QsaDecodeSm100D256", "QsaDecodeWarpMmaSm100D256"):
        cls_node = _find_class(decode_tree, cls_name)
        call_fn = _find_function(cls_node, "__call__")
        kernel_fn = _find_function(cls_node, "kernel")
        call_args = {a.arg for a in call_fn.args.args}
        kernel_args = {a.arg for a in kernel_fn.args.args}
        assert required_params.issubset(call_args), (
            f"{cls_name}.__call__ missing BLNHC/valid_count params: {required_params - call_args}"
        )
        assert required_params.issubset(kernel_args), (
            f"{cls_name}.kernel missing BLNHC/valid_count params: {required_params - kernel_args}"
        )
        has_noinc = any(
            _is_attr_call(n, "cp_async_mbarrier_arrive_noinc") for n in ast.walk(cls_node)
        )
        assert has_noinc, f"{cls_name} must pipeline sparse gathers via cp_async_mbarrier_arrive_noinc"

    prefill_cls = _find_class(prefill_tree, "QsaForwardSm100D256")
    for method_name in ("__call__", "kernel"):
        m_args = {a.arg for a in _find_function(prefill_cls, method_name).args.args}
        assert required_params.issubset(m_args), (
            f"QsaForwardSm100D256.{method_name} missing BLNHC/valid_count params: {required_params - m_args}"
        )

    compact_cls = _find_class(split_tree, "QsaCompactSplitsSm100")
    for method_name in ("__call__", "kernel"):
        m_args = {a.arg for a in _find_function(compact_cls, method_name).args.args}
        assert "has_valid_count" in m_args, f"QsaCompactSplitsSm100.{method_name} missing has_valid_count"

    # Every load_or_compile_cute_aot call in cute_fwd.py must hash the shared _AOT_SOURCES tuple.
    aot_calls = [
        node
        for node in ast.walk(fwd_tree)
        if isinstance(node, ast.Call) and _call_attr_chain(node.func) == "load_or_compile_cute_aot"
    ]
    assert len(aot_calls) == 5, f"Expected 5 load_or_compile_cute_aot call sites in cute_fwd.py, got {len(aot_calls)}"
    for call in aot_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "source_files" in kw and isinstance(kw["source_files"], ast.Name) and kw["source_files"].id == "_AOT_SOURCES", (
            f"load_or_compile_cute_aot at cute_fwd.py:{call.lineno} must pass source_files=_AOT_SOURCES"
        )

    from invariant_kernel.kernels.qwen38.qsa import cute_fwd as qsa_cute_fwd

    aot_names = {p.name for p in qsa_cute_fwd._AOT_SOURCES}
    expected_aot = {
        "cute_fwd.py",
        "_cute_common.py",
        "_cute_decode.py",
        "_cute_prefill.py",
        "_cute_split_merge.py",
        "cute_ptx_math.py",
    }
    assert expected_aot.issubset(aot_names), (
        f"cute_fwd._AOT_SOURCES missing required files: {sorted(expected_aot - aot_names)}"
    )
    assert all(p.is_file() for p in qsa_cute_fwd._AOT_SOURCES)


def test_qwen38_qsa_triton_do_not_specialize_guards() -> None:
    """Dynamic row/column/request args in QSA Triton kernels must stay marked do_not_specialize."""
    expected_by_file: dict[str, set[str]] = {
        "src/invariant_kernel/kernels/qwen38/qsa/topk.py": {"columns", "rows"},
        "src/invariant_kernel/kernels/qwen38/qsa/qsa.py": {"num_rows", "num_requests"},
    }
    for rel_path, expected_names in expected_by_file.items():
        _, _, tree = _parse_module(rel_path)
        found_dns: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                if _call_attr_chain(dec.func) != "triton.jit":
                    continue
                for kw in dec.keywords:
                    if kw.arg == "do_not_specialize":
                        vals = ast.literal_eval(kw.value)
                        found_dns.update(str(v) for v in vals)
        missing = expected_names - found_dns
        assert not missing, f"{rel_path}: missing triton.jit do_not_specialize entries: {sorted(missing)}"


def test_precompile_kernels_qwen38_signatures_bind_and_cover_new_aot() -> None:
    """tools/precompile_kernels.py Qwen3.8 compile calls must bind cleanly against real signatures."""
    from invariant_kernel.kernels.common.dist_p2p import _get_sm100_p2p_allreduce_runner
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
        _compile_qsa_cute_decode,
        _compile_qsa_cute_decode_warp_mma,
        _compile_qsa_cute_merge,
    )

    _, _, tree = _parse_module("tools/precompile_kernels.py")

    # 1. _precompile_qwen38_qsa: validate decode_configs, merge_configs, warp_mma calls.
    qsa_fn = _find_function(tree, "_precompile_qwen38_qsa")
    const_tables: dict[str, object] = {}
    for stmt in qsa_fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                const_tables[stmt.targets[0].id] = ast.literal_eval(stmt.value)
            except (ValueError, SyntaxError):
                pass

    decode_configs = const_tables.get("decode_configs")
    assert isinstance(decode_configs, tuple) and len(decode_configs) >= 8
    dec_sig = inspect.signature(_compile_qsa_cute_decode)
    for cfg in decode_configs:
        assert isinstance(cfg, tuple)
        bound = dec_sig.bind(*cfg)
        cs = bound.arguments["cluster_size"]
        assert type(cs) is int and cs in (1, 2, 4, 8), (
            f"Invalid cluster_size={cs!r} (must be int in (1,2,4,8), never bool)"
        )
    assert any(cfg[-1] is True for cfg in decode_configs), (
        "_precompile_qwen38_qsa must warm fused_gate=True decode variants"
    )

    merge_configs = const_tables.get("merge_configs")
    assert isinstance(merge_configs, tuple) and len(merge_configs) >= 2
    merge_sig = inspect.signature(_compile_qsa_cute_merge)
    for fused_gate, write_ungated in merge_configs:
        merge_sig.bind(6, False, fused_gate, write_ungated)

    warp_mma_sig = inspect.signature(_compile_qsa_cute_decode_warp_mma)
    for fused_gate in (False, True):
        warp_mma_sig.bind(True, fused_gate)

    # Also ensure no direct _compile_qsa_cute_decode(bool) call remains anywhere in _precompile_qwen38_qsa.
    for node in ast.walk(qsa_fn):
        if isinstance(node, ast.Call) and _call_attr_chain(node.func) == "_compile_qsa_cute_decode":
            assert node.args, "_compile_qsa_cute_decode called with no args"
            if isinstance(node.args[0], ast.Constant):
                assert type(node.args[0].value) is int, (
                    f"_compile_qsa_cute_decode received non-int literal {node.args[0].value!r} as cluster_size"
                )
    assert any(_is_attr_call(n, "_compile_qsa_cute_merge") for n in ast.walk(qsa_fn))
    assert any(_is_attr_call(n, "_compile_qsa_cute_decode_warp_mma") for n in ast.walk(qsa_fn))

    # 2. _precompile_qwen38_linear: covers QWEN38_VLLM_EXTRA_SM100_DISPATCH and P2P AllReduce warmup.
    lin_fn = _find_function(tree, "_precompile_qwen38_linear")
    names_in_lin = {n.id for n in ast.walk(lin_fn) if isinstance(n, ast.Name)}
    assert "QWEN38_VLLM_EXTRA_SM100_DISPATCH" in names_in_lin
    assert "_get_sm100_p2p_allreduce_runner" in names_in_lin
    ar_sig = inspect.signature(_get_sm100_p2p_allreduce_runner)
    for rank in range(4):
        ar_sig.bind(4, rank)


# ---------------------------------------------------------------------------
# 5. Shared rms_norm_cute_bwd.py PDL wait & contiguity guards
# ---------------------------------------------------------------------------


def test_rms_norm_cute_bwd_pdl_wait_before_global_loads_and_contiguity() -> None:
    """Both CuTe kernels in rms_norm_cute_bwd.py must call griddepcontrol_wait() before global reads."""
    _, _, tree = _parse_module("src/invariant_kernel/kernels/common/rms_norm_cute_bwd.py")
    builder_fn = _find_function(tree, "_build_cute_bwd_class")

    cute_kernels = [
        node
        for node in ast.walk(builder_fn)
        if isinstance(node, ast.FunctionDef)
        and any(_call_attr_chain(d) == "cute.kernel" for d in node.decorator_list)
    ]
    assert len(cute_kernels) >= 2, "Expected Stage-1 and Stage-2 @cute.kernel methods"

    stage1_checked = 0
    stage2_checked = 0
    for kfn in cute_kernels:
        wait_lines = [
            n.lineno for n in ast.walk(kfn) if _is_attr_call(n, "griddepcontrol_wait")
        ]
        assert wait_lines, f"{kfn.name} in rms_norm_cute_bwd.py missing griddepcontrol_wait()"
        first_wait = min(wait_lines)

        gmem_load_lines = [
            n.lineno
            for n in ast.walk(kfn)
            if isinstance(n, ast.Call)
            and _call_attr_chain(n.func)
            in ("_ld_global_v4_f32", "_ld_global_v4_u32", "_cp_async_cg_256")
        ]
        if gmem_load_lines:
            stage1_checked += 1
            assert first_wait < min(gmem_load_lines), (
                f"Stage-1 {kfn.name}: griddepcontrol_wait() (L{first_wait}) must precede "
                f"first global load (L{min(gmem_load_lines)})"
            )
        else:
            partial_read_lines = [
                n.lineno
                for n in ast.walk(kfn)
                if isinstance(n, ast.Subscript)
                and isinstance(n.value, ast.Name)
                and n.value.id == "mPartial"
            ]
            assert partial_read_lines, f"Stage-2 {kfn.name}: expected mPartial reads"
            stage2_checked += 1
            assert first_wait < min(partial_read_lines), (
                f"Stage-2 {kfn.name}: griddepcontrol_wait() (L{first_wait}) must precede "
                f"first mPartial read (L{min(partial_read_lines)})"
            )
    assert stage1_checked >= 1 and stage2_checked >= 1

    # CPU functional check of is_sm100_cute_rms_norm_bwd_eligible contiguity guards.
    from invariant_kernel.kernels.common.rms_norm_cute_bwd import (
        is_sm100_cute_rms_norm_bwd_eligible,
    )

    x = torch.empty((4, 2048), dtype=torch.bfloat16)
    g = torch.empty((4, 2048), dtype=torch.bfloat16)
    w = torch.empty((2048,), dtype=torch.bfloat16)
    dx = torch.empty((4, 2048), dtype=torch.bfloat16)
    dw = torch.empty((2048,), dtype=torch.float32)
    assert (x.data_ptr() & 15) == 0 and (g.data_ptr() & 15) == 0

    assert is_sm100_cute_rms_norm_bwd_eligible(
        2048, x, g, w, dx, dw, x_heads=0, g_heads=0, x_rs=2048, g_rs=2048
    )
    dx_nc = torch.empty((4, 4096), dtype=torch.bfloat16)[:, :2048]
    w_nc = torch.empty((4096,), dtype=torch.bfloat16)[::2]
    dw_nc = torch.empty((4096,), dtype=torch.float32)[::2]
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2048, x, g, w, dx_nc, dw, x_heads=0, g_heads=0, x_rs=2048, g_rs=2048
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2048, x, g, w_nc, dx, dw, x_heads=0, g_heads=0, x_rs=2048, g_rs=2048
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2048, x, g, w, dx, dw_nc, x_heads=0, g_heads=0, x_rs=2048, g_rs=2048
    )


# ---------------------------------------------------------------------------
# 6. Score Centering CPU hot-path & RewardLoopWorker RPC strip guards
# ---------------------------------------------------------------------------


def test_score_centering_cpu_hotpath_and_rpc_strip_guards() -> None:
    """Score Centering keeps _CompactTopKLogprobs, detokenize_sample_logprobs=False, topk_log_probs wiring, and RPC stripping."""
    _, _, tree = _parse_module("src/invariant_kernel/integrations/verl/score_centering.py")

    lp_patch = _find_function(tree, "_patch_vllm_logprobs_processor")
    assert any(_is_attr_call(n, "_CompactTopKLogprobs") for n in ast.walk(lp_patch))
    assert any(_is_attr_call(n, "append_from_logprobs_lists") for n in ast.walk(lp_patch))
    detok_lp_assigns = [
        node
        for node in ast.walk(lp_patch)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "detokenize_sample_logprobs"
            for t in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    ]
    assert detok_lp_assigns, (
        "Expected proc.detokenize_sample_logprobs = False for FlatLogprobs in _patch_vllm_logprobs_processor"
    )

    srv_patch = _find_function(tree, "_patch_vllm_server_topk_capture")
    topk_subscripts = [
        node
        for node in ast.walk(srv_patch)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript)
            and isinstance(t.slice, ast.Constant)
            and t.slice.value == "topk_log_probs"
            for t in node.targets
        )
    ]
    assert topk_subscripts, "Expected sp['topk_log_probs'] = topk in _patch_vllm_server_topk_capture"
    srv_pop_keys = {
        n.args[0].value
        for n in ast.walk(srv_patch)
        if _is_attr_call(n, "pop") and n.args and isinstance(n.args[0], ast.Constant)
    }
    assert {"response_topk_ids", "response_topk_log_probs"}.issubset(srv_pop_keys), (
        "_patch_vllm_server_topk_capture must pop response_topk_* to avoid AgentLoopOutput double-padding"
    )

    # Confirm upstream VeRL vLLMHttpServer.generate skips detokenize when no string stop/bad_words are set.
    try:
        import inspect
        from verl.workers.rollout.vllm_rollout import vllm_async_server

        gen_src = inspect.getsource(vllm_async_server.vLLMHttpServer.generate)
    except Exception:
        gen_src = ""
    if gen_src:
        assert '"detokenize", False' in gen_src or "'detokenize', False" in gen_src, (
            "Upstream vLLMHttpServer.generate no longer defaults detokenize=False; re-guard in score_centering.py"
        )

    rpc_patch = _find_function(tree, "_patch_agent_loop_compute_score")
    pop_keys = {
        n.args[0].value
        for n in ast.walk(rpc_patch)
        if _is_attr_call(n, "pop") and n.args and isinstance(n.args[0], ast.Constant)
    }
    assert {"rollout_topk_ids", "rollout_topk_log_probs"}.issubset(pop_keys), (
        "_patch_agent_loop_compute_score must strip rollout_topk_* before RewardLoopWorker RPC"
    )
    has_try_finally = any(isinstance(n, ast.Try) and bool(n.finalbody) for n in ast.walk(rpc_patch))
    assert has_try_finally, "_patch_agent_loop_compute_score must restore rollout_topk_* in finally"

    # CPU functional check of _CompactTopKLogprobs vectorized accumulation.
    from invariant_kernel.integrations.verl.score_centering import _CompactTopKLogprobs

    buf = _CompactTopKLogprobs(topk=4, initial_capacity=2)
    tok_ids = np.array(
        [[99, 10, 20, 30, 40], [10, 10, 20, 30, 40], [50, 5, 6, 7, 8]],
        dtype=np.int32,
    )
    lps = np.array(
        [
            [-3.5, -0.5, -1.0, -1.5, -2.0],
            [-0.2, -0.2, -1.1, -1.8, -2.5],
            [-4.0, -0.1, -0.9, -1.2, -2.2],
        ],
        dtype=np.float32,
    )
    ranks = np.array([12, 1, 25], dtype=np.int32)
    delta_sum = buf.append_from_logprobs_lists((tok_ids, lps, ranks))
    assert len(buf) == 3
    assert np.isclose(delta_sum, float(lps[:, 0].sum()))
    out_ids, out_lps = buf.to_topk_arrays()
    assert out_ids.dtype == np.int32 and out_lps.dtype == np.float32
    assert np.array_equal(out_ids, tok_ids[:, 1:])
    assert np.array_equal(out_lps, lps[:, 1:])


# ---------------------------------------------------------------------------
# 7. Qwen3.5 FP8 W8A8 precompile, 320K grid axis, device-guard, & adapter parity
# ---------------------------------------------------------------------------


def test_qwen35_fp8_precompile_sort_modes_and_hygiene_guards() -> None:
    """_precompile_qwen35_fp8 covers (False, True) x (0, 1, 2), Triton grids put rows on X, and forwards guard CUDA device."""
    _, _, pre_tree = _parse_module("tools/precompile_kernels.py")
    fn = _find_function(pre_tree, "_precompile_qwen35_fp8")

    # 1. Verify _precompile_qwen35_fp8 iterates use_prequant in (False, True) and sort_mode in (0, 1, 2).
    prequant_vals: set[bool] = set()
    sort_mode_vals: set[int] = set()
    has_prep_call = False
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.target.id == "use_prequant" and isinstance(node.iter, (ast.Tuple, ast.List)):
                prequant_vals.update(
                    elt.value for elt in node.iter.elts if isinstance(elt, ast.Constant)
                )
            elif node.target.id == "sort_mode" and isinstance(node.iter, (ast.Tuple, ast.List)):
                sort_mode_vals.update(
                    elt.value for elt in node.iter.elts if isinstance(elt, ast.Constant)
                )
        if _is_attr_call(node, "_get_prep_a1_runner"):
            has_prep_call = True
    assert has_prep_call, "_precompile_qwen35_fp8 must invoke _get_prep_a1_runner"
    assert prequant_vals == {False, True}, f"unexpected use_prequant set: {prequant_vals}"
    assert sort_mode_vals == {0, 1, 2}, f"expected sort_mode in (0, 1, 2), got {sort_mode_vals}"

    # 2. Verify FP8 Triton activation-quant kernels place dynamic row/token dim on gridDim.x (never gridDim.y).
    grid_checked = 0
    for rel_path, kernel_names in (
        (
            "src/invariant_kernel/kernels/common/fp8/quant.py",
            ("_fp8_quant_act_1x128_kernel", "_fp8_quant_act_1x128_packed_ue8m0_kernel"),
        ),
        (
            "src/invariant_kernel/kernels/common/fp8/shared_expert.py",
            ("_fp8_shared_silu_mul_quant_packed_ue8m0_kernel",),
        ),
    ):
        _, _, ktree = _parse_module(rel_path)
        for node in ast.walk(ktree):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in kernel_names
            ):
                grid_checked += 1
                assert isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2
                grid_x = ast.unparse(node.slice.elts[0])
                grid_y = ast.unparse(node.slice.elts[1])
                assert "m" in grid_x and "m" not in grid_y, (
                    f"{rel_path}:{node.lineno}: dynamic token count `m` must be on gridDim.x, "
                    f"got grid=({grid_x}, {grid_y})"
                )
    assert grid_checked == 4, f"expected 4 FP8 Triton activation-quant launches, checked {grid_checked}"

    # 3. Verify zero bare torch.cuda.set_device(...) calls outside autograd.Function.backward in FP8 kernels.
    for rel_path in (
        "src/invariant_kernel/kernels/common/fp8/quant.py",
        "src/invariant_kernel/kernels/common/fp8/linear.py",
        "src/invariant_kernel/kernels/common/fp8/moe.py",
        "src/invariant_kernel/kernels/common/fp8/shared_expert.py",
        "src/invariant_kernel/kernels/qwen35/moe_fp8.py",
    ):
        _, _, ftree = _parse_module(rel_path)
        allowed_set_device_lines: set[int] = set()
        for cls in ast.walk(ftree):
            if isinstance(cls, ast.ClassDef):
                for item in cls.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "backward":
                        for sub in ast.walk(item):
                            if _is_attr_call(sub, "set_device"):
                                allowed_set_device_lines.add(sub.lineno)
        for node in ast.walk(ftree):
            if _is_attr_call(node, "set_device") and node.lineno not in allowed_set_device_lines:
                raise AssertionError(
                    f"{rel_path}:{node.lineno}: bare torch.cuda.set_device(...) outside "
                    "autograd.Function.backward leaks device state; use `with torch.cuda.device(...)`"
                )

    # 4. Verify FP8 benchmark adapters resolve provider_modules for every declared provider & default UE8M0-only.
    from tools.kernel_benchmark import fp8_linear, fp8_moe

    for provider in (*fp8_moe.FP8_MOE_PROVIDERS, *fp8_moe.FP8_MOE_ALL_PROVIDERS):
        mods = fp8_moe.provider_modules(provider, {"instance": "routed", "mode": "F_inference"})
        assert isinstance(mods, tuple) and len(mods) > 0, (provider, mods)
    assert "FP8_MOE_OSS_VLLM_FP8" in fp8_moe.__all__
    for provider in (*fp8_linear.FP8_LINEAR_PROVIDERS, *fp8_linear.FP8_LINEAR_ALL_PROVIDERS):
        mods = fp8_linear.provider_modules(provider, {"mode": "F_inference"})
        assert isinstance(mods, tuple) and len(mods) > 0, (provider, mods)
    assert {c["use_ue8m0"] for c in fp8_moe.build_cases(m_values=(16,))} == {True}
    assert {c["use_ue8m0"] for c in fp8_linear.build_cases(m_values=(16,))} == {True}
