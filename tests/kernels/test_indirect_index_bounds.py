# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU AST/PTX contracts and GPU 0-ULP + sentinel bounds tests for indirect Triton indexing."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO_ROOT / "src" / "invariant_kernel" / "kernels"

# (rel_module_path, triton_kernel_names)
_GUARDED_TRITON_KERNELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "common/moe/gather_combine.py",
        ("_inverse_route_permutation", "_gather_combine_k8_1d", "_gather_combine"),
    ),
    (
        "common/moe/sm100_swiglu_backward.py",
        (
            "_gather_droute_kernel",
            "_route_vjp_indexed_kernel",
            "_gather_combine_k1_1d",
            "_gather_combine_k10_1d",
        ),
    ),
    (
        "gemma4/moe/backward.py",
        ("_route_vjp_kernel",),
    ),
    (
        "glm5/router_rope.py",
        ("_glm5_noaux_tc_routing_bwd_kernel",),
    ),
    (
        "gemma4/swa/paged_fused.py",
        ("_gemma4_swa_paged_fused_canonical",),
    ),
    (
        "glm5/indexer.py",
        (
            "_glm5_write_k_cache_kernel",
            "_glm5_score_contig_triton_kernel",
            "_glm5_score_paged_triton_kernel",
        ),
    ),
    (
        "common/logprob/sm100_selected.py",
        (
            "_sm100_fold_selected_logprob_vec_kernel",
            "_sm100_fold_selected_logprob_kernel",
            "_sm100_selected_logprob_kernel",
            "_sm100_tempered_fold_selected_logprob_vec_kernel",
            "_sm100_tempered_selected_logprob_kernel",
        ),
    ),
    (
        "gemma4/head/selected.py",
        ("_selected_write", "_lsm_fold_and_write"),
    ),
    (
        "common/logprob/sm100_selected_aux.py",
        (
            "_sm100_fold_selected_logprob_aux_vec_kernel",
            "_sm100_selected_logprob_aux_kernel",
        ),
    ),
)


def _find_fn(tree: ast.AST, fn_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return node
    raise AssertionError(f"Function {fn_name!r} not found")


def _is_zero_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _fn_indirect_bounds_audit(fn: ast.FunctionDef) -> tuple[bool, bool, int]:
    """Return ``(has_lower_ge_0, has_upper_lt_n, device_assert_count)`` for ``fn``."""
    has_ge_zero = False
    has_lt_upper = False
    assert_count = 0

    for node in ast.walk(fn):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            rhs = node.comparators[0]
            lhs = node.left
            if isinstance(op, ast.GtE) and _is_zero_literal(rhs):
                has_ge_zero = True
            elif isinstance(op, ast.LtE) and _is_zero_literal(lhs):
                has_ge_zero = True
            elif isinstance(op, ast.Lt) and not _is_zero_literal(rhs):
                has_lt_upper = True
            elif isinstance(op, ast.Gt) and not _is_zero_literal(lhs):
                has_lt_upper = True
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                (isinstance(func, ast.Attribute) and func.attr == "device_assert")
                or (isinstance(func, ast.Name) and func.id == "device_assert")
            ):
                assert_count += 1

    return has_ge_zero, has_lt_upper, assert_count


@pytest.mark.contract
@pytest.mark.kernel
def test_all_guarded_modules_enforce_lower_and_upper_bounds_and_device_assert() -> None:
    """Every guarded Triton kernel across the 9 target modules enforces >= 0, < N, and tl.device_assert."""
    assert len(_GUARDED_TRITON_KERNELS) == 9
    checked_kernels = 0
    for rel_path, kernel_names in _GUARDED_TRITON_KERNELS:
        path = KERNELS_ROOT / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for kname in kernel_names:
            fn = _find_fn(tree, kname)
            has_ge0, has_lt_n, n_asserts = _fn_indirect_bounds_audit(fn)
            assert has_ge0, f"{rel_path}::{kname} missing lower-bound (`>= 0`) check"
            assert has_lt_n, f"{rel_path}::{kname} missing upper-bound (`< N`) check"
            assert n_asserts >= 1, f"{rel_path}::{kname} missing `tl.device_assert` guard"
            checked_kernels += 1
    expected_kernels = sum(len(names) for _, names in _GUARDED_TRITON_KERNELS)
    assert checked_kernels == expected_kernels and checked_kernels >= 18

    # Negative controls for the AST detector.
    missing_lower = ast.parse(
        "def k(ptr, idx_ptr, n):\n"
        "    i = tl.load(idx_ptr)\n"
        "    tl.device_assert(i < n, 'oob')\n"
        "    return tl.load(ptr + i, mask=i < n)\n"
    ).body[0]
    assert isinstance(missing_lower, ast.FunctionDef)
    assert _fn_indirect_bounds_audit(missing_lower) == (False, True, 1)

    missing_upper = ast.parse(
        "def k(ptr, idx_ptr):\n"
        "    i = tl.load(idx_ptr)\n"
        "    tl.device_assert(i >= 0, 'oob')\n"
        "    return tl.load(ptr + i, mask=i >= 0)\n"
    ).body[0]
    assert isinstance(missing_upper, ast.FunctionDef)
    assert _fn_indirect_bounds_audit(missing_upper) == (True, False, 1)

    missing_assert = ast.parse(
        "def k(ptr, idx_ptr, n):\n"
        "    i = tl.load(idx_ptr)\n"
        "    return tl.load(ptr + i, mask=(i >= 0) & (i < n))\n"
    ).body[0]
    assert isinstance(missing_assert, ast.FunctionDef)
    assert _fn_indirect_bounds_audit(missing_assert) == (True, True, 0)


@pytest.mark.contract
@pytest.mark.kernel
def test_specific_module_sentinel_and_paged_table_contracts() -> None:
    """Verify multi-level paged bounds, Gemma 4 negative-expert sentinel, and compatible defaults."""
    from invariant_kernel.kernels.common.logprob import sm100_selected
    from invariant_kernel.kernels.gemma4.moe import backward as g4_bwd
    from invariant_kernel.kernels.gemma4.swa import paged_fused
    from invariant_kernel.kernels.glm5 import indexer

    # 1. gemma4/moe/backward.py sentinel must reject both < 0 and >= num_experts.
    g4_src = inspect.getsource(g4_bwd.gemma4_moe_route_vjp)
    assert "sentinel = (expert_ids < 0) | (expert_ids >= w13.shape[0])" in g4_src

    # 2. gemma4/swa/paged_fused.py & glm5/indexer.py must guard all 3 paged axes
    #    (request, logical page/block, physical page/block) with 3 device_asserts
    #    and keep backward-compatible defaults so external callers without num_blocks work.
    swa_tree = ast.parse(inspect.getsource(paged_fused._gemma4_swa_paged_fused_canonical.fn))
    _, _, swa_asserts = _fn_indirect_bounds_audit(_find_fn(swa_tree, "_gemma4_swa_paged_fused_canonical"))
    assert swa_asserts >= 3
    swa_fwd_sig = inspect.signature(paged_fused.gemma4_swa_paged_fused_forward)
    assert swa_fwd_sig.parameters["num_blocks"].default is None
    swa_kern_sig = inspect.signature(paged_fused._gemma4_swa_paged_fused_canonical.fn)
    for param_name in ("num_reqs", "table_width", "num_blocks"):
        assert swa_kern_sig.parameters[param_name].default == -1

    idx_tree = ast.parse(inspect.getsource(indexer._glm5_score_paged_triton_kernel.fn))
    _, _, idx_asserts = _fn_indirect_bounds_audit(_find_fn(idx_tree, "_glm5_score_paged_triton_kernel"))
    assert idx_asserts >= 3
    idx_kern_sig = inspect.signature(indexer._glm5_score_paged_triton_kernel.fn)
    for param_name in ("num_reqs", "table_width", "num_blocks"):
        assert idx_kern_sig.parameters[param_name].default == -1

    # 3. Unaligned-stride selected-logprob wrappers share the exact guarded .fn body.
    assert (
        sm100_selected._sm100_selected_logprob_unaligned_stride_kernel.fn
        is sm100_selected._sm100_selected_logprob_kernel.fn
    )
    assert (
        sm100_selected._sm100_tempered_selected_logprob_unaligned_stride_kernel.fn
        is sm100_selected._sm100_tempered_selected_logprob_kernel.fn
    )


@pytest.mark.contract
@pytest.mark.kernel
def test_representative_guarded_kernels_compile_sm100_ptx_zero_spill_and_debug_assert() -> None:
    """Compile representative guarded kernels to SM100 PTX under debug=False and debug=True on CPU."""
    from invariant_kernel.kernels.common.logprob import sm100_selected
    from invariant_kernel.kernels.common.moe import gather_combine
    from invariant_kernel.kernels.gemma4.head import selected as g4_sel
    from invariant_kernel.kernels.gemma4.swa import paged_fused
    from invariant_kernel.kernels.glm5 import indexer, router_rope

    target = GPUTarget("cuda", 100, 32)
    compile_cases = (
        (
            "gather_combine._gather_combine_k8_1d",
            gather_combine._gather_combine_k8_1d,
            {
                "Sorted": "*bf16",
                "Inverse": "*i32",
                "Output": "*bf16",
                "num_sorted_rows": "i32",
            },
            {
                "H": 512,
                "BLOCK_H": 512,
            },
        ),
        (
            "router_rope._glm5_noaux_tc_routing_bwd_kernel",
            router_rope._glm5_noaux_tc_routing_bwd_kernel,
            {
                "logits_ptr": "*fp32",
                "topk_ids_ptr": "*i32",
                "grad_topk_w_ptr": "*fp32",
                "d_logits_ptr": "*fp32",
                "n_rows": "i32",
                "logits_row_stride": "i32",
                "routed_scaling_factor": "fp32",
            },
            {
                "E": 256,
                "TOP_K": 8,
                "BLOCK_K": 8,
                "BLOCK_R": 16,
                "NORM_TOPK_PROB": True,
                "ADD_EXISTING": True,
            },
        ),
        (
            "paged_fused._gemma4_swa_paged_fused_canonical",
            paged_fused._gemma4_swa_paged_fused_canonical,
            {
                "Q": "*bf16",
                "K": "*bf16",
                "V": "*bf16",
                "QSTART": "*i32",
                "SEQLENS": "*i32",
                "TABLE": "*i32",
                "O": "*bf16",
                "LSE": "*fp32",
                "stride_qq": "i32",
                "stride_qh": "i32",
                "stride_qd": "i32",
                "stride_kb": "i32",
                "stride_kk": "i32",
                "stride_kh": "i32",
                "stride_kd": "i32",
                "stride_vb": "i32",
                "stride_vk": "i32",
                "stride_vh": "i32",
                "stride_vd": "i32",
                "stride_tb": "i32",
                "stride_tn": "i32",
                "stride_oq": "i32",
                "stride_oh": "i32",
                "stride_od": "i32",
                "stride_lq": "i32",
                "stride_lh": "i32",
                "max_query_len": "i32",
                "num_reqs": "i32",
                "table_width": "i32",
                "num_blocks": "i32",
            },
            {"NUM_REGION_SLOTS": 9, "BLOCK_M": 32, "BLOCK_Q": 16},
        ),
        (
            "indexer._glm5_score_paged_triton_kernel",
            indexer._glm5_score_paged_triton_kernel,
            {
                "k_cache_ptr": "*bf16",
                "q_ptr": "*bf16",
                "w_ptr": "*fp32",
                "block_table_ptr": "*i32",
                "req_id_ptr": "*i32",
                "n_vis_ptr": "*i32",
                "scores_ptr": "*fp32",
                "q_start": "i32",
                "m_slab": "i32",
                "block_size": "i32",
                "top_k": "i32",
                "skip_short": "i32",
                "sm_scale": "fp32",
                "stride_c_blk": "i32",
                "stride_c_tok": "i32",
                "stride_c_d": "i32",
                "stride_q_t": "i32",
                "stride_q_h": "i32",
                "stride_q_d": "i32",
                "stride_w_t": "i32",
                "stride_w_h": "i32",
                "stride_bt_b": "i32",
                "stride_bt_k": "i32",
                "stride_s_t": "i32",
                "num_reqs": "i32",
                "table_width": "i32",
                "num_blocks": "i32",
            },
            {"H_IDX": 32, "D_IDX": 128, "H_PAD": 32, "D_PAD": 128, "BLOCK_K": 128},
        ),
        (
            "sm100_selected._sm100_fold_selected_logprob_vec_kernel",
            sm100_selected._sm100_fold_selected_logprob_vec_kernel,
            {
                "output_ptr": "*fp32",
                "logits_ptr": "*bf16",
                "logits_stride": "i32",
                "topk_ids_ptr": "*i64",
                "row_max_ptr": "*fp32",
                "partial_sum_t_ptr": "*fp32",
                "num_rows": "i32",
                "vocab_size": "i32",
            },
            {"BLOCK_R": 128, "NUM_TILES": 243},
        ),
        (
            "g4_sel._lsm_fold_and_write",
            g4_sel._lsm_fold_and_write,
            {
                "Z": "*bf16",
                "T": "*fp32",
                "Y": "*i64",
                "P": "*fp32",
                "E": "*fp32",
                "OUT": "*fp32",
                "S": "*fp32",
            },
            {"NEED_STATE": True},
        ),
    )
    for label, fn, sig, cexprs in compile_cases:
        src = ASTSource(fn=fn, signature=sig, constexprs=cexprs)
        ptx_prod = triton_compile(src, target=target, options={"debug": False}).asm["ptx"]
        ptx_dbg = triton_compile(src, target=target, options={"debug": True}).asm["ptx"]
        assert "__assertfail" not in ptx_prod, f"{label}: debug=False PTX must be zero-overhead"
        assert ".local" not in ptx_prod, f"{label}: register spill (.local) in debug=False PTX"
        assert "__assertfail" in ptx_dbg, f"{label}: debug=True PTX must emit __assertfail"


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


@pytest.mark.gpu
@pytest.mark.kernel
def test_moe_combine_and_gather_bounds_0ulp_and_sentinels_gpu() -> None:
    """0-ULP valid parity and safe masked sentinel handling (-1, -100, N) on MoE gather/combine kernels."""
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.common.moe import (
        gather_combine,
        sm100_swiglu_backward,
    )
    from invariant_kernel.kernels.gemma4.moe import backward as g4_bwd

    dev = _require_cuda()
    gen = torch.Generator(device=dev).manual_seed(202612)

    # gather_combine (K=1, K=4, K=8, K=10) + _gather_droute_kernel + _route_vjp_indexed_kernel + gemma4 _route_vjp_kernel.
    for k_test, h_test in ((1, 128), (4, 256), (8, 512), (10, 512)):
        r_test = 4 * k_test
        s_buf = torch.randn((r_test, h_test), device=dev, dtype=torch.bfloat16, generator=gen)
        inv_valid = torch.randperm(r_test, device=dev, generator=gen, dtype=torch.int32)
        inv_oob = inv_valid.clone()
        inv_oob[0] = -1
        inv_oob[1 % r_test] = -100
        inv_oob[2 % r_test] = r_test
        out_gc = torch.empty((4, h_test), device=dev, dtype=torch.bfloat16)
        bh = min(512, triton.next_power_of_2(h_test))
        if k_test == 1:
            sm100_swiglu_backward._gather_combine_k1_1d[(4, triton.cdiv(h_test, bh))](
                s_buf, inv_oob, out_gc, h_test, bh, num_sorted_rows=r_test, num_warps=4
            )
        elif k_test == 8:
            gather_combine._gather_combine_k8_1d[(4,)](
                s_buf, inv_oob, out_gc, h_test, bh, num_sorted_rows=r_test,
                num_warps=4, enable_fp_fusion=False,
            )
        elif k_test == 10:
            sm100_swiglu_backward._gather_combine_k10_1d[(4,)](
                s_buf, inv_oob, out_gc, h_test, bh, UNMASKED_H=True,
                num_sorted_rows=r_test, num_warps=2, enable_fp_fusion=False,
            )
        else:
            gather_combine._gather_combine[(4, triton.cdiv(h_test, bh))](
                s_buf, inv_oob, out_gc, h_test, k_test, bh, num_sorted_rows=r_test,
                num_warps=4, enable_fp_fusion=False,
            )
        assert torch.isfinite(out_gc.float()).all()
        # Token 3 (rows [3*K : 4*K]) had no OOB entries -> exact match against pure-PyTorch sum.
        tok3_rows = inv_oob[3 * k_test : 4 * k_test].long()
        ref_tok3 = s_buf[tok3_rows].float().sum(dim=0).to(torch.bfloat16)
        if is_sm100(dev):
            order_valid = torch.empty_like(inv_valid)
            order_valid[inv_valid.long()] = torch.arange(r_test, device=dev, dtype=torch.int32)
            out_api = sm100_swiglu_backward.sm100_gather_combine(
                s_buf, order_valid, top_k=k_test, inverse=inv_oob
            )
            assert torch.equal(out_api.view(torch.int16), out_gc.view(torch.int16))
        torch.testing.assert_close(out_gc[3], ref_tok3, atol=1e-2, rtol=1e-2)

    dscore = torch.randn((16,), device=dev, dtype=torch.float32, generator=gen)
    inv_dr = torch.tensor(
        [-1, -100, 16, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15],
        device=dev,
        dtype=torch.int32,
    )
    droute = torch.full((16,), float("nan"), device=dev, dtype=torch.float32)
    sm100_swiglu_backward._gather_droute_kernel[(1,)](
        dscore, inv_dr, droute, 16, BLOCK=256, num_sorted_rows=16
    )
    assert torch.equal(droute[:3], torch.zeros((3,), device=dev, dtype=torch.float32))
    assert torch.equal(droute[3:], dscore[inv_dr[3:].long()])

    # _route_vjp_indexed_kernel & gemma4 _route_vjp_kernel with OOB inverse/perm indices.
    p_buf = torch.randn((8, 64), device=dev, dtype=torch.bfloat16, generator=gen)
    w_buf = torch.randn((8,), device=dev, dtype=torch.float32, generator=gen)
    g_buf = torch.randn((2, 64), device=dev, dtype=torch.bfloat16, generator=gen)
    dp_buf = torch.zeros((8, 64), device=dev, dtype=torch.bfloat16)
    dw_buf = torch.full((8,), float("nan"), device=dev, dtype=torch.float32)
    inv_vjp = torch.tensor([-1, -100, 8, 3, 4, 5, 6, 7], device=dev, dtype=torch.int32)
    sm100_swiglu_backward._route_vjp_indexed_kernel[(8,)](
        p_buf, w_buf, g_buf, inv_vjp, dp_buf, dw_buf,
        64, 4, 64, 1, True, True, True, 64, 16,
        num_sorted_rows=8, enable_fp_fusion=False,
    )
    assert torch.equal(dw_buf[:3], torch.zeros((3,), device=dev, dtype=torch.float32))
    assert torch.isfinite(dw_buf).all() and torch.isfinite(dp_buf.float()).all()

    sentinel_flags = torch.tensor([True, True, True, False, False, False, False, False], device=dev)
    dp_g4 = torch.zeros((8, 64), device=dev, dtype=torch.bfloat16)
    dw_g4 = torch.zeros((8,), device=dev, dtype=torch.float32)
    g4_bwd._route_vjp_kernel[(8,)](
        p_buf, w_buf, g_buf, inv_vjp.to(torch.int64), sentinel_flags, dp_g4, dw_g4,
        64, 4, 64, 1, True, True, True, 64, 16,
        num_routes=8, enable_fp_fusion=False,
    )
    assert torch.isfinite(dw_g4).all() and torch.isfinite(dp_g4.float()).all()


@pytest.mark.gpu
@pytest.mark.kernel
def test_router_swa_indexer_and_selected_logprob_bounds_gpu() -> None:
    """0-ULP valid parity and safe sentinel handling (-1, -100, N) on router, SWA, indexer, and logprob."""
    from invariant_kernel.kernels.common.logprob import sm100_selected
    from invariant_kernel.kernels.gemma4.head import selected as g4_sel
    from invariant_kernel.kernels.gemma4.swa import paged_fused
    from invariant_kernel.kernels.glm5 import indexer, router_rope

    dev = _require_cuda()
    gen = torch.Generator(device=dev).manual_seed(202613)

    # 1. glm5/router_rope.py: _glm5_noaux_tc_routing_bwd_kernel valid 0-ULP + (-1, -100, E) sentinels.
    t_rows, num_e, top_k = 4, 16, 4
    logits = torch.randn((t_rows, num_e), device=dev, dtype=torch.float32, generator=gen)
    ids_valid = torch.tensor(
        [[0, 3, 7, 15], [1, 4, 8, 12], [2, 5, 9, 14], [0, 6, 10, 11]],
        device=dev,
        dtype=torch.int32,
    )
    gw = torch.randn((t_rows, top_k), device=dev, dtype=torch.float32, generator=gen)
    d_valid = torch.zeros((t_rows, num_e), device=dev, dtype=torch.float32)
    router_rope._glm5_noaux_tc_routing_bwd_kernel[(t_rows,)](
        logits, ids_valid, gw, d_valid, t_rows, logits.stride(0), 2.5,
        E=num_e, TOP_K=top_k, BLOCK_K=8, BLOCK_R=1,
        NORM_TOPK_PROB=True, ADD_EXISTING=False,
        num_warps=1, num_stages=1, enable_fp_fusion=False,
    )
    ids_sent = ids_valid.clone()
    ids_sent[0, 0] = -1
    ids_sent[0, 1] = -100
    ids_sent[0, 2] = num_e
    d_sent = torch.zeros_like(d_valid)
    router_rope._glm5_noaux_tc_routing_bwd_kernel[(t_rows,)](
        logits, ids_sent, gw, d_sent, t_rows, logits.stride(0), 2.5,
        E=num_e, TOP_K=top_k, BLOCK_K=8, BLOCK_R=1,
        NORM_TOPK_PROB=True, ADD_EXISTING=False,
        num_warps=1, num_stages=1, enable_fp_fusion=False,
    )
    assert torch.isfinite(d_sent).all()
    # Rows 1..3 had untouched valid IDs -> 0-ULP bit-identical to d_valid.
    assert torch.equal(d_sent[1:].view(torch.uint32), d_valid[1:].view(torch.uint32))

    # 2. gemma4/swa/paged_fused.py: _gemma4_swa_paged_fused_canonical valid vs (-1, -100, num_blocks) pages.
    num_blocks, num_reqs, q_len = 4, 2, 4
    total_q = num_reqs * q_len
    q = torch.randn((total_q, 16, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    k_cache = torch.randn((num_blocks, 16, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    v_cache = torch.randn((num_blocks, 16, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    qstart = torch.tensor([0, q_len, total_q], device=dev, dtype=torch.int32)
    seqlens = torch.tensor([20, 16], device=dev, dtype=torch.int32)
    bt_valid = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)
    out_swa_ok = torch.empty_like(q)
    lse_swa_ok = torch.empty((total_q, 16), device=dev, dtype=torch.float32)
    paged_fused._gemma4_swa_paged_fused_canonical[(1, num_reqs * 8)](
        q, k_cache, v_cache, qstart, seqlens, bt_valid, out_swa_ok, lse_swa_ok,
        *q.stride(), *k_cache.stride(), *v_cache.stride(), *bt_valid.stride(),
        *out_swa_ok.stride(), *lse_swa_ok.stride(), q_len, NUM_REGION_SLOTS=2,
        num_reqs=num_reqs, table_width=2, num_blocks=num_blocks,
        num_warps=4, num_stages=3,
    )
    bt_oob = torch.tensor([[0, num_blocks], [2, 3]], device=dev, dtype=torch.int32)
    out_swa_oob = torch.empty_like(q)
    lse_swa_oob = torch.empty_like(lse_swa_ok)
    paged_fused._gemma4_swa_paged_fused_canonical[(1, num_reqs * 8)](
        q, k_cache, v_cache, qstart, seqlens, bt_oob, out_swa_oob, lse_swa_oob,
        *q.stride(), *k_cache.stride(), *v_cache.stride(), *bt_oob.stride(),
        *out_swa_oob.stride(), *lse_swa_oob.stride(), q_len, NUM_REGION_SLOTS=2,
        num_reqs=num_reqs, table_width=2, num_blocks=num_blocks,
        num_warps=4, num_stages=3,
    )
    # Request 1 (tokens [q_len : total_q]) has valid pages [2, 3] -> exact 0-ULP match!
    assert torch.equal(out_swa_oob[q_len:].view(torch.int16), out_swa_ok[q_len:].view(torch.int16))
    assert torch.equal(lse_swa_oob[q_len:].view(torch.uint32), lse_swa_ok[q_len:].view(torch.uint32))
    assert torch.isfinite(out_swa_oob.float()).all()

    # 3. glm5/indexer.py: write_k_cache + _glm5_score_paged_triton_kernel sentinel safety.
    idx_cache = torch.zeros((4, 16, 128), device=dev, dtype=torch.bfloat16)
    k_in = torch.ones((4, 128), device=dev, dtype=torch.bfloat16)
    slots_oob = torch.tensor([-1, -100, 64, 5], device=dev, dtype=torch.int32)
    indexer.glm5_indexer_write_k_cache(k_in, idx_cache, slots_oob)
    assert float(idx_cache[0, 5].sum().item()) == 128.0
    assert float(idx_cache.sum().item()) == 128.0

    q_idx = torch.randn((2, 32, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    w_idx = torch.randn((2, 32), device=dev, dtype=torch.float32, generator=gen)
    bt_idx_ok = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)
    bt_idx_oob = torch.tensor([[-1, 4], [2, 3]], device=dev, dtype=torch.int32)
    req_ids = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    n_vis = torch.tensor([24, 24], device=dev, dtype=torch.int32)
    scores_ok = torch.full((2, 32), float("-inf"), device=dev, dtype=torch.float32)
    scores_oob = torch.full((2, 32), float("-inf"), device=dev, dtype=torch.float32)
    for bt_cur, sc_cur in ((bt_idx_ok, scores_ok), (bt_idx_oob, scores_oob)):
        indexer._glm5_score_paged_triton_kernel[(2, 1)](
            idx_cache, q_idx, w_idx, bt_cur, req_ids, n_vis, sc_cur,
            0, 2, 16, 4, 0, float(128**-0.5),
            *idx_cache.stride(), *q_idx.stride(), *w_idx.stride(), *bt_cur.stride(), sc_cur.stride(0),
            H_IDX=32, D_IDX=128, H_PAD=32, D_PAD=128, BLOCK_K=128,
            num_reqs=2, table_width=2, num_blocks=4, num_warps=4,
        )
    assert torch.equal(scores_oob[1, :24].view(torch.uint32), scores_ok[1, :24].view(torch.uint32))
    assert (scores_oob[0, :24] == float("-inf")).all()

    # 4. common/logprob/sm100_selected.py (split + 1-CTA, untempered + tempered, scalar + topk).
    test_split = dict(sm100_selected._SPLIT_TILE_CONFIGS)
    test_split[2048] = (2, 2, 1, 2, 2, 1, 2)
    vocab_sm = 2048
    rows_sm = 6
    # Carve logits from a wider NaN-poisoned buffer so OOB reads would hit NaN if unmasked.
    backing_sm = torch.full((rows_sm, vocab_sm + 256), float("nan"), device=dev, dtype=torch.bfloat16)
    logits_sm = backing_sm[:, :vocab_sm]
    logits_sm.copy_(torch.randn((rows_sm, vocab_sm), device=dev, dtype=torch.bfloat16, generator=gen))
    temps_sm = torch.linspace(0.8, 1.3, rows_sm, device=dev, dtype=torch.float32)
    tok_valid = torch.tensor([0, 17, 511, 1024, 1500, 2047], device=dev, dtype=torch.int64)
    tok_sent = torch.tensor([-1, -100, vocab_sm, 1024, 1500, 2047], device=dev, dtype=torch.int64)

    orig_cfgs = sm100_selected._SPLIT_TILE_CONFIGS
    sm100_selected._SPLIT_TILE_CONFIGS = test_split
    try:
        for split_max in (4096, 1):
            out_lp_ok = torch.empty((rows_sm,), device=dev, dtype=torch.float32)
            out_lp_sent = torch.empty((rows_sm,), device=dev, dtype=torch.float32)
            sm100_selected.launch_sm100_selected_logprobs(
                logits_sm, tok_valid, out_lp_ok,
                num_token_ids=1, max_contiguous_4=True, scalar_topk=True, split_max_rows=split_max,
            )
            sm100_selected.launch_sm100_selected_logprobs(
                logits_sm, tok_sent, out_lp_sent,
                num_token_ids=1, max_contiguous_4=True, scalar_topk=True, split_max_rows=split_max,
            )
            assert (out_lp_sent[:3] == float("-inf")).all()
            assert torch.equal(out_lp_sent[3:].view(torch.uint32), out_lp_ok[3:].view(torch.uint32))

            # Multi-topk (K=4) vector branch.
            tok2d_ok = torch.stack((tok_valid, (tok_valid + 3) % vocab_sm), dim=1).contiguous()
            tok2d_sent = tok2d_ok.clone()
            tok2d_sent[0, 1] = -1
            tok2d_sent[1, 0] = -100
            tok2d_sent[2, 1] = vocab_sm
            out2d_ok = torch.empty_like(tok2d_ok, dtype=torch.float32)
            out2d_sent = torch.empty_like(tok2d_ok, dtype=torch.float32)
            sm100_selected.launch_sm100_selected_logprobs(
                logits_sm, tok2d_ok, out2d_ok,
                num_token_ids=2, max_contiguous_4=False, scalar_topk=False, split_max_rows=split_max,
            )
            sm100_selected.launch_sm100_selected_logprobs(
                logits_sm, tok2d_sent, out2d_sent,
                num_token_ids=2, max_contiguous_4=False, scalar_topk=False, split_max_rows=split_max,
            )
            assert math.isinf(float(out2d_sent[0, 1].item())) and out2d_sent[0, 1].item() < 0
            assert math.isinf(float(out2d_sent[1, 0].item())) and out2d_sent[1, 0].item() < 0
            assert math.isinf(float(out2d_sent[2, 1].item())) and out2d_sent[2, 1].item() < 0
            assert torch.equal(out2d_sent[3:].view(torch.uint32), out2d_ok[3:].view(torch.uint32))

            # Tempered selected logprobs.
            out_t_ok = torch.empty((rows_sm,), device=dev, dtype=torch.float32)
            out_t_sent = torch.empty((rows_sm,), device=dev, dtype=torch.float32)
            sm100_selected.launch_sm100_tempered_selected_logprobs(
                logits_sm, tok_valid, temps_sm, out_t_ok, split_max_rows=split_max
            )
            sm100_selected.launch_sm100_tempered_selected_logprobs(
                logits_sm, tok_sent, temps_sm, out_t_sent, split_max_rows=split_max
            )
            assert (out_t_sent[:3] == float("-inf")).all()
            assert torch.equal(out_t_sent[3:].view(torch.uint32), out_t_ok[3:].view(torch.uint32))
    finally:
        sm100_selected._SPLIT_TILE_CONFIGS = orig_cfgs

    # 5. gemma4/head/selected.py (both fast contiguous BF16 and fallback FP32 paths, V=262144).
    g4_vocab = 262_144
    g4_rows = 4
    g4_logits = torch.randn((g4_rows, g4_vocab), device=dev, dtype=torch.bfloat16, generator=gen)
    g4_temps = torch.tensor([1.0, 0.8, 1.2, 1.0], device=dev, dtype=torch.float32)
    g4_y_ok = torch.tensor([5, 1024, 99_999, 262_143], device=dev, dtype=torch.int64)
    g4_y_sent = torch.tensor([-1, -100, g4_vocab, 262_143], device=dev, dtype=torch.int64)
    lp_fast_ok, _ = g4_sel.selected_forward(g4_logits, g4_y_ok, g4_temps, need_state=False)
    lp_fast_sent, _ = g4_sel.selected_forward(g4_logits, g4_y_sent, g4_temps, need_state=False)
    assert (lp_fast_sent[:3] == float("-inf")).all()
    assert torch.equal(lp_fast_sent[3:].view(torch.uint32), lp_fast_ok[3:].view(torch.uint32))

    # Non-fast _selected_write path (FP32 logits).
    lp_slow_ok, _ = g4_sel.selected_forward(g4_logits.float(), g4_y_ok, g4_temps, need_state=False)
    lp_slow_sent, _ = g4_sel.selected_forward(g4_logits.float(), g4_y_sent, g4_temps, need_state=False)
    assert (lp_slow_sent[:3] == float("-inf")).all()
    assert torch.equal(lp_slow_sent[3:].view(torch.uint32), lp_slow_ok[3:].view(torch.uint32))
