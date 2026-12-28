# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contracts guarding Triton JIT specialization stability on dynamic outer dims.

Uses Triton's real SM100 signature binder on CPU (zero GPU required) to verify that
hot MoE, indexer K-cache, FP8 shared-expert/activation quant, RMSNorm, and GDN
kernels produce identical specialization keys across ``equal_to_1`` / ``divisible_by_16``
transitions on outer dynamic row/token/block dimensions while keeping inner feature
dimensions and contiguous strides specialized for ``LDG.128`` / ``STG.128`` vectorization.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.runtime.jit import create_function_from_signature

REPO_ROOT = Path(__file__).resolve().parents[2]
_SM100_BACKEND = CUDABackend(GPUTarget("cuda", 100, 32))


class _FakeCudaPtr:
    """Minimal aligned tensor stub accepted by Triton's C++ argument binder on CPU."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        self.dtype = dtype

    def data_ptr(self) -> int:
        return 0x10000  # 64 KiB aligned (divisible by 16)


def _spec_key(kernel, *args, **kwargs):
    binder = create_function_from_signature(kernel.signature, kernel.params, _SM100_BACKEND)
    _, spec, _ = binder(*args, **kwargs)
    return tuple(spec)


def _assert_same_spec_across_cases(kernel, cases: list[tuple[tuple, dict]]) -> None:
    keys = [_spec_key(kernel, *args, **kwargs) for args, kwargs in cases]
    first = keys[0]
    for idx, key in enumerate(keys[1:], start=1):
        assert key == first, (
            f"{kernel.__name__}: specialization drift between case 0 and case {idx}:\n"
            f"  case 0: {first}\n"
            f"  case {idx}: {key}"
        )


def test_flagged_triton_kernels_have_stable_specialization_keys_across_outer_dim_divisibility():
    """All 4 #426 mid-inference JIT kernels + siblings compile one key across M/T/num_blocks."""
    from invariant_kernel.kernels.common.fp8.moe import (
        _fp8_moe_build_compact_routes_kernel,
        _fp8_moe_scatter_indices_only_kernel,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        _fp8_quant_act_1x128_kernel,
        _fp8_quant_act_1x128_packed_ue8m0_kernel,
    )
    from invariant_kernel.kernels.common.fp8.shared_expert import (
        _fp8_shared_silu_mul_quant_packed_ue8m0_kernel,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        _fast_wsum_k10_ep_tree_compact_1d_kernel,
        _fast_wsum_k10_ep_tree_kernel,
        _gather_x_by_sorted_row_kernel,
        _mask_invalid_routed_rows_kernel,
        _unsort_routed_rows_kernel,
        _w13_swiglu_direct_kernel,
        _w2_direct_kernel,
        _wcomb_k8_ep_tree_kernel,
        _wcomb_k10_ep_tree_1d_kernel,
        fused_moe_w13_gated_fast_kernel,
    )
    from invariant_kernel.kernels.common.moe.triton_sort import (
        _sort_v2_scan_cols_kernel,
        fused_moe_w2_fast_kernel,
        gemma4_fwd_sort_scan_experts_kernel,
        gemma4_sort_v2_scan_cu_kernel,
        sm100_fwd_sort_hist_kernel,
        sm100_fwd_sort_scatter_and_pad_kernel,
        sm100_sort_v2_hist_kernel,
        sm100_sort_v2_scatter_kernel,
    )
    from invariant_kernel.kernels.common.rms_norm import (
        _int64_block_rms_norm_forward_kernel,
        _sm100_rms_norm_block_2d_direct,
    )
    from invariant_kernel.kernels.deepseek_v41.indexer import _dsv41_write_k_cache_kernel
    from invariant_kernel.kernels.gdn.cs_rows import _cs_rows_kernel
    from invariant_kernel.kernels.glm5.indexer import _glm5_write_k_cache_kernel

    p_bf16 = _FakeCudaPtr(torch.bfloat16)
    p_fp8 = _FakeCudaPtr(torch.float8_e4m3fn)
    p_f32 = _FakeCudaPtr(torch.float32)
    p_i32 = _FakeCudaPtr(torch.int32)
    p_i64 = _FakeCudaPtr(torch.int64)

    # 1. _sm100_rms_norm_block_2d_direct across M (both contiguous and GLM-5 strided 576->512).
    for is_contig, rs in ((True, 512), (False, 576)):
        _assert_same_spec_across_cases(
            _sm100_rms_norm_block_2d_direct,
            [
                (
                    (p_bf16, p_bf16, p_bf16, m, 1e-5, rs, 0),
                    dict(
                        H=512,
                        HAS_WEIGHT=True,
                        ZERO_CENTERED=False,
                        USE_RSQRT=True,
                        IS_CONTIG=is_contig,
                        HEADS=0,
                        BLOCK_R=8,
                        USE_INT32=True,
                        ALIGNED=False,
                        EVICT_W=True,
                        DIRECT_W=False,
                    ),
                )
                for m in (2, 3, 15, 16, 17, 64, 512, 513, 8192)
            ],
        )

    # Sibling: _int64_block_rms_norm_forward_kernel across n_rows.
    _assert_same_spec_across_cases(
        _int64_block_rms_norm_forward_kernel,
        [
            (
                (p_bf16, 512, p_bf16, 512, p_bf16, 1, p_f32, 1, n_rows, 512, 1e-5, 0.0),
                dict(casting_mode=0, elementwise_affine=True, BLOCK_SIZE=512, BLOCK_ROW=4),
            )
            for n_rows in (1, 3, 15, 16, 64, 513)
        ],
    )

    # 2. sm100_sort_v2_{hist,scatter}_kernel across T (1, odd, 16-aligned, large).
    _assert_same_spec_across_cases(
        sm100_sort_v2_hist_kernel,
        [
            ((p_i32, p_i32, t, 32, 64, 8, 8, 64), dict(EXPERT_OFFSET=0))
            for t in (1, 2, 15, 16, 17, 64, 512, 513)
        ],
    )
    _assert_same_spec_across_cases(
        sm100_sort_v2_scatter_kernel,
        [
            (
                (p_i32, p_f32, p_i32, p_i32, p_i32, p_i32, p_i32, p_f32, t, 32, 8, 8, 64),
                dict(EXPERT_OFFSET=0, STORE_ORDER=False, STORE_SCORES=False),
            )
            for t in (1, 2, 15, 16, 17, 64, 512, 513)
        ],
    )

    # 3. _dsv41_write_k_cache_kernel & _glm5_write_k_cache_kernel across total_tokens,
    #    block_size, and dynamic extensible_kv_cache num_blocks (e.g. 100 -> 533664).
    for write_kernel in (_dsv41_write_k_cache_kernel, _glm5_write_k_cache_kernel):
        _assert_same_spec_across_cases(
            write_kernel,
            [
                (
                    (p_bf16, p_bf16, p_i32, t, bs, 128, 1, bs * 128, 128, 1),
                    dict(D_IDX=128, BLOCK_D=128, BLOCK_R=16, num_blocks=nb),
                )
                for t, bs, nb in (
                    (1, 64, 1),
                    (15, 64, 16),
                    (16, 64, 100),
                    (64, 16, 128),
                    (513, 64, 533664),
                )
            ],
        )

    # 4. _fp8_shared_silu_mul_quant_packed_ue8m0_kernel + quant.py siblings across M and
    #    MN-major outer scale stride_sk = aligned_m = ((M + 3) // 4) * 4.
    _assert_same_spec_across_cases(
        _fp8_shared_silu_mul_quant_packed_ue8m0_kernel,
        [
            (
                (p_bf16, p_fp8, p_i32, m, 2304, 4608, 2304, 1, ((m + 3) // 4) * 4),
                dict(BLOCK_M=1, BLOCK_K=128, SWIGLU_LIMIT=10.0),
            )
            for m in (1, 2, 4, 8, 12, 15, 16, 17, 32, 64, 512, 513)
        ],
    )
    _assert_same_spec_across_cases(
        _fp8_quant_act_1x128_kernel,
        [
            (
                (p_bf16, p_fp8, p_f32, m, 5120, 5120, 5120, 1, ((m + 3) // 4) * 4),
                dict(BLOCK_K=128, USE_UE8M0=True),
            )
            for m in (1, 4, 12, 16, 20, 64, 513)
        ],
    )
    _assert_same_spec_across_cases(
        _fp8_quant_act_1x128_packed_ue8m0_kernel,
        [
            (
                (p_bf16, p_fp8, p_i32, m, 5120, 5120, 5120, 1, ((m + 3) // 4) * 4),
                dict(BLOCK_M=4, BLOCK_K=128),
            )
            for m in (1, 4, 12, 16, 20, 64, 513)
        ],
    )

    # 5. MoE sort / gather / combine / GDN cs_rows siblings across outer dynamic dims.
    _assert_same_spec_across_cases(
        gemma4_sort_v2_scan_cu_kernel,
        [((p_i32, p_i32, nt, 32, 32, 16), {}) for nt in (1, 3, 16, 17, 64)],
    )
    _assert_same_spec_across_cases(
        _sort_v2_scan_cols_kernel,
        [((p_i32, p_i32, nt, 256, 16, 64), {}) for nt in (256, 257, 300, 512)],
    )
    _assert_same_spec_across_cases(
        gemma4_fwd_sort_scan_experts_kernel,
        [((p_i32, p_i32, nt, 16), {}) for nt in (1, 3, 16, 33)],
    )
    _assert_same_spec_across_cases(
        sm100_fwd_sort_hist_kernel,
        [
            ((p_i32, p_i32, slots, nt), dict(SLOTS_PER_TILE=64, E=32, E_POW2=32))
            for slots, nt in ((8, 1), (16, 1), (1024, 16), (1032, 17))
        ],
    )
    _assert_same_spec_across_cases(
        sm100_fwd_sort_scatter_and_pad_kernel,
        [
            (
                (p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, slots, nt),
                dict(E=32, SLOTS_PER_BLOCK=64, BLOCK_SIZE_M=64),
            )
            for slots, nt in ((8, 1), (16, 1), (1024, 16), (1032, 17))
        ],
    )
    _assert_same_spec_across_cases(
        _gather_x_by_sorted_row_kernel,
        [
            (
                (p_bf16, p_i32, p_i32, p_bf16, m),
                dict(H=2560, E=128, BLOCK_H=512, UNMASKED_H=True, EVICT_OUT=False),
            )
            for m in (1, 15, 16, 17, 64, 512)
        ],
    )
    _assert_same_spec_across_cases(
        _wcomb_k8_ep_tree_kernel,
        [
            (
                (p_bf16, p_i32, p_i32, p_f32, p_bf16, m),
                dict(H=6144, E_TOTAL=256, VIRTUAL_EP=8, HAS_INV_PERM=True, BLOCK_H=512),
            )
            for m in (1, 15, 16, 17, 64, 512)
        ],
    )
    _assert_same_spec_across_cases(
        _wcomb_k10_ep_tree_1d_kernel,
        [
            (
                (p_bf16, p_i32, p_i32, p_f32, p_bf16, p_bf16, m),
                dict(H=2560, BLOCK_H=512, HAS_SHARED=False, UNMASKED_H=True),
            )
            for m in (1, 15, 16, 17, 512)
        ],
    )
    _assert_same_spec_across_cases(
        _fast_wsum_k10_ep_tree_compact_1d_kernel,
        [
            (
                (p_bf16, p_f32, p_i32, p_bf16, p_bf16, m),
                dict(H=2560, BLOCK_H=512, HAS_SHARED=False, UNMASKED_H=True),
            )
            for m in (1, 15, 16, 17, 512)
        ],
    )
    _assert_same_spec_across_cases(
        _fast_wsum_k10_ep_tree_kernel,
        [
            (
                (p_bf16, p_f32, p_i32, p_bf16, p_bf16, m),
                dict(H=2560, BLOCK_H=512, HAS_SHARED=False),
            )
            for m in (1, 15, 16, 17, 512)
        ],
    )
    _assert_same_spec_across_cases(
        _unsort_routed_rows_kernel,
        [((p_bf16, p_i32, p_bf16, n, 2560, 512), {}) for n in (1, 15, 16, 64, 513)],
    )
    _assert_same_spec_across_cases(
        _mask_invalid_routed_rows_kernel,
        [((p_i32, p_bf16, n, 2560, 128, 0, 512), {}) for n in (1, 15, 16, 64, 513)],
    )
    _assert_same_spec_across_cases(
        _fp8_moe_scatter_indices_only_kernel,
        [
            ((p_i32, p_i32, p_i32, p_i32, slots, nt, 32, 64, 0), {})
            for slots, nt in ((8, 1), (16, 1), (1024, 16), (1032, 17))
        ],
    )
    _assert_same_spec_across_cases(
        _fp8_moe_build_compact_routes_kernel,
        [
            ((p_i32, p_i32, p_f32, p_i32, p_i32, p_i32, p_i32, p_f32, slots, 32, 8, 0, 256), {})
            for slots in (1, 8, 16, 512, 520)
        ],
    )
    _assert_same_spec_across_cases(
        _cs_rows_kernel,
        [
            ((p_i32, p_i64, p_i64, p_i32, n, map_n, 64), {})
            for n, map_n in ((1, 16), (15, 64), (16, 513), (64, 514))
        ],
    )
    # Direct/fast MoE kernels have outer EM/num_valid_tokens in do_not_specialize.
    assert set(fused_moe_w13_gated_fast_kernel.do_not_specialize) == {"EM", "num_valid_tokens"}
    assert set(fused_moe_w2_fast_kernel.do_not_specialize) == {"EM", "num_valid_tokens"}
    assert set(_w13_swiglu_direct_kernel.do_not_specialize) == {"num_valid_tokens"}
    assert set(_w2_direct_kernel.do_not_specialize) == {"num_valid_tokens"}


def test_triton_do_not_specialize_preserves_inner_feature_dims_and_contiguous_strides():
    """Inner feature dims and contiguous row/element strides stay specialized for LDG.128."""
    from invariant_kernel.kernels.common.fp8.quant import (
        _fp8_quant_act_1x128_kernel,
        _fp8_quant_act_1x128_packed_ue8m0_kernel,
    )
    from invariant_kernel.kernels.common.fp8.shared_expert import (
        _fp8_shared_silu_mul_quant_packed_ue8m0_kernel,
    )
    from invariant_kernel.kernels.common.moe.triton_sort import (
        sm100_sort_v2_hist_kernel,
        sm100_sort_v2_scatter_kernel,
    )
    from invariant_kernel.kernels.common.rms_norm import (
        _int64_block_rms_norm_forward_kernel,
        _sm100_rms_norm_block_2d_direct,
    )
    from invariant_kernel.kernels.deepseek_v41.indexer import _dsv41_write_k_cache_kernel
    from invariant_kernel.kernels.glm5.indexer import _glm5_write_k_cache_kernel

    checks = [
        (
            _sm100_rms_norm_block_2d_direct,
            {"M"},
            {"H", "row_stride", "token_stride", "BLOCK_R"},
        ),
        (
            _int64_block_rms_norm_forward_kernel,
            {"n_rows"},
            {"n_cols", "X_row_stride", "Y_row_stride", "W_row_stride"},
        ),
        (
            sm100_sort_v2_hist_kernel,
            {"T"},
            {"E", "K", "K_POW2", "TOKENS_PER_TILE"},
        ),
        (
            sm100_sort_v2_scatter_kernel,
            {"T"},
            {"E", "K", "K_POW2", "TOKENS_PER_BLOCK"},
        ),
        (
            _dsv41_write_k_cache_kernel,
            {"total_tokens", "block_size", "num_blocks"},
            {"D_IDX", "BLOCK_D", "stride_k_t", "stride_k_d", "stride_c_blk", "stride_c_tok", "stride_c_d"},
        ),
        (
            _glm5_write_k_cache_kernel,
            {"total_tokens", "block_size", "num_blocks"},
            {"D_IDX", "BLOCK_D", "stride_k_t", "stride_k_d", "stride_c_blk", "stride_c_tok", "stride_c_d"},
        ),
        (
            _fp8_shared_silu_mul_quant_packed_ue8m0_kernel,
            {"M", "stride_sk"},
            {"INTERMEDIATE", "stride_gum", "stride_qm", "stride_sm", "BLOCK_K"},
        ),
        (
            _fp8_quant_act_1x128_kernel,
            {"M", "stride_sk"},
            {"K", "stride_xm", "stride_qm", "stride_sm", "BLOCK_K"},
        ),
        (
            _fp8_quant_act_1x128_packed_ue8m0_kernel,
            {"M", "stride_sk"},
            {"K", "stride_xm", "stride_qm", "stride_sm", "BLOCK_K"},
        ),
    ]
    for kernel, expected_dns, forbidden_inner in checks:
        actual = set(kernel.do_not_specialize)
        assert actual == expected_dns, f"{kernel.__name__}: expected {expected_dns}, got {actual}"
        assert not (actual & forbidden_inner), (
            f"{kernel.__name__}: inner dims/strides must not be in do_not_specialize: "
            f"{actual & forbidden_inner}"
        )


def test_precompile_kernels_warms_glm5_and_dsv41_dynamic_triton_buckets():
    """tools/precompile_kernels.py warms all discrete Triton schedule buckets flagged in #426."""
    src = (REPO_ROOT / "tools" / "precompile_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: ast.get_source_segment(src, n) or "" for n in tree.body if isinstance(n, ast.FunctionDef)}

    assert "4096" in funcs["_precompile_glm5_moe"]
    glm5_norm = funcs["_precompile_glm5_norm_rope"]
    assert "4096" in glm5_norm and "4097" in glm5_norm and "576" in glm5_norm and ":512" in glm5_norm
    assert "for t_w in (1, 64):" in funcs["_precompile_glm5_indexer"]

    dsv41_moe = funcs["_precompile_deepseek_v41_moe"]
    assert "for sh_m in (1, 64, 512):" in dsv41_moe
    dsv41_norm = funcs["_precompile_deepseek_v41_norm_rope_router"]
    assert "4096" in dsv41_norm and "4097" in dsv41_norm and "65" in dsv41_norm
    dsv41_idx = funcs["_precompile_deepseek_v41_indexer"]
    assert "dsv41_indexer_write_k_cache" in dsv41_idx and "for t_w in (1, 64):" in dsv41_idx
