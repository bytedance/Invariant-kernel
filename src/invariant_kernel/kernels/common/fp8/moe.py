# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 FP8 W8A8 SwiGLU MoE forward (DeepGEMM grouped) and BF16 STE backward."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import is_sm100, sm_count as _arch_sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from ..moe.sm100_swiglu import (
    _unsort_routed_rows_kernel,
    _validate_ep_tree_combine_args,
    sm100_swiglu_moe_combine_slots,
)
from ..moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_backward,
    sm100_swiglu_moe_backward_from_state,
)
from ..moe.triton_sort import (
    _fwd_keyed_add,
    gemma4_fwd_sort_scan_experts_kernel,
    sm100_cast_expert_weights_bf16,
    sm100_fwd_sort_hist_kernel,
)
from .quant import (
    FP8_BLOCK_SIZE,
    _align_up,
    _alloc_tma_mn_major_scale,
    _load_fp8_deep_gemm,
    dequant_fp8_weight_blocks as _dequant_fp8_weight_blocks,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
    prepare_fp8_weight_for_deepgemm,
)
from .small_m_cute import (
    select_fp8_small_m_schedule,
    sm100_fp8_small_m_routed_cute,
    supports_fp8_small_m_cute,
)

_SWQ_BLOCK_M: int = 4
_SORT_1CTA_MAX_SLOTS: int = 3072
_SORT_MULTI_TILE_SLOTS: int = 1024
_SORT_MULTI_MAX_TILES: int = 128
_SORT_MAX_EXPERTS: int = 512

_DEEP_GEMM_API_CACHE: list[Any] = [None]
_CUTE_LOCK = threading.Lock()
_CUTE_RUNNERS: dict[tuple[Any, ...], Any] = {}
_CUTE_CLS_HOLDER: list[Any] = [None]


def _get_deep_gemm_api() -> tuple[Any, Any, Any, Any, Any]:
    """Return cached DeepGEMM grouped-GEMM and alignment/PDL helpers."""
    cached = _DEEP_GEMM_API_CACHE[0]
    if cached is not None:
        return cached
    dg = _load_fp8_deep_gemm()
    api = (
        dg.m_grouped_fp8_gemm_nt_contiguous,
        dg.get_mk_alignment_for_contiguous_layout,
        dg.set_mk_alignment_for_contiguous_layout,
        dg.get_pdl,
        dg.set_pdl,
    )
    _DEEP_GEMM_API_CACHE[0] = api
    return api


def _select_fp8_moe_alignment(
    num_route_slots: int,
    num_local_experts: int,
    *,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
) -> int:
    """Select 0-ULP-invariant DeepGEMM per-expert M alignment from runtime geometry.

    Calibrated on B200 across skewed and uniform routing (exact 0-ULP bitwise
    parity verified across alignments {16, 32, 64, 96, 128} and M=1..8192).
    Accounts for expert sharding via ``num_total_experts`` or ``expert_offset``
    so EP-sharded ranks do not over-select ``align=64`` when only a shard of
    global route slots targets local experts.
    """
    eff_experts = (
        max(int(num_local_experts), int(num_total_experts))
        if num_total_experts is not None
        else max(int(num_local_experts), int(expert_offset) + int(num_local_experts))
    )
    avg = num_route_slots / max(eff_experts, 1)
    if avg <= 16.0:
        return 16
    if avg <= 48.0:
        return 32
    if avg <= 96.0:
        return 64
    return FP8_BLOCK_SIZE


# ---------------------------------------------------------------------------
# Triton fallback kernels (used off-SM100 or for E > 512 / slots > 32768 sort)
# ---------------------------------------------------------------------------


@triton.jit
def _fp8_moe_padded_psum_and_swq_cu_kernel(
    counts_ptr,
    meta_ptr,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
    ALIGN: tl.constexpr,
    SWQ_BM: tl.constexpr,
):
    """Compute aligned ``padded_starts``, ``expert_ends``, and ``swq_tile_cu`` in packed ``meta``."""
    e_offs = tl.arange(0, E_POW2).to(tl.int64)
    mask = e_offs < NUM_EXPERTS
    counts = tl.load(counts_ptr + e_offs, mask=mask, other=0).to(tl.int64)
    padded_counts = ((counts + ALIGN - 1) // ALIGN) * ALIGN
    padded_counts = tl.where(mask, padded_counts, 0)
    padded_ends = tl.cumsum(padded_counts, axis=0)
    padded_starts = padded_ends - padded_counts
    expert_ends = padded_starts + counts

    swq_tiles = tl.where(mask, (counts + SWQ_BM - 1) // SWQ_BM, 0)
    swq_ends = tl.cumsum(swq_tiles, axis=0)
    swq_starts = swq_ends - swq_tiles
    total_swq_tiles = tl.sum(swq_tiles, axis=0)

    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    tl.store(meta_ptr + e_offs, padded_starts.to(tl.int32), mask=mask)
    tl.store(meta_ptr + e64 + e_offs, expert_ends.to(tl.int32), mask=mask)
    tl.store(meta_ptr + (2 * e64) + e_offs, swq_starts.to(tl.int32), mask=mask)
    tl.store(meta_ptr + (3 * e64), total_swq_tiles.to(tl.int32))


@triton.jit
def _fp8_moe_scatter_indices_only_kernel(
    topk_ids_ptr,
    partial_sum_ptr,
    padded_starts_ptr,
    inverse_ptr,
    num_route_slots,
    n_tiles,
    E: tl.constexpr,
    SLOTS_PER_BLOCK: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
):
    """Scatter routed slots to aligned rows, writing ``inverse[entry_idx] = dst``."""
    pid = tl.program_id(0).to(tl.int64)
    n_tiles64 = n_tiles + tl.zeros((), dtype=tl.int64)
    offs_local = tl.arange(0, SLOTS_PER_BLOCK)
    offs_global = pid * SLOTS_PER_BLOCK + offs_local.to(tl.int64)
    in_mask = offs_global < num_route_slots
    eid_loaded = tl.load(topk_ids_ptr + offs_global, mask=in_mask, other=-1)
    eid_raw = eid_loaded - EXPERT_OFFSET
    valid_in = in_mask & (eid_loaded >= 0) & (eid_raw >= 0) & (eid_raw < E)
    eid_u32 = tl.where(valid_in, eid_raw, 0xFFFF).to(tl.uint32)
    kv_pairs = tl.sort(((eid_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
    expert = kv_pairs >> 16
    mask = expert != 0xFFFF
    scan_in = (kv_pairs & 0xFFFF0000) | 0x00000001
    incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
    rank = (incl - 1) & 0xFFFF
    expert64 = tl.where(mask, expert, 0).to(tl.int64)

    dst = tl.load(partial_sum_ptr + expert64 * n_tiles64 + pid, mask=mask, other=0).to(tl.int64)
    dst += tl.load(padded_starts_ptr + expert64, mask=mask, other=0).to(tl.int64)
    dst += rank.to(tl.int64)

    presort_offs = (kv_pairs & 0xFFFF).to(tl.int64)
    entry_idx = pid * SLOTS_PER_BLOCK + presort_offs
    tl.store(
        inverse_ptr + entry_idx,
        tl.where(mask, dst.to(tl.int32), -1),
        mask=entry_idx < num_route_slots,
    )


@triton.jit
def _fp8_moe_meta_to_cu_kernel(
    meta_ptr,
    cu_ptr,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
):
    """Build unpadded ``cu[E + 1]`` prefix sums from packed ``meta`` (padded starts/ends)."""
    e_offs = tl.arange(0, E_POW2).to(tl.int64)
    mask = e_offs < NUM_EXPERTS
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    p_starts = tl.load(meta_ptr + e_offs, mask=mask, other=0)
    p_ends = tl.load(meta_ptr + e64 + e_offs, mask=mask, other=0)
    counts = tl.where(mask, p_ends - p_starts, 0)
    incl = tl.cumsum(counts, axis=0)
    tl.store(cu_ptr, 0)
    tl.store(cu_ptr + 1 + e_offs, incl, mask=mask)


@triton.jit
def _fp8_moe_build_compact_routes_kernel(
    ids_ptr,
    inv_padded_ptr,
    weights_ptr,
    meta_ptr,
    cu_ptr,
    rows_ptr,
    inv_compact_ptr,
    sorted_scores_ptr,
    num_route_slots,
    NUM_EXPERTS: tl.constexpr,
    K_TOP: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map forward padded ``inv_padded`` -> compact ``(rows, inv_compact, sorted_scores)``."""
    pid = tl.program_id(0).to(tl.int64)
    slots = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    num_slots64 = num_route_slots + tl.zeros((), dtype=tl.int64)
    in_mask = slots < num_slots64

    dst_padded = tl.load(inv_padded_ptr + slots, mask=in_mask, other=-1)
    valid = in_mask & (dst_padded >= 0)
    eid_loaded = tl.load(ids_ptr + slots, mask=valid, other=-1)
    eid = eid_loaded - EXPERT_OFFSET
    valid = valid & (eid_loaded >= 0) & (eid >= 0) & (eid < NUM_EXPERTS)
    safe_e = tl.where(valid, eid, 0).to(tl.int64)
    p_start = tl.load(meta_ptr + safe_e, mask=valid, other=0)
    c_start = tl.load(cu_ptr + safe_e, mask=valid, other=0)
    compact_pos = c_start + (dst_padded - p_start)

    tl.store(inv_compact_ptr + slots, tl.where(valid, compact_pos, -1), mask=in_mask)
    cpos64 = tl.where(valid, compact_pos, 0).to(tl.int64)
    tok = (slots // K_TOP).to(tl.int32)
    w = tl.load(weights_ptr + slots, mask=valid, other=0.0).to(tl.float32)
    tl.store(rows_ptr + cpos64, tok, mask=valid)
    tl.store(sorted_scores_ptr + cpos64, w, mask=valid)


# ---------------------------------------------------------------------------
# SM100 CuTe DSL TVM-FFI AOT kernels (PDL-overlapped, 64-bit Int64 addressing)
# ---------------------------------------------------------------------------


def _build_cute_classes() -> tuple[Any, ...]:
    """Lazily construct SM100 CuTe DSL FP8 MoE kernel classes (no import-time cutlass load)."""
    if _CUTE_CLS_HOLDER[0] is not None:
        return _CUTE_CLS_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr

    from ..cute_ptx_math import (
        _abs_f32,
        _bitcast_f32_to_i32,
        _bitcast_i32_to_f32,
        _ctz_u32,
        _match_any_sync_s32,
        _max_f32,
        _popc_u32,
        _rcp_approx_noftz_f32,
        _shfl_bfly_f32,
        _shfl_idx_s32,
        _shfl_up_s32,
        add_rn,
        cvt_f32x4_to_e4m3x4 as _cvt_f32x4_to_e4m3x4,
        div_full,
        ex2_noftz,
        interleave_bf16x2_u32 as _interleave_bf16x2_u32,
        mul_rn,
        pack_bf16x2,
        round_bf16_f32,
        unpack_bf16x2,
    )
    from ..cute_ptx_mem import (
        ld_global_f32,
        ld_global_s32,
        ld_global_v4_u32,
        ld_shared_s32 as _ld_shared_s32,
        smem_atomic_add_s32 as _smem_atomic_add_s32,
        st_global_u32,
        st_global_v2_u32 as _st_global_v2_u32,
        st_global_v4_u32,
        st_shared_s32 as _st_shared_s32,
    )

    @cute.jit
    def _quant_8_f32_halfwarp(v0, v1, v2, v3, v4, v5, v6, v7):
        """Quantize 128-element half-warp block (16 lanes x 8 elems) to 2x u32 FP8 + UE8M0 byte."""
        m01 = _max_f32(_abs_f32(v0), _abs_f32(v1))
        m23 = _max_f32(_abs_f32(v2), _abs_f32(v3))
        m45 = _max_f32(_abs_f32(v4), _abs_f32(v5))
        m67 = _max_f32(_abs_f32(v6), _abs_f32(v7))
        t_max = _max_f32(_max_f32(m01, m23), _max_f32(m45, m67))
        # Uniform butterfly reduction within each 16-lane half-warp (lanes 0..15 & 16..31).
        t_max = _max_f32(t_max, _shfl_bfly_f32(t_max, Int32(8)))
        t_max = _max_f32(t_max, _shfl_bfly_f32(t_max, Int32(4)))
        t_max = _max_f32(t_max, _shfl_bfly_f32(t_max, Int32(2)))
        t_max = _max_f32(t_max, _shfl_bfly_f32(t_max, Int32(1)))

        amax = _max_f32(t_max, Float32(1e-4))
        scale_raw = div_full(amax, Float32(448.0))
        exp_byte = ((_bitcast_f32_to_i32(scale_raw) + Int32(0x007FFFFF)) >> Int32(23)) & Int32(0xFF)
        inv_scale = _bitcast_i32_to_f32((Int32(254) - exp_byte) << Int32(23))
        # cvt.rn.satfinite.e4m3x2.f32 saturates finite inputs to [-448, 448] in hardware.
        return (
            _cvt_f32x4_to_e4m3x4(
                mul_rn(v0, inv_scale),
                mul_rn(v1, inv_scale),
                mul_rn(v2, inv_scale),
                mul_rn(v3, inv_scale),
            ),
            _cvt_f32x4_to_e4m3x4(
                mul_rn(v4, inv_scale),
                mul_rn(v5, inv_scale),
                mul_rn(v6, inv_scale),
                mul_rn(v7, inv_scale),
            ),
            exp_byte,
        )

    @cute.jit
    def _swiglu_bf16_x8(gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3):
        """Exact 0-ULP BF16 SwiGLU over 8 packed BF16 elements (0 diffs across all 65536 BF16)."""
        neg_log2_e = Float32(-1.4426950408889634)
        one_f = Float32(1.0)
        g0, g1 = unpack_bf16x2(gw0)
        g2, g3 = unpack_bf16x2(gw1)
        g4, g5 = unpack_bf16x2(gw2)
        g6, g7 = unpack_bf16x2(gw3)
        u0, u1 = unpack_bf16x2(uw0)
        u2, u3 = unpack_bf16x2(uw1)
        u4, u5 = unpack_bf16x2(uw2)
        u6, u7 = unpack_bf16x2(uw3)

        s0 = round_bf16_f32(mul_rn(g0, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g0, neg_log2_e))))))
        s1 = round_bf16_f32(mul_rn(g1, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g1, neg_log2_e))))))
        s2 = round_bf16_f32(mul_rn(g2, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g2, neg_log2_e))))))
        s3 = round_bf16_f32(mul_rn(g3, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g3, neg_log2_e))))))
        s4 = round_bf16_f32(mul_rn(g4, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g4, neg_log2_e))))))
        s5 = round_bf16_f32(mul_rn(g5, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g5, neg_log2_e))))))
        s6 = round_bf16_f32(mul_rn(g6, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g6, neg_log2_e))))))
        s7 = round_bf16_f32(mul_rn(g7, _rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g7, neg_log2_e))))))

        return (
            round_bf16_f32(mul_rn(s0, u0)),
            round_bf16_f32(mul_rn(s1, u1)),
            round_bf16_f32(mul_rn(s2, u2)),
            round_bf16_f32(mul_rn(s3, u3)),
            round_bf16_f32(mul_rn(s4, u4)),
            round_bf16_f32(mul_rn(s5, u5)),
            round_bf16_f32(mul_rn(s6, u6)),
            round_bf16_f32(mul_rn(s7, u7)),
        )

    class _Fp8MoePrepA1Runner:
        """Single TVM-FFI launcher: 1-CTA or Multi-CTA sort + PDL-overlapped quant/gather A1.

        ``sort_mode``:
          - 0: no sort (external Triton multi-CTA sort already wrote ``meta`` and ``inverse``)
          - 1: 1-CTA warp-aggregated sort (optimal for ``num_slots <= 3072, E <= 512``)
          - 2: Multi-CTA CuTe sort (``hist`` -> ``scan_meta`` -> ``scatter``, scales to 320K+ tokens)
        """

        def __init__(self, use_prequant: bool, sort_mode: int = 1):
            self.use_prequant = bool(use_prequant)
            self.sort_mode = int(sort_mode)
            self.sort_threads = 512
            self.sort_warps = 16
            self.max_experts = _SORT_MAX_EXPERTS
            self.gather_threads = 128  # 4 warps

        @cute.jit
        def __call__(
            self,
            mIds,
            mMeta,
            mInverse,
            mPartial,
            mX,
            mXScale,
            mA1,
            mA1Scale,
            num_tokens,
            num_slots,
            hidden,
            top_k,
            num_experts,
            expert_offset,
            align,
            n_tiles,
            slots_per_tile,
            stride_xsm,
            stride_xsk,
            stride_ask,
            grid_a1,
            stream,
        ):
            if const_expr(self.sort_mode == 1):
                self.sort_1cta_kernel(
                    mIds,
                    mMeta,
                    mInverse,
                    num_slots,
                    num_experts,
                    expert_offset,
                    align,
                ).launch(
                    grid=(1, 1, 1),
                    block=(self.sort_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            elif const_expr(self.sort_mode == 2):
                self.hist_multi_cta_kernel(
                    mIds,
                    mPartial,
                    num_slots,
                    num_experts,
                    expert_offset,
                    slots_per_tile,
                ).launch(
                    grid=(n_tiles, 1, 1),
                    block=(self.sort_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
                self.scan_meta_multi_cta_kernel(
                    mPartial,
                    mMeta,
                    num_experts,
                    n_tiles,
                    align,
                ).launch(
                    grid=(1, 1, 1),
                    block=(self.sort_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
                self.scatter_multi_cta_kernel(
                    mIds,
                    mMeta,
                    mPartial,
                    mInverse,
                    num_slots,
                    num_experts,
                    expert_offset,
                    slots_per_tile,
                ).launch(
                    grid=(n_tiles, 1, 1),
                    block=(self.sort_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            s_cols = (hidden + Int32(511)) >> Int32(9)
            if const_expr(self.use_prequant):
                self.gather_prequant_kernel(
                    mX,
                    mXScale,
                    mInverse,
                    mA1,
                    mA1Scale,
                    num_tokens,
                    hidden,
                    top_k,
                    stride_xsm,
                    stride_xsk,
                    stride_ask,
                ).launch(
                    grid=(grid_a1, s_cols, 1),
                    block=(self.gather_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            else:
                self.fused_quant_gather_kernel(
                    mX,
                    mInverse,
                    mA1,
                    mA1Scale,
                    num_tokens,
                    hidden,
                    top_k,
                    stride_ask,
                ).launch(
                    grid=(grid_a1, s_cols, 1),
                    block=(self.gather_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def sort_1cta_kernel(
            self,
            mIds,
            mMeta,
            mInverse,
            num_slots,
            num_experts,
            expert_offset,
            align,
        ):
            # Immediately release the secondary quant/gather grid onto the other SMs so
            # BF16->FP8 activation quantization overlaps with this 1-CTA sort; hardware
            # still stalls secondary griddepcontrol_wait() until this CTA exits.
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)
            warp_id = tidx >> Int32(5)

            smem_ptr = cute.arch.alloc_smem(
                Uint8, (self.max_experts + 64) * 4, alignment=128
            )
            s_count_u32 = Uint32(smem_ptr.toint())
            s_wp_u32 = s_count_u32 + Uint32(self.max_experts * 4)
            s_wt_u32 = s_wp_u32 + Uint32(32 * 4)

            ids_base = mIds.iterator.toint()
            meta_base = mMeta.iterator.toint()
            inv_base = mInverse.iterator.toint()

            _st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), Int32(0))
            cute.arch.barrier()

            loop_end = (num_slots + Int32(self.sort_threads - 1)) & Int32(~(self.sort_threads - 1))
            s_idx = tidx
            while s_idx < loop_end:
                in_bounds = s_idx < num_slots
                raw_e = Int32(-1)
                e = Int32(-1)
                if in_bounds:
                    raw_e = ld_global_s32(ids_base + Int64(s_idx) * Int64(4))
                    e = raw_e - expert_offset
                valid = in_bounds & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                key = Int32(-1)
                if valid:
                    key = e
                peers = _match_any_sync_s32(key)
                if valid:
                    leader = _ctz_u32(peers)
                    if lane_id == leader:
                        _smem_atomic_add_s32(s_count_u32, e, _popc_u32(peers))
                s_idx = s_idx + Int32(self.sort_threads)
            cute.arch.barrier()

            cnt = Int32(0)
            pad_cnt = Int32(0)
            n_swq = Int32(0)
            if tidx < num_experts:
                cnt = _ld_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)))
                pad_cnt = (cnt + align - Int32(1)) & (Int32(0) - align)
                n_swq = (cnt + Int32(_SWQ_BLOCK_M - 1)) >> Int32(2)

            pad_val = pad_cnt
            tile_val = n_swq
            for sh in cutlass.range_constexpr(5):
                off = Int32(1 << sh)
                other_p = _shfl_up_s32(pad_val, off)
                other_t = _shfl_up_s32(tile_val, off)
                if lane_id >= off:
                    pad_val = pad_val + other_p
                    tile_val = tile_val + other_t
            if lane_id == Int32(31):
                _st_shared_s32(s_wp_u32 + Uint32(warp_id * Int32(4)), pad_val)
                _st_shared_s32(s_wt_u32 + Uint32(warp_id * Int32(4)), tile_val)
            cute.arch.barrier()

            if warp_id == Int32(0):
                wp = Int32(0)
                wt = Int32(0)
                if lane_id < Int32(self.sort_warps):
                    wp = _ld_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)))
                    wt = _ld_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)))
                for sh in cutlass.range_constexpr(4):
                    off = Int32(1 << sh)
                    op = _shfl_up_s32(wp, off)
                    ot = _shfl_up_s32(wt, off)
                    if lane_id >= off:
                        wp = wp + op
                        wt = wt + ot
                if lane_id < Int32(self.sort_warps):
                    _st_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)), wp)
                    _st_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)), wt)
                if lane_id == Int32(self.sort_warps - 1):
                    st_global_u32(meta_base + Int64(3 * num_experts) * Int64(4), wt)
            cute.arch.barrier()

            w_pad_prefix = Int32(0)
            w_tile_prefix = Int32(0)
            if warp_id > Int32(0):
                w_pad_prefix = _ld_shared_s32(
                    s_wp_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                )
                w_tile_prefix = _ld_shared_s32(
                    s_wt_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                )
            pad_start = w_pad_prefix + pad_val - pad_cnt
            tile_start = w_tile_prefix + tile_val - n_swq
            if tidx < num_experts:
                e64 = Int64(tidx)
                nexp64 = Int64(num_experts)
                st_global_u32(meta_base + e64 * Int64(4), pad_start)
                st_global_u32(meta_base + (nexp64 + e64) * Int64(4), pad_start + cnt)
                st_global_u32(meta_base + (Int64(2) * nexp64 + e64) * Int64(4), tile_start)
                _st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), pad_start)
            cute.arch.barrier()

            lane_mask = (Uint32(1) << Uint32(lane_id)) - Uint32(1)
            s_idx = tidx
            while s_idx < loop_end:
                in_bounds = s_idx < num_slots
                raw_e = Int32(-1)
                e = Int32(-1)
                if in_bounds:
                    raw_e = ld_global_s32(ids_base + Int64(s_idx) * Int64(4))
                    e = raw_e - expert_offset
                valid = in_bounds & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                key = Int32(-1)
                if valid:
                    key = e
                peers = _match_any_sync_s32(key)
                leader = _ctz_u32(peers)
                rank = _popc_u32(peers & lane_mask)
                cnt_w = _popc_u32(peers)
                base = Int32(0)
                if valid & (lane_id == leader):
                    base = _smem_atomic_add_s32(s_count_u32, e, cnt_w)
                base = _shfl_idx_s32(base, leader)
                if in_bounds:
                    dst_val = Int32(-1)
                    if valid:
                        dst_val = base + rank
                    st_global_u32(inv_base + Int64(s_idx) * Int64(4), dst_val)
                s_idx = s_idx + Int32(self.sort_threads)

        @cute.kernel
        def hist_multi_cta_kernel(
            self,
            mIds,
            mPartial,
            num_slots,
            num_experts,
            expert_offset,
            slots_per_tile,
        ):
            cute.arch.griddepcontrol_wait()
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)

            smem_ptr = cute.arch.alloc_smem(Uint8, self.max_experts * 4, alignment=128)
            s_count_u32 = Uint32(smem_ptr.toint())
            _st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), Int32(0))
            cute.arch.barrier()

            ids_base = mIds.iterator.toint()
            part_base = mPartial.iterator.toint()
            num_slots64 = Int64(num_slots)
            t_start = Int64(bidx) * Int64(slots_per_tile)
            t_end = t_start + Int64(slots_per_tile)
            s_idx = t_start + Int64(tidx)
            while s_idx < t_end:
                in_bounds = s_idx < num_slots64
                raw_e = Int32(-1)
                e = Int32(-1)
                if in_bounds:
                    raw_e = ld_global_s32(ids_base + s_idx * Int64(4))
                    e = raw_e - expert_offset
                valid = in_bounds & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                key = Int32(-1)
                if valid:
                    key = e
                peers = _match_any_sync_s32(key)
                if valid:
                    leader = _ctz_u32(peers)
                    if lane_id == leader:
                        _smem_atomic_add_s32(s_count_u32, e, _popc_u32(peers))
                s_idx = s_idx + Int64(self.sort_threads)
            cute.arch.barrier()

            if tidx < num_experts:
                st_global_u32(
                    part_base + (Int64(bidx) * Int64(num_experts) + Int64(tidx)) * Int64(4),
                    _ld_shared_s32(s_count_u32 + Uint32(tidx * Int32(4))),
                )
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def scan_meta_multi_cta_kernel(
            self,
            mPartial,
            mMeta,
            num_experts,
            n_tiles,
            align,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)
            warp_id = tidx >> Int32(5)

            smem_ptr = cute.arch.alloc_smem(Uint8, 64 * 4, alignment=128)
            s_wp_u32 = Uint32(smem_ptr.toint())
            s_wt_u32 = s_wp_u32 + Uint32(32 * 4)

            part_base = mPartial.iterator.toint()
            meta_base = mMeta.iterator.toint()

            cute.arch.griddepcontrol_wait()

            cnt = Int32(0)
            pad_cnt = Int32(0)
            n_swq = Int32(0)
            if tidx < num_experts:
                nexp64 = Int64(num_experts)
                e64 = Int64(tidx)
                tile_stride = nexp64 * Int64(4)
                t = Int32(0)
                t_limit = n_tiles - Int32(3)
                while t < t_limit:
                    off0 = (Int64(t) * nexp64 + e64) * Int64(4)
                    off1 = off0 + tile_stride
                    off2 = off1 + tile_stride
                    off3 = off2 + tile_stride
                    c0 = ld_global_s32(part_base + off0)
                    c1 = ld_global_s32(part_base + off1)
                    c2 = ld_global_s32(part_base + off2)
                    c3 = ld_global_s32(part_base + off3)
                    st_global_u32(part_base + off0, cnt)
                    cnt = cnt + c0
                    st_global_u32(part_base + off1, cnt)
                    cnt = cnt + c1
                    st_global_u32(part_base + off2, cnt)
                    cnt = cnt + c2
                    st_global_u32(part_base + off3, cnt)
                    cnt = cnt + c3
                    t = t + Int32(4)
                while t < n_tiles:
                    off = (Int64(t) * nexp64 + e64) * Int64(4)
                    c = ld_global_s32(part_base + off)
                    st_global_u32(part_base + off, cnt)
                    cnt = cnt + c
                    t = t + Int32(1)
                pad_cnt = (cnt + align - Int32(1)) & (Int32(0) - align)
                n_swq = (cnt + Int32(_SWQ_BLOCK_M - 1)) >> Int32(2)

            pad_val = pad_cnt
            tile_val = n_swq
            for sh in cutlass.range_constexpr(5):
                off = Int32(1 << sh)
                other_p = _shfl_up_s32(pad_val, off)
                other_t = _shfl_up_s32(tile_val, off)
                if lane_id >= off:
                    pad_val = pad_val + other_p
                    tile_val = tile_val + other_t
            if lane_id == Int32(31):
                _st_shared_s32(s_wp_u32 + Uint32(warp_id * Int32(4)), pad_val)
                _st_shared_s32(s_wt_u32 + Uint32(warp_id * Int32(4)), tile_val)
            cute.arch.barrier()

            if warp_id == Int32(0):
                wp = Int32(0)
                wt = Int32(0)
                if lane_id < Int32(self.sort_warps):
                    wp = _ld_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)))
                    wt = _ld_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)))
                for sh in cutlass.range_constexpr(4):
                    off = Int32(1 << sh)
                    op = _shfl_up_s32(wp, off)
                    ot = _shfl_up_s32(wt, off)
                    if lane_id >= off:
                        wp = wp + op
                        wt = wt + ot
                if lane_id < Int32(self.sort_warps):
                    _st_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)), wp)
                    _st_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)), wt)
                if lane_id == Int32(self.sort_warps - 1):
                    st_global_u32(meta_base + Int64(3 * num_experts) * Int64(4), wt)
            cute.arch.barrier()

            w_pad_prefix = Int32(0)
            w_tile_prefix = Int32(0)
            if warp_id > Int32(0):
                w_pad_prefix = _ld_shared_s32(
                    s_wp_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                )
                w_tile_prefix = _ld_shared_s32(
                    s_wt_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                )
            pad_start = w_pad_prefix + pad_val - pad_cnt
            tile_start = w_tile_prefix + tile_val - n_swq
            if tidx < num_experts:
                e64 = Int64(tidx)
                nexp64 = Int64(num_experts)
                st_global_u32(meta_base + e64 * Int64(4), pad_start)
                st_global_u32(meta_base + (nexp64 + e64) * Int64(4), pad_start + cnt)
                st_global_u32(meta_base + (Int64(2) * nexp64 + e64) * Int64(4), tile_start)
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def scatter_multi_cta_kernel(
            self,
            mIds,
            mMeta,
            mPartial,
            mInverse,
            num_slots,
            num_experts,
            expert_offset,
            slots_per_tile,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)

            smem_ptr = cute.arch.alloc_smem(Uint8, self.max_experts * 4, alignment=128)
            s_count_u32 = Uint32(smem_ptr.toint())

            ids_base = mIds.iterator.toint()
            meta_base = mMeta.iterator.toint()
            part_base = mPartial.iterator.toint()
            inv_base = mInverse.iterator.toint()

            cute.arch.griddepcontrol_wait()
            # Release quant/gather grid onto spare SMs while scatter tiles write inverse[].
            cute.arch.griddepcontrol_launch_dependents()

            if tidx < num_experts:
                e64 = Int64(tidx)
                p_start = ld_global_s32(meta_base + e64 * Int64(4))
                t_off = ld_global_s32(
                    part_base + (Int64(bidx) * Int64(num_experts) + e64) * Int64(4)
                )
                _st_shared_s32(s_count_u32 + Uint32(tidx * Int32(4)), p_start + t_off)
            cute.arch.barrier()

            lane_mask = (Uint32(1) << Uint32(lane_id)) - Uint32(1)
            num_slots64 = Int64(num_slots)
            t_start = Int64(bidx) * Int64(slots_per_tile)
            t_end = t_start + Int64(slots_per_tile)
            s_idx = t_start + Int64(tidx)
            while s_idx < t_end:
                in_bounds = s_idx < num_slots64
                raw_e = Int32(-1)
                e = Int32(-1)
                if in_bounds:
                    raw_e = ld_global_s32(ids_base + s_idx * Int64(4))
                    e = raw_e - expert_offset
                valid = in_bounds & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
                key = Int32(-1)
                if valid:
                    key = e
                peers = _match_any_sync_s32(key)
                leader = _ctz_u32(peers)
                rank = _popc_u32(peers & lane_mask)
                cnt_w = _popc_u32(peers)
                base = Int32(0)
                if valid & (lane_id == leader):
                    base = _smem_atomic_add_s32(s_count_u32, e, cnt_w)
                base = _shfl_idx_s32(base, leader)
                if in_bounds:
                    dst_val = Int32(-1)
                    if valid:
                        dst_val = base + rank
                    st_global_u32(inv_base + s_idx * Int64(4), dst_val)
                s_idx = s_idx + Int64(self.sort_threads)

        @cute.kernel
        def fused_quant_gather_kernel(
            self,
            mX,
            mInverse,
            mA1,
            mA1Scale,
            num_tokens,
            hidden,
            top_k,
            stride_ask,
        ):
            bidx, bidy, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            half_id = lane_id >> Int32(4)
            half_lane = lane_id & Int32(15)

            x_base = mX.iterator.toint()
            inv_base = mInverse.iterator.toint()
            a1_base = mA1.iterator.toint()
            a1s_base = mA1Scale.iterator.toint()

            k_blocks = hidden >> Int32(7)
            k4 = bidy
            k_b0 = k4 * Int32(4)
            k_p0 = k_b0 + half_id
            k_p1 = k_b0 + Int32(2) + half_id

            hidden64 = Int64(hidden)
            row_bytes_x = hidden64 * Int64(2)
            top_k64 = Int64(top_k)
            hl_x_off = Int64(half_lane * 16)
            hl_q_off = Int64(half_lane * 8)
            p0_x_off = Int64(k_p0 * 256) + hl_x_off
            p1_x_off = Int64(k_p1 * 256) + hl_x_off
            p0_q_off = Int64(k_p0 * 128) + hl_q_off
            p1_q_off = Int64(k_p1 * 128) + hl_q_off
            s_col_byte = Int64(k4) * stride_ask * Int64(4)
            zero_f = Float32(0.0)

            num_tokens64 = Int64(num_tokens)
            tok_stride = Int64(grid_x) * Int64(4)
            waited = Int32(0)
            tok = Int64(bidx) * Int64(4) + Int64(warp_id)

            # Hoist CTA-uniform k4 full-chunk branch outside the persistent token loop.
            if (k_b0 + Int32(3)) < k_blocks:
                while tok < num_tokens64:
                    x_row = x_base + tok * row_bytes_x
                    inv_row = inv_base + tok * top_k64 * Int64(4)

                    # Prefetch both 128-bit pairs upfront (16 lanes x 8 BF16 = 128 elems/block).
                    xa0, xa1, xa2, xa3 = ld_global_v4_u32(x_row + p0_x_off)
                    xb0, xb1, xb2, xb3 = ld_global_v4_u32(x_row + p1_x_off)

                    va0, va1 = unpack_bf16x2(xa0)
                    va2, va3 = unpack_bf16x2(xa1)
                    va4, va5 = unpack_bf16x2(xa2)
                    va6, va7 = unpack_bf16x2(xa3)
                    qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                        va0, va1, va2, va3, va4, va5, va6, va7
                    )

                    vb0, vb1 = unpack_bf16x2(xb0)
                    vb2, vb3 = unpack_bf16x2(xb1)
                    vb4, vb5 = unpack_bf16x2(xb2)
                    vb6, vb7 = unpack_bf16x2(xb3)
                    qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                        vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7
                    )

                    eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                    eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                    packed = eb_p0 | (eb1 << Int32(8)) | (eb_p1 << Int32(16)) | (eb3 << Int32(24))

                    if waited == Int32(0):
                        if const_expr(self.sort_mode > 0):
                            cute.arch.griddepcontrol_wait()
                        waited = Int32(1)

                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                        if dst >= Int64(0):
                            dst_row = a1_base + dst * hidden64
                            _st_global_v2_u32(dst_row + p0_q_off, qa_lo, qa_hi)
                            _st_global_v2_u32(dst_row + p1_q_off, qb_lo, qb_hi)
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, packed)
                        k_idx = k_idx + Int32(1)
                    tok = tok + tok_stride
            else:
                # Tail path for hidden not divisible by 512 (e.g., H=256, 384, 640).
                has_p1_any = (k_b0 + Int32(2)) < k_blocks
                while tok < num_tokens64:
                    x_row = x_base + tok * row_bytes_x
                    inv_row = inv_base + tok * top_k64 * Int64(4)

                    va0, va1, va2, va3 = zero_f, zero_f, zero_f, zero_f
                    va4, va5, va6, va7 = zero_f, zero_f, zero_f, zero_f
                    if k_p0 < k_blocks:
                        xa0, xa1, xa2, xa3 = ld_global_v4_u32(x_row + p0_x_off)
                        va0, va1 = unpack_bf16x2(xa0)
                        va2, va3 = unpack_bf16x2(xa1)
                        va4, va5 = unpack_bf16x2(xa2)
                        va6, va7 = unpack_bf16x2(xa3)
                    qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                        va0, va1, va2, va3, va4, va5, va6, va7
                    )
                    if k_p0 >= k_blocks:
                        eb_p0 = Int32(0)

                    qb_lo = Uint32(0)
                    qb_hi = Uint32(0)
                    eb_p1 = Int32(0)
                    if has_p1_any:
                        vb0, vb1, vb2, vb3 = zero_f, zero_f, zero_f, zero_f
                        vb4, vb5, vb6, vb7 = zero_f, zero_f, zero_f, zero_f
                        if k_p1 < k_blocks:
                            xb0, xb1, xb2, xb3 = ld_global_v4_u32(x_row + p1_x_off)
                            vb0, vb1 = unpack_bf16x2(xb0)
                            vb2, vb3 = unpack_bf16x2(xb1)
                            vb4, vb5 = unpack_bf16x2(xb2)
                            vb6, vb7 = unpack_bf16x2(xb3)
                        qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                            vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7
                        )
                        if k_p1 >= k_blocks:
                            eb_p1 = Int32(0)

                    eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                    eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                    packed = eb_p0 | (eb1 << Int32(8)) | (eb_p1 << Int32(16)) | (eb3 << Int32(24))

                    if waited == Int32(0):
                        if const_expr(self.sort_mode > 0):
                            cute.arch.griddepcontrol_wait()
                        waited = Int32(1)

                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                        if dst >= Int64(0):
                            dst_row = a1_base + dst * hidden64
                            if k_p0 < k_blocks:
                                _st_global_v2_u32(dst_row + p0_q_off, qa_lo, qa_hi)
                            if k_p1 < k_blocks:
                                _st_global_v2_u32(dst_row + p1_q_off, qb_lo, qb_hi)
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, packed)
                        k_idx = k_idx + Int32(1)
                    tok = tok + tok_stride
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def gather_prequant_kernel(
            self,
            mX,
            mXScale,
            mInverse,
            mA1,
            mA1Scale,
            num_tokens,
            hidden,
            top_k,
            stride_xsm,
            stride_xsk,
            stride_ask,
        ):
            bidx, bidy, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)

            x_base = mX.iterator.toint()
            xs_base = mXScale.iterator.toint()
            inv_base = mInverse.iterator.toint()
            a1_base = mA1.iterator.toint()
            a1s_base = mA1Scale.iterator.toint()

            k_blocks = hidden >> Int32(7)
            k4 = bidy
            k_b0 = k4 * Int32(4)
            hidden64 = Int64(hidden)
            top_k64 = Int64(top_k)
            chunk_off = Int64(k4 * 512)
            lane_v4_off = Int64(lane_id * 16)
            lane_u32_off = Int64(lane_id * 4)
            xs_k_byte = Int64(k4) * stride_xsk * Int64(4)
            s_col_byte = Int64(k4) * stride_ask * Int64(4)

            num_tokens64 = Int64(num_tokens)
            tok_stride = Int64(grid_x) * Int64(4)
            waited = Int32(0)
            tok = Int64(bidx) * Int64(4) + Int64(warp_id)

            if (k_b0 + Int32(4)) <= k_blocks:
                chunk_lane_off = chunk_off + lane_v4_off
                while tok < num_tokens64:
                    x_row = x_base + tok * hidden64
                    inv_row = inv_base + tok * top_k64 * Int64(4)
                    s_val = Int32(0)
                    if lane_id == Int32(0):
                        s_val = ld_global_s32(xs_base + tok * stride_xsm * Int64(4) + xs_k_byte)
                    u0, u1, u2, u3 = ld_global_v4_u32(x_row + chunk_lane_off)
                    if waited == Int32(0):
                        if const_expr(self.sort_mode > 0):
                            cute.arch.griddepcontrol_wait()
                        waited = Int32(1)
                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                        if dst >= Int64(0):
                            st_global_v4_u32(
                                a1_base + dst * hidden64 + chunk_lane_off,
                                u0,
                                u1,
                                u2,
                                u3,
                            )
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, s_val)
                        k_idx = k_idx + Int32(1)
                    tok = tok + tok_stride
            else:
                k_b1 = k_b0 + Int32(1)
                k_b2 = k_b0 + Int32(2)
                while tok < num_tokens64:
                    x_row = x_base + tok * hidden64
                    inv_row = inv_base + tok * top_k64 * Int64(4)
                    s_val = Int32(0)
                    if lane_id == Int32(0):
                        s_val = ld_global_s32(xs_base + tok * stride_xsm * Int64(4) + xs_k_byte)
                    u0 = Uint32(0)
                    u1 = Uint32(0)
                    u2 = Uint32(0)
                    if k_b0 < k_blocks:
                        u0 = Uint32(ld_global_s32(x_row + Int64(k_b0 * 128) + lane_u32_off))
                    if k_b1 < k_blocks:
                        u1 = Uint32(ld_global_s32(x_row + Int64(k_b1 * 128) + lane_u32_off))
                    if k_b2 < k_blocks:
                        u2 = Uint32(ld_global_s32(x_row + Int64(k_b2 * 128) + lane_u32_off))
                    if waited == Int32(0):
                        if const_expr(self.sort_mode > 0):
                            cute.arch.griddepcontrol_wait()
                        waited = Int32(1)
                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                        if dst >= Int64(0):
                            dst_q_base = a1_base + dst * hidden64 + lane_u32_off
                            if k_b0 < k_blocks:
                                st_global_u32(dst_q_base + Int64(k_b0 * 128), u0)
                            if k_b1 < k_blocks:
                                st_global_u32(dst_q_base + Int64(k_b1 * 128), u1)
                            if k_b2 < k_blocks:
                                st_global_u32(dst_q_base + Int64(k_b2 * 128), u2)
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, s_val)
                        k_idx = k_idx + Int32(1)
                    tok = tok + tok_stride
            cute.arch.griddepcontrol_launch_dependents()

    class _Fp8MoeSwiGLUQuantRunner:
        """Zero-SMEM 100%-occupancy half-warp v4.u32 SwiGLU + packed INT32 UE8M0 quant kernel."""

        def __init__(self):
            self.threads = 128  # 4 warps = _SWQ_BLOCK_M rows per tile (16 CTAs/SM = 64 warps/SM)

        @cute.jit
        def __call__(
            self,
            mGateUp,
            mMeta,
            mA2,
            mA2Scale,
            intermediate,
            num_experts,
            stride_ask,
            grid_ctas,
            stream,
        ):
            self.kernel(
                mGateUp,
                mMeta,
                mA2,
                mA2Scale,
                intermediate,
                num_experts,
                stride_ask,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mGateUp,
            mMeta,
            mA2,
            mA2Scale,
            intermediate,
            num_experts,
            stride_ask,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            half_id = lane_id >> Int32(4)
            half_lane = lane_id & Int32(15)

            gu_base = mGateUp.iterator.toint()
            meta_base = mMeta.iterator.toint()
            a2_base = mA2.iterator.toint()
            a2s_base = mA2Scale.iterator.toint()

            # Read total_tiles before griddepcontrol_wait (meta is ready from sort before GEMM1).
            total_tiles = ld_global_s32(meta_base + Int64(3 * num_experts) * Int64(4))

            inter_blocks = intermediate >> Int32(7)
            s_cols = (inter_blocks + Int32(3)) >> Int32(2)
            inter64 = Int64(intermediate)
            gu_row_bytes = inter64 * Int64(4)  # 2 * intermediate * sizeof(bf16)
            up_byte_off = inter64 * Int64(2)
            hl_bf16_off = Int64(half_lane * 16)
            hl_q_off = Int64(half_lane * 8)
            cu_off = Int32(2) * num_experts
            zero_u = Uint32(0)

            waited = Int32(0)
            tile = bidx
            while tile < total_tiles:
                # L1-cached uniform binary search for e: cu[e] <= tile < cu[e + 1].
                lo = Int32(0)
                hi = num_experts
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    c_mid = ld_global_s32(meta_base + Int64(cu_off + mid) * Int64(4))
                    if c_mid <= tile:
                        lo = mid
                    else:
                        hi = mid

                e_start = ld_global_s32(meta_base + Int64(lo) * Int64(4))
                e_end = ld_global_s32(meta_base + Int64(num_experts + lo) * Int64(4))
                e_tile0 = ld_global_s32(meta_base + Int64(cu_off + lo) * Int64(4))

                # Wait for GEMM1 completion only right before reading GateUp (hides first search!).
                if waited == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)

                row = Int64(e_start) + Int64((tile - e_tile0) * Int32(_SWQ_BLOCK_M) + warp_id)
                if row < Int64(e_end):
                    gu_row = gu_base + row * gu_row_bytes
                    q_row = a2_base + row * inter64
                    k4 = Int32(0)
                    while k4 < s_cols:
                        k_b0 = k4 * Int32(4)
                        k_p0 = k_b0 + half_id
                        k_p1 = k_b0 + Int32(2) + half_id
                        if (k_b0 + Int32(3)) < inter_blocks:
                            # Prefetch all 4 128-bit loads (512 gate + 512 up BF16) upfront.
                            p0_g_off = Int64(k_p0 * 256) + hl_bf16_off
                            p1_g_off = Int64(k_p1 * 256) + hl_bf16_off
                            ga0, ga1, ga2, ga3 = ld_global_v4_u32(gu_row + p0_g_off)
                            ua0, ua1, ua2, ua3 = ld_global_v4_u32(gu_row + up_byte_off + p0_g_off)
                            gb0, gb1, gb2, gb3 = ld_global_v4_u32(gu_row + p1_g_off)
                            ub0, ub1, ub2, ub3 = ld_global_v4_u32(gu_row + up_byte_off + p1_g_off)

                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_bf16_x8(
                                ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3
                            )
                            qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p0 * 128) + hl_q_off, qa_lo, qa_hi)

                            yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_bf16_x8(
                                gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3
                            )
                            qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p1 * 128) + hl_q_off, qb_lo, qb_hi)

                            eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                            eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                            if lane_id == Int32(0):
                                packed = (
                                    eb_p0
                                    | (eb1 << Int32(8))
                                    | (eb_p1 << Int32(16))
                                    | (eb3 << Int32(24))
                                )
                                st_global_u32(
                                    a2s_base + (row + Int64(k4) * stride_ask) * Int64(4),
                                    packed,
                                )
                        else:
                            # Tail path for intermediate not divisible by 512 (e.g., I=128, 256, 640).
                            ga0, ga1, ga2, ga3 = zero_u, zero_u, zero_u, zero_u
                            ua0, ua1, ua2, ua3 = zero_u, zero_u, zero_u, zero_u
                            if k_p0 < inter_blocks:
                                p0_g_off = Int64(k_p0 * 256) + hl_bf16_off
                                ga0, ga1, ga2, ga3 = ld_global_v4_u32(gu_row + p0_g_off)
                                ua0, ua1, ua2, ua3 = ld_global_v4_u32(
                                    gu_row + up_byte_off + p0_g_off
                                )
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_bf16_x8(
                                ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3
                            )
                            qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7
                            )
                            if k_p0 < inter_blocks:
                                _st_global_v2_u32(q_row + Int64(k_p0 * 128) + hl_q_off, qa_lo, qa_hi)
                            else:
                                eb_p0 = Int32(0)

                            eb_p1 = Int32(0)
                            if (k_b0 + Int32(2)) < inter_blocks:
                                gb0, gb1, gb2, gb3 = zero_u, zero_u, zero_u, zero_u
                                ub0, ub1, ub2, ub3 = zero_u, zero_u, zero_u, zero_u
                                if k_p1 < inter_blocks:
                                    p1_g_off = Int64(k_p1 * 256) + hl_bf16_off
                                    gb0, gb1, gb2, gb3 = ld_global_v4_u32(gu_row + p1_g_off)
                                    ub0, ub1, ub2, ub3 = ld_global_v4_u32(
                                        gu_row + up_byte_off + p1_g_off
                                    )
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3
                                )
                                qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7
                                )
                                if k_p1 < inter_blocks:
                                    _st_global_v2_u32(q_row + Int64(k_p1 * 128) + hl_q_off, qb_lo, qb_hi)
                                else:
                                    eb_p1 = Int32(0)

                            eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                            eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                            if lane_id == Int32(0):
                                packed = (
                                    eb_p0
                                    | (eb1 << Int32(8))
                                    | (eb_p1 << Int32(16))
                                    | (eb3 << Int32(24))
                                )
                                st_global_u32(
                                    a2s_base + (row + Int64(k4) * stride_ask) * Int64(4),
                                    packed,
                                )
                        k4 = k4 + Int32(1)
                tile = tile + grid_x
            cute.arch.griddepcontrol_launch_dependents()

    class _Fp8MoeCombineK8Runner:
        """128-bit vectorized PDL-overlapped 0-ULP K=8 slot combine (exact ``_wcomb_k8`` tree)."""

        def __init__(self):
            self.threads = 256  # 256 * 8 BF16 = 2048 elements per pass

        @cute.jit
        def __call__(
            self,
            mOut2,
            mInverse,
            mWeights,
            mOut,
            num_tokens,
            hidden,
            grid_ctas,
            stream,
        ):
            self.kernel(
                mOut2,
                mInverse,
                mWeights,
                mOut,
                num_tokens,
                hidden,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mOut2,
            mInverse,
            mWeights,
            mOut,
            num_tokens,
            hidden,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()

            out2_base = mOut2.iterator.toint()
            inv_base = mInverse.iterator.toint()
            w_base = mWeights.iterator.toint()
            out_base = mOut.iterator.toint()

            hidden64 = Int64(hidden)
            row_bytes = hidden64 * Int64(2)
            num_tokens64 = Int64(num_tokens)
            grid_x64 = Int64(grid_x)
            zero_f = Float32(0.0)
            zero_u = Uint32(0)

            waited = Int32(0)
            tok = Int64(bidx)
            while tok < num_tokens64:
                ib = inv_base + tok * Int64(32)
                wb = w_base + tok * Int64(32)
                i0 = Int64(ld_global_s32(ib + Int64(0)))
                i1 = Int64(ld_global_s32(ib + Int64(4)))
                i2 = Int64(ld_global_s32(ib + Int64(8)))
                i3 = Int64(ld_global_s32(ib + Int64(12)))
                i4 = Int64(ld_global_s32(ib + Int64(16)))
                i5 = Int64(ld_global_s32(ib + Int64(20)))
                i6 = Int64(ld_global_s32(ib + Int64(24)))
                i7 = Int64(ld_global_s32(ib + Int64(28)))

                w0 = zero_f
                if i0 >= Int64(0):
                    w0 = ld_global_f32(wb + Int64(0))
                w1 = zero_f
                if i1 >= Int64(0):
                    w1 = ld_global_f32(wb + Int64(4))
                w2 = zero_f
                if i2 >= Int64(0):
                    w2 = ld_global_f32(wb + Int64(8))
                w3 = zero_f
                if i3 >= Int64(0):
                    w3 = ld_global_f32(wb + Int64(12))
                w4 = zero_f
                if i4 >= Int64(0):
                    w4 = ld_global_f32(wb + Int64(16))
                w5 = zero_f
                if i5 >= Int64(0):
                    w5 = ld_global_f32(wb + Int64(20))
                w6 = zero_f
                if i6 >= Int64(0):
                    w6 = ld_global_f32(wb + Int64(24))
                w7 = zero_f
                if i7 >= Int64(0):
                    w7 = ld_global_f32(wb + Int64(28))

                # Wait for GEMM2 only right before reading out2[].
                if waited == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)

                r0 = out2_base + i0 * row_bytes
                r1 = out2_base + i1 * row_bytes
                r2 = out2_base + i2 * row_bytes
                r3 = out2_base + i3 * row_bytes
                r4 = out2_base + i4 * row_bytes
                r5 = out2_base + i5 * row_bytes
                r6 = out2_base + i6 * row_bytes
                r7 = out2_base + i7 * row_bytes
                out_row = out_base + tok * row_bytes

                col = tidx * Int32(8)
                while col < hidden:
                    c_byte = Int64(col) * Int64(2)

                    # Prefetch pairs (0, 4) and (1, 5) upfront for 2x gather MLP.
                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                    if i0 >= Int64(0):
                        a0, a1, a2, a3 = ld_global_v4_u32(r0 + c_byte)
                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                    if i4 >= Int64(0):
                        b0, b1, b2, b3 = ld_global_v4_u32(r4 + c_byte)
                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                    if i1 >= Int64(0):
                        c0, c1, c2, c3 = ld_global_v4_u32(r1 + c_byte)
                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                    if i5 >= Int64(0):
                        d0, d1, d2, d3 = ld_global_v4_u32(r5 + c_byte)

                    # Compute pair (0, 4) while (1, 5) completes; prefetch (2, 6).
                    x0, x1 = unpack_bf16x2(a0)
                    x2, x3 = unpack_bf16x2(a1)
                    x4, x5 = unpack_bf16x2(a2)
                    x6, x7 = unpack_bf16x2(a3)
                    y0, y1 = unpack_bf16x2(b0)
                    y2, y3 = unpack_bf16x2(b1)
                    y4, y5 = unpack_bf16x2(b2)
                    y6, y7 = unpack_bf16x2(b3)
                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                    if i2 >= Int64(0):
                        a0, a1, a2, a3 = ld_global_v4_u32(r2 + c_byte)
                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                    if i6 >= Int64(0):
                        b0, b1, b2, b3 = ld_global_v4_u32(r6 + c_byte)
                    t0 = add_rn(mul_rn(x0, w0), mul_rn(y0, w4))
                    t1 = add_rn(mul_rn(x1, w0), mul_rn(y1, w4))
                    t2 = add_rn(mul_rn(x2, w0), mul_rn(y2, w4))
                    t3 = add_rn(mul_rn(x3, w0), mul_rn(y3, w4))
                    t4 = add_rn(mul_rn(x4, w0), mul_rn(y4, w4))
                    t5 = add_rn(mul_rn(x5, w0), mul_rn(y5, w4))
                    t6 = add_rn(mul_rn(x6, w0), mul_rn(y6, w4))
                    t7 = add_rn(mul_rn(x7, w0), mul_rn(y7, w4))

                    # Compute pair (1, 5) while (2, 6) completes; prefetch (3, 7).
                    x0, x1 = unpack_bf16x2(c0)
                    x2, x3 = unpack_bf16x2(c1)
                    x4, x5 = unpack_bf16x2(c2)
                    x6, x7 = unpack_bf16x2(c3)
                    y0, y1 = unpack_bf16x2(d0)
                    y2, y3 = unpack_bf16x2(d1)
                    y4, y5 = unpack_bf16x2(d2)
                    y6, y7 = unpack_bf16x2(d3)
                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                    if i3 >= Int64(0):
                        c0, c1, c2, c3 = ld_global_v4_u32(r3 + c_byte)
                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                    if i7 >= Int64(0):
                        d0, d1, d2, d3 = ld_global_v4_u32(r7 + c_byte)
                    t0 = add_rn(t0, add_rn(mul_rn(x0, w1), mul_rn(y0, w5)))
                    t1 = add_rn(t1, add_rn(mul_rn(x1, w1), mul_rn(y1, w5)))
                    t2 = add_rn(t2, add_rn(mul_rn(x2, w1), mul_rn(y2, w5)))
                    t3 = add_rn(t3, add_rn(mul_rn(x3, w1), mul_rn(y3, w5)))
                    t4 = add_rn(t4, add_rn(mul_rn(x4, w1), mul_rn(y4, w5)))
                    t5 = add_rn(t5, add_rn(mul_rn(x5, w1), mul_rn(y5, w5)))
                    t6 = add_rn(t6, add_rn(mul_rn(x6, w1), mul_rn(y6, w5)))
                    t7 = add_rn(t7, add_rn(mul_rn(x7, w1), mul_rn(y7, w5)))

                    # Compute pair (2, 6).
                    x0, x1 = unpack_bf16x2(a0)
                    x2, x3 = unpack_bf16x2(a1)
                    x4, x5 = unpack_bf16x2(a2)
                    x6, x7 = unpack_bf16x2(a3)
                    y0, y1 = unpack_bf16x2(b0)
                    y2, y3 = unpack_bf16x2(b1)
                    y4, y5 = unpack_bf16x2(b2)
                    y6, y7 = unpack_bf16x2(b3)
                    t0 = add_rn(t0, add_rn(mul_rn(x0, w2), mul_rn(y0, w6)))
                    t1 = add_rn(t1, add_rn(mul_rn(x1, w2), mul_rn(y1, w6)))
                    t2 = add_rn(t2, add_rn(mul_rn(x2, w2), mul_rn(y2, w6)))
                    t3 = add_rn(t3, add_rn(mul_rn(x3, w2), mul_rn(y3, w6)))
                    t4 = add_rn(t4, add_rn(mul_rn(x4, w2), mul_rn(y4, w6)))
                    t5 = add_rn(t5, add_rn(mul_rn(x5, w2), mul_rn(y5, w6)))
                    t6 = add_rn(t6, add_rn(mul_rn(x6, w2), mul_rn(y6, w6)))
                    t7 = add_rn(t7, add_rn(mul_rn(x7, w2), mul_rn(y7, w6)))

                    # Compute pair (3, 7).
                    x0, x1 = unpack_bf16x2(c0)
                    x2, x3 = unpack_bf16x2(c1)
                    x4, x5 = unpack_bf16x2(c2)
                    x6, x7 = unpack_bf16x2(c3)
                    y0, y1 = unpack_bf16x2(d0)
                    y2, y3 = unpack_bf16x2(d1)
                    y4, y5 = unpack_bf16x2(d2)
                    y6, y7 = unpack_bf16x2(d3)
                    t0 = add_rn(t0, add_rn(mul_rn(x0, w3), mul_rn(y0, w7)))
                    t1 = add_rn(t1, add_rn(mul_rn(x1, w3), mul_rn(y1, w7)))
                    t2 = add_rn(t2, add_rn(mul_rn(x2, w3), mul_rn(y2, w7)))
                    t3 = add_rn(t3, add_rn(mul_rn(x3, w3), mul_rn(y3, w7)))
                    t4 = add_rn(t4, add_rn(mul_rn(x4, w3), mul_rn(y4, w7)))
                    t5 = add_rn(t5, add_rn(mul_rn(x5, w3), mul_rn(y5, w7)))
                    t6 = add_rn(t6, add_rn(mul_rn(x6, w3), mul_rn(y6, w7)))
                    t7 = add_rn(t7, add_rn(mul_rn(x7, w3), mul_rn(y7, w7)))

                    # Canonicalize -0.0 -> +0.0 to match _wcomb_k8_1d_kernel bit-for-bit.
                    if t0 == zero_f:
                        t0 = zero_f
                    if t1 == zero_f:
                        t1 = zero_f
                    if t2 == zero_f:
                        t2 = zero_f
                    if t3 == zero_f:
                        t3 = zero_f
                    if t4 == zero_f:
                        t4 = zero_f
                    if t5 == zero_f:
                        t5 = zero_f
                    if t6 == zero_f:
                        t6 = zero_f
                    if t7 == zero_f:
                        t7 = zero_f

                    st_global_v4_u32(
                        out_row + c_byte,
                        pack_bf16x2(t0, t1),
                        pack_bf16x2(t2, t3),
                        pack_bf16x2(t4, t5),
                        pack_bf16x2(t6, t7),
                    )
                    col = col + Int32(self.threads * 8)
                tok = tok + grid_x64

    class _Fp8MoeSwiGLUQuantFc1Runner:
        """Training variant of ``_Fp8MoeSwiGLUQuantRunner`` that also compacts & b16x2-interleaves ``fc1``."""

        def __init__(self):
            self.threads = 128

        @cute.jit
        def __call__(
            self,
            mGateUp,
            mMeta,
            mCu,
            mA2,
            mA2Scale,
            mFc1,
            intermediate,
            num_experts,
            stride_ask,
            grid_ctas,
            stream,
        ):
            self.kernel(
                mGateUp,
                mMeta,
                mCu,
                mA2,
                mA2Scale,
                mFc1,
                intermediate,
                num_experts,
                stride_ask,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mGateUp,
            mMeta,
            mCu,
            mA2,
            mA2Scale,
            mFc1,
            intermediate,
            num_experts,
            stride_ask,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            half_id = lane_id >> Int32(4)
            half_lane = lane_id & Int32(15)

            gu_base = mGateUp.iterator.toint()
            meta_base = mMeta.iterator.toint()
            cu_base = mCu.iterator.toint()
            a2_base = mA2.iterator.toint()
            a2s_base = mA2Scale.iterator.toint()
            fc1_base = mFc1.iterator.toint()

            # Read total_tiles before griddepcontrol_wait (meta & cu are ready before GEMM1).
            total_tiles = ld_global_s32(meta_base + Int64(3 * num_experts) * Int64(4))

            inter_blocks = intermediate >> Int32(7)
            s_cols = (inter_blocks + Int32(3)) >> Int32(2)
            inter64 = Int64(intermediate)
            gu_row_bytes = inter64 * Int64(4)
            up_byte_off = inter64 * Int64(2)
            hl_bf16_off = Int64(half_lane * 16)
            hl_q_off = Int64(half_lane * 8)
            hl_fc1_off = Int64(half_lane * 32)
            cu_off = Int32(2) * num_experts
            zero_u = Uint32(0)

            waited = Int32(0)
            tile = bidx
            while tile < total_tiles:
                lo = Int32(0)
                hi = num_experts
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    c_mid = ld_global_s32(meta_base + Int64(cu_off + mid) * Int64(4))
                    if c_mid <= tile:
                        lo = mid
                    else:
                        hi = mid

                e_start = ld_global_s32(meta_base + Int64(lo) * Int64(4))
                e_end = ld_global_s32(meta_base + Int64(num_experts + lo) * Int64(4))
                e_tile0 = ld_global_s32(meta_base + Int64(cu_off + lo) * Int64(4))
                c_start = ld_global_s32(cu_base + Int64(lo) * Int64(4))

                if waited == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)

                row_in_e = Int64((tile - e_tile0) * Int32(_SWQ_BLOCK_M) + warp_id)
                row = Int64(e_start) + row_in_e
                if row < Int64(e_end):
                    compact_row = Int64(c_start) + row_in_e
                    gu_row = gu_base + row * gu_row_bytes
                    q_row = a2_base + row * inter64
                    fc1_row = fc1_base + compact_row * gu_row_bytes
                    k4 = Int32(0)
                    while k4 < s_cols:
                        k_b0 = k4 * Int32(4)
                        k_p0 = k_b0 + half_id
                        k_p1 = k_b0 + Int32(2) + half_id
                        if (k_b0 + Int32(3)) < inter_blocks:
                            p0_g_off = Int64(k_p0 * 256) + hl_bf16_off
                            p1_g_off = Int64(k_p1 * 256) + hl_bf16_off
                            ga0, ga1, ga2, ga3 = ld_global_v4_u32(gu_row + p0_g_off)
                            ua0, ua1, ua2, ua3 = ld_global_v4_u32(gu_row + up_byte_off + p0_g_off)
                            gb0, gb1, gb2, gb3 = ld_global_v4_u32(gu_row + p1_g_off)
                            ub0, ub1, ub2, ub3 = ld_global_v4_u32(gu_row + up_byte_off + p1_g_off)

                            # Store b16x2-interleaved [g0, u0, g1, u1, ...] for QuACK backward.
                            p0_fc1_addr = fc1_row + Int64(k_p0 * 512) + hl_fc1_off
                            i0, i1 = _interleave_bf16x2_u32(ga0, ua0)
                            i2, i3 = _interleave_bf16x2_u32(ga1, ua1)
                            st_global_v4_u32(p0_fc1_addr, i0, i1, i2, i3)
                            i0, i1 = _interleave_bf16x2_u32(ga2, ua2)
                            i2, i3 = _interleave_bf16x2_u32(ga3, ua3)
                            st_global_v4_u32(p0_fc1_addr + Int64(16), i0, i1, i2, i3)

                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_bf16_x8(
                                ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3
                            )
                            qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p0 * 128) + hl_q_off, qa_lo, qa_hi)

                            p1_fc1_addr = fc1_row + Int64(k_p1 * 512) + hl_fc1_off
                            i0, i1 = _interleave_bf16x2_u32(gb0, ub0)
                            i2, i3 = _interleave_bf16x2_u32(gb1, ub1)
                            st_global_v4_u32(p1_fc1_addr, i0, i1, i2, i3)
                            i0, i1 = _interleave_bf16x2_u32(gb2, ub2)
                            i2, i3 = _interleave_bf16x2_u32(gb3, ub3)
                            st_global_v4_u32(p1_fc1_addr + Int64(16), i0, i1, i2, i3)

                            yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_bf16_x8(
                                gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3
                            )
                            qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p1 * 128) + hl_q_off, qb_lo, qb_hi)

                            eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                            eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                            if lane_id == Int32(0):
                                packed = (
                                    eb_p0
                                    | (eb1 << Int32(8))
                                    | (eb_p1 << Int32(16))
                                    | (eb3 << Int32(24))
                                )
                                st_global_u32(
                                    a2s_base + (row + Int64(k4) * stride_ask) * Int64(4),
                                    packed,
                                )
                        else:
                            ga0, ga1, ga2, ga3 = zero_u, zero_u, zero_u, zero_u
                            ua0, ua1, ua2, ua3 = zero_u, zero_u, zero_u, zero_u
                            if k_p0 < inter_blocks:
                                p0_g_off = Int64(k_p0 * 256) + hl_bf16_off
                                ga0, ga1, ga2, ga3 = ld_global_v4_u32(gu_row + p0_g_off)
                                ua0, ua1, ua2, ua3 = ld_global_v4_u32(
                                    gu_row + up_byte_off + p0_g_off
                                )
                                p0_fc1_addr = fc1_row + Int64(k_p0 * 512) + hl_fc1_off
                                i0, i1 = _interleave_bf16x2_u32(ga0, ua0)
                                i2, i3 = _interleave_bf16x2_u32(ga1, ua1)
                                st_global_v4_u32(p0_fc1_addr, i0, i1, i2, i3)
                                i0, i1 = _interleave_bf16x2_u32(ga2, ua2)
                                i2, i3 = _interleave_bf16x2_u32(ga3, ua3)
                                st_global_v4_u32(p0_fc1_addr + Int64(16), i0, i1, i2, i3)
                            ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_bf16_x8(
                                ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3
                            )
                            qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7
                            )
                            if k_p0 < inter_blocks:
                                _st_global_v2_u32(q_row + Int64(k_p0 * 128) + hl_q_off, qa_lo, qa_hi)
                            else:
                                eb_p0 = Int32(0)

                            eb_p1 = Int32(0)
                            if (k_b0 + Int32(2)) < inter_blocks:
                                gb0, gb1, gb2, gb3 = zero_u, zero_u, zero_u, zero_u
                                ub0, ub1, ub2, ub3 = zero_u, zero_u, zero_u, zero_u
                                if k_p1 < inter_blocks:
                                    p1_g_off = Int64(k_p1 * 256) + hl_bf16_off
                                    gb0, gb1, gb2, gb3 = ld_global_v4_u32(gu_row + p1_g_off)
                                    ub0, ub1, ub2, ub3 = ld_global_v4_u32(
                                        gu_row + up_byte_off + p1_g_off
                                    )
                                    p1_fc1_addr = fc1_row + Int64(k_p1 * 512) + hl_fc1_off
                                    i0, i1 = _interleave_bf16x2_u32(gb0, ub0)
                                    i2, i3 = _interleave_bf16x2_u32(gb1, ub1)
                                    st_global_v4_u32(p1_fc1_addr, i0, i1, i2, i3)
                                    i0, i1 = _interleave_bf16x2_u32(gb2, ub2)
                                    i2, i3 = _interleave_bf16x2_u32(gb3, ub3)
                                    st_global_v4_u32(p1_fc1_addr + Int64(16), i0, i1, i2, i3)
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3
                                )
                                qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7
                                )
                                if k_p1 < inter_blocks:
                                    _st_global_v2_u32(q_row + Int64(k_p1 * 128) + hl_q_off, qb_lo, qb_hi)
                                else:
                                    eb_p1 = Int32(0)

                            eb1 = _shfl_idx_s32(eb_p0, Int32(16))
                            eb3 = _shfl_idx_s32(eb_p1, Int32(16))
                            if lane_id == Int32(0):
                                packed = (
                                    eb_p0
                                    | (eb1 << Int32(8))
                                    | (eb_p1 << Int32(16))
                                    | (eb3 << Int32(24))
                                )
                                st_global_u32(
                                    a2s_base + (row + Int64(k4) * stride_ask) * Int64(4),
                                    packed,
                                )
                        k4 = k4 + Int32(1)
                tile = tile + grid_x
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _pair_wsum_x8(a0, a1, a2, a3, wa, b0, b1, b2, b3, wb):
        """Exact 0-ULP weighted sum of one BF16x8 slot pair."""
        x0, x1 = unpack_bf16x2(a0)
        x2, x3 = unpack_bf16x2(a1)
        x4, x5 = unpack_bf16x2(a2)
        x6, x7 = unpack_bf16x2(a3)
        y0, y1 = unpack_bf16x2(b0)
        y2, y3 = unpack_bf16x2(b1)
        y4, y5 = unpack_bf16x2(b2)
        y6, y7 = unpack_bf16x2(b3)
        return (
            add_rn(mul_rn(x0, wa), mul_rn(y0, wb)),
            add_rn(mul_rn(x1, wa), mul_rn(y1, wb)),
            add_rn(mul_rn(x2, wa), mul_rn(y2, wb)),
            add_rn(mul_rn(x3, wa), mul_rn(y3, wb)),
            add_rn(mul_rn(x4, wa), mul_rn(y4, wb)),
            add_rn(mul_rn(x5, wa), mul_rn(y5, wb)),
            add_rn(mul_rn(x6, wa), mul_rn(y6, wb)),
            add_rn(mul_rn(x7, wa), mul_rn(y7, wb)),
        )

    class _Fp8MoeCombineK10Runner:
        """128-bit vectorized 2D PDL-overlapped 0-ULP K=10 slot combine (exact ``_wcomb_k10`` tree)."""

        def __init__(self):
            self.threads = 160  # 5 warps * 8 BF16 = 1280 elems/tile (exact 2 tiles for H=2560)

        @cute.jit
        def __call__(
            self,
            mOut2,
            mInverse,
            mWeights,
            mOut,
            num_tokens,
            hidden,
            grid_ctas,
            stream,
        ):
            tile_h = Int32(self.threads * 8)
            h_tiles = (hidden + tile_h - Int32(1)) // tile_h
            self.kernel(
                mOut2,
                mInverse,
                mWeights,
                mOut,
                num_tokens,
                hidden,
            ).launch(
                grid=(grid_ctas, h_tiles, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mOut2,
            mInverse,
            mWeights,
            mOut,
            num_tokens,
            hidden,
        ):
            bidx, bidy, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()

            col = bidy * Int32(self.threads * 8) + tidx * Int32(8)
            if col < hidden:
                out2_base = mOut2.iterator.toint()
                inv_base = mInverse.iterator.toint()
                w_base = mWeights.iterator.toint()
                out_base = mOut.iterator.toint()

                row_bytes = Int64(hidden) * Int64(2)
                c_byte = Int64(col) * Int64(2)
                out2_col = out2_base + c_byte
                out_col = out_base + c_byte
                num_tokens64 = Int64(num_tokens)
                grid_x64 = Int64(grid_x)
                zero_f = Float32(0.0)
                zero_u = Uint32(0)

                waited = Int32(0)
                tok = Int64(bidx)
                while tok < num_tokens64:
                    ib = inv_base + tok * Int64(40)
                    wb = w_base + tok * Int64(40)
                    i0 = ld_global_s32(ib + Int64(0))
                    i1 = ld_global_s32(ib + Int64(4))
                    i2 = ld_global_s32(ib + Int64(8))
                    i3 = ld_global_s32(ib + Int64(12))
                    i4 = ld_global_s32(ib + Int64(16))
                    i5 = ld_global_s32(ib + Int64(20))
                    i6 = ld_global_s32(ib + Int64(24))
                    i7 = ld_global_s32(ib + Int64(28))
                    i8 = ld_global_s32(ib + Int64(32))
                    i9 = ld_global_s32(ib + Int64(36))

                    # Sign bit of bitwise-AND is 1 iff ALL slots are negative (-1).
                    if (i0 & i1 & i2 & i3 & i4 & i5 & i6 & i7 & i8 & i9) >= Int32(0):
                        if waited == Int32(0):
                            cute.arch.griddepcontrol_wait()
                            waited = Int32(1)

                        # Prefetch pairs (0, 4) and (1, 5) upfront for 4x gather MLP.
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w0 = zero_f
                        if i0 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_v4_u32(out2_col + Int64(i0) * row_bytes)
                            w0 = ld_global_f32(wb + Int64(0))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w4 = zero_f
                        if i4 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_v4_u32(out2_col + Int64(i4) * row_bytes)
                            w4 = ld_global_f32(wb + Int64(16))
                        c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                        w1 = zero_f
                        if i1 >= Int32(0):
                            c0, c1, c2, c3 = ld_global_v4_u32(out2_col + Int64(i1) * row_bytes)
                            w1 = ld_global_f32(wb + Int64(4))
                        d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                        w5 = zero_f
                        if i5 >= Int32(0):
                            d0, d1, d2, d3 = ld_global_v4_u32(out2_col + Int64(i5) * row_bytes)
                            w5 = ld_global_f32(wb + Int64(20))

                        # Compute pair (0, 4); prefetch (2, 6).
                        t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                        t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                        if (i0 & i4) >= Int32(0):
                            t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(
                                a0, a1, a2, a3, w0, b0, b1, b2, b3, w4
                            )
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w2 = zero_f
                        if i2 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_v4_u32(out2_col + Int64(i2) * row_bytes)
                            w2 = ld_global_f32(wb + Int64(8))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w6 = zero_f
                        if i6 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_v4_u32(out2_col + Int64(i6) * row_bytes)
                            w6 = ld_global_f32(wb + Int64(24))

                        # Compute pair (1, 5) -> q0 = (0+4) + (1+5); prefetch (3, 7).
                        if (i1 & i5) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                            )
                            t0 = add_rn(t0, p0)
                            t1 = add_rn(t1, p1)
                            t2 = add_rn(t2, p2)
                            t3 = add_rn(t3, p3)
                            t4 = add_rn(t4, p4)
                            t5 = add_rn(t5, p5)
                            t6 = add_rn(t6, p6)
                            t7 = add_rn(t7, p7)
                        c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                        w3 = zero_f
                        if i3 >= Int32(0):
                            c0, c1, c2, c3 = ld_global_v4_u32(out2_col + Int64(i3) * row_bytes)
                            w3 = ld_global_f32(wb + Int64(12))
                        d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                        w7 = zero_f
                        if i7 >= Int32(0):
                            d0, d1, d2, d3 = ld_global_v4_u32(out2_col + Int64(i7) * row_bytes)
                            w7 = ld_global_f32(wb + Int64(28))

                        # Compute q1 = (2+6) + (3+7) in exact _wcomb_k10 tree; prefetch (8, 9).
                        s0, s1, s2, s3 = zero_f, zero_f, zero_f, zero_f
                        s4, s5, s6, s7 = zero_f, zero_f, zero_f, zero_f
                        if (i2 & i6) >= Int32(0):
                            s0, s1, s2, s3, s4, s5, s6, s7 = _pair_wsum_x8(
                                a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                            )
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w8 = zero_f
                        if i8 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_v4_u32(out2_col + Int64(i8) * row_bytes)
                            w8 = ld_global_f32(wb + Int64(32))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w9 = zero_f
                        if i9 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_v4_u32(out2_col + Int64(i9) * row_bytes)
                            w9 = ld_global_f32(wb + Int64(36))
                        if (i3 & i7) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                            )
                            s0 = add_rn(s0, p0)
                            s1 = add_rn(s1, p1)
                            s2 = add_rn(s2, p2)
                            s3 = add_rn(s3, p3)
                            s4 = add_rn(s4, p4)
                            s5 = add_rn(s5, p5)
                            s6 = add_rn(s6, p6)
                            s7 = add_rn(s7, p7)
                        if (i2 & i6 & i3 & i7) >= Int32(0):
                            t0 = add_rn(t0, s0)
                            t1 = add_rn(t1, s1)
                            t2 = add_rn(t2, s2)
                            t3 = add_rn(t3, s3)
                            t4 = add_rn(t4, s4)
                            t5 = add_rn(t5, s5)
                            t6 = add_rn(t6, s6)
                            t7 = add_rn(t7, s7)

                        # Compute (8, 9) -> total = (q0 + q1) + (8+9).
                        if (i8 & i9) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                                a0, a1, a2, a3, w8, b0, b1, b2, b3, w9
                            )
                            t0 = add_rn(t0, p0)
                            t1 = add_rn(t1, p1)
                            t2 = add_rn(t2, p2)
                            t3 = add_rn(t3, p3)
                            t4 = add_rn(t4, p4)
                            t5 = add_rn(t5, p5)
                            t6 = add_rn(t6, p6)
                            t7 = add_rn(t7, p7)

                        # Canonicalize -0.0 -> +0.0 via IEEE754 RN add(+0.0) (branchless, exact).
                        st_global_v4_u32(
                            out_col + tok * row_bytes,
                            pack_bf16x2(add_rn(t0, zero_f), add_rn(t1, zero_f)),
                            pack_bf16x2(add_rn(t2, zero_f), add_rn(t3, zero_f)),
                            pack_bf16x2(add_rn(t4, zero_f), add_rn(t5, zero_f)),
                            pack_bf16x2(add_rn(t6, zero_f), add_rn(t7, zero_f)),
                        )
                    else:
                        st_global_v4_u32(
                            out_col + tok * row_bytes, zero_u, zero_u, zero_u, zero_u
                        )
                    tok = tok + grid_x64

    _CUTE_CLS_HOLDER[0] = (
        _Fp8MoePrepA1Runner,
        _Fp8MoeSwiGLUQuantRunner,
        _Fp8MoeCombineK8Runner,
        _Fp8MoeSwiGLUQuantFc1Runner,
        _Fp8MoeCombineK10Runner,
    )
    return _CUTE_CLS_HOLDER[0]


def _cute_source_files() -> tuple[Path, ...]:
    here = Path(__file__).resolve()
    common_dir = here.parent.parent
    return (
        here,
        common_dir / "cute_ptx_math.py",
        common_dir / "cute_ptx_mem.py",
    )


def _get_prep_a1_runner(*, use_prequant: bool, sort_mode: int) -> Any:
    key = ("fp8_moe_prep_a1_v3", bool(use_prequant), int(sort_mode))
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            prep_cls = _build_cute_classes()[0]
            i32 = cutlass.Int32
            i64 = cutlass.Int64
            fp8 = cutlass.Float8E4M3FN
            bf16 = cutlass.BFloat16
            ns_s, mt_s, pt_s, m_s, h_s, mp_s, sc_s = [cute.sym_int() for _ in range(7)]
            xsm_s, xsc_s = cute.sym_int(), cute.sym_int()
            sxm_s, sxk_s, sa_s = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
            x_dtype = fp8 if use_prequant else bf16
            return cute.compile(
                prep_cls(use_prequant=use_prequant, sort_mode=sort_mode),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (pt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(x_dtype, (m_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (xsm_s, xsc_s), stride=(sxm_s, sxk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, sc_s), stride=(1, sa_s), assumed_align=4),
                i32(128),
                i32(1024),
                i32(2048),
                i32(8),
                i32(256),
                i32(0),
                i32(16),
                i32(8),
                i32(512),
                i64(1),
                i64(128),
                i64(4096),
                i32(128),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_swiglu_quant_runner() -> Any:
    key = ("fp8_moe_swq_v3",)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            swq_cls = _build_cute_classes()[1]
            i32 = cutlass.Int32
            i64 = cutlass.Int64
            fp8 = cutlass.Float8E4M3FN
            bf16 = cutlass.BFloat16
            mp_s, two_i_s, i_s, mt_s, sc_s = [cute.sym_int() for _ in range(5)]
            sa_s = cute.sym_int64()
            return cute.compile(
                swq_cls(),
                cute.runtime.make_fake_tensor(bf16, (mp_s, two_i_s), stride=(two_i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, sc_s), stride=(1, sa_s), assumed_align=4),
                i32(512),
                i32(256),
                i64(4096),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_swiglu_quant_fc1_runner() -> Any:
    key = ("fp8_moe_swq_fc1_v2",)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            swq_fc1_cls = _build_cute_classes()[3]
            i32 = cutlass.Int32
            i64 = cutlass.Int64
            fp8 = cutlass.Float8E4M3FN
            bf16 = cutlass.BFloat16
            mp_s, two_i_s, i_s, mt_s, cu_s, sc_s, nr_s = [cute.sym_int() for _ in range(7)]
            sa_s = cute.sym_int64()
            return cute.compile(
                swq_fc1_cls(),
                cute.runtime.make_fake_tensor(bf16, (mp_s, two_i_s), stride=(two_i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (cu_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, sc_s), stride=(1, sa_s), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (nr_s, two_i_s), stride=(two_i_s, 1), assumed_align=16),
                i32(512),
                i32(256),
                i64(4096),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_combine_k8_runner() -> Any:
    key = ("fp8_moe_combine_k8_v2",)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            comb_cls = _build_cute_classes()[2]
            i32 = cutlass.Int32
            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            mp_s, m_s, h_s, ns_s = [cute.sym_int() for _ in range(4)]
            return cute.compile(
                comb_cls(),
                cute.runtime.make_fake_tensor(bf16, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(f32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (m_s, h_s), stride=(h_s, 1), assumed_align=16),
                i32(128),
                i32(2048),
                i32(128),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_combine_k10_runner() -> Any:
    key = ("fp8_moe_combine_k10_v2",)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            comb_cls = _build_cute_classes()[4]
            i32 = cutlass.Int32
            bf16 = cutlass.BFloat16
            f32 = cutlass.Float32
            mp_s, m_s, h_s, ns_s = [cute.sym_int() for _ in range(4)]
            return cute.compile(
                comb_cls(),
                cute.runtime.make_fake_tensor(bf16, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(f32, (ns_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (m_s, h_s), stride=(h_s, 1), assumed_align=16),
                i32(128),
                i32(2560),
                i32(128),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _triton_multi_cta_sort_meta(
    ids_contig: torch.Tensor,
    num_route_slots: int,
    num_local_experts: int,
    *,
    expert_offset: int,
    align: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-CTA Triton sort for ``num_route_slots > 32768`` or ``E > 512`` (320K+ safe)."""
    dev = ids_contig.device
    slots_per_block = 512
    n_tiles = triton.cdiv(num_route_slots, slots_per_block)
    e_pow2 = max(2, triton.next_power_of_2(num_local_experts))

    partial_sum = torch.empty((num_local_experts, n_tiles), dtype=torch.int32, device=dev)
    counts = torch.empty((num_local_experts,), dtype=torch.int32, device=dev)
    meta = torch.empty((3 * num_local_experts + 1,), dtype=torch.int32, device=dev)
    inverse = torch.empty((num_route_slots,), dtype=torch.int32, device=dev)

    block_scan = min(max(32, triton.next_power_of_2(n_tiles)), 1024)
    sm100_fwd_sort_hist_kernel[(n_tiles,)](
        ids_contig,
        partial_sum,
        num_route_slots,
        n_tiles,
        SLOTS_PER_TILE=slots_per_block,
        E=num_local_experts,
        E_POW2=e_pow2,
        EXPERT_OFFSET=expert_offset,
        num_warps=8,
    )
    gemma4_fwd_sort_scan_experts_kernel[(num_local_experts,)](
        partial_sum,
        counts,
        n_tiles,
        BLOCK_M=block_scan,
        num_warps=4,
    )
    _fp8_moe_padded_psum_and_swq_cu_kernel[(1,)](
        counts,
        meta,
        NUM_EXPERTS=num_local_experts,
        E_POW2=e_pow2,
        ALIGN=align,
        SWQ_BM=_SWQ_BLOCK_M,
        num_warps=4,
    )
    _fp8_moe_scatter_indices_only_kernel[(n_tiles,)](
        ids_contig,
        partial_sum,
        meta[:num_local_experts],
        inverse,
        num_route_slots,
        n_tiles,
        E=num_local_experts,
        SLOTS_PER_BLOCK=slots_per_block,
        EXPERT_OFFSET=expert_offset,
        num_warps=4,
    )
    return meta, inverse


def fp8_moe_prepare_expert_weights(
    w13: Any,
    w2: Any,
    *,
    use_ue8m0: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Quantize (or adapt VeOmni ``FP8ExpertWeight``) ``w13`` and ``w2`` for DeepGEMM MoE."""
    prepared: list[tuple[torch.Tensor, torch.Tensor]] = []
    for weight in (w13, w2):
        if hasattr(weight, "qdata") and hasattr(weight, "scale"):
            prepared.append(
                prepare_fp8_weight_for_deepgemm(weight.qdata, weight.scale, use_ue8m0=use_ue8m0)
            )
        elif isinstance(weight, torch.Tensor):
            prepared.append(
                fp8_quantize_weight_128x128(
                    weight,
                    use_ue8m0=use_ue8m0,
                    round_bf16=True,
                    transform_for_deepgemm=True,
                )
            )
        else:
            raise TypeError(f"Unsupported expert weight type {type(weight)!r}")
    return prepared[0], prepared[1]


def _validate_fp8_moe_common(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool,
    caller_name: str,
) -> tuple[torch.device, int, int, int, int, int]:
    """Validate common SM100 FP8 MoE inputs and return ``(dev, M, H, E_local, I, top_k)``."""
    dev = hidden.device
    if not hidden.is_cuda or not is_sm100(dev):
        raise RuntimeError(f"{caller_name} requires SM100 CUDA tensors")
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if hidden.ndim != 2 or topk_ids.ndim != 2 or topk_ids.shape[0] != hidden.shape[0]:
        raise ValueError("Expected matching 2D hidden [M, H] and topk_ids [M, K]")

    num_tokens, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
    num_local_experts, two_i, k1 = map(int, w13_fp8.shape)
    intermediate = two_i // 2
    if k1 != hidden_dim or tuple(w2_fp8.shape) != (num_local_experts, hidden_dim, intermediate):
        raise ValueError(
            f"Incompatible FP8 MoE shapes: hidden={tuple(hidden.shape)}, "
            f"w13={tuple(w13_fp8.shape)}, w2={tuple(w2_fp8.shape)}"
        )
    if hidden_dim % FP8_BLOCK_SIZE != 0 or intermediate % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP8 MoE requires H and I multiples of 128, got H={hidden_dim}, I={intermediate}"
        )
    top_k = int(topk_ids.shape[1])
    return dev, num_tokens, hidden_dim, num_local_experts, intermediate, top_k


def _validate_fp8_prequant_x(
    prequant_x: tuple[torch.Tensor, torch.Tensor],
    num_tokens: int,
    hidden_dim: int,
    a1_s_cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_fp8, x_scale = prequant_x
    if (
        x_fp8.shape != (num_tokens, hidden_dim)
        or x_fp8.dtype is not torch.float8_e4m3fn
        or x_scale.shape != (num_tokens, a1_s_cols)
        or x_scale.dtype is not torch.int32
    ):
        raise ValueError(
            f"Incompatible prequant_x shapes/dtypes: expected ({(num_tokens, hidden_dim)} fp8, "
            f"{(num_tokens, a1_s_cols)} int32), got ({tuple(x_fp8.shape)} {x_fp8.dtype}, "
            f"{tuple(x_scale.shape)} {x_scale.dtype})"
        )
    return x_fp8, x_scale


def _sm100_fp8_swiglu_moe_grouped_core(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    dev: torch.device,
    num_tokens: int,
    hidden_dim: int,
    num_local_experts: int,
    intermediate: int,
    top_k: int,
    expert_offset: int,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None,
    capture_state: bool,
    hidden_bf16: torch.Tensor | None,
    num_total_experts: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """Run Steps 1..4 of SM100 FP8 MoE: sort/quant/gather -> GEMM1 -> SwiGLU+quant -> GEMM2."""
    two_i = 2 * intermediate
    num_route_slots = num_tokens * top_k
    a1_s_cols = (hidden_dim // FP8_BLOCK_SIZE + 3) // 4
    a2_s_cols = (intermediate // FP8_BLOCK_SIZE + 3) // 4

    use_prequant = prequant_x is not None
    if prequant_x is not None:
        x_fp8, x_scale = _validate_fp8_prequant_x(prequant_x, num_tokens, hidden_dim, a1_s_cols)
        x_src = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        x_s_arg = x_scale
        x_sm_stride = int(x_scale.stride(0))
        x_sk_stride = int(x_scale.stride(1))
    else:
        if hidden.dtype is torch.bfloat16:
            x_src = (
                hidden_bf16
                if hidden_bf16 is not None
                else (hidden if hidden.is_contiguous() else hidden.contiguous())
            )
            x_s_arg = None
            x_sm_stride = 0
            x_sk_stride = 0
        else:
            x_fp8, x_scale = fp8_quantize_act_1x128(hidden, use_ue8m0=True, pack_ue8m0=True)
            use_prequant = True
            x_src = x_fp8
            x_s_arg = x_scale
            x_sm_stride = int(x_scale.stride(0))
            x_sk_stride = int(x_scale.stride(1))

    ids_contig = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )

    align = _select_fp8_moe_alignment(
        num_route_slots,
        num_local_experts,
        expert_offset=expert_offset,
        num_total_experts=num_total_experts,
    )
    max_active_experts = min(num_local_experts, num_route_slots)
    m_padded = _align_up(num_route_slots + max_active_experts * (align - 1), align)

    num_sms = _arch_sm_count(dev)
    dg_grouped_gemm, dg_get_align, dg_set_align, dg_get_pdl, dg_set_pdl = _get_deep_gemm_api()

    grid_a1 = max(1, min((num_tokens + 3) // 4, max(1, (16 * num_sms) // max(a1_s_cols, 1))))
    meta_len = 3 * num_local_experts + 1
    use_cute_sort = num_local_experts <= _SORT_MAX_EXPERTS
    if use_cute_sort:
        if num_route_slots <= _SORT_1CTA_MAX_SLOTS:
            sort_mode = 1
            n_tiles = 1
            slots_per_tile = 512
            ws_i32_elems = meta_len + num_route_slots
        else:
            sort_mode = 2
            n_tiles = min(
                _SORT_MULTI_MAX_TILES,
                (num_route_slots + _SORT_MULTI_TILE_SLOTS - 1) // _SORT_MULTI_TILE_SLOTS,
            )
            slots_per_tile = ((math.ceil(num_route_slots / n_tiles) + 511) // 512) * 512
            part_len = n_tiles * num_local_experts
            ws_i32_elems = meta_len + num_route_slots + part_len
    else:
        sort_mode = 0
        n_tiles = 1
        slots_per_tile = 512
        ws_i32_elems = 0

    # Allocate minimal caching-allocator buffers directly (avoids ~30us Python view/slice churn)
    # and alias strictly non-overlapping lifetimes via zero-copy as_strided views:
    # - a2_fp8 aliases a1_fp8 (written after swq griddepcontrol_wait -> GEMM1 exit).
    # - gate_up aliases out2 when 2*I <= H (read before GEMM2 cudaGridDependencySynchronize).
    out2 = torch.empty((m_padded, hidden_dim), dtype=torch.bfloat16, device=dev)
    if two_i <= hidden_dim:
        gate_up = out2.as_strided((m_padded, two_i), (two_i, 1))
    else:
        gate_up = torch.empty((m_padded, two_i), dtype=torch.bfloat16, device=dev)
    a1_fp8 = torch.empty((m_padded, hidden_dim), dtype=torch.float8_e4m3fn, device=dev)
    if intermediate <= hidden_dim:
        a2_fp8 = a1_fp8.as_strided((m_padded, intermediate), (intermediate, 1))
    else:
        a2_fp8 = torch.empty((m_padded, intermediate), dtype=torch.float8_e4m3fn, device=dev)
    a1_scale = torch.empty_strided((m_padded, a1_s_cols), (1, m_padded), dtype=torch.int32, device=dev)
    a2_scale = torch.empty_strided((m_padded, a2_s_cols), (1, m_padded), dtype=torch.int32, device=dev)

    if use_cute_sort:
        ws_i32 = torch.empty((ws_i32_elems,), dtype=torch.int32, device=dev)
        meta = ws_i32[:meta_len]
        if sort_mode == 1:
            inv_flat = ws_i32[meta_len:]
            partial = meta
        else:
            inv_flat = ws_i32[meta_len : meta_len + num_route_slots]
            partial = ws_i32[meta_len + num_route_slots :]
        prep_runner = _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    else:
        meta, inv_flat = _triton_multi_cta_sort_meta(
            ids_contig,
            num_route_slots,
            num_local_experts,
            expert_offset=expert_offset,
            align=align,
        )
        partial = meta
        prep_runner = _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=0)

    # 1. Single TVM-FFI call: Sort (1-CTA or Multi-CTA) + PDL-overlapped Fused Quant/Gather A1.
    prep_runner(
        ids_contig.view(-1),
        meta,
        inv_flat,
        partial,
        x_src,
        x_s_arg if use_prequant else a1_scale,
        a1_fp8,
        a1_scale,
        num_tokens,
        num_route_slots,
        hidden_dim,
        top_k,
        num_local_experts,
        expert_offset,
        align,
        n_tiles,
        slots_per_tile,
        x_sm_stride,
        x_sk_stride,
        m_padded,
        grid_a1,
    )

    cu: torch.Tensor | None = None
    fc1_compact: torch.Tensor | None = None
    if capture_state:
        # 1b. Compute unpadded cu[E + 1] before GEMM1 so swq_fc1_runner compacts fc1 in one pass.
        cu = torch.empty((num_local_experts + 1,), dtype=torch.int32, device=dev)
        e_pow2 = max(2, triton.next_power_of_2(num_local_experts))
        _fp8_moe_meta_to_cu_kernel[(1,)](
            meta,
            cu,
            NUM_EXPERTS=num_local_experts,
            E_POW2=e_pow2,
            num_warps=4,
        )
        fc1_compact = torch.empty((num_route_slots, two_i), dtype=torch.bfloat16, device=dev)

    expert_ends = meta[num_local_experts : 2 * num_local_experts]

    max_swq_tiles = num_route_slots // _SWQ_BLOCK_M + max_active_experts
    grid_swq = max(1, min(max_swq_tiles, 16 * num_sms))
    swq_runner = _get_swiglu_quant_fc1_runner() if capture_state else _get_swiglu_quant_runner()
    ensure_zero_padding = align <= 16

    prev_align = dg_get_align()
    prev_pdl = dg_get_pdl()
    if prev_align != align:
        dg_set_align(align)
    if not prev_pdl:
        dg_set_pdl(True)
    try:
        # 2. GEMM1: [m_padded, H] x [E, 2I, H]^T -> [m_padded, 2I] BF16.
        dg_grouped_gemm(
            (a1_fp8, a1_scale),
            (w13_fp8, w13_scale),
            gate_up,
            expert_ends,
            compiled_dims="nk",
            disable_ue8m0_cast=False,
            use_psum_layout=True,
            ensure_zero_padding=ensure_zero_padding,
        )
        # 3. Zero-SMEM 100%-occupancy SwiGLU + packed UE8M0 quant (+ optional compact fc1).
        if capture_state:
            swq_runner(
                gate_up,
                meta,
                cu,
                a2_fp8,
                a2_scale,
                fc1_compact,
                intermediate,
                num_local_experts,
                m_padded,
                grid_swq,
            )
            del gate_up
        else:
            swq_runner(
                gate_up,
                meta,
                a2_fp8,
                a2_scale,
                intermediate,
                num_local_experts,
                m_padded,
                grid_swq,
            )
        # 4. GEMM2: [m_padded, I] x [E, H, I]^T -> [m_padded, H] BF16.
        dg_grouped_gemm(
            (a2_fp8, a2_scale),
            (w2_fp8, w2_scale),
            out2,
            expert_ends,
            compiled_dims="nk",
            disable_ue8m0_cast=False,
            use_psum_layout=True,
            ensure_zero_padding=ensure_zero_padding,
        )
    finally:
        if prev_align != align:
            dg_set_align(prev_align)
        if not prev_pdl:
            dg_set_pdl(prev_pdl)

    del a1_fp8, a2_fp8, a1_scale, a2_scale
    return out2, inv_flat, meta, cu, fc1_compact, ids_contig, num_sms


def _sm100_fp8_swiglu_moe_forward_impl(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool,
    expert_offset: int,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None,
    capture_state: bool,
    w13_bf16: torch.Tensor | None,
    w2_bf16: torch.Tensor | None,
    caller_name: str,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_total_experts: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[Any]]:
    """Shared SM100 FP8 W8A8 SwiGLU MoE forward engine (inference or backward-state capture)."""
    dev, num_tokens, hidden_dim, num_local_experts, intermediate, top_k = _validate_fp8_moe_common(
        hidden,
        w13_fp8,
        w2_fp8,
        topk_ids,
        use_ue8m0=use_ue8m0,
        caller_name=caller_name,
    )
    if topk_weights.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("Expected 2D topk_weights matching topk_ids shape")
    if out is not None and (
        out.shape != (num_tokens, hidden_dim)
        or out.dtype is not torch.bfloat16
        or out.device != dev
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"{caller_name} out must be contiguous BF16 {(num_tokens, hidden_dim)} on {dev}"
        )

    leaves = _validate_ep_tree_combine_args(
        ep_tree_leaves,
        shared_leaves,
        m=num_tokens,
        hidden=hidden_dim,
        top_k=top_k,
        num_experts=num_local_experts,
        expert_offset=expert_offset,
        device=dev,
        dtype=torch.bfloat16,
        require_cuda=True,
    )

    two_i = 2 * intermediate
    num_route_slots = num_tokens * top_k

    if not capture_state:
        if num_tokens == 0:
            return (
                out
                if out is not None
                else torch.empty((0, hidden_dim), dtype=torch.bfloat16, device=dev)
            )
        if num_route_slots == 0:
            if out is not None:
                out.zero_()
                return out
            return torch.zeros((num_tokens, hidden_dim), dtype=torch.bfloat16, device=dev)
        hidden_bf16 = None
    else:
        hidden_bf16 = (
            hidden
            if (hidden.dtype is torch.bfloat16 and hidden.is_contiguous())
            else hidden.to(torch.bfloat16).contiguous()
        )
        if num_tokens == 0 or num_route_slots == 0:
            weights_f32_empty = (
                topk_weights
                if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
                else topk_weights.to(torch.float32).contiguous()
            )
            if out is not None:
                if num_tokens > 0:
                    out.zero_()
                out_empty = out
            else:
                out_empty = (
                    torch.empty((0, hidden_dim), dtype=torch.bfloat16, device=dev)
                    if num_tokens == 0
                    else torch.zeros((num_tokens, hidden_dim), dtype=torch.bfloat16, device=dev)
                )
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
            state: list[Any] = [
                hidden_bf16,
                w13_bf16,
                w2_bf16,
                weights_f32_empty,
                torch.empty((0, two_i), dtype=torch.bfloat16, device=dev),
                torch.zeros((num_local_experts + 1,), dtype=torch.int32, device=dev),
                empty_i32,
                empty_i32,
                empty_i32,
                torch.empty((0,), dtype=torch.float32, device=dev),
                expert_offset,
            ]
            return out_empty, state

    weights_f32 = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()

    def _run_on_dev() -> torch.Tensor | tuple[torch.Tensor, list[Any]]:
        small_m_sched = (
            select_fp8_small_m_schedule(
                num_tokens,
                num_local_experts,
                top_k,
                expert_offset=expert_offset,
                num_total_experts=num_total_experts,
            )
            if not capture_state
            else None
        )
        use_small_m = small_m_sched is not None and supports_fp8_small_m_cute(
            hidden_dim,
            intermediate,
            num_local_experts,
            num_route_slots,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            dev,
        )
        if use_small_m:
            if prequant_x is not None:
                a1_s_cols = (hidden_dim // FP8_BLOCK_SIZE + 3) // 4
                _validate_fp8_prequant_x(prequant_x, num_tokens, hidden_dim, a1_s_cols)
            ids_contig = (
                topk_ids
                if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            out2, inv_flat = sm100_fp8_small_m_routed_cute(
                hidden,
                w13_fp8,
                w13_scale,
                w2_fp8,
                w2_scale,
                ids_contig,
                expert_offset=expert_offset,
                num_total_experts=num_total_experts,
                prequant_x=prequant_x,
                routed_out=None,
                zero_invalid_routed=False,
                schedule_override=small_m_sched,
            )
            meta = None
            cu = None
            fc1_compact = None
            num_sms = _arch_sm_count(dev)
        else:
            out2, inv_flat, meta, cu, fc1_compact, ids_contig, num_sms = (
                _sm100_fp8_swiglu_moe_grouped_core(
                    hidden,
                    w13_fp8,
                    w13_scale,
                    w2_fp8,
                    w2_scale,
                    topk_ids,
                    dev=dev,
                    num_tokens=num_tokens,
                    hidden_dim=hidden_dim,
                    num_local_experts=num_local_experts,
                    intermediate=intermediate,
                    top_k=top_k,
                    expert_offset=expert_offset,
                    prequant_x=prequant_x,
                    capture_state=capture_state,
                    hidden_bf16=hidden_bf16,
                    num_total_experts=num_total_experts,
                )
            )

        # 5. Deterministic 0-ULP slot combine (128-bit CuTe TVM-FFI + PDL for K in {8, 10} w/o EP tree).
        if (top_k == 8 or top_k == 10) and leaves == 0 and shared_leaves is None:
            out_buf = (
                out
                if out is not None
                else torch.empty((num_tokens, hidden_dim), dtype=torch.bfloat16, device=dev)
            )
            if top_k == 10:
                comb_runner = _get_combine_k10_runner()
                h_tiles = (hidden_dim + 1279) // 1280
                grid_comb = min(num_tokens, max(1, (12 * num_sms) // max(h_tiles, 1)))
            else:
                comb_runner = _get_combine_k8_runner()
                grid_comb = min(num_tokens, 8 * num_sms)
            comb_runner(
                out2,
                inv_flat,
                weights_f32.view(-1),
                out_buf,
                num_tokens,
                hidden_dim,
                grid_comb,
            )
        else:
            out_buf = sm100_swiglu_moe_combine_slots(
                out2,
                weights_f32,
                ids_contig,
                num_local_experts,
                expert_offset=expert_offset,
                inverse=inv_flat.view(num_tokens, top_k),
                out=out,
                ep_tree_leaves=leaves,
                shared_leaves=shared_leaves,
            )

        if not capture_state:
            return out_buf

        del out2

        # 6. Build compact (rows, inverse_compact, sorted_scores) directly from (meta, inv_flat, cu).
        rows = torch.empty((num_route_slots,), dtype=torch.int32, device=dev)
        inverse_compact = torch.empty((num_route_slots,), dtype=torch.int32, device=dev)
        sorted_scores = torch.empty((num_route_slots,), dtype=torch.float32, device=dev)
        block_routes = 256
        _fp8_moe_build_compact_routes_kernel[(triton.cdiv(num_route_slots, block_routes),)](
            ids_contig.view(-1),
            inv_flat,
            weights_f32.view(-1),
            meta,
            cu,
            rows,
            inverse_compact,
            sorted_scores,
            num_route_slots,
            NUM_EXPERTS=num_local_experts,
            K_TOP=top_k,
            EXPERT_OFFSET=expert_offset,
            BLOCK=block_routes,
            num_warps=4,
        )

        state = [
            hidden_bf16,
            w13_bf16,
            w2_bf16,
            weights_f32,
            fc1_compact,
            cu,
            rows,
            rows,
            inverse_compact,
            sorted_scores,
            expert_offset,
        ]
        return out_buf, state

    if need_dev_ctx:
        with torch.cuda.device(dev):
            return _run_on_dev()
    return _run_on_dev()


def sm100_fp8_swiglu_moe_forward_routed(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    mask_invalid: bool = True,
    num_total_experts: int | None = None,
) -> torch.Tensor:
    """Compute per-slot uncombined BF16 FP8 W8A8 expert outputs ``[M, top_k, H]`` on SM100."""
    dev, num_tokens, hidden_dim, num_local_experts, intermediate, top_k = _validate_fp8_moe_common(
        hidden,
        w13_fp8,
        w2_fp8,
        topk_ids,
        use_ue8m0=use_ue8m0,
        caller_name="sm100_fp8_swiglu_moe_forward_routed",
    )
    expected_shape = (num_tokens, top_k, hidden_dim)
    if out is not None and (
        tuple(out.shape) != expected_shape
        or out.dtype is not torch.bfloat16
        or out.device != dev
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"sm100_fp8_swiglu_moe_forward_routed out must be contiguous BF16 {expected_shape} on {dev}"
        )
    if num_tokens == 0 or top_k == 0:
        return (
            out
            if out is not None
            else torch.empty(expected_shape, dtype=torch.bfloat16, device=dev)
        )

    dev_idx = dev.index
    need_dev_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()
    dev_ctx = torch.cuda.device(dev) if need_dev_ctx else contextlib.nullcontext()
    total_slots = num_tokens * top_k

    with dev_ctx:
        small_m_sched = select_fp8_small_m_schedule(
            num_tokens,
            num_local_experts,
            top_k,
            expert_offset=expert_offset,
            num_total_experts=num_total_experts,
        )
        if small_m_sched is not None and supports_fp8_small_m_cute(
            hidden_dim,
            intermediate,
            num_local_experts,
            total_slots,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            dev,
        ):
            ids_contig = (
                topk_ids
                if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            out_buf = (
                out
                if out is not None
                else torch.empty(expected_shape, dtype=torch.bfloat16, device=dev)
            )
            sm100_fp8_small_m_routed_cute(
                hidden,
                w13_fp8,
                w13_scale,
                w2_fp8,
                w2_scale,
                ids_contig,
                expert_offset=expert_offset,
                num_total_experts=num_total_experts,
                prequant_x=None,
                routed_out=out_buf.view(total_slots, hidden_dim),
                zero_invalid_routed=bool(mask_invalid),
                schedule_override=small_m_sched,
            )
            return out_buf

        out2, inv_flat, _, _, _, _, _ = _sm100_fp8_swiglu_moe_grouped_core(
            hidden,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_ids,
            dev=dev,
            num_tokens=num_tokens,
            hidden_dim=hidden_dim,
            num_local_experts=num_local_experts,
            intermediate=intermediate,
            top_k=top_k,
            expert_offset=expert_offset,
            prequant_x=None,
            capture_state=False,
            hidden_bf16=None,
            num_total_experts=num_total_experts,
        )
        out_buf = (
            out
            if out is not None
            else torch.empty(expected_shape, dtype=torch.bfloat16, device=dev)
        )
        block_h = min(1024, max(16, triton.next_power_of_2(hidden_dim)))
        _unsort_routed_rows_kernel[(total_slots, triton.cdiv(hidden_dim, block_h))](
            out2,
            inv_flat,
            out_buf.view(total_slots, hidden_dim),
            total_slots,
            hidden_dim,
            block_h,
            num_warps=4,
        )
        del out2
        return out_buf


def sm100_fp8_swiglu_moe_forward(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_total_experts: int | None = None,
) -> torch.Tensor:
    """Run batch-invariant SM100 FP8 W8A8 SwiGLU MoE forward via fused CuTe / DeepGEMM."""
    result = _sm100_fp8_swiglu_moe_forward_impl(
        hidden,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        topk_weights,
        topk_ids,
        use_ue8m0=use_ue8m0,
        expert_offset=expert_offset,
        prequant_x=prequant_x,
        capture_state=False,
        w13_bf16=None,
        w2_bf16=None,
        caller_name="sm100_fp8_swiglu_moe_forward",
        ep_tree_leaves=ep_tree_leaves,
        shared_leaves=shared_leaves,
        out=out,
        num_total_experts=num_total_experts,
    )
    assert isinstance(result, torch.Tensor)
    return result


def sm100_fp8_swiglu_moe_forward_with_state(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
    w13_bf16: torch.Tensor | None = None,
    w2_bf16: torch.Tensor | None = None,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    num_total_experts: int | None = None,
) -> tuple[torch.Tensor, list[Any]]:
    """Run batch-invariant SM100 FP8 W8A8 SwiGLU MoE forward and capture compact backward state.

    Produces the exact 0-ULP output of ``sm100_fp8_swiglu_moe_forward`` while
    emitting the 11-element ``state`` list consumed by
    ``sm100_swiglu_moe_backward_from_state`` (zero BF16 GEMM1 or sort recomputation
    in backward).
    """
    result = _sm100_fp8_swiglu_moe_forward_impl(
        hidden,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        topk_weights,
        topk_ids,
        use_ue8m0=use_ue8m0,
        expert_offset=expert_offset,
        prequant_x=prequant_x,
        capture_state=True,
        w13_bf16=w13_bf16,
        w2_bf16=w2_bf16,
        caller_name="sm100_fp8_swiglu_moe_forward_with_state",
        ep_tree_leaves=ep_tree_leaves,
        shared_leaves=shared_leaves,
        num_total_experts=num_total_experts,
    )
    assert isinstance(result, tuple)
    return result


class _Sm100Fp8MoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w13: Any,
        w2: Any,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        use_ue8m0: bool,
        expert_offset: int,
    ) -> torch.Tensor:
        w13_is_tensor = isinstance(w13, torch.Tensor)
        w2_is_tensor = isinstance(w2, torch.Tensor)
        if w13_is_tensor and w2_is_tensor:
            w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
            (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
                w13_b, w2_b, use_ue8m0=use_ue8m0
            )
            w13_dtype = w13.dtype
            w2_dtype = w2.dtype
        else:
            (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
                w13, w2, use_ue8m0=use_ue8m0
            )
            w13_b = (
                w13 if (w13_is_tensor and w13.dtype is torch.bfloat16)
                else (w13.to(torch.bfloat16) if w13_is_tensor else None)
            )
            w2_b = (
                w2 if (w2_is_tensor and w2.dtype is torch.bfloat16)
                else (w2.to(torch.bfloat16) if w2_is_tensor else None)
            )
            w13_dtype = w13.dtype if w13_is_tensor else torch.bfloat16
            w2_dtype = w2.dtype if w2_is_tensor else torch.bfloat16

        hidden_dim = int(hidden.shape[1])
        intermediate = int(w13_fp8.shape[1]) // 2
        top_k = int(topk_ids.shape[1])
        can_use_state = (
            hidden_dim >= 512
            and intermediate >= 256
            and (hidden_dim & 7) == 0
            and (intermediate & 7) == 0
            and top_k in (1, 2, 4, 8, 10)
        )
        ctx.expert_offset = expert_offset
        ctx.hidden_dtype = hidden.dtype
        ctx.w13_dtype = w13_dtype
        ctx.w2_dtype = w2_dtype
        ctx.weights_dtype = topk_weights.dtype
        ctx.raw_w13 = None if w13_is_tensor else w13
        ctx.raw_w2 = None if w2_is_tensor else w2

        if can_use_state:
            out, routed_state = sm100_fp8_swiglu_moe_forward_with_state(
                hidden,
                w13_fp8,
                w13_scale,
                w2_fp8,
                w2_scale,
                topk_weights,
                topk_ids,
                use_ue8m0=use_ue8m0,
                expert_offset=expert_offset,
                w13_bf16=w13_b,
                w2_bf16=w2_b,
            )
            ctx.use_state = True
            ctx.save_for_backward(
                routed_state[0],
                routed_state[1],
                routed_state[2],
                routed_state[3],
                routed_state[4],
                routed_state[5],
                routed_state[6],
                routed_state[8],
                routed_state[9],
            )
            return out

        out = sm100_fp8_swiglu_moe_forward(
            hidden,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights,
            topk_ids,
            use_ue8m0=use_ue8m0,
            expert_offset=expert_offset,
        )
        ctx.use_state = False
        ctx.save_for_backward(hidden, w13_b, w2_b, topk_weights, topk_ids)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        raw_w13 = ctx.raw_w13
        raw_w2 = ctx.raw_w2
        ctx.raw_w13 = None
        ctx.raw_w2 = None
        if not any(needs):
            return None, None, None, None, None, None, None

        # Bind CUDA primary context on PyTorch's autograd worker thread before
        # QuACK / CUTLASS Driver API queries (e.g., HardwareInfo).
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)

        grad_bf16 = (
            grad_output
            if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
            else grad_output.to(torch.bfloat16).contiguous()
        )
        if ctx.use_state:
            (
                hidden_bf16,
                w13_b,
                w2_b,
                weights_f32,
                fc1_compact,
                cu,
                rows,
                inverse_compact,
                sorted_scores,
            ) = ctx.saved_tensors
            if w13_b is None and raw_w13 is not None:
                w13_b = _dequant_fp8_weight_blocks(raw_w13.qdata, raw_w13.scale, dtype=torch.bfloat16)
            if w2_b is None and raw_w2 is not None:
                w2_b = _dequant_fp8_weight_blocks(raw_w2.qdata, raw_w2.scale, dtype=torch.bfloat16)
            routed_state = [
                hidden_bf16,
                w13_b,
                w2_b,
                weights_f32,
                fc1_compact,
                cu,
                rows,
                rows,
                inverse_compact,
                sorted_scores,
                ctx.expert_offset,
            ]
            del w13_b, w2_b
            dw_dtype = (
                torch.float32
                if (
                    (needs[1] and ctx.w13_dtype == torch.float32)
                    or (needs[2] and ctx.w2_dtype == torch.float32)
                )
                else torch.bfloat16
            )
            droute_dtype = (
                ctx.weights_dtype
                if ctx.weights_dtype in (torch.bfloat16, torch.float32)
                else torch.float32
            )
            grad_hidden, grad_w13, grad_w2, grad_weights = sm100_swiglu_moe_backward_from_state(
                routed_state,
                grad_bf16,
                needs=needs,
                dw_dtype=dw_dtype,
                droute_dtype=droute_dtype,
                release_state=True,
            )
        else:
            hidden, w13_b, w2_b, topk_weights, topk_ids = ctx.saved_tensors
            if w13_b is None and raw_w13 is not None:
                w13_b = _dequant_fp8_weight_blocks(raw_w13.qdata, raw_w13.scale, dtype=torch.bfloat16)
            if w2_b is None and raw_w2 is not None:
                w2_b = _dequant_fp8_weight_blocks(raw_w2.qdata, raw_w2.scale, dtype=torch.bfloat16)
            hidden_bf16 = (
                hidden
                if (hidden.dtype is torch.bfloat16 and hidden.is_contiguous())
                else hidden.to(torch.bfloat16).contiguous()
            )
            weights_f32 = (
                topk_weights
                if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
                else topk_weights.to(torch.float32).contiguous()
            )
            grad_hidden, grad_w13, grad_w2, grad_weights = sm100_swiglu_moe_backward(
                hidden_bf16,
                w13_b,
                w2_b,
                weights_f32,
                grad_bf16,
                topk_ids,
                needs=needs,
                dw13_dtype=ctx.w13_dtype,
                dw2_dtype=ctx.w2_dtype,
                direct_accumulation=True,
                expert_offset=ctx.expert_offset,
            )

        if grad_hidden is not None and grad_hidden.dtype is not ctx.hidden_dtype:
            grad_hidden = grad_hidden.to(ctx.hidden_dtype)
        if grad_w13 is not None and grad_w13.dtype is not ctx.w13_dtype:
            grad_w13 = grad_w13.to(ctx.w13_dtype)
        if grad_w2 is not None and grad_w2.dtype is not ctx.w2_dtype:
            grad_w2 = grad_w2.to(ctx.w2_dtype)
        if grad_weights is not None and grad_weights.dtype is not ctx.weights_dtype:
            grad_weights = grad_weights.to(ctx.weights_dtype)
        return grad_hidden, grad_w13, grad_w2, grad_weights, None, None, None


def sm100_fp8_swiglu_moe_autograd(
    hidden: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
) -> torch.Tensor:
    """Apply SM100 FP8 W8A8 MoE forward with STE BF16 backward."""
    requires_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (hidden, w13, w2, topk_weights)
    )
    if requires_grad:
        return _Sm100Fp8MoEFn.apply(
            hidden,
            w13,
            w2,
            topk_weights,
            topk_ids,
            use_ue8m0,
            expert_offset,
        )
    (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
        w13, w2, use_ue8m0=use_ue8m0
    )
    return sm100_fp8_swiglu_moe_forward(
        hidden,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        topk_weights,
        topk_ids,
        use_ue8m0=use_ue8m0,
        expert_offset=expert_offset,
    )


__all__ = [
    "fp8_moe_prepare_expert_weights",
    "sm100_fp8_swiglu_moe_autograd",
    "sm100_fp8_swiglu_moe_forward",
    "sm100_fp8_swiglu_moe_forward_routed",
    "sm100_fp8_swiglu_moe_forward_with_state",
]
