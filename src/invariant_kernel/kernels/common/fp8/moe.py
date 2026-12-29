# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 FP8 W8A8 SwiGLU MoE forward (DeepGEMM grouped) and BF16 STE backward."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
import threading
from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import cute_arch_tag, cute_compile_options, is_sm100, is_sm103, sm_count as _arch_sm_count
from ..cute_aot_cache import load_or_compile_cute_aot
from ..moe.sm100_swiglu import (
    W13_ACTIVATION_SITU,
    W13_ACTIVATION_SWIGLU,
    _resolve_w13_activation,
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
from .moe_backward import (
    sm100_fp8_swiglu_moe_backward,
    sm100_fp8_swiglu_moe_backward_from_state,
)
from .quant import (
    FP8_BLOCK_SIZE,
    _align_up,
    _load_fp8_deep_gemm,
    dequant_fp8_weight_blocks as _dequant_fp8_weight_blocks,
    extract_fp8_weight_for_deepgemm,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
    is_fp8_weight_carrier as _is_fp8_weight_carrier,
    prepare_fp8_weight_for_deepgemm,
)
from .small_m_cute import (
    select_fp8_small_m_schedule,
    sm100_fp8_small_m_routed_cute,
    supports_fp8_small_m_cute,
)

_SWQ_BLOCK_M: int = 8
_SWQ_BLOCK_M_SHIFT: int = 3
_SORT_1CTA_MAX_SLOTS: int = 3072
_SORT_MULTI_TILE_SLOTS: int = 1024
_SORT_MULTI_MAX_TILES: int = 128
_SORT_MAX_EXPERTS: int = 512

_DEEP_GEMM_API_CACHE: list[Any] = [None]
_DEEP_GEMM_MOD_CACHE: list[Any] = [None, None]
_CUTE_LOCK = threading.Lock()
_CUTE_RUNNERS: dict[tuple[Any, ...], Any] = {}
_CUTE_CLS_HOLDER: list[Any] = [None]
_SITU_BF16_SCALAR_HOLDER: list[Any] = [None]
_SITU_BF16_X8_HOLDER: list[Any] = [None]
_SWIGLU_LIMIT_BF16_SCALAR_HOLDER: list[Any] = [None]
_SWIGLU_LIMIT_BF16_X8_HOLDER: list[Any] = [None]


def _validate_swiglu_limit(
    swiglu_limit: float,
    *,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    caller_name: str = "sm100_fp8_swiglu_moe",
) -> float:
    lim = float(swiglu_limit)
    if not math.isfinite(lim) or lim < 0.0:
        raise ValueError(f"{caller_name}: swiglu_limit must be finite and >= 0.0, got {swiglu_limit!r}")
    if lim > 0.0 and (float(gate_softcap) > 0.0 or float(up_softcap) > 0.0):
        raise ValueError(
            f"{caller_name}: swiglu_limit={lim} is mutually exclusive with SiTU softcaps "
            f"(gate_softcap={gate_softcap}, up_softcap={up_softcap})"
        )
    return lim

_FUSED_W13_3S_CLS_HOLDER: list[Any] = [None]
_FUSED_W13_DUALB_CLS_HOLDER: list[Any] = [None]
_FUSED_W2_TMA_CLS_HOLDER: list[Any] = [None]
_SWQ_I640_CLS_HOLDER: list[Any] = [None]


def _get_deep_gemm_api() -> tuple[Any, Any, Any, Any, Any]:
    """Return cached DeepGEMM grouped-GEMM and alignment/PDL helpers with sys.modules invalidation."""
    cached = _DEEP_GEMM_API_CACHE[0]
    mod, mod_name = _DEEP_GEMM_MOD_CACHE
    if cached is not None and mod is not None and mod_name is not None and sys.modules.get(mod_name) is mod:
        return cached
    dg = _load_fp8_deep_gemm()
    api = (
        dg.m_grouped_fp8_gemm_nt_contiguous,
        dg.get_mk_alignment_for_contiguous_layout,
        dg.set_mk_alignment_for_contiguous_layout,
        dg.get_pdl,
        dg.set_pdl,
    )
    _DEEP_GEMM_MOD_CACHE[0] = dg
    _DEEP_GEMM_MOD_CACHE[1] = getattr(dg, "__name__", "deep_gemm")
    _DEEP_GEMM_API_CACHE[0] = api
    return api


def _select_fp8_moe_alignment(
    num_route_slots: int,
    num_local_experts: int,
    *,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
    device: torch.device | None = None,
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
    if avg >= 320.0 and is_sm103(device):
        return 256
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


@triton.jit(do_not_specialize=["num_route_slots", "n_tiles"])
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


@triton.jit(do_not_specialize=["num_route_slots"])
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


@triton.jit(do_not_specialize=["num_tokens", "max_routed_rows"])
def _wcomb_k6_ep_tree_kernel(
    routed_ptr,
    inv_ptr,
    ids_ptr,
    weights_ptr,
    shared_leaves_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    VIRTUAL_EP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_INVERSE: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    max_routed_rows=-1,
):
    """Canonical 0-ULP K=6 slot combine (flat ``VIRTUAL_EP=0`` or ``2/4/8``-leaf BF16 binary tree).

    Canonical within-leaf FP32 accumulation order:
        ``((p0 + p1) + (p2 + p3)) + (p4 + p5)``
    with ``-0.0 -> +0.0`` canonicalization, BF16 rounding per leaf, optional BF16 addition of
    ``shared_leaves[leaf]``, and canonical BF16 binary-tree reduction across leaves.
    """
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    h_blk = tl.program_id(1).to(tl.int64)
    col = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h64 = H + tl.zeros((), dtype=tl.int64)
    mask = col < h64
    base = tok * 6

    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)

    el0 = e0 - EXPERT_OFFSET
    el1 = e1 - EXPERT_OFFSET
    el2 = e2 - EXPERT_OFFSET
    el3 = e3 - EXPERT_OFFSET
    el4 = e4 - EXPERT_OFFSET
    el5 = e5 - EXPERT_OFFSET

    if HAS_INVERSE:
        eff_rows = tl.where(
            max_routed_rows >= 0,
            max_routed_rows + tl.zeros((), dtype=tl.int64),
            (1 << 62) + tl.zeros((), dtype=tl.int64),
        )
        i0 = tl.load(inv_ptr + base + 0).to(tl.int64)
        i1 = tl.load(inv_ptr + base + 1).to(tl.int64)
        i2 = tl.load(inv_ptr + base + 2).to(tl.int64)
        i3 = tl.load(inv_ptr + base + 3).to(tl.int64)
        i4 = tl.load(inv_ptr + base + 4).to(tl.int64)
        i5 = tl.load(inv_ptr + base + 5).to(tl.int64)
        tl.device_assert(
            ((i0 >= -1) & (i0 < eff_rows))
            & ((i1 >= -1) & (i1 < eff_rows))
            & ((i2 >= -1) & (i2 < eff_rows))
            & ((i3 >= -1) & (i3 < eff_rows))
            & ((i4 >= -1) & (i4 < eff_rows))
            & ((i5 >= -1) & (i5 < eff_rows)),
            "wcomb_k6_ep_tree: inverse index out of bounds",
        )
    else:
        i0 = base + 0
        i1 = base + 1
        i2 = base + 2
        i3 = base + 3
        i4 = base + 4
        i5 = base + 5

    vld0 = (e0 >= 0) & (el0 >= 0) & (el0 < NUM_EXPERTS) & (i0 >= 0)
    vld1 = (e1 >= 0) & (el1 >= 0) & (el1 < NUM_EXPERTS) & (i1 >= 0)
    vld2 = (e2 >= 0) & (el2 >= 0) & (el2 < NUM_EXPERTS) & (i2 >= 0)
    vld3 = (e3 >= 0) & (el3 >= 0) & (el3 < NUM_EXPERTS) & (i3 >= 0)
    vld4 = (e4 >= 0) & (el4 >= 0) & (el4 < NUM_EXPERTS) & (i4 >= 0)
    vld5 = (e5 >= 0) & (el5 >= 0) & (el5 < NUM_EXPERTS) & (i5 >= 0)

    r0 = tl.where(vld0, i0, 0) * h64
    r1 = tl.where(vld1, i1, 0) * h64
    r2 = tl.where(vld2, i2, 0) * h64
    r3 = tl.where(vld3, i3, 0) * h64
    r4 = tl.where(vld4, i4, 0) * h64
    r5 = tl.where(vld5, i5, 0) * h64

    w0 = tl.where(vld0, tl.load(weights_ptr + base + 0).to(tl.float32), 0.0)
    w1 = tl.where(vld1, tl.load(weights_ptr + base + 1).to(tl.float32), 0.0)
    w2 = tl.where(vld2, tl.load(weights_ptr + base + 2).to(tl.float32), 0.0)
    w3 = tl.where(vld3, tl.load(weights_ptr + base + 3).to(tl.float32), 0.0)
    w4 = tl.where(vld4, tl.load(weights_ptr + base + 4).to(tl.float32), 0.0)
    w5 = tl.where(vld5, tl.load(weights_ptr + base + 5).to(tl.float32), 0.0)

    p0 = tl.load(routed_ptr + r0 + col, mask=mask & vld0, other=0.0).to(tl.float32) * w0
    p1 = tl.load(routed_ptr + r1 + col, mask=mask & vld1, other=0.0).to(tl.float32) * w1
    p2 = tl.load(routed_ptr + r2 + col, mask=mask & vld2, other=0.0).to(tl.float32) * w2
    p3 = tl.load(routed_ptr + r3 + col, mask=mask & vld3, other=0.0).to(tl.float32) * w3
    p4 = tl.load(routed_ptr + r4 + col, mask=mask & vld4, other=0.0).to(tl.float32) * w4
    p5 = tl.load(routed_ptr + r5 + col, mask=mask & vld5, other=0.0).to(tl.float32) * w5

    if VIRTUAL_EP == 0:
        t = (p0 + p1) + (p2 + p3)
        t = t + (p4 + p5)
        res = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
        tl.store(out_ptr + tok * h64 + col, res, mask=mask)
        return

    e_per_leaf: tl.constexpr = NUM_EXPERTS // (VIRTUAL_EP if VIRTUAL_EP > 0 else 1)
    l0 = tl.where(vld0, el0 // e_per_leaf, -1)
    l1 = tl.where(vld1, el1 // e_per_leaf, -1)
    l2 = tl.where(vld2, el2 // e_per_leaf, -1)
    l3 = tl.where(vld3, el3 // e_per_leaf, -1)
    l4 = tl.where(vld4, el4 // e_per_leaf, -1)
    l5 = tl.where(vld5, el5 // e_per_leaf, -1)

    z = tl.zeros((BLOCK_H,), dtype=tl.float32)
    plane = (num_tokens + tl.zeros((), dtype=tl.int64)) * h64
    sh_row = tok * h64 + col

    # Leaf 0
    t = (tl.where(l0 == 0, p0, z) + tl.where(l1 == 0, p1, z)) + (
        tl.where(l2 == 0, p2, z) + tl.where(l3 == 0, p3, z)
    )
    t = t + (tl.where(l4 == 0, p4, z) + tl.where(l5 == 0, p5, z))
    b0 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh0 = tl.load(shared_leaves_ptr + 0 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b0 = (b0.to(tl.float32) + sh0).to(tl.bfloat16)

    # Leaf 1
    t = (tl.where(l0 == 1, p0, z) + tl.where(l1 == 1, p1, z)) + (
        tl.where(l2 == 1, p2, z) + tl.where(l3 == 1, p3, z)
    )
    t = t + (tl.where(l4 == 1, p4, z) + tl.where(l5 == 1, p5, z))
    b1 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh1 = tl.load(shared_leaves_ptr + 1 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b1 = (b1.to(tl.float32) + sh1).to(tl.bfloat16)

    p01 = (b0.to(tl.float32) + b1.to(tl.float32)).to(tl.bfloat16)
    if VIRTUAL_EP == 2:
        tl.store(out_ptr + tok * h64 + col, p01, mask=mask)
        return

    # Leaf 2
    t = (tl.where(l0 == 2, p0, z) + tl.where(l1 == 2, p1, z)) + (
        tl.where(l2 == 2, p2, z) + tl.where(l3 == 2, p3, z)
    )
    t = t + (tl.where(l4 == 2, p4, z) + tl.where(l5 == 2, p5, z))
    b2 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh2 = tl.load(shared_leaves_ptr + 2 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b2 = (b2.to(tl.float32) + sh2).to(tl.bfloat16)

    # Leaf 3
    t = (tl.where(l0 == 3, p0, z) + tl.where(l1 == 3, p1, z)) + (
        tl.where(l2 == 3, p2, z) + tl.where(l3 == 3, p3, z)
    )
    t = t + (tl.where(l4 == 3, p4, z) + tl.where(l5 == 3, p5, z))
    b3 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh3 = tl.load(shared_leaves_ptr + 3 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b3 = (b3.to(tl.float32) + sh3).to(tl.bfloat16)

    p23 = (b2.to(tl.float32) + b3.to(tl.float32)).to(tl.bfloat16)
    q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
    if VIRTUAL_EP == 4:
        tl.store(out_ptr + tok * h64 + col, q03, mask=mask)
        return

    # Leaf 4
    t = (tl.where(l0 == 4, p0, z) + tl.where(l1 == 4, p1, z)) + (
        tl.where(l2 == 4, p2, z) + tl.where(l3 == 4, p3, z)
    )
    t = t + (tl.where(l4 == 4, p4, z) + tl.where(l5 == 4, p5, z))
    b4 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh4 = tl.load(shared_leaves_ptr + 4 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b4 = (b4.to(tl.float32) + sh4).to(tl.bfloat16)

    # Leaf 5
    t = (tl.where(l0 == 5, p0, z) + tl.where(l1 == 5, p1, z)) + (
        tl.where(l2 == 5, p2, z) + tl.where(l3 == 5, p3, z)
    )
    t = t + (tl.where(l4 == 5, p4, z) + tl.where(l5 == 5, p5, z))
    b5 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh5 = tl.load(shared_leaves_ptr + 5 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b5 = (b5.to(tl.float32) + sh5).to(tl.bfloat16)

    # Leaf 6
    t = (tl.where(l0 == 6, p0, z) + tl.where(l1 == 6, p1, z)) + (
        tl.where(l2 == 6, p2, z) + tl.where(l3 == 6, p3, z)
    )
    t = t + (tl.where(l4 == 6, p4, z) + tl.where(l5 == 6, p5, z))
    b6 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh6 = tl.load(shared_leaves_ptr + 6 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b6 = (b6.to(tl.float32) + sh6).to(tl.bfloat16)

    # Leaf 7
    t = (tl.where(l0 == 7, p0, z) + tl.where(l1 == 7, p1, z)) + (
        tl.where(l2 == 7, p2, z) + tl.where(l3 == 7, p3, z)
    )
    t = t + (tl.where(l4 == 7, p4, z) + tl.where(l5 == 7, p5, z))
    b7 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)
    if HAS_SHARED:
        sh7 = tl.load(shared_leaves_ptr + 7 * plane + sh_row, mask=mask, other=0.0).to(tl.float32)
        b7 = (b7.to(tl.float32) + sh7).to(tl.bfloat16)

    p45 = (b4.to(tl.float32) + b5.to(tl.float32)).to(tl.bfloat16)
    p67 = (b6.to(tl.float32) + b7.to(tl.float32)).to(tl.bfloat16)
    q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
    res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + tok * h64 + col, res, mask=mask)


def _validate_fp8_ep_tree_combine_args(
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    *,
    m: int,
    hidden: int,
    top_k: int,
    num_experts: int,
    expert_offset: int,
    device: torch.device,
    dtype: torch.dtype,
    require_cuda: bool = False,
    supported_top_k: tuple[int, ...] = (6, 8, 10),
    allow_expert_offset: bool = False,
) -> int:
    if top_k == 6 and shared_leaves is not None:
        leaves = _validate_ep_tree_combine_args(
            ep_tree_leaves,
            None,
            m=m,
            hidden=hidden,
            top_k=top_k,
            num_experts=num_experts,
            expert_offset=expert_offset,
            device=device,
            dtype=dtype,
            require_cuda=require_cuda,
            supported_top_k=supported_top_k,
            allow_expert_offset=allow_expert_offset,
        )
        if leaves == 0:
            raise ValueError("shared_leaves requires ep_tree_leaves in (2, 4, 8)")
        if (
            shared_leaves.shape != (leaves, m, hidden)
            or shared_leaves.dtype != dtype
            or (require_cuda and not shared_leaves.is_cuda)
            or shared_leaves.device != device
            or not shared_leaves.is_contiguous()
        ):
            raise ValueError(
                f"shared_leaves must be a contiguous [{leaves}, M, H] tensor matching routed"
            )
        return leaves
    return _validate_ep_tree_combine_args(
        ep_tree_leaves,
        shared_leaves,
        m=m,
        hidden=hidden,
        top_k=top_k,
        num_experts=num_experts,
        expert_offset=expert_offset,
        device=device,
        dtype=dtype,
        require_cuda=require_cuda,
        supported_top_k=supported_top_k,
        allow_expert_offset=allow_expert_offset,
    )


def sm100_fp8_combine_k6_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int = 8,
    shared_leaves: torch.Tensor | None = None,
    expert_offset: int = 0,
) -> torch.Tensor:
    """Combine ``K=6`` routed MoE outputs across ``ep_tree_leaves in (0, 2, 4, 8)`` virtual EP leaves."""
    if topk_ids.ndim != 2 or int(topk_ids.shape[1]) != 6:
        raise ValueError(f"sm100_fp8_combine_k6_ep_tree requires topk_ids [M, 6], got {tuple(topk_ids.shape)}")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"sm100_fp8_combine_k6_ep_tree topk_weights {tuple(topk_weights.shape)} != topk_ids {tuple(topk_ids.shape)}"
        )
    m = int(topk_ids.shape[0])
    routed_2d = y_rows.reshape(-1, int(y_rows.shape[-1]))
    if not routed_2d.is_contiguous():
        routed_2d = routed_2d.contiguous()
    hidden = int(routed_2d.shape[1])
    dev = routed_2d.device
    leaves = _validate_fp8_ep_tree_combine_args(
        ep_tree_leaves,
        shared_leaves,
        m=m,
        hidden=hidden,
        top_k=6,
        num_experts=int(num_experts),
        expert_offset=int(expert_offset),
        device=dev,
        dtype=torch.bfloat16,
        require_cuda=True,
        supported_top_k=(6,),
        allow_expert_offset=True,
    )
    out_buf = (
        out
        if out is not None
        else torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    )
    if out_buf.shape != (m, hidden) or out_buf.dtype is not torch.bfloat16 or out_buf.device != dev or not out_buf.is_contiguous():
        raise ValueError(f"sm100_fp8_combine_k6_ep_tree out must be contiguous BF16 {(m, hidden)} on {dev}")
    if m == 0:
        return out_buf
    ids_c = topk_ids if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    wts_c = topk_weights if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
    if inv_perm is not None:
        inv_c = inv_perm.reshape(-1)
        if inv_c.dtype is not torch.int32 or not inv_c.is_contiguous():
            inv_c = inv_c.to(torch.int32).contiguous()
        has_inv = True
    else:
        inv_c = ids_c.view(-1)
        has_inv = False
    if shared_leaves is not None:
        sh_c = shared_leaves if (shared_leaves.dtype is torch.bfloat16 and shared_leaves.is_contiguous()) else shared_leaves.to(torch.bfloat16).contiguous()
        has_shared = True
    else:
        sh_c = routed_2d
        has_shared = False
    block_h = 512 if hidden >= 512 else min(256, max(16, triton.next_power_of_2(hidden)))
    grid = (m, triton.cdiv(hidden, block_h))
    with torch.cuda.device(dev):
        _wcomb_k6_ep_tree_kernel[grid](
            routed_2d,
            inv_c,
            ids_c.view(-1),
            wts_c.view(-1),
            sh_c,
            out_buf,
            m,
            H=hidden,
            NUM_EXPERTS=int(num_experts),
            EXPERT_OFFSET=int(expert_offset),
            VIRTUAL_EP=leaves,
            BLOCK_H=block_h,
            HAS_INVERSE=has_inv,
            HAS_SHARED=has_shared,
            max_routed_rows=int(routed_2d.shape[0]),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out_buf


# ---------------------------------------------------------------------------
# SM100 CuTe DSL TVM-FFI AOT kernels (PDL-overlapped, 64-bit Int64 addressing)
# ---------------------------------------------------------------------------


def build_situ_bf16_scalar() -> Any:
    """Lazily construct and cache the shared SM100 CuTe ``@cute.jit`` scalar BF16 SiTU helper.

    Shared across ``kernels/common/fp8/moe.py``, ``kernels/common/fp8/small_m_cute.py``,
    and ``kernels/common/moe/ep_all2all.py`` so every SM100 FP8 W8A8 UE8M0 SiTU path
    executes the exact same PTX instruction sequence bit-for-bit.
    """
    if _SITU_BF16_SCALAR_HOLDER[0] is not None:
        return _SITU_BF16_SCALAR_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, const_expr

    from ..cute_ptx_math import (
        add_rn,
        div_full,
        ex2_noftz,
        fma_rn,
        max_f32,
        mul_rn,
        rcp_approx_noftz_f32,
        round_bf16_f32,
    )

    @cute.jit
    def _situ_bf16_scalar(
        g_f,
        u_f,
        gate_softcap: cutlass.Constexpr[float],
        up_softcap: cutlass.Constexpr[float],
    ):
        """Exact 0-ULP BF16 SiTU scalar helper."""
        neg_log2_e = Float32(-1.4426950408889634)
        one_f = Float32(1.0)
        sig = rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g_f, neg_log2_e))))
        if const_expr(gate_softcap > 0.0):
            if const_expr(gate_softcap == 4.0):
                g_sc = mul_rn(g_f, Float32(0.25))
            elif const_expr(gate_softcap == 25.0):
                inv_g = Float32(1.0 / 25.0)
                qg = mul_rn(g_f, inv_g)
                rg = max_f32(
                    fma_rn(qg, Float32(25.0), -g_f),
                    Float32(-3.4028234663852886e38),
                )
                g_sc = fma_rn(-rg, inv_g, qg)
            else:
                g_sc = div_full(g_f, Float32(gate_softcap))
            g_cap = mul_rn(Float32(gate_softcap), cute.math.tanh(g_sc, fastmath=True))
        else:
            g_cap = g_f
        if const_expr(up_softcap > 0.0):
            if const_expr(up_softcap == 4.0):
                u_sc = mul_rn(u_f, Float32(0.25))
            elif const_expr(up_softcap == 25.0):
                inv_u = Float32(1.0 / 25.0)
                qu = mul_rn(u_f, inv_u)
                ru = max_f32(
                    fma_rn(qu, Float32(25.0), -u_f),
                    Float32(-3.4028234663852886e38),
                )
                u_sc = fma_rn(-ru, inv_u, qu)
            else:
                u_sc = div_full(u_f, Float32(up_softcap))
            u_cap = mul_rn(Float32(up_softcap), cute.math.tanh(u_sc, fastmath=True))
        else:
            u_cap = u_f
        return round_bf16_f32(mul_rn(mul_rn(g_cap, sig), u_cap))

    _SITU_BF16_SCALAR_HOLDER[0] = _situ_bf16_scalar
    return _situ_bf16_scalar


def build_situ_bf16_x8() -> Any:
    """Lazily construct and cache the shared SM100 CuTe ``@cute.jit`` 8-wide BF16 SiTU helper.

    Shared between ``kernels/common/fp8/moe.py`` and ``kernels/common/moe/ep_all2all.py``
    so EP=1 and EP>1 FP8 W8A8 UE8M0 SiTU paths execute the exact same PTX sequence.
    """
    if _SITU_BF16_X8_HOLDER[0] is not None:
        return _SITU_BF16_X8_HOLDER[0]

    import cutlass
    import cutlass.cute as cute

    from ..cute_ptx_math import unpack_bf16x2

    _situ_bf16_scalar = build_situ_bf16_scalar()

    @cute.jit
    def _situ_bf16_x8(
        gw0,
        gw1,
        gw2,
        gw3,
        uw0,
        uw1,
        uw2,
        uw3,
        gate_softcap: cutlass.Constexpr[float],
        up_softcap: cutlass.Constexpr[float],
    ):
        """Exact 0-ULP BF16 SiTU over 8 packed BF16 elements."""
        g0, g1 = unpack_bf16x2(gw0)
        g2, g3 = unpack_bf16x2(gw1)
        g4, g5 = unpack_bf16x2(gw2)
        g6, g7 = unpack_bf16x2(gw3)
        u0, u1 = unpack_bf16x2(uw0)
        u2, u3 = unpack_bf16x2(uw1)
        u4, u5 = unpack_bf16x2(uw2)
        u6, u7 = unpack_bf16x2(uw3)
        return (
            _situ_bf16_scalar(g0, u0, gate_softcap, up_softcap),
            _situ_bf16_scalar(g1, u1, gate_softcap, up_softcap),
            _situ_bf16_scalar(g2, u2, gate_softcap, up_softcap),
            _situ_bf16_scalar(g3, u3, gate_softcap, up_softcap),
            _situ_bf16_scalar(g4, u4, gate_softcap, up_softcap),
            _situ_bf16_scalar(g5, u5, gate_softcap, up_softcap),
            _situ_bf16_scalar(g6, u6, gate_softcap, up_softcap),
            _situ_bf16_scalar(g7, u7, gate_softcap, up_softcap),
        )

    _SITU_BF16_X8_HOLDER[0] = _situ_bf16_x8
    return _situ_bf16_x8


def build_swiglu_limit_bf16_scalar() -> Any:
    """Lazily construct and cache the shared SM100 CuTe ``@cute.jit`` scalar clamped BF16 SwiGLU helper.

    Computes ``gate = min(g_f, lim)``, ``up = clamp(u_f, -lim, lim)``, then exact ``0-ULP`` BF16
    ``silu(gate) * up`` matching ``_swiglu_bf16_x8`` across ``moe.py``, ``small_m_cute.py``,
    ``shared_expert.py``, and ``ep_all2all.py``.
    """
    if _SWIGLU_LIMIT_BF16_SCALAR_HOLDER[0] is not None:
        return _SWIGLU_LIMIT_BF16_SCALAR_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32

    from ..cute_ptx_math import (
        add_rn,
        ex2_noftz,
        max_f32,
        min_f32,
        mul_rn,
        rcp_approx_noftz_f32,
        round_bf16_f32,
    )

    @cute.jit
    def _swiglu_limit_bf16_scalar(
        g_f,
        u_f,
        swiglu_limit: cutlass.Constexpr[float],
    ):
        """Exact 0-ULP clamped BF16 SwiGLU scalar helper (upper-only gate clamp, symmetric up clamp)."""
        neg_log2_e = Float32(-1.4426950408889634)
        one_f = Float32(1.0)
        lim = Float32(swiglu_limit)
        neg_lim = Float32(-swiglu_limit)
        g_c = min_f32(g_f, lim)
        u_c = max_f32(min_f32(u_f, lim), neg_lim)
        s_f = round_bf16_f32(
            mul_rn(
                g_c,
                rcp_approx_noftz_f32(add_rn(one_f, ex2_noftz(mul_rn(g_c, neg_log2_e)))),
            )
        )
        return round_bf16_f32(mul_rn(s_f, u_c))

    _SWIGLU_LIMIT_BF16_SCALAR_HOLDER[0] = _swiglu_limit_bf16_scalar
    return _swiglu_limit_bf16_scalar


def build_swiglu_limit_bf16_x8() -> Any:
    """Lazily construct and cache the shared SM100 CuTe ``@cute.jit`` 8-wide clamped BF16 SwiGLU helper."""
    if _SWIGLU_LIMIT_BF16_X8_HOLDER[0] is not None:
        return _SWIGLU_LIMIT_BF16_X8_HOLDER[0]

    import cutlass
    import cutlass.cute as cute

    from ..cute_ptx_math import unpack_bf16x2

    _swiglu_limit_bf16_scalar = build_swiglu_limit_bf16_scalar()

    @cute.jit
    def _swiglu_limit_bf16_x8(
        gw0,
        gw1,
        gw2,
        gw3,
        uw0,
        uw1,
        uw2,
        uw3,
        swiglu_limit: cutlass.Constexpr[float],
    ):
        """Exact 0-ULP clamped BF16 SwiGLU over 8 packed BF16 elements."""
        g0, g1 = unpack_bf16x2(gw0)
        g2, g3 = unpack_bf16x2(gw1)
        g4, g5 = unpack_bf16x2(gw2)
        g6, g7 = unpack_bf16x2(gw3)
        u0, u1 = unpack_bf16x2(uw0)
        u2, u3 = unpack_bf16x2(uw1)
        u4, u5 = unpack_bf16x2(uw2)
        u6, u7 = unpack_bf16x2(uw3)
        return (
            _swiglu_limit_bf16_scalar(g0, u0, swiglu_limit),
            _swiglu_limit_bf16_scalar(g1, u1, swiglu_limit),
            _swiglu_limit_bf16_scalar(g2, u2, swiglu_limit),
            _swiglu_limit_bf16_scalar(g3, u3, swiglu_limit),
            _swiglu_limit_bf16_scalar(g4, u4, swiglu_limit),
            _swiglu_limit_bf16_scalar(g5, u5, swiglu_limit),
            _swiglu_limit_bf16_scalar(g6, u6, swiglu_limit),
            _swiglu_limit_bf16_scalar(g7, u7, swiglu_limit),
        )

    _SWIGLU_LIMIT_BF16_X8_HOLDER[0] = _swiglu_limit_bf16_x8
    return _swiglu_limit_bf16_x8


def _build_cute_classes() -> tuple[Any, ...]:
    """Lazily construct SM100 CuTe DSL FP8 MoE kernel classes (no import-time cutlass load)."""
    if _CUTE_CLS_HOLDER[0] is not None:
        return _CUTE_CLS_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    import cutlass.utils
    from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ..cute_ptx_math import (
        _abs_f32,
        _add_rn_f32x2,
        _ctz_u32,
        _fp8_pack_qwarp_exps,
        _fp8_quant16_bf16_qwarp_ue8m0,
        _fp8_ue8m0_from_amax_f32,
        _match_any_sync_s32,
        _max_f32,
        _pack_halfwarp_exps,
        _pair_wsum_bf16x8_f32x2,
        _popc_u32,
        _rcp_approx_noftz_f32,
        _shfl_bfly_f32,
        _shfl_idx_s32,
        _shfl_up_s32,
        _swiglu_quant8_bf16_halfwarp_ue8m0,
        add_rn,
        cvt_f32x4_to_e4m3x4 as _cvt_f32x4_to_e4m3x4,
        div_full,
        ex2_noftz,
        fma_rn,
        interleave_bf16x2_u32 as _interleave_bf16x2_u32,
        mul_rn,
        mul_rn_f32x2 as _mul_rn_f32x2,
        pack_bf16x2,
        round_bf16_f32,
        unpack_bf16x2,
    )
    from ..cute_ptx_mem import (
        ld_global_cs_v4_u32,
        ld_global_f32,
        ld_global_s32,
        ld_global_v4_i32,
        ld_global_v4_u32,
        ld_shared_s32 as _ld_shared_s32,
        smem_atomic_add_s32 as _smem_atomic_add_s32,
        st_global_cs_u32,
        st_global_cs_v4_u32,
        st_global_u32,
        st_global_v2_u32 as _st_global_v2_u32,
        st_global_v4_u32,
        st_shared_s32 as _st_shared_s32,
    )

    @dsl_user_op
    def _fp8_quant16_bf16_qwarp_ue8m0_f32x2(
        u0, u1, u2, u3, u4, u5, u6, u7, *, loc=None, ip=None
    ):
        """Exact 0-ULP 8-lane quarter-warp BF16x16 UE8M0 quant with packed mul.rn.f32x2."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 5)
        res = llvm.inline_asm(
            struct_ty,
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (u0, u1, u2, u3, u4, u5, u6, u7)],
            """{
                .reg .b32 ba0, ba1, ba2, ba3, bm0, bm1;
                .reg .u32 lo0, hi0, lo1, hi1;
                .reg .b32 b0, b1, b2, b3;
                .reg .f32 f0, f1, f2, f3, mx;
                .reg .b64 pg0, pg1, pt0, pt1, k_inv;
                .reg .u32 mx_bits, exp_bits, inv_bits;
                .reg .b16 p0, p1, p2, p3;

                abs.bf16x2 ba0, $5;  abs.bf16x2 ba1, $6;  max.bf16x2 bm0, ba0, ba1;
                abs.bf16x2 ba2, $7;  abs.bf16x2 ba3, $8;  max.bf16x2 bm1, ba2, ba3;
                max.bf16x2 bm0, bm0, bm1;
                abs.bf16x2 ba0, $9;  abs.bf16x2 ba1, $10; max.bf16x2 bm1, ba0, ba1;
                max.bf16x2 bm0, bm0, bm1;
                abs.bf16x2 ba2, $11; abs.bf16x2 ba3, $12; max.bf16x2 bm1, ba2, ba3;
                max.bf16x2 bm0, bm0, bm1;

                shfl.sync.bfly.b32 ba0, bm0, 4, 31, 0xffffffff; max.bf16x2 bm0, bm0, ba0;
                shfl.sync.bfly.b32 ba0, bm0, 2, 31, 0xffffffff; max.bf16x2 bm0, bm0, ba0;
                shfl.sync.bfly.b32 ba0, bm0, 1, 31, 0xffffffff; max.bf16x2 bm0, bm0, ba0;

                shl.b32 lo0, bm0, 16; and.b32 hi0, bm0, 0xffff0000;
                mov.b32 f0, lo0; mov.b32 f1, hi0;
                max.f32 mx, f0, f1;

                max.f32 mx, mx, 0f38D1B717;
                mov.b32 mx_bits, mx;
                add.u32 mx_bits, mx_bits, 0x001fffff;
                and.b32 exp_bits, mx_bits, 0x7f800000;
                sub.u32 exp_bits, exp_bits, 0x04000000;
                sub.u32 inv_bits, 0x7f000000, exp_bits;
                shr.u32 $4, exp_bits, 23;
                mov.b64 k_inv, {inv_bits, inv_bits};

                shl.b32 lo0, $5, 16; and.b32 hi0, $5, 0xffff0000;
                shl.b32 lo1, $6, 16; and.b32 hi1, $6, 0xffff0000;
                mov.b64 pg0, {lo0, hi0}; mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv; mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0; mov.b64 {b2, b3}, pt1;
                mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p0, f1, f0;
                cvt.rn.satfinite.e4m3x2.f32 p1, f3, f2;
                mov.b32 $0, {p0, p1};

                shl.b32 lo0, $7, 16; and.b32 hi0, $7, 0xffff0000;
                shl.b32 lo1, $8, 16; and.b32 hi1, $8, 0xffff0000;
                mov.b64 pg0, {lo0, hi0}; mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv; mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0; mov.b64 {b2, b3}, pt1;
                mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p2, f1, f0;
                cvt.rn.satfinite.e4m3x2.f32 p3, f3, f2;
                mov.b32 $1, {p2, p3};

                shl.b32 lo0, $9, 16;  and.b32 hi0, $9, 0xffff0000;
                shl.b32 lo1, $10, 16; and.b32 hi1, $10, 0xffff0000;
                mov.b64 pg0, {lo0, hi0}; mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv; mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0; mov.b64 {b2, b3}, pt1;
                mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p0, f1, f0;
                cvt.rn.satfinite.e4m3x2.f32 p1, f3, f2;
                mov.b32 $2, {p0, p1};

                shl.b32 lo0, $11, 16; and.b32 hi0, $11, 0xffff0000;
                shl.b32 lo1, $12, 16; and.b32 hi1, $12, 0xffff0000;
                mov.b64 pg0, {lo0, hi0}; mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv; mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0; mov.b64 {b2, b3}, pt1;
                mov.b32 f0, b0; mov.b32 f1, b1; mov.b32 f2, b2; mov.b32 f3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p2, f1, f0;
                cvt.rn.satfinite.e4m3x2.f32 p3, f3, f2;
                mov.b32 $3, {p2, p3};
            }""",
            "=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(5))

    @dsl_user_op
    def _swiglu_quant16_bf16_qwarp_ue8m0(
        gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7,
        uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7,
        *, loc=None, ip=None,
    ):
        """Exact 0-ULP 8-lane quarter-warp BF16x16 SwiGLU + 1x128 UE8M0 FP8 quant -> (q0..q3, exp)."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 5)
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (
                    gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7,
                    uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7,
                )
            ],
            """{
                .reg .u32 lo0, hi0, lo1, hi1;
                .reg .b32 b0, b1, b2, b3;
                .reg .f32 t0, t1, t2, t3, mx;
                .reg .b64 pg0, pg1, pt0, pt1, k_nlog2e, k_one, k_inv;
                .reg .b32 s0, s1, y0, y1, y2, y3, y4, y5, y6, y7;
                .reg .b32 a0, a1, bm0;
                .reg .u32 mx_bits, exp_bits, inv_bits;
                .reg .b16 p0, p1, p2, p3;

                mov.b64 k_nlog2e, 0xBFB8AA3BBFB8AA3B;
                mov.b64 k_one,    0x3F8000003F800000;

                // Pairs 0 & 1 + incremental BF16x2 abs-max (overlaps ALU with next SFU).
                shl.b32 lo0, $5, 16;  and.b32 hi0, $5, 0xffff0000;
                shl.b32 lo1, $6, 16;  and.b32 hi1, $6, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
                ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
                rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
                mul.rn.bf16x2 y0, s0, $13;     mul.rn.bf16x2 y1, s1, $14;
                abs.bf16x2 a0, y0;  abs.bf16x2 a1, y1;  max.bf16x2 bm0, a0, a1;

                // Pairs 2 & 3
                shl.b32 lo0, $7, 16;  and.b32 hi0, $7, 0xffff0000;
                shl.b32 lo1, $8, 16;  and.b32 hi1, $8, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
                ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
                rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
                mul.rn.bf16x2 y2, s0, $15;     mul.rn.bf16x2 y3, s1, $16;
                abs.bf16x2 a0, y2;  abs.bf16x2 a1, y3;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;

                // Pairs 4 & 5
                shl.b32 lo0, $9, 16;   and.b32 hi0, $9, 0xffff0000;
                shl.b32 lo1, $10, 16;  and.b32 hi1, $10, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
                ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
                rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
                mul.rn.bf16x2 y4, s0, $17;     mul.rn.bf16x2 y5, s1, $18;
                abs.bf16x2 a0, y4;  abs.bf16x2 a1, y5;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;

                // Pairs 6 & 7
                shl.b32 lo0, $11, 16;  and.b32 hi0, $11, 0xffff0000;
                shl.b32 lo1, $12, 16;  and.b32 hi1, $12, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
                ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
                rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
                mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
                mul.rn.bf16x2 y6, s0, $19;     mul.rn.bf16x2 y7, s1, $20;
                abs.bf16x2 a0, y6;  abs.bf16x2 a1, y7;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;

                // 8-lane quarter-warp 3-step butterfly in BF16x2, then scalar FP32 max.
                shfl.sync.bfly.b32 a0, bm0, 4, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
                shfl.sync.bfly.b32 a0, bm0, 2, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
                shfl.sync.bfly.b32 a0, bm0, 1, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
                shl.b32 lo0, bm0, 16;  and.b32 hi0, bm0, 0xffff0000;
                mov.b32 t0, lo0;  mov.b32 t1, hi0;
                max.f32 mx, t0, t1;

                // Exact 3-instruction UE8M0 scale.
                max.f32 mx, mx, 0f38D1B717;
                mov.b32 mx_bits, mx;
                add.u32 mx_bits, mx_bits, 0x001fffff;
                and.b32 exp_bits, mx_bits, 0x7f800000;
                sub.u32 exp_bits, exp_bits, 0x04000000;
                sub.u32 inv_bits, 0x7f000000, exp_bits;
                shr.u32 $4, exp_bits, 23;
                mov.b64 k_inv, {inv_bits, inv_bits};

                // Packed f32x2 scaling + satfinite FP8 E4M3x2 conversion -> 4x u32 (16B).
                shl.b32 lo0, y0, 16;  and.b32 hi0, y0, 0xffff0000;
                shl.b32 lo1, y1, 16;  and.b32 hi1, y1, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p0, t1, t0;
                cvt.rn.satfinite.e4m3x2.f32 p1, t3, t2;
                mov.b32 $0, {p0, p1};

                shl.b32 lo0, y2, 16;  and.b32 hi0, y2, 0xffff0000;
                shl.b32 lo1, y3, 16;  and.b32 hi1, y3, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p2, t1, t0;
                cvt.rn.satfinite.e4m3x2.f32 p3, t3, t2;
                mov.b32 $1, {p2, p3};

                shl.b32 lo0, y4, 16;  and.b32 hi0, y4, 0xffff0000;
                shl.b32 lo1, y5, 16;  and.b32 hi1, y5, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p0, t1, t0;
                cvt.rn.satfinite.e4m3x2.f32 p1, t3, t2;
                mov.b32 $2, {p0, p1};

                shl.b32 lo0, y6, 16;  and.b32 hi0, y6, 0xffff0000;
                shl.b32 lo1, y7, 16;  and.b32 hi1, y7, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
                mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.satfinite.e4m3x2.f32 p2, t1, t0;
                cvt.rn.satfinite.e4m3x2.f32 p3, t3, t2;
                mov.b32 $3, {p2, p3};
            }""",
            "=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(5))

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

        inv_scale, exp_byte_u = _fp8_ue8m0_from_amax_f32(t_max)
        q0, q1 = _mul_rn_f32x2(v0, v1, inv_scale, inv_scale)
        q2, q3 = _mul_rn_f32x2(v2, v3, inv_scale, inv_scale)
        q4, q5 = _mul_rn_f32x2(v4, v5, inv_scale, inv_scale)
        q6, q7 = _mul_rn_f32x2(v6, v7, inv_scale, inv_scale)
        # cvt.rn.satfinite.e4m3x2.f32 saturates finite inputs to [-448, 448] in hardware.
        return (
            _cvt_f32x4_to_e4m3x4(q0, q1, q2, q3),
            _cvt_f32x4_to_e4m3x4(q4, q5, q6, q7),
            Int32(exp_byte_u),
        )

    @cute.jit
    def _hist_accum_slot(s_count_u32, raw_e, in_b, expert_offset, num_experts, lane_id):
        e = raw_e - expert_offset
        valid = in_b & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
        key = Int32(-1)
        if valid:
            key = e
        peers = _match_any_sync_s32(key)
        if valid:
            leader = _ctz_u32(peers)
            if lane_id == leader:
                _smem_atomic_add_s32(s_count_u32, e, _popc_u32(peers))

    @cute.jit
    def _scatter_slot(s_count_u32, raw_e, in_b, expert_offset, num_experts, lane_id, lane_mask):
        e = raw_e - expert_offset
        valid = in_b & (raw_e >= Int32(0)) & (e >= Int32(0)) & (e < num_experts)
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
        dst_val = Int32(-1)
        if valid:
            dst_val = base + rank
        return dst_val

    @dsl_user_op
    def _st_u32_l2_evict_last(addr, val, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; st.global.L1::no_allocate.L2::cache_hint.u32 [$0], $1, p; }",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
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

    _pair_wsum_x8 = _pair_wsum_bf16x8_f32x2
    _situ_bf16_x8 = build_situ_bf16_x8()
    _swiglu_limit_bf16_x8 = build_swiglu_limit_bf16_x8()

    class _Fp8MoePrepA1Runner:
        """Single TVM-FFI launcher: 1-CTA or Multi-CTA sort + PDL-overlapped quant/gather A1.

        ``sort_mode``:
          - 0: no sort (external Triton multi-CTA sort already wrote ``meta`` and ``inverse``)
          - 1: 1-CTA warp-aggregated sort (optimal for ``num_slots <= 3072, E <= 512``)
          - 2: Multi-CTA CuTe sort (``hist`` -> ``scan_meta`` -> ``scatter``, scales to 320K+ tokens)
        """

        def __init__(
            self,
            use_prequant: bool,
            sort_mode: int = 1,
            fullrow_h2560: bool = False,
        ):
            self.use_prequant = bool(use_prequant)
            self.sort_mode = int(sort_mode)
            self.fullrow_h2560 = bool(fullrow_h2560 and not use_prequant)
            self.sort_threads = 512
            self.sort_warps = 16
            self.max_experts = _SORT_MAX_EXPERTS
            self.gather_threads = 128  # 4 warps
            self.u8_dtype = Uint8
            self._scan4x_ss = None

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
            @cute.struct
            class _Scan4xSS:
                buf: cute.struct.MemRange[self.u8_dtype, 67840]
            self._scan4x_ss = _Scan4xSS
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
                self.scan_meta_4x_kernel(
                    mPartial,
                    mMeta,
                    num_experts,
                    n_tiles,
                    align,
                ).launch(
                    grid=(1, 1, 1),
                    block=(self.sort_threads, 1, 1),
                    smem=_Scan4xSS.size_in_bytes(),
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
                self.gather_prequant_v4_kernel(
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
            elif const_expr(self.fullrow_h2560):
                self.fused_quant_gather_fullrow5_kernel(
                    mX,
                    mInverse,
                    mA1,
                    mA1Scale,
                    num_tokens,
                    hidden,
                    top_k,
                    stride_ask,
                ).launch(
                    grid=(grid_a1, 1, 1),
                    block=(self.gather_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            else:
                self.fused_quant_gather_v4_kernel(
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
                n_swq = (cnt + Int32(_SWQ_BLOCK_M - 1)) >> Int32(_SWQ_BLOCK_M_SHIFT)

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
        def scan_meta_4x_kernel(self, mPartial, mMeta, num_experts, n_tiles, align):
            tidx, _, _ = cute.arch.thread_idx()
            lane_id = tidx & Int32(31)
            warp_id = tidx >> Int32(5)
            e_local = tidx & Int32(127)
            chunk = tidx >> Int32(7)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self._scan4x_ss)
            s_base = Uint32(storage.buf.data_ptr().toint())
            s_buf_u32 = s_base
            s_csum_u32 = s_base + Uint32(65536)
            s_wp_u32 = s_base + Uint32(67584)
            s_wt_u32 = s_base + Uint32(67712)

            part_base = mPartial.iterator.toint()
            meta_base = mMeta.iterator.toint()
            nexp64 = Int64(num_experts)
            tile_stride = nexp64 * Int64(4)
            smem_tile_stride = Uint32(128 * 4)  # 512B (bank-conflict-free)
            e_local_b = Uint32(e_local * Int32(4))
            csum_slot_u32 = s_csum_u32 + Uint32((chunk * Int32(128) + e_local) * Int32(4))
            csum_col_u32 = s_csum_u32 + e_local_b

            c_len = (n_tiles + Int32(3)) >> Int32(2)
            c_start = chunk * c_len
            c_end = c_start + c_len
            if c_end > n_tiles:
                c_end = n_tiles

            cute.arch.griddepcontrol_wait()

            carry_pad = Int32(0)
            carry_tile = Int32(0)
            e_base = Int32(0)
            while e_base < num_experts:
                e = e_base + e_local
                valid_e = e < num_experts
                e64 = Int64(e)

                # Pass 1: 128B-coalesced GMEM reads across experts -> exclusive local prefix in SMEM.
                sum_local = Int32(0)
                if valid_e:
                    t = c_start
                    t_lim = c_end - Int32(3)
                    g_off = (Int64(t) * nexp64 + e64) * Int64(4)
                    s_off = s_buf_u32 + Uint32(t * Int32(512)) + e_local_b
                    while t < t_lim:
                        c0 = ld_global_s32(part_base + g_off)
                        c1 = ld_global_s32(part_base + g_off + tile_stride)
                        c2 = ld_global_s32(part_base + g_off + tile_stride * Int64(2))
                        c3 = ld_global_s32(part_base + g_off + tile_stride * Int64(3))
                        _st_shared_s32(s_off, sum_local)
                        sum_local = sum_local + c0
                        _st_shared_s32(s_off + smem_tile_stride, sum_local)
                        sum_local = sum_local + c1
                        _st_shared_s32(s_off + smem_tile_stride * Uint32(2), sum_local)
                        sum_local = sum_local + c2
                        _st_shared_s32(s_off + smem_tile_stride * Uint32(3), sum_local)
                        sum_local = sum_local + c3
                        g_off = g_off + tile_stride * Int64(4)
                        s_off = s_off + smem_tile_stride * Uint32(4)
                        t = t + Int32(4)
                    while t < c_end:
                        c = ld_global_s32(part_base + g_off)
                        _st_shared_s32(s_off, sum_local)
                        sum_local = sum_local + c
                        g_off = g_off + tile_stride
                        s_off = s_off + smem_tile_stride
                        t = t + Int32(1)
                _st_shared_s32(csum_slot_u32, sum_local)
                cute.arch.barrier()

                # Read cross-chunk totals once from SMEM (4 chunks -> 0..3).
                s0 = _ld_shared_s32(csum_col_u32)
                s1 = _ld_shared_s32(csum_col_u32 + Uint32(512))
                s2 = _ld_shared_s32(csum_col_u32 + Uint32(1024))
                s3 = _ld_shared_s32(csum_col_u32 + Uint32(1536))
                chunk_off = Int32(0)
                if chunk == Int32(1):
                    chunk_off = s0
                elif chunk == Int32(2):
                    chunk_off = s0 + s1
                elif chunk == Int32(3):
                    chunk_off = s0 + s1 + s2

                # Pass 2: 128B-coalesced GMEM writes directly from SMEM + chunk_off (in-flight during meta scan).
                if valid_e:
                    t = c_start
                    t_lim = c_end - Int32(3)
                    g_off = (Int64(t) * nexp64 + e64) * Int64(4)
                    s_off = s_buf_u32 + Uint32(t * Int32(512)) + e_local_b
                    while t < t_lim:
                        p0 = _ld_shared_s32(s_off) + chunk_off
                        p1 = _ld_shared_s32(s_off + smem_tile_stride) + chunk_off
                        p2 = _ld_shared_s32(s_off + smem_tile_stride * Uint32(2)) + chunk_off
                        p3 = _ld_shared_s32(s_off + smem_tile_stride * Uint32(3)) + chunk_off
                        st_global_u32(part_base + g_off, p0)
                        st_global_u32(part_base + g_off + tile_stride, p1)
                        st_global_u32(part_base + g_off + tile_stride * Int64(2), p2)
                        st_global_u32(part_base + g_off + tile_stride * Int64(3), p3)
                        g_off = g_off + tile_stride * Int64(4)
                        s_off = s_off + smem_tile_stride * Uint32(4)
                        t = t + Int32(4)
                    while t < c_end:
                        p = _ld_shared_s32(s_off) + chunk_off
                        st_global_u32(part_base + g_off, p)
                        g_off = g_off + tile_stride
                        s_off = s_off + smem_tile_stride
                        t = t + Int32(1)

                # Meta prefix scan over the 128 experts of this stripe (chunk 0 = warps 0..3).
                cnt = Int32(0)
                pad_cnt = Int32(0)
                n_swq = Int32(0)
                pad_val = Int32(0)
                tile_val = Int32(0)
                if chunk == Int32(0):
                    if valid_e:
                        cnt = (s0 + s1) + (s2 + s3)
                        pad_cnt = (cnt + align - Int32(1)) & (Int32(0) - align)
                        n_swq = (cnt + Int32(_SWQ_BLOCK_M - 1)) >> Int32(_SWQ_BLOCK_M_SHIFT)
                    pad_val = pad_cnt
                    tile_val = n_swq
                    for sh in cutlass.range_constexpr(5):
                        off = Int32(1 << sh)
                        op = _shfl_up_s32(pad_val, off)
                        ot = _shfl_up_s32(tile_val, off)
                        if lane_id >= off:
                            pad_val = pad_val + op
                            tile_val = tile_val + ot
                    if lane_id == Int32(31):
                        _st_shared_s32(s_wp_u32 + Uint32(warp_id * Int32(4)), pad_val)
                        _st_shared_s32(s_wt_u32 + Uint32(warp_id * Int32(4)), tile_val)
                cute.arch.barrier()

                is_last_stripe = (e_base + Int32(128)) >= num_experts
                if warp_id == Int32(0):
                    wp = Int32(0)
                    wt = Int32(0)
                    if lane_id < Int32(4):
                        wp = _ld_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)))
                        wt = _ld_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)))
                    for sh in cutlass.range_constexpr(2):
                        off = Int32(1 << sh)
                        op = _shfl_up_s32(wp, off)
                        ot = _shfl_up_s32(wt, off)
                        if lane_id >= off:
                            wp = wp + op
                            wt = wt + ot
                    if lane_id < Int32(4):
                        _st_shared_s32(s_wp_u32 + Uint32(lane_id * Int32(4)), wp)
                        _st_shared_s32(s_wt_u32 + Uint32(lane_id * Int32(4)), wt)
                    if is_last_stripe & (lane_id == Int32(3)):
                        st_global_u32(
                            meta_base + Int64(3 * num_experts) * Int64(4), carry_tile + wt
                        )
                cute.arch.barrier()

                if chunk == Int32(0):
                    w_pad_prefix = carry_pad
                    w_tile_prefix = carry_tile
                    if warp_id > Int32(0):
                        w_pad_prefix = w_pad_prefix + _ld_shared_s32(
                            s_wp_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                        )
                        w_tile_prefix = w_tile_prefix + _ld_shared_s32(
                            s_wt_u32 + Uint32((warp_id - Int32(1)) * Int32(4))
                        )
                    pad_start = w_pad_prefix + pad_val - pad_cnt
                    tile_start = w_tile_prefix + tile_val - n_swq
                    if valid_e:
                        st_global_u32(meta_base + e64 * Int64(4), pad_start)
                        st_global_u32(meta_base + (nexp64 + e64) * Int64(4), pad_start + cnt)
                        st_global_u32(
                            meta_base + (Int64(2) * nexp64 + e64) * Int64(4), tile_start
                        )
                carry_pad = carry_pad + _ld_shared_s32(s_wp_u32 + Uint32(12))
                carry_tile = carry_tile + _ld_shared_s32(s_wt_u32 + Uint32(12))
                e_base = e_base + Int32(128)
                if e_base < num_experts:
                    cute.arch.barrier()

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
                n_swq = (cnt + Int32(_SWQ_BLOCK_M - 1)) >> Int32(_SWQ_BLOCK_M_SHIFT)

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
        def fused_quant_gather_v4_kernel(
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
            # Quarter-warp (8 lanes x 16 elems) 128-bit quant+scatter with 2-token SW pipelining.
            bidx, bidy, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            x_base = mX.iterator.toint()
            inv_base = mInverse.iterator.toint()
            a1_base = mA1.iterator.toint()
            a1s_base = mA1Scale.iterator.toint()

            k_blocks = hidden >> Int32(7)
            k4 = bidy
            k_b0 = k4 * Int32(4)
            k_blk = k_b0 + qw

            hidden64 = Int64(hidden)
            row_bytes_x = hidden64 * Int64(2)
            top_k64 = Int64(top_k)
            x_base_off = x_base + Int64(k_blk * 256) + Int64(sl * 32)
            a1_base_q = a1_base + Int64(k_blk * 128) + Int64(sl * 16)
            a1s_base_col = a1s_base + Int64(k4) * stride_ask * Int64(4)
            lane_inv_off = Int64(lane_id) * Int64(4)
            zero_u = Uint32(0)

            num_tokens64 = Int64(num_tokens)
            tok_stride = Int64(grid_x) * Int64(4)
            stride_x = tok_stride * row_bytes_x
            stride_inv = tok_stride * top_k64 * Int64(4)
            waited = Int32(0)
            tok = Int64(bidx) * Int64(4) + Int64(warp_id)

            if (k_b0 + Int32(3)) < k_blocks:
                if tok < num_tokens64:
                    x_row = x_base_off + tok * row_bytes_x
                    inv_row = inv_base + tok * top_k64 * Int64(4)
                    # Prefetch first token x before griddepcontrol_wait (overlaps sort via PDL).
                    u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row)
                    u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(16))
                    cur_dst = Int32(-1)
                    while tok < num_tokens64:
                        q0, q1, q2, q3, e_raw = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(
                            u0, u1, u2, u3, u4, u5, u6, u7
                        )
                        packed = _fp8_pack_qwarp_exps(e_raw)

                        if waited == Int32(0):
                            if const_expr(self.sort_mode > 0):
                                cute.arch.griddepcontrol_wait()
                            waited = Int32(1)
                            if top_k <= Int32(32):
                                if lane_id < top_k:
                                    cur_dst = ld_global_s32(inv_row + lane_inv_off)

                        tok_next = tok + tok_stride
                        next_dst = Int32(-1)
                        if tok_next < num_tokens64:
                            # Prefetch next token x + inv behind current token's scatter stores.
                            x_row = x_row + stride_x
                            u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row)
                            u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(16))
                            if top_k <= Int32(32):
                                if lane_id < top_k:
                                    next_dst = ld_global_s32(inv_row + stride_inv + lane_inv_off)

                        if top_k <= Int32(32):
                            k_idx = Int32(0)
                            k_lim = top_k - Int32(1)
                            while k_idx < k_lim:
                                dst0 = Int64(_shfl_idx_s32(cur_dst, k_idx))
                                dst1 = Int64(_shfl_idx_s32(cur_dst, k_idx + Int32(1)))
                                if dst0 >= Int64(0):
                                    st_global_v4_u32(a1_base_q + dst0 * hidden64, q0, q1, q2, q3)
                                    if lane_id == Int32(0):
                                        st_global_u32(a1s_base_col + dst0 * Int64(4), packed)
                                if dst1 >= Int64(0):
                                    st_global_v4_u32(a1_base_q + dst1 * hidden64, q0, q1, q2, q3)
                                    if lane_id == Int32(0):
                                        st_global_u32(a1s_base_col + dst1 * Int64(4), packed)
                                k_idx = k_idx + Int32(2)
                            if k_idx < top_k:
                                dst0 = Int64(_shfl_idx_s32(cur_dst, k_idx))
                                if dst0 >= Int64(0):
                                    st_global_v4_u32(a1_base_q + dst0 * hidden64, q0, q1, q2, q3)
                                    if lane_id == Int32(0):
                                        st_global_u32(a1s_base_col + dst0 * Int64(4), packed)
                        else:
                            k_idx = Int32(0)
                            while k_idx < top_k:
                                dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                                if dst >= Int64(0):
                                    st_global_v4_u32(a1_base_q + dst * hidden64, q0, q1, q2, q3)
                                    if lane_id == Int32(0):
                                        st_global_u32(a1s_base_col + dst * Int64(4), packed)
                                k_idx = k_idx + Int32(1)
                        cur_dst = next_dst
                        inv_row = inv_row + stride_inv
                        tok = tok_next
            else:
                in_k = k_blk < k_blocks
                while tok < num_tokens64:
                    x_row = x_base_off + tok * row_bytes_x
                    inv_row = inv_base + tok * top_k64 * Int64(4)
                    u0, u1, u2, u3 = zero_u, zero_u, zero_u, zero_u
                    u4, u5, u6, u7 = zero_u, zero_u, zero_u, zero_u
                    if in_k:
                        u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row)
                        u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(16))
                    q0, q1, q2, q3, e_raw = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(
                        u0, u1, u2, u3, u4, u5, u6, u7
                    )
                    e_valid = zero_u
                    if in_k:
                        e_valid = e_raw
                    packed = _fp8_pack_qwarp_exps(e_valid)

                    if waited == Int32(0):
                        if const_expr(self.sort_mode > 0):
                            cute.arch.griddepcontrol_wait()
                        waited = Int32(1)

                    if top_k <= Int32(32):
                        my_dst = Int32(-1)
                        if lane_id < top_k:
                            my_dst = ld_global_s32(inv_row + lane_inv_off)
                        k_idx = Int32(0)
                        while k_idx < top_k:
                            dst = Int64(_shfl_idx_s32(my_dst, k_idx))
                            if dst >= Int64(0):
                                if in_k:
                                    st_global_v4_u32(a1_base_q + dst * hidden64, q0, q1, q2, q3)
                                if lane_id == Int32(0):
                                    st_global_u32(a1s_base_col + dst * Int64(4), packed)
                            k_idx = k_idx + Int32(1)
                    else:
                        k_idx = Int32(0)
                        while k_idx < top_k:
                            dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                            if dst >= Int64(0):
                                if in_k:
                                    st_global_v4_u32(a1_base_q + dst * hidden64, q0, q1, q2, q3)
                                if lane_id == Int32(0):
                                    st_global_u32(a1s_base_col + dst * Int64(4), packed)
                            k_idx = k_idx + Int32(1)
                    tok = tok + tok_stride
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def fused_quant_gather_fullrow5_kernel(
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
            # Fuse all 5 k4 groups (H=2560) per warp: 1x inv read, contiguous 2560B row scatter, L2-pinned scale.
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            x_base = mX.iterator.toint()
            inv_base = mInverse.iterator.toint()
            a1_base = mA1.iterator.toint()
            a1s_base = mA1Scale.iterator.toint()

            hidden64 = Int64(hidden)
            row_bytes_x = hidden64 * Int64(2)
            top_k64 = Int64(top_k)
            stride_ask_b = stride_ask * Int64(4)
            x_sl_off = Int64(qw * 256) + Int64(sl * 32)
            a1_sl_off = Int64(qw * 128) + Int64(sl * 16)
            lane_inv_off = Int64(lane_id) * Int64(4)

            num_tokens64 = Int64(num_tokens)
            tok_stride = Int64(grid_x) * Int64(4)
            stride_x = tok_stride * row_bytes_x
            stride_inv = tok_stride * top_k64 * Int64(4)
            waited = Int32(0)
            tok = Int64(bidx) * Int64(4) + Int64(warp_id)
            x_row = x_base + x_sl_off + tok * row_bytes_x
            inv_row = inv_base + tok * top_k64 * Int64(4)

            while tok < num_tokens64:
                u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + Int64(0))
                u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(16))
                q00, q01, q02, q03, e0 = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(u0, u1, u2, u3, u4, u5, u6, u7)
                p0 = _fp8_pack_qwarp_exps(e0)

                u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + Int64(1024))
                u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(1040))
                q10, q11, q12, q13, e1 = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(u0, u1, u2, u3, u4, u5, u6, u7)
                p1 = _fp8_pack_qwarp_exps(e1)

                u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + Int64(2048))
                u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(2064))
                q20, q21, q22, q23, e2 = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(u0, u1, u2, u3, u4, u5, u6, u7)
                p2 = _fp8_pack_qwarp_exps(e2)

                u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + Int64(3072))
                u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(3088))
                q30, q31, q32, q33, e3 = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(u0, u1, u2, u3, u4, u5, u6, u7)
                p3 = _fp8_pack_qwarp_exps(e3)

                u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + Int64(4096))
                u4, u5, u6, u7 = ld_global_cs_v4_u32(x_row + Int64(4112))
                q40, q41, q42, q43, e4 = _fp8_quant16_bf16_qwarp_ue8m0_f32x2(u0, u1, u2, u3, u4, u5, u6, u7)
                p4 = _fp8_pack_qwarp_exps(e4)

                if waited == Int32(0):
                    if const_expr(self.sort_mode > 0):
                        cute.arch.griddepcontrol_wait()
                    waited = Int32(1)

                my_dst = Int32(-1)
                if lane_id < top_k:
                    my_dst = ld_global_s32(inv_row + lane_inv_off)

                k_idx = Int32(0)
                while k_idx < top_k:
                    dst = Int64(_shfl_idx_s32(my_dst, k_idx))
                    if dst >= Int64(0):
                        rb = a1_base + dst * hidden64 + a1_sl_off
                        st_global_v4_u32(rb + Int64(0),    q00, q01, q02, q03)
                        st_global_v4_u32(rb + Int64(512),  q10, q11, q12, q13)
                        st_global_v4_u32(rb + Int64(1024), q20, q21, q22, q23)
                        st_global_v4_u32(rb + Int64(1536), q30, q31, q32, q33)
                        st_global_v4_u32(rb + Int64(2048), q40, q41, q42, q43)
                        if lane_id == Int32(0):
                            sb = a1s_base + dst * Int64(4)
                            _st_u32_l2_evict_last(sb, p0)
                            _st_u32_l2_evict_last(sb + stride_ask_b, p1)
                            _st_u32_l2_evict_last(sb + Int64(2) * stride_ask_b, p2)
                            _st_u32_l2_evict_last(sb + Int64(3) * stride_ask_b, p3)
                            _st_u32_l2_evict_last(sb + Int64(4) * stride_ask_b, p4)
                    k_idx = k_idx + Int32(1)
                x_row = x_row + stride_x
                inv_row = inv_row + stride_inv
                tok = tok + tok_stride
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def gather_prequant_v4_kernel(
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
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            x_base = mX.iterator.toint()
            xs_base = mXScale.iterator.toint()
            inv_base = mInverse.iterator.toint()
            a1_base = mA1.iterator.toint()
            a1s_base = mA1Scale.iterator.toint()

            k_blocks = hidden >> Int32(7)
            k4 = bidy
            k_b0 = k4 * Int32(4)
            k_blk = k_b0 + qw
            hidden64 = Int64(hidden)
            top_k64 = Int64(top_k)
            q_off = Int64(k_blk * 128) + Int64(sl * 16)
            xs_k_byte = Int64(k4) * stride_xsk * Int64(4)
            s_col_byte = Int64(k4) * stride_ask * Int64(4)
            zero_u = Uint32(0)

            num_tokens64 = Int64(num_tokens)
            tok_stride = Int64(grid_x) * Int64(4)
            waited = Int32(0)
            tok = Int64(bidx) * Int64(4) + Int64(warp_id)
            in_k = k_blk < k_blocks

            while tok < num_tokens64:
                x_row = x_base + tok * hidden64
                inv_row = inv_base + tok * top_k64 * Int64(4)
                s_val = Int32(0)
                if lane_id == Int32(0):
                    s_val = ld_global_s32(xs_base + tok * stride_xsm * Int64(4) + xs_k_byte)
                u0, u1, u2, u3 = zero_u, zero_u, zero_u, zero_u
                if in_k:
                    u0, u1, u2, u3 = ld_global_cs_v4_u32(x_row + q_off)
                if waited == Int32(0):
                    if const_expr(self.sort_mode > 0):
                        cute.arch.griddepcontrol_wait()
                    waited = Int32(1)
                if top_k <= Int32(32):
                    my_dst = Int32(-1)
                    if lane_id < top_k:
                        my_dst = ld_global_s32(inv_row + Int64(lane_id) * Int64(4))
                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(_shfl_idx_s32(my_dst, k_idx))
                        if dst >= Int64(0):
                            if in_k:
                                st_global_v4_u32(a1_base + dst * hidden64 + q_off, u0, u1, u2, u3)
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, s_val)
                        k_idx = k_idx + Int32(1)
                else:
                    k_idx = Int32(0)
                    while k_idx < top_k:
                        dst = Int64(ld_global_s32(inv_row + Int64(k_idx) * Int64(4)))
                        if dst >= Int64(0):
                            if in_k:
                                st_global_v4_u32(a1_base + dst * hidden64 + q_off, u0, u1, u2, u3)
                            if lane_id == Int32(0):
                                st_global_u32(a1s_base + dst * Int64(4) + s_col_byte, s_val)
                        k_idx = k_idx + Int32(1)
                tok = tok + tok_stride
            cute.arch.griddepcontrol_launch_dependents()

    class _Fp8MoeSwiGLUQuantRunner:
        """Zero-SMEM 100%-occupancy half-warp v4.u32 SwiGLU/SiTU + packed INT32 UE8M0 quant kernel."""

        def __init__(self, gate_softcap: float = 0.0, up_softcap: float = 0.0, swiglu_limit: float = 0.0):
            self.threads = 128  # 4 warps = _SWQ_BLOCK_M rows per tile (16 CTAs/SM = 64 warps/SM)
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.swiglu_limit = float(swiglu_limit)
            self.use_situ = (self.gate_softcap > 0.0) or (self.up_softcap > 0.0)
            self.use_swiglu_limit = self.swiglu_limit > 0.0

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

                            if const_expr(self.use_situ):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _situ_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_limit_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.swiglu_limit,
                                )
                            else:
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3
                                )
                            qa_lo, qa_hi, eb_p0 = _quant_8_f32_halfwarp(
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p0 * 128) + hl_q_off, qa_lo, qa_hi)

                            if const_expr(self.use_situ):
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _situ_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_limit_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                    self.swiglu_limit,
                                )
                            else:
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
                            if const_expr(self.use_situ):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _situ_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_limit_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.swiglu_limit,
                                )
                            else:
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
                                if const_expr(self.use_situ):
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _situ_bf16_x8(
                                        gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                        self.gate_softcap, self.up_softcap,
                                    )
                                elif const_expr(self.use_swiglu_limit):
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_limit_bf16_x8(
                                        gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                        self.swiglu_limit,
                                    )
                                else:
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
        """128-bit vectorized 2D PDL-overlapped 0-ULP K=8 slot combine (exact ``_wcomb_k8`` tree)."""

        def __init__(self):
            self.threads = 64  # 2 warps * 8 BF16 = 512 elems/tile (0% waste for H in {2048,2560,4096,6144})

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
                    ib = inv_base + tok * Int64(32)
                    wb = w_base + tok * Int64(32)
                    i0 = ld_global_s32(ib + Int64(0))
                    i1 = ld_global_s32(ib + Int64(4))
                    i2 = ld_global_s32(ib + Int64(8))
                    i3 = ld_global_s32(ib + Int64(12))
                    i4 = ld_global_s32(ib + Int64(16))
                    i5 = ld_global_s32(ib + Int64(20))
                    i6 = ld_global_s32(ib + Int64(24))
                    i7 = ld_global_s32(ib + Int64(28))

                    if (i0 & i1 & i2 & i3 & i4 & i5 & i6 & i7) >= Int32(0):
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

                        # Compute pair (0, 4) via packed f32x2; prefetch (2, 6).
                        t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_bf16x8_f32x2(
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

                        # Compute pair (1, 5) -> (p04 + p15); prefetch (3, 7).
                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                            c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                        )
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
                        t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                        t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                        t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                        t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)

                        # Compute pair (2, 6) -> ((p04 + p15) + p26).
                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                            a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                        )
                        t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                        t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                        t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                        t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)

                        # Compute pair (3, 7) -> (((p04 + p15) + p26) + p37) (exact _wcomb_k8 tree).
                        p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                            c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                        )
                        t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                        t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                        t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                        t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)

                        # Branchless IEEE-754 RN -0.0 -> +0.0 canonicalization.
                        t0, t1 = _add_rn_f32x2(t0, t1, zero_f, zero_f)
                        t2, t3 = _add_rn_f32x2(t2, t3, zero_f, zero_f)
                        t4, t5 = _add_rn_f32x2(t4, t5, zero_f, zero_f)
                        t6, t7 = _add_rn_f32x2(t6, t7, zero_f, zero_f)

                        st_global_v4_u32(
                            out_col + tok * row_bytes,
                            pack_bf16x2(t0, t1),
                            pack_bf16x2(t2, t3),
                            pack_bf16x2(t4, t5),
                            pack_bf16x2(t6, t7),
                        )
                    else:
                        st_global_v4_u32(
                            out_col + tok * row_bytes, zero_u, zero_u, zero_u, zero_u
                        )
                    tok = tok + grid_x64


    class _Fp8MoeSwiGLUQuantFc1Runner:
        """Training variant of ``_Fp8MoeSwiGLUQuantRunner`` that also compacts & b16x2-interleaves ``fc1``."""

        def __init__(self, gate_softcap: float = 0.0, up_softcap: float = 0.0, swiglu_limit: float = 0.0):
            self.threads = 128
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.swiglu_limit = float(swiglu_limit)
            self.use_situ = (self.gate_softcap > 0.0) or (self.up_softcap > 0.0)
            self.use_swiglu_limit = self.swiglu_limit > 0.0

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

                            if const_expr(self.use_situ):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _situ_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_limit_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.swiglu_limit,
                                )
                            else:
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

                            if const_expr(self.use_situ):
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _situ_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_limit_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                    self.swiglu_limit,
                                )
                            else:
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_bf16_x8(
                                    gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3
                                )
                            qb_lo, qb_hi, eb_p1 = _quant_8_f32_halfwarp(
                                yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7
                            )
                            _st_global_v2_u32(q_row + Int64(k_p1 * 128) + hl_q_off, qb_lo, qb_hi)

                            packed = _pack_halfwarp_exps(Uint32(eb_p0), Uint32(eb_p1))
                            if lane_id == Int32(0):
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
                            if const_expr(self.use_situ):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _situ_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.gate_softcap, self.up_softcap,
                                )
                            elif const_expr(self.use_swiglu_limit):
                                ya0, ya1, ya2, ya3, ya4, ya5, ya6, ya7 = _swiglu_limit_bf16_x8(
                                    ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3,
                                    self.swiglu_limit,
                                )
                            else:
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
                                if const_expr(self.use_situ):
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _situ_bf16_x8(
                                        gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                        self.gate_softcap, self.up_softcap,
                                    )
                                elif const_expr(self.use_swiglu_limit):
                                    yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7 = _swiglu_limit_bf16_x8(
                                        gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3,
                                        self.swiglu_limit,
                                    )
                                else:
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

                            packed = _pack_halfwarp_exps(Uint32(eb_p0), Uint32(eb_p1))
                            if lane_id == Int32(0):
                                st_global_u32(
                                    a2s_base + (row + Int64(k4) * stride_ask) * Int64(4),
                                    packed,
                                )
                        k4 = k4 + Int32(1)
                tile = tile + grid_x
            cute.arch.griddepcontrol_launch_dependents()

    class _Fp8MoeCombineK10Runner:
        """128-bit vectorized 2D PDL-overlapped 0-ULP packed f32x2 K=10 slot combine (exact ``_wcomb_k10`` tree)."""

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
                            t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_bf16x8_f32x2(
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
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                            )
                            t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                            t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                            t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                            t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)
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
                            s0, s1, s2, s3, s4, s5, s6, s7 = _pair_wsum_bf16x8_f32x2(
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
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                            )
                            s0, s1 = _add_rn_f32x2(s0, s1, p0, p1)
                            s2, s3 = _add_rn_f32x2(s2, s3, p2, p3)
                            s4, s5 = _add_rn_f32x2(s4, s5, p4, p5)
                            s6, s7 = _add_rn_f32x2(s6, s7, p6, p7)
                        if (i2 & i6 & i3 & i7) >= Int32(0):
                            t0, t1 = _add_rn_f32x2(t0, t1, s0, s1)
                            t2, t3 = _add_rn_f32x2(t2, t3, s2, s3)
                            t4, t5 = _add_rn_f32x2(t4, t5, s4, s5)
                            t6, t7 = _add_rn_f32x2(t6, t7, s6, s7)

                        # Compute (8, 9) -> total = (q0 + q1) + (8+9).
                        if (i8 & i9) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                a0, a1, a2, a3, w8, b0, b1, b2, b3, w9
                            )
                            t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                            t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                            t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                            t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)

                        # Canonicalize -0.0 -> +0.0 via IEEE754 RN add(+0.0) (branchless, exact).
                        t0, t1 = _add_rn_f32x2(t0, t1, zero_f, zero_f)
                        t2, t3 = _add_rn_f32x2(t2, t3, zero_f, zero_f)
                        t4, t5 = _add_rn_f32x2(t4, t5, zero_f, zero_f)
                        t6, t7 = _add_rn_f32x2(t6, t7, zero_f, zero_f)
                        st_global_v4_u32(
                            out_col + tok * row_bytes,
                            pack_bf16x2(t0, t1),
                            pack_bf16x2(t2, t3),
                            pack_bf16x2(t4, t5),
                            pack_bf16x2(t6, t7),
                        )
                    else:
                        st_global_v4_u32(
                            out_col + tok * row_bytes, zero_u, zero_u, zero_u, zero_u
                        )
                    tok = tok + grid_x64

    class _Fp8MoeSwiGLUQuantOptRunner:
        """Route A: 0-SMEM 128t non-persistent 4-row/warp SwiGLU+quant with 0%-waste packed tail (0-ULP)."""

        def __init__(self):
            self.threads = 128  # 4 warps = 2 groups of 2 warps (each warp handles 4 rows)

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
            tiles_per_group,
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
                tiles_per_group,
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
            tiles_per_group,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            group_id = warp_id >> Int32(1)
            sub = warp_id & Int32(1)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)

            meta_base = mMeta.iterator.toint()
            total_tiles = ld_global_s32(meta_base + Int64(3 * num_experts) * Int64(4))
            tile_start = (bidx * Int32(2) + group_id) * tiles_per_group

            if tile_start < total_tiles:
                gu_base = mGateUp.iterator.toint()
                a2_base = mA2.iterator.toint()
                a2s_base = mA2Scale.iterator.toint()

                inter_blocks = intermediate >> Int32(7)
                rem = inter_blocks & Int32(3)
                full_blocks = inter_blocks - rem
                inter64 = Int64(intermediate)
                gu_row_bytes = inter64 * Int64(4)
                gu_base_sl = gu_base + Int64(sl * Int32(32))
                gu_up_sl = gu_base_sl + inter64 * Int64(2)
                a2_base_sl = a2_base + Int64(sl * Int32(16))
                stride_ask_bytes = stride_ask * Int64(4)
                cu_off = Int32(2) * num_experts
                zero_u = Uint32(0)

                # First binary search runs before griddepcontrol_wait to overlap GEMM1 epilogue.
                lo = Int32(0)
                hi = num_experts
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    c_mid = ld_global_s32(meta_base + Int64(cu_off + mid) * Int64(4))
                    if c_mid <= tile_start:
                        lo = mid
                    else:
                        hi = mid
                e_start = ld_global_s32(meta_base + Int64(lo) * Int64(4))
                e_end = ld_global_s32(meta_base + Int64(num_experts + lo) * Int64(4))
                e_tile0 = ld_global_s32(meta_base + Int64(cu_off + lo) * Int64(4))
                e_tile_next = ld_global_s32(meta_base + Int64(cu_off + lo + Int32(1)) * Int64(4))

                cute.arch.griddepcontrol_wait()

                tile_end = tile_start + tiles_per_group
                if tile_end > total_tiles:
                    tile_end = total_tiles

                tile = tile_start
                while tile < tile_end:
                    if tile >= e_tile_next:
                        lo = lo + Int32(1)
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
                        e_tile_next = ld_global_s32(
                            meta_base + Int64(cu_off + lo + Int32(1)) * Int64(4)
                        )

                    r0 = Int64(e_start) + Int64(
                        (tile - e_tile0) * Int32(_SWQ_BLOCK_M) + sub * Int32(4)
                    )
                    e_end64 = Int64(e_end)

                    if (r0 + Int64(3)) < e_end64:
                        gu_r0 = gu_base_sl + r0 * gu_row_bytes
                        up_r0 = gu_up_sl + r0 * gu_row_bytes
                        q_r0 = a2_base_sl + r0 * inter64
                        a2s_r0 = a2s_base + r0 * Int64(4)

                        k4 = Int32(0)
                        k_b0 = Int32(0)
                        while k_b0 < full_blocks:
                            k_blk = k_b0 + qw
                            g_koff = Int64(k_blk * Int32(256))
                            q_koff = Int64(k_blk * Int32(128))
                            a2s_col = a2s_r0 + Int64(k4) * stride_ask_bytes
                            gu_cur = gu_r0 + g_koff
                            up_cur = up_r0 + g_koff
                            q_cur = q_r0 + q_koff
                            r_sub = Int32(0)
                            while r_sub < Int32(4):
                                ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_cur)
                                ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_cur + Int64(16))
                                ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_cur)
                                ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_cur + Int64(16))
                                q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                    ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                    ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                                )
                                st_global_v4_u32(q_cur, q0, q1, q2, q3)
                                packed = _fp8_pack_qwarp_exps(eb)
                                if lane_id == Int32(0):
                                    st_global_u32(a2s_col + Int64(r_sub * Int32(4)), packed)
                                gu_cur = gu_cur + gu_row_bytes
                                up_cur = up_cur + gu_row_bytes
                                q_cur = q_cur + inter64
                                r_sub = r_sub + Int32(1)
                            k4 = k4 + Int32(1)
                            k_b0 = k_b0 + Int32(4)

                        # 0%-waste packed tail for rem in {1, 2} (e.g. I=640, 256, 768, 1280).
                        if rem == Int32(1):
                            g_off = Int64(qw) * gu_row_bytes + Int64(k_b0 * Int32(256))
                            q_off = Int64(qw) * inter64 + Int64(k_b0 * Int32(128))
                            ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_r0 + g_off)
                            ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_r0 + g_off + Int64(16))
                            ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_r0 + g_off)
                            ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_r0 + g_off + Int64(16))
                            q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                            )
                            st_global_v4_u32(q_r0 + q_off, q0, q1, q2, q3)
                            if sl == Int32(0):
                                st_global_u32(
                                    a2s_r0 + Int64(k4) * stride_ask_bytes + Int64(qw * Int32(4)),
                                    eb,
                                )
                        elif rem == Int32(2):
                            a2s_col = a2s_r0 + Int64(k4) * stride_ask_bytes
                            p_idx = Int32(0)
                            while p_idx < Int32(2):
                                r_sub = p_idx * Int32(2) + (qw >> Int32(1))
                                k_blk = k_b0 + (qw & Int32(1))
                                g_off = Int64(r_sub) * gu_row_bytes + Int64(k_blk * Int32(256))
                                q_off = Int64(r_sub) * inter64 + Int64(k_blk * Int32(128))
                                ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_r0 + g_off)
                                ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_r0 + g_off + Int64(16))
                                ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_r0 + g_off)
                                ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_r0 + g_off + Int64(16))
                                q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                    ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                    ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                                )
                                st_global_v4_u32(q_r0 + q_off, q0, q1, q2, q3)
                                eb_hi = Uint32(_shfl_idx_s32(Int32(eb), lane_id | Int32(8)))
                                if (lane_id & Int32(15)) == Int32(0):
                                    st_global_u32(
                                        a2s_col + Int64(r_sub * Int32(4)),
                                        eb | (eb_hi << Uint32(8)),
                                    )
                                p_idx = p_idx + Int32(1)
                        elif rem == Int32(3):
                            in_k = qw < Int32(3)
                            k_blk = k_b0 + qw
                            g_koff = Int64(k_blk * Int32(256))
                            q_koff = Int64(k_blk * Int32(128))
                            a2s_col = a2s_r0 + Int64(k4) * stride_ask_bytes
                            gu_cur = gu_r0 + g_koff
                            up_cur = up_r0 + g_koff
                            q_cur = q_r0 + q_koff
                            r_sub = Int32(0)
                            while r_sub < Int32(4):
                                ga0, ga1, ga2, ga3 = zero_u, zero_u, zero_u, zero_u
                                ga4, ga5, ga6, ga7 = zero_u, zero_u, zero_u, zero_u
                                ua0, ua1, ua2, ua3 = zero_u, zero_u, zero_u, zero_u
                                ua4, ua5, ua6, ua7 = zero_u, zero_u, zero_u, zero_u
                                if in_k:
                                    ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_cur)
                                    ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_cur + Int64(16))
                                    ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_cur)
                                    ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_cur + Int64(16))
                                q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                    ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                    ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                                )
                                e_valid = zero_u
                                if in_k:
                                    st_global_v4_u32(q_cur, q0, q1, q2, q3)
                                    e_valid = eb
                                packed = _fp8_pack_qwarp_exps(e_valid)
                                if lane_id == Int32(0):
                                    st_global_u32(a2s_col + Int64(r_sub * Int32(4)), packed)
                                gu_cur = gu_cur + gu_row_bytes
                                up_cur = up_cur + gu_row_bytes
                                q_cur = q_cur + inter64
                                r_sub = r_sub + Int32(1)
                    elif r0 < e_end64:
                        r_lim = r0 + Int64(4)
                        if r_lim > e_end64:
                            r_lim = e_end64
                        r_cur = r0
                        while r_cur < r_lim:
                            gu_row = gu_base_sl + r_cur * gu_row_bytes
                            up_row = gu_up_sl + r_cur * gu_row_bytes
                            q_row = a2_base_sl + r_cur * inter64
                            a2s_row = a2s_base + r_cur * Int64(4)
                            k4 = Int32(0)
                            k_b0 = Int32(0)
                            while k_b0 < full_blocks:
                                k_blk = k_b0 + qw
                                g_koff = Int64(k_blk * Int32(256))
                                ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_row + g_koff)
                                ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(
                                    gu_row + g_koff + Int64(16)
                                )
                                ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_row + g_koff)
                                ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(
                                    up_row + g_koff + Int64(16)
                                )
                                q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                    ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                    ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                                )
                                st_global_v4_u32(
                                    q_row + Int64(k_blk * Int32(128)), q0, q1, q2, q3
                                )
                                packed = _fp8_pack_qwarp_exps(eb)
                                if lane_id == Int32(0):
                                    st_global_u32(a2s_row + Int64(k4) * stride_ask_bytes, packed)
                                k4 = k4 + Int32(1)
                                k_b0 = k_b0 + Int32(4)

                            if k_b0 < inter_blocks:
                                k_blk = k_b0 + qw
                                in_k = k_blk < inter_blocks
                                ga0, ga1, ga2, ga3 = zero_u, zero_u, zero_u, zero_u
                                ga4, ga5, ga6, ga7 = zero_u, zero_u, zero_u, zero_u
                                ua0, ua1, ua2, ua3 = zero_u, zero_u, zero_u, zero_u
                                ua4, ua5, ua6, ua7 = zero_u, zero_u, zero_u, zero_u
                                if in_k:
                                    g_koff = Int64(k_blk * Int32(256))
                                    ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_row + g_koff)
                                    ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(
                                        gu_row + g_koff + Int64(16)
                                    )
                                    ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_row + g_koff)
                                    ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(
                                        up_row + g_koff + Int64(16)
                                    )
                                q0, q1, q2, q3, eb = _swiglu_quant16_bf16_qwarp_ue8m0(
                                    ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                    ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                                )
                                e_valid = zero_u
                                if in_k:
                                    st_global_v4_u32(
                                        q_row + Int64(k_blk * Int32(128)), q0, q1, q2, q3
                                    )
                                    e_valid = eb
                                packed = _fp8_pack_qwarp_exps(e_valid)
                                if lane_id == Int32(0):
                                    st_global_u32(a2s_row + Int64(k4) * stride_ask_bytes, packed)
                            r_cur = r_cur + Int64(1)
                    tile = tile + Int32(1)
            cute.arch.griddepcontrol_launch_dependents()

    class _Fp8MoeCombineK10OptRunner:
        """Route A: high-occupancy 64t (h_tiles=5 for H=2560, 12 for H=6144) + .cs exact K=10 combine."""

        def __init__(self):
            self.threads = 64  # 2 warps * 8 BF16 = 512 elems/tile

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
        def kernel(self, mOut2, mInverse, mWeights, mOut, num_tokens, hidden):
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

                    if (i0 & i1 & i2 & i3 & i4 & i5 & i6 & i7 & i8 & i9) >= Int32(0):
                        if waited == Int32(0):
                            cute.arch.griddepcontrol_wait()
                            waited = Int32(1)

                        # Preserve exact _wcomb_k10 tree + non-FFMA2 _pair_wsum_bf16x8_f32x2.
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w0 = zero_f
                        if i0 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(out2_col + Int64(i0) * row_bytes)
                            w0 = ld_global_f32(wb + Int64(0))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w4 = zero_f
                        if i4 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(out2_col + Int64(i4) * row_bytes)
                            w4 = ld_global_f32(wb + Int64(16))
                        c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                        w1 = zero_f
                        if i1 >= Int32(0):
                            c0, c1, c2, c3 = ld_global_cs_v4_u32(out2_col + Int64(i1) * row_bytes)
                            w1 = ld_global_f32(wb + Int64(4))
                        d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                        w5 = zero_f
                        if i5 >= Int32(0):
                            d0, d1, d2, d3 = ld_global_cs_v4_u32(out2_col + Int64(i5) * row_bytes)
                            w5 = ld_global_f32(wb + Int64(20))

                        t0, t1, t2, t3 = zero_f, zero_f, zero_f, zero_f
                        t4, t5, t6, t7 = zero_f, zero_f, zero_f, zero_f
                        if (i0 & i4) >= Int32(0):
                            t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_bf16x8_f32x2(
                                a0, a1, a2, a3, w0, b0, b1, b2, b3, w4
                            )
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w2 = zero_f
                        if i2 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(out2_col + Int64(i2) * row_bytes)
                            w2 = ld_global_f32(wb + Int64(8))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w6 = zero_f
                        if i6 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(out2_col + Int64(i6) * row_bytes)
                            w6 = ld_global_f32(wb + Int64(24))

                        if (i1 & i5) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                c0, c1, c2, c3, w1, d0, d1, d2, d3, w5
                            )
                            t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                            t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                            t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                            t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)
                        c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                        w3 = zero_f
                        if i3 >= Int32(0):
                            c0, c1, c2, c3 = ld_global_cs_v4_u32(out2_col + Int64(i3) * row_bytes)
                            w3 = ld_global_f32(wb + Int64(12))
                        d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                        w7 = zero_f
                        if i7 >= Int32(0):
                            d0, d1, d2, d3 = ld_global_cs_v4_u32(out2_col + Int64(i7) * row_bytes)
                            w7 = ld_global_f32(wb + Int64(28))

                        s0, s1, s2, s3 = zero_f, zero_f, zero_f, zero_f
                        s4, s5, s6, s7 = zero_f, zero_f, zero_f, zero_f
                        if (i2 & i6) >= Int32(0):
                            s0, s1, s2, s3, s4, s5, s6, s7 = _pair_wsum_bf16x8_f32x2(
                                a0, a1, a2, a3, w2, b0, b1, b2, b3, w6
                            )
                        a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                        w8 = zero_f
                        if i8 >= Int32(0):
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(out2_col + Int64(i8) * row_bytes)
                            w8 = ld_global_f32(wb + Int64(32))
                        b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                        w9 = zero_f
                        if i9 >= Int32(0):
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(out2_col + Int64(i9) * row_bytes)
                            w9 = ld_global_f32(wb + Int64(36))
                        if (i3 & i7) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                c0, c1, c2, c3, w3, d0, d1, d2, d3, w7
                            )
                            s0, s1 = _add_rn_f32x2(s0, s1, p0, p1)
                            s2, s3 = _add_rn_f32x2(s2, s3, p2, p3)
                            s4, s5 = _add_rn_f32x2(s4, s5, p4, p5)
                            s6, s7 = _add_rn_f32x2(s6, s7, p6, p7)
                        if (i2 & i6 & i3 & i7) >= Int32(0):
                            t0, t1 = _add_rn_f32x2(t0, t1, s0, s1)
                            t2, t3 = _add_rn_f32x2(t2, t3, s2, s3)
                            t4, t5 = _add_rn_f32x2(t4, t5, s4, s5)
                            t6, t7 = _add_rn_f32x2(t6, t7, s6, s7)

                        if (i8 & i9) >= Int32(0):
                            p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_bf16x8_f32x2(
                                a0, a1, a2, a3, w8, b0, b1, b2, b3, w9
                            )
                            t0, t1 = _add_rn_f32x2(t0, t1, p0, p1)
                            t2, t3 = _add_rn_f32x2(t2, t3, p2, p3)
                            t4, t5 = _add_rn_f32x2(t4, t5, p4, p5)
                            t6, t7 = _add_rn_f32x2(t6, t7, p6, p7)

                        t0, t1 = _add_rn_f32x2(t0, t1, zero_f, zero_f)
                        t2, t3 = _add_rn_f32x2(t2, t3, zero_f, zero_f)
                        t4, t5 = _add_rn_f32x2(t4, t5, zero_f, zero_f)
                        t6, t7 = _add_rn_f32x2(t6, t7, zero_f, zero_f)
                        st_global_cs_v4_u32(
                            out_col + tok * row_bytes,
                            pack_bf16x2(t0, t1),
                            pack_bf16x2(t2, t3),
                            pack_bf16x2(t4, t5),
                            pack_bf16x2(t6, t7),
                        )
                    else:
                        st_global_cs_v4_u32(
                            out_col + tok * row_bytes, zero_u, zero_u, zero_u, zero_u
                        )
                    tok = tok + grid_x64

    class _Fp8MoeCombineK6Runner:
        """128-bit vectorized PDL-overlapped 0-ULP K=6 slot combine (exact ``((0+1)+(2+3))+(4+5)``)."""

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
                ib = inv_base + tok * Int64(24)
                wb = w_base + tok * Int64(24)
                i0 = Int64(ld_global_s32(ib + Int64(0)))
                i1 = Int64(ld_global_s32(ib + Int64(4)))
                i2 = Int64(ld_global_s32(ib + Int64(8)))
                i3 = Int64(ld_global_s32(ib + Int64(12)))
                i4 = Int64(ld_global_s32(ib + Int64(16)))
                i5 = Int64(ld_global_s32(ib + Int64(20)))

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

                if waited == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)

                r0 = out2_base + i0 * row_bytes
                r1 = out2_base + i1 * row_bytes
                r2 = out2_base + i2 * row_bytes
                r3 = out2_base + i3 * row_bytes
                r4 = out2_base + i4 * row_bytes
                r5 = out2_base + i5 * row_bytes
                out_row = out_base + tok * row_bytes

                col = tidx * Int32(8)
                while col < hidden:
                    c_byte = Int64(col) * Int64(2)

                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                    if i0 >= Int64(0):
                        a0, a1, a2, a3 = ld_global_v4_u32(r0 + c_byte)
                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                    if i1 >= Int64(0):
                        b0, b1, b2, b3 = ld_global_v4_u32(r1 + c_byte)
                    c0, c1, c2, c3 = zero_u, zero_u, zero_u, zero_u
                    if i2 >= Int64(0):
                        c0, c1, c2, c3 = ld_global_v4_u32(r2 + c_byte)
                    d0, d1, d2, d3 = zero_u, zero_u, zero_u, zero_u
                    if i3 >= Int64(0):
                        d0, d1, d2, d3 = ld_global_v4_u32(r3 + c_byte)

                    t0, t1, t2, t3, t4, t5, t6, t7 = _pair_wsum_x8(
                        a0, a1, a2, a3, w0, b0, b1, b2, b3, w1
                    )
                    a0, a1, a2, a3 = zero_u, zero_u, zero_u, zero_u
                    if i4 >= Int64(0):
                        a0, a1, a2, a3 = ld_global_v4_u32(r4 + c_byte)
                    b0, b1, b2, b3 = zero_u, zero_u, zero_u, zero_u
                    if i5 >= Int64(0):
                        b0, b1, b2, b3 = ld_global_v4_u32(r5 + c_byte)

                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                        c0, c1, c2, c3, w2, d0, d1, d2, d3, w3
                    )
                    t0 = add_rn(t0, p0)
                    t1 = add_rn(t1, p1)
                    t2 = add_rn(t2, p2)
                    t3 = add_rn(t3, p3)
                    t4 = add_rn(t4, p4)
                    t5 = add_rn(t5, p5)
                    t6 = add_rn(t6, p6)
                    t7 = add_rn(t7, p7)

                    p0, p1, p2, p3, p4, p5, p6, p7 = _pair_wsum_x8(
                        a0, a1, a2, a3, w4, b0, b1, b2, b3, w5
                    )
                    t0 = add_rn(t0, p0)
                    t1 = add_rn(t1, p1)
                    t2 = add_rn(t2, p2)
                    t3 = add_rn(t3, p3)
                    t4 = add_rn(t4, p4)
                    t5 = add_rn(t5, p5)
                    t6 = add_rn(t6, p6)
                    t7 = add_rn(t7, p7)

                    st_global_v4_u32(
                        out_row + c_byte,
                        pack_bf16x2(add_rn(t0, zero_f), add_rn(t1, zero_f)),
                        pack_bf16x2(add_rn(t2, zero_f), add_rn(t3, zero_f)),
                        pack_bf16x2(add_rn(t4, zero_f), add_rn(t5, zero_f)),
                        pack_bf16x2(add_rn(t6, zero_f), add_rn(t7, zero_f)),
                    )
                    col = col + Int32(self.threads * 8)
                tok = tok + grid_x64


    _CUTE_CLS_HOLDER[0] = (
        _Fp8MoePrepA1Runner,
        _Fp8MoeSwiGLUQuantOptRunner,
        _Fp8MoeCombineK8Runner,
        _Fp8MoeSwiGLUQuantFc1Runner,
        _Fp8MoeCombineK10Runner,
        _Fp8MoeCombineK10OptRunner,
        _Fp8MoeSwiGLUQuantRunner,
        _Fp8MoeCombineK6Runner,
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


def _build_fused_w13_3s_class() -> type:
    """Lazily construct 2-CTA 256x128x128 3-slot TMEM SF4 fused W13+SwiGLU+quant class."""
    if _FUSED_W13_3S_CLS_HOLDER[0] is not None:
        return _FUSED_W13_3S_CLS_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint32, const_expr
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from quack import copy_utils
    from quack.pipeline import PipelineAsyncUmma, PipelineTmaUmma, PipelineUmmaAsync

    from ..cute_ptx_math import (
        add_rn,
        bf16x16_max_bf16x2,
        bf16x2_to_max_f32,
        ex2_noftz,
        fp8_ue8m0_from_amax_f32,
        mul_rn,
        pack_bf16x2,
        quant8_bf16x2_with_inv_scale,
        rcp_approx_noftz_f32,
        round_bf16_f32,
    )
    from ..cute_ptx_mem import (
        ld_global_s32,
        ld_shared_v4_u32,
        st_global_u32,
        st_global_v4_u32,
        st_shared_v4_u32,
    )
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    @dsl_user_op
    def _st_u32_l2_evict_last(addr_i64, val, *, loc=None, ip=None):
        """Global u32 store with L2::evict_last fractional cache policy hint (SM80+/SM100a)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b64 pol;
                createpolicy.fractional.L2::evict_last.b64 pol, 0f3F800000;
                st.global.L2::cache_hint.u32 [$0], $1, pol;
            }""",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _swiglu4_f32_to_bf16x2_and_amax(
        g0, g1, g2, g3,
        u0, u1, u2, u3,
        cur_amax,
        *, loc=None, ip=None,
    ):
        """Exact 0-ULP packed f32x2/bf16x2 SwiGLU for 4 elems -> (yv0, yv1, new_amax_u32)."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32, u32, u32])
        res = llvm.inline_asm(
            struct_ty,
            [
                Float32(g0).ir_value(loc=loc, ip=ip),
                Float32(g1).ir_value(loc=loc, ip=ip),
                Float32(g2).ir_value(loc=loc, ip=ip),
                Float32(g3).ir_value(loc=loc, ip=ip),
                Float32(u0).ir_value(loc=loc, ip=ip),
                Float32(u1).ir_value(loc=loc, ip=ip),
                Float32(u2).ir_value(loc=loc, ip=ip),
                Float32(u3).ir_value(loc=loc, ip=ip),
                Uint32(cur_amax).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 g01, g23, u01, u23;
                .reg .u32 lo0, hi0, lo1, hi1;
                .reg .b32 b0, b1, b2, b3;
                .reg .f32 t0, t1, t2, t3;
                .reg .b64 pg0, pg1, pt0, pt1, k_nlog2e, k_one;
                .reg .b32 s0, s1, r0, r1, a0, a1;

                mov.b64 k_nlog2e, 0xBFB8AA3BBFB8AA3B;
                mov.b64 k_one,    0x3F8000003F800000;

                cvt.rn.bf16x2.f32 g01, $4, $3;
                cvt.rn.bf16x2.f32 g23, $6, $5;
                cvt.rn.bf16x2.f32 u01, $8, $7;
                cvt.rn.bf16x2.f32 u23, $10, $9;

                shl.b32 lo0, g01, 16;  and.b32 hi0, g01, 0xffff0000;
                shl.b32 lo1, g23, 16;  and.b32 hi1, g23, 0xffff0000;
                mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};

                mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
                ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};

                add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
                rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
                mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
                mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};

                mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
                mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
                mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
                cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
                mul.rn.bf16x2 r0, s0, u01;     mul.rn.bf16x2 r1, s1, u23;

                abs.bf16x2 a0, r0;  abs.bf16x2 a1, r1;
                max.bf16x2 a0, a0, a1;
                max.bf16x2 $2, $11, a0;
                mov.b32 $0, r0;
                mov.b32 $1, r1;
            }""",
            "=r,=r,=r,f,f,f,f,f,f,f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Uint32(llvm.extractvalue(u32, res, [0], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(u32, res, [1], loc=loc, ip=ip)),
            Uint32(llvm.extractvalue(u32, res, [2], loc=loc, ip=ip)),
        )


    @dsl_user_op
    def _transpose_8x8_u32(
        x0, x1, x2, x3, x4, x5, x6, x7, lane_id, *, loc=None, ip=None
    ):
        """In-register 8x8 quarter-warp transpose via 3-stage shfl.sync.bfly.b32 (warp-convergent)."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 8)
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(x0).ir_value(loc=loc, ip=ip),
                Uint32(x1).ir_value(loc=loc, ip=ip),
                Uint32(x2).ir_value(loc=loc, ip=ip),
                Uint32(x3).ir_value(loc=loc, ip=ip),
                Uint32(x4).ir_value(loc=loc, ip=ip),
                Uint32(x5).ir_value(loc=loc, ip=ip),
                Uint32(x6).ir_value(loc=loc, ip=ip),
                Uint32(x7).ir_value(loc=loc, ip=ip),
                Int32(lane_id).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .pred p0, p1, p2;
                .reg .b32 m0, m1, m2;
                .reg .b32 v0, v1, v2, v3, v4, v5, v6, v7;
                .reg .b32 s0, s1, s2, s3;
                .reg .b32 r0, r1, r2, r3;

                and.b32 m0, $16, 1;
                and.b32 m1, $16, 2;
                and.b32 m2, $16, 4;
                setp.ne.b32 p0, m0, 0;
                setp.ne.b32 p1, m1, 0;
                setp.ne.b32 p2, m2, 0;

                // Stage 0: swap elem bit 0 with lane bit 0 (pairs: 0-1, 2-3, 4-5, 6-7)
                selp.b32 s0, $8,  $9,  p0;
                selp.b32 s1, $10, $11, p0;
                selp.b32 s2, $12, $13, p0;
                selp.b32 s3, $14, $15, p0;
                shfl.sync.bfly.b32 r0, s0, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r1, s1, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r2, s2, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r3, s3, 1, 0x1f, 0xffffffff;
                selp.b32 v0, r0, $8,  p0;  selp.b32 v1, $9,  r0, p0;
                selp.b32 v2, r1, $10, p0;  selp.b32 v3, $11, r1, p0;
                selp.b32 v4, r2, $12, p0;  selp.b32 v5, $13, r2, p0;
                selp.b32 v6, r3, $14, p0;  selp.b32 v7, $15, r3, p0;

                // Stage 1: swap elem bit 1 with lane bit 1 (pairs: 0-2, 1-3, 4-6, 5-7)
                selp.b32 s0, v0, v2, p1;
                selp.b32 s1, v1, v3, p1;
                selp.b32 s2, v4, v6, p1;
                selp.b32 s3, v5, v7, p1;
                shfl.sync.bfly.b32 r0, s0, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r1, s1, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r2, s2, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r3, s3, 2, 0x1f, 0xffffffff;
                selp.b32 v0, r0, v0, p1;  selp.b32 v2, v2, r0, p1;
                selp.b32 v1, r1, v1, p1;  selp.b32 v3, v3, r1, p1;
                selp.b32 v4, r2, v4, p1;  selp.b32 v6, v6, r2, p1;
                selp.b32 v5, r3, v5, p1;  selp.b32 v7, v7, r3, p1;

                // Stage 2: swap elem bit 2 with lane bit 2 (pairs: 0-4, 1-5, 2-6, 3-7)
                selp.b32 s0, v0, v4, p2;
                selp.b32 s1, v1, v5, p2;
                selp.b32 s2, v2, v6, p2;
                selp.b32 s3, v3, v7, p2;
                shfl.sync.bfly.b32 r0, s0, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r1, s1, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r2, s2, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 r3, s3, 4, 0x1f, 0xffffffff;
                selp.b32 $0, r0, v0, p2;  selp.b32 $4, v4, r0, p2;
                selp.b32 $1, r1, v1, p2;  selp.b32 $5, v5, r1, p2;
                selp.b32 $2, r2, v2, p2;  selp.b32 $6, v6, r2, p2;
                selp.b32 $3, r3, v3, p2;  selp.b32 $7, v7, r3, p2;
            }""",
            "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(8))

    class _Sm100Fp8MoeFusedW13ThreeSlot:
        """2-CTA 256x128x128 single-sB ab_stage=7 acc_stage=3 (g/u/next_g) SF4 fused W13+SwiGLU+quant (0-ULP)."""

        def __init__(
            self,
            ab_stage: int = 8,
            acc_stage: int = 3,
            epi_row_stride: int = 144,
            use_shfl: bool = False,
            sf_stages: int = 2,
            pol_a: int = 0,
            pol_w: int = 0,
        ):
            self.tile_m = 256
            self.tile_n = 128
            self.tile_k = 128
            self.mma_tiler = (256, 128, 128)
            self.cluster_shape_mnk = (2, 1, 1)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            self.epi_row_stride = epi_row_stride
            self.use_shfl = use_shfl
            self.sf_stages = sf_stages
            self.pol_a = pol_a
            self.pol_w = pol_w
            self.sf_vec_size = 32
            self.cta_group = tcgen05.CtaGroup.TWO
            self.a_dtype = cutlass.Float8E4M3FN
            self.b_dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.acc_dtype = Float32
            self.epi_dtype = Uint8
            self.allocator_warp_id = 0
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sf_warp_id = 6
            self.threads_per_cta = 7 * 32

        @cute.jit
        def __call__(
            self,
            mA1,
            mA1s,
            mW13,
            mW13s,
            mA2,
            mA2s,
            mMeta,
            num_experts,
            inter_size,
            hidden_size,
            m_padded,
            align,
            a1s_stride_k,
            w13s_stride_e,
            w13s_stride_k,
            num_clusters,
            stream,
        ):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                (self.tile_m, self.tile_n),
            )
            cl = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage)
            sfa_smem = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, const_expr(self.sf_stages * 4))
            sfb_smem = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, const_expr(self.sf_stages * 4))
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_a, t_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group), mA1, a_one, self.mma_tiler, tiled_mma, cl.shape
            )
            tma_b, t_b = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group), mW13, b_one, self.mma_tiler, tiled_mma, cl.shape
            )
            atom_thr = cute.size(tiled_mma.thr_id.shape)
            self.tx_bytes = (
                cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
            ) * atom_thr
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem, (None, None, None, 0))
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem, (None, None, None, 0))
            )
            self.acc_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake))
            self.sfa_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout)
                )
            )
            self.sfb_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout)
                )
            )
            raw_cols = const_expr(int(self.acc_cols) + int(self.sfa_cols) + int(self.sfb_cols))
            self.num_tmem_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            assert self.num_tmem_cols <= 512, f"TMEM {raw_cols} -> {self.num_tmem_cols}"

            s_epi_bytes = const_expr(16 if self.use_shfl else 128 * self.epi_row_stride)

            @cute.struct
            class SS:
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(a_smem.outer)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem.outer)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem)], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem)], 128]
                sEpi: cute.struct.Align[cute.struct.MemRange[self.epi_dtype, s_epi_bytes], 128]

            assert SS.size_in_bytes() <= 227 * 1024, f"SMEM {SS.size_in_bytes()}"
            self.SS = SS
            self.kernel(
                tiled_mma,
                tma_a,
                t_a,
                mA1s,
                tma_b,
                t_b,
                mW13s,
                mA2,
                mA2s,
                mMeta,
                num_experts,
                inter_size,
                hidden_size,
                m_padded,
                align,
                a1s_stride_k,
                w13s_stride_e,
                w13s_stride_k,
                cl,
                a_smem,
                b_smem,
                sfa_smem,
                sfb_smem,
                tCtSFA_layout,
                tCtSFB_layout,
            ).launch(
                grid=(num_clusters * 2, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                cluster=self.cluster_shape_mnk,
                stream=stream,
                use_pdl=False,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_a,
            mA1,
            mA1s,
            tma_b,
            mW13,
            mW13s,
            mA2,
            mA2s,
            mMeta,
            num_experts,
            inter_size,
            hidden_size,
            m_padded,
            align,
            a1s_stride_k,
            w13s_stride_e,
            w13s_stride_k,
            cl,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            tCtSFA_layout,
            tCtSFB_layout,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = tidx & Int32(31)
            mma_v = bidx % Int32(2)
            is_leader = mma_v == 0
            cluster_id = bidx >> Int32(1)
            num_clusters = grid_x >> Int32(1)
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.SS)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.tx_bytes,
                cta_layout_vmnk=cl,
                defer_sync=True,
            )
            sf_pipe = PipelineAsyncUmma.create(
                num_stages=self.sf_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                cta_layout_vmnk=cl,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                cta_layout_vmnk=cl,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar, allocator_warp_id=0, is_two_cta=True
            )
            cute.arch.mbarrier_init_fence()
            pipeline_init_arrive(cluster_shape_mn=cl, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=cl)
            tmem.allocate(self.num_tmem_cols)

            sA = storage.sA.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sB = storage.sB.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem)
            sSFB = storage.sSFB.get_tensor(sfb_smem)
            meta_base = mMeta.iterator.toint()
            num_n_w13 = inter_size >> Int32(7)
            num_sub = num_n_w13 << Int32(1)
            k13_cnt = hidden_size >> Int32(7)
            thr_mma = tiled_mma.get_slice(mma_v)

            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        mW_e = mW13[None, None, e]
                        mA_e = cute.domain_offset((e_start, 0), mA1)
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            gA = cute.local_tile(mA_e, cute.select(self.mma_tiler, [0, 2]), (m_t, None))
                            copy_A = copy_utils.tma_get_block_copy_fn(
                                tma_a,
                                src_tensor=thr_mma.partition_A(gA),
                                dst_tensor=sA,
                                tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "M"},
                                **({"cache_policy": Int64(self.pol_a)} if const_expr(self.pol_a != 0) else {}),
                            )
                            for s_idx in cutlass.range(num_sub, unroll=1):
                                w_tile = (s_idx >> Int32(1)) + (s_idx & Int32(1)) * num_n_w13
                                gW = cute.local_tile(mW_e, cute.select(self.mma_tiler, [1, 2]), (w_tile, None))
                                copy_W = copy_utils.tma_get_block_copy_fn(
                                    tma_b,
                                    src_tensor=thr_mma.partition_B(gW),
                                    dst_tensor=sB,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "N"},
                                    **({"cache_policy": Int64(self.pol_w)} if const_expr(self.pol_w != 0) else {}),
                                )
                                peek_e = (
                                    ab_pipe.producer_try_acquire(ab_prod)
                                    if Int32(0) < k13_cnt
                                    else Boolean(True)
                                )
                                for kt in cutlass.range(k13_cnt, unroll=1):
                                    ab_pipe.producer_acquire(ab_prod, peek_e)
                                    ab_bar = ab_pipe.producer_get_barrier(ab_prod)
                                    stg = ab_prod.index
                                    copy_A(kt, stg, tma_bar_ptr=ab_bar)
                                    copy_W(kt, stg, tma_bar_ptr=ab_bar)
                                    ab_pipe.producer_commit(ab_prod)
                                    ab_prod.advance()
                                    peek_e = (
                                        ab_pipe.producer_try_acquire(ab_prod)
                                        if kt + Int32(1) < k13_cnt
                                        else Boolean(True)
                                    )
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx == self.sf_warp_id:
                sSFA_u = Uint32(storage.sSFA.data_ptr().toint())
                sSFB_u = Uint32(storage.sSFB.data_ptr().toint())
                a1s_base = mA1s.iterator.toint()
                w13s_base = mW13s.iterator.toint()
                lane_off = Uint32(lane_id << Int32(4))
                sf_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.sf_stages)
                k_pk = k13_cnt >> Int32(2)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        w13s_e = w13s_base + Int64(e) * w13s_stride_e * Int64(4)
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                            r0 = cta_m + lane_id
                            for s_idx in cutlass.range(num_sub, unroll=1):
                                w_tile = (s_idx >> Int32(1)) + (s_idx & Int32(1)) * num_n_w13
                                w_r = (Int64(w_tile) << Int64(7)) + Int64(lane_id)
                                peek_sf = (
                                    sf_pipe.producer_try_acquire(sf_prod)
                                    if Int32(0) < k_pk
                                    else Boolean(True)
                                )
                                for kp_i in cutlass.range(k_pk, unroll=1):
                                    kp = Int64(kp_i)
                                    ak = kp * a1s_stride_k
                                    sa0 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0)) * Int64(4))) if r0 < e_end else Uint32(0)
                                    sa1 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(32))) * Int64(4))) if (r0 + Int32(32)) < e_end else Uint32(0)
                                    sa2 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(64))) * Int64(4))) if (r0 + Int32(64)) < e_end else Uint32(0)
                                    sa3 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(96))) * Int64(4))) if (r0 + Int32(96)) < e_end else Uint32(0)
                                    pw = w13s_e + (kp * w13s_stride_k + w_r) * Int64(4)
                                    sb0 = Uint32(ld_global_s32(pw))
                                    sb1 = Uint32(ld_global_s32(pw + Int64(128)))
                                    sb2 = Uint32(ld_global_s32(pw + Int64(256)))
                                    sb3 = Uint32(ld_global_s32(pw + Int64(384)))
                                    sf_pipe.producer_acquire(sf_prod, peek_sf)
                                    base_slot = Uint32(sf_prod.index) << Int32(2)
                                    for sub_k in cutlass.range_constexpr(4):
                                        off = (base_slot + Uint32(sub_k)) * Uint32(512) + lane_off
                                        sh = Uint32(sub_k << 3)
                                        st_shared_v4_u32(
                                            sSFA_u + off,
                                            ((sa0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        )
                                        st_shared_v4_u32(
                                            sSFB_u + off,
                                            ((sb0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sb3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        )
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    sf_pipe.producer_commit(sf_prod)
                                    sf_prod.advance()
                                    peek_sf = (
                                        sf_pipe.producer_try_acquire(sf_prod)
                                        if kp_i + Int32(1) < k_pk
                                        else Boolean(True)
                                    )
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            if warp_idx == self.mma_warp_id:
                acc_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_b = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
                tCtSFA = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + self.acc_cols, dtype=self.sf_dtype), tCtSFA_layout
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + self.acc_cols + self.sfa_cols, dtype=self.sf_dtype),
                    tCtSFB_layout,
                )
                c_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                c_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, self.cta_group)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                nkb = cute.size(tCrA, mode=[2])
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                sf_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.sf_stages)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        while next_work < e_work_end:
                            for s_idx in cutlass.range(num_sub, unroll=1):
                                peek_ab = (
                                    ab_pipe.consumer_try_wait(ab_cons)
                                    if (Int32(0) < k13_cnt and is_leader)
                                    else Boolean(True)
                                )
                                peek_sf = (
                                    sf_pipe.consumer_try_wait(sf_cons)
                                    if (Int32(0) < k13_cnt and is_leader)
                                    else Boolean(True)
                                )
                                if is_leader:
                                    acc_pipe.producer_acquire(acc_prod)
                                acc = tCtAcc_b[None, None, None, acc_prod.index]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for kt in cutlass.range(k13_cnt, unroll=1):
                                    sub_k = kt & Int32(3)
                                    if is_leader:
                                        ab_pipe.consumer_wait(ab_cons, peek_ab)
                                        if sub_k == Int32(0):
                                            sf_pipe.consumer_wait(sf_cons, peek_sf)
                                        stg = ab_cons.index
                                        sf_stg = (sf_cons.index << Int32(2)) + sub_k
                                        c_sfa(sf_stg)
                                        c_sfb(sf_stg)
                                        for kb in cutlass.range_constexpr(nkb):
                                            kc = (None, None, kb, stg)
                                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[None, None, kb].iterator)
                                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[None, None, kb].iterator)
                                            cute.gemm(tiled_mma, acc, tCrA[kc], tCrB[kc], acc)
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        ab_pipe.consumer_release(ab_cons)
                                        if sub_k == Int32(3):
                                            sf_pipe.consumer_release(sf_cons)
                                    ab_cons.advance()
                                    if sub_k == Int32(3):
                                        sf_cons.advance()
                                        peek_sf = (
                                            sf_pipe.consumer_try_wait(sf_cons)
                                            if (kt + Int32(1) < k13_cnt and is_leader)
                                            else Boolean(True)
                                        )
                                    peek_ab = (
                                        ab_pipe.consumer_try_wait(ab_cons)
                                        if (kt + Int32(1) < k13_cnt and is_leader)
                                        else Boolean(True)
                                    )
                                if is_leader:
                                    acc_pipe.producer_commit(acc_prod)
                                acc_prod.advance()
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx < 4:
                s_epi_u32 = Uint32(storage.sEpi.data_ptr().toint())
                a2_base = mA2.iterator.toint()
                a2s_base = mA2s.iterator.toint()
                inter64 = Int64(inter_size)
                mpad64 = Int64(m_padded)
                neg_log2_e = Float32(-1.4426950408889634)
                one_f = Float32(1.0)
                epi_tile = (128, 16)
                tCtAcc_b = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                tAcc_epi = cute.flat_divide(tCtAcc_b[((None, None), 0, 0, None)], epi_tile)
                copy_t2r = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), self.acc_dtype
                )
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((128, 128)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                r_g = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r_u = cute.make_rmem_tensor(r_g.shape, self.acc_dtype)
                acc_cons_g = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stage
                )
                acc_cons_u = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stage
                )
                acc_cons_u.advance()
                r_chunk = tidx >> Int32(3)
                c_chunk = tidx & Int32(7)
                c_byte_off = Int64(c_chunk << Int32(4))
                self_y_base = s_epi_u32 + Uint32(tidx * Int32(self.epi_row_stride))
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        e_pad_end = (e_end + align - Int32(1)) & (Int32(0) - align)
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                            sorted_r_self = cta_m + tidx
                            row_valid = sorted_r_self < e_end
                            packed_scale = Uint32(0)
                            for n_tile in cutlass.range(num_n_w13, unroll=1):
                                acc_pipe.consumer_wait(acc_cons_g)
                                acc_pipe.consumer_wait(acc_cons_u)
                                g_idx = acc_cons_g.index
                                u_idx = acc_cons_u.index
                                amax_u32 = Uint32(0)
                                yv_chunks = []
                                for ec in cutlass.range_constexpr(8):
                                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, ec, g_idx], r_g)
                                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, ec, u_idx], r_u)
                                    yv0, yv1, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(
                                        r_g[0], r_g[1], r_g[2], r_g[3],
                                        r_u[0], r_u[1], r_u[2], r_u[3],
                                        amax_u32,
                                    )
                                    yv2, yv3, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(
                                        r_g[4], r_g[5], r_g[6], r_g[7],
                                        r_u[4], r_u[5], r_u[6], r_u[7],
                                        amax_u32,
                                    )
                                    yv4, yv5, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(
                                        r_g[8], r_g[9], r_g[10], r_g[11],
                                        r_u[8], r_u[9], r_u[10], r_u[11],
                                        amax_u32,
                                    )
                                    yv6, yv7, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(
                                        r_g[12], r_g[13], r_g[14], r_g[15],
                                        r_u[12], r_u[13], r_u[14], r_u[15],
                                        amax_u32,
                                    )
                                    yv_chunks.append((yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7))
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipe.consumer_release(acc_cons_g)
                                acc_pipe.consumer_release(acc_cons_u)
                                acc_cons_g.advance()
                                acc_cons_g.advance()
                                acc_cons_u.advance()
                                acc_cons_u.advance()
                                inv_sc, exp_byte = fp8_ue8m0_from_amax_f32(bf16x2_to_max_f32(amax_u32))
                                n_sub = n_tile & Int32(3)
                                if row_valid:
                                    packed_scale = packed_scale | (exp_byte << Uint32(n_sub << Int32(3)))
                                if const_expr(self.use_shfl):
                                    qw0, qw1, qw2, qw3 = [], [], [], []
                                    for ec in cutlass.range_constexpr(8):
                                        yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7 = yv_chunks[ec]
                                        q0, q1 = quant8_bf16x2_with_inv_scale(yv0, yv1, yv2, yv3, inv_sc)
                                        q2, q3 = quant8_bf16x2_with_inv_scale(yv4, yv5, yv6, yv7, inv_sc)
                                        qw0.append(q0)
                                        qw1.append(q1)
                                        qw2.append(q2)
                                        qw3.append(q3)
                                    tw0 = _transpose_8x8_u32(
                                        qw0[0], qw0[1], qw0[2], qw0[3], qw0[4], qw0[5], qw0[6], qw0[7], lane_id
                                    )
                                    tw1 = _transpose_8x8_u32(
                                        qw1[0], qw1[1], qw1[2], qw1[3], qw1[4], qw1[5], qw1[6], qw1[7], lane_id
                                    )
                                    tw2 = _transpose_8x8_u32(
                                        qw2[0], qw2[1], qw2[2], qw2[3], qw2[4], qw2[5], qw2[6], qw2[7], lane_id
                                    )
                                    tw3 = _transpose_8x8_u32(
                                        qw3[0], qw3[1], qw3[2], qw3[3], qw3[4], qw3[5], qw3[6], qw3[7], lane_id
                                    )
                                    col_base = Int64(n_tile << Int32(7)) + c_byte_off
                                    r_base = r_chunk << Int32(3)
                                    for rr in cutlass.range_constexpr(8):
                                        r_loc = r_base + Int32(rr)
                                        sr = cta_m + r_loc
                                        if sr < e_end:
                                            st_global_v4_u32(
                                                a2_base + Int64(sr) * inter64 + col_base,
                                                tw0[rr], tw1[rr], tw2[rr], tw3[rr],
                                            )
                                        elif sr < e_pad_end:
                                            z0 = Uint32(0)
                                            st_global_v4_u32(
                                                a2_base + Int64(sr) * inter64 + col_base, z0, z0, z0, z0
                                            )
                                else:
                                    for ec in cutlass.range_constexpr(8):
                                        yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7 = yv_chunks[ec]
                                        q0, q1 = quant8_bf16x2_with_inv_scale(yv0, yv1, yv2, yv3, inv_sc)
                                        q2, q3 = quant8_bf16x2_with_inv_scale(yv4, yv5, yv6, yv7, inv_sc)
                                        st_shared_v4_u32(
                                            self_y_base + Uint32(ec << 4), q0, q1, q2, q3
                                        )
                                    epi_bar.arrive_and_wait()
                                    col_base = Int64(n_tile << Int32(7)) + c_byte_off
                                    for r0 in cutlass.range_constexpr(0, 128, 16):
                                        r_loc = Int32(r0) + r_chunk
                                        sr = cta_m + r_loc
                                        if sr < e_end:
                                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                                s_epi_u32
                                                + Uint32(r_loc * Int32(self.epi_row_stride) + (c_chunk << Int32(4)))
                                            )
                                            st_global_v4_u32(
                                                a2_base + Int64(sr) * inter64 + col_base, v0, v1, v2, v3
                                            )
                                        elif sr < e_pad_end:
                                            z0 = Uint32(0)
                                            st_global_v4_u32(
                                                a2_base + Int64(sr) * inter64 + col_base, z0, z0, z0, z0
                                            )
                                    epi_bar.arrive_and_wait()
                                if n_sub == Int32(3) or (n_tile + Int32(1)) == num_n_w13:
                                    n_pack = Int64(n_tile >> Int32(2))
                                    if row_valid:
                                        _st_u32_l2_evict_last(
                                            a2s_base + (n_pack * mpad64 + Int64(sorted_r_self)) * Int64(4),
                                            packed_scale,
                                        )
                                    elif sorted_r_self < e_pad_end:
                                        _st_u32_l2_evict_last(
                                            a2s_base + (n_pack * mpad64 + Int64(sorted_r_self)) * Int64(4),
                                            Uint32(0),
                                        )
                                    packed_scale = Uint32(0)
                            next_work = next_work + num_clusters
                        work_base = e_work_end
            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Sm100Fp8MoeFusedW13DualB:
        """2-CTA 256x128x128 shared sA/sSFA + dual sBg/sBu/sSFBg/sSFBu (SM100 fused W13+SwiGLU+quant, 0-ULP)."""

        def __init__(
            self,
            ab_stage: int = 5,
            acc_pair_stages: int = 1,
            use_shfl: bool = True,
            sf_stages: int = 2,
            pol_a: int = 0,
            pol_w: int = 0,
        ):
            self.tile_m = 256
            self.tile_n = 128
            self.tile_k = 128
            self.mma_tiler = (256, 128, 128)
            self.cluster_shape_mnk = (2, 1, 1)
            self.ab_stage = ab_stage
            self.acc_pair_stages = acc_pair_stages
            self.acc_stage = 2 * acc_pair_stages
            self.use_shfl = use_shfl
            self.sf_stages = sf_stages
            self.pol_a = pol_a
            self.pol_w = pol_w
            self.sf_vec_size = 32
            self.cta_group = tcgen05.CtaGroup.TWO
            self.a_dtype = cutlass.Float8E4M3FN
            self.b_dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.acc_dtype = Float32
            self.epi_dtype = Uint8
            self.epi_row_stride = 144
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sf_warp_id = 6
            self.threads_per_cta = 7 * 32

        @cute.jit
        def __call__(
            self, mA1, mA1s, mW13, mW13s, mA2, mA2s, mMeta,
            num_experts, inter_size, hidden_size, m_padded, align,
            a1s_stride_k, w13s_stride_e, w13s_stride_k, a2s_stride_k, num_clusters, stream,
        ):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype, OperandMajorMode.K, OperandMajorMode.K,
                self.sf_dtype, self.sf_vec_size, self.cta_group, (self.tile_m, self.tile_n),
            )
            cl = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,))
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage)
            sfa_smem = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, self.sf_vec_size, const_expr(self.sf_stages * 4))
            sfb_smem = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, self.sf_vec_size, const_expr(self.sf_stages * 4))
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_a, t_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group), mA1, a_one, self.mma_tiler, tiled_mma, cl.shape
            )
            tma_b, t_b = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group), mW13, b_one, self.mma_tiler, tiled_mma, cl.shape
            )
            atom_thr = cute.size(tiled_mma.thr_id.shape)
            self.tx_bytes = (
                cute.size_in_bytes(self.a_dtype, a_one) + 2 * cute.size_in_bytes(self.b_dtype, b_one)
            ) * atom_thr
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem, (None, None, None, 0))
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem, (None, None, None, 0))
            )
            self.acc_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake))
            self.sfa_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(
                cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout)))
            self.sfb_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(
                cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout)))
            raw_cols = const_expr(int(self.acc_cols) + int(self.sfa_cols) + 2 * int(self.sfb_cols))
            self.num_tmem_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            assert self.num_tmem_cols <= 512, f"TMEM {raw_cols} -> {self.num_tmem_cols}"
            s_epi_bytes = const_expr(16 if self.use_shfl else 128 * self.epi_row_stride)

            @cute.struct
            class SS:
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(a_smem.outer)], 1024]
                sBg: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem.outer)], 1024]
                sBu: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem.outer)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem)], 128]
                sSFBg: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem)], 128]
                sSFBu: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem)], 128]
                sEpi: cute.struct.Align[cute.struct.MemRange[self.epi_dtype, s_epi_bytes], 128]

            assert SS.size_in_bytes() <= 227 * 1024, f"SMEM {SS.size_in_bytes()}"
            self.SS = SS
            self.kernel(
                tiled_mma, tma_a, t_a, mA1s, tma_b, t_b, mW13s, mA2, mA2s, mMeta,
                num_experts, inter_size, hidden_size, m_padded, align,
                a1s_stride_k, w13s_stride_e, w13s_stride_k, a2s_stride_k, cl,
                a_smem, b_smem, sfa_smem, sfb_smem, tCtSFA_layout, tCtSFB_layout,
            ).launch(
                grid=(num_clusters * 2, 1, 1), block=(self.threads_per_cta, 1, 1),
                cluster=self.cluster_shape_mnk, stream=stream, use_pdl=False, min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self, tiled_mma, tma_a, mA1, mA1s, tma_b, mW13, mW13s, mA2, mA2s, mMeta,
            num_experts, inter_size, hidden_size, m_padded, align,
            a1s_stride_k, w13s_stride_e, w13s_stride_k, a2s_stride_k, cl,
            a_smem, b_smem, sfa_smem, sfb_smem, tCtSFA_layout, tCtSFB_layout,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = tidx & Int32(31)
            mma_v = bidx % Int32(2)
            is_leader = mma_v == 0
            cluster_id = bidx >> Int32(1)
            num_clusters = grid_x >> Int32(1)
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.SS)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.tx_bytes, cta_layout_vmnk=cl, defer_sync=True,
            )
            sf_pipe = PipelineAsyncUmma.create(
                num_stages=self.sf_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                cta_layout_vmnk=cl, defer_sync=True,
                elect_one_commit=True, syncwarp_before_commit=True,
                elect_one_release=False, syncwarp_before_release=False,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_pair_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                cta_layout_vmnk=cl, defer_sync=True,
                elect_one_release=True, syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar, allocator_warp_id=0, is_two_cta=True
            )
            cute.arch.mbarrier_init_fence()
            pipeline_init_arrive(cluster_shape_mn=cl, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=cl)
            tmem.allocate(self.num_tmem_cols)

            sA = storage.sA.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sBg = storage.sBg.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sBu = storage.sBu.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem)
            sSFBg = storage.sSFBg.get_tensor(sfb_smem)
            sSFBu = storage.sSFBu.get_tensor(sfb_smem)
            meta_base = mMeta.iterator.toint()
            num_n_w13 = inter_size >> Int32(7)
            k13_cnt = hidden_size >> Int32(7)
            thr_mma = tiled_mma.get_slice(mma_v)

            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        mW_e = mW13[None, None, e]
                        mA_e = cute.domain_offset((e_start, 0), mA1)
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            gA = cute.local_tile(mA_e, cute.select(self.mma_tiler, [0, 2]), (m_t, None))
                            copy_A = copy_utils.tma_get_block_copy_fn(
                                tma_a, src_tensor=thr_mma.partition_A(gA), dst_tensor=sA,
                                tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "M"},
                                **({"cache_policy": Int64(self.pol_a)} if const_expr(self.pol_a != 0) else {}),
                            )
                            for n_tile in cutlass.range(num_n_w13, unroll=1):
                                gWg = cute.local_tile(mW_e, cute.select(self.mma_tiler, [1, 2]), (n_tile, None))
                                gWu = cute.local_tile(mW_e, cute.select(self.mma_tiler, [1, 2]), (n_tile + num_n_w13, None))
                                copy_Wg = copy_utils.tma_get_block_copy_fn(
                                    tma_b, src_tensor=thr_mma.partition_B(gWg), dst_tensor=sBg,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "N"},
                                    **({"cache_policy": Int64(self.pol_w)} if const_expr(self.pol_w != 0) else {}),
                                )
                                copy_Wu = copy_utils.tma_get_block_copy_fn(
                                    tma_b, src_tensor=thr_mma.partition_B(gWu), dst_tensor=sBu,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "N"},
                                    **({"cache_policy": Int64(self.pol_w)} if const_expr(self.pol_w != 0) else {}),
                                )
                                peek_e = ab_pipe.producer_try_acquire(ab_prod) if Int32(0) < k13_cnt else Boolean(True)
                                for kt in cutlass.range(k13_cnt, unroll=1):
                                    ab_pipe.producer_acquire(ab_prod, peek_e)
                                    ab_bar = ab_pipe.producer_get_barrier(ab_prod)
                                    stg = ab_prod.index
                                    copy_A(kt, stg, tma_bar_ptr=ab_bar)
                                    copy_Wg(kt, stg, tma_bar_ptr=ab_bar)
                                    copy_Wu(kt, stg, tma_bar_ptr=ab_bar)
                                    ab_pipe.producer_commit(ab_prod)
                                    ab_prod.advance()
                                    peek_e = ab_pipe.producer_try_acquire(ab_prod) if kt + Int32(1) < k13_cnt else Boolean(True)
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx == self.sf_warp_id:
                sSFA_u = Uint32(storage.sSFA.data_ptr().toint())
                sSFBg_u = Uint32(storage.sSFBg.data_ptr().toint())
                sSFBu_u = Uint32(storage.sSFBu.data_ptr().toint())
                a1s_base = mA1s.iterator.toint()
                w13s_base = mW13s.iterator.toint()
                lane_off = Uint32(lane_id << Int32(4))
                sf_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.sf_stages)
                k_pk = k13_cnt >> Int32(2)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        w13s_e = w13s_base + Int64(e) * w13s_stride_e * Int64(4)
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                            r0 = cta_m + lane_id
                            for n_tile in cutlass.range(num_n_w13, unroll=1):
                                wg_r = (Int64(n_tile) << Int64(7)) + Int64(lane_id)
                                wu_r = (Int64(n_tile + num_n_w13) << Int64(7)) + Int64(lane_id)
                                peek_sf = sf_pipe.producer_try_acquire(sf_prod) if Int32(0) < k_pk else Boolean(True)
                                for kp_i in cutlass.range(k_pk, unroll=1):
                                    kp = Int64(kp_i)
                                    ak = kp * a1s_stride_k
                                    sa0 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0)) * Int64(4))) if r0 < e_end else Uint32(0)
                                    sa1 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(32))) * Int64(4))) if (r0 + Int32(32)) < e_end else Uint32(0)
                                    sa2 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(64))) * Int64(4))) if (r0 + Int32(64)) < e_end else Uint32(0)
                                    sa3 = Uint32(ld_global_s32(a1s_base + (ak + Int64(r0 + Int32(96))) * Int64(4))) if (r0 + Int32(96)) < e_end else Uint32(0)
                                    pwg = w13s_e + (kp * w13s_stride_k + wg_r) * Int64(4)
                                    pwu = w13s_e + (kp * w13s_stride_k + wu_r) * Int64(4)
                                    sbg0 = Uint32(ld_global_s32(pwg))
                                    sbg1 = Uint32(ld_global_s32(pwg + Int64(128)))
                                    sbg2 = Uint32(ld_global_s32(pwg + Int64(256)))
                                    sbg3 = Uint32(ld_global_s32(pwg + Int64(384)))
                                    sbu0 = Uint32(ld_global_s32(pwu))
                                    sbu1 = Uint32(ld_global_s32(pwu + Int64(128)))
                                    sbu2 = Uint32(ld_global_s32(pwu + Int64(256)))
                                    sbu3 = Uint32(ld_global_s32(pwu + Int64(384)))
                                    sf_pipe.producer_acquire(sf_prod, peek_sf)
                                    base_slot = Uint32(sf_prod.index) << Int32(2)
                                    for sub_k in cutlass.range_constexpr(4):
                                        off = (base_slot + Uint32(sub_k)) * Uint32(512) + lane_off
                                        sh = Uint32(sub_k << 3)
                                        st_shared_v4_u32(
                                            sSFA_u + off,
                                            ((sa0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sa3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        )
                                        st_shared_v4_u32(
                                            sSFBg_u + off,
                                            ((sbg0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbg1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbg2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbg3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        )
                                        st_shared_v4_u32(
                                            sSFBu_u + off,
                                            ((sbu0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbu1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbu2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                            ((sbu3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                        )
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    sf_pipe.producer_commit(sf_prod)
                                    sf_prod.advance()
                                    peek_sf = sf_pipe.producer_try_acquire(sf_prod) if kp_i + Int32(1) < k_pk else Boolean(True)
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            if warp_idx == self.mma_warp_id:
                acc_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_b = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
                tCtSFA = cute.make_tensor(cute.recast_ptr(acc_ptr + self.acc_cols, dtype=self.sf_dtype), tCtSFA_layout)
                tCtSFBg = cute.make_tensor(cute.recast_ptr(acc_ptr + self.acc_cols + self.sfa_cols, dtype=self.sf_dtype), tCtSFB_layout)
                tCtSFBu = cute.make_tensor(cute.recast_ptr(acc_ptr + self.acc_cols + self.sfa_cols + self.sfb_cols, dtype=self.sf_dtype), tCtSFB_layout)
                c_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                c_sfbg = copy_utils.s2t_get_copy_fn(sSFBg, tCtSFBg, self.cta_group)
                c_sfbu = copy_utils.s2t_get_copy_fn(sSFBu, tCtSFBu, self.cta_group)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrBg = tiled_mma.make_fragment_B(sBg)
                tCrBu = tiled_mma.make_fragment_B(sBu)
                nkb = cute.size(tCrA, mode=[2])
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                sf_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.sf_stages)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_pair_stages)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        while next_work < e_work_end:
                            for n_tile in cutlass.range(num_n_w13, unroll=1):
                                peek_ab = ab_pipe.consumer_try_wait(ab_cons) if (Int32(0) < k13_cnt and is_leader) else Boolean(True)
                                peek_sf = sf_pipe.consumer_try_wait(sf_cons) if (Int32(0) < k13_cnt and is_leader) else Boolean(True)
                                if is_leader:
                                    acc_pipe.producer_acquire(acc_prod)
                                g_slot = acc_prod.index << Int32(1)
                                acc_g = tCtAcc_b[None, None, None, g_slot]
                                acc_u = tCtAcc_b[None, None, None, g_slot + Int32(1)]
                                do_accum = Boolean(False)
                                for kt in cutlass.range(k13_cnt, unroll=1):
                                    sub_k = kt & Int32(3)
                                    if is_leader:
                                        ab_pipe.consumer_wait(ab_cons, peek_ab)
                                        if sub_k == Int32(0):
                                            sf_pipe.consumer_wait(sf_cons, peek_sf)
                                        stg = ab_cons.index
                                        sf_stg = (sf_cons.index << Int32(2)) + sub_k
                                        c_sfa(sf_stg)
                                        c_sfbg(sf_stg)
                                        c_sfbu(sf_stg)
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, do_accum)
                                        for kb in cutlass.range_constexpr(nkb):
                                            kc = (None, None, kb, stg)
                                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[None, None, kb].iterator)
                                            tiled_mma.set(tcgen05.Field.SFB, tCtSFBg[None, None, kb].iterator)
                                            cute.gemm(tiled_mma, acc_g, tCrA[kc], tCrBg[kc], acc_g)
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, do_accum)
                                        for kb in cutlass.range_constexpr(nkb):
                                            kc = (None, None, kb, stg)
                                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[None, None, kb].iterator)
                                            tiled_mma.set(tcgen05.Field.SFB, tCtSFBu[None, None, kb].iterator)
                                            cute.gemm(tiled_mma, acc_u, tCrA[kc], tCrBu[kc], acc_u)
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        ab_pipe.consumer_release(ab_cons)
                                        if sub_k == Int32(3):
                                            sf_pipe.consumer_release(sf_cons)
                                    do_accum = Boolean(True)
                                    ab_cons.advance()
                                    if sub_k == Int32(3):
                                        sf_cons.advance()
                                        peek_sf = sf_pipe.consumer_try_wait(sf_cons) if (kt + Int32(1) < k13_cnt and is_leader) else Boolean(True)
                                    peek_ab = ab_pipe.consumer_try_wait(ab_cons) if (kt + Int32(1) < k13_cnt and is_leader) else Boolean(True)
                                if is_leader:
                                    acc_pipe.producer_commit(acc_prod)
                                acc_prod.advance()
                            next_work = next_work + num_clusters
                        work_base = e_work_end

            if warp_idx < 4:
                s_epi_u32 = Uint32(storage.sEpi.data_ptr().toint())
                a2_base = mA2.iterator.toint()
                a2s_base = mA2s.iterator.toint()
                inter64 = Int64(inter_size)
                epi_tile = (128, 16)
                tCtAcc_b = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                tAcc_epi = cute.flat_divide(tCtAcc_b[((None, None), 0, 0, None)], epi_tile)
                copy_t2r = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), self.acc_dtype)
                tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                cAcc = cute.flat_divide(cute.make_identity_tensor((128, 128)), epi_tile)
                tTR_cAcc = thr_t2r.partition_D(cAcc)
                r_g = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
                r_u = cute.make_rmem_tensor(r_g.shape, self.acc_dtype)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_pair_stages)
                r_chunk = tidx >> Int32(3)
                c_chunk = tidx & Int32(7)
                c_byte_off = Int64(c_chunk << Int32(4))
                self_y_base = s_epi_u32 + Uint32(tidx * Int32(self.epi_row_stride))
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        e_pad_end = (e_end + align - Int32(1)) & (Int32(0) - align)
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        e_work_end = work_base + n_m_tiles
                        while next_work < e_work_end:
                            m_t = next_work - work_base
                            cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                            sorted_r_self = cta_m + tidx
                            row_valid = sorted_r_self < e_end
                            packed_scale = Uint32(0)
                            for n_tile in cutlass.range(num_n_w13, unroll=1):
                                acc_pipe.consumer_wait(acc_cons)
                                g_idx = acc_cons.index << Int32(1)
                                u_idx = g_idx + Int32(1)
                                amax_u32 = Uint32(0)
                                yv_chunks = []
                                for ec in cutlass.range_constexpr(8):
                                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, ec, g_idx], r_g)
                                    cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, ec, u_idx], r_u)
                                    yv0, yv1, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(r_g[0], r_g[1], r_g[2], r_g[3], r_u[0], r_u[1], r_u[2], r_u[3], amax_u32)
                                    yv2, yv3, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(r_g[4], r_g[5], r_g[6], r_g[7], r_u[4], r_u[5], r_u[6], r_u[7], amax_u32)
                                    yv4, yv5, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(r_g[8], r_g[9], r_g[10], r_g[11], r_u[8], r_u[9], r_u[10], r_u[11], amax_u32)
                                    yv6, yv7, amax_u32 = _swiglu4_f32_to_bf16x2_and_amax(r_g[12], r_g[13], r_g[14], r_g[15], r_u[12], r_u[13], r_u[14], r_u[15], amax_u32)
                                    yv_chunks.append((yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7))
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipe.consumer_release(acc_cons)
                                acc_cons.advance()
                                inv_sc, exp_byte = fp8_ue8m0_from_amax_f32(bf16x2_to_max_f32(amax_u32))
                                n_sub = n_tile & Int32(3)
                                if row_valid:
                                    packed_scale = packed_scale | (exp_byte << Uint32(n_sub << Int32(3)))
                                if const_expr(self.use_shfl):
                                    qw0, qw1, qw2, qw3 = [], [], [], []
                                    for ec in cutlass.range_constexpr(8):
                                        yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7 = yv_chunks[ec]
                                        q0, q1 = quant8_bf16x2_with_inv_scale(yv0, yv1, yv2, yv3, inv_sc)
                                        q2, q3 = quant8_bf16x2_with_inv_scale(yv4, yv5, yv6, yv7, inv_sc)
                                        qw0.append(q0)
                                        qw1.append(q1)
                                        qw2.append(q2)
                                        qw3.append(q3)
                                    tw0 = _transpose_8x8_u32(*qw0, lane_id)
                                    tw1 = _transpose_8x8_u32(*qw1, lane_id)
                                    tw2 = _transpose_8x8_u32(*qw2, lane_id)
                                    tw3 = _transpose_8x8_u32(*qw3, lane_id)
                                    col_base = Int64(n_tile << Int32(7)) + c_byte_off
                                    r_base = r_chunk << Int32(3)
                                    for rr in cutlass.range_constexpr(8):
                                        sr = cta_m + r_base + Int32(rr)
                                        if sr < e_end:
                                            st_global_v4_u32(a2_base + Int64(sr) * inter64 + col_base, tw0[rr], tw1[rr], tw2[rr], tw3[rr])
                                        elif sr < e_pad_end:
                                            z0 = Uint32(0)
                                            st_global_v4_u32(a2_base + Int64(sr) * inter64 + col_base, z0, z0, z0, z0)
                                else:
                                    for ec in cutlass.range_constexpr(8):
                                        yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7 = yv_chunks[ec]
                                        q0, q1 = quant8_bf16x2_with_inv_scale(yv0, yv1, yv2, yv3, inv_sc)
                                        q2, q3 = quant8_bf16x2_with_inv_scale(yv4, yv5, yv6, yv7, inv_sc)
                                        st_shared_v4_u32(self_y_base + Uint32(ec << 4), q0, q1, q2, q3)
                                    epi_bar.arrive_and_wait()
                                    col_base = Int64(n_tile << Int32(7)) + c_byte_off
                                    for r0 in cutlass.range_constexpr(0, 128, 16):
                                        r_loc = Int32(r0) + r_chunk
                                        sr = cta_m + r_loc
                                        if sr < e_end:
                                            v0, v1, v2, v3 = ld_shared_v4_u32(s_epi_u32 + Uint32(r_loc * Int32(self.epi_row_stride) + (c_chunk << Int32(4))))
                                            st_global_v4_u32(a2_base + Int64(sr) * inter64 + col_base, v0, v1, v2, v3)
                                        elif sr < e_pad_end:
                                            z0 = Uint32(0)
                                            st_global_v4_u32(a2_base + Int64(sr) * inter64 + col_base, z0, z0, z0, z0)
                                    epi_bar.arrive_and_wait()
                                if n_sub == Int32(3) or (n_tile + Int32(1)) == num_n_w13:
                                    n_pack = Int64(n_tile >> Int32(2))
                                    if row_valid:
                                        _st_u32_l2_evict_last(a2s_base + (n_pack * a2s_stride_k + Int64(sorted_r_self)) * Int64(4), packed_scale)
                                    elif sorted_r_self < e_pad_end:
                                        _st_u32_l2_evict_last(a2s_base + (n_pack * a2s_stride_k + Int64(sorted_r_self)) * Int64(4), Uint32(0))
                                    packed_scale = Uint32(0)
                            next_work = next_work + num_clusters
                        work_base = e_work_end
            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    _FUSED_W13_3S_CLS_HOLDER[0] = _Sm100Fp8MoeFusedW13ThreeSlot
    _FUSED_W13_DUALB_CLS_HOLDER[0] = _Sm100Fp8MoeFusedW13DualB
    return _FUSED_W13_3S_CLS_HOLDER[0]


def _build_fused_w13_dualb_class() -> type:
    if _FUSED_W13_DUALB_CLS_HOLDER[0] is None:
        _build_fused_w13_3s_class()
    return _FUSED_W13_DUALB_CLS_HOLDER[0]


def _get_fused_w13_dualb_runner(dev: torch.device) -> Any:
    """Cached SM100 Dual-B (shared sA/sSFA, dual sBg/sBu) fused W13+SwiGLU+quant runner."""
    arch = cute_arch_tag(dev)
    key: tuple[Any, ...] = ("fp8_moe_fused_w13_dualb_r2_ab5sf4bl", arch)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn
        opts = cute_compile_options(device=dev)

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            dualb_cls = _build_fused_w13_dualb_class()
            i32, i64, fp8 = cutlass.Int32, cutlass.Int64, cutlass.Float8E4M3FN
            mp_s, mt_s, e_s, hpk_s, ipk_s = [cute.sym_int() for _ in range(5)]
            h_s = cute.sym_int(divisibility=128)
            i_s = cute.sym_int(divisibility=128)
            ti_s = cute.sym_int(divisibility=256)
            w13_s2 = cute.sym_int(divisibility=16)
            a1sk_s = cute.sym_int64(divisibility=4)
            w13e_s, w13k_s = cute.sym_int64(), cute.sym_int64()
            a2sk_s = cute.sym_int64(divisibility=4)
            return cute.compile(
                dualb_cls(
                    ab_stage=5,
                    acc_pair_stages=1,
                    use_shfl=True,
                    sf_stages=4,
                    pol_a=0x14F0000000000000,
                    pol_w=0x14F0000000000000,
                ),
                cute.runtime.make_fake_tensor(fp8, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, hpk_s), stride=(1, a1sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (ti_s, h_s, e_s), stride=(h_s, 1, w13_s2), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (e_s, ti_s, hpk_s), stride=(w13e_s, 1, w13k_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, ipk_s), stride=(1, a2sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                i32(128),
                i32(640),
                i32(2560),
                i32(4096),
                i32(128),
                i64(4096),
                i64(16384),
                i64(4096),
                i64(4096),
                i32(74),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=opts,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options=opts,
            cuda_arch=arch,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_fused_w13_3s_runner(dev: torch.device) -> Any:
    arch = cute_arch_tag(dev)
    use_shfl = is_sm103(dev)
    ab_stage = 8
    sf_stages = 4 if use_shfl else 2
    pol_aw = 0x14F0000000000000 if use_shfl else 0
    key: tuple[Any, ...] = ("fp8_moe_fused_w13_3s_r2_ab8sf4bl", arch, ab_stage, sf_stages, use_shfl)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn
        opts = cute_compile_options(device=dev)

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            w13_cls = _build_fused_w13_3s_class()
            i32, i64, fp8 = cutlass.Int32, cutlass.Int64, cutlass.Float8E4M3FN
            mp_s, mt_s, e_s, hpk_s, ipk_s = [cute.sym_int() for _ in range(5)]
            h_s = cute.sym_int(divisibility=128)
            i_s = cute.sym_int(divisibility=128)
            ti_s = cute.sym_int(divisibility=256)
            # Keep 32-bit sym_int for 3D TMA mode-2 stride (CuTe DSL 4.8.0 sym_int64 corrupts TMA).
            w13_s2 = cute.sym_int(divisibility=16)
            a1sk_s = cute.sym_int64(divisibility=4)
            w13e_s, w13k_s = cute.sym_int64(), cute.sym_int64()
            a2sk_s = cute.sym_int64(divisibility=4)
            return cute.compile(
                w13_cls(
                    ab_stage=ab_stage,
                    acc_stage=3,
                    epi_row_stride=144,
                    use_shfl=use_shfl,
                    sf_stages=sf_stages,
                    pol_a=pol_aw,
                    pol_w=pol_aw,
                ),
                cute.runtime.make_fake_tensor(fp8, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, hpk_s), stride=(1, a1sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (ti_s, h_s, e_s), stride=(h_s, 1, w13_s2), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (e_s, ti_s, hpk_s), stride=(w13e_s, 1, w13k_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, ipk_s), stride=(1, a2sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                i32(128),
                i32(640),
                i32(2560),
                i32(4096),
                i32(128),
                i64(4096),
                i64(16384),
                i64(4096),
                i32(74),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=opts,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options=opts,
            cuda_arch=arch,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn



def _build_fused_w2_tma_class() -> type:
    """Lazily construct 2-CTA 256x128x128 ab_stage=6 acc_stage=3 epi_stage=4 TMA_STORE W2 GEMM class."""
    if _FUSED_W2_TMA_CLS_HOLDER[0] is not None:
        return _FUSED_W2_TMA_CLS_HOLDER[0]

    import cutlass
    from cutlass._mlir.dialects import llvm
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint32, const_expr
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.utils import LayoutEnum
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from quack import copy_utils
    from quack.pipeline import PipelineAsyncUmma, PipelineTmaUmma, PipelineUmmaAsync

    EVICT_FIRST_POLICY = 0x12F0000000000000

    @dsl_user_op
    def _ld_global_s32(addr_i64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                Int32.mlir_type,
                [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    from ..cute_ptx_mem import st_shared_v4_u32 as _st_shared_v4_u32

    class _Sm100Fp8MoeW2Tma:
        """2-CTA 256xNx128 single-sB FP8 W2 GEMM (async TMA_STORE)."""

        def __init__(
            self,
            *,
            ab_stage: int = 6,
            acc_stage: int = 3,
            epi_stage: int = 4,
            store_mode: int = 1,
            raster: str = "n_inner",
            k5_sf: bool = False,
            hoist_div: bool = False,
            tile_n: int = 128,
            epi_tile: tuple[int, int] | None = None,
            sf_pipe_stages: int = 2,
        ):
            if store_mode not in (0, 1, 2):
                raise ValueError(f"store_mode must be 0 (NOSTORE), 1 (TMA_NORM), or 2 (TMA_EV1), got {store_mode}")
            if raster not in ("n_inner", "m_inner"):
                raise ValueError(f"raster must be 'n_inner' or 'm_inner', got {raster!r}")
            if tile_n not in (128, 160, 256):
                raise ValueError(f"tile_n must be 128, 160, or 256, got {tile_n}")
            if epi_stage < 1:
                raise ValueError(f"epi_stage must be >= 1, got {epi_stage}")
            if epi_tile is None:
                epi_tile = (128, 32) if tile_n == 160 else (128, 64)
            if (
                len(epi_tile) != 2
                or epi_tile[0] != 128
                or epi_tile[1] not in (16, 32, 64, 128)
                or tile_n % epi_tile[1] != 0
            ):
                raise ValueError(f"unsupported epi_tile={epi_tile!r} for tile_n={tile_n}")
            self.tile_m = 256
            self.tile_n = int(tile_n)
            self.tile_k = 128
            self.mma_tiler = (256, self.tile_n, 128)
            self.cta_tile_shape_mnk = (128, self.tile_n, 128)
            self.cluster_shape_mnk = (2, 1, 1)
            self.ab_stage = ab_stage
            self.acc_stage = acc_stage
            epi_m, epi_n = epi_tile
            self.epi_tile = (int(epi_m), int(epi_n))
            self.num_epi_n = self.tile_n // self.epi_tile[1]
            self.epi_stage = epi_stage
            self.store_mode = store_mode  # 0=nostore, 1=tma_norm, 2=tma_evict_first
            self.evict_first = store_mode == 2
            self.m_inner = raster == "m_inner"
            # k5_sf=True packs all 5 kt (I==640, k2_cnt==5) into 1 sf_pipe stage (2x5=10 smem slots).
            self.k5_sf = bool(k5_sf)
            self.hoist_div = bool(hoist_div)
            self.sf_pipe_stages = int(sf_pipe_stages)
            if self.sf_pipe_stages < 2:
                raise ValueError(f"sf_pipe_stages must be >= 2, got {sf_pipe_stages}")
            self.k_pack_tiles = 5 if self.k5_sf else 4
            self.sf_smem_stages = self.sf_pipe_stages * self.k_pack_tiles
            # sSFA covers 128 rows/CTA (512 B/slot); make_smem_layout_sfb rounds tile_n up to 128.
            self.sfa_n_atoms = 1
            self.sfb_n_atoms = (self.tile_n + 127) >> 7
            self.b_groups = (self.tile_n + 31) >> 5
            self.sfa_stage_bytes = self.sfa_n_atoms * 512
            self.sfb_stage_bytes = self.sfb_n_atoms * 512
            self.sf_vec_size = 32
            self.cta_group = tcgen05.CtaGroup.TWO
            self.a_dtype = cutlass.Float8E4M3FN
            self.b_dtype = cutlass.Float8E4M3FN
            self.sf_dtype = cutlass.Float8E8M0FNU
            self.acc_dtype = Float32
            self.d_dtype = cutlass.BFloat16
            self.d_layout = LayoutEnum.ROW_MAJOR
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sf_warp_id = 6
            self.threads_per_cta = 7 * 32
    
        @cute.jit
        def __call__(
            self,
            mA2,
            mA2s,
            mW2,
            mW2s,
            mOut2,
            mMeta,
            num_experts,
            hidden_size,
            inter_size,
            m_padded,
            a2s_stride_k,
            w2s_stride_e,
            w2s_stride_k,
            num_clusters,
            stream,
        ):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                (self.tile_m, self.tile_n),
            )
            cl = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk),
                (tiled_mma.thr_id.shape,),
            )
            a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage)
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.ab_stage)
            sfa_smem = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, self.sf_smem_stages
            )
            sfb_smem = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, self.sf_smem_stages
            )
            sfa_one_cosize = int(cute.cosize(cute.slice_(sfa_smem, (None, None, None, 0))))
            sfb_one_cosize = int(cute.cosize(cute.slice_(sfb_smem, (None, None, None, 0))))
            sfa_all_cosize = int(cute.cosize(sfa_smem))
            sfb_all_cosize = int(cute.cosize(sfb_smem))
            assert (
                sfa_one_cosize == self.sfa_stage_bytes
                and sfa_all_cosize == self.sfa_stage_bytes * self.sf_smem_stages
            ), (
                f"W2_TMA sSFA layout mismatch for {self.mma_tiler}, stages={self.sf_smem_stages}: "
                f"stage={sfa_one_cosize} (expected {self.sfa_stage_bytes}), "
                f"total={sfa_all_cosize} (expected {self.sfa_stage_bytes * self.sf_smem_stages})"
            )
            assert self.sfb_n_atoms in (1, 2, 3), (
                f"W2_TMA unsupported sfb_n_atoms={self.sfb_n_atoms} for tile_n={self.tile_n}"
            )
            assert (
                sfb_one_cosize == self.sfb_stage_bytes
                and sfb_all_cosize == self.sfb_stage_bytes * self.sf_smem_stages
            ), (
                f"W2_TMA sSFB layout mismatch for {self.mma_tiler}, atoms={self.sfb_n_atoms}, "
                f"stages={self.sf_smem_stages}: stage={sfb_one_cosize} (expected {self.sfb_stage_bytes}), "
                f"total={sfb_all_cosize} (expected {self.sfb_stage_bytes * self.sf_smem_stages})"
            )
            epi_smem = sm100_utils.make_smem_layout_epi(
                self.d_dtype, self.d_layout, self.epi_tile, self.epi_stage
            )
            # cute.select avoids MLIR Swizzle slice-verifier aborts on 2-CTA odd-N (e.g. tile_n=160).
            a_one = cute.select(a_smem, mode=[0, 1, 2])
            b_one = cute.select(b_smem, mode=[0, 1, 2])
            epi_one = cute.slice_(epi_smem, (None, None, 0))
    
            tma_a, t_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mA2,
                a_one,
                self.mma_tiler,
                tiled_mma,
                cl.shape,
            )
            tma_b, t_b = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                mW2,
                b_one,
                self.mma_tiler,
                tiled_mma,
                cl.shape,
            )
            d_cta_v_layout = cute.composition(cute.make_identity_layout(mOut2.shape), self.epi_tile)
            tma_d, t_d = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mOut2,
                epi_one,
                d_cta_v_layout,
            )
            atom_thr = cute.size(tiled_mma.thr_id.shape)
            self.tx_bytes = (
                cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
            ) * atom_thr
    
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem, (None, None, None, 0)),
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem, (None, None, None, 0)),
            )
            self.acc_cols = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake))
            self.sfa_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFA_layout)
                )
            )
            self.sfb_cols = const_expr(
                tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(cute.make_ptr(self.sf_dtype, 0, cute.AddressSpace.tmem), tCtSFB_layout)
                )
            )
            raw_cols = const_expr(int(self.acc_cols) + int(self.sfa_cols) + int(self.sfb_cols))
            self.num_tmem_cols = const_expr(max(32, 1 << (raw_cols - 1).bit_length()))
            assert raw_cols <= 512 and self.num_tmem_cols <= 512, f"TMEM {raw_cols} -> {self.num_tmem_cols}"
    
            @cute.struct
            class SS:
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(a_smem.outer)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem.outer)], 1024]
                sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem)], 128]
                sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem)], 128]
                sEpi: cute.struct.Align[cute.struct.MemRange[self.d_dtype, cute.cosize(epi_smem.outer)], 1024]
    
            assert SS.size_in_bytes() <= 227 * 1024, f"SMEM {SS.size_in_bytes()}"
            self.SS = SS
            self.smem_bytes = SS.size_in_bytes()
            self.tmem_raw_cols = raw_cols
            self.kernel(
                tiled_mma,
                tma_a,
                t_a,
                mA2s,
                tma_b,
                t_b,
                mW2s,
                tma_d,
                t_d,
                mMeta,
                num_experts,
                hidden_size,
                inter_size,
                m_padded,
                a2s_stride_k,
                w2s_stride_e,
                w2s_stride_k,
                cl,
                a_smem,
                b_smem,
                sfa_smem,
                sfb_smem,
                epi_smem,
                tCtSFA_layout,
                tCtSFB_layout,
            ).launch(
                grid=(num_clusters * 2, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                cluster=self.cluster_shape_mnk,
                stream=stream,
                use_pdl=False,
                min_blocks_per_mp=1,
            )
    
        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_a,
            mA2,
            mA2s,
            tma_b,
            mW2,
            mW2s,
            tma_d,
            mOut2,
            mMeta,
            num_experts,
            hidden_size,
            inter_size,
            m_padded,
            a2s_stride_k,
            w2s_stride_e,
            w2s_stride_k,
            cl,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            epi_smem,
            tCtSFA_layout,
            tCtSFB_layout,
        ):
            bidx, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = tidx & Int32(31)
            mma_v = bidx % Int32(2)
            is_leader = mma_v == 0
            cluster_id = bidx >> Int32(1)
            num_clusters = grid_x >> Int32(1)
    
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            if const_expr(self.store_mode > 0):
                if warp_idx == Int32(0):
                    cpasync.prefetch_descriptor(tma_d)
    
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.SS)
            ab_pipe = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.tx_bytes,
                cta_layout_vmnk=cl,
                defer_sync=True,
            )
            sf_pipe = PipelineAsyncUmma.create(
                num_stages=self.sf_pipe_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                cta_layout_vmnk=cl,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=False,
                syncwarp_before_release=False,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                cta_layout_vmnk=cl,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            epi_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar, allocator_warp_id=0, is_two_cta=True
            )
            cute.arch.mbarrier_init_fence()
            pipeline_init_arrive(cluster_shape_mn=cl, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=cl)
            tmem.allocate(self.num_tmem_cols)
    
            sA = storage.sA.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sB = storage.sB.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem)
            sSFB = storage.sSFB.get_tensor(sfb_smem)
            sD = storage.sEpi.get_tensor(epi_smem.outer, swizzle=epi_smem.inner)
    
            meta_base = mMeta.iterator.toint()
            if const_expr(self.tile_n == 128):
                num_n_w2 = hidden_size >> Int32(7)
            elif const_expr(self.tile_n == 256):
                num_n_w2 = hidden_size >> Int32(8)
            else:
                num_n_w2 = hidden_size // Int32(self.tile_n)
            k2_cnt = inter_size >> Int32(7)
            k_pk = (k2_cnt + Int32(3)) >> Int32(2)
            thr_mma = tiled_mma.get_slice(mma_v)
    
            if warp_idx == self.tma_warp_id:
                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = _ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = _ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        mW_e = mW2[None, None, e]
                        mA_e = cute.domain_offset((e_start, 0), mA2)
                        if const_expr(self.m_inner):
                            e_work_end = work_base + n_m_tiles * num_n_w2
                            n_tile = Int32(0)
                            m_t = Int32(0)
                            step_n = Int32(0)
                            step_m = Int32(0)
                            if const_expr(self.hoist_div):
                                if next_work < e_work_end:
                                    lw0 = next_work - work_base
                                    if n_m_tiles == Int32(1):
                                        n_tile = lw0
                                        step_n = num_clusters
                                    else:
                                        n_tile = lw0 // n_m_tiles
                                        m_t = lw0 - n_tile * n_m_tiles
                                        if next_work + num_clusters < e_work_end:
                                            step_n = num_clusters // n_m_tiles
                                            step_m = num_clusters - step_n * n_m_tiles
                            while next_work < e_work_end:
                                if const_expr(not self.hoist_div):
                                    lw = next_work - work_base
                                    n_tile = lw // n_m_tiles
                                    m_t = lw - n_tile * n_m_tiles
                                gA = cute.local_tile(mA_e, cute.select(self.mma_tiler, [0, 2]), (m_t, None))
                                gW = cute.local_tile(mW_e, cute.select(self.mma_tiler, [1, 2]), (n_tile, None))
                                copy_A = copy_utils.tma_get_block_copy_fn(
                                    tma_a,
                                    src_tensor=thr_mma.partition_A(gA),
                                    dst_tensor=sA,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "M"},
                                )
                                copy_W = copy_utils.tma_get_block_copy_fn(
                                    tma_b,
                                    src_tensor=thr_mma.partition_B(gW),
                                    dst_tensor=sB,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "N"},
                                )
                                peek_e = (
                                    ab_pipe.producer_try_acquire(ab_prod)
                                    if Int32(0) < k2_cnt
                                    else Boolean(True)
                                )
                                for kt in cutlass.range(k2_cnt, unroll=1):
                                    ab_pipe.producer_acquire(ab_prod, peek_e)
                                    ab_bar = ab_pipe.producer_get_barrier(ab_prod)
                                    stg = ab_prod.index
                                    copy_A(kt, stg, tma_bar_ptr=ab_bar)
                                    copy_W(kt, stg, tma_bar_ptr=ab_bar)
                                    ab_pipe.producer_commit(ab_prod)
                                    ab_prod.advance()
                                    peek_e = (
                                        ab_pipe.producer_try_acquire(ab_prod)
                                        if kt + Int32(1) < k2_cnt
                                        else Boolean(True)
                                    )
                                next_work = next_work + num_clusters
                                if const_expr(self.hoist_div):
                                    m_t = m_t + step_m
                                    n_tile = n_tile + step_n
                                    wrap = m_t >= n_m_tiles
                                    m_t = (m_t - n_m_tiles) if wrap else m_t
                                    n_tile = (n_tile + Int32(1)) if wrap else n_tile
                            work_base = e_work_end
                        else:
                            e_work_end = work_base + n_m_tiles
                            while next_work < e_work_end:
                                m_t = next_work - work_base
                                gA = cute.local_tile(mA_e, cute.select(self.mma_tiler, [0, 2]), (m_t, None))
                                copy_A = copy_utils.tma_get_block_copy_fn(
                                    tma_a,
                                    src_tensor=thr_mma.partition_A(gA),
                                    dst_tensor=sA,
                                    tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "M"},
                                )
                                for n_tile in cutlass.range(num_n_w2, unroll=1):
                                    gW = cute.local_tile(mW_e, cute.select(self.mma_tiler, [1, 2]), (n_tile, None))
                                    copy_W = copy_utils.tma_get_block_copy_fn(
                                        tma_b,
                                        src_tensor=thr_mma.partition_B(gW),
                                        dst_tensor=sB,
                                        tma_multicast={"cluster_shape": (2, 1), "multicast_dim": "N"},
                                    )
                                    peek_e = (
                                        ab_pipe.producer_try_acquire(ab_prod)
                                        if Int32(0) < k2_cnt
                                        else Boolean(True)
                                    )
                                    for kt in cutlass.range(k2_cnt, unroll=1):
                                        ab_pipe.producer_acquire(ab_prod, peek_e)
                                        ab_bar = ab_pipe.producer_get_barrier(ab_prod)
                                        stg = ab_prod.index
                                        copy_A(kt, stg, tma_bar_ptr=ab_bar)
                                        copy_W(kt, stg, tma_bar_ptr=ab_bar)
                                        ab_pipe.producer_commit(ab_prod)
                                        ab_prod.advance()
                                        peek_e = (
                                            ab_pipe.producer_try_acquire(ab_prod)
                                            if kt + Int32(1) < k2_cnt
                                            else Boolean(True)
                                        )
                                next_work = next_work + num_clusters
                            work_base = e_work_end
    
            if warp_idx == self.sf_warp_id:
                sSFA_u = Uint32(storage.sSFA.data_ptr().toint())
                sSFB_u = Uint32(storage.sSFB.data_ptr().toint())
                a2s_base = mA2s.iterator.toint()
                w2s_base = mW2s.iterator.toint()
                lane_off = Uint32(lane_id << Int32(4))
                sf_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.sf_pipe_stages)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = _ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = _ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        w2s_e = w2s_base + Int64(e) * w2s_stride_e * Int64(4)
                        e_work_end = work_base + (n_m_tiles * num_n_w2 if const_expr(self.m_inner) else n_m_tiles)
                        n_tile_cur = Int32(0)
                        m_t = Int32(0)
                        step_n = Int32(0)
                        step_m = Int32(0)
                        if const_expr(self.m_inner and self.hoist_div):
                            if next_work < e_work_end:
                                lw0 = next_work - work_base
                                if n_m_tiles == Int32(1):
                                    n_tile_cur = lw0
                                    step_n = num_clusters
                                else:
                                    n_tile_cur = lw0 // n_m_tiles
                                    m_t = lw0 - n_tile_cur * n_m_tiles
                                    if next_work + num_clusters < e_work_end:
                                        step_n = num_clusters // n_m_tiles
                                        step_m = num_clusters - step_n * n_m_tiles
                        while next_work < e_work_end:
                            if const_expr(self.m_inner):
                                if const_expr(not self.hoist_div):
                                    lw = next_work - work_base
                                    n_tile_cur = lw // n_m_tiles
                                    m_t = lw - n_tile_cur * n_m_tiles
                            else:
                                m_t = next_work - work_base
                            cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                            r0 = cta_m + lane_id
                            n_iters = Int32(1) if const_expr(self.m_inner) else num_n_w2
                            for _it in cutlass.range(n_iters, unroll=1):
                                n_tile = n_tile_cur if const_expr(self.m_inner) else _it
                                if const_expr(self.tile_n == 128):
                                    w_r = (Int64(n_tile) << Int64(7)) + Int64(lane_id)
                                elif const_expr(self.tile_n == 256):
                                    w_r = (Int64(n_tile) << Int64(8)) + Int64(lane_id)
                                else:
                                    w_r = Int64(n_tile) * Int64(self.tile_n) + Int64(lane_id)
                                if const_expr(self.k5_sf):
                                    if Int32(0) < k2_cnt:
                                        peek_sf = sf_pipe.producer_try_acquire(sf_prod)
                                        has_k4 = Int32(4) < k2_cnt
                                        sa0 = Uint32(_ld_global_s32(a2s_base + Int64(r0) * Int64(4))) if r0 < e_end else Uint32(0)
                                        sa1 = Uint32(_ld_global_s32(a2s_base + Int64(r0 + Int32(32)) * Int64(4))) if (r0 + Int32(32)) < e_end else Uint32(0)
                                        sa2 = Uint32(_ld_global_s32(a2s_base + Int64(r0 + Int32(64)) * Int64(4))) if (r0 + Int32(64)) < e_end else Uint32(0)
                                        sa3 = Uint32(_ld_global_s32(a2s_base + Int64(r0 + Int32(96)) * Int64(4))) if (r0 + Int32(96)) < e_end else Uint32(0)
                                        sa0_4 = Uint32(_ld_global_s32(a2s_base + (a2s_stride_k + Int64(r0)) * Int64(4))) if (has_k4 and r0 < e_end) else Uint32(0)
                                        sa1_4 = Uint32(_ld_global_s32(a2s_base + (a2s_stride_k + Int64(r0 + Int32(32))) * Int64(4))) if (has_k4 and (r0 + Int32(32)) < e_end) else Uint32(0)
                                        sa2_4 = Uint32(_ld_global_s32(a2s_base + (a2s_stride_k + Int64(r0 + Int32(64))) * Int64(4))) if (has_k4 and (r0 + Int32(64)) < e_end) else Uint32(0)
                                        sa3_4 = Uint32(_ld_global_s32(a2s_base + (a2s_stride_k + Int64(r0 + Int32(96))) * Int64(4))) if (has_k4 and (r0 + Int32(96)) < e_end) else Uint32(0)
                                        pw0 = w2s_e + w_r * Int64(4)
                                        pw1 = w2s_e + (w2s_stride_k + w_r) * Int64(4)
                                        sb0 = Uint32(_ld_global_s32(pw0))
                                        sb1 = Uint32(_ld_global_s32(pw0 + Int64(128)))
                                        sb2 = Uint32(_ld_global_s32(pw0 + Int64(256)))
                                        sb3 = Uint32(_ld_global_s32(pw0 + Int64(384)))
                                        sb0_4 = Uint32(_ld_global_s32(pw1)) if has_k4 else Uint32(0)
                                        sb1_4 = Uint32(_ld_global_s32(pw1 + Int64(128))) if has_k4 else Uint32(0)
                                        sb2_4 = Uint32(_ld_global_s32(pw1 + Int64(256))) if has_k4 else Uint32(0)
                                        sb3_4 = Uint32(_ld_global_s32(pw1 + Int64(384))) if has_k4 else Uint32(0)
                                        if const_expr(self.sfb_n_atoms >= 2):
                                            sb4 = Uint32(_ld_global_s32(pw0 + Int64(512)))
                                            sb4_4 = Uint32(_ld_global_s32(pw1 + Int64(512))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 6):
                                                sb5 = Uint32(_ld_global_s32(pw0 + Int64(640)))
                                                sb5_4 = Uint32(_ld_global_s32(pw1 + Int64(640))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 7):
                                                sb6 = Uint32(_ld_global_s32(pw0 + Int64(768)))
                                                sb6_4 = Uint32(_ld_global_s32(pw1 + Int64(768))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 8):
                                                sb7 = Uint32(_ld_global_s32(pw0 + Int64(896)))
                                                sb7_4 = Uint32(_ld_global_s32(pw1 + Int64(896))) if has_k4 else Uint32(0)
                                        if const_expr(self.sfb_n_atoms >= 3):
                                            sb8 = Uint32(_ld_global_s32(pw0 + Int64(1024)))
                                            sb8_4 = Uint32(_ld_global_s32(pw1 + Int64(1024))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 10):
                                                sb9 = Uint32(_ld_global_s32(pw0 + Int64(1152)))
                                                sb9_4 = Uint32(_ld_global_s32(pw1 + Int64(1152))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 11):
                                                sb10 = Uint32(_ld_global_s32(pw0 + Int64(1280)))
                                                sb10_4 = Uint32(_ld_global_s32(pw1 + Int64(1280))) if has_k4 else Uint32(0)
                                            if const_expr(self.b_groups >= 12):
                                                sb11 = Uint32(_ld_global_s32(pw0 + Int64(1408)))
                                                sb11_4 = Uint32(_ld_global_s32(pw1 + Int64(1408))) if has_k4 else Uint32(0)
                                        sf_pipe.producer_acquire(sf_prod, peek_sf)
                                        base_slot = Uint32(sf_prod.index) * Uint32(5)
                                        for sub_k in cutlass.range_constexpr(4):
                                            if Int32(sub_k) < k2_cnt:
                                                slot_idx = base_slot + Uint32(sub_k)
                                                sfa_off = slot_idx * Uint32(512) + lane_off
                                                sfb_off = slot_idx * Uint32(self.sfb_stage_bytes) + lane_off
                                                sh = Uint32(sub_k << 3)
                                                _st_shared_v4_u32(
                                                    sSFA_u + sfa_off,
                                                    ((sa0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                )
                                                _st_shared_v4_u32(
                                                    sSFB_u + sfb_off,
                                                    ((sb0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                )
                                                if const_expr(self.sfb_n_atoms >= 2):
                                                    # make_smem_layout_sfb order=(2,1): N-atoms outer (+512 B).
                                                    _st_shared_v4_u32(
                                                        sSFB_u + sfb_off + Uint32(512),
                                                        ((sb4 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                        (((sb5 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 6)
                                                        else Uint32(0),
                                                        (((sb6 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 7)
                                                        else Uint32(0),
                                                        (((sb7 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 8)
                                                        else Uint32(0),
                                                    )
                                                if const_expr(self.sfb_n_atoms >= 3):
                                                    _st_shared_v4_u32(
                                                        sSFB_u + sfb_off + Uint32(1024),
                                                        ((sb8 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                        (((sb9 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 10)
                                                        else Uint32(0),
                                                        (((sb10 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 11)
                                                        else Uint32(0),
                                                        (((sb11 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 12)
                                                        else Uint32(0),
                                                    )
                                        if has_k4:
                                            slot_idx4 = base_slot + Uint32(4)
                                            sfa_off4 = slot_idx4 * Uint32(512) + lane_off
                                            sfb_off4 = slot_idx4 * Uint32(self.sfb_stage_bytes) + lane_off
                                            _st_shared_v4_u32(
                                                sSFA_u + sfa_off4,
                                                (sa0_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sa1_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sa2_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sa3_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                            )
                                            _st_shared_v4_u32(
                                                sSFB_u + sfb_off4,
                                                (sb0_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sb1_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sb2_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                (sb3_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                            )
                                            if const_expr(self.sfb_n_atoms >= 2):
                                                _st_shared_v4_u32(
                                                    sSFB_u + sfb_off4 + Uint32(512),
                                                    (sb4_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb5_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 6)
                                                    else Uint32(0),
                                                    ((sb6_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 7)
                                                    else Uint32(0),
                                                    ((sb7_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 8)
                                                    else Uint32(0),
                                                )
                                            if const_expr(self.sfb_n_atoms >= 3):
                                                _st_shared_v4_u32(
                                                    sSFB_u + sfb_off4 + Uint32(1024),
                                                    (sb8_4 & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb9_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 10)
                                                    else Uint32(0),
                                                    ((sb10_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 11)
                                                    else Uint32(0),
                                                    ((sb11_4 & Uint32(0xFF)) * Uint32(0x01010101))
                                                    if const_expr(self.b_groups >= 12)
                                                    else Uint32(0),
                                                )
                                        cute.arch.fence_proxy("async.shared", space="cta")
                                        sf_pipe.producer_commit(sf_prod)
                                        sf_prod.advance()
                                else:
                                    peek_sf = (
                                        sf_pipe.producer_try_acquire(sf_prod)
                                        if Int32(0) < k_pk
                                        else Boolean(True)
                                    )
                                    for kp_i in cutlass.range(k_pk, unroll=1):
                                        kp = Int64(kp_i)
                                        ak = kp * a2s_stride_k
                                        sa0 = Uint32(_ld_global_s32(a2s_base + (ak + Int64(r0)) * Int64(4))) if r0 < e_end else Uint32(0)
                                        sa1 = Uint32(_ld_global_s32(a2s_base + (ak + Int64(r0 + Int32(32))) * Int64(4))) if (r0 + Int32(32)) < e_end else Uint32(0)
                                        sa2 = Uint32(_ld_global_s32(a2s_base + (ak + Int64(r0 + Int32(64))) * Int64(4))) if (r0 + Int32(64)) < e_end else Uint32(0)
                                        sa3 = Uint32(_ld_global_s32(a2s_base + (ak + Int64(r0 + Int32(96))) * Int64(4))) if (r0 + Int32(96)) < e_end else Uint32(0)
                                        pw = w2s_e + (kp * w2s_stride_k + w_r) * Int64(4)
                                        sb0 = Uint32(_ld_global_s32(pw))
                                        sb1 = Uint32(_ld_global_s32(pw + Int64(128)))
                                        sb2 = Uint32(_ld_global_s32(pw + Int64(256)))
                                        sb3 = Uint32(_ld_global_s32(pw + Int64(384)))
                                        if const_expr(self.sfb_n_atoms >= 2):
                                            sb4 = Uint32(_ld_global_s32(pw + Int64(512)))
                                            if const_expr(self.b_groups >= 6):
                                                sb5 = Uint32(_ld_global_s32(pw + Int64(640)))
                                            if const_expr(self.b_groups >= 7):
                                                sb6 = Uint32(_ld_global_s32(pw + Int64(768)))
                                            if const_expr(self.b_groups >= 8):
                                                sb7 = Uint32(_ld_global_s32(pw + Int64(896)))
                                        if const_expr(self.sfb_n_atoms >= 3):
                                            sb8 = Uint32(_ld_global_s32(pw + Int64(1024)))
                                            if const_expr(self.b_groups >= 10):
                                                sb9 = Uint32(_ld_global_s32(pw + Int64(1152)))
                                            if const_expr(self.b_groups >= 11):
                                                sb10 = Uint32(_ld_global_s32(pw + Int64(1280)))
                                            if const_expr(self.b_groups >= 12):
                                                sb11 = Uint32(_ld_global_s32(pw + Int64(1408)))
                                        sf_pipe.producer_acquire(sf_prod, peek_sf)
                                        base_slot = Uint32(sf_prod.index) << Int32(2)
                                        for sub_k in cutlass.range_constexpr(4):
                                            if (kp_i << Int32(2)) + Int32(sub_k) < k2_cnt:
                                                slot_idx = base_slot + Uint32(sub_k)
                                                sfa_off = slot_idx * Uint32(512) + lane_off
                                                sfb_off = slot_idx * Uint32(self.sfb_stage_bytes) + lane_off
                                                sh = Uint32(sub_k << 3)
                                                _st_shared_v4_u32(
                                                    sSFA_u + sfa_off,
                                                    ((sa0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sa3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                )
                                                _st_shared_v4_u32(
                                                    sSFB_u + sfb_off,
                                                    ((sb0 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb1 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb2 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                    ((sb3 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                )
                                                if const_expr(self.sfb_n_atoms >= 2):
                                                    _st_shared_v4_u32(
                                                        sSFB_u + sfb_off + Uint32(512),
                                                        ((sb4 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                        (((sb5 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 6)
                                                        else Uint32(0),
                                                        (((sb6 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 7)
                                                        else Uint32(0),
                                                        (((sb7 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 8)
                                                        else Uint32(0),
                                                    )
                                                if const_expr(self.sfb_n_atoms >= 3):
                                                    _st_shared_v4_u32(
                                                        sSFB_u + sfb_off + Uint32(1024),
                                                        ((sb8 >> sh) & Uint32(0xFF)) * Uint32(0x01010101),
                                                        (((sb9 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 10)
                                                        else Uint32(0),
                                                        (((sb10 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 11)
                                                        else Uint32(0),
                                                        (((sb11 >> sh) & Uint32(0xFF)) * Uint32(0x01010101))
                                                        if const_expr(self.b_groups >= 12)
                                                        else Uint32(0),
                                                    )
                                        cute.arch.fence_proxy("async.shared", space="cta")
                                        sf_pipe.producer_commit(sf_prod)
                                        sf_prod.advance()
                                        peek_sf = (
                                            sf_pipe.producer_try_acquire(sf_prod)
                                            if kp_i + Int32(1) < k_pk
                                            else Boolean(True)
                                        )
                            next_work = next_work + num_clusters
                            if const_expr(self.m_inner and self.hoist_div):
                                m_t = m_t + step_m
                                n_tile_cur = n_tile_cur + step_n
                                wrap = m_t >= n_m_tiles
                                m_t = (m_t - n_m_tiles) if wrap else m_t
                                n_tile_cur = (n_tile_cur + Int32(1)) if wrap else n_tile_cur
                        work_base = e_work_end
    
            if warp_idx != self.tma_warp_id and warp_idx != self.sf_warp_id:
                tmem.wait_for_alloc()
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stage))
    
            if warp_idx == self.mma_warp_id:
                acc_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_b = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
                tCtSFA = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + self.acc_cols, dtype=self.sf_dtype), tCtSFA_layout
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + self.acc_cols + self.sfa_cols, dtype=self.sf_dtype),
                    tCtSFB_layout,
                )
                c_sfa = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA, self.cta_group)
                c_sfb = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB, self.cta_group)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                nkb = cute.size(tCrA, mode=[2])
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                sf_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.sf_pipe_stages)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stage)
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = _ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = _ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        tiles_per_expert = n_m_tiles * num_n_w2
                        e_work_end = work_base + (tiles_per_expert if const_expr(self.m_inner) else n_m_tiles)
                        while next_work < e_work_end:
                            n_iters = Int32(1) if const_expr(self.m_inner) else num_n_w2
                            for _it in cutlass.range(n_iters, unroll=1):
                                peek_ab = (
                                    ab_pipe.consumer_try_wait(ab_cons)
                                    if (Int32(0) < k2_cnt and is_leader)
                                    else Boolean(True)
                                )
                                peek_sf = (
                                    sf_pipe.consumer_try_wait(sf_cons)
                                    if (Int32(0) < k2_cnt and is_leader)
                                    else Boolean(True)
                                )
                                if is_leader:
                                    acc_pipe.producer_acquire(acc_prod)
                                acc = tCtAcc_b[None, None, None, acc_prod.index]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for kt in cutlass.range(k2_cnt, unroll=1):
                                    sub_k = kt if const_expr(self.k5_sf) else (kt & Int32(3))
                                    sf_done = (
                                        (kt + Int32(1)) == k2_cnt
                                        if const_expr(self.k5_sf)
                                        else ((sub_k == Int32(3)) or ((kt + Int32(1)) == k2_cnt))
                                    )
                                    if is_leader:
                                        ab_pipe.consumer_wait(ab_cons, peek_ab)
                                        if sub_k == Int32(0):
                                            sf_pipe.consumer_wait(sf_cons, peek_sf)
                                        stg = ab_cons.index
                                        sf_stg = (
                                            (sf_cons.index * Int32(5) + sub_k)
                                            if const_expr(self.k5_sf)
                                            else ((sf_cons.index << Int32(2)) + sub_k)
                                        )
                                        c_sfa(sf_stg)
                                        c_sfb(sf_stg)
                                        for kb in cutlass.range_constexpr(nkb):
                                            kc = (None, None, kb, stg)
                                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[None, None, kb].iterator)
                                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[None, None, kb].iterator)
                                            cute.gemm(tiled_mma, acc, tCrA[kc], tCrB[kc], acc)
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        ab_pipe.consumer_release(ab_cons)
                                        if sf_done:
                                            sf_pipe.consumer_release(sf_cons)
                                    ab_cons.advance()
                                    if sf_done:
                                        sf_cons.advance()
                                        peek_sf = (
                                            sf_pipe.consumer_try_wait(sf_cons)
                                            if (kt + Int32(1) < k2_cnt and is_leader)
                                            else Boolean(True)
                                        )
                                    peek_ab = (
                                        ab_pipe.consumer_try_wait(ab_cons)
                                        if (kt + Int32(1) < k2_cnt and is_leader)
                                        else Boolean(True)
                                    )
                                if is_leader:
                                    acc_pipe.producer_commit(acc_prod)
                                acc_prod.advance()
                            next_work = next_work + num_clusters
                        work_base = e_work_end
    
            if warp_idx < 4:
                tCtAcc_b = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout)
                acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stage)
                if const_expr(self.store_mode > 0):
                    copy_atom_t2r = sm100_utils.get_tmem_load_op(
                        self.cta_tile_shape_mnk,
                        self.d_layout,
                        self.d_dtype,
                        self.acc_dtype,
                        self.epi_tile,
                        True,
                    )
                    tAcc_epi = cute.flat_divide(tCtAcc_b[((None, None), 0, 0, None)], self.epi_tile)
                    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                    tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                    cAcc_epi = cute.flat_divide(
                        cute.make_identity_tensor(self.cta_tile_shape_mnk[:2]), self.epi_tile
                    )
                    tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
                    sub_shape = tTR_cAcc[None, None, None, 0, 0].shape
                    tTR_rAcc = cute.make_rmem_tensor(sub_shape, self.acc_dtype)
                    tTR_rD = cute.make_rmem_tensor(sub_shape, self.d_dtype)
                    copy_atom_r2s = sm100_utils.get_smem_store_op(
                        self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r
                    )
                    tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                    thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                    tRS_sD = thr_copy_r2s.partition_D(sD)
                    tRS_rD = tiled_copy_r2s.retile(tTR_rD)
                    epi_buf = Int32(0)
                    if const_expr(self.hoist_div):
                        sD_g = cute.group_modes(sD, 0, 2)
                        gD_epi_0 = cute.zipped_divide(
                            cute.local_tile(mOut2, (128, self.tile_n), (0, 0)),
                            self.epi_tile,
                        )
                        bSG_sD_h, _ = cpasync.tma_partition(
                            tma_d,
                            0,
                            cute.make_layout(1),
                            sD_g,
                            gD_epi_0,
                        )
    
                work_base = Int32(0)
                next_work = cluster_id
                for e in cutlass.range(num_experts, unroll=1):
                    e_start = _ld_global_s32(meta_base + Int64(e) * Int64(4))
                    e_end = _ld_global_s32(meta_base + Int64(num_experts + e) * Int64(4))
                    cnt = e_end - e_start
                    if cnt > Int32(0):
                        n_m_tiles = (cnt + Int32(255)) >> Int32(8)
                        if const_expr(self.m_inner):
                            e_work_end = work_base + n_m_tiles * num_n_w2
                            n_tile = Int32(0)
                            m_t = Int32(0)
                            step_n = Int32(0)
                            step_m = Int32(0)
                            if const_expr(self.hoist_div):
                                if next_work < e_work_end:
                                    lw0 = next_work - work_base
                                    if n_m_tiles == Int32(1):
                                        n_tile = lw0
                                        step_n = num_clusters
                                    else:
                                        n_tile = lw0 // n_m_tiles
                                        m_t = lw0 - n_tile * n_m_tiles
                                        if next_work + num_clusters < e_work_end:
                                            step_n = num_clusters // n_m_tiles
                                            step_m = num_clusters - step_n * n_m_tiles
                            while next_work < e_work_end:
                                if const_expr(not self.hoist_div):
                                    lw = next_work - work_base
                                    n_tile = lw // n_m_tiles
                                    m_t = lw - n_tile * n_m_tiles
                                cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                                acc_pipe.consumer_wait(acc_cons)
                                if const_expr(self.store_mode > 0):
                                    # Per-CTA 128-row half aligns cleanly to align=128; skip store if straddling CTA >= e_end.
                                    if cta_m < e_end:
                                        acc_idx = acc_cons.index
                                        if const_expr(self.tile_n == 128):
                                            n_col = n_tile << Int32(7)
                                        elif const_expr(self.tile_n == 256):
                                            n_col = n_tile << Int32(8)
                                        else:
                                            n_col = n_tile * Int32(self.tile_n)
                                        mD_tile = cute.domain_offset((cta_m, n_col), mOut2)
                                        gD_mn = cute.local_tile(mD_tile, (128, self.tile_n), (0, 0))
                                        gD_epi = cute.zipped_divide(gD_mn, self.epi_tile)
                                        if const_expr(self.hoist_div):
                                            _, bSG_gD = cpasync.tma_partition(
                                                tma_d,
                                                0,
                                                cute.make_layout(1),
                                                sD_g,
                                                gD_epi,
                                            )
                                            bSG_sD_use = bSG_sD_h
                                        else:
                                            bSG_sD_use, bSG_gD = cpasync.tma_partition(
                                                tma_d,
                                                0,
                                                cute.make_layout(1),
                                                cute.group_modes(sD, 0, 2),
                                                gD_epi,
                                            )
                                        for epi_n in cutlass.range_constexpr(self.num_epi_n):
                                            cute.copy(
                                                tiled_copy_t2r,
                                                tTR_tAcc[None, None, None, 0, epi_n, acc_idx],
                                                tTR_rAcc,
                                            )
                                            if const_expr(epi_n == self.num_epi_n - 1):
                                                cute.arch.fence_view_async_tmem_load()
                                                acc_pipe.consumer_release(acc_cons)
                                            tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                                            if warp_idx == Int32(0):
                                                cute.arch.cp_async_bulk_wait_group(self.epi_stage - 1, read=True)
                                            epi_bar.arrive_and_wait()
                                            cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                                            cute.arch.fence_proxy("async.shared", space="cta")
                                            epi_bar.arrive_and_wait()
                                            if warp_idx == Int32(0):
                                                if const_expr(self.evict_first):
                                                    cute.copy(
                                                        tma_d,
                                                        bSG_sD_use[(None, epi_buf)],
                                                        bSG_gD[(None, (0, epi_n))],
                                                        cache_policy=Int64(EVICT_FIRST_POLICY),
                                                    )
                                                else:
                                                    cute.copy(
                                                        tma_d,
                                                        bSG_sD_use[(None, epi_buf)],
                                                        bSG_gD[(None, (0, epi_n))],
                                                    )
                                                cute.arch.cp_async_bulk_commit_group()
                                            epi_buf = epi_buf + Int32(1)
                                            if epi_buf == Int32(self.epi_stage):
                                                epi_buf = Int32(0)
                                    else:
                                        acc_pipe.consumer_release(acc_cons)
                                else:
                                    acc_pipe.consumer_release(acc_cons)
                                acc_cons.advance()
                                next_work = next_work + num_clusters
                                if const_expr(self.hoist_div):
                                    m_t = m_t + step_m
                                    n_tile = n_tile + step_n
                                    wrap = m_t >= n_m_tiles
                                    m_t = (m_t - n_m_tiles) if wrap else m_t
                                    n_tile = (n_tile + Int32(1)) if wrap else n_tile
                            work_base = e_work_end
                        else:
                            e_work_end = work_base + n_m_tiles
                            while next_work < e_work_end:
                                m_t = next_work - work_base
                                cta_m = e_start + (m_t << Int32(8)) + (mma_v << Int32(7))
                                if const_expr(self.store_mode > 0 and self.hoist_div):
                                    mD_row = cute.domain_offset((cta_m, Int32(0)), mOut2)
                                for n_tile in cutlass.range(num_n_w2, unroll=1):
                                    acc_pipe.consumer_wait(acc_cons)
                                    if const_expr(self.store_mode > 0):
                                        if cta_m < e_end:
                                            acc_idx = acc_cons.index
                                            if const_expr(self.hoist_div):
                                                gD_mn = cute.local_tile(mD_row, (128, self.tile_n), (0, n_tile))
                                                gD_epi = cute.zipped_divide(gD_mn, self.epi_tile)
                                                _, bSG_gD = cpasync.tma_partition(
                                                    tma_d,
                                                    0,
                                                    cute.make_layout(1),
                                                    sD_g,
                                                    gD_epi,
                                                )
                                                bSG_sD_use = bSG_sD_h
                                            else:
                                                if const_expr(self.tile_n == 128):
                                                    n_col = n_tile << Int32(7)
                                                elif const_expr(self.tile_n == 256):
                                                    n_col = n_tile << Int32(8)
                                                else:
                                                    n_col = n_tile * Int32(self.tile_n)
                                                mD_tile = cute.domain_offset((cta_m, n_col), mOut2)
                                                gD_mn = cute.local_tile(mD_tile, (128, self.tile_n), (0, 0))
                                                gD_epi = cute.zipped_divide(gD_mn, self.epi_tile)
                                                bSG_sD_use, bSG_gD = cpasync.tma_partition(
                                                    tma_d,
                                                    0,
                                                    cute.make_layout(1),
                                                    cute.group_modes(sD, 0, 2),
                                                    gD_epi,
                                                )
                                            for epi_n in cutlass.range_constexpr(self.num_epi_n):
                                                cute.copy(
                                                    tiled_copy_t2r,
                                                    tTR_tAcc[None, None, None, 0, epi_n, acc_idx],
                                                    tTR_rAcc,
                                                )
                                                if const_expr(epi_n == self.num_epi_n - 1):
                                                    cute.arch.fence_view_async_tmem_load()
                                                    acc_pipe.consumer_release(acc_cons)
                                                tTR_rD.store(tTR_rAcc.load().to(self.d_dtype))
                                                if warp_idx == Int32(0):
                                                    cute.arch.cp_async_bulk_wait_group(self.epi_stage - 1, read=True)
                                                epi_bar.arrive_and_wait()
                                                cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, epi_buf])
                                                cute.arch.fence_proxy("async.shared", space="cta")
                                                epi_bar.arrive_and_wait()
                                                if warp_idx == Int32(0):
                                                    if const_expr(self.evict_first):
                                                        cute.copy(
                                                            tma_d,
                                                            bSG_sD_use[(None, epi_buf)],
                                                            bSG_gD[(None, (0, epi_n))],
                                                            cache_policy=Int64(EVICT_FIRST_POLICY),
                                                        )
                                                    else:
                                                        cute.copy(
                                                            tma_d,
                                                            bSG_sD_use[(None, epi_buf)],
                                                            bSG_gD[(None, (0, epi_n))],
                                                        )
                                                    cute.arch.cp_async_bulk_commit_group()
                                                epi_buf = epi_buf + Int32(1)
                                                if epi_buf == Int32(self.epi_stage):
                                                    epi_buf = Int32(0)
                                        else:
                                            acc_pipe.consumer_release(acc_cons)
                                    else:
                                        acc_pipe.consumer_release(acc_cons)
                                    acc_cons.advance()
                                next_work = next_work + num_clusters
                            work_base = e_work_end
    
            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))
            if const_expr(self.store_mode > 0):
                if warp_idx == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0)
            tmem_free_bar.arrive_and_wait()
    
    
    _RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}
    
    

    _FUSED_W2_TMA_CLS_HOLDER[0] = _Sm100Fp8MoeW2Tma
    return _FUSED_W2_TMA_CLS_HOLDER[0]


def _get_fused_w2_tma_runner(
    dev: torch.device,
    *,
    fast_i640_n256: bool = False,
    fast_n256: bool = False,
) -> Any:
    arch = cute_arch_tag(dev)
    if fast_i640_n256:
        key: tuple[Any, ...] = ("fp8_moe_w2_tma_n256_ab5_a1_e128s1_k5_hd_v1", arch)
        kw: dict[str, Any] = dict(
            ab_stage=5,
            acc_stage=1,
            epi_stage=1,
            store_mode=1,
            raster="m_inner",
            k5_sf=True,
            hoist_div=True,
            tile_n=256,
            epi_tile=(128, 128),
        )
    elif fast_n256:
        key = ("fp8_moe_w2_tma_n256_ab5_a1_e128s1_k4_hd_v1", arch)
        kw = dict(
            ab_stage=5,
            acc_stage=1,
            epi_stage=1,
            store_mode=1,
            raster="m_inner",
            k5_sf=False,
            hoist_div=True,
            tile_n=256,
            epi_tile=(128, 128),
        )
    else:
        key = ("fp8_moe_w2_tma_ab6_a3_e4_v2_sfg", arch)
        kw = dict(ab_stage=6, acc_stage=3, epi_stage=4, store_mode=1, raster="m_inner")
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn
        opts = cute_compile_options(device=dev)

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            w2_cls = _build_fused_w2_tma_class()
            i32, i64, fp8, bf16 = cutlass.Int32, cutlass.Int64, cutlass.Float8E4M3FN, cutlass.BFloat16
            mp_s, e_s, mt_s, ipk_s = [cute.sym_int() for _ in range(4)]
            h_s = cute.sym_int(divisibility=128)
            i_s = cute.sym_int(divisibility=128)
            # Keep 32-bit sym_int for 3D TMA mode-2 stride (CuTe DSL 4.8.0 sym_int64 corrupts TMA).
            w2_s2 = cute.sym_int(divisibility=16)
            a2sk_s = cute.sym_int64(divisibility=4)
            w2e_s, w2k_s = cute.sym_int64(), cute.sym_int64()
            return cute.compile(
                w2_cls(**kw),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, ipk_s), stride=(1, a2sk_s), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (h_s, i_s, e_s), stride=(i_s, 1, w2_s2), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (e_s, h_s, ipk_s), stride=(w2e_s, 1, w2k_s), assumed_align=4),
                cute.runtime.make_fake_tensor(bf16, (mp_s, h_s), stride=(h_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                i32(128),
                i32(2560),
                i32(640),
                i32(4096),
                i64(4096),
                i64(5120),
                i64(2560),
                i32(74),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=opts,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options=opts,
            cuda_arch=arch,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _build_swq_i640_class() -> type:
    """Lazily construct I=640 SW-pipelined SwiGLU+UE8M0 quant runner (0-ULP)."""
    if _SWQ_I640_CLS_HOLDER[0] is not None:
        return _SWQ_I640_CLS_HOLDER[0]

    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from ..cute_ptx_math import _fp8_pack_qwarp_exps
    from ..cute_ptx_mem import (
        ld_global_cs_v4_u32,
        ld_global_s32,
        st_global_cs_v4_u32,
        st_global_u32,
        st_global_v4_u32,
    )

    _SWIGLU_QUANT16_PTX = """{
        .reg .u32 lo0, hi0, lo1, hi1;
        .reg .b32 b0, b1, b2, b3;
        .reg .f32 t0, t1, t2, t3, mx;
        .reg .b64 pg0, pg1, pt0, pt1, k_nlog2e, k_one, k_inv;
        .reg .b32 s0, s1, y0, y1, y2, y3, y4, y5, y6, y7;
        .reg .b32 a0, a1, bm0;
        .reg .u32 mx_bits, exp_bits, inv_bits;
        .reg .b16 p0, p1, p2, p3;
    
        mov.b64 k_nlog2e, 0xBFB8AA3BBFB8AA3B;
        mov.b64 k_one,    0x3F8000003F800000;
    
        // Pairs 0 & 1 + incremental BF16x2 abs-max (overlaps ALU with next SFU).
        shl.b32 lo0, $5, 16;  and.b32 hi0, $5, 0xffff0000;
        shl.b32 lo1, $6, 16;  and.b32 hi1, $6, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
        ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
        rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
        mul.rn.bf16x2 y0, s0, $13;     mul.rn.bf16x2 y1, s1, $14;
        abs.bf16x2 a0, y0;  abs.bf16x2 a1, y1;  max.bf16x2 bm0, a0, a1;
    
        // Pairs 2 & 3
        shl.b32 lo0, $7, 16;  and.b32 hi0, $7, 0xffff0000;
        shl.b32 lo1, $8, 16;  and.b32 hi1, $8, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
        ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
        rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
        mul.rn.bf16x2 y2, s0, $15;     mul.rn.bf16x2 y3, s1, $16;
        abs.bf16x2 a0, y2;  abs.bf16x2 a1, y3;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;
    
        // Pairs 4 & 5
        shl.b32 lo0, $9, 16;   and.b32 hi0, $9, 0xffff0000;
        shl.b32 lo1, $10, 16;  and.b32 hi1, $10, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
        ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
        rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
        mul.rn.bf16x2 y4, s0, $17;     mul.rn.bf16x2 y5, s1, $18;
        abs.bf16x2 a0, y4;  abs.bf16x2 a1, y5;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;
    
        // Pairs 6 & 7
        shl.b32 lo0, $11, 16;  and.b32 hi0, $11, 0xffff0000;
        shl.b32 lo1, $12, 16;  and.b32 hi1, $12, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_nlog2e;  mul.rn.f32x2 pt1, pg1, k_nlog2e;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        ex2.approx.f32 t0, t0;  ex2.approx.f32 t1, t1;
        ex2.approx.f32 t2, t2;  ex2.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        add.rn.f32x2 pt0, k_one, pt0;  add.rn.f32x2 pt1, k_one, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        rcp.approx.f32 t0, t0;  rcp.approx.f32 t1, t1;
        rcp.approx.f32 t2, t2;  rcp.approx.f32 t3, t3;
        mov.b32 b0, t0; mov.b32 b1, t1; mov.b32 b2, t2; mov.b32 b3, t3;
        mov.b64 pt0, {b0, b1};  mov.b64 pt1, {b2, b3};
        mul.rn.f32x2 pt0, pg0, pt0;  mul.rn.f32x2 pt1, pg1, pt1;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.bf16x2.f32 s0, t1, t0;  cvt.rn.bf16x2.f32 s1, t3, t2;
        mul.rn.bf16x2 y6, s0, $19;     mul.rn.bf16x2 y7, s1, $20;
        abs.bf16x2 a0, y6;  abs.bf16x2 a1, y7;  max.bf16x2 a0, a0, a1;  max.bf16x2 bm0, bm0, a0;
    
        // 8-lane quarter-warp 3-step butterfly in BF16x2, then scalar FP32 max.
        shfl.sync.bfly.b32 a0, bm0, 4, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
        shfl.sync.bfly.b32 a0, bm0, 2, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
        shfl.sync.bfly.b32 a0, bm0, 1, 31, 0xffffffff;  max.bf16x2 bm0, bm0, a0;
        shl.b32 lo0, bm0, 16;  and.b32 hi0, bm0, 0xffff0000;
        mov.b32 t0, lo0;  mov.b32 t1, hi0;
        max.f32 mx, t0, t1;
    
        // Exact 3-instruction UE8M0 scale.
        max.f32 mx, mx, 0f38D1B717;
        mov.b32 mx_bits, mx;
        add.u32 mx_bits, mx_bits, 0x001fffff;
        and.b32 exp_bits, mx_bits, 0x7f800000;
        sub.u32 exp_bits, exp_bits, 0x04000000;
        sub.u32 inv_bits, 0x7f000000, exp_bits;
        shr.u32 $4, exp_bits, 23;
        mov.b64 k_inv, {inv_bits, inv_bits};
    
        // Packed f32x2 scaling + satfinite FP8 E4M3x2 conversion -> 4x u32 (16B).
        shl.b32 lo0, y0, 16;  and.b32 hi0, y0, 0xffff0000;
        shl.b32 lo1, y1, 16;  and.b32 hi1, y1, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.satfinite.e4m3x2.f32 p0, t1, t0;
        cvt.rn.satfinite.e4m3x2.f32 p1, t3, t2;
        mov.b32 $0, {p0, p1};
    
        shl.b32 lo0, y2, 16;  and.b32 hi0, y2, 0xffff0000;
        shl.b32 lo1, y3, 16;  and.b32 hi1, y3, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.satfinite.e4m3x2.f32 p2, t1, t0;
        cvt.rn.satfinite.e4m3x2.f32 p3, t3, t2;
        mov.b32 $1, {p2, p3};
    
        shl.b32 lo0, y4, 16;  and.b32 hi0, y4, 0xffff0000;
        shl.b32 lo1, y5, 16;  and.b32 hi1, y5, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.satfinite.e4m3x2.f32 p0, t1, t0;
        cvt.rn.satfinite.e4m3x2.f32 p1, t3, t2;
        mov.b32 $2, {p0, p1};
    
        shl.b32 lo0, y6, 16;  and.b32 hi0, y6, 0xffff0000;
        shl.b32 lo1, y7, 16;  and.b32 hi1, y7, 0xffff0000;
        mov.b64 pg0, {lo0, hi0};  mov.b64 pg1, {lo1, hi1};
        mul.rn.f32x2 pt0, pg0, k_inv;  mul.rn.f32x2 pt1, pg1, k_inv;
        mov.b64 {b0, b1}, pt0;  mov.b64 {b2, b3}, pt1;
        mov.b32 t0, b0; mov.b32 t1, b1; mov.b32 t2, b2; mov.b32 t3, b3;
        cvt.rn.satfinite.e4m3x2.f32 p2, t1, t0;
        cvt.rn.satfinite.e4m3x2.f32 p3, t3, t2;
        mov.b32 $3, {p2, p3};
    }"""
    
    _SWIGLU_QUANT16_CONSTRAINTS = "=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"
    
    
    @dsl_user_op
    def _swiglu_quant16_noside(
        gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7,
        uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7,
        *, loc=None, ip=None,
    ):
        """Local copy of moe.py _swiglu_quant16_bf16_qwarp_ue8m0 with has_side_effects=False."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 5)
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7)
            ],
            _SWIGLU_QUANT16_PTX,
            _SWIGLU_QUANT16_CONSTRAINTS,
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(5))
    
    
    @dsl_user_op
    def _swiglu_quant16_side(
        gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7,
        uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7,
        *, loc=None, ip=None,
    ):
        """Side-effecting variant reserved for rare non-uniform partial-row tails."""
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 5)
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7)
            ],
            _SWIGLU_QUANT16_PTX,
            _SWIGLU_QUANT16_CONSTRAINTS,
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(5))
    
    
    @dsl_user_op
    def _createpolicy_l2_evict_last(*, loc=None, ip=None) -> Int64:
        return Int64(
            llvm.inline_asm(
                Int64.mlir_type,
                [],
                "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
                "=l",
                has_side_effects=True,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )
    
    
    @dsl_user_op
    def _st_u32_l2_cache_hint(addr, val, policy, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int64(policy).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::no_allocate.L2::cache_hint.u32 [$0], $1, $2;",
            "l,r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    
    

    class SwqI640SwPipeRunner:
        """Specialized I=640 (4 full + 1 tail) SWQ with 1-row-ahead SW-pipeline + optional evict hints.
    
        - lean=False: full 16-reg (gate+up) 1-row-ahead ping-pong prefetch (SWQ_V2_SWPIPE_I640).
        - lean=True:  half-row 8-reg (gate[0:16B]+up[0:16B]) prefetch to keep peak regs <=64 (SWQ_V2_LEAN_I640).
        - use_evict=True: adds runtime a2_cs_thresh arg (partial a2 st.cs for r0 >= thresh) + optional a2s evict_last.
        """
    
        def __init__(self, *, lean: bool = False, use_evict: bool = False, a2s_evict_last: bool = False):
            self.threads = 128
            self.lean = bool(lean)
            self.use_evict = bool(use_evict)
            self.a2s_evict_last = bool(use_evict and a2s_evict_last)
    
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
            tiles_per_group,
            grid_ctas,
            a2_cs_thresh,
            stream,
        ):
            self.kernel(
                mGateUp,
                mMeta,
                mA2,
                mA2Scale,
                num_experts,
                stride_ask,
                tiles_per_group,
                a2_cs_thresh,
            ).launch(grid=(grid_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=True)
    
        @cute.kernel
        def kernel(self, mGateUp, mMeta, mA2, mA2Scale, num_experts, stride_ask, tiles_per_group, a2_cs_thresh):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            group_id = warp_id >> Int32(1)
            sub = warp_id & Int32(1)
            lane_id = tidx & Int32(31)
            qw = lane_id >> Int32(3)
            sl = lane_id & Int32(7)
    
            meta_base = mMeta.iterator.toint()
            total_tiles = ld_global_s32(meta_base + Int64(3 * num_experts) * Int64(4))
            tile_start = (bidx * Int32(2) + group_id) * tiles_per_group
    
            if tile_start < total_tiles:
                gu_base = mGateUp.iterator.toint()
                a2_base = mA2.iterator.toint()
                a2s_base = mA2Scale.iterator.toint()
    
                # I=640 specialized constants: gu_row_bytes=2560, up_off=1280, a2_row_bytes=640.
                gu_base_sl = gu_base + Int64(sl * Int32(32))
                gu_up_sl = gu_base_sl + Int64(1280)
                a2_base_sl = a2_base + Int64(sl * Int32(16))
                stride_ask_bytes = stride_ask * Int64(4)
                cu_off = Int32(2) * num_experts
                zero_u = Uint32(0)
    
                g_koff_q = Int64(qw * Int32(256))
                q_koff_q = Int64(qw * Int32(128))
                g_tail_off = Int64(qw * Int32(2560)) + Int64(1024)
                q_tail_off = Int64(qw * Int32(640)) + Int64(512)
                a2s_tail_off = stride_ask_bytes + Int64(qw * Int32(4))
    
                policy_last = Int64(0)
                if const_expr(self.a2s_evict_last):
                    policy_last = _createpolicy_l2_evict_last()
    
                lo = Int32(0)
                hi = num_experts
                while lo + Int32(1) < hi:
                    mid = (lo + hi) >> Int32(1)
                    c_mid = ld_global_s32(meta_base + Int64(cu_off + mid) * Int64(4))
                    if c_mid <= tile_start:
                        lo = mid
                    else:
                        hi = mid
                e_start = ld_global_s32(meta_base + Int64(lo) * Int64(4))
                e_end = ld_global_s32(meta_base + Int64(num_experts + lo) * Int64(4))
                e_tile0 = ld_global_s32(meta_base + Int64(cu_off + lo) * Int64(4))
                e_tile_next = ld_global_s32(meta_base + Int64(cu_off + lo + Int32(1)) * Int64(4))
    
                cute.arch.griddepcontrol_wait()
    
                tile_end = tile_start + tiles_per_group
                if tile_end > total_tiles:
                    tile_end = total_tiles
    
                tile = tile_start
                while tile < tile_end:
                    if tile >= e_tile_next:
                        lo = lo + Int32(1)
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
                        e_tile_next = ld_global_s32(meta_base + Int64(cu_off + lo + Int32(1)) * Int64(4))
    
                    r0 = Int64(e_start) + Int64((tile - e_tile0) * Int32(_SWQ_BLOCK_M) + sub * Int32(4))
                    e_end64 = Int64(e_end)
                    use_cs_a2 = r0 >= a2_cs_thresh
    
                    if (r0 + Int64(3)) < e_end64:
                        gu_r0 = gu_base_sl + r0 * Int64(2560)
                        up_r0 = gu_up_sl + r0 * Int64(2560)
                        q_r0 = a2_base_sl + r0 * Int64(640)
                        a2s_r0 = a2s_base + r0 * Int64(4)
    
                        g0p = gu_r0 + g_koff_q
                        u0p = up_r0 + g_koff_q
                        q0p = q_r0 + q_koff_q
                        gtp = gu_r0 + g_tail_off
                        utp = up_r0 + g_tail_off
                        qtp = q_r0 + q_tail_off
    
                        if const_expr(not self.lean):
                            # Full 16-reg 1-row-ahead ping-pong SW-pipeline: r0 -> r1 -> r2 -> r3 -> tail(k=4, r=qw).
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(g0p)
                            a4, a5, a6, a7 = ld_global_cs_v4_u32(g0p + Int64(16))
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(u0p)
                            b4, b5, b6, b7 = ld_global_cs_v4_u32(u0p + Int64(16))
    
                            # Step 0: prefetch r1 while computing r0
                            c0, c1, c2, c3 = ld_global_cs_v4_u32(g0p + Int64(2560))
                            c4, c5, c6, c7 = ld_global_cs_v4_u32(g0p + Int64(2576))
                            d0, d1, d2, d3 = ld_global_cs_v4_u32(u0p + Int64(2560))
                            d4, d5, d6, d7 = ld_global_cs_v4_u32(u0p + Int64(2576))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p, o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p, o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p, o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0, pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0, pk)
    
                            # Step 1: prefetch r2 while computing r1
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(g0p + Int64(5120))
                            a4, a5, a6, a7 = ld_global_cs_v4_u32(g0p + Int64(5136))
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(u0p + Int64(5120))
                            b4, b5, b6, b7 = ld_global_cs_v4_u32(u0p + Int64(5136))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(4), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(4), pk)
    
                            # Step 2: prefetch r3 while computing r2
                            c0, c1, c2, c3 = ld_global_cs_v4_u32(g0p + Int64(7680))
                            c4, c5, c6, c7 = ld_global_cs_v4_u32(g0p + Int64(7696))
                            d0, d1, d2, d3 = ld_global_cs_v4_u32(u0p + Int64(7680))
                            d4, d5, d6, d7 = ld_global_cs_v4_u32(u0p + Int64(7696))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(8), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(8), pk)
    
                            # Step 3: prefetch tail (k=4, r=qw) while computing r3
                            a0, a1, a2, a3 = ld_global_cs_v4_u32(gtp)
                            a4, a5, a6, a7 = ld_global_cs_v4_u32(gtp + Int64(16))
                            b0, b1, b2, b3 = ld_global_cs_v4_u32(utp)
                            b4, b5, b6, b7 = ld_global_cs_v4_u32(utp + Int64(16))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(12), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(12), pk)
    
                            # Step 4: drain tail (k=4, r=qw)
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(qtp, o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(qtp, o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(qtp, o0, o1, o2, o3)
                            if sl == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + a2s_tail_off, eb, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + a2s_tail_off, eb)
                        else:
                            # Lean 8-reg half-row 1-row-ahead prefetch (targets <=64 regs without spilling).
                            g0, g1, g2, g3 = ld_global_cs_v4_u32(g0p)
                            g4, g5, g6, g7 = ld_global_cs_v4_u32(g0p + Int64(16))
                            u0, u1, u2, u3 = ld_global_cs_v4_u32(u0p)
                            u4, u5, u6, u7 = ld_global_cs_v4_u32(u0p + Int64(16))
    
                            # Step 0
                            ng0, ng1, ng2, ng3 = ld_global_cs_v4_u32(g0p + Int64(2560))
                            nu0, nu1, nu2, nu3 = ld_global_cs_v4_u32(u0p + Int64(2560))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7
                            )
                            ng4, ng5, ng6, ng7 = ld_global_cs_v4_u32(g0p + Int64(2576))
                            nu4, nu5, nu6, nu7 = ld_global_cs_v4_u32(u0p + Int64(2576))
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p, o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p, o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p, o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0, pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0, pk)
    
                            # Step 1
                            g0, g1, g2, g3 = ld_global_cs_v4_u32(g0p + Int64(5120))
                            u0, u1, u2, u3 = ld_global_cs_v4_u32(u0p + Int64(5120))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7,
                                nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7,
                            )
                            g4, g5, g6, g7 = ld_global_cs_v4_u32(g0p + Int64(5136))
                            u4, u5, u6, u7 = ld_global_cs_v4_u32(u0p + Int64(5136))
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(640), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(4), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(4), pk)
    
                            # Step 2
                            ng0, ng1, ng2, ng3 = ld_global_cs_v4_u32(g0p + Int64(7680))
                            nu0, nu1, nu2, nu3 = ld_global_cs_v4_u32(u0p + Int64(7680))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7
                            )
                            ng4, ng5, ng6, ng7 = ld_global_cs_v4_u32(g0p + Int64(7696))
                            nu4, nu5, nu6, nu7 = ld_global_cs_v4_u32(u0p + Int64(7696))
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(1280), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(8), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(8), pk)
    
                            # Step 3
                            g0, g1, g2, g3 = ld_global_cs_v4_u32(gtp)
                            u0, u1, u2, u3 = ld_global_cs_v4_u32(utp)
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7,
                                nu0, nu1, nu2, nu3, nu4, nu5, nu6, nu7,
                            )
                            g4, g5, g6, g7 = ld_global_cs_v4_u32(gtp + Int64(16))
                            u4, u5, u6, u7 = ld_global_cs_v4_u32(utp + Int64(16))
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q0p + Int64(1920), o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + Int64(12), pk, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + Int64(12), pk)
    
                            # Step 4: drain tail (k=4, r=qw)
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(qtp, o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(qtp, o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(qtp, o0, o1, o2, o3)
                            if sl == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_r0 + a2s_tail_off, eb, policy_last)
                                else:
                                    st_global_u32(a2s_r0 + a2s_tail_off, eb)
                    elif r0 < e_end64:
                        # Partial-row tail (1..3 rows) for I=640; uses side-effecting helper for non-uniform k=4.
                        r_lim = r0 + Int64(4)
                        if r_lim > e_end64:
                            r_lim = e_end64
                        r_cur = r0
                        while r_cur < r_lim:
                            gu_row = gu_base_sl + r_cur * Int64(2560)
                            up_row = gu_up_sl + r_cur * Int64(2560)
                            q_row = a2_base_sl + r_cur * Int64(640)
                            a2s_row = a2s_base + r_cur * Int64(4)
                            ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_row + g_koff_q)
                            ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_row + g_koff_q + Int64(16))
                            ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_row + g_koff_q)
                            ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_row + g_koff_q + Int64(16))
                            o0, o1, o2, o3, eb = _swiglu_quant16_noside(
                                ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                            )
                            if const_expr(self.use_evict):
                                if use_cs_a2:
                                    st_global_cs_v4_u32(q_row + q_koff_q, o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q_row + q_koff_q, o0, o1, o2, o3)
                            else:
                                st_global_v4_u32(q_row + q_koff_q, o0, o1, o2, o3)
                            pk = _fp8_pack_qwarp_exps(eb)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_row, pk, policy_last)
                                else:
                                    st_global_u32(a2s_row, pk)
    
                            in_k = qw == Int32(0)
                            ga0, ga1, ga2, ga3 = zero_u, zero_u, zero_u, zero_u
                            ga4, ga5, ga6, ga7 = zero_u, zero_u, zero_u, zero_u
                            ua0, ua1, ua2, ua3 = zero_u, zero_u, zero_u, zero_u
                            ua4, ua5, ua6, ua7 = zero_u, zero_u, zero_u, zero_u
                            if in_k:
                                ga0, ga1, ga2, ga3 = ld_global_cs_v4_u32(gu_row + Int64(1024))
                                ga4, ga5, ga6, ga7 = ld_global_cs_v4_u32(gu_row + Int64(1040))
                                ua0, ua1, ua2, ua3 = ld_global_cs_v4_u32(up_row + Int64(1024))
                                ua4, ua5, ua6, ua7 = ld_global_cs_v4_u32(up_row + Int64(1040))
                            o0, o1, o2, o3, eb = _swiglu_quant16_side(
                                ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7,
                                ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7,
                            )
                            e_valid = zero_u
                            if in_k:
                                if const_expr(self.use_evict):
                                    if use_cs_a2:
                                        st_global_cs_v4_u32(q_row + Int64(512), o0, o1, o2, o3)
                                    else:
                                        st_global_v4_u32(q_row + Int64(512), o0, o1, o2, o3)
                                else:
                                    st_global_v4_u32(q_row + Int64(512), o0, o1, o2, o3)
                                e_valid = eb
                            pk = _fp8_pack_qwarp_exps(e_valid)
                            if lane_id == Int32(0):
                                if const_expr(self.a2s_evict_last):
                                    _st_u32_l2_cache_hint(a2s_row + stride_ask_bytes, pk, policy_last)
                                else:
                                    st_global_u32(a2s_row + stride_ask_bytes, pk)
                            r_cur = r_cur + Int64(1)
                    tile = tile + Int32(1)
            cute.arch.griddepcontrol_launch_dependents()

    _SWQ_I640_CLS_HOLDER[0] = SwqI640SwPipeRunner
    return _SWQ_I640_CLS_HOLDER[0]


def _get_swiglu_quant_i640_runner(dev: torch.device) -> Any:
    arch = cute_arch_tag(dev)
    key: tuple[Any, ...] = ("fp8_moe_swq_i640_swpipe_v1", arch)
    fn = _CUTE_RUNNERS.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_RUNNERS.get(key)
        if fn is not None:
            return fn
        opts = cute_compile_options(device=dev)

        def _build() -> Any:
            import cutlass
            import cutlass.cute as cute

            swq_cls = _build_swq_i640_class()
            i32, i64, fp8, bf16 = cutlass.Int32, cutlass.Int64, cutlass.Float8E4M3FN, cutlass.BFloat16
            mp_s, two_i_s, mt_s, i_s, ask_s = [cute.sym_int() for _ in range(5)]
            sask_s = cute.sym_int64()
            return cute.compile(
                swq_cls(lean=False, use_evict=False, a2s_evict_last=False),
                cute.runtime.make_fake_tensor(bf16, (mp_s, two_i_s), stride=(two_i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, ask_s), stride=(1, sask_s), assumed_align=4),
                i32(640),
                i32(128),
                i64(4096),
                i32(2),
                i32(1024),
                i64(999999999),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options=opts,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options=opts,
            cuda_arch=arch,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_prep_a1_runner(
    *,
    use_prequant: bool,
    sort_mode: int,
    fullrow_h2560: bool = False,
) -> Any:
    fr = bool(fullrow_h2560 and not use_prequant)
    key: tuple[Any, ...] = (
        ("fp8_moe_prep_a1_v7_fr5_scan4x", bool(use_prequant), int(sort_mode))
        if fr
        else ("fp8_moe_prep_a1_v6_scan4x", bool(use_prequant), int(sort_mode))
    )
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
                prep_cls(
                    use_prequant=use_prequant,
                    sort_mode=sort_mode,
                    fullrow_h2560=fr,
                ),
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
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_swiglu_quant_runner(
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Any:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    if gc > 0.0 or uc > 0.0:
        key: tuple[Any, ...] = ("fp8_moe_swq_situ_v1", gc, uc)
    elif lim > 0.0:
        key = ("fp8_moe_swq_limit_v1", lim)
    else:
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

            classes = _build_cute_classes()
            has_cap = (gc > 0.0) or (uc > 0.0) or (lim > 0.0)
            i32 = cutlass.Int32
            i64 = cutlass.Int64
            fp8 = cutlass.Float8E4M3FN
            bf16 = cutlass.BFloat16
            mp_s, two_i_s, i_s, mt_s, sc_s = [cute.sym_int() for _ in range(5)]
            sa_s = cute.sym_int64()
            if has_cap:
                swq_cls = classes[6]
                return cute.compile(
                    swq_cls(gate_softcap=gc, up_softcap=uc, swiglu_limit=lim),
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
            swq_cls = classes[1]
            return cute.compile(
                swq_cls(),
                cute.runtime.make_fake_tensor(bf16, (mp_s, two_i_s), stride=(two_i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mt_s,), stride=(1,), assumed_align=4),
                cute.runtime.make_fake_tensor(fp8, (mp_s, i_s), stride=(i_s, 1), assumed_align=16),
                cute.runtime.make_fake_tensor(i32, (mp_s, sc_s), stride=(1, sa_s), assumed_align=4),
                i32(512),
                i32(256),
                i64(4096),
                i32(1),
                i32(148),  # sm-count-ok: compile-time symbolic scalar placeholder
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_swiglu_quant_fc1_runner(
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> Any:
    gc = float(gate_softcap)
    uc = float(up_softcap)
    lim = float(swiglu_limit)
    if gc > 0.0 or uc > 0.0:
        key: tuple[Any, ...] = ("fp8_moe_swq_fc1_situ_v1", gc, uc)
    elif lim > 0.0:
        key = ("fp8_moe_swq_fc1_limit_v1", lim)
    else:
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
                swq_fc1_cls(gate_softcap=gc, up_softcap=uc, swiglu_limit=lim),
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
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_combine_k8_runner() -> Any:
    key = ("fp8_moe_combine_k8_v4",)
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
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_combine_k10_runner(*, use_small_tile: bool = False) -> Any:
    if use_small_tile:
        key = ("fp8_moe_combine_k10_opt_v1",)
    else:
        key = ("fp8_moe_combine_k10_v4",)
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

            comb_cls = _build_cute_classes()[5 if use_small_tile else 4]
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
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _CUTE_RUNNERS[key] = fn
        return fn


def _get_combine_k6_runner() -> Any:
    key = ("fp8_moe_combine_k6_v1",)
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

            comb_cls = _build_cute_classes()[7]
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
                i32(5120),
                i32(128),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_cute_source_files(),
            compile_options="--enable-tvm-ffi",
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
    """Quantize (or adapt VeOmni ``FP8ExpertWeight`` / ``Glm5Fp8Weight``) ``w13`` and ``w2`` for DeepGEMM MoE."""
    return (
        extract_fp8_weight_for_deepgemm(
            w13, use_ue8m0=use_ue8m0, allow_tuple=True, weight_label="expert"
        ),
        extract_fp8_weight_for_deepgemm(
            w2, use_ue8m0=use_ue8m0, allow_tuple=True, weight_label="expert"
        ),
    )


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
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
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
        else topk_ids.to(dtype=torch.int32, memory_format=torch.contiguous_format)
    )

    align = _select_fp8_moe_alignment(
        num_route_slots,
        num_local_experts,
        expert_offset=expert_offset,
        num_total_experts=num_total_experts,
        device=dev,
    )
    max_active_experts = min(num_local_experts, num_route_slots)
    m_padded = _align_up(num_route_slots + max_active_experts * (align - 1), align)

    num_sms = _arch_sm_count(dev)
    dg_grouped_gemm, dg_get_align, dg_set_align, dg_get_pdl, dg_set_pdl = _get_deep_gemm_api()

    use_fullrow_h2560 = (not use_prequant) and hidden_dim == 2560 and top_k <= 32
    if use_fullrow_h2560:
        grid_a1 = max(1, min((num_tokens + 3) // 4, 64 * num_sms))
    elif not use_prequant:
        toks_per_warp = 1 if num_tokens < 2048 else (2 if num_tokens <= 8192 else 4)
        grid_a1 = max(1, (num_tokens + 4 * toks_per_warp - 1) // (4 * toks_per_warp))
    else:
        grid_a1 = max(1, min((num_tokens + 3) // 4, max(1, (16 * num_sms) // max(a1_s_cols, 1))))
    meta_len = 3 * num_local_experts + 1
    inv_offset = meta_len
    part_offset = meta_len
    part_len = 0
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
            inv_offset = meta_len
            part_offset = meta_len + num_route_slots
            part_len = n_tiles * num_local_experts
            ws_i32_elems = part_offset + part_len
    else:
        sort_mode = 0
        n_tiles = 1
        slots_per_tile = 512
        ws_i32_elems = 0

    # V2_S272_PACK (272B bank-conflict-free SMEM + packed SwiGLU PTX) beats DG_G1+swq on both cards.
    fused_w13_min_m = 24576 if is_sm103(dev) else 16384
    use_fused_w13 = (
        num_tokens >= fused_w13_min_m
        and not capture_state
        and use_cute_sort
        and num_sms >= 2
        and num_route_slots > 256
        and hidden_dim >= 512
        and (hidden_dim & 511) == 0
        and intermediate >= 128
        and (intermediate & 127) == 0
        and align >= 128
        and (align & 127) == 0
        and w13_fp8.is_contiguous()
        and tuple(w13_fp8.shape) == (num_local_experts, two_i, hidden_dim)
        and (w13_fp8.data_ptr() & 15) == 0
        and w13_fp8.stride(0) < (1 << 31)
        and w13_scale.dtype is torch.int32
        and w13_scale.ndim == 3
        and w13_scale.stride(1) == 1
        and (w13_scale.data_ptr() & 3) == 0
    )

    # Allocate minimal caching-allocator buffers directly (avoids ~30us Python view/slice churn)
    # and alias strictly non-overlapping lifetimes via zero-copy as_strided views:
    # - a2_fp8 aliases a1_fp8 only when unfused (fused W13 reads a1_fp8 while writing a2_fp8).
    # - gate_up is skipped when fused W13 is active; otherwise aliases out2 when 2*I <= H.
    out2 = torch.empty((m_padded, hidden_dim), dtype=torch.bfloat16, device=dev)
    if use_fused_w13:
        gate_up = None
    elif two_i <= hidden_dim:
        gate_up = out2.as_strided((m_padded, two_i), (two_i, 1))
    else:
        gate_up = torch.empty((m_padded, two_i), dtype=torch.bfloat16, device=dev)
    a1_fp8 = torch.empty((m_padded, hidden_dim), dtype=torch.float8_e4m3fn, device=dev)
    if (not use_fused_w13) and intermediate <= hidden_dim:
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
            inv_flat = ws_i32[inv_offset : inv_offset + num_route_slots]
            partial = ws_i32[part_offset : part_offset + part_len]
        prep_runner = _get_prep_a1_runner(
            use_prequant=use_prequant,
            sort_mode=sort_mode,
            fullrow_h2560=use_fullrow_h2560,
        )
    else:
        meta, inv_flat = _triton_multi_cta_sort_meta(
            ids_contig,
            num_route_slots,
            num_local_experts,
            expert_offset=expert_offset,
            align=align,
        )
        partial = meta
        prep_runner = _get_prep_a1_runner(
            use_prequant=use_prequant,
            sort_mode=0,
            fullrow_h2560=use_fullrow_h2560,
        )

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
    grid_swq_pers = max(1, min(max_swq_tiles, 16 * num_sms))
    swq_tiles_per_grp = max(1, (max_swq_tiles + 32 * num_sms - 1) // (32 * num_sms))
    grid_swq = max(1, (max_swq_tiles + 2 * swq_tiles_per_grp - 1) // (2 * swq_tiles_per_grp))
    swq_runner = (
        _get_swiglu_quant_fc1_runner(
            gate_softcap=gate_softcap, up_softcap=up_softcap, swiglu_limit=swiglu_limit
        )
        if capture_state
        else _get_swiglu_quant_runner(
            gate_softcap=gate_softcap, up_softcap=up_softcap, swiglu_limit=swiglu_limit
        )
    )
    ensure_zero_padding = align <= 16

    prev_align = dg_get_align()
    prev_pdl = dg_get_pdl()
    if prev_align != align:
        dg_set_align(align)
    if not prev_pdl:
        dg_set_pdl(True)
    try:
        if use_fused_w13:
            if not is_sm103(dev):
                _get_fused_w13_dualb_runner(dev)(
                    a1_fp8,
                    a1_scale,
                    w13_fp8.permute(1, 2, 0),
                    w13_scale,
                    a2_fp8,
                    a2_scale,
                    meta,
                    num_local_experts,
                    intermediate,
                    hidden_dim,
                    m_padded,
                    align,
                    int(a1_scale.stride(1)),
                    int(w13_scale.stride(0)),
                    int(w13_scale.stride(2)),
                    int(a2_scale.stride(1)),
                    max(1, num_sms // 2),
                )
            else:
                _get_fused_w13_3s_runner(dev)(
                    a1_fp8,
                    a1_scale,
                    w13_fp8.permute(1, 2, 0),
                    w13_scale,
                    a2_fp8,
                    a2_scale,
                    meta,
                    num_local_experts,
                    intermediate,
                    hidden_dim,
                    m_padded,
                    align,
                    int(a1_scale.stride(1)),
                    int(w13_scale.stride(0)),
                    int(w13_scale.stride(2)),
                    max(1, num_sms // 2),
                )
        else:
            # 2. GEMM1: [m_padded, H] x [E, 2I, H]^T -> [m_padded, 2I] BF16.
            assert gate_up is not None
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
            # 3. Zero-SMEM quarter-warp SwiGLU + packed UE8M0 quant (+ optional compact fc1).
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
                    grid_swq_pers,
                )
                del gate_up
            elif (
                gate_softcap == 0.0
                and up_softcap == 0.0
                and swiglu_limit == 0.0
                and intermediate == 640
                and num_route_slots >= 4096
                and (a2_fp8.data_ptr() & 15) == 0
                and (gate_up.data_ptr() & 15) == 0
            ):
                _get_swiglu_quant_i640_runner(dev)(
                    gate_up,
                    meta,
                    a2_fp8,
                    a2_scale,
                    intermediate,
                    num_local_experts,
                    m_padded,
                    swq_tiles_per_grp,
                    grid_swq,
                    999999999,
                )
            elif gate_softcap > 0.0 or up_softcap > 0.0 or swiglu_limit > 0.0:
                swq_runner(
                    gate_up,
                    meta,
                    a2_fp8,
                    a2_scale,
                    intermediate,
                    num_local_experts,
                    m_padded,
                    grid_swq_pers,
                )
            else:
                swq_runner(
                    gate_up,
                    meta,
                    a2_fp8,
                    a2_scale,
                    intermediate,
                    num_local_experts,
                    m_padded,
                    swq_tiles_per_grp,
                    grid_swq,
                )
        # 4. GEMM2: [m_padded, I] x [E, H, I]^T -> [m_padded, H] BF16.
        # Lowering fused_w2_min_m to 512 beats DeepGEMM W2 across M=512..2048 on both B200 (-6.2%) and GB300 (-4.4%).
        fused_w2_min_m = 512
        use_fused_w2_tma = (
            num_tokens >= fused_w2_min_m
            and use_cute_sort
            and num_sms >= 2
            and hidden_dim >= 512
            and (hidden_dim & 127) == 0
            and intermediate >= 128
            and (intermediate & 127) == 0
            and align >= 128
            and (align & 127) == 0
            and w2_fp8.is_contiguous()
            and tuple(w2_fp8.shape) == (num_local_experts, hidden_dim, intermediate)
            and (w2_fp8.data_ptr() & 15) == 0
            and w2_fp8.stride(0) < (1 << 31)
            and w2_scale.dtype is torch.int32
            and w2_scale.ndim == 3
            and w2_scale.stride(1) == 1
            and (w2_scale.data_ptr() & 3) == 0
            and a2_fp8.is_contiguous()
            and (a2_fp8.data_ptr() & 15) == 0
            and a2_scale.stride(0) == 1
            and (a2_scale.data_ptr() & 3) == 0
        )
        if use_fused_w2_tma:
            w2_n256_ok = (hidden_dim & 255) == 0
            _get_fused_w2_tma_runner(
                dev,
                fast_i640_n256=(intermediate == 640 and w2_n256_ok),
                fast_n256=(intermediate != 640 and w2_n256_ok),
            )(
                a2_fp8,
                a2_scale,
                w2_fp8.permute(1, 2, 0),
                w2_scale,
                out2,
                meta,
                num_local_experts,
                hidden_dim,
                intermediate,
                m_padded,
                int(a2_scale.stride(1)),
                int(w2_scale.stride(0)),
                int(w2_scale.stride(2)),
                max(1, num_sms // 2),
            )
        else:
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
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, list[Any]]:
    """Shared SM100 FP8 W8A8 SwiGLU/SiTU MoE forward engine (inference or backward-state capture)."""
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    if act_id not in (W13_ACTIVATION_SWIGLU, W13_ACTIVATION_SITU):
        raise ValueError(f"{caller_name} supports SwiGLU/SiTU activations, got {activation!r}")
    lim = _validate_swiglu_limit(
        swiglu_limit, gate_softcap=gate_cap, up_softcap=up_cap, caller_name=caller_name
    )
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

    leaves = _validate_fp8_ep_tree_combine_args(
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
        supported_top_k=(6, 8, 10),
        allow_expert_offset=(top_k in (6, 8)),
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
        else topk_weights.to(dtype=torch.float32, memory_format=torch.contiguous_format)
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
                gate_softcap=gate_cap,
                up_softcap=up_cap,
                swiglu_limit=lim,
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
                    gate_softcap=gate_cap,
                    up_softcap=up_cap,
                    swiglu_limit=lim,
                )
            )

        # 5. Deterministic 0-ULP slot combine (128-bit CuTe TVM-FFI + PDL for K in {6, 8, 10} w/o EP tree).
        if (top_k == 6 or top_k == 8 or top_k == 10) and leaves == 0 and shared_leaves is None:
            out_buf = (
                out
                if out is not None
                else torch.empty((num_tokens, hidden_dim), dtype=torch.bfloat16, device=dev)
            )
            if top_k == 10:
                # Gate 512-col CombineK10Opt to 512 <= M <= 8192 (M=32K baseline already hits 86.2% DRAM peak).
                use_small_tile = 512 <= num_tokens <= 8192
                comb_runner = _get_combine_k10_runner(use_small_tile=use_small_tile)
                if use_small_tile:
                    h_tiles = (hidden_dim + 511) // 512
                    grid_comb = min(num_tokens, max(1, (24 * num_sms) // max(h_tiles, 1)))
                else:
                    h_tiles = (hidden_dim + 1279) // 1280
                    comb_mult = 24
                    grid_comb = min(num_tokens, max(1, (comb_mult * num_sms) // max(h_tiles, 1)))
            elif top_k == 6:
                comb_runner = _get_combine_k6_runner()
                grid_comb = min(num_tokens, 8 * num_sms)
            else:
                comb_runner = _get_combine_k8_runner()
                h_tiles = (hidden_dim + 511) // 512
                grid_comb = min(num_tokens, max(1, (24 * num_sms) // max(h_tiles, 1)))
            comb_runner(
                out2,
                inv_flat,
                weights_f32.view(-1),
                out_buf,
                num_tokens,
                hidden_dim,
                grid_comb,
            )
        elif top_k == 6:
            out_buf = sm100_fp8_combine_k6_ep_tree(
                out2,
                inv_flat,
                ids_contig,
                weights_f32,
                out=out,
                num_experts=num_local_experts,
                ep_tree_leaves=leaves,
                shared_leaves=shared_leaves,
                expert_offset=expert_offset,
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
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Compute per-slot uncombined BF16 FP8 W8A8 expert outputs ``[M, top_k, H]`` on SM100."""
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    if act_id not in (W13_ACTIVATION_SWIGLU, W13_ACTIVATION_SITU):
        raise ValueError(
            f"sm100_fp8_swiglu_moe_forward_routed supports SwiGLU/SiTU activations, got {activation!r}"
        )
    lim = _validate_swiglu_limit(
        swiglu_limit,
        gate_softcap=gate_cap,
        up_softcap=up_cap,
        caller_name="sm100_fp8_swiglu_moe_forward_routed",
    )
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
                gate_softcap=gate_cap,
                up_softcap=up_cap,
                swiglu_limit=lim,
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
            gate_softcap=gate_cap,
            up_softcap=up_cap,
            swiglu_limit=lim,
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
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Run batch-invariant SM100 FP8 W8A8 SwiGLU/SiTU MoE forward via fused CuTe / DeepGEMM."""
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
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        swiglu_limit=swiglu_limit,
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
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, list[Any]]:
    """Run batch-invariant SM100 FP8 W8A8 SwiGLU/SiTU MoE forward and capture compact backward state.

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
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        swiglu_limit=swiglu_limit,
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
        ep_tree_leaves: int,
        gate_softcap: float,
        up_softcap: float,
        fp8_backward: bool,
        num_total_experts: int | None,
        swiglu_limit: float = 0.0,
    ) -> torch.Tensor:
        w13_is_carrier = _is_fp8_weight_carrier(w13) or (isinstance(w13, tuple) and len(w13) == 2)
        w2_is_carrier = _is_fp8_weight_carrier(w2) or (isinstance(w2, tuple) and len(w2) == 2)
        w13_is_dense = isinstance(w13, torch.Tensor) and not w13_is_carrier
        w2_is_dense = isinstance(w2, torch.Tensor) and not w2_is_carrier

        if w13_is_dense and w2_is_dense:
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
                w13 if (w13_is_dense and w13.dtype is torch.bfloat16)
                else (w13.to(torch.bfloat16) if w13_is_dense else None)
            )
            w2_b = (
                w2 if (w2_is_dense and w2.dtype is torch.bfloat16)
                else (w2.to(torch.bfloat16) if w2_is_dense else None)
            )
            w13_dtype = w13.dtype if w13_is_dense else torch.bfloat16
            w2_dtype = w2.dtype if w2_is_dense else torch.bfloat16

        # For FP8 weight carriers (including torch.Tensor subclasses such as VeOmni FP8ExpertWeight
        # and Glm5Fp8Weight), save plain detached underlying tensors in save_for_backward instead of
        # retaining the carrier object on ctx. For dense BF16/FP32 weights, NEVER retain newly
        # quantized copies across forward->backward (save only w13_b / w2_b).
        def _carrier_save_tensors(
            w_raw: Any, w_q: torch.Tensor, w_s: torch.Tensor, is_carrier: bool
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if not is_carrier:
                return None, None
            if fp8_backward:
                return w_q.detach(), w_s.detach()
            if _is_fp8_weight_carrier(w_raw):
                s_fp32 = getattr(w_raw, "scale", None)
                if s_fp32 is None:
                    s_fp32 = getattr(w_raw, "scale_fp32", None)
                return w_raw.qdata.detach(), (s_fp32.detach() if s_fp32 is not None else w_s.detach())
            return w_raw[0].detach(), w_raw[1].detach()

        w13_q_save, w13_s_save = _carrier_save_tensors(w13, w13_fp8, w13_scale, w13_is_carrier)
        w2_q_save, w2_s_save = _carrier_save_tensors(w2, w2_fp8, w2_scale, w2_is_carrier)

        hidden_dim = int(hidden.shape[1])
        intermediate = int(w13_fp8.shape[1]) // 2
        top_k = int(topk_ids.shape[1])
        lim = _validate_swiglu_limit(
            swiglu_limit,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            caller_name="sm100_fp8_swiglu_moe_autograd",
        )
        if lim > 0.0 and not fp8_backward:
            raise ValueError(
                "sm100_fp8_swiglu_moe_autograd with swiglu_limit > 0 requires fp8_backward=True"
            )
        can_use_state = (
            hidden_dim >= 512
            and intermediate >= 256
            and (hidden_dim & 7) == 0
            and (intermediate & 7) == 0
            and (top_k in (1, 2, 4, 6, 8, 10) if fp8_backward else top_k in (1, 2, 4, 8, 10))
        )
        ctx.expert_offset = expert_offset
        ctx.use_ue8m0 = bool(use_ue8m0)
        ctx.fp8_backward = bool(fp8_backward)
        ctx.hidden_dtype = hidden.dtype
        ctx.w13_dtype = w13_dtype
        ctx.w2_dtype = w2_dtype
        ctx.weights_dtype = topk_weights.dtype
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)
        ctx.swiglu_limit = lim
        ctx.use_situ = (ctx.gate_softcap > 0.0) or (ctx.up_softcap > 0.0)
        act_arg = W13_ACTIVATION_SITU if ctx.use_situ else W13_ACTIVATION_SWIGLU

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
                ep_tree_leaves=ep_tree_leaves,
                num_total_experts=num_total_experts,
                activation=act_arg,
                gate_softcap=ctx.gate_softcap if ctx.use_situ else None,
                up_softcap=ctx.up_softcap if ctx.use_situ else None,
                swiglu_limit=lim,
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
                w13_q_save,
                w13_s_save,
                w2_q_save,
                w2_s_save,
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
            ep_tree_leaves=ep_tree_leaves,
            num_total_experts=num_total_experts,
            activation=act_arg,
            gate_softcap=ctx.gate_softcap if ctx.use_situ else None,
            up_softcap=ctx.up_softcap if ctx.use_situ else None,
            swiglu_limit=lim,
        )
        ctx.use_state = False
        ctx.save_for_backward(
            hidden,
            w13_b,
            w2_b,
            topk_weights,
            topk_ids,
            w13_q_save,
            w13_s_save,
            w2_q_save,
            w2_s_save,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        if not any(needs):
            return None, None, None, None, None, None, None, None, None, None, None, None, None

        # Bind CUDA primary context on PyTorch's autograd worker thread before
        # QuACK / CUTLASS Driver API queries (e.g., HardwareInfo).
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)

        grad_bf16 = (
            grad_output
            if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
            else grad_output.to(torch.bfloat16).contiguous()
        )
        bwd_act_kw = (
            {
                "act": "situ",
                "gate_softcap": ctx.gate_softcap,
                "up_softcap": ctx.up_softcap,
            }
            if ctx.use_situ
            else {}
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
                w13_q_save,
                w13_s_save,
                w2_q_save,
                w2_s_save,
            ) = ctx.saved_tensors
            droute_dtype = (
                ctx.weights_dtype
                if ctx.weights_dtype in (torch.bfloat16, torch.float32)
                else torch.float32
            )
            if ctx.fp8_backward:
                w13_arg: Any = (w13_q_save, w13_s_save) if w13_q_save is not None else w13_b
                w2_arg: Any = (w2_q_save, w2_s_save) if w2_q_save is not None else w2_b
                routed_state = [
                    hidden_bf16,
                    w13_arg,
                    w2_arg,
                    weights_f32,
                    fc1_compact,
                    cu,
                    rows,
                    rows,
                    inverse_compact,
                    sorted_scores,
                    ctx.expert_offset,
                ]
                dw13_dt = torch.float32 if ctx.w13_dtype == torch.float32 else torch.bfloat16
                dw2_dt = torch.float32 if ctx.w2_dtype == torch.float32 else torch.bfloat16
                grad_hidden, grad_w13, grad_w2, grad_weights = sm100_fp8_swiglu_moe_backward_from_state(
                    routed_state,
                    grad_bf16,
                    needs=needs,
                    dw13_dtype=dw13_dt,
                    dw2_dtype=dw2_dt,
                    droute_dtype=droute_dtype,
                    release_state=True,
                    use_ue8m0=ctx.use_ue8m0,
                    gate_softcap=ctx.gate_softcap,
                    up_softcap=ctx.up_softcap,
                    swiglu_limit=ctx.swiglu_limit,
                )
            else:
                if w13_b is None and w13_q_save is not None:
                    w13_b = _dequant_fp8_weight_blocks(w13_q_save, w13_s_save, dtype=torch.bfloat16)
                if w2_b is None and w2_q_save is not None:
                    w2_b = _dequant_fp8_weight_blocks(w2_q_save, w2_s_save, dtype=torch.bfloat16)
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
                dw_dtype = (
                    torch.float32
                    if (
                        (needs[1] and ctx.w13_dtype == torch.float32)
                        or (needs[2] and ctx.w2_dtype == torch.float32)
                    )
                    else torch.bfloat16
                )
                grad_hidden, grad_w13, grad_w2, grad_weights = sm100_swiglu_moe_backward_from_state(
                    routed_state,
                    grad_bf16,
                    needs=needs,
                    dw_dtype=dw_dtype,
                    droute_dtype=droute_dtype,
                    release_state=True,
                    **bwd_act_kw,
                )
        else:
            (
                hidden,
                w13_b,
                w2_b,
                topk_weights,
                topk_ids,
                w13_q_save,
                w13_s_save,
                w2_q_save,
                w2_s_save,
            ) = ctx.saved_tensors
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
            if ctx.fp8_backward:
                w13_arg = (w13_q_save, w13_s_save) if w13_q_save is not None else w13_b
                w2_arg = (w2_q_save, w2_s_save) if w2_q_save is not None else w2_b
                dw13_dt = torch.float32 if ctx.w13_dtype == torch.float32 else torch.bfloat16
                dw2_dt = torch.float32 if ctx.w2_dtype == torch.float32 else torch.bfloat16
                grad_hidden, grad_w13, grad_w2, grad_weights = sm100_fp8_swiglu_moe_backward(
                    hidden_bf16,
                    w13_arg,
                    w2_arg,
                    weights_f32,
                    grad_bf16,
                    topk_ids,
                    needs=needs,
                    dw13_dtype=dw13_dt,
                    dw2_dtype=dw2_dt,
                    expert_offset=ctx.expert_offset,
                    use_ue8m0=ctx.use_ue8m0,
                    gate_softcap=ctx.gate_softcap,
                    up_softcap=ctx.up_softcap,
                    swiglu_limit=ctx.swiglu_limit,
                )
            else:
                if w13_b is None and w13_q_save is not None:
                    w13_b = _dequant_fp8_weight_blocks(w13_q_save, w13_s_save, dtype=torch.bfloat16)
                if w2_b is None and w2_q_save is not None:
                    w2_b = _dequant_fp8_weight_blocks(w2_q_save, w2_s_save, dtype=torch.bfloat16)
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
                    **bwd_act_kw,
                )

        if grad_hidden is not None and grad_hidden.dtype is not ctx.hidden_dtype:
            grad_hidden = grad_hidden.to(ctx.hidden_dtype)
        if grad_w13 is not None and grad_w13.dtype is not ctx.w13_dtype:
            grad_w13 = grad_w13.to(ctx.w13_dtype)
        if grad_w2 is not None and grad_w2.dtype is not ctx.w2_dtype:
            grad_w2 = grad_w2.to(ctx.w2_dtype)
        if grad_weights is not None and grad_weights.dtype is not ctx.weights_dtype:
            grad_weights = grad_weights.to(ctx.weights_dtype)
        return grad_hidden, grad_w13, grad_w2, grad_weights, None, None, None, None, None, None, None, None, None


def sm100_fp8_swiglu_moe_autograd(
    hidden: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    num_total_experts: int | None = None,
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    fp8_backward: bool = False,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Apply SM100 FP8 W8A8 SwiGLU/SiTU MoE forward with BF16 STE (default) or SM100 FP8 backward."""
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    if act_id not in (W13_ACTIVATION_SWIGLU, W13_ACTIVATION_SITU):
        raise ValueError(
            f"sm100_fp8_swiglu_moe_autograd supports SwiGLU/SiTU activations, got {activation!r}"
        )
    lim = _validate_swiglu_limit(
        swiglu_limit,
        gate_softcap=gate_cap,
        up_softcap=up_cap,
        caller_name="sm100_fp8_swiglu_moe_autograd",
    )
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
            ep_tree_leaves,
            gate_cap,
            up_cap,
            fp8_backward,
            num_total_experts,
            lim,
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
        ep_tree_leaves=ep_tree_leaves,
        num_total_experts=num_total_experts,
        activation=act_id,
        gate_softcap=gate_cap if act_id == W13_ACTIVATION_SITU else None,
        up_softcap=up_cap if act_id == W13_ACTIVATION_SITU else None,
        swiglu_limit=lim,
    )


__all__ = [
    "build_situ_bf16_scalar",
    "build_situ_bf16_x8",
    "build_swiglu_limit_bf16_scalar",
    "build_swiglu_limit_bf16_x8",
    "fp8_moe_prepare_expert_weights",
    "sm100_fp8_combine_k6_ep_tree",
    "sm100_fp8_swiglu_moe_autograd",
    "sm100_fp8_swiglu_moe_forward",
    "sm100_fp8_swiglu_moe_forward_routed",
    "sm100_fp8_swiglu_moe_forward_with_state",
]
