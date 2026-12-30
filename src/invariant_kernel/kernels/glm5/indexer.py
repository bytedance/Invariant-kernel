# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP BF16/FP32 DSA Lightning Indexer kernels for GLM-5 / GLM-5.3 on SM100.

Implements bitwise-identical (``P == D == F``, ``diff_bits == 0``) Lightning Indexer
scoring, deterministic Top-K selection, and paged K-cache writes across:

* Contiguous / packed varlen prefill & training forward
  (:func:`glm5_indexer_scores_and_topk_contiguous`);
* Paged KV decode & chunked paged prefill
  (:func:`glm5_indexer_topk_paged`, :func:`glm5_indexer_scores_paged`);
* Paged BF16 K-cache writes (:func:`glm5_indexer_write_k_cache`).

Fixed 0-ULP arithmetic contract (identical for every visible ``(i, j)`` with
``0 <= j < min(q_pos[i] + 1, doc_kv_len)`` regardless of batch size, neighbor
requests, chunk splits, page layout, or KV length):

1. ``dot[i, h, j] = sum_{d=0..D-1} q[i, h, d] * k[j, d]`` in FP32 using fixed
   ``K = 16`` sequential Tensor Core accumulation (SM100 ``tcgen05.mma`` with
   ``CtaGroup.ONE``, bit-identical across ``BN = 32 / 128 / 256`` and Triton
   ``tl.dot`` fallback).
2. ``a[i, h, j] = max(0.0, dot[i, h, j] * sm_scale)`` in FP32
   (``mul.rn.f32`` followed by ``max.f32``).
3. ``score[i, j] = sum_{h=0..H-1} weights_fp32[i, h] * a[i, h, j]`` accumulated
   in strict ascending head order ``h = 0, 1, ..., H - 1`` in FP32
   (``fma.rn.f32``).
4. Deterministic Top-K: tie-break ``(score descending, key index j ascending)``
   with ``-0.0`` canonicalized to ``+0.0``; emit canonical **ascending** ``int32``
   in-doc key indices followed by ``-1`` sentinels for unselectable/future slots.
   Rows with ``n_vis <= top_k`` directly emit ``[0..n_vis-1, -1, ...]``.

Memory & CUDA Graph guarantees:

* When ``return_scores=False``, scoring and 11-11-10 bit Radix-Select run in
  L2-resident query slabs bounded to ``<= 232 MiB`` workspace so ``T_kv >= 32768``
  (up to ``1M``) fits cleanly without ``O(L^2)`` materialization.
* Zero host synchronizations (``.item()`` / ``.cpu()``) on all ``return_scores=False``
  and paged decode paths; 100% CUDA Graph capture and changed-input replay safe.
* All dynamic row/token/slot offsets are cast to ``int64`` before stride
  multiplication.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.degradation import record_degradation
from ._common import make_compiled_cache, triton_upper_bound_cu_seqlens

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint32
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    from ..common import cute_ptx_math as _ptx_math
    from ..common import cute_ptx_mem as _ptx_mem
    from ..common.cute_ptx_math import (
        _add_rn,
        _bitcast_f32_to_i32,
        _fma_rn,
        _max_f32,
        _mul_rn,
        _shfl_up_s32,
    )
    from ..common.cute_ptx_mem import (
        ld_global_v4_f32,
        ld_shared_v4_u32,
        st_global_cs_v4_u32,
        st_global_v4_u32,
    )
    from . import _l2_ptx as _l2_ptx_mod
    from ._l2_ptx import (
        f32_to_ordered_u32_canon as _f32_to_ordered_u32_canon,
        f32_to_ordered_u32_poszero as _f32_to_ordered_u32_poszero,
        ld_global_cs_v4_f32,
    )

    _HAS_SM100_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
        Path(_ptx_mem.__file__).resolve(),
        Path(_l2_ptx_mod.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)


GLM5_INDEXER_HEADS: int = 32
GLM5_INDEXER_HEAD_DIM: int = 128
GLM5_INDEXER_DEFAULT_TOPK: int = 2048
# Lossless uint16 storage for in-doc top-k indices when max_doc_len < 65535:
# valid in-doc indices occupy [0..65533] (< 65535) and -1 maps uniquely to 0xFFFF.
# Sequences with max_doc_len >= 65535 stay in int32 with zero collision risk.
GLM5_INDEXER_UINT16_SENTINEL: int = 0xFFFF
GLM5_INDEXER_UINT16_MAX_SEQ_LEN: int = 65535
# 208 MiB FP32 transient slab cap: fills a full 148-SM BQ=8 wave (1,184 rows, num_k_splits=1)
# at 32K context while keeping 32K+1 peak memory delta < 470 MiB (< 512 MiB contract) and
# cutting 65536-token packed launches by ~4x-5x.
_SCORE_SLAB_MAX_ELEMS: int = 58 * 1024 * 1024
_EVICT_FIRST: int = 0x12F0000000000000
_EVICT_LAST: int = 0x14F0000000000000
_CUTE_COMPILE_OPTS: str = "--opt-level 3 --enable-tvm-ffi"

_CACHE_LOCK, _COMPILED_CACHE = make_compiled_cache()


# ---------------------------------------------------------------------------
# Triton metadata-prep & paged K-cache writer kernels (zero host sync, int64)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["total_tokens", "block_size", "num_blocks"])
def _glm5_write_k_cache_kernel(
    k_ptr,
    k_cache_ptr,
    slot_mapping_ptr,
    total_tokens,
    block_size,
    stride_k_t,
    stride_k_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    D_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    num_blocks=-1,
) -> None:
    """Write BF16 indexer keys [T, D] into paged k_cache [num_blocks, block_size, D]."""
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D_IDX
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    max_slots = tl.where(
        num_blocks >= 0,
        (num_blocks + tl.zeros((), dtype=tl.int64)) * bs_i64,
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_kd = stride_k_d + tl.zeros((), dtype=tl.int64)
    s_cb = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_ct = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_cd = stride_c_d + tl.zeros((), dtype=tl.int64)
    if BLOCK_R == 1:
        row = tl.program_id(0).to(tl.int64)
        if row >= total_tokens:
            return
        slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if slot < 0:
            return
        tl.device_assert(
            (slot >= 0) & (slot < max_slots),
            "glm5_write_k_cache: slot_mapping exceeds cache capacity",
        )
        if slot >= max_slots:
            return
        blk_idx = slot // bs_i64
        blk_off = slot - blk_idx * bs_i64
        vals = tl.load(k_ptr + row * s_kt + d_offs * s_kd, mask=d_mask, other=0.0)
        tl.store(
            k_cache_ptr + blk_idx * s_cb + blk_off * s_ct + d_offs * s_cd,
            vals,
            mask=d_mask,
        )
    else:
        rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
        r_mask = rows < tot_i64
        slots = tl.load(slot_mapping_ptr + rows, mask=r_mask, other=-1).to(tl.int64)
        in_cap = (slots >= 0) & (slots < max_slots)
        tl.device_assert(
            in_cap | (slots < 0),
            "glm5_write_k_cache: slot_mapping exceeds cache capacity",
            mask=r_mask,
        )
        valid = r_mask & in_cap
        blk_idx = tl.where(valid, slots // bs_i64, 0)
        blk_off = tl.where(valid, slots - blk_idx * bs_i64, 0)
        mask2d = valid[:, None] & d_mask[None, :]
        vals = tl.load(
            k_ptr + rows[:, None] * s_kt + d_offs[None, :] * s_kd,
            mask=mask2d,
            other=0.0,
        )
        tl.store(
            k_cache_ptr + blk_idx[:, None] * s_cb + blk_off[:, None] * s_ct + d_offs[None, :] * s_cd,
            vals,
            mask=mask2d,
        )


@triton.jit(do_not_specialize=["t_q", "t_kv"])
def _prepare_single_doc_meta_kernel(
    q_pos_ptr,
    doc_k_start_out,
    n_vis_out,
    t_q,
    t_kv,
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Build per-query (doc_k_start, n_vis) metadata for single-doc contiguous input."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q
    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    else:
        qp = (t_kv - t_q) + offs
    nv = tl.minimum(tl.maximum(qp + 1, 0), t_kv)
    tl.store(doc_k_start_out + offs, tl.zeros((BLOCK_N,), dtype=tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "num_docs"])
def _prepare_varlen_meta_kernel(
    cu_q_ptr,
    cu_k_ptr,
    q_pos_ptr,
    doc_k_start_out,
    n_vis_out,
    t_q,
    num_docs,
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Binary-search cu_seqlens_q on GPU (zero host sync) to populate (doc_k_start, n_vis)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q
    row_i32 = offs.to(tl.int32)

    # Upper-bound binary search on cu_q[1 .. num_docs] -> smallest doc_id with cu_q[doc_id + 1] > row
    lo = triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, num_docs, mask, BLOCK_N)

    doc_id = lo.to(tl.int64)
    q_s = tl.load(cu_q_ptr + doc_id, mask=mask, other=0).to(tl.int64)
    q_e = tl.load(cu_q_ptr + doc_id + 1, mask=mask, other=0).to(tl.int64)
    k_s = tl.load(cu_k_ptr + doc_id, mask=mask, other=0).to(tl.int64)
    k_e = tl.load(cu_k_ptr + doc_id + 1, mask=mask, other=0).to(tl.int64)
    q_len = tl.maximum(q_e - q_s, 0)
    k_len = tl.maximum(k_e - k_s, 0)
    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    else:
        qp = (k_len - q_len) + (offs - q_s)
    nv = tl.minimum(tl.maximum(qp + 1, 0), k_len)
    tl.store(doc_k_start_out + offs, k_s.to(tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "batch_size", "max_kv"])
def _prepare_paged_meta_kernel(
    seq_lens_ptr,
    q_pos_ptr,
    req_ids_in_ptr,
    cu_q_ptr,
    req_id_out,
    n_vis_out,
    t_q,
    batch_size,
    max_kv,
    MODE: tl.constexpr,  # 0: T_q==B, 1: B==1, 2: explicit req_indices, 3: cu_seqlens_q
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Build per-query (req_id, n_vis) metadata for paged decode/prefill with zero host sync."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q

    if MODE == 0:
        req = offs.to(tl.int32)
        q_local = tl.zeros((BLOCK_N,), dtype=tl.int64)
        q_len = tl.full((BLOCK_N,), 1, dtype=tl.int64)
    elif MODE == 1:
        req = tl.zeros((BLOCK_N,), dtype=tl.int32)
        q_local = offs
        q_len = tl.full((BLOCK_N,), t_q, dtype=tl.int64)
    elif MODE == 2:
        req = tl.load(req_ids_in_ptr + offs, mask=mask, other=0).to(tl.int32)
        q_local = tl.zeros((BLOCK_N,), dtype=tl.int64)
        q_len = tl.full((BLOCK_N,), 1, dtype=tl.int64)
    else:
        row_i32 = offs.to(tl.int32)
        req = triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, batch_size, mask, BLOCK_N)
        q_s = tl.load(cu_q_ptr + req.to(tl.int64), mask=mask, other=0).to(tl.int64)
        q_e = tl.load(cu_q_ptr + req.to(tl.int64) + 1, mask=mask, other=0).to(tl.int64)
        q_local = offs - q_s
        q_len = tl.maximum(q_e - q_s, 1)

    safe_req = tl.minimum(tl.maximum(req.to(tl.int64), 0), batch_size - 1)
    valid_req = mask & (req >= 0) & (req < batch_size)
    slen = tl.load(seq_lens_ptr + safe_req, mask=valid_req, other=0).to(tl.int64)
    slen = tl.minimum(tl.maximum(slen, 0), max_kv)

    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    else:
        qp = (slen - q_len) + q_local

    nv = tl.where(valid_req, tl.minimum(tl.maximum(qp + 1, 0), slen), 0)
    tl.store(req_id_out + offs, safe_req.to(tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["m_slab", "q_start", "top_k", "max_n_vis"])
def _fill_short_topk_kernel(
    n_vis_ptr,
    out_ptr,
    q_start,
    m_slab,
    top_k,
    max_n_vis,
    stride_out_row,
    CAUSAL_DIRECT: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Fast direct emitter [0..n_vis-1, -1, ...] when all rows in slab have n_vis <= top_k."""
    row_local = tl.program_id(0).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    if CAUSAL_DIRECT:
        nv = (row_global + 1).to(tl.int32)
    else:
        nv = tl.load(n_vis_ptr + row_global).to(tl.int32)
    nv = tl.maximum(nv, 0)
    if max_n_vis > 0:
        nv = tl.minimum(nv, max_n_vis)
    s_out = stride_out_row + tl.zeros((), dtype=tl.int64)
    base_ptr = out_ptr + row_global * s_out
    offs = tl.arange(0, BLOCK_K)
    for col0 in range(0, top_k, BLOCK_K):
        cols = col0 + offs
        in_k = cols < top_k
        vals = tl.where(cols < nv, cols, -1).to(tl.int32)
        tl.store(base_ptr + cols.to(tl.int64), vals, mask=in_k)


@triton.jit(do_not_specialize=["numel"])
def _pack_topk_int32_to_uint16_kernel(
    src_ptr,
    dst_ptr,
    numel,
    BLOCK: tl.constexpr,
) -> None:
    """Pack contiguous int32 in-doc top-k indices (-1 -> 0xFFFF) into uint16."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = numel + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    vals = tl.load(src_ptr + offs, mask=mask, other=-1)
    packed = tl.where(vals < 0, 65535, vals).to(tl.uint16)
    tl.store(dst_ptr + offs, packed, mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _unpack_topk_uint16_to_int32_kernel(
    src_ptr,
    dst_ptr,
    numel,
    BLOCK: tl.constexpr,
) -> None:
    """Unpack contiguous uint16 in-doc top-k indices (0xFFFF -> -1) into int32."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = numel + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    vals = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.int32)
    unpacked = tl.where(vals == 65535, -1, vals).to(tl.int32)
    tl.store(dst_ptr + offs, unpacked, mask=mask)


# ---------------------------------------------------------------------------
# General 0-ULP Triton score fallback (non-SM100, non-(32,128), or strided cache)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["q_start", "m_slab", "t_kv", "top_k", "skip_short", "sm_scale"])
def _glm5_score_contig_triton_kernel(
    k_ptr,
    q_ptr,
    w_ptr,
    doc_k_start_ptr,
    n_vis_ptr,
    scores_ptr,
    q_start,
    m_slab,
    t_kv,
    top_k,
    skip_short,
    sm_scale,
    stride_k_t,
    stride_k_d,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_w_t,
    stride_w_h,
    stride_s_t,
    H_IDX: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """0-ULP contiguous score fallback using fixed K=16 dot and explicit ascending head loop."""
    row_local = tl.program_id(0).to(tl.int64)
    kt = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    if nv <= 0 or (skip_short != 0 and nv <= top_k):
        return
    j_base = kt * BLOCK_K
    if j_base >= nv:
        return

    dk = tl.load(doc_k_start_ptr + row_global).to(tl.int64)
    j_offs = j_base + tl.arange(0, BLOCK_K).to(tl.int64)
    j_mask = j_offs < nv
    k_idx = dk + j_offs
    k_in_bounds = (k_idx >= 0) & (k_idx < t_kv)
    tl.device_assert(
        k_in_bounds,
        "glm5_score_contig: key index out of bounds",
        mask=j_mask,
    )
    k_valid = j_mask & k_in_bounds
    max_k_idx = tl.maximum(t_kv + tl.zeros((), dtype=tl.int64) - 1, 0)
    safe_k_idx = tl.minimum(tl.maximum(k_idx, 0), max_k_idx)
    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)

    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_kd = stride_k_d + tl.zeros((), dtype=tl.int64)
    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_qd = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_wh = stride_w_h + tl.zeros((), dtype=tl.int64)
    s_st = stride_s_t + tl.zeros((), dtype=tl.int64)

    k_tile = tl.load(
        k_ptr + safe_k_idx[:, None] * s_kt + d_offs[None, :] * s_kd,
        mask=k_valid[:, None] & (d_offs[None, :] < D_IDX),
        other=0.0,
    )
    q_tile = tl.load(
        q_ptr + row_global * s_qt + h_offs[None, :] * s_qh + d_offs[:, None] * s_qd,
        mask=(h_offs[None, :] < H_IDX) & (d_offs[:, None] < D_IDX),
        other=0.0,
    )
    dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)  # [BLOCK_K, H_PAD]
    act = tl.maximum(dots * sm_scale, 0.0)

    # Strict ascending head-order FMA reduction h = 0..H_IDX-1 (independent of num_warps)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    h_iota = tl.arange(0, H_PAD)
    for h in tl.static_range(H_IDX):
        wh = tl.load(w_ptr + row_global * s_wt + h * s_wh)
        col_h = tl.sum(tl.where(h_iota[None, :] == h, act, 0.0), axis=1)
        acc = tl.math.fma(wh, col_h, acc)

    tl.store(scores_ptr + row_local * s_st + j_offs, acc, mask=j_mask)


@triton.jit(
    do_not_specialize=[
        "q_start",
        "m_slab",
        "block_size",
        "top_k",
        "skip_short",
        "sm_scale",
        "num_reqs",
        "table_width",
        "num_blocks",
    ]
)
def _glm5_score_paged_triton_kernel(
    k_cache_ptr,
    q_ptr,
    w_ptr,
    block_table_ptr,
    req_id_ptr,
    n_vis_ptr,
    scores_ptr,
    q_start,
    m_slab,
    block_size,
    top_k,
    skip_short,
    sm_scale,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_w_t,
    stride_w_h,
    stride_bt_b,
    stride_bt_k,
    stride_s_t,
    H_IDX: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_reqs=-1,
    table_width=-1,
    num_blocks=-1,
) -> None:
    """0-ULP paged score fallback for arbitrary H/D/non-SM100 or strided k_cache."""
    row_local = tl.program_id(0).to(tl.int64)
    kt = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    if nv <= 0 or (skip_short != 0 and nv <= top_k):
        return
    j_base = kt * BLOCK_K
    if j_base >= nv:
        return

    eff_num_reqs = tl.where(
        num_reqs >= 0,
        num_reqs + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_table_width = tl.where(
        table_width >= 0,
        table_width + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_num_blocks = tl.where(
        num_blocks >= 0,
        num_blocks + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    req_b = tl.load(req_id_ptr + row_global).to(tl.int64)
    req_valid = (req_b >= 0) & (req_b < eff_num_reqs)
    tl.device_assert(req_valid, "glm5_score_paged: request index out of bounds")
    safe_req = tl.where(req_valid, req_b, 0)
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    j_offs = j_base + tl.arange(0, BLOCK_K).to(tl.int64)
    j_mask = j_offs < nv
    raw_lb = tl.where(j_mask, j_offs // bs_i64, 0)
    lb_in_bounds = (raw_lb >= 0) & (raw_lb < eff_table_width)
    tl.device_assert(
        lb_in_bounds,
        "glm5_score_paged: logical block index out of bounds",
        mask=req_valid & j_mask,
    )
    lb_valid = req_valid & j_mask & lb_in_bounds
    max_lb = tl.maximum(eff_table_width - 1, 0)
    lb = tl.minimum(tl.maximum(raw_lb, 0), max_lb)
    off = tl.where(j_mask, j_offs - raw_lb * bs_i64, 0)
    s_btb = stride_bt_b + tl.zeros((), dtype=tl.int64)
    s_btk = stride_bt_k + tl.zeros((), dtype=tl.int64)
    raw_pb = tl.load(
        block_table_ptr + safe_req * s_btb + lb * s_btk,
        mask=lb_valid,
        other=-1,
    ).to(tl.int64)
    pb_in_bounds = (raw_pb >= 0) & (raw_pb < eff_num_blocks)
    tl.device_assert(
        pb_in_bounds,
        "glm5_score_paged: physical block index out of bounds",
        mask=lb_valid,
    )
    pb_valid = lb_valid & pb_in_bounds
    max_pb = tl.maximum(eff_num_blocks - 1, 0)
    pb = tl.minimum(tl.maximum(raw_pb, 0), max_pb)

    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)

    s_cb = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_ct = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_cd = stride_c_d + tl.zeros((), dtype=tl.int64)
    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_qd = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_wh = stride_w_h + tl.zeros((), dtype=tl.int64)
    s_st = stride_s_t + tl.zeros((), dtype=tl.int64)

    k_tile = tl.load(
        k_cache_ptr + pb[:, None] * s_cb + off[:, None] * s_ct + d_offs[None, :] * s_cd,
        mask=pb_valid[:, None] & (d_offs[None, :] < D_IDX),
        other=0.0,
    )
    q_tile = tl.load(
        q_ptr + row_global * s_qt + h_offs[None, :] * s_qh + d_offs[:, None] * s_qd,
        mask=(h_offs[None, :] < H_IDX) & (d_offs[:, None] < D_IDX),
        other=0.0,
    )
    dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)
    act = tl.maximum(dots * sm_scale, 0.0)

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    h_iota = tl.arange(0, H_PAD)
    for h in tl.static_range(H_IDX):
        wh = tl.load(w_ptr + row_global * s_wt + h * s_wh)
        col_h = tl.sum(tl.where(h_iota[None, :] == h, act, 0.0), axis=1)
        acc = tl.math.fma(wh, col_h, acc)

    valid_score = req_valid & j_mask & (raw_lb >= 0) & (raw_lb < eff_table_width) & (raw_pb >= 0) & (raw_pb < eff_num_blocks)
    out_scores = tl.where(valid_score, acc, float("-inf"))
    tl.store(scores_ptr + row_local * s_st + j_offs, out_scores, mask=j_mask)


# ---------------------------------------------------------------------------
# SM100 CuTe DSL tcgen05 score & 11-11-10 deterministic Radix-Select kernels
# ---------------------------------------------------------------------------

if _HAS_SM100_CUTE:

    class _Glm5ScoreContigSm100:
        """SM100 tcgen05 contiguous/varlen GLM-5 indexer score kernel (H=32, D=128).

        Uses 2 parallel epilogue warpgroups (8 warps = 256 epilogue threads, 320 total)
        when ``block_q == 8`` so TMEM-to-register + ReLU + FMA epilogue keeps pace with
        ``tcgen05.mma`` (reaching >1080 TF/s on B200), and 1 epilogue warpgroup (192 threads)
        when ``block_q == 4``.
        """

        def __init__(self, block_q: int = 8, k_stages: int = 4, acc_stages: int = 2):
            assert block_q in (4, 8)
            self.block_q = block_q
            self.num_epi_wgs = 2 if block_q == 8 else 1
            self.epi_warps = self.num_epi_wgs * 4
            self.en_per_wg = 4
            self.tm = 128
            self.bn = block_q * GLM5_INDEXER_HEADS
            self.bk = GLM5_INDEXER_HEAD_DIM
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.k_stages = k_stages
            self.acc_stages = acc_stages
            self.mma_warp_id = self.epi_warps
            self.tma_warp_id = self.epi_warps + 1
            self.threads_per_cta = (self.epi_warps + 2) * 32
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32

        @cute.jit
        def __call__(
            self,
            mK: cute.Tensor,          # [T_kv, 128] bf16
            mQ: cute.Tensor,          # [T_q * 32, 128] bf16
            mW: cute.Tensor,          # [T_q, 32] fp32
            mDocKStart: cute.Tensor,  # [T_q] int32
            mNVis: cute.Tensor,       # [T_q] int32
            mScores: cute.Tensor,     # [M_slab, L_stride] fp32
            q_start: Int32,
            m_slab: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            grid_x: Int32,
            num_k_splits: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.dtype, self.k_stages
            )
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, 1)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_k, t_k = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mK, a_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tma_q, t_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tx_k_bytes = cute.size_in_bytes(self.dtype, a_one)
            tx_q_bytes = cute.size_in_bytes(self.dtype, b_one)
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]
                sW: cute.struct.Align[
                    cute.struct.MemRange[Float32, self.block_q * GLM5_INDEXER_HEADS], 128
                ]
                sMeta: cute.struct.Align[cute.struct.MemRange[Int32, self.block_q * 4], 128]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_k,
                t_k,
                tma_q,
                t_q,
                mW,
                mDocKStart,
                mNVis,
                mScores,
                q_start,
                m_slab,
                top_k,
                skip_short,
                sm_scale,
                grid_x,
                num_k_splits,
                cv,
                a_smem,
                b_smem,
                tx_k_bytes,
                tx_q_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_x, num_k_splits, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_k,
            mK,
            tma_q,
            mQ,
            mW,
            mDocKStart,
            mNVis,
            mScores,
            q_start: Int32,
            m_slab: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            grid_x: Int32,
            num_k_splits: Int32,
            cv,
            a_smem,
            b_smem,
            tx_k_bytes: cutlass.Constexpr[int],
            tx_q_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, k_split, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_q)

            # LPT reverse order so longest causal Q-tiles launch first on wave 0
            q_tile_idx = (grid_x - Int32(1)) - bidx
            q_local_base = q_tile_idx * Int32(self.block_q)
            q_global_base = q_start + q_local_base

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sK = storage.sK.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sQ = storage.sQ.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sW = storage.sW.get_tensor(
                cute.make_layout((self.block_q, GLM5_INDEXER_HEADS), stride=(GLM5_INDEXER_HEADS, 1))
            )
            sMeta = storage.sMeta.get_tensor(cute.make_layout((self.block_q * 4,)))

            q_pipe = PipelineTmaUmma.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_q_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            k_pipe = PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_k_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.epi_warps),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(
                barrier_id=1, num_threads=(self.epi_warps + 1) * 32
            )
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            if tidx < Int32(self.block_q):
                ql = q_local_base + tidx
                if ql < m_slab:
                    qg = Int64(q_start) + Int64(ql)
                    nv = mNVis[qg]
                    if nv < Int32(0):
                        nv = Int32(0)
                    dk = mDocKStart[qg]
                    act = (
                        Int32(1)
                        if (nv > Int32(0) and (skip_short == Int32(0) or nv > top_k))
                        else Int32(0)
                    )
                    sMeta[tidx] = nv
                    sMeta[Int32(self.block_q) + tidx] = dk
                    sMeta[Int32(2 * self.block_q) + tidx] = act
                else:
                    sMeta[tidx] = Int32(0)
                    sMeta[Int32(self.block_q) + tidx] = Int32(0)
                    sMeta[Int32(2 * self.block_q) + tidx] = Int32(0)

            if tidx < Int32(self.block_q * GLM5_INDEXER_HEADS):
                q_off = tidx >> Int32(5)
                h_off = tidx & Int32(31)
                ql = q_local_base + q_off
                sW[q_off, h_off] = (
                    mW[Int64(q_start) + Int64(ql), Int64(h_off)]
                    if ql < m_slab
                    else Float32(0.0)
                )

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            any_active = Int32(0)
            for q_i in cutlass.range_constexpr(self.block_q):
                if sMeta[Int32(2 * self.block_q + q_i)] != Int32(0):
                    any_active = Int32(1)

            tmem.allocate(num_tmem_cols)

            if any_active != Int32(0):
                doc_starts = cute.make_rmem_tensor(cute.make_layout((self.block_q,)), Int32)
                doc_max_nv = cute.make_rmem_tensor(cute.make_layout((self.block_q,)), Int32)
                num_passes = Int32(0)
                for q_i in cutlass.range_constexpr(self.block_q):
                    if sMeta[Int32(2 * self.block_q + q_i)] != Int32(0):
                        dk = sMeta[Int32(self.block_q + q_i)]
                        nv = sMeta[Int32(q_i)]
                        matched = Int32(-1)
                        for p in cutlass.range_constexpr(self.block_q):
                            if Int32(p) < num_passes and doc_starts[p] == dk:
                                matched = Int32(p)
                                if nv > doc_max_nv[p]:
                                    doc_max_nv[p] = nv
                        if matched < Int32(0):
                            for p in cutlass.range_constexpr(self.block_q):
                                if Int32(p) == num_passes:
                                    doc_starts[p] = dk
                                    doc_max_nv[p] = nv
                            num_passes = num_passes + Int32(1)

                thr_mma = tiled_mma.get_slice(0)

                if warp_idx == self.tma_warp_id:
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipe.producer_acquire(q_prod)
                    q_mbar = q_pipe.producer_get_barrier(q_prod)
                    mQ_shifted = cute.domain_offset(
                        (q_global_base * Int32(GLM5_INDEXER_HEADS), Int32(0)), mQ
                    )
                    gQ = cute.local_tile(
                        mQ_shifted, cute.select(self.mma_tiler, [1, 2]), (Int32(0), Int32(0))
                    )
                    tQgQ = thr_mma.partition_B(gQ)
                    tQsQ, tQgQ_tma = cpasync.tma_partition(
                        tma_q,
                        Int32(0),
                        cv,
                        cute.group_modes(sQ[None, None, None, 0], 0, 3),
                        cute.group_modes(tQgQ, 0, 3),
                    )
                    cute.copy(tma_q, tQgQ_tma, tQsQ, tma_bar_ptr=q_mbar, cache_policy=Int64(_EVICT_FIRST))
                    q_pipe.producer_commit(q_prod)

                    k_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            dk = doc_starts[p]
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            if n_my > Int32(0):
                                mK_shifted = cute.domain_offset((dk, Int32(0)), mK)
                                gK = cute.local_tile(
                                    mK_shifted,
                                    cute.select(self.mma_tiler, [0, 2]),
                                    (None, Int32(0)),
                                )
                                copy_K = copy_utils.tma_get_block_copy_fn(
                                    tma_k,
                                    src_tensor=thr_mma.partition_A(gK),
                                    dst_tensor=sK,
                                )
                                peek_e = k_pipe.producer_try_acquire(k_prod)
                                for lt in cutlass.range(n_my, unroll=1):
                                    kt = kt_start + lt
                                    k_pipe.producer_acquire(k_prod, peek_e)
                                    k_mbar = k_pipe.producer_get_barrier(k_prod)
                                    copy_K(kt, k_prod.index, tma_bar_ptr=k_mbar)
                                    k_pipe.producer_commit(k_prod)
                                    k_prod.advance()
                                    peek_e = (
                                        k_pipe.producer_try_acquire(k_prod)
                                        if lt + Int32(1) < n_my
                                        else Boolean(True)
                                    )

                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

                acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
                tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

                if warp_idx == self.mma_warp_id:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    tCrK = tiled_mma.make_fragment_A(sK)
                    tCrQ = tiled_mma.make_fragment_B(sQ)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    k_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    acc_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stages
                    )

                    q_pipe.consumer_wait(q_cons)
                    nkb = cute.size(tCrK, mode=[2])

                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            if n_my > Int32(0):
                                peek_f = k_pipe.consumer_try_wait(k_cons)
                                for lt in cutlass.range(n_my, unroll=1):
                                    k_pipe.consumer_wait(k_cons, peek_f)
                                    acc_pipe.producer_acquire(acc_prod)
                                    k_st = k_cons.index
                                    acc_cur = tCtAcc_base[None, None, None, acc_prod.index]
                                    for kb in cutlass.range_constexpr(nkb):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb > 0)
                                        cute.gemm(
                                            tiled_mma,
                                            acc_cur,
                                            tCrK[None, None, kb, k_st],
                                            tCrQ[None, None, kb, 0],
                                            acc_cur,
                                        )
                                    acc_pipe.producer_commit(acc_prod)
                                    acc_prod.advance()
                                    k_pipe.consumer_release(k_cons)
                                    k_cons.advance()
                                    peek_f = (
                                        k_pipe.consumer_try_wait(k_cons)
                                        if lt + Int32(1) < n_my
                                        else Boolean(True)
                                    )
                    q_pipe.consumer_release(q_cons)

                if warp_idx < self.epi_warps:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    wg_id = tidx >> Int32(7) if cutlass.const_expr(self.num_epi_wgs > 1) else Int32(0)
                    ltid = tidx & Int32(127) if cutlass.const_expr(self.num_epi_wgs > 1) else tidx
                    en_base = wg_id * Int32(self.en_per_wg)
                    epi_tile = (self.tm, GLM5_INDEXER_HEADS)
                    tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    copy_t2r = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                    )
                    tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(ltid)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    cAcc = cute.flat_divide(
                        cute.make_identity_tensor((self.tm, self.bn)), epi_tile
                    )
                    tTR_cAcc = thr_t2r.partition_D(cAcc)
                    rDot = cute.make_rmem_tensor(
                        tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                    )
                    acc_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.acc_stages
                    )
                    zero_f = Float32(0.0)

                    # Hoist per-query metadata for this warpgroup's 4 queries into registers
                    nv_r = cute.make_rmem_tensor(cute.make_layout((self.en_per_wg,)), Int32)
                    dk_r = cute.make_rmem_tensor(cute.make_layout((self.en_per_wg,)), Int32)
                    act_r = cute.make_rmem_tensor(cute.make_layout((self.en_per_wg,)), Int32)
                    for loc_en in cutlass.range_constexpr(self.en_per_wg):
                        en = en_base + Int32(loc_en)
                        nv_r[loc_en] = sMeta[en]
                        dk_r[loc_en] = sMeta[Int32(self.block_q) + en]
                        act_r[loc_en] = sMeta[Int32(2 * self.block_q) + en]

                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            dk = doc_starts[p]
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            for lt in cutlass.range(n_my, unroll=1):
                                kt = kt_start + lt
                                acc_pipe.consumer_wait(acc_cons)
                                acc_st = acc_cons.index
                                j = kt * Int32(self.tm) + ltid
                                for loc_en in cutlass.range_constexpr(self.en_per_wg):
                                    en = en_base + Int32(loc_en)
                                    if act_r[loc_en] != Int32(0) and dk_r[loc_en] == dk:
                                        cute.copy(
                                            tiled_t2r,
                                            tTR_tAcc[None, None, None, 0, en, acc_st],
                                            rDot,
                                        )
                                        if j < nv_r[loc_en]:
                                            acc_sc = zero_f
                                            for h in cutlass.range_constexpr(GLM5_INDEXER_HEADS):
                                                scaled = _mul_rn(rDot[h], sm_scale)
                                                act = _max_f32(scaled, zero_f)
                                                acc_sc = _fma_rn(sW[en, h], act, acc_sc)
                                            mScores[
                                                Int64(q_local_base + en), Int64(j)
                                            ] = _add_rn(acc_sc, zero_f)
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipe.consumer_release(acc_cons)
                                acc_cons.advance()
            else:
                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Glm5ScorePagedSm100:
        """Unified SM100 tcgen05 paged score kernel (2D TMA 16x64/64x64 or TMA gather4)."""

        def __init__(
            self,
            *,
            use_gather4: bool = False,
            chunk_h: int = 64,
            k_stages: int = 5,
            acc_stages: int = 2,
        ):
            self.use_gather4 = bool(use_gather4)
            if not self.use_gather4:
                assert chunk_h in (16, 64)
            self.chunk_h = int(chunk_h)
            self.n_chunks = 128 // self.chunk_h if not self.use_gather4 else 0
            self.tm = 128
            self.bn = GLM5_INDEXER_HEADS
            self.bk = GLM5_INDEXER_HEAD_DIM
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.k_stages = int(k_stages)
            self.acc_stages = int(acc_stages)
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32

        @cute.jit
        def __call__(
            self,
            mKCache2D: cute.Tensor,    # [total_slots, 128] bf16
            mQ: cute.Tensor,           # [T_q * 32, 128] bf16
            mW: cute.Tensor,           # [T_q, 32] fp32
            mBlockTable: cute.Tensor,  # [B, max_blocks] int32
            mReqId: cute.Tensor,       # [T_q] int32
            mNVis: cute.Tensor,        # [T_q] int32
            mScores: cute.Tensor,      # [M_slab, L_stride] fp32
            q_start: Int32,
            m_slab: Int32,
            block_size: Int32,
            block_shift: Int32,
            max_n_vis: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            num_k_splits: Int32,
            stream,
        ):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.dtype, self.k_stages
            )
            b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.dtype, 1)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

            sw128_atom = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype
            )
            if cutlass.const_expr(self.use_gather4):
                k_tma_smem = cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))
                )
                tma_k, t_k = cpasync.make_tiled_tma_atom(tma_op, mKCache2D, k_tma_smem, (1, 64))
            else:
                k_tma_smem = cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((self.chunk_h, 64), stride=(64, 1))
                )
                tma_k, t_k = cpasync.make_tiled_tma_atom(
                    tma_op, mKCache2D, k_tma_smem, (self.chunk_h, 64)
                )
            tma_q, t_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, b_one, self.mma_tiler, tiled_mma, cv.shape
            )
            tx_k_bytes = cute.size_in_bytes(self.dtype, a_one)
            tx_q_bytes = cute.size_in_bytes(self.dtype, b_one)
            acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]
                sW: cute.struct.Align[cute.struct.MemRange[Float32, GLM5_INDEXER_HEADS], 128]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_k,
                t_k,
                tma_q,
                t_q,
                mW,
                mBlockTable,
                mReqId,
                mNVis,
                mScores,
                q_start,
                m_slab,
                block_size,
                block_shift,
                max_n_vis,
                implicit_req,
                top_k,
                skip_short,
                sm_scale,
                num_k_splits,
                cv,
                a_smem,
                b_smem,
                tx_k_bytes,
                tx_q_bytes,
                num_tmem_cols,
            ).launch(
                grid=(m_slab, num_k_splits, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            tma_k,
            mKCache2D,
            tma_q,
            mQ,
            mW,
            mBlockTable,
            mReqId,
            mNVis,
            mScores,
            q_start: Int32,
            m_slab: Int32,
            block_size: Int32,
            block_shift: Int32,
            max_n_vis: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            num_k_splits: Int32,
            cv,
            a_smem,
            b_smem,
            tx_k_bytes: cutlass.Constexpr[int],
            tx_q_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            q_local, k_split, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_q)

            q_global = q_start + q_local
            n_vis = mNVis[Int64(q_global)]
            if n_vis < Int32(0):
                n_vis = Int32(0)
            if max_n_vis > Int32(0) and n_vis > max_n_vis:
                n_vis = max_n_vis

            active = (
                Int32(1)
                if (n_vis > Int32(0) and (skip_short == Int32(0) or n_vis > top_k))
                else Int32(0)
            )
            total_tiles = (n_vis + Int32(self.tm - 1)) >> Int32(7)
            tiles_per_split = (total_tiles + num_k_splits - Int32(1)) // num_k_splits
            t_start = k_split * tiles_per_split
            t_end = t_start + tiles_per_split
            if t_end > total_tiles:
                t_end = total_tiles
            n_my_tiles = (
                (t_end - t_start) if (active != Int32(0) and t_start < t_end) else Int32(0)
            )

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sK = storage.sK.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            if cutlass.const_expr(self.use_gather4):
                sK_flat = storage.sK.get_tensor(
                    cute.make_layout(
                        (self.tm // 4, self.bk // 64, 256, self.k_stages),
                        stride=(256, self.tm * 64, 1, self.tm * self.bk),
                    )
                )
            else:
                sK_chunks = storage.sK.get_tensor(
                    cute.make_layout(
                        (self.chunk_h, 64, self.n_chunks, 2, self.k_stages),
                        stride=(64, 1, self.chunk_h * 64, self.tm * 64, self.tm * self.bk),
                    ),
                    swizzle=a_smem.inner,
                )
            sQ = storage.sQ.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sW = storage.sW.get_tensor(cute.make_layout((GLM5_INDEXER_HEADS,)))

            q_pipe = PipelineTmaUmma.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_q_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            k_pipe = PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_k_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            if tidx < Int32(GLM5_INDEXER_HEADS):
                sW[tidx] = mW[Int64(q_global), Int64(tidx)]

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)

            if n_my_tiles > Int32(0):
                req_b = q_global if implicit_req != Int32(0) else mReqId[Int64(q_global)]
                thr_mma = tiled_mma.get_slice(0)

                if warp_idx == self.tma_warp_id:
                    if cutlass.const_expr(self.use_gather4):
                        tma_k_desc = copy_utils.get_tma_desc_addr(tma_k)
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipe.producer_acquire(q_prod)
                    q_mbar = q_pipe.producer_get_barrier(q_prod)
                    mQ_shifted = cute.domain_offset(
                        (q_global * Int32(GLM5_INDEXER_HEADS), Int32(0)), mQ
                    )
                    gQ = cute.local_tile(
                        mQ_shifted, cute.select(self.mma_tiler, [1, 2]), (Int32(0), Int32(0))
                    )
                    tQgQ = thr_mma.partition_B(gQ)
                    tQsQ, tQgQ_tma = cpasync.tma_partition(
                        tma_q,
                        Int32(0),
                        cv,
                        cute.group_modes(sQ[None, None, None, 0], 0, 3),
                        cute.group_modes(tQgQ, 0, 3),
                    )
                    cute.copy(tma_q, tQgQ_tma, tQsQ, tma_bar_ptr=q_mbar, cache_policy=Int64(_EVICT_FIRST))
                    q_pipe.producer_commit(q_prod)

                    k_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    peek_e = k_pipe.producer_try_acquire(k_prod)
                    bs_mask = block_size - Int32(1)
                    if cutlass.const_expr(not self.use_gather4):
                        rSlots = cute.make_rmem_tensor(cute.make_layout((self.n_chunks,)), Int32)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        kt = t_start + local_t
                        k_pipe.producer_acquire(k_prod, peek_e)
                        k_mbar = k_pipe.producer_get_barrier(k_prod)
                        st = k_prod.index
                        j_base = kt << Int32(7)
                        if cutlass.const_expr(self.use_gather4):
                            # Compute 4 slots on the fly per gather4 group (avoids 128-reg local spill)
                            for g4 in cutlass.range_constexpr(self.tm // 4):
                                jg = j_base + Int32(g4 * 4)
                                s0 = Int32(0)
                                s1 = Int32(0)
                                s2 = Int32(0)
                                s3 = Int32(0)
                                if block_shift >= Int32(0):
                                    if jg < n_vis:
                                        lb = jg >> block_shift
                                        s0 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (jg & bs_mask)
                                    if jg + Int32(1) < n_vis:
                                        j1 = jg + Int32(1)
                                        lb = j1 >> block_shift
                                        s1 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j1 & bs_mask)
                                    if jg + Int32(2) < n_vis:
                                        j2 = jg + Int32(2)
                                        lb = j2 >> block_shift
                                        s2 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j2 & bs_mask)
                                    if jg + Int32(3) < n_vis:
                                        j3 = jg + Int32(3)
                                        lb = j3 >> block_shift
                                        s3 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j3 & bs_mask)
                                else:
                                    if jg < n_vis:
                                        lb = jg // block_size
                                        off = jg - lb * block_size
                                        s0 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                    if jg + Int32(1) < n_vis:
                                        j1 = jg + Int32(1)
                                        lb = j1 // block_size
                                        off = j1 - lb * block_size
                                        s1 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                    if jg + Int32(2) < n_vis:
                                        j2 = jg + Int32(2)
                                        lb = j2 // block_size
                                        off = j2 - lb * block_size
                                        s2 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                    if jg + Int32(3) < n_vis:
                                        j3 = jg + Int32(3)
                                        lb = j3 // block_size
                                        off = j3 - lb * block_size
                                        s3 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                for k_sub in cutlass.range_constexpr(self.bk // 64):
                                    dst_ptr = sK_flat[g4, k_sub, None, st].iterator
                                    with cute.arch.elect_one():
                                        copy_utils.tma_gather4_load(
                                            tma_k_desc,
                                            dst_ptr,
                                            k_mbar,
                                            Int32(k_sub * 64),
                                            [s0, s1, s2, s3],
                                        )
                        else:
                            # Hoist block-table lookups so global loads overlap before TMA issues
                            for ci in cutlass.range_constexpr(self.n_chunks):
                                jc = j_base + Int32(ci * self.chunk_h)
                                sb = Int32(0)
                                if jc < n_vis:
                                    if block_shift >= Int32(0):
                                        lb = jc >> block_shift
                                        off = jc & bs_mask
                                        sb = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + off
                                    else:
                                        lb = jc // block_size
                                        off = jc - lb * block_size
                                        sb = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                rSlots[ci] = sb
                            for ci in cutlass.range_constexpr(self.n_chunks):
                                mK_c = cute.domain_offset((rSlots[ci], Int32(0)), mKCache2D)
                                for k_sub in cutlass.range_constexpr(2):
                                    gK_sub = cute.local_tile(
                                        mK_c, (self.chunk_h, 64), (Int32(0), Int32(k_sub))
                                    )
                                    sK_sub = sK_chunks[None, None, ci, k_sub, st]
                                    tKs, tKg = cpasync.tma_partition(
                                        tma_k,
                                        Int32(0),
                                        cv,
                                        cute.group_modes(sK_sub, 0, 2),
                                        cute.group_modes(gK_sub, 0, 2),
                                    )
                                    cute.copy(tma_k, tKg, tKs, tma_bar_ptr=k_mbar)
                        k_pipe.producer_commit(k_prod)
                        k_prod.advance()
                        peek_e = (
                            k_pipe.producer_try_acquire(k_prod)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )

                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

                acc_shape = tiled_mma.partition_shape_C((self.tm, self.bn))
                tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

                if warp_idx == self.mma_warp_id:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    tCrK = tiled_mma.make_fragment_A(sK)
                    tCrQ = tiled_mma.make_fragment_B(sQ)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    k_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    acc_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stages
                    )
                    q_pipe.consumer_wait(q_cons)
                    nkb = cute.size(tCrK, mode=[2])
                    peek_f = k_pipe.consumer_try_wait(k_cons)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        k_pipe.consumer_wait(k_cons, peek_f)
                        acc_pipe.producer_acquire(acc_prod)
                        k_st = k_cons.index
                        acc_cur = tCtAcc_base[None, None, None, acc_prod.index]
                        for kb in cutlass.range_constexpr(nkb):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, kb > 0)
                            cute.gemm(
                                tiled_mma,
                                acc_cur,
                                tCrK[None, None, kb, k_st],
                                tCrQ[None, None, kb, 0],
                                acc_cur,
                            )
                        acc_pipe.producer_commit(acc_prod)
                        acc_prod.advance()
                        k_pipe.consumer_release(k_cons)
                        k_cons.advance()
                        peek_f = (
                            k_pipe.consumer_try_wait(k_cons)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )
                    q_pipe.consumer_release(q_cons)

                if warp_idx < 4:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    epi_tile = (self.tm, GLM5_INDEXER_HEADS)
                    tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    copy_t2r = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                    )
                    tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(tidx)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    cAcc = cute.flat_divide(
                        cute.make_identity_tensor((self.tm, self.bn)), epi_tile
                    )
                    tTR_cAcc = thr_t2r.partition_D(cAcc)
                    rDot = cute.make_rmem_tensor(
                        tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                    )
                    rW = cute.make_rmem_tensor(cute.make_layout((GLM5_INDEXER_HEADS,)), Float32)
                    for h in cutlass.range_constexpr(GLM5_INDEXER_HEADS):
                        rW[h] = sW[h]
                    acc_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.acc_stages
                    )
                    zero_f = Float32(0.0)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        kt = t_start + local_t
                        acc_pipe.consumer_wait(acc_cons)
                        acc_st = acc_cons.index
                        j = kt * Int32(self.tm) + tidx
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st], rDot)
                        if j < n_vis:
                            acc_sc = zero_f
                            for h in cutlass.range_constexpr(GLM5_INDEXER_HEADS):
                                scaled = _mul_rn(rDot[h], sm_scale)
                                act = _max_f32(scaled, zero_f)
                                acc_sc = _fma_rn(rW[h], act, acc_sc)
                            mScores[Int64(q_local), Int64(j)] = acc_sc
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
            else:
                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Glm5RadixTopkSm100:
        """Exact 11-11-10 bit Radix-Select Top-K with (score desc, j asc) tie-break and ascending output.

        Uses 1-barrier v4-vectorized ping-pong Pass 4 stream compaction (with a streamlined
        zero-tie fast loop when ``cnt3 == tie_needed`` and exact ``gt + min(eq, tie_needed)``
        tie-splitting otherwise). Parameterized over ``num_threads in (256, 512)``:
        ``512`` threads maximize single-CTA throughput on low-batch decode (``m_slab <= n_sm``),
        while ``256`` threads maximize multi-CTA occupancy on large prefill/training slabs.
        """

        def __init__(self, num_threads: int = 256, canon_zero: bool = True):
            assert num_threads in (256, 512)
            self.num_threads = num_threads
            self.num_warps = num_threads // 32
            self.hist_per_thr_2048 = 2048 // num_threads
            self.hist_per_thr_1024 = 1024 // num_threads
            self.canon_zero = bool(canon_zero)

        @cute.jit
        def __call__(
            self,
            mScores: cute.Tensor,     # [M_slab, L_stride] fp32
            mNVis: cute.Tensor,       # [T_q] int32
            mOut: cute.Tensor,        # [T_q, top_k] int32
            q_start: Int32,
            m_slab: Int32,
            l_stride: Int64,
            top_k: Int32,
            max_n_vis: Int32,
            stream,
        ):
            @cute.struct
            class SharedStorage:
                hist: cute.struct.Align[cute.struct.MemRange[Int32, 2048], 128]
                cand: cute.struct.Align[cute.struct.MemRange[Uint32, 4096], 128]
                warp_sums: cute.struct.Align[cute.struct.MemRange[Int32, 64], 128]
                state: cute.struct.Align[cute.struct.MemRange[Int32, 16], 128]

            self.shared_storage = SharedStorage
            self.kernel(
                mScores, mNVis, mOut, q_start, m_slab, l_stride, top_k, max_n_vis
            ).launch(
                grid=(m_slab, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mScores: cute.Tensor,
            mNVis: cute.Tensor,
            mOut: cute.Tensor,
            q_start: Int32,
            m_slab: Int32,
            l_stride: Int64,
            top_k: Int32,
            max_n_vis: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_hist = storage.hist.get_tensor(cute.make_layout((2048,)))
            s_cand = storage.cand.get_tensor(cute.make_layout((4096,)))
            s_cand_u32 = Uint32(storage.cand.data_ptr().toint())
            s_warp = storage.warp_sums.get_tensor(cute.make_layout((64,)))
            s_state = storage.state.get_tensor(cute.make_layout((16,)))

            row_global = Int64(q_start) + Int64(bidx)
            row_local = Int64(bidx)
            n_vis = mNVis[row_global]
            if n_vis < Int32(0):
                n_vis = Int32(0)
            if max_n_vis > Int32(0) and n_vis > max_n_vis:
                n_vis = max_n_vis

            if n_vis <= top_k:
                c = tidx
                while c < top_k:
                    val = c if c < n_vis else Int32(-1)
                    mOut[row_global, Int64(c)] = val
                    c = c + Int32(self.num_threads)
            else:
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)

                row_base_addr = (mScores.iterator + row_local * l_stride).toint()
                can_v4 = (row_base_addr & Int64(15)) == Int64(0)
                n_vec4 = (n_vis >> Int32(2)) if can_v4 else Int32(0)
                tail_start = n_vec4 << Int32(2)

                # ---- Pass 1: top 11 bits (bits 31..21, 2048 bins) ----
                for k in cutlass.range_constexpr(self.hist_per_thr_2048):
                    s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                cute.arch.sync_threads()

                vi = tidx
                while vi < n_vec4:
                    addr = row_base_addr + Int64(vi) * Int64(16)
                    f0, f1, f2, f3 = ld_global_v4_f32(addr)
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(_f32_to_ordered_u32(f0, self.canon_zero) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(_f32_to_ordered_u32(f1, self.canon_zero) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(_f32_to_ordered_u32(f2, self.canon_zero) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(_f32_to_ordered_u32(f3, self.canon_zero) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    vi = vi + Int32(self.num_threads)
                j = tail_start + tidx
                while j < n_vis:
                    u = _f32_to_ordered_u32(mScores[row_local, Int64(j)], self.canon_zero)
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(u >> Uint32(21)), Int32(1), scope="cta"
                    )
                    j = j + Int32(self.num_threads)
                cute.arch.sync_threads()

                b_hi = Int32(2047) - tidx * Int32(self.hist_per_thr_2048)
                s_local = Int32(0)
                for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                    s_local = s_local + s_hist[b_hi - Int32(idx_k)]

                w_scan = s_local
                for off in cutlass.range_constexpr(5):
                    sh = Int32(1 << off)
                    up = _shfl_up_s32(w_scan, sh)
                    if lane_id >= sh:
                        w_scan = w_scan + up
                if lane_id == Int32(31):
                    s_warp[warp_id] = w_scan
                cute.arch.sync_threads()
                if warp_id == Int32(0):
                    wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                    for off in cutlass.range_constexpr(4):
                        sh = Int32(1 << off)
                        up = _shfl_up_s32(wv, sh)
                        if lane_id >= sh:
                            wv = wv + up
                    if lane_id < Int32(self.num_warps):
                        s_warp[lane_id] = wv
                cute.arch.sync_threads()
                w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                before = w_base + (w_scan - s_local)

                if before < top_k and before + s_local >= top_k:
                    acc = before
                    found_b = Int32(-1)
                    found_rem = Int32(0)
                    found_cnt = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        ck = s_hist[b_hi - Int32(idx_k)]
                        if found_b < Int32(0) and acc + ck >= top_k:
                            found_b = b_hi - Int32(idx_k)
                            found_rem = top_k - acc
                            found_cnt = ck
                        acc = acc + ck
                    s_state[0] = found_b
                    s_state[1] = found_rem
                    s_state[2] = found_cnt
                cute.arch.sync_threads()

                b1 = s_state[0]
                rem1 = s_state[1]
                cnt1 = s_state[2]

                tau = Uint32(0)
                tie_needed = Int32(0)
                done = Int32(0)
                if cnt1 == rem1 and b1 > Int32(0):
                    tau = (Uint32(b1) << Uint32(21)) - Uint32(1)
                    tie_needed = Int32(0)
                    done = Int32(1)

                # ---- Pass 2: middle 11 bits + SMEM candidate capture if cnt1 <= 4096 ----
                b2 = Int32(0)
                rem2 = Int32(0)
                cnt2 = Int32(0)
                use_smem_cand = Int32(1) if cnt1 <= Int32(4096) else Int32(0)
                if done == Int32(0):
                    for k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                    if tidx == Int32(0):
                        s_state[3] = Int32(0)
                        s_state[4] = Int32(0)
                    cute.arch.sync_threads()

                    any_low10 = Int32(0)
                    vi = tidx
                    while vi < n_vec4:
                        addr = row_base_addr + Int64(vi) * Int64(16)
                        f0, f1, f2, f3 = ld_global_v4_f32(addr)
                        for fv in (f0, f1, f2, f3):
                            u = _f32_to_ordered_u32(fv, self.canon_zero)
                            if Int32(u >> Uint32(21)) == b1:
                                b = Int32((u >> Uint32(10)) & Uint32(0x7FF))
                                cute.arch.atomic_add(s_hist.iterator + b, Int32(1), scope="cta")
                                if (u & Uint32(0x3FF)) != Uint32(0):
                                    any_low10 = Int32(1)
                                if use_smem_cand != Int32(0):
                                    pos = cute.arch.atomic_add(
                                        s_state.iterator + Int32(4), Int32(1), scope="cta"
                                    )
                                    s_cand[pos] = u
                        vi = vi + Int32(self.num_threads)
                    j = tail_start + tidx
                    while j < n_vis:
                        u = _f32_to_ordered_u32(mScores[row_local, Int64(j)], self.canon_zero)
                        if Int32(u >> Uint32(21)) == b1:
                            b = Int32((u >> Uint32(10)) & Uint32(0x7FF))
                            cute.arch.atomic_add(s_hist.iterator + b, Int32(1), scope="cta")
                            if (u & Uint32(0x3FF)) != Uint32(0):
                                any_low10 = Int32(1)
                            if use_smem_cand != Int32(0):
                                pos = cute.arch.atomic_add(
                                    s_state.iterator + Int32(4), Int32(1), scope="cta"
                                )
                                s_cand[pos] = u
                        j = j + Int32(self.num_threads)
                    if any_low10 != Int32(0):
                        s_state[3] = Int32(1)
                    cute.arch.sync_threads()

                    s_local = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        s_local = s_local + s_hist[b_hi - Int32(idx_k)]

                    w_scan = s_local
                    for off in cutlass.range_constexpr(5):
                        sh = Int32(1 << off)
                        up = _shfl_up_s32(w_scan, sh)
                        if lane_id >= sh:
                            w_scan = w_scan + up
                    if lane_id == Int32(31):
                        s_warp[warp_id] = w_scan
                    cute.arch.sync_threads()
                    if warp_id == Int32(0):
                        wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                        for off in cutlass.range_constexpr(4):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(wv, sh)
                            if lane_id >= sh:
                                wv = wv + up
                        if lane_id < Int32(self.num_warps):
                            s_warp[lane_id] = wv
                    cute.arch.sync_threads()
                    w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                    before = w_base + (w_scan - s_local)

                    if before < rem1 and before + s_local >= rem1:
                        acc = before
                        found_b = Int32(-1)
                        found_rem = Int32(0)
                        found_cnt = Int32(0)
                        for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                            ck = s_hist[b_hi - Int32(idx_k)]
                            if found_b < Int32(0) and acc + ck >= rem1:
                                found_b = b_hi - Int32(idx_k)
                                found_rem = rem1 - acc
                                found_cnt = ck
                            acc = acc + ck
                        s_state[0] = found_b
                        s_state[1] = found_rem
                        s_state[2] = found_cnt
                    cute.arch.sync_threads()

                    b2 = s_state[0]
                    rem2 = s_state[1]
                    cnt2 = s_state[2]
                    has_low10 = s_state[3]
                    prefix22 = (Uint32(b1) << Uint32(11)) | Uint32(b2)
                    if cnt2 == rem2 and prefix22 > Uint32(0):
                        tau = (prefix22 << Uint32(10)) - Uint32(1)
                        tie_needed = Int32(0)
                        done = Int32(1)
                    elif has_low10 == Int32(0):
                        tau = prefix22 << Uint32(10)
                        tie_needed = rem2
                        done = Int32(1)

                # ---- Pass 3: bottom 10 bits (1024 bins) ----
                if done == Int32(0):
                    prefix22 = (Uint32(b1) << Uint32(11)) | Uint32(b2)
                    for k in cutlass.range_constexpr(self.hist_per_thr_1024):
                        s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                    cute.arch.sync_threads()

                    if use_smem_cand != Int32(0):
                        ci = tidx
                        while ci < cnt1:
                            u = s_cand[ci]
                            if (u >> Uint32(10)) == prefix22:
                                cute.arch.atomic_add(
                                    s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                    Int32(1),
                                    scope="cta",
                                )
                            ci = ci + Int32(self.num_threads)
                    else:
                        vi = tidx
                        while vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_v4_f32(addr)
                            for fv in (f0, f1, f2, f3):
                                u = _f32_to_ordered_u32(fv, self.canon_zero)
                                if (u >> Uint32(10)) == prefix22:
                                    cute.arch.atomic_add(
                                        s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                        Int32(1),
                                        scope="cta",
                                    )
                            vi = vi + Int32(self.num_threads)
                        j = tail_start + tidx
                        while j < n_vis:
                            u = _f32_to_ordered_u32(mScores[row_local, Int64(j)], self.canon_zero)
                            if (u >> Uint32(10)) == prefix22:
                                cute.arch.atomic_add(
                                    s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                    Int32(1),
                                    scope="cta",
                                )
                            j = j + Int32(self.num_threads)
                    cute.arch.sync_threads()

                    b3_hi = Int32(1023) - tidx * Int32(self.hist_per_thr_1024)
                    s_local = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_1024):
                        s_local = s_local + s_hist[b3_hi - Int32(idx_k)]

                    w_scan = s_local
                    for off in cutlass.range_constexpr(5):
                        sh = Int32(1 << off)
                        up = _shfl_up_s32(w_scan, sh)
                        if lane_id >= sh:
                            w_scan = w_scan + up
                    if lane_id == Int32(31):
                        s_warp[warp_id] = w_scan
                    cute.arch.sync_threads()
                    if warp_id == Int32(0):
                        wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                        for off in cutlass.range_constexpr(4):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(wv, sh)
                            if lane_id >= sh:
                                wv = wv + up
                        if lane_id < Int32(self.num_warps):
                            s_warp[lane_id] = wv
                    cute.arch.sync_threads()
                    w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                    before = w_base + (w_scan - s_local)

                    if before < rem2 and before + s_local >= rem2:
                        acc = before
                        found_b = Int32(-1)
                        found_rem = Int32(0)
                        found_cnt = Int32(0)
                        for idx_k in cutlass.range_constexpr(self.hist_per_thr_1024):
                            dk = s_hist[b3_hi - Int32(idx_k)]
                            if found_b < Int32(0) and acc + dk >= rem2:
                                found_b = b3_hi - Int32(idx_k)
                                found_rem = rem2 - acc
                                found_cnt = dk
                            acc = acc + dk
                        s_state[0] = found_b
                        s_state[1] = found_rem
                        s_state[2] = found_cnt
                    cute.arch.sync_threads()

                    b3 = s_state[0]
                    tie_needed = s_state[1]
                    cnt3 = s_state[2]
                    tau = (prefix22 << Uint32(10)) | Uint32(b3)
                    # Exact no-tie reduction when all entries at tau are taken (common FP32 case)
                    if cnt3 == tie_needed and tau > Uint32(0):
                        tau = tau - Uint32(1)
                        tie_needed = Int32(0)

                # ---- Pass 4: 1-Barrier v4-Vectorized Ping-Pong Ascending Stream Compaction ----
                if tie_needed == Int32(0):
                    # Bit-exact signed-int32 compare for non-negative FP32 thresholds (tau >= 0x80000000):
                    # negative floats have raw bitcast_i32 < 0 <= tau_s32 (False); non-negative floats have
                    # ordered_u32 == raw_i32 | 0x80000000 so raw_i32 > tau_s32 <=> ordered_u32 > tau for
                    # all 2^32 IEEE-754 patterns (including -0.0, +0.0, subnormals, +-inf, NaNs).
                    is_pos_tau = tau >= Uint32(0x80000000)
                    tau_s32 = Int32(tau ^ Uint32(0x80000000))
                    stage_smem = top_k <= Int32(4096)
                    out_seen = Int32(0)
                    vbase = Int32(0)
                    step_v4 = Int32(self.num_threads)
                    pp = Int32(0)
                    while vbase < n_vec4 and out_seen < top_k:
                        vi = vbase + tidx
                        gt0 = Int32(0)
                        gt1 = Int32(0)
                        gt2 = Int32(0)
                        gt3 = Int32(0)
                        if vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_cs_v4_f32(addr)
                            if is_pos_tau:
                                gt0 = Int32(1) if _bitcast_f32_to_i32(f0) > tau_s32 else Int32(0)
                                gt1 = Int32(1) if _bitcast_f32_to_i32(f1) > tau_s32 else Int32(0)
                                gt2 = Int32(1) if _bitcast_f32_to_i32(f2) > tau_s32 else Int32(0)
                                gt3 = Int32(1) if _bitcast_f32_to_i32(f3) > tau_s32 else Int32(0)
                            else:
                                gt0 = Int32(1) if _f32_to_ordered_u32(f0) > tau else Int32(0)
                                gt1 = Int32(1) if _f32_to_ordered_u32(f1) > tau else Int32(0)
                                gt2 = Int32(1) if _f32_to_ordered_u32(f2) > tau else Int32(0)
                                gt3 = Int32(1) if _f32_to_ordered_u32(f3) > tau else Int32(0)
                        my_gt = gt0 + gt1 + gt2 + gt3
                        w_scan = my_gt
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off = Int32(0)
                        block_tot = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off = warp_off + wt
                            block_tot = block_tot + wt
                        if my_gt != Int32(0):
                            pos = out_seen + warp_off + (w_scan - my_gt)
                            j0 = vi << Int32(2)
                            if gt0 != Int32(0):
                                if stage_smem:
                                    s_cand[pos] = Uint32(j0)
                                else:
                                    mOut[row_global, Int64(pos)] = j0
                                pos = pos + Int32(1)
                            if gt1 != Int32(0):
                                if stage_smem:
                                    s_cand[pos] = Uint32(j0 + Int32(1))
                                else:
                                    mOut[row_global, Int64(pos)] = j0 + Int32(1)
                                pos = pos + Int32(1)
                            if gt2 != Int32(0):
                                if stage_smem:
                                    s_cand[pos] = Uint32(j0 + Int32(2))
                                else:
                                    mOut[row_global, Int64(pos)] = j0 + Int32(2)
                                pos = pos + Int32(1)
                            if gt3 != Int32(0):
                                if stage_smem:
                                    s_cand[pos] = Uint32(j0 + Int32(3))
                                else:
                                    mOut[row_global, Int64(pos)] = j0 + Int32(3)
                        out_seen = out_seen + block_tot
                        vbase = vbase + step_v4
                        pp = Int32(1) - pp

                    base = tail_start
                    while base < n_vis and out_seen < top_k:
                        j = base + tidx
                        my_gt = Int32(0)
                        if j < n_vis:
                            my_gt = (
                                Int32(1)
                                if _f32_to_ordered_u32(mScores[row_local, Int64(j)], self.canon_zero) > tau
                                else Int32(0)
                            )
                        w_scan = my_gt
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off = Int32(0)
                        block_tot = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off = warp_off + wt
                            block_tot = block_tot + wt
                        if my_gt != Int32(0):
                            pos = out_seen + warp_off + (w_scan - my_gt)
                            if stage_smem:
                                s_cand[pos] = Uint32(j)
                            else:
                                mOut[row_global, Int64(pos)] = j
                        out_seen = out_seen + block_tot
                        base = base + Int32(self.num_threads)
                        pp = Int32(1) - pp

                    if stage_smem:
                        cute.arch.sync_threads()
                        out_row_addr = (mOut.iterator + row_global * Int64(top_k)).toint()
                        if ((out_row_addr & Int64(15)) == Int64(0)) and ((top_k & Int32(3)) == Int32(0)):
                            n_out_v4 = top_k >> Int32(2)
                            oi = tidx
                            while oi < n_out_v4:
                                u0, u1, u2, u3 = ld_shared_v4_u32(
                                    s_cand_u32 + Uint32(oi * Int32(16))
                                )
                                st_global_cs_v4_u32(
                                    out_row_addr + Int64(oi) * Int64(16), u0, u1, u2, u3
                                )
                                oi = oi + Int32(self.num_threads)
                        else:
                            oi = tidx
                            while oi < top_k:
                                mOut[row_global, Int64(oi)] = Int32(s_cand[oi])
                                oi = oi + Int32(self.num_threads)
                else:
                    # Exact identity: out_pos(j) = gt_before(j) + min(eq_before(j), tie_needed)
                    gt_seen = Int32(0)
                    eq_seen = Int32(0)
                    out_seen = Int32(0)
                    vbase = Int32(0)
                    step_v4 = Int32(self.num_threads)
                    pp = Int32(0)
                    while vbase < n_vec4 and out_seen < top_k:
                        vi = vbase + tidx
                        gt0 = Int32(0)
                        gt1 = Int32(0)
                        gt2 = Int32(0)
                        gt3 = Int32(0)
                        eq0 = Int32(0)
                        eq1 = Int32(0)
                        eq2 = Int32(0)
                        eq3 = Int32(0)
                        if vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_cs_v4_f32(addr)
                            u0 = _f32_to_ordered_u32(f0, self.canon_zero)
                            u1 = _f32_to_ordered_u32(f1, self.canon_zero)
                            u2 = _f32_to_ordered_u32(f2, self.canon_zero)
                            u3 = _f32_to_ordered_u32(f3, self.canon_zero)
                            gt0 = Int32(1) if u0 > tau else Int32(0)
                            gt1 = Int32(1) if u1 > tau else Int32(0)
                            gt2 = Int32(1) if u2 > tau else Int32(0)
                            gt3 = Int32(1) if u3 > tau else Int32(0)
                            eq0 = Int32(1) if u0 == tau else Int32(0)
                            eq1 = Int32(1) if u1 == tau else Int32(0)
                            eq2 = Int32(1) if u2 == tau else Int32(0)
                            eq3 = Int32(1) if u3 == tau else Int32(0)
                        my_gt = gt0 + gt1 + gt2 + gt3
                        my_eq = eq0 + eq1 + eq2 + eq3
                        packed = (my_gt << Int32(16)) | my_eq
                        w_scan = packed
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off_p = Int32(0)
                        block_tot_p = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off_p = warp_off_p + wt
                            block_tot_p = block_tot_p + wt
                        if packed != Int32(0):
                            in_warp_p = w_scan - packed
                            gt_cur = gt_seen + (warp_off_p >> Int32(16)) + (in_warp_p >> Int32(16))
                            eq_cur = (
                                eq_seen
                                + (warp_off_p & Int32(0xFFFF))
                                + (in_warp_p & Int32(0xFFFF))
                            )
                            j0 = vi << Int32(2)
                            for rk, gk, ek in (
                                (0, gt0, eq0),
                                (1, gt1, eq1),
                                (2, gt2, eq2),
                                (3, gt3, eq3),
                            ):
                                if gk != Int32(0):
                                    eq_taken = eq_cur if eq_cur < tie_needed else tie_needed
                                    mOut[row_global, Int64(gt_cur + eq_taken)] = j0 + Int32(rk)
                                    gt_cur = gt_cur + Int32(1)
                                elif ek != Int32(0):
                                    if eq_cur < tie_needed:
                                        mOut[row_global, Int64(gt_cur + eq_cur)] = j0 + Int32(rk)
                                    eq_cur = eq_cur + Int32(1)
                        gt_seen = gt_seen + (block_tot_p >> Int32(16))
                        eq_seen = eq_seen + (block_tot_p & Int32(0xFFFF))
                        eq_taken_all = eq_seen if eq_seen < tie_needed else tie_needed
                        out_seen = gt_seen + eq_taken_all
                        vbase = vbase + step_v4
                        pp = Int32(1) - pp

                    base = tail_start
                    while base < n_vis and out_seen < top_k:
                        j = base + tidx
                        my_gt = Int32(0)
                        my_eq = Int32(0)
                        if j < n_vis:
                            u = _f32_to_ordered_u32(mScores[row_local, Int64(j)], self.canon_zero)
                            my_gt = Int32(1) if u > tau else Int32(0)
                            my_eq = Int32(1) if u == tau else Int32(0)
                        packed = (my_gt << Int32(16)) | my_eq
                        w_scan = packed
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = _shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off_p = Int32(0)
                        block_tot_p = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off_p = warp_off_p + wt
                            block_tot_p = block_tot_p + wt
                        if packed != Int32(0):
                            in_warp_p = w_scan - packed
                            gt_cur = gt_seen + (warp_off_p >> Int32(16)) + (in_warp_p >> Int32(16))
                            eq_cur = (
                                eq_seen
                                + (warp_off_p & Int32(0xFFFF))
                                + (in_warp_p & Int32(0xFFFF))
                            )
                            if my_gt != Int32(0):
                                eq_taken = eq_cur if eq_cur < tie_needed else tie_needed
                                mOut[row_global, Int64(gt_cur + eq_taken)] = j
                            elif my_eq != Int32(0) and eq_cur < tie_needed:
                                mOut[row_global, Int64(gt_cur + eq_cur)] = j
                        gt_seen = gt_seen + (block_tot_p >> Int32(16))
                        eq_seen = eq_seen + (block_tot_p & Int32(0xFFFF))
                        eq_taken_all = eq_seen if eq_seen < tie_needed else tie_needed
                        out_seen = gt_seen + eq_taken_all
                        base = base + Int32(self.num_threads)
                        pp = Int32(1) - pp


# ---------------------------------------------------------------------------
# AOT compilation & dispatch helpers
# ---------------------------------------------------------------------------


def _get_contig_score_sm100(block_q: int = 8) -> Any:
    key = ("glm5_indexer_score_contig_sm100_v3", int(block_q))
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_k = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), GLM5_INDEXER_HEAD_DIM),
                (GLM5_INDEXER_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_q = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), GLM5_INDEXER_HEAD_DIM),
                (GLM5_INDEXER_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_w = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), GLM5_INDEXER_HEADS),
                (GLM5_INDEXER_HEADS, 1),
                assumed_align=16,
            )
            fake_i32_1d = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Glm5ScoreContigSm100(block_q=block_q, k_stages=4, acc_stages=2),
                fake_k,
                fake_q,
                fake_w,
                fake_i32_1d,
                fake_i32_1d,
                fake_sc,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float32(0.0),
                Int32(0),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _get_paged_score_sm100(mode: str) -> Any:
    key = ("glm5_indexer_score_paged_sm100_v3", str(mode))
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_k = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), GLM5_INDEXER_HEAD_DIM),
                (GLM5_INDEXER_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_q = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), GLM5_INDEXER_HEAD_DIM),
                (GLM5_INDEXER_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_w = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), GLM5_INDEXER_HEADS),
                (GLM5_INDEXER_HEADS, 1),
                assumed_align=16,
            )
            fake_bt = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_i32_1d = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            if mode == "tma64":
                kernel_obj = _Glm5ScorePagedSm100(
                    use_gather4=False, chunk_h=64, k_stages=5, acc_stages=2
                )
            elif mode == "tma16":
                kernel_obj = _Glm5ScorePagedSm100(
                    use_gather4=False, chunk_h=16, k_stages=5, acc_stages=2
                )
            else:
                kernel_obj = _Glm5ScorePagedSm100(use_gather4=True, k_stages=4, acc_stages=2)
            return cute.compile(
                kernel_obj,
                fake_k,
                fake_q,
                fake_w,
                fake_bt,
                fake_i32_1d,
                fake_i32_1d,
                fake_sc,
                Int32(0),
                Int32(0),
                Int32(16),
                Int32(4),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float32(0.0),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _get_radix_topk_sm100(num_threads: int = 256) -> Any:
    key = ("glm5_indexer_radix_topk_sm100_v4", int(num_threads))
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_nv = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_out = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Glm5RadixTopkSm100(num_threads, canon_zero),
                fake_sc,
                fake_nv,
                fake_out,
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                Int32(0),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _deterministic_topk_torch_fallback(
    scores_slab: torch.Tensor,
    n_vis: torch.Tensor,
    out: torch.Tensor,
    q_start: int,
    m_slab: int,
    top_k: int,
) -> None:
    """Exact deterministic tie-broken Top-K fallback when CuTe DSL is unavailable."""
    device = scores_slab.device
    l_width = int(scores_slab.shape[1])
    if l_width == 0:
        out[q_start : q_start + m_slab].fill_(-1)
        return
    # Canonicalize -0.0 -> +0.0 and pack (ordered_u32_desc, j_asc) into int64 sort key
    nv_slab = n_vis[q_start : q_start + m_slab].clamp(min=0, max=l_width)
    cols = torch.arange(l_width, device=device, dtype=torch.int64)
    vis = cols[None, :] < nv_slab[:, None].to(torch.int64)

    bits = scores_slab.contiguous().view(torch.int32)
    canon = torch.where((bits & 0x7FFFFFFF) == 0, torch.zeros_like(bits), bits)
    s32_ordered = torch.where(canon < 0, (~canon) ^ (-0x80000000), canon)
    # Higher score -> larger key; tie-break smaller j -> larger key ((l_width - 1) - j)
    key = (s32_ordered.to(torch.int64) << 32) | (
        (int(l_width) - 1 - cols[None, :]) & 0xFFFFFFFF
    )
    key = torch.where(vis, key, torch.full_like(key, torch.iinfo(torch.int64).min))

    k_eff = min(top_k, l_width)
    _, idx = torch.topk(key, k_eff, dim=-1, largest=True, sorted=False)
    idx_i32 = idx.to(torch.int32)
    valid_sel = idx_i32 < nv_slab[:, None]
    # Sort valid ascending, placing invalid sentinels at the end
    sort_key = torch.where(valid_sel, idx_i32, torch.full_like(idx_i32, 0x7FFFFFFF))
    sorted_idx, _ = torch.sort(sort_key, dim=-1, descending=False)
    sorted_idx = torch.where(sorted_idx == 0x7FFFFFFF, torch.full_like(sorted_idx, -1), sorted_idx)

    # Short rows (n_vis <= top_k) deterministically select [0..n_vis-1, -1..],
    # immune to uninitialized scores_slab entries when skip_short=True (zero host sync).
    k_iota = torch.arange(k_eff, device=device, dtype=torch.int32)[None, :]
    short_rows = (nv_slab <= top_k)[:, None]
    short_idx = torch.where(k_iota < nv_slab[:, None], k_iota, torch.full_like(k_iota, -1))
    sorted_idx = torch.where(short_rows, short_idx, sorted_idx)

    out_slice = out[q_start : q_start + m_slab]
    if k_eff < top_k:
        out_slice[:, :k_eff].copy_(sorted_idx)
        out_slice[:, k_eff:].fill_(-1)
    else:
        out_slice.copy_(sorted_idx)


def _plan_glm5_contig_slabs(
    t_q: int,
    max_doc_kv: int,
    top_k: int,
    *,
    is_causal_prefix: bool,
    use_sm100_align: bool,
    n_sm: int,
    max_slab_elems: int = _SCORE_SLAB_MAX_ELEMS,
) -> tuple[int, list[tuple[int, int, int]], int]:
    """Plan zero-sync contiguous/packed-varlen indexer slabs without doc-count cutoffs.

    When ``is_causal_prefix`` is True (both single-doc causal and packed varlen with
    ``cu_seqlens_q`` of *any* doc count when ``q_positions is None`` and ``cu_k == cu_q``),
    every query ``q`` satisfies ``n_vis[q] <= min(max_doc_kv, q + 1)``:
    - ``[0, min(t_q, top_k))`` is peeled in O(1) via ``_fill_short_topk_kernel``.
    - ``[top_k, min(t_q, max_doc_kv))`` uses tight triangular strides ``align4(q + m)``.
    - Remaining rows use ``align4(max_doc_kv)`` while per-CTA device kernels skip all
      short rows (``n_vis <= top_k``) and bound K-tiles strictly to each CTA's ``doc_max_nv``.
    """
    short_peel_end = min(t_q, top_k) if is_causal_prefix else 0
    active_slabs: list[tuple[int, int, int]] = []
    max_buf_elems = 0
    kv_cap = max(4, ((max_doc_kv + 3) // 4) * 4)
    sm_wave = max(8, n_sm * 8)

    q_cur = short_peel_end
    while q_cur < t_q:
        rem = t_q - q_cur
        if is_causal_prefix and q_cur < max_doc_kv:
            m_tri = int((-q_cur + math.isqrt(q_cur * q_cur + 4 * max_slab_elems)) // 2)
            m_tri = max(1, min(rem, m_tri))
            if q_cur + m_tri >= max_doc_kv:
                m_max = max(1, min(rem, max_slab_elems // kv_cap))
            else:
                m_max = m_tri
                while m_max > 1 and m_max * max(4, ((q_cur + m_max + 3) // 4) * 4) > max_slab_elems:
                    m_max -= 1
        else:
            m_max = max(1, min(rem, max_slab_elems // kv_cap))

        if m_max < rem:
            if use_sm100_align and m_max >= sm_wave:
                snapped = (m_max // sm_wave) * sm_wave
                # Keep full SM-wave alignment when buffer utilization stays >= 85%; otherwise
                # align to block_q=8 to avoid throwing away ~30% of slab capacity.
                if snapped * 20 >= m_max * 17:
                    m_cur = snapped
                else:
                    m_cur = (m_max // 8) * 8
            else:
                m_cur = (m_max // 8) * 8 if m_max >= 8 else m_max
        else:
            m_cur = rem

        cur_max_kv = min(max_doc_kv, q_cur + m_cur) if is_causal_prefix else max_doc_kv
        cur_kv_stride = max(4, ((cur_max_kv + 3) // 4) * 4)
        while m_cur > 1 and m_cur * cur_kv_stride > max_slab_elems:
            m_cur = max(1, max_slab_elems // cur_kv_stride)
            cur_max_kv = min(max_doc_kv, q_cur + m_cur) if is_causal_prefix else max_doc_kv
            cur_kv_stride = max(4, ((cur_max_kv + 3) // 4) * 4)

        active_slabs.append((q_cur, m_cur, cur_kv_stride))
        elems_cur = m_cur * cur_kv_stride
        if elems_cur > max_buf_elems:
            max_buf_elems = elems_cur
        q_cur += m_cur

    return short_peel_end, active_slabs, max_buf_elems


def _run_radix_topk(
    scores_slab: torch.Tensor,
    n_vis: torch.Tensor,
    out: torch.Tensor,
    q_start: int,
    m_slab: int,
    top_k: int,
    max_n_vis: int = 0,
    *,
    canon_zero: bool = True,
) -> None:
    if m_slab <= 0:
        return
    if _HAS_SM100_CUTE and is_sm100(scores_slab.device):
        n_sm = max(1, sm_count(scores_slab.device))
        num_threads = 512 if m_slab <= n_sm else 256
        fn = _get_radix_topk_sm100(num_threads=num_threads, canon_zero=canon_zero)
        fn(scores_slab, n_vis, out, q_start, m_slab, int(scores_slab.stride(0)), top_k, max_n_vis)
    else:
        _deterministic_topk_torch_fallback(scores_slab, n_vis, out, q_start, m_slab, top_k)


def _next_pow2(x: int) -> int:
    return 1 << (max(1, int(x)) - 1).bit_length()


def _select_contig_slab_q(
    rem_q: int,
    kv_stride: int,
    n_sm: int,
    *,
    use_sm100_cute: bool,
    max_elems: int = _SCORE_SLAB_MAX_ELEMS,
) -> int:
    """Choose L2-resident query slab size aligned to full SM waves for BQ=8 or BQ=4."""
    max_slab_q = max(1, max_elems // max(1, kv_stride))
    if rem_q <= max_slab_q:
        return rem_q
    if use_sm100_cute:
        sm = max(1, int(n_sm))
        wave_bq8 = sm * 8
        wave_bq4 = sm * 4
        if max_slab_q >= wave_bq8:
            return (max_slab_q // wave_bq8) * wave_bq8
        if max_slab_q >= wave_bq4:
            # Align BQ=4 slabs to an exact 1-wave SM grid (e.g. 608->152 CTAs on GB300,
            # avoiding 640->160 CTAs = 152+8 2-wave tail stall at L=32K).
            return (max_slab_q // wave_bq4) * wave_bq4
        if max_slab_q >= 4:
            return (max_slab_q // 4) * 4
        return max_slab_q
    return (max_slab_q // 8) * 8 if max_slab_q >= 8 else max_slab_q


def _select_causal_step_q(
    q0: int,
    t_q: int,
    t_kv: int,
    buf_elems: int,
    default_slab_q: int,
    n_sm: int,
    *,
    use_sm100_cute: bool,
) -> int:
    """Pick the largest wave-aligned causal slab fitting inside ``buf_elems`` (zero extra HBM)."""
    rem_q = t_q - q0
    if not use_sm100_cute or rem_q <= default_slab_q:
        return min(rem_q, default_slab_q)

    def _fits(m: int) -> bool:
        stride = ((min(t_kv, q0 + m) + 3) // 4) * 4
        return m * stride <= buf_elems

    sm = max(1, int(n_sm))
    for wave_unit in (sm * 8, sm * 4):
        if wave_unit > rem_q or not _fits(wave_unit):
            continue
        k = min(rem_q // wave_unit, buf_elems // max(1, wave_unit * max(4, min(t_kv, q0 + wave_unit))))
        k = max(1, k)
        while k > 1 and not _fits(k * wave_unit):
            k -= 1
        while (k + 1) * wave_unit <= rem_q and _fits((k + 1) * wave_unit):
            k += 1
        return k * wave_unit

    return min(rem_q, default_slab_q)


def _validate_common_inputs(
    q: torch.Tensor,
    weights_fp32: torch.Tensor,
    top_k: int | None,
) -> tuple[int, int, int]:
    if not q.is_cuda:
        raise ValueError("GLM-5 indexer requires CUDA tensors")
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [T_q, H_idx, D_idx], got shape {tuple(q.shape)}")
    if q.dtype is not torch.bfloat16:
        raise ValueError(f"q must be bfloat16, got {q.dtype}")
    t_q, h_idx, d_idx = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if weights_fp32.ndim != 2 or tuple(weights_fp32.shape) != (t_q, h_idx):
        raise ValueError(
            f"weights_fp32 must have shape {(t_q, h_idx)}, got {tuple(weights_fp32.shape)}"
        )
    if weights_fp32.dtype is not torch.float32:
        raise ValueError(f"weights_fp32 must be float32, got {weights_fp32.dtype}")
    if weights_fp32.device != q.device:
        raise ValueError("q and weights_fp32 must reside on the same CUDA device")
    if top_k is not None and int(top_k) <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    return t_q, h_idx, d_idx


def _prepare_contig_meta(
    t_q: int,
    t_kv: int,
    device: torch.device,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    q_positions: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.cuda.device(device):
        doc_k_start = torch.empty((t_q,), device=device, dtype=torch.int32)
        n_vis = torch.empty((t_q,), device=device, dtype=torch.int32)
        if t_q == 0:
            return doc_k_start, n_vis

        block_n = 256
        grid = (triton.cdiv(t_q, block_n),)
        has_q_pos = q_positions is not None
        q_pos_arg = q_positions.contiguous() if has_q_pos else doc_k_start

        if cu_seqlens_q is None and cu_seqlens_k is None:
            _prepare_single_doc_meta_kernel[grid](
                q_pos_arg,
                doc_k_start,
                n_vis,
                t_q,
                t_kv,
                HAS_Q_POS=has_q_pos,
                BLOCK_N=block_n,
                num_warps=4,
            )
        else:
            if cu_seqlens_q is None:
                raise ValueError("cu_seqlens_q must be provided whenever cu_seqlens_k is provided")
            cu_q = cu_seqlens_q.contiguous()
            cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.contiguous()
            if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape[0] != cu_k.shape[0] or cu_q.shape[0] < 2:
                raise ValueError(
                    f"cu_seqlens_q and cu_seqlens_k must be 1D of equal length >= 2, "
                    f"got {tuple(cu_q.shape)} and {tuple(cu_k.shape)}"
                )
            if cu_q.device != device or cu_k.device != device:
                raise ValueError("cu_seqlens_q and cu_seqlens_k must reside on q.device")
            num_docs = int(cu_q.shape[0]) - 1
            _prepare_varlen_meta_kernel[grid](
                cu_q,
                cu_k,
                q_pos_arg,
                doc_k_start,
                n_vis,
                t_q,
                num_docs,
                HAS_Q_POS=has_q_pos,
                BLOCK_N=block_n,
                num_warps=4,
            )
    return doc_k_start, n_vis


def _prepare_paged_meta(
    t_q: int,
    batch_size: int,
    max_kv: int,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    req_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = seq_lens.device
    req_id = torch.empty((t_q,), device=device, dtype=torch.int32)
    n_vis = torch.empty((t_q,), device=device, dtype=torch.int32)
    if t_q == 0:
        return req_id, n_vis

    if req_indices is not None:
        if req_indices.ndim != 1 or int(req_indices.shape[0]) != t_q:
            raise ValueError(f"req_indices must have shape ({t_q},), got {tuple(req_indices.shape)}")
        mode = 2
        req_in_arg = req_indices.contiguous()
        cu_q_arg = req_id
    elif cu_seqlens_q is not None:
        if cu_seqlens_q.ndim != 1 or int(cu_seqlens_q.shape[0]) != batch_size + 1:
            raise ValueError(
                f"cu_seqlens_q must have length {batch_size + 1}, got {tuple(cu_seqlens_q.shape)}"
            )
        mode = 3
        req_in_arg = req_id
        cu_q_arg = cu_seqlens_q.contiguous()
    elif t_q == batch_size:
        mode = 0
        req_in_arg = req_id
        cu_q_arg = req_id
    elif batch_size == 1:
        mode = 1
        req_in_arg = req_id
        cu_q_arg = req_id
    else:
        raise ValueError(
            f"Ambiguous paged query-to-request mapping for T_q={t_q} != B={batch_size}; "
            "pass cu_seqlens_q or req_indices"
        )

    has_q_pos = q_positions is not None
    q_pos_arg = q_positions.contiguous() if has_q_pos else req_id
    block_n = 256
    _prepare_paged_meta_kernel[(triton.cdiv(t_q, block_n),)](
        seq_lens.contiguous(),
        q_pos_arg,
        req_in_arg,
        cu_q_arg,
        req_id,
        n_vis,
        t_q,
        batch_size,
        max_kv,
        MODE=mode,
        HAS_Q_POS=has_q_pos,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return req_id, n_vis


def _launch_contig_score_slab(
    q_contig: torch.Tensor,
    k_contig: torch.Tensor,
    w_contig: torch.Tensor,
    doc_k_start: torch.Tensor,
    n_vis: torch.Tensor,
    scores_slab: torch.Tensor,
    *,
    q_start: int,
    m_slab: int,
    t_kv: int,
    h_idx: int,
    d_idx: int,
    top_k: int,
    skip_short: bool,
    sm_scale: float,
) -> None:
    if m_slab <= 0 or t_kv <= 0:
        return
    if (
        _HAS_SM100_CUTE
        and is_sm100(q_contig.device)
        and h_idx == GLM5_INDEXER_HEADS
        and d_idx == GLM5_INDEXER_HEAD_DIM
    ):
        n_sm = max(1, sm_count(q_contig.device))
        max_k_tiles = max(1, (int(scores_slab.shape[1]) + 127) // 128)
        # Prefer BQ=8 (BN=256, 2 epilogue WGs, 2x K-reuse) whenever m_slab fills a wave
        # directly OR via disjoint K-splits on long contexts (e.g., S=32K..131K slabs).
        use_bq8 = m_slab >= n_sm * 8 or (m_slab >= 64 and max_k_tiles >= 16)
        block_q = 8 if use_bq8 else 4
        fn = _get_contig_score_sm100(block_q=block_q)
        grid_x = (m_slab + block_q - 1) // block_q
        if grid_x < n_sm and max_k_tiles >= 8:
            num_k_splits = max(1, min(max_k_tiles // 4, n_sm // max(1, grid_x)))
        else:
            num_k_splits = 1
        fn(
            k_contig,
            q_contig.view(-1, GLM5_INDEXER_HEAD_DIM),
            w_contig,
            doc_k_start,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            grid_x,
            num_k_splits,
        )
    else:
        block_k = 128
        h_pad = max(16, _next_pow2(h_idx))
        d_pad = max(16, _next_pow2(d_idx))
        max_k_tiles = triton.cdiv(int(scores_slab.shape[1]), block_k)
        _glm5_score_contig_triton_kernel[(m_slab, max_k_tiles)](
            k_contig,
            q_contig,
            w_contig,
            doc_k_start,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            t_kv,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            k_contig.stride(0),
            k_contig.stride(1),
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            w_contig.stride(0),
            w_contig.stride(1),
            scores_slab.stride(0),
            H_IDX=h_idx,
            D_IDX=d_idx,
            H_PAD=h_pad,
            D_PAD=d_pad,
            BLOCK_K=block_k,
            num_warps=4,
        )


def _launch_paged_score_slab(
    q_contig: torch.Tensor,
    k_cache: torch.Tensor,
    w_contig: torch.Tensor,
    bt_i32: torch.Tensor,
    req_id: torch.Tensor,
    n_vis: torch.Tensor,
    scores_slab: torch.Tensor,
    *,
    q_start: int,
    m_slab: int,
    block_size: int,
    max_kv: int,
    h_idx: int,
    d_idx: int,
    top_k: int,
    skip_short: bool,
    sm_scale: float,
    implicit_req: bool = False,
) -> None:
    if m_slab <= 0 or max_kv <= 0:
        return
    k_cache_contig_2d = (
        k_cache.stride(2) == 1
        and k_cache.stride(1) == d_idx
        and k_cache.stride(0) == block_size * d_idx
    )
    if (
        _HAS_SM100_CUTE
        and is_sm100(q_contig.device)
        and h_idx == GLM5_INDEXER_HEADS
        and d_idx == GLM5_INDEXER_HEAD_DIM
        and k_cache_contig_2d
    ):
        n_sm = max(1, sm_count(q_contig.device))
        max_tiles = max(1, (max_kv + 127) // 128)
        num_k_splits = max(1, min(max_tiles, n_sm // max(1, m_slab)))
        block_shift = (
            (block_size.bit_length() - 1)
            if (block_size > 0 and (block_size & (block_size - 1)) == 0)
            else -1
        )
        if (block_size % 64) == 0:
            mode = "tma64"
        elif (block_size % 16) == 0:
            mode = "tma16"
        else:
            mode = "gather4"
        fn = _get_paged_score_sm100(mode=mode)
        fn(
            k_cache.view(-1, GLM5_INDEXER_HEAD_DIM),
            q_contig.view(-1, GLM5_INDEXER_HEAD_DIM),
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            block_size,
            block_shift,
            max_kv,
            1 if implicit_req else 0,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            num_k_splits,
        )
    else:
        block_k = 128
        h_pad = max(16, _next_pow2(h_idx))
        d_pad = max(16, _next_pow2(d_idx))
        max_k_tiles = triton.cdiv(max_kv, block_k)
        _glm5_score_paged_triton_kernel[(m_slab, max_k_tiles)](
            k_cache,
            q_contig,
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            block_size,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            w_contig.stride(0),
            w_contig.stride(1),
            bt_i32.stride(0),
            bt_i32.stride(1),
            scores_slab.stride(0),
            H_IDX=h_idx,
            D_IDX=d_idx,
            H_PAD=h_pad,
            D_PAD=d_pad,
            BLOCK_K=block_k,
            num_reqs=int(bt_i32.shape[0]),
            table_width=int(bt_i32.shape[1]),
            num_blocks=int(k_cache.shape[0]),
            num_warps=4,
        )


# ---------------------------------------------------------------------------
# Public API entrypoints
# ---------------------------------------------------------------------------


def glm5_indexer_write_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> torch.Tensor:
    """Write BF16 indexer keys ``k [T, D_idx]`` into paged ``k_cache [num_blocks, block_size, D_idx]``.

    Slots with ``slot_mapping[i] < 0`` (CUDA Graph padding tokens) are skipped safely.
    Uses ``int64`` slot addressing and zero host syncs; returns ``k_cache``.
    """
    if not k.is_cuda or k_cache.device != k.device or slot_mapping.device != k.device:
        raise ValueError("k, k_cache, and slot_mapping must reside on the same CUDA device")
    if k.ndim != 2 or k_cache.ndim != 3 or slot_mapping.ndim != 1:
        raise ValueError(
            f"Expected k [T, D], k_cache [num_blocks, block_size, D], slot_mapping [T]; "
            f"got {tuple(k.shape)}, {tuple(k_cache.shape)}, {tuple(slot_mapping.shape)}"
        )
    if k.dtype is not torch.bfloat16 or k_cache.dtype is not torch.bfloat16:
        raise ValueError(f"k and k_cache must be bfloat16, got {k.dtype} and {k_cache.dtype}")
    if int(k.shape[0]) != int(slot_mapping.shape[0]) or int(k.shape[1]) != int(k_cache.shape[2]):
        raise ValueError(
            f"Incompatible shapes: k={tuple(k.shape)}, k_cache={tuple(k_cache.shape)}, "
            f"slot_mapping={tuple(slot_mapping.shape)}"
        )
    total_tokens = int(k.shape[0])
    if total_tokens == 0:
        return k_cache

    d_idx = int(k.shape[1])
    block_size = int(k_cache.shape[1])
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    block_d = max(16, _next_pow2(d_idx))
    block_r = 16 if (total_tokens >= 32 and d_idx <= 128) else 1
    slot_contig = slot_mapping.contiguous()
    with torch.cuda.device(k.device):
        _glm5_write_k_cache_kernel[(triton.cdiv(total_tokens, block_r),)](
            k,
            k_cache,
            slot_contig,
            total_tokens,
            block_size,
            k.stride(0),
            k.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            D_IDX=d_idx,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            num_blocks=int(k_cache.shape[0]),
            num_warps=4,
        )
    return k_cache


def glm5_can_pack_topk_uint16(max_doc_len: int | None) -> bool:
    """Return True iff in-doc top-k indices fit losslessly in ``uint16`` (``0xFFFF == -1``).

    In-doc key indices lie strictly in ``[0, max_doc_len - 1]`` with ``-1`` sentinels.
    Restricting packing strictly to ``0 <= max_doc_len < 65535`` guarantees every
    valid index is ``<= 65533`` and can never collide with the ``0xFFFF`` sentinel;
    longer documents fall back to ``int32`` automatically.
    """
    if max_doc_len is None:
        return False
    return 0 <= int(max_doc_len) < GLM5_INDEXER_UINT16_MAX_SEQ_LEN


def glm5_pack_topk_indices_uint16(
    topk_indices: torch.Tensor,
    *,
    max_doc_len: int | None,
) -> torch.Tensor:
    """Pack in-doc ``int32`` top-k indices to lossless ``uint16`` when ``max_doc_len < 65535``.

    Maps ``-1`` sentinels to ``0xFFFF`` (``65535``) and preserves every valid index
    ``0 <= j < max_doc_len`` bit-for-bit. When ``max_doc_len is None`` or
    ``max_doc_len >= 65535``, returns ``int32`` unchanged (zero silent truncation).
    """
    if topk_indices.dtype is torch.uint16:
        return topk_indices
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"topk_indices must be int32, int64, or uint16, got {topk_indices.dtype}"
        )
    if not glm5_can_pack_topk_uint16(max_doc_len):
        return (
            topk_indices
            if topk_indices.dtype is torch.int32
            else topk_indices.to(torch.int32)
        )
    numel = int(topk_indices.numel())
    if numel == 0:
        return torch.empty(
            topk_indices.shape, device=topk_indices.device, dtype=torch.uint16
        )
    src = (
        topk_indices
        if (topk_indices.dtype is torch.int32 and topk_indices.is_contiguous())
        else topk_indices.to(torch.int32).contiguous()
    )
    if not src.is_cuda:
        return torch.where(src < 0, GLM5_INDEXER_UINT16_SENTINEL, src).to(torch.uint16)
    out = torch.empty(src.shape, device=src.device, dtype=torch.uint16)
    block = 1024
    with torch.cuda.device(src.device):
        _pack_topk_int32_to_uint16_kernel[(triton.cdiv(numel, block),)](
            src,
            out,
            numel,
            BLOCK=block,
            num_warps=4,
        )
    return out


def glm5_unpack_topk_indices_int32(topk_indices: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint16`` top-k indices (``0xFFFF -> -1``) to ``int32`` (no-op for ``int32``)."""
    if topk_indices.dtype is torch.int32:
        return topk_indices
    if topk_indices.dtype is torch.int64:
        return topk_indices.to(torch.int32)
    if topk_indices.dtype is not torch.uint16:
        raise ValueError(
            f"topk_indices must be int32, uint16, or int64, got {topk_indices.dtype}"
        )
    numel = int(topk_indices.numel())
    if numel == 0:
        return torch.empty(
            topk_indices.shape, device=topk_indices.device, dtype=torch.int32
        )
    src = topk_indices if topk_indices.is_contiguous() else topk_indices.contiguous()
    if not src.is_cuda:
        vals = src.to(torch.int32)
        return torch.where(vals == GLM5_INDEXER_UINT16_SENTINEL, -1, vals)
    out = torch.empty(src.shape, device=src.device, dtype=torch.int32)
    block = 1024
    with torch.cuda.device(src.device):
        _unpack_topk_uint16_to_int32_kernel[(triton.cdiv(numel, block),)](
            src,
            out,
            numel,
            BLOCK=block,
            num_warps=4,
        )
    return out


def glm5_indexer_scores_and_topk_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    top_k: int = GLM5_INDEXER_DEFAULT_TOPK,
    sm_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    return_scores: bool = False,
    *,
    max_seqlen_k: int | None = None,
    pack_uint16: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Compute 0-ULP GLM-5 indexer scores (optional) and canonical ascending Top-K indices.

    Args:
        q: BF16 ``[T_q, H_idx, D_idx]`` (RoPE-applied).
        k: BF16 ``[T_kv, D_idx]`` (or ``[T_kv, 1, D_idx]``).
        weights_fp32: FP32 ``[T_q, H_idx]`` pre-scaled by ``H_idx ** -0.5``.
        top_k: Number of selected key indices per query row (default ``2048``).
        sm_scale: Optional FP32 dot scale; defaults to ``D_idx ** -0.5``.
        cu_seqlens_q: Optional 1D ``[num_docs + 1]`` packed query offsets.
        cu_seqlens_k: Optional 1D ``[num_docs + 1]`` packed key offsets (defaults to
            ``cu_seqlens_q`` when ``cu_seqlens_q`` is set).
        q_positions: Optional 1D ``[T_q]`` in-doc query positions (0-based).
        return_scores: If ``True``, return ``(scores, topk_indices)`` where ``scores`` is
            FP32 ``[T_q, max_doc_kv_len]`` with ``-inf`` at invisible keys. If ``False``
            (default), return ``(None, topk_indices)`` using a bounded slabbed workspace;
            achieves zero host synchronizations when ``max_seqlen_k`` is supplied, on
            single-document inputs, or under CUDA Graph capture. When ``max_seqlen_k`` is
            ``None`` with multiple packed documents outside CUDA Graph capture, falls back
            to a blocking ``max().item()`` host sync (emitting ``glm5_max_seqlen_k_missing_sync``
            degradation telemetry) to bound the slab width.
        max_seqlen_k: Optional known maximum per-document KV length. Production packed
            callers should supply this to guarantee zero host synchronizations.
        pack_uint16: If ``True`` and ``max_doc_kv < 65535``, pack ``topk_indices`` to
            lossless ``torch.uint16`` (``0xFFFF == -1``); otherwise keep ``torch.int32``.

    Returns:
        ``(scores_or_none, topk_indices)`` where ``topk_indices`` has shape ``[T_q, top_k]``
        and dtype ``torch.int32`` (or ``torch.uint16`` when ``pack_uint16=True`` and
        ``max_doc_kv < 65535``).
    """
    t_q, h_idx, d_idx = _validate_common_inputs(q, weights_fp32, top_k)
    if k.ndim == 3 and int(k.shape[1]) == 1:
        k = k.squeeze(1)
    if k.ndim != 2 or int(k.shape[1]) != d_idx:
        raise ValueError(f"k must have shape [T_kv, {d_idx}], got {tuple(k.shape)}")
    if k.dtype is not torch.bfloat16 or k.device != q.device:
        raise ValueError("k must be bfloat16 on q.device")
    if q_positions is not None:
        if q_positions.ndim != 1 or int(q_positions.shape[0]) != t_q or q_positions.device != q.device:
            raise ValueError(f"q_positions must be 1D of length {t_q} on q.device")

    t_kv = int(k.shape[0])
    top_k_i = int(top_k)
    scale = float(d_idx**-0.5 if sm_scale is None else sm_scale)
    device = q.device

    def _finalize_topk(tk: torch.Tensor, max_doc_kv_val: int) -> torch.Tensor:
        if not pack_uint16:
            return tk
        return glm5_pack_topk_indices_uint16(tk, max_doc_len=max_doc_kv_val)

    if t_q == 0:
        scores_empty = (
            torch.empty((0, t_kv), device=device, dtype=torch.float32) if return_scores else None
        )
        max_doc_empty = t_kv if max_seqlen_k is None else min(t_kv, max(0, int(max_seqlen_k)))
        empty_dtype = (
            torch.uint16
            if (pack_uint16 and glm5_can_pack_topk_uint16(max_doc_empty))
            else torch.int32
        )
        return scores_empty, torch.empty((0, top_k_i), device=device, dtype=empty_dtype)
    if t_kv == 0:
        scores_empty = (
            torch.empty((t_q, 0), device=device, dtype=torch.float32) if return_scores else None
        )
        if pack_uint16:
            return scores_empty, torch.full(
                (t_q, top_k_i), GLM5_INDEXER_UINT16_SENTINEL, device=device, dtype=torch.uint16
            )
        return scores_empty, torch.full((t_q, top_k_i), -1, device=device, dtype=torch.int32)

    topk_out = torch.empty((t_q, top_k_i), device=device, dtype=torch.int32)
    is_std_causal = (
        cu_seqlens_q is None and cu_seqlens_k is None and q_positions is None and t_q == t_kv
    )

    with torch.cuda.device(device):
        if (not return_scores) and is_std_causal and t_kv <= top_k_i:
            # Every query has n_vis = row + 1 <= t_kv <= top_k -> direct fill, zero meta/score buffers!
            _fill_short_topk_kernel[(t_q,)](
                topk_out,
                topk_out,
                0,
                t_q,
                top_k_i,
                t_kv,
                topk_out.stride(0),
                CAUSAL_DIRECT=True,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            return None, _finalize_topk(topk_out, t_kv)

        doc_k_start, n_vis = _prepare_contig_meta(
            t_q, t_kv, device, cu_seqlens_q, cu_seqlens_k, q_positions
        )

        if return_scores:
            q_contig = q.contiguous()
            k_contig = k.contiguous()
            w_contig = weights_fp32.contiguous()
            if cu_seqlens_q is None and cu_seqlens_k is None:
                max_doc_kv = t_kv
            else:
                cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
                max_doc_kv = int((cu_k[1:] - cu_k[:-1]).max().item())
            if max_doc_kv <= 0:
                return (
                    torch.empty((t_q, 0), device=device, dtype=torch.float32),
                    _finalize_topk(topk_out.fill_(-1), 0),
                )
            scores_full = torch.full(
                (t_q, max_doc_kv), float("-inf"), device=device, dtype=torch.float32
            )
            _launch_contig_score_slab(
                q_contig,
                k_contig,
                w_contig,
                doc_k_start,
                n_vis,
                scores_full,
                q_start=0,
                m_slab=t_q,
                t_kv=t_kv,
                h_idx=h_idx,
                d_idx=d_idx,
                top_k=top_k_i,
                skip_short=False,
                sm_scale=scale,
            )
            _run_radix_topk(scores_full, n_vis, topk_out, 0, t_q, top_k_i)
            return scores_full, _finalize_topk(topk_out, max_doc_kv)

        # return_scores=False: O(L) <= 208 MiB slabbed workspace (zero host syncs when
        # max_seqlen_k is provided or under CUDA Graph capture; zero doc-count cutoff).
        if max_seqlen_k is not None:
            max_doc_kv = min(t_kv, max(0, int(max_seqlen_k)))
        elif (cu_seqlens_q is not None or cu_seqlens_k is not None) and (
            not torch.cuda.is_current_stream_capturing()
        ):
            cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
            if cu_k.numel() <= 2:
                max_doc_kv = t_kv
            else:
                num_docs_k = int(cu_k.numel()) - 1
                record_degradation(
                    "indexer",
                    "glm5_max_seqlen_k_missing_sync",
                    (
                        f"GLM-5 contiguous indexer omitted max_seqlen_k with {num_docs_k} "
                        f"packed docs; using blocking max().item() sync to bound slab width."
                    ),
                    bucket=f"tq{t_q}",
                    severity="info",
                    t_q=t_q,
                    num_docs=num_docs_k,
                )
                max_doc_kv = min(
                    t_kv,
                    max(0, int((cu_k[1:] - cu_k[:-1]).max().item())),  # host-sync-ok: varlen slab bound when max_seqlen_k omitted outside CUDA Graph capture
                )
        else:
            max_doc_kv = t_kv

        if max_doc_kv <= 0:
            return None, _finalize_topk(topk_out.fill_(-1), 0)
        if max_doc_kv <= top_k_i:
            _fill_short_topk_kernel[(t_q,)](
                n_vis,
                topk_out,
                0,
                t_q,
                top_k_i,
                0,
                topk_out.stride(0),
                CAUSAL_DIRECT=False,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            return None, _finalize_topk(topk_out, max_doc_kv)

        q_contig = q.contiguous()
        k_contig = k.contiguous()
        w_contig = weights_fp32.contiguous()

        use_sm100_align = (
            _HAS_SM100_CUTE
            and is_sm100(device)
            and h_idx == GLM5_INDEXER_HEADS
            and d_idx == GLM5_INDEXER_HEAD_DIM
        )
        n_sm = max(1, sm_count(device)) if use_sm100_align else 1

        # Zero-sync device-backed planning for both single-doc causal and arbitrary-doc-count
        # packed varlen (no cu_seqlens.tolist() host sync, no >64 doc cutoff):
        # _prepare_varlen_meta_kernel has already populated per-token (doc_k_start, n_vis) on GPU
        # via binary search, and per-CTA score/RadixTopk kernels skip every short row (n_vis <= top_k)
        # and bound K-tiles strictly to each CTA's doc_max_nv.
        is_packed_causal = (
            (not is_std_causal)
            and q_positions is None
            and t_q == t_kv
            and cu_seqlens_q is not None
            and (cu_seqlens_k is None or cu_seqlens_k is cu_seqlens_q)
        )
        short_peel_end, active_slabs, max_buf_elems = _plan_glm5_contig_slabs(
            t_q,
            max_doc_kv,
            top_k_i,
            is_causal_prefix=(is_std_causal or is_packed_causal),
            use_sm100_align=use_sm100_align,
            n_sm=n_sm,
        )
        if short_peel_end > 0:
            _fill_short_topk_kernel[(short_peel_end,)](
                n_vis,
                topk_out,
                0,
                short_peel_end,
                top_k_i,
                max_doc_kv,
                topk_out.stride(0),
                CAUSAL_DIRECT=is_std_causal,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )

        if max_buf_elems > 0:
            scores_buf = torch.empty((max_buf_elems,), device=device, dtype=torch.float32)
            for q_cur, m_cur, cur_kv_stride in active_slabs:
                scores_slab = scores_buf[: m_cur * cur_kv_stride].view(m_cur, cur_kv_stride)
                _launch_contig_score_slab(
                    q_contig,
                    k_contig,
                    w_contig,
                    doc_k_start,
                    n_vis,
                    scores_slab,
                    q_start=q_cur,
                    m_slab=m_cur,
                    t_kv=t_kv,
                    h_idx=h_idx,
                    d_idx=d_idx,
                    top_k=top_k_i,
                    skip_short=True,
                    sm_scale=scale,
                )
                _run_radix_topk(scores_slab, n_vis, topk_out, q_cur, m_cur, top_k_i)

    return None, _finalize_topk(topk_out, max_doc_kv)


def _validate_paged_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None,
    *,
    top_k: int | None,
    require_pos_block_size: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Validate paged indexer inputs and return ``(t_q, h_idx, d_idx, batch_size, block_size, max_kv)``."""
    t_q, h_idx, d_idx = _validate_common_inputs(q, weights_fp32, top_k=top_k)
    if k_cache.ndim != 3 or int(k_cache.shape[2]) != d_idx:
        raise ValueError(
            f"k_cache must have shape [num_blocks, block_size, {d_idx}], got {tuple(k_cache.shape)}"
        )
    if k_cache.dtype is not torch.bfloat16 or k_cache.device != q.device:
        raise ValueError("k_cache must be bfloat16 on q.device")
    if block_table.ndim != 2 or block_table.device != q.device:
        raise ValueError("block_table must be 2D [B, max_blocks] on q.device")
    batch_size, max_blocks = int(block_table.shape[0]), int(block_table.shape[1])
    if seq_lens.ndim != 1 or int(seq_lens.shape[0]) != batch_size or seq_lens.device != q.device:
        raise ValueError(f"seq_lens must be 1D of length {batch_size} on q.device")
    if q_positions is not None:
        if q_positions.ndim != 1 or int(q_positions.shape[0]) != t_q or q_positions.device != q.device:
            raise ValueError(f"q_positions must be 1D of length {t_q} on q.device")
    block_size = int(k_cache.shape[1])
    if require_pos_block_size and block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    return t_q, h_idx, d_idx, batch_size, block_size, max_blocks * block_size


def _prepare_paged_buffers_and_meta(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    req_indices: torch.Tensor | None,
    *,
    t_q: int,
    h_idx: int,
    d_idx: int,
    batch_size: int,
    block_size: int,
    max_kv: int,
    allow_short_zero_meta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Normalize paged buffers and build ``(req_id, n_vis, use_zero_meta)`` with zero host sync."""
    q_contig = q if q.is_contiguous() else q.contiguous()
    w_contig = weights_fp32 if weights_fp32.is_contiguous() else weights_fp32.contiguous()
    bt_i32 = (
        block_table
        if (block_table.dtype is torch.int32 and block_table.is_contiguous())
        else block_table.to(torch.int32).contiguous()
    )
    k_cache_contig_2d = (
        k_cache.stride(2) == 1
        and k_cache.stride(1) == d_idx
        and k_cache.stride(0) == block_size * d_idx
    )
    uniform_decode = (
        t_q == batch_size
        and q_positions is None
        and cu_seqlens_q is None
        and req_indices is None
        and seq_lens.dtype is torch.int32
        and seq_lens.is_contiguous()
    )
    use_zero_meta = uniform_decode and (
        allow_short_zero_meta
        or (
            _HAS_SM100_CUTE
            and is_sm100(q.device)
            and h_idx == GLM5_INDEXER_HEADS
            and d_idx == GLM5_INDEXER_HEAD_DIM
            and k_cache_contig_2d
        )
    )
    if use_zero_meta:
        req_id = seq_lens
        n_vis = seq_lens
    else:
        req_id, n_vis = _prepare_paged_meta(
            t_q, batch_size, max_kv, seq_lens, q_positions, cu_seqlens_q, req_indices
        )
    return q_contig, w_contig, bt_i32, req_id, n_vis, use_zero_meta


def glm5_indexer_scores_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    sm_scale: float | None = None,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute dense FP32 ``[T_q, max_blocks * block_size]`` paged indexer scores (moderate lengths).

    Invisible positions ``j >= n_vis(i)`` are filled with ``-inf``. Matches
    :func:`glm5_indexer_scores_and_topk_contiguous` at exact 0-ULP (``diff_bits == 0``).
    """
    t_q, h_idx, d_idx, batch_size, block_size, max_kv = _validate_paged_inputs(
        q, k_cache, weights_fp32, block_table, seq_lens, q_positions, top_k=None
    )
    scale = float(d_idx**-0.5 if sm_scale is None else sm_scale)
    device = q.device

    scores_full = torch.full((t_q, max_kv), float("-inf"), device=device, dtype=torch.float32)
    if t_q == 0 or max_kv == 0:
        return scores_full

    with torch.cuda.device(device):
        q_contig, w_contig, bt_i32, req_id, n_vis, use_zero_meta = _prepare_paged_buffers_and_meta(
            q,
            k_cache,
            weights_fp32,
            block_table,
            seq_lens,
            q_positions,
            cu_seqlens_q,
            req_indices,
            t_q=t_q,
            h_idx=h_idx,
            d_idx=d_idx,
            batch_size=batch_size,
            block_size=block_size,
            max_kv=max_kv,
        )
        _launch_paged_score_slab(
            q_contig,
            k_cache,
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_full,
            q_start=0,
            m_slab=t_q,
            block_size=block_size,
            max_kv=max_kv,
            h_idx=h_idx,
            d_idx=d_idx,
            top_k=1,
            skip_short=False,
            sm_scale=scale,
            implicit_req=use_zero_meta,
        )
    return scores_full


def glm5_indexer_topk_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    top_k: int = GLM5_INDEXER_DEFAULT_TOPK,
    sm_scale: float | None = None,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 0-ULP canonical ascending Top-K indices over paged BF16 ``k_cache``.

    Zero host synchronizations; CUDA Graph capture and changed-input replay safe;
    bounded ``<= 80 MiB`` score workspace.

    Args:
        q: BF16 ``[T_q, H_idx, D_idx]``.
        k_cache: BF16 ``[num_blocks, block_size, D_idx]``.
        weights_fp32: FP32 ``[T_q, H_idx]``.
        block_table: ``int32``/``int64`` ``[B, max_blocks]``.
        seq_lens: ``int32``/``int64`` ``[B]``.
        q_positions: Optional ``[T_q]`` 0-based in-request query positions. Defaults to
            ``seq_lens[b] - 1`` when ``T_q == B`` (decode) or aligned suffix when ``B == 1``
            / ``cu_seqlens_q`` is provided.
        top_k: Number of selected keys per query row (default ``2048``).
        sm_scale: Optional FP32 dot scale; defaults to ``D_idx ** -0.5``.
        cu_seqlens_q: Optional ``[B + 1]`` query boundaries for multi-request paged prefill.
        req_indices: Optional ``[T_q]`` explicit request ID per query row.

    Returns:
        ``topk_indices`` of shape ``[T_q, top_k]`` (``torch.int32``), canonical ascending
        valid in-request key indices followed by ``-1`` sentinels.
    """
    t_q, h_idx, d_idx, batch_size, block_size, max_kv = _validate_paged_inputs(
        q,
        k_cache,
        weights_fp32,
        block_table,
        seq_lens,
        q_positions,
        top_k=top_k,
        require_pos_block_size=True,
    )
    top_k_i = int(top_k)
    scale = float(d_idx**-0.5 if sm_scale is None else sm_scale)
    device = q.device

    topk_out = torch.empty((t_q, top_k_i), device=device, dtype=torch.int32)
    if t_q == 0:
        return topk_out
    if max_kv == 0:
        return topk_out.fill_(-1)

    with torch.cuda.device(device):
        q_contig, w_contig, bt_i32, req_id, n_vis, use_zero_meta = _prepare_paged_buffers_and_meta(
            q,
            k_cache,
            weights_fp32,
            block_table,
            seq_lens,
            q_positions,
            cu_seqlens_q,
            req_indices,
            t_q=t_q,
            h_idx=h_idx,
            d_idx=d_idx,
            batch_size=batch_size,
            block_size=block_size,
            max_kv=max_kv,
            allow_short_zero_meta=(max_kv <= top_k_i),
        )

        if max_kv <= top_k_i:
            _fill_short_topk_kernel[(t_q,)](
                n_vis,
                topk_out,
                0,
                t_q,
                top_k_i,
                max_kv if use_zero_meta else 0,
                topk_out.stride(0),
                CAUSAL_DIRECT=False,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            return topk_out

        kv_stride = ((max_kv + 3) // 4) * 4
        slab_q = max(1, min(t_q, _SCORE_SLAB_MAX_ELEMS // max(1, kv_stride)))
        scores_buf = torch.empty((slab_q * kv_stride,), device=device, dtype=torch.float32)

        q0 = 0
        while q0 < t_q:
            q1 = min(t_q, q0 + slab_q)
            m_cur = q1 - q0
            scores_slab = scores_buf[: m_cur * kv_stride].view(m_cur, kv_stride)
            _launch_paged_score_slab(
                q_contig,
                k_cache,
                w_contig,
                bt_i32,
                req_id,
                n_vis,
                scores_slab,
                q_start=q0,
                m_slab=m_cur,
                block_size=block_size,
                max_kv=max_kv,
                h_idx=h_idx,
                d_idx=d_idx,
                top_k=top_k_i,
                skip_short=True,
                sm_scale=scale,
                implicit_req=use_zero_meta,
            )
            _run_radix_topk(
                scores_slab,
                n_vis,
                topk_out,
                q0,
                m_cur,
                top_k_i,
                max_n_vis=max_kv if use_zero_meta else 0,
            )
            q0 = q1

    return topk_out


__all__ = [
    "GLM5_INDEXER_DEFAULT_TOPK",
    "GLM5_INDEXER_HEAD_DIM",
    "GLM5_INDEXER_HEADS",
    "GLM5_INDEXER_UINT16_MAX_SEQ_LEN",
    "GLM5_INDEXER_UINT16_SENTINEL",
    "glm5_can_pack_topk_uint16",
    "glm5_indexer_scores_and_topk_contiguous",
    "glm5_indexer_scores_paged",
    "glm5_indexer_topk_paged",
    "glm5_indexer_write_k_cache",
    "glm5_pack_topk_indices_uint16",
    "glm5_unpack_topk_indices_int32",
]
