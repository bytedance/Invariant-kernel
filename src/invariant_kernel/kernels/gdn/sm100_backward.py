# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native SM100 CuTe + Triton backward for Qwen3.5 / Qwen3.8 Gated Delta Net (GDN).

Replaces the 16-launch external FLA backward chain on SM100/B200 with a self-contained VJP
(zero ``tilelang`` or external checkout dependency in ``golden``):
1. Native SM100 CuTe DSL core kernels in :mod:`invariant_kernel.kernels.gdn.cute_bwd`:
   - ``cute_kkt_solve_64_sm100``: diagonal-conjugation ungated KKT inverse
     ``A_r = (I + StrictLower(diag(beta) K K^T))^{-1}``, sharing ``K K^T`` across GQA head groups.
   - ``cute_recompute_h_sm100``: ``tcgen05`` forward chunk-boundary state scan.
   - ``cute_fused_gdr_bwd_sm100``: warp-specialized ``tcgen05`` reverse recurrence holding ``dSt``
     on-chip, with fused GQA-grouped Q/K reduction + L2-norm backward when occupancy allows.
2. Wave-aligned B200 intra-card chunk parallelism (``plan_intra_cp_bwd``, backward only; forward
   stays strict 0-ULP ``P == D == F``) with gate-driven bidirectional warmup and exact affine
   transition matrix ``(M_p, h_p)`` fallback for slow-decay heads.
3. Deterministic Triton prep and epilogue kernels (L2-norm forward/backward, gate cumsum,
   chunk-parallel reverse-cumsum + gate/beta backward, zero ``atomicAdd``, 0-ULP changed-input
   CUDA Graph replay).

Off-SM100 GPUs (e.g. SM90/H100) bypass this module in :mod:`fla_backward` and run the pinned
external FLA backward directly.

Algorithmic formulation of the ungated conjugation, fused reverse recurrence, and affine intra-CP
state correction follows the MIT-licensed FlashQLA design (QwenLM/FlashQLA).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math

import numpy as np
import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count as _arch_sm_count

_CHUNK_SIZE = 64
_HEAD_DIM = 128
_WARMUP_THRESHOLD = tl.constexpr(-10.0)
_CP_PLAN_CACHE: OrderedDict = OrderedDict()
_CP_PLAN_CACHE_MAX = 64


@dataclass(frozen=True)
class IntraCPPlan:
    """Immutable host + device partition schedule for a packed or single-sequence batch."""

    is_intra: bool
    n_seq: int
    n_part: int
    n_total_chunks: int
    lcp_chunks: int
    cp_cu: torch.Tensor              # [n_part + 1] int32 on device
    chunk_indices: torch.Tensor      # [n_total_chunks, 2] int32 (part_id, local_chunk_id) on device
    cp_chunk_offsets: torch.Tensor   # [n_part + 1] int64 flat chunk start per partition on device
    ht_mask_fwd: torch.Tensor | None  # [n_part] bool on device (only if is_intra)
    ht_mask_bwd: torch.Tensor | None  # [n_part] bool on device (only if is_intra)
    seq_map_r2c: torch.Tensor | None  # [n_seq + 1] int32 on device (only if is_intra)


def _sm_count(device: torch.device) -> int:
    # Fall back to 148 for CPU analytical planner unit tests when CUDA is unavailable.
    return _arch_sm_count(device) or 148


def choose_intra_cp_chunks(
    lens: tuple[int, ...],
    num_heads: int,
    sm_count: int | None = None,
    num_kv_heads: int | None = None,
) -> int | None:
    """Select wave-aligned chunks-per-partition ``s`` on SM100, or ``None`` when no-CP is faster."""
    if sm_count is None:
        sm_count = _arch_sm_count() or 148
    if not lens:
        return None
    seq_chunks = tuple((L + _CHUNK_SIZE - 1) // _CHUNK_SIZE for L in lens)
    max_c = max(seq_chunks)
    if max_c < 32:
        return None

    total_c = sum(seq_chunks)
    hg = num_kv_heads if (num_kv_heads is not None and 0 < num_kv_heads < num_heads) else num_heads
    rep = num_heads // hg if hg < num_heads else 1
    # Standalone _qk_group_reduce_l2norm_bwd_kernel HBM cost (~0.30 us/chunk at H=32, ~0.37 at H=48)
    l2b_us = total_c * (0.16 + 0.0044 * num_heads) if rep > 1 else 0.0

    # Analytical B200 wave cost (us) calibrated to SM100 CuTe prepare_h (~1.8 us/cw) +
    # fused_bwd (~9.0 us/cw) + standalone qk_reduce_l2norm_bwd when ungrouped.
    def _nocp_cost() -> float:
        waves = math.ceil((len(seq_chunks) * num_heads) / sm_count)
        return 12.0 + waves * max_c * 10.8 + l2b_us

    best_s: int | None = None
    best_cost = _nocp_cost() * 0.93  # require >= 7% predicted win to amortize CP state buffers

    seen_s: set[int] = set()
    # Include both value-head wave targets and KV-head grouped wave targets (1 wave of n_part * Hg).
    target_parts_set: set[int] = set()
    for target_waves in (1, 2, 3, 4):
        target_parts_set.add(max(1, (target_waves * sm_count) // num_heads))
    if rep > 1:
        target_parts_set.add(max(1, sm_count // hg))

    for target_parts in sorted(target_parts_set):
        if target_parts <= len(seq_chunks):
            continue
        # Distribute target_parts across sequences proportionally to chunk counts.
        s_cand = max(8, math.ceil(total_c / target_parts))
        for s in (s_cand, max(8, s_cand - 1), s_cand + 1):
            if s in seen_s or s >= max_c:
                continue
            seen_s.add(s)
            part_counts = [max(1, math.ceil(c / s)) for c in seq_chunks]
            n_part = sum(part_counts)
            if n_part <= len(seq_chunks):
                continue
            waves_h = math.ceil((n_part * num_heads) / sm_count)
            max_part_c = min(s, max_c)
            warm_c = min(2, max_part_c)
            max_parts_one_seq = max(part_counts)
            # When n_part * Hg fills >= 75% of SMs, grouped_qk fused_bwd runs n_part * Hg CTAs
            # across rep passes and eliminates standalone qk_reduce_l2norm_bwd completely.
            is_grouped = rep > 1 and (n_part * hg >= (sm_count * 3) // 4)
            if is_grouped:
                fb_waves = math.ceil((n_part * hg) / sm_count) * rep
                fb_cost = fb_waves * max_part_c * 9.0
            else:
                fb_cost = waves_h * max_part_c * 9.0 + l2b_us
            rh_cost = waves_h * max_part_c * 1.8
            cp_cost = (
                35.0
                + math.ceil((n_part * num_heads * 2) / sm_count) * warm_c * 14.0
                + math.ceil((len(seq_chunks) * num_heads) / sm_count) * max_parts_one_seq * 8.0
            )
            cost = cp_cost + rh_cost + fb_cost
            if cost < best_cost:
                best_cost = cost
                best_s = s
    return best_s


def _build_intra_cp_plan_from_bounds(
    raw_cu: tuple[int, ...],
    num_heads: int,
    device: torch.device,
    sm_count: int,
    num_kv_heads: int | None = None,
) -> IntraCPPlan:
    n_seq = len(raw_cu) - 1
    lens = tuple(raw_cu[i + 1] - raw_cu[i] for i in range(n_seq))
    lcp = choose_intra_cp_chunks(lens, num_heads, sm_count, num_kv_heads=num_kv_heads)

    if lcp is not None:
        cp_cu_list: list[int] = []
        ht_fwd_list: list[bool] = []
        ht_bwd_list: list[bool] = []
        seq_map_list: list[int] = [0]
        step = lcp * _CHUNK_SIZE
        for si in range(n_seq):
            s0, s1 = raw_cu[si], raw_cu[si + 1]
            n_ch = (s1 - s0 + _CHUNK_SIZE - 1) // _CHUNK_SIZE
            if n_ch > lcp:
                first = True
                pos = s0
                while pos < s1:
                    cp_cu_list.append(pos)
                    ht_fwd_list.append(False)
                    ht_bwd_list.append(first)
                    first = False
                    pos += step
                ht_fwd_list[-1] = True
            else:
                cp_cu_list.append(s0)
                ht_fwd_list.append(True)
                ht_bwd_list.append(True)
            seq_map_list.append(len(cp_cu_list))
        cp_cu_list.append(raw_cu[-1])
        is_intra = len(cp_cu_list) - 1 > n_seq
    else:
        is_intra = False

    if not is_intra:
        cp_cu_list = list(raw_cu)
        lcp_val = max(((L + _CHUNK_SIZE - 1) // _CHUNK_SIZE for L in lens), default=1)
    else:
        lcp_val = int(lcp)

    n_part = len(cp_cu_list) - 1
    part_nb = np.asarray(
        [(cp_cu_list[p + 1] - cp_cu_list[p] + _CHUNK_SIZE - 1) // _CHUNK_SIZE for p in range(n_part)],
        dtype=np.int64,
    )
    n_total_chunks = int(part_nb.sum())
    if n_total_chunks > 0:
        starts = np.cumsum(part_nb) - part_nb
        p_ids = np.repeat(np.arange(n_part, dtype=np.int32), part_nb)
        c_ids = (np.arange(n_total_chunks, dtype=np.int64) - np.repeat(starts, part_nb)).astype(np.int32)
        chunk_idx_np = np.stack([p_ids, c_ids], axis=1)
        offsets_np = np.concatenate([[0], np.cumsum(part_nb)]).astype(np.int64)
    else:
        chunk_idx_np = np.zeros((0, 2), dtype=np.int32)
        offsets_np = np.zeros((n_part + 1,), dtype=np.int64)

    capturing = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        if capturing:
            t = t.pin_memory()
        return t.to(device=device, non_blocking=True)

    cp_cu_t = _to_dev(np.asarray(cp_cu_list, dtype=np.int32))
    chunk_indices_t = _to_dev(chunk_idx_np)
    cp_offsets_t = _to_dev(offsets_np)

    if is_intra:
        ht_fwd_t = _to_dev(np.asarray(ht_fwd_list, dtype=np.bool_))
        ht_bwd_t = _to_dev(np.asarray(ht_bwd_list, dtype=np.bool_))
        seq_map_t = _to_dev(np.asarray(seq_map_list, dtype=np.int32))
    else:
        ht_fwd_t = None
        ht_bwd_t = None
        seq_map_t = None

    return IntraCPPlan(
        is_intra=is_intra,
        n_seq=n_seq,
        n_part=n_part,
        n_total_chunks=n_total_chunks,
        lcp_chunks=lcp_val,
        cp_cu=cp_cu_t,
        chunk_indices=chunk_indices_t,
        cp_chunk_offsets=cp_offsets_t,
        ht_mask_fwd=ht_fwd_t,
        ht_mask_bwd=ht_bwd_t,
        seq_map_r2c=seq_map_t,
    )


def plan_intra_cp_bwd(
    cu_seqlens: torch.Tensor | None,
    total_tokens: int,
    num_heads: int,
    device: torch.device,
    *,
    batch_size: int = 1,
    num_kv_heads: int | None = None,
) -> IntraCPPlan:
    """Memoized CUDA-Graph-safe partition planner."""
    sm_count = _sm_count(device)
    capturing = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    if cu_seqlens is None:
        b = int(batch_size)
        if b > 1:
            t_per_b = int(total_tokens) // b
            key = ("batched", b, t_per_b, int(num_heads), num_kv_heads, str(device), sm_count)
            bounds = tuple(range(0, int(total_tokens) + 1, t_per_b))
        else:
            key = ("single", int(total_tokens), int(num_heads), num_kv_heads, str(device), sm_count)
            bounds = (0, int(total_tokens))
        hit = _CP_PLAN_CACHE.get(key)
        if hit is not None:
            _CP_PLAN_CACHE.move_to_end(key)
            return hit[1]
        plan = _build_intra_cp_plan_from_bounds(bounds, num_heads, device, sm_count, num_kv_heads=num_kv_heads)
        if not capturing:
            _CP_PLAN_CACHE[key] = (None, plan)
            if len(_CP_PLAN_CACHE) > _CP_PLAN_CACHE_MAX:
                _CP_PLAN_CACHE.popitem(last=False)
        return plan

    try:
        ver = cu_seqlens._version
    except RuntimeError:
        ver = None
    key = ("cu", id(cu_seqlens), ver, int(total_tokens), int(num_heads), num_kv_heads, str(device), sm_count)
    hit = _CP_PLAN_CACHE.get(key)
    if hit is not None:
        _CP_PLAN_CACHE.move_to_end(key)
        return hit[1]

    if capturing:
        # Cold capture fallback without host sync when single-sequence [0, T] is passed.
        if cu_seqlens.numel() == 2:
            return _build_intra_cp_plan_from_bounds(
                (0, int(total_tokens)), num_heads, device, sm_count, num_kv_heads=num_kv_heads
            )
        raise RuntimeError(
            "SM100 GDN backward requires one warmup call before CUDA Graph capture on packed cu_seqlens"
        )

    raw_cu = tuple(int(x) for x in cu_seqlens.tolist())
    plan = _build_intra_cp_plan_from_bounds(raw_cu, num_heads, device, sm_count, num_kv_heads=num_kv_heads)
    if ver is not None:
        _CP_PLAN_CACHE[key] = (cu_seqlens, plan)
        if len(_CP_PLAN_CACHE) > _CP_PLAN_CACHE_MAX:
            _CP_PLAN_CACHE.popitem(last=False)
    return plan


# ============================================================================
# 1. Forward Prep Kernels (L2Norm + Gate Cumsum)
# ============================================================================


@triton.jit(do_not_specialize=["n_rows", "stride_q_t", "stride_k_t"])
def _qk_l2norm_fwd_rstd_d128_kernel(
    q_ptr,
    k_ptr,
    qn_ptr,
    kn_ptr,
    qr_ptr,
    kr_ptr,
    n_rows,
    stride_q_t,
    stride_k_t,
    Hg: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    is_k = tl.program_id(1) == 1
    col = tl.arange(0, 128)
    mask = row < n_rows
    off_2d = row[:, None] * 128 + col[None, :]
    tok = row // Hg
    ih = row - tok * Hg

    if is_k:
        stride_k_i64 = stride_k_t + tl.zeros((), dtype=tl.int64)
        in_off = tok[:, None] * stride_k_i64 + ih[:, None] * 128 + col[None, :]
        x = tl.load(k_ptr + in_off, mask=mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) + 1e-6)
        y = x * rstd[:, None]
        tl.store(kn_ptr + off_2d, y.to(kn_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(kr_ptr + row, rstd, mask=mask)
    else:
        stride_q_i64 = stride_q_t + tl.zeros((), dtype=tl.int64)
        in_off = tok[:, None] * stride_q_i64 + ih[:, None] * 128 + col[None, :]
        x = tl.load(q_ptr + in_off, mask=mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) + 1e-6)
        y = x * rstd[:, None]
        tl.store(qn_ptr + off_2d, y.to(qn_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(qr_ptr + row, rstd, mask=mask)


@triton.jit
def _gate_cumsum_beta_fwd_kernel(
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_cs_ptr,
    beta_ptr,
    cu_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_p = tl.load(chunk_indices_ptr + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices_ptr + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_ptr + i_p).to(tl.int64)
    eos = tl.load(cu_ptr + i_p + 1).to(tl.int64)
    c0 = bos + i_t * 64

    offs_t = tl.arange(0, 64).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
    tok = c0 + offs_t
    mask_t = tok < eos
    mask_h = offs_h < H
    mask = mask_t[:, None] & mask_h[None, :]
    idx = tok[:, None] * H + offs_h[None, :]

    av = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    al = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
    db = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]

    x = av + db
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g_raw = tl.where(mask, -tl.exp(al) * softplus, 0.0)
    g_cs = tl.cumsum(g_raw, axis=0)
    beta = tl.sigmoid(bv)

    tl.store(g_cs_ptr + idx, g_cs, mask=mask)
    tl.store(beta_ptr + idx, beta.to(beta_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _chunk_cumsum_fwd_kernel(
    g_ptr,
    g_cs_ptr,
    cu_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_p = tl.load(chunk_indices_ptr + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices_ptr + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_ptr + i_p).to(tl.int64)
    eos = tl.load(cu_ptr + i_p + 1).to(tl.int64)
    c0 = bos + i_t * 64

    offs_t = tl.arange(0, 64).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
    tok = c0 + offs_t
    mask = (tok[:, None] < eos) & (offs_h[None, :] < H)
    idx = tok[:, None] * H + offs_h[None, :]

    gv = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g_cs = tl.cumsum(gv, axis=0)
    tl.store(g_cs_ptr + idx, g_cs, mask=mask)


# ============================================================================
# 2. Intra-Card Chunk Parallelism (CP) Warmup & Affine State Correction Kernels
# ============================================================================


@triton.jit
def _warmup_chunks_bidi_kernel(
    g_cs_ptr,
    cp_cu_ptr,
    ht_mask_fwd_ptr,
    ht_mask_bwd_ptr,
    n_warm_h_ptr,
    n_warm_bwd_ptr,
    fb_fwd_ptr,
    fb_bwd_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    ps = tl.load(cp_cu_ptr + p).to(tl.int64)
    pe = tl.load(cp_cu_ptr + p + 1).to(tl.int64)
    ni = tl.cdiv(pe - ps, 64)

    offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
    mask_h = offs_h < H
    skip_fwd = tl.load(ht_mask_fwd_ptr + p)
    skip_bwd = tl.load(ht_mask_bwd_ptr + p)

    nw_f = tl.zeros([BLOCK_H], dtype=tl.int32)
    fb_f = offs_h < 0
    if not skip_fwd:
        csum_f = tl.zeros([BLOCK_H], dtype=tl.float32)
        nw_f = tl.zeros([BLOCK_H], dtype=tl.int32) + ni.to(tl.int32)
        fb_f = mask_h
        i_s = tl.full([], 0, dtype=tl.int64)
        while (i_s < ni) & (tl.sum(fb_f.to(tl.int32), axis=0) > 0):
            tok = pe - i_s * 64 - 1
            gv = tl.load(g_cs_ptr + tok * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            csum_f = csum_f + gv
            hit = (csum_f < _WARMUP_THRESHOLD) & fb_f
            nw_f = tl.where(hit, (i_s + 1).to(tl.int32), nw_f)
            fb_f = tl.where(hit, False, fb_f)
            i_s += 1

    nw_b = tl.zeros([BLOCK_H], dtype=tl.int32)
    fb_b = offs_h < 0
    if not skip_bwd:
        csum_b = tl.zeros([BLOCK_H], dtype=tl.float32)
        nw_b = tl.zeros([BLOCK_H], dtype=tl.int32) + ni.to(tl.int32)
        fb_b = mask_h
        i_s = tl.full([], 0, dtype=tl.int64)
        while (i_s < ni) & (tl.sum(fb_b.to(tl.int32), axis=0) > 0):
            tok = tl.minimum(pe - 1, ps + (i_s + 1) * 64 - 1)
            gv = tl.load(g_cs_ptr + tok * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            csum_b = csum_b + gv
            hit = (csum_b < _WARMUP_THRESHOLD) & fb_b
            nw_b = tl.where(hit, (i_s + 1).to(tl.int32), nw_b)
            fb_b = tl.where(hit, False, fb_b)
            i_s += 1

    # prepare_h_cp needs full ni chunks only when fb_b requires M_p; otherwise only nw_f chunks
    # (0 on the last partition where ht_mask_fwd=True and fb_b=False).
    nw_h = tl.where(fb_b, ni.to(tl.int32), nw_f)
    out_off = p * H + offs_h
    tl.store(n_warm_h_ptr + out_off, nw_h, mask=mask_h)
    tl.store(n_warm_bwd_ptr + out_off, nw_b, mask=mask_h)
    tl.store(fb_fwd_ptr + out_off, fb_f, mask=mask_h)
    tl.store(fb_bwd_ptr + out_off, fb_b, mask=mask_h)


@triton.jit(do_not_specialize=["v_stride"])
def _prepare_h_cp_kernel(
    k_ptr,
    v_ptr,
    A_ptr,
    g_cs_ptr,
    beta_ptr,
    cp_cu_ptr,
    n_warm_h_ptr,
    fb_fwd_ptr,
    fb_bwd_ptr,
    ht_buf_ptr,
    mt_buf_ptr,
    v_stride,
    Hg: tl.constexpr,
    H: tl.constexpr,
):
    job = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    p = job // H
    i_hv = job % H
    i_hg = i_hv // (H // Hg)

    idx_ph = p * H + i_hv
    nw = tl.load(n_warm_h_ptr + idx_ph).to(tl.int64)
    calc_m = tl.load(fb_fwd_ptr + idx_ph) | tl.load(fb_bwd_ptr + idx_ph)
    if (nw == 0) & (~calc_m):
        return

    ps = tl.load(cp_cu_ptr + p).to(tl.int64)
    pe = tl.load(cp_cu_ptr + p + 1).to(tl.int64)
    ni_full = tl.cdiv(pe - ps, 64)
    start = tl.where(nw < ni_full, tl.maximum(ps, pe - nw * 64), ps)
    n_steps = tl.cdiv(pe - start, 64)

    offs_t = tl.arange(0, 64)
    offs_k = tl.arange(0, 128)
    offs_v = i_v * 64 + tl.arange(0, 64)
    S = tl.zeros([128, 64], dtype=tl.float32)
    M = tl.where(offs_k[:, None] == offs_v[None, :], 1.0, 0.0)
    g_prod = 0.0

    v_stride_i64 = v_stride + tl.zeros((), dtype=tl.int64)
    a_stride = H * 64

    for ci in range(n_steps):
        c0 = start + ci.to(tl.int64) * 64
        Lc = tl.minimum(64, pe - c0)
        mask_t = offs_t < Lc
        tok = c0 + offs_t.to(tl.int64)

        kc = tl.load(
            k_ptr + (tok * Hg + i_hg)[:, None] * 128 + offs_k[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        vc = tl.load(
            v_ptr + tok[:, None] * v_stride_i64 + i_hv * 128 + offs_v[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        ac = tl.load(
            A_ptr + tok[:, None] * a_stride + i_hv * 64 + offs_t[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        last_tok = c0 + Lc - 1
        g_end = tl.load(g_cs_ptr + last_tok * H + i_hv).to(tl.float32)
        gc = tl.load(g_cs_ptr + tok * H + i_hv, mask=mask_t, other=g_end).to(tl.float32)
        bc = tl.load(beta_ptr + tok * H + i_hv, mask=mask_t, other=0.0).to(tl.float32)

        X = (-bc[:, None] * tl.dot(tl.trans(ac), kc)).to(tl.bfloat16)
        U = tl.dot(kc, S.to(tl.bfloat16))
        g_last = tl.exp(g_end)
        g_rev = tl.exp(g_end - gc)
        Y = (g_last * U - g_rev[:, None] * vc).to(tl.bfloat16)
        S = tl.dot(tl.trans(X), Y, acc=g_last * S)

        if calc_m:
            g_prod = g_prod + g_end
            Z = tl.dot(kc, M.to(tl.bfloat16)).to(tl.bfloat16)
            M = tl.dot(tl.trans(X), Z, acc=M)

    mat_off = idx_ph * 16384 + offs_k[:, None] * 128 + offs_v[None, :]
    tl.store(ht_buf_ptr + mat_off, S.to(tl.bfloat16))
    if calc_m:
        tl.store(mt_buf_ptr + mat_off, (tl.exp(g_prod) * M).to(tl.bfloat16))


@triton.jit
def _prepare_dh_cp_kernel(
    q_ptr,
    k_ptr,
    A_ptr,
    do_ptr,
    g_cs_ptr,
    beta_ptr,
    cp_cu_ptr,
    n_warm_bwd_ptr,
    dh_buf_ptr,
    scale,
    Hg: tl.constexpr,
    H: tl.constexpr,
):
    job = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    p = job // H
    i_hv = job % H
    i_hg = i_hv // (H // Hg)

    idx_ph = p * H + i_hv
    nw = tl.load(n_warm_bwd_ptr + idx_ph).to(tl.int64)
    if nw == 0:
        return

    ps = tl.load(cp_cu_ptr + p).to(tl.int64)
    pe = tl.load(cp_cu_ptr + p + 1).to(tl.int64)

    offs_t = tl.arange(0, 64)
    offs_k = tl.arange(0, 128)
    offs_v = i_v * 64 + tl.arange(0, 64)
    tril_inc = offs_t[:, None] >= offs_t[None, :]
    dS = tl.zeros([128, 64], dtype=tl.float32)

    v_stride = H * 128
    a_stride = H * 64

    for i_s in range(nw):
        ci = nw - 1 - i_s
        c0 = ps + ci * 64
        Lc = tl.minimum(64, pe - c0)
        mask_t = offs_t < Lc
        tok = c0 + offs_t.to(tl.int64)

        qc = tl.load(
            q_ptr + (tok * Hg + i_hg)[:, None] * 128 + offs_k[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        kc = tl.load(
            k_ptr + (tok * Hg + i_hg)[:, None] * 128 + offs_k[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        ac = tl.load(
            A_ptr + tok[:, None] * a_stride + i_hv * 64 + offs_t[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        doc = tl.load(
            do_ptr + tok[:, None] * v_stride + i_hv * 128 + offs_v[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        last_tok = c0 + Lc - 1
        g_end = tl.load(g_cs_ptr + last_tok * H + i_hv).to(tl.float32)
        gc = tl.load(g_cs_ptr + tok * H + i_hv, mask=mask_t, other=g_end).to(tl.float32)
        bc = tl.load(beta_ptr + tok * H + i_hv, mask=mask_t, other=0.0).to(tl.float32)

        g_exp = tl.exp(gc)
        g_last = tl.exp(g_end)
        P_mat = tl.dot(qc, tl.trans(kc))
        PL = tl.where(tril_inc, -P_mat, 0.0).to(tl.bfloat16)
        Ab = (ac.to(tl.float32) * bc[None, :]).to(tl.bfloat16)
        X = tl.dot(Ab, kc).to(tl.bfloat16)
        R = tl.dot(PL, X, acc=qc.to(tl.float32))
        Rg = (R * (scale * g_exp)[:, None]).to(tl.bfloat16)
        Y = tl.dot(kc, dS.to(tl.bfloat16))
        Yg = (-g_last * Y).to(tl.bfloat16)
        dS = tl.dot(tl.trans(X), Yg, acc=tl.dot(tl.trans(Rg), doc, acc=g_last * dS))

    mat_off = idx_ph * 16384 + offs_k[:, None] * 128 + offs_v[None, :]
    tl.store(dh_buf_ptr + mat_off, dS.to(tl.bfloat16))


@triton.jit
def _correct_states_kernel(
    state_buf_ptr,
    mt_buf_ptr,
    fb_ptr,
    seq_map_ptr,
    init_state_ptr,
    out_ptr,
    H: tl.constexpr,
    IS_REVERSE: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
):
    job = tl.program_id(0).to(tl.int64)
    raw_i = job // H
    i_hv = job % H

    p0 = tl.load(seq_map_ptr + raw_i).to(tl.int64)
    p1 = tl.load(seq_map_ptr + raw_i + 1).to(tl.int64)
    n_steps = p1 - p0

    offs_d = tl.arange(0, 128)
    mat_idx = offs_d[:, None] * 128 + offs_d[None, :]
    if HAS_INIT_STATE and not IS_REVERSE:
        run = tl.load(init_state_ptr + (raw_i * H + i_hv) * 16384 + mat_idx).to(tl.float32)
    else:
        run = tl.zeros([128, 128], dtype=tl.float32)

    for step in range(n_steps):
        p = (p1 - 1 - step) if IS_REVERSE else (p0 + step)
        idx_ph = p * H + i_hv
        tl.store(out_ptr + idx_ph * 16384 + mat_idx, run)
        if step + 1 < n_steps:
            nxt = tl.load(state_buf_ptr + idx_ph * 16384 + mat_idx).to(tl.float32)
            fb = tl.load(fb_ptr + idx_ph)
            if fb:
                mt = tl.load(mt_buf_ptr + idx_ph * 16384 + mat_idx).to(tl.bfloat16)
                if IS_REVERSE:
                    nxt = nxt + tl.dot(tl.trans(mt), run.to(tl.bfloat16))
                else:
                    nxt = nxt + tl.dot(mt, run.to(tl.bfloat16))
            run = nxt


# ============================================================================
# 3. Fused Epilogue Kernels (GQA + L2Norm Bwd, Reverse Cumsum + Gate/Beta Bwd)
# ============================================================================


@triton.jit(do_not_specialize=["n_rows", "stride_dq_t", "stride_dk_t"])
def _qk_group_reduce_l2norm_bwd_kernel(
    qn_ptr,
    kn_ptr,
    qr_ptr,
    kr_ptr,
    dq_hv_ptr,
    dk_hv_ptr,
    dq_ptr,
    dk_ptr,
    n_rows,
    stride_dq_t,
    stride_dk_t,
    Hg: tl.constexpr,
    REP: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    is_k = tl.program_id(1) == 1
    col = tl.arange(0, 128)
    mask = row < n_rows
    off_2d = row[:, None] * 128 + col[None, :]
    tok = row // Hg
    ih = row - tok * Hg

    acc = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    if is_k:
        stride_dk_i64 = stride_dk_t + tl.zeros((), dtype=tl.int64)
        out_off = tok[:, None] * stride_dk_i64 + ih[:, None] * 128 + col[None, :]
        for r in tl.static_range(REP):
            hv_row = row * REP + r
            acc = acc + tl.load(
                dk_hv_ptr + hv_row[:, None] * 128 + col[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
        xn = tl.load(kn_ptr + off_2d, mask=mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(kr_ptr + row, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(xn * acc, axis=1)
        dx = rstd[:, None] * (acc - xn * dot[:, None])
        tl.store(dk_ptr + out_off, dx.to(dk_ptr.dtype.element_ty), mask=mask[:, None])
    else:
        stride_dq_i64 = stride_dq_t + tl.zeros((), dtype=tl.int64)
        out_off = tok[:, None] * stride_dq_i64 + ih[:, None] * 128 + col[None, :]
        for r in tl.static_range(REP):
            hv_row = row * REP + r
            acc = acc + tl.load(
                dq_hv_ptr + hv_row[:, None] * 128 + col[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
        xn = tl.load(qn_ptr + off_2d, mask=mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(qr_ptr + row, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(xn * acc, axis=1)
        dx = rstd[:, None] * (acc - xn * dot[:, None])
        tl.store(dq_ptr + out_off, dx.to(dq_ptr.dtype.element_ty), mask=mask[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _qk_group_sum_d128_kernel(
    dq_hv_ptr,
    dk_hv_ptr,
    dq_ptr,
    dk_ptr,
    n_rows,
    REP: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    is_k = tl.program_id(1) == 1
    col = tl.arange(0, 128)
    mask = row < n_rows
    off_2d = row[:, None] * 128 + col[None, :]

    acc = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    if is_k:
        for r in tl.static_range(REP):
            hv_row = row * REP + r
            acc = acc + tl.load(
                dk_hv_ptr + hv_row[:, None] * 128 + col[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
        tl.store(dk_ptr + off_2d, acc.to(dk_ptr.dtype.element_ty), mask=mask[:, None])
    else:
        for r in tl.static_range(REP):
            hv_row = row * REP + r
            acc = acc + tl.load(
                dq_hv_ptr + hv_row[:, None] * 128 + col[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
        tl.store(dq_ptr + off_2d, acc.to(dq_ptr.dtype.element_ty), mask=mask[:, None])


@triton.jit
def _rev_cumsum_gate_beta_bwd_kernel(
    dg_pre_ptr,
    db_f_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    da_ptr,
    db_ptr,
    dA_part_ptr,
    ddt_part_ptr,
    cu_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_p = tl.load(chunk_indices_ptr + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices_ptr + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_ptr + i_p).to(tl.int64)
    eos = tl.load(cu_ptr + i_p + 1).to(tl.int64)
    c0 = bos + i_t * 64

    offs_t = tl.arange(0, 64).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
    tok = c0 + offs_t
    mask_t = tok < eos
    mask_h = offs_h < H
    mask = mask_t[:, None] & mask_h[None, :]
    idx = tok[:, None] * H + offs_h[None, :]

    dgp = tl.load(dg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    total_dg = tl.sum(dgp, axis=0)
    dg = tl.where(mask, total_dg[None, :] - tl.cumsum(dgp, axis=0) + dgp, 0.0)

    av = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dbf = tl.load(db_f_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    al = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
    dtb = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]

    x = av + dtb
    neg_expA = -tl.exp(al)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g_raw = neg_expA * softplus
    sig_x = tl.sigmoid(x)

    da = tl.where(mask, neg_expA * dg * sig_x, 0.0)
    dA_chunk = tl.sum(tl.where(mask, dg * g_raw, 0.0), axis=0)
    ddt_chunk = tl.sum(da, axis=0)

    sig_b = tl.sigmoid(bv)
    db = dbf * sig_b * (1.0 - sig_b)

    tl.store(da_ptr + idx, da.to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(db_ptr + idx, db.to(db_ptr.dtype.element_ty), mask=mask)
    part_idx = i_c * H + offs_h
    tl.store(dA_part_ptr + part_idx, dA_chunk, mask=mask_h)
    tl.store(ddt_part_ptr + part_idx, ddt_chunk, mask=mask_h)


@triton.jit
def _rev_cumsum_only_kernel(
    dg_pre_ptr,
    dg_ptr,
    cu_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    i_c = tl.program_id(0).to(tl.int64)
    i_p = tl.load(chunk_indices_ptr + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices_ptr + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_ptr + i_p).to(tl.int64)
    eos = tl.load(cu_ptr + i_p + 1).to(tl.int64)
    c0 = bos + i_t * 64

    offs_t = tl.arange(0, 64).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
    tok = c0 + offs_t
    mask = (tok[:, None] < eos) & (offs_h[None, :] < H)
    idx = tok[:, None] * H + offs_h[None, :]

    dgp = tl.load(dg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    total_dg = tl.sum(dgp, axis=0)
    dg = tl.where(mask, total_dg[None, :] - tl.cumsum(dgp, axis=0) + dgp, 0.0)
    tl.store(dg_ptr + idx, dg.to(dg_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_chunks"])
def _reduce_param_grads_kernel(
    dA_part_ptr,
    ddt_part_ptr,
    dA_out_ptr,
    ddt_out_ptr,
    n_chunks,
    H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Deterministic fixed-order chunk reduction for dA_log and ddt_bias (0-ULP Graph replay)."""
    i_hv = tl.program_id(0).to(tl.int64)
    acc_A = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_dt = tl.zeros([BLOCK_C], dtype=tl.float32)
    offs_c = tl.arange(0, BLOCK_C).to(tl.int64)
    n_iters = tl.cdiv(n_chunks, BLOCK_C)
    for it in range(n_iters):
        c = it.to(tl.int64) * BLOCK_C + offs_c
        m = c < n_chunks
        idx = c * H + i_hv
        acc_A = acc_A + tl.load(dA_part_ptr + idx, mask=m, other=0.0).to(tl.float32)
        acc_dt = acc_dt + tl.load(ddt_part_ptr + idx, mask=m, other=0.0).to(tl.float32)
    tl.store(dA_out_ptr + i_hv, tl.sum(acc_A, axis=0).to(dA_out_ptr.dtype.element_ty))
    tl.store(ddt_out_ptr + i_hv, tl.sum(acc_dt, axis=0).to(ddt_out_ptr.dtype.element_ty))


# ============================================================================
# 4. Public SM100 Entry Points
# ============================================================================


def sm100_gdn_eligible(q: torch.Tensor, v: torch.Tensor, chunk_size: int) -> bool:
    """True when inputs match the native SM100 D=128 GDN backward contract."""
    return (
        chunk_size == _CHUNK_SIZE
        and q.is_cuda
        and is_sm100(q)
        and q.ndim == 4
        and v.ndim == 4
        and q.shape[-1] == _HEAD_DIM
        and v.shape[-1] == _HEAD_DIM
        and v.shape[2] >= q.shape[2]
        and v.shape[2] % q.shape[2] == 0
    )


def sm100_gdn_mixed_eligible(mixed: torch.Tensor, Hk: int, Hv: int, chunk_size: int) -> bool:
    """True when packed ``mixed`` matches the native SM100 D=128 GDN mixed-``y`` backward contract."""
    hk = int(Hk)
    hv = int(Hv)
    conv_d = (2 * hk + hv) * _HEAD_DIM
    return (
        chunk_size == _CHUNK_SIZE
        and mixed.is_cuda
        and is_sm100(mixed)
        and mixed.dtype == torch.bfloat16
        and mixed.ndim in (2, 3)
        and mixed.shape[-1] == conv_d
        and hk > 0
        and hv >= hk
        and hv % hk == 0
    )


def _alloc_core_bwd_outputs(
    plan,
    rep: int,
    Hg: int,
    H: int,
    total_tokens: int,
    v_dtype: torch.dtype,
    device: torch.device,
    allow_grouped_qk: bool,
    dq_out: torch.Tensor | None,
    dk_out: torch.Tensor | None,
    dv_out: torch.Tensor | None,
):
    sm_cnt = _sm_count(device)
    use_grouped_qk = allow_grouped_qk and (rep > 1) and (plan.n_part * Hg >= (sm_cnt * 3) // 4)
    qk_h = Hg if use_grouped_qk else H
    dq_buf = (
        dq_out
        if (use_grouped_qk and dq_out is not None)
        else torch.empty((1, total_tokens, qk_h, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    )
    dk_buf = (
        dk_out
        if (use_grouped_qk and dk_out is not None)
        else torch.empty((1, total_tokens, qk_h, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    )
    dv_buf = (
        dv_out
        if dv_out is not None
        else torch.empty((1, total_tokens, H, _HEAD_DIM), dtype=v_dtype, device=device)
    )
    dg_pre = torch.empty((1, total_tokens, H), dtype=torch.float32, device=device)
    db_f = torch.empty((1, total_tokens, H), dtype=torch.float32, device=device)
    return dq_buf, dk_buf, dv_buf, dg_pre, db_f, use_grouped_qk


def _run_core_bwd(
    qn: torch.Tensor,
    kn: torch.Tensor,
    v_bf16: torch.Tensor,
    do_bf16: torch.Tensor,
    g_cs: torch.Tensor,
    beta_bf16: torch.Tensor,
    initial_state: torch.Tensor | None,
    plan: IntraCPPlan,
    *,
    Hg: int,
    H: int,
    q_rstd: torch.Tensor | None = None,
    k_rstd: torch.Tensor | None = None,
    allow_grouped_qk: bool = False,
    dq_out: torch.Tensor | None = None,
    dk_out: torch.Tensor | None = None,
    dv_out: torch.Tensor | None = None,
):
    if not is_sm100(qn):
        raise RuntimeError(
            "sm100_backward requires an SM100 (sm_100) CUDA device; use fla_backward off-SM100"
        )

    from .cute_bwd import (
        cute_fused_gdr_bwd_sm100,
        cute_kkt_solve_64_sm100,
        cute_recompute_h_sm100,
    )

    device = qn.device
    total_tokens = qn.shape[1]
    rep = H // Hg
    n_chunks = plan.n_total_chunks
    block_h = triton.next_power_of_2(H)
    scale = _HEAD_DIM ** -0.5

    if n_chunks == 0:
        return _alloc_core_bwd_outputs(
            plan,
            rep,
            Hg,
            H,
            total_tokens,
            v_bf16.dtype,
            device,
            allow_grouped_qk,
            dq_out,
            dk_out,
            dv_out,
        )

    A_r = torch.empty((1, total_tokens, H, _CHUNK_SIZE), dtype=torch.bfloat16, device=device)
    cute_kkt_solve_64_sm100(
        kn,
        beta_bf16,
        plan.cp_cu,
        plan.chunk_indices,
        A_r,
        n_chunks=n_chunks,
        Hg=Hg,
        H=H,
    )

    has_init = initial_state is not None
    init_c = initial_state.detach().contiguous() if has_init else qn
    v_tok_stride = v_bf16.stride(0) if v_bf16.ndim == 3 else v_bf16.stride(1)

    if plan.is_intra:
        n_part = plan.n_part
        n_warm_h = torch.empty((n_part, H), dtype=torch.int32, device=device)
        n_warm_bwd = torch.empty((n_part, H), dtype=torch.int32, device=device)
        fb_fwd = torch.empty((n_part, H), dtype=torch.bool, device=device)
        fb_bwd = torch.empty((n_part, H), dtype=torch.bool, device=device)

        _warmup_chunks_bidi_kernel[(n_part,)](
            g_cs,
            plan.cp_cu,
            plan.ht_mask_fwd,
            plan.ht_mask_bwd,
            n_warm_h,
            n_warm_bwd,
            fb_fwd,
            fb_bwd,
            H=H,
            BLOCK_H=block_h,
            num_warps=2,
        )

        ht_buf = torch.empty((n_part, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        mt_buf = torch.empty((n_part, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        _prepare_h_cp_kernel[(n_part * H, 2)](
            kn,
            v_bf16,
            A_r,
            g_cs,
            beta_bf16,
            plan.cp_cu,
            n_warm_h,
            fb_fwd,
            fb_bwd,
            ht_buf,
            mt_buf,
            v_tok_stride,
            Hg=Hg,
            H=H,
            num_warps=8,
            num_stages=1,
        )

        cp_h0 = torch.empty((n_part, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device)
        _correct_states_kernel[(plan.n_seq * H,)](
            ht_buf,
            mt_buf,
            fb_fwd,
            plan.seq_map_r2c,
            init_c,
            cp_h0,
            H=H,
            IS_REVERSE=False,
            HAS_INIT_STATE=has_init,
            num_warps=8,
            num_stages=1,
        )
        del ht_buf, n_warm_h, fb_fwd

        dh_buf = torch.empty((n_part, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        _prepare_dh_cp_kernel[(n_part * H, 2)](
            qn,
            kn,
            A_r,
            do_bf16,
            g_cs,
            beta_bf16,
            plan.cp_cu,
            n_warm_bwd,
            dh_buf,
            scale,
            Hg=Hg,
            H=H,
            num_warps=8,
            num_stages=1,
        )

        cp_dht = torch.empty((n_part, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device)
        _correct_states_kernel[(plan.n_seq * H,)](
            dh_buf,
            mt_buf,
            fb_bwd,
            plan.seq_map_r2c,
            init_c,
            cp_dht,
            H=H,
            IS_REVERSE=True,
            HAS_INIT_STATE=False,
            num_warps=8,
            num_stages=1,
        )
        del dh_buf, mt_buf, n_warm_bwd, fb_bwd
        use_cp = True
    else:
        cp_h0 = init_c
        cp_dht = qn
        use_cp = False

    h = torch.empty((n_chunks, H, _HEAD_DIM, _HEAD_DIM), dtype=torch.bfloat16, device=device)
    has_h0 = use_cp or has_init
    cute_recompute_h_sm100(
        kn,
        v_bf16,
        A_r,
        g_cs,
        beta_bf16,
        plan.cp_cu,
        plan.cp_chunk_offsets,
        cp_h0 if has_h0 else None,
        h,
        n_part=plan.n_part,
        Hg=Hg,
        H=H,
        has_h0=has_h0,
    )
    if use_cp:
        del cp_h0
    dq_buf, dk_buf, dv_buf, dg_pre, db_f, use_grouped_qk = _alloc_core_bwd_outputs(
        plan,
        rep,
        Hg,
        H,
        total_tokens,
        v_bf16.dtype,
        device,
        allow_grouped_qk,
        dq_out,
        dk_out,
        dv_out,
    )
    cute_fused_gdr_bwd_sm100(
        qn,
        kn,
        v_bf16,
        do_bf16,
        A_r,
        g_cs,
        beta_bf16,
        h,
        plan.cp_cu,
        plan.cp_chunk_offsets,
        cp_dht if use_cp else None,
        dq_buf,
        dk_buf,
        dv_buf,
        dg_pre,
        db_f,
        n_part=plan.n_part,
        Hg=Hg,
        H=H,
        has_dht=use_cp,
        scale=scale,
        grouped_qk=use_grouped_qk,
        q_rstd=q_rstd if use_grouped_qk else None,
        k_rstd=k_rstd if use_grouped_qk else None,
    )
    if use_cp:
        del cp_dht
    del h, A_r
    return dq_buf, dk_buf, dv_buf, dg_pre, db_f, use_grouped_qk


def _run_gate_beta_bwd(
    dg_pre: torch.Tensor,
    db_f: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    A_log_c: torch.Tensor,
    dt_bias_c: torch.Tensor,
    plan: IntraCPPlan,
    *,
    total_tokens: int,
    H: int,
    block_h: int,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    A_log_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = dg_pre.device
    da = torch.empty((total_tokens, H), dtype=a_dtype, device=device)
    db = torch.empty((total_tokens, H), dtype=b_dtype, device=device)
    n_chunks = max(plan.n_total_chunks, 1)
    dA_part = torch.empty((n_chunks, H), dtype=torch.float32, device=device)
    ddt_part = torch.empty((n_chunks, H), dtype=torch.float32, device=device)
    dA_log = torch.empty((H,), dtype=A_log_dtype, device=device)
    ddt_bias = torch.empty((H,), dtype=dt_bias_dtype, device=device)

    if plan.n_total_chunks > 0:
        _rev_cumsum_gate_beta_bwd_kernel[(plan.n_total_chunks,)](
            dg_pre,
            db_f,
            a2,
            b2,
            A_log_c,
            dt_bias_c,
            da,
            db,
            dA_part,
            ddt_part,
            plan.cp_cu,
            plan.chunk_indices,
            H=H,
            BLOCK_H=block_h,
            num_warps=4,
        )
        _reduce_param_grads_kernel[(H,)](
            dA_part,
            ddt_part,
            dA_log,
            ddt_bias,
            plan.n_total_chunks,
            H=H,
            BLOCK_C=256,
            num_warps=4,
        )
    else:
        dA_log.zero_()
        ddt_bias.zero_()
    del dA_part, ddt_part
    return da, db, dA_log, ddt_bias


def _sm100_gdn_native_vjp_impl(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    B: int,
    total_tokens: int,
    Hg: int,
    H: int,
    qk_stride_t: int,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    allow_grouped_qk: bool,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
    dq_dst: torch.Tensor | None = None,
    dk_dst: torch.Tensor | None = None,
    dv_dst: torch.Tensor | None = None,
    dq_stride_t: int | None = None,
    dk_stride_t: int | None = None,
):
    device = q_in.device
    kd = Hg * _HEAD_DIM
    with torch.cuda.device(device):
        do1 = grad_output.detach().to(torch.bfloat16).reshape(1, total_tokens, H, _HEAD_DIM).contiguous()
        a2 = a.detach().reshape(total_tokens, H).contiguous()
        b2 = b.detach().reshape(total_tokens, H).contiguous()
        A_log_c = A_log.detach().reshape(H).contiguous()
        dt_bias_c = dt_bias.detach().reshape(H).contiguous()

        plan = plan_intra_cp_bwd(cu_seqlens, total_tokens, H, device, batch_size=B, num_kv_heads=Hg)
        n_rows_qk = total_tokens * Hg

        qn = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        kn = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        q_rstd = torch.empty((n_rows_qk,), dtype=torch.float32, device=device)
        k_rstd = torch.empty((n_rows_qk,), dtype=torch.float32, device=device)
        if n_rows_qk > 0:
            _qk_l2norm_fwd_rstd_d128_kernel[(triton.cdiv(n_rows_qk, 16), 2)](
                q_in,
                k_in,
                qn,
                kn,
                q_rstd,
                k_rstd,
                n_rows_qk,
                qk_stride_t,
                qk_stride_t,
                Hg=Hg,
                BLOCK_M=16,
                num_warps=4,
            )

        g_cs = torch.empty((1, total_tokens, H), dtype=torch.float32, device=device)
        beta_bf16 = torch.empty((1, total_tokens, H), dtype=torch.bfloat16, device=device)
        block_h = triton.next_power_of_2(H)
        if plan.n_total_chunks > 0:
            _gate_cumsum_beta_fwd_kernel[(plan.n_total_chunks,)](
                a2,
                b2,
                A_log_c,
                dt_bias_c,
                g_cs,
                beta_bf16,
                plan.cp_cu,
                plan.chunk_indices,
                H=H,
                BLOCK_H=block_h,
                num_warps=4,
            )

        dq_core, dk_core, dv, dg_pre, db_f, qk_fused = _run_core_bwd(
            qn,
            kn,
            v_in,
            do1,
            g_cs,
            beta_bf16,
            initial_state,
            plan,
            Hg=Hg,
            H=H,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            allow_grouped_qk=allow_grouped_qk,
            dq_out=dq_dst,
            dk_out=dk_dst,
            dv_out=dv_dst,
        )
        del g_cs, beta_bf16, do1

        rep = H // Hg
        if qk_fused:
            dq = dq_core
            dk = dk_core
            del qn, kn, q_rstd, k_rstd
        else:
            dq = dq_dst if dq_dst is not None else torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=q_dtype, device=device)
            dk = dk_dst if dk_dst is not None else torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=k_dtype, device=device)
            if n_rows_qk > 0:
                l2b_bm, l2b_warps = (16, 4) if rep <= 2 else (8, 8)
                _qk_group_reduce_l2norm_bwd_kernel[(triton.cdiv(n_rows_qk, l2b_bm), 2)](
                    qn,
                    kn,
                    q_rstd,
                    k_rstd,
                    dq_core,
                    dk_core,
                    dq,
                    dk,
                    n_rows_qk,
                    kd if dq_stride_t is None else dq_stride_t,
                    kd if dk_stride_t is None else dk_stride_t,
                    Hg=Hg,
                    REP=rep,
                    BLOCK_M=l2b_bm,
                    num_warps=l2b_warps,
                )
            del dq_core, dk_core, qn, kn, q_rstd, k_rstd

        da, db, dA_log, ddt_bias = _run_gate_beta_bwd(
            dg_pre,
            db_f,
            a2,
            b2,
            A_log_c,
            dt_bias_c,
            plan,
            total_tokens=total_tokens,
            H=H,
            block_h=block_h,
            a_dtype=a.dtype,
            b_dtype=b.dtype,
            A_log_dtype=A_log.dtype,
            dt_bias_dtype=dt_bias.dtype,
        )
        del dg_pre, db_f
    return dq, dk, dv, da, db, dA_log, ddt_bias


def sm100_gdn_native_core_vjp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    grad_output: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
):
    """Native SM100 fused VJP for raw GDN inputs ``(q, k, v, a, b, A_log, dt_bias)``."""
    if chunk_size != _CHUNK_SIZE:
        raise ValueError(f"sm100_gdn_native_core_vjp requires chunk_size=64, got {chunk_size}")

    orig_q_shape = q.shape
    B, T_per_b, Hg, _ = orig_q_shape
    H = v.shape[2]
    total_tokens = B * T_per_b
    q1 = q.detach().reshape(1, total_tokens, Hg, _HEAD_DIM).contiguous()
    k1 = k.detach().reshape(1, total_tokens, Hg, _HEAD_DIM).contiguous()
    v1 = v.detach().to(torch.bfloat16).reshape(1, total_tokens, H, _HEAD_DIM).contiguous()
    dq, dk, dv, da, db, dA_log, ddt_bias = _sm100_gdn_native_vjp_impl(
        q1,
        k1,
        v1,
        a,
        b,
        A_log,
        dt_bias,
        grad_output,
        B=B,
        total_tokens=total_tokens,
        Hg=Hg,
        H=H,
        qk_stride_t=Hg * _HEAD_DIM,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        allow_grouped_qk=(q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16),
        q_dtype=q.dtype,
        k_dtype=k.dtype,
    )
    del q1, k1, v1
    return (
        dq.reshape(orig_q_shape),
        dk.reshape(k.shape),
        dv.to(v.dtype).reshape(v.shape),
        da.reshape(a.shape),
        db.reshape(b.shape),
        dA_log.reshape(A_log.shape),
        ddt_bias.reshape(dt_bias.shape),
    )


def sm100_gdn_native_mixed_vjp(
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    Hk: int,
    Hv: int,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    return_mixed_grad: bool = True,
):
    """Zero-copy SM100 fused VJP on packed post-conv ``mixed [..., (2*Hk+Hv)*128]``.

    Reads ``q/k/v`` directly from ``mixed`` via strided Triton/TMA views and writes
    ``dq/dk/dv`` directly into a single pre-allocated ``dmixed`` buffer (eliminating
    both forward ``gdn_split_qkv`` and backward ``_gdn_split_qkv_bwd_kernel``).
    """
    if chunk_size != _CHUNK_SIZE:
        raise ValueError(f"sm100_gdn_native_mixed_vjp requires chunk_size=64, got {chunk_size}")
    Hg = int(Hk)
    H = int(Hv)
    conv_d = (2 * Hg + H) * _HEAD_DIM
    if mixed.ndim not in (2, 3) or mixed.shape[-1] != conv_d:
        raise ValueError(
            f"sm100_gdn_native_mixed_vjp expects mixed shape [T, {conv_d}] or [B, T, {conv_d}], "
            f"got {tuple(mixed.shape)}"
        )
    if mixed.dtype != torch.bfloat16:
        raise ValueError(
            f"sm100_gdn_native_mixed_vjp requires BF16 mixed input, got {mixed.dtype}"
        )
    if Hg <= 0 or H < Hg or H % Hg != 0:
        raise ValueError(f"sm100_gdn_native_mixed_vjp requires Hv % Hk == 0, got Hk={Hg}, Hv={H}")

    from .ops import _ensure_aligned_mixed_2d

    device = mixed.device
    B = int(mixed.shape[0]) if mixed.ndim == 3 else 1
    total_tokens = int(mixed.numel() // conv_d)
    kd = Hg * _HEAD_DIM

    with torch.cuda.device(device):
        mixed_2d = _ensure_aligned_mixed_2d(mixed.detach(), total_tokens, conv_d)
        v_view = mixed_2d[:, 2 * kd :].view(total_tokens, H, _HEAD_DIM)
        if return_mixed_grad:
            dmixed = torch.empty((total_tokens, conv_d), dtype=torch.bfloat16, device=device)
            dq_dst = dmixed[:, :kd].view(total_tokens, Hg, _HEAD_DIM)
            dk_dst = dmixed[:, kd : 2 * kd].view(total_tokens, Hg, _HEAD_DIM)
            dv_dst = dmixed[:, 2 * kd :].view(total_tokens, H, _HEAD_DIM)
            dq_stride_t = conv_d
            dk_stride_t = conv_d
        else:
            dmixed = None
            dq_dst = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=torch.bfloat16, device=device)
            dk_dst = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=torch.bfloat16, device=device)
            dv_dst = torch.empty((1, total_tokens, H, _HEAD_DIM), dtype=torch.bfloat16, device=device)
            dq_stride_t = kd
            dk_stride_t = kd

    dq, dk, dv, da, db, dA_log, ddt_bias = _sm100_gdn_native_vjp_impl(
        mixed_2d,
        mixed_2d[:, kd:],
        v_view,
        a,
        b,
        A_log,
        dt_bias,
        grad_output,
        B=B,
        total_tokens=total_tokens,
        Hg=Hg,
        H=H,
        qk_stride_t=conv_d,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        allow_grouped_qk=True,
        q_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        dq_dst=dq_dst,
        dk_dst=dk_dst,
        dv_dst=dv_dst,
        dq_stride_t=dq_stride_t,
        dk_stride_t=dk_stride_t,
    )

    if return_mixed_grad:
        assert dmixed is not None
        return (
            dmixed.reshape(mixed.shape),
            da.reshape(a.shape),
            db.reshape(b.shape),
            dA_log.reshape(A_log.shape),
            ddt_bias.reshape(dt_bias.shape),
        )

    q_shape = (*mixed.shape[:-1], Hg, _HEAD_DIM) if mixed.ndim == 3 else (1, total_tokens, Hg, _HEAD_DIM)
    v_shape = (*mixed.shape[:-1], H, _HEAD_DIM) if mixed.ndim == 3 else (1, total_tokens, H, _HEAD_DIM)
    return (
        dq.reshape(q_shape),
        dk.reshape(q_shape),
        dv.reshape(v_shape),
        da.reshape(a.shape),
        db.reshape(b.shape),
        dA_log.reshape(A_log.shape),
        ddt_bias.reshape(dt_bias.shape),
    )


def sm100_gdn_chunk_vjp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    grad_output: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
):
    """Native SM100 VJP for already-prepared ``(q, k, v, g, beta)`` inputs."""
    if chunk_size != _CHUNK_SIZE:
        raise ValueError(f"sm100_gdn_chunk_vjp requires chunk_size=64, got {chunk_size}")

    B, T_per_b, Hg, _ = q.shape
    H = v.shape[2]
    device = q.device
    total_tokens = B * T_per_b

    qn = q.detach().to(torch.bfloat16).reshape(1, total_tokens, Hg, _HEAD_DIM).contiguous()
    kn = k.detach().to(torch.bfloat16).reshape(1, total_tokens, Hg, _HEAD_DIM).contiguous()
    v1 = v.detach().to(torch.bfloat16).reshape(1, total_tokens, H, _HEAD_DIM).contiguous()
    do1 = grad_output.detach().to(torch.bfloat16).reshape(1, total_tokens, H, _HEAD_DIM).contiguous()
    g2 = g.detach().reshape(total_tokens, H).contiguous()
    beta1 = beta.detach().to(torch.bfloat16).reshape(1, total_tokens, H).contiguous()

    plan = plan_intra_cp_bwd(cu_seqlens, total_tokens, H, device, batch_size=B, num_kv_heads=Hg)
    g_cs = torch.empty((1, total_tokens, H), dtype=torch.float32, device=device)
    block_h = triton.next_power_of_2(H)
    if plan.n_total_chunks > 0:
        _chunk_cumsum_fwd_kernel[(plan.n_total_chunks,)](
            g2,
            g_cs,
            plan.cp_cu,
            plan.chunk_indices,
            H=H,
            BLOCK_H=block_h,
            num_warps=4,
        )

    dq_core, dk_core, dv, dg_pre, db_f, qk_fused = _run_core_bwd(
        qn,
        kn,
        v1,
        do1,
        g_cs,
        beta1,
        initial_state,
        plan,
        Hg=Hg,
        H=H,
        allow_grouped_qk=(q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16),
    )
    del g_cs, beta1, qn, kn, v1, do1

    rep = H // Hg
    if qk_fused:
        dq = dq_core
        dk = dk_core
    elif rep == 1:
        dq = dq_core.to(q.dtype)
        dk = dk_core.to(k.dtype)
        del dq_core, dk_core
    else:
        n_rows_qk = total_tokens * Hg
        dq = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=q.dtype, device=device)
        dk = torch.empty((1, total_tokens, Hg, _HEAD_DIM), dtype=k.dtype, device=device)
        if n_rows_qk > 0:
            _qk_group_sum_d128_kernel[(triton.cdiv(n_rows_qk, 8), 2)](
                dq_core,
                dk_core,
                dq,
                dk,
                n_rows_qk,
                REP=rep,
                BLOCK_M=8,
                num_warps=8,
            )
        del dq_core, dk_core

    dg = torch.empty((total_tokens, H), dtype=g.dtype, device=device)
    if plan.n_total_chunks > 0:
        _rev_cumsum_only_kernel[(plan.n_total_chunks,)](
            dg_pre,
            dg,
            plan.cp_cu,
            plan.chunk_indices,
            H=H,
            BLOCK_H=block_h,
            num_warps=4,
        )
    del dg_pre

    return [
        dq.reshape(q.shape),
        dk.reshape(k.shape),
        dv.to(v.dtype).reshape(v.shape),
        dg.reshape(g.shape),
        db_f.to(beta.dtype).reshape(beta.shape),
    ]


__all__ = [
    "IntraCPPlan",
    "choose_intra_cp_chunks",
    "plan_intra_cp_bwd",
    "sm100_gdn_chunk_vjp",
    "sm100_gdn_eligible",
    "sm100_gdn_mixed_eligible",
    "sm100_gdn_native_core_vjp",
    "sm100_gdn_native_mixed_vjp",
]
