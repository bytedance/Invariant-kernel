# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP P == D == F Text Attention (Local SWA + Global Full) for Inkling-2 on SM100.

Implements bitwise-identical (``P == D == F``, ``diff_bits == 0``) fixed-region
relative-bias + learned-sink + gated-output attention across:

* Untouched semantic oracle (:func:`inkling2_attention_semantic_oracle`) matching
  HF ``transformers`` ``eager_attention_forward`` + ``Inkling2GatedOutputProjection``;
* Fixed-region exact reference oracle (:func:`inkling2_attention_reference`) matching
  the frozen ``R_GLOBAL=512`` / ``R_SWA=256``, ``KV_TILE=64``, lazy rescale ``-8.0``,
  unsheared ``rel_logits``, learned ``sink``, and sigmoid ``gate`` contract;
* SM100 ``0-ULP`` virtual-split forward (:func:`inkling2_attention_forward_varlen`
  for contiguous/packed varlen ``F``/``P``, and :func:`inkling2_attention_forward_paged`
  for vLLM paged prefill/chunked prefill ``P``);
* SM100 ``0-ULP`` explicit fixed-region split-KV & single-CTA paged decode
  (:func:`inkling2_attention_decode_paged`, ``GQA=6`` packed into ``BM=64`` with
  identical ``tcgen05`` MMA and reduction layout as virtual-split prefill, followed
  by strict ascending-order region merge and fused ``gate_sink`` epilogue);
* Atomic-free SM100 training backward (:func:`inkling2_attention_backward` and
  autograd wrapper :func:`inkling2_attention`) computing
  ``(dQ, dK, dV, d_rel_logits, d_sinks, d_gate)`` across both local SWA (``W=1024``)
  and full causal layers with packed varlen ``cu_seqlens`` support.

Frozen 0-ULP arithmetic contract (identical across P, D, and F):
  1. Direct (unsheared) ``rel_logits [T_q, HQ, 1024]`` BF16 added via
     ``fma.rn(bias, inv_scale, s)`` strictly when ``0 <= pos_q - pos_k < 1024``
     (skipped completely on KV tiles outside the 1024-token relative window).
  2. Fixed absolute-position regions from key position 0:
     ``R_GLOBAL = 512`` (``8 x KV_TILE=64``) on full layers and
     ``R_SWA = 256`` (``4 x KV_TILE=64``) on local SWA layers (``W = 1024``).
  3. Uniform ``ex2.approx.ftz.f32`` (no ``ex2_emu``), lazy rescale ``-8.0``,
     BF16 ``P``, identical ``(BM=64, KV_TILE=64, D=128, num_warps=4)`` MMA atom
     and reduction tree in both virtual-split prefill and GQA-packed split-KV decode.
  4. Strict ascending-order region merge in log2 space + fused ``gate_sink`` epilogue:
     ``lse_nat = lse_log2 * ln(2)``, ``sink_sig = sig_exact(lse_nat - sink)``,
     ``out = bf16((O * sig_exact(gate)) * sink_sig)``.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common`` and
``.spec``; zero non-I/O env knobs; ``int64`` addressing through 320K+; zero silent
fallbacks on CUDA; 100% CUDA Graph capture/replay safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

from ..common.arch import sm_count as _arch_sm_count
from .attention_bwd_cute_sm100 import (
    can_use_inkling2_cute_bwd_otf as _can_use_cute_bwd_otf,
    inkling2_attention_backward_otf_cute_sm100 as _launch_cute_bwd_otf,
    precompile_inkling2_attention_bwd_cute,
)
from .attention_cute_sm100 import (
    can_use_inkling2_cute_paged as _can_use_cute_paged,
    can_use_inkling2_cute_varlen as _can_use_cute_varlen,
    inkling2_dot16_otf_reference,
    launch_inkling2_cute_decode_paged as _launch_cute_decode_paged,
    launch_inkling2_cute_prefill_paged as _launch_cute_prefill_paged,
    launch_inkling2_cute_prefill_varlen as _launch_cute_prefill_varlen,
    precompile_inkling2_attention_cute as _precompile_cute_fwd,
)
from .spec import (
    D as _DEFAULT_HEAD_DIM,
    D_REL,
    KV_TILE,
    LAZY_RESCALE_LOG2,
    LN2,
    LOG2_E,
    REL_EXTENT,
    R_GLOBAL,
    R_SWA,
    W_SWA,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice

    from ..common.triton_ptx_math import (
        tl_ex2_ftz,
        tl_ex2_noftz,
        tl_lg2_ftz,
        tl_rcp_approx,
    )

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl_libdevice = None  # type: ignore[assignment]
    tl_ex2_ftz = None  # type: ignore[assignment]
    tl_ex2_noftz = None  # type: ignore[assignment]
    tl_lg2_ftz = None  # type: ignore[assignment]
    tl_rcp_approx = None  # type: ignore[assignment]
    _HAS_TRITON = False

_BM: int = 64
_BN: int = KV_TILE  # 64
_NUM_WARPS_FWD: int = 4
_NUM_WARPS_BWD: int = 4


@dataclass(frozen=True)
class Inkling2DecodeWorkspace:
    """Preallocatable FP32 per-region partial workspace for CUDA-Graph-safe Split-KV decode."""

    partial_o: torch.Tensor  # [total_q, HQ, max_slots, D] fp32
    partial_lse: torch.Tensor  # [total_q, HQ, max_slots] fp32

    @property
    def max_slots(self) -> int:
        return int(self.partial_lse.shape[2])

    @property
    def nbytes(self) -> int:
        return (
            self.partial_o.numel() * self.partial_o.element_size()
            + self.partial_lse.numel() * self.partial_lse.element_size()
        )


def _resolve_region_size(is_local: bool, region_size: int | None, *, kv_tile: int = KV_TILE) -> int:
    r = (R_SWA if is_local else R_GLOBAL) if region_size is None else int(region_size)
    if kv_tile <= 0 or r <= 0 or (r % kv_tile) != 0:
        raise ValueError(f"region_size must be a positive multiple of kv_tile={kv_tile}, got {r}")
    return r


def _resolve_softmax_scale(head_dim: int, softmax_scale: float | None) -> float:
    return float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)


def _max_active_region_slots(
    max_kv_len: int,
    *,
    is_local: bool,
    window_size: int,
    region_size: int,
    max_seqlen_q: int = 1,
) -> int:
    if max_kv_len <= 0:
        return 1
    total_regions = (max_kv_len + region_size - 1) // region_size
    if not is_local:
        return total_regions
    # Active span across a CTA holding up to max_seqlen_q consecutive tokens:
    # lowest key is max(0, pos0 - (W - 1)), highest key is pos0 + max_seqlen_q - 1.
    span_tokens = window_size + max(1, max_seqlen_q) - 1
    max_window_regions = (span_tokens + region_size - 1) // region_size + 1
    return min(total_regions, max_window_regions)


def inkling2_decode_workspace_shapes(
    total_q: int,
    num_heads: int,
    max_kv_len: int,
    *,
    head_dim: int = _DEFAULT_HEAD_DIM,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    max_seqlen_q: int = 1,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int]]:
    """Return ``(partial_o_shape, partial_lse_shape)`` for Split-KV paged decode."""
    if total_q <= 0 or num_heads <= 0 or head_dim <= 0:
        raise ValueError("total_q, num_heads, and head_dim must be positive")
    r = _resolve_region_size(is_local, region_size)
    slots = _max_active_region_slots(
        max_kv_len,
        is_local=is_local,
        window_size=window_size,
        region_size=r,
        max_seqlen_q=max_seqlen_q,
    )
    return (total_q, num_heads, slots, head_dim), (total_q, num_heads, slots)


def allocate_inkling2_decode_workspace(
    total_q: int,
    num_heads: int,
    max_kv_len: int,
    *,
    device: torch.device,
    head_dim: int = _DEFAULT_HEAD_DIM,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    max_seqlen_q: int = 1,
) -> Inkling2DecodeWorkspace:
    """Allocate a CUDA-Graph-safe per-region FP32 partial workspace for Split-KV decode."""
    po_shape, pl_shape = inkling2_decode_workspace_shapes(
        total_q,
        num_heads,
        max_kv_len,
        head_dim=head_dim,
        is_local=is_local,
        window_size=window_size,
        region_size=region_size,
        max_seqlen_q=max_seqlen_q,
    )
    return Inkling2DecodeWorkspace(
        partial_o=torch.empty(po_shape, dtype=torch.float32, device=device),
        partial_lse=torch.empty(pl_shape, dtype=torch.float32, device=device),
    )


def select_inkling2_decode_splits(
    batch_size: int,
    num_kv_heads: int,
    max_slots: int,
    *,
    device: torch.device,
    sm_count: int | None = None,
) -> int:
    """Select deterministic wave-balanced Split-KV CTA count ``nc`` (zero host sync)."""
    if max_slots <= 1 or batch_size <= 0 or num_kv_heads <= 0:
        return 1
    work = batch_size * num_kv_heads
    sms = (
        max(1, int(sm_count))
        if sm_count is not None
        else max(1, _arch_sm_count(device if device.type == "cuda" else None))
    )
    if work >= sms:
        return 1
    nc_cap = min(max_slots, max(1, sms // work))
    min_iters = (max_slots + nc_cap - 1) // nc_cap
    return (max_slots + min_iters - 1) // min_iters


# ============================================================================
# Triton SM100 0-ULP Kernels (Forward, Split-KV Decode, Ordered Merge, Backward)
# ============================================================================

if _HAS_TRITON:

    _LN2_C: tl.constexpr = tl.constexpr(LN2)
    _LOG2_E_C: tl.constexpr = tl.constexpr(LOG2_E)
    _LAZY_RESCALE_C: tl.constexpr = tl.constexpr(LAZY_RESCALE_LOG2)

    @triton.jit
    def _tl_sigmoid_exact(x):
        """Non-FTZ exact-contract sigmoid matching vLLM Inkling-2 ``ops/attention.py``."""
        e = tl_ex2_noftz(-x * 1.4426950408889634)
        return tl_rcp_approx(e + 1.0)

    @triton.jit
    def _inkling2_compute_region(
        q_blk,
        pos_q,
        tok_idx_i64,
        head_q_i64,
        row_valid,
        min_pos_q,
        max_pos_q,
        region_idx,
        seqlen_k,
        kv_start_i64,
        b_i64,
        kv_h_i64,
        K_ptr,
        V_ptr,
        Rel_ptr,
        BlockTable_ptr,
        s_k_blk,
        s_k_tok,
        s_k_h,
        s_v_blk,
        s_v_tok,
        s_v_h,
        s_rel_t,
        s_rel_h,
        s_bt_b,
        s_bt_p,
        page_size_i64,
        inv_scale,
        scale_log2,
        BM: tl.constexpr,
        KV_TILE_C: tl.constexpr,
        D_C: tl.constexpr,
        TILES_PER_REGION: tl.constexpr,
        REL_EXTENT_C: tl.constexpr,
        WINDOW_SIZE_C: tl.constexpr,
        IS_LOCAL: tl.constexpr,
        IS_PAGED: tl.constexpr,
        table_width=-1,
        num_blocks=-1,
    ):
        """Canonical per-region online softmax shared bit-for-bit across P, D, and F.

        Always executes ``(BM=64, KV_TILE=64, D=128)`` BF16->FP32 Tensor Core MMAs
        and returns ``(o_r [BM, D] fp32, lse_r_log2 [BM] fp32)``.
        """
        offs_n = tl.arange(0, KV_TILE_C)
        offs_d = tl.arange(0, D_C).to(tl.int64)
        eff_tw = tl.where(
            table_width >= 0,
            table_width + tl.zeros((), dtype=tl.int64),
            (1 << 62) + tl.zeros((), dtype=tl.int64),
        )
        eff_nb = tl.where(
            num_blocks >= 0,
            num_blocks + tl.zeros((), dtype=tl.int64),
            (1 << 62) + tl.zeros((), dtype=tl.int64),
        )

        m_r = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_r = tl.zeros([BM], dtype=tl.float32)
        acc_r = tl.zeros([BM, D_C], dtype=tl.float32)

        region_base = region_idx * (TILES_PER_REGION * KV_TILE_C)

        for sub in range(0, TILES_PER_REGION):
            key0 = region_base + sub * KV_TILE_C
            tile_possible = (key0 < seqlen_k) & (key0 <= max_pos_q)
            if IS_LOCAL:
                tile_possible = tile_possible & (key0 + KV_TILE_C > min_pos_q - (WINDOW_SIZE_C - 1))

            if tile_possible:
                k_pos = key0 + offs_n
                k_valid = k_pos < seqlen_k
                safe_k = tl.where(k_valid, k_pos, 0).to(tl.int64)

                if IS_PAGED:
                    page_idx = safe_k // page_size_i64
                    page_off = safe_k - page_idx * page_size_i64
                    page_in_bounds = (page_idx >= 0) & (page_idx < eff_tw)
                    tl.device_assert(
                        page_in_bounds,
                        "inkling2_attn_paged: logical page_idx out of bounds",
                        mask=k_valid,
                    )
                    page_valid = k_valid & page_in_bounds
                    safe_page = tl.where(page_valid, page_idx, 0)
                    raw_blk = tl.load(
                        BlockTable_ptr + b_i64 * s_bt_b + safe_page * s_bt_p,
                        mask=page_valid,
                        other=-1,
                    ).to(tl.int64)
                    blk_in_bounds = (raw_blk >= 0) & (raw_blk < eff_nb)
                    tl.device_assert(
                        blk_in_bounds,
                        "inkling2_attn_paged: physical block index out of bounds",
                        mask=page_valid,
                    )
                    kv_load_valid = page_valid & blk_in_bounds
                    phys_blk = tl.where(kv_load_valid, raw_blk, 0)
                    k_row_off = phys_blk * s_k_blk + page_off * s_k_tok + kv_h_i64 * s_k_h
                    v_row_off = phys_blk * s_v_blk + page_off * s_v_tok + kv_h_i64 * s_v_h
                else:
                    kv_load_valid = k_valid
                    k_row_off = (kv_start_i64 + safe_k) * s_k_tok + kv_h_i64 * s_k_h
                    v_row_off = (kv_start_i64 + safe_k) * s_v_tok + kv_h_i64 * s_v_h

                k_blk = tl.load(
                    K_ptr + k_row_off[:, None] + offs_d[None, :],
                    mask=kv_load_valid[:, None],
                    other=0.0,
                )
                v_blk = tl.load(
                    V_ptr + v_row_off[:, None] + offs_d[None, :],
                    mask=kv_load_valid[:, None],
                    other=0.0,
                )

                s = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32)
                dist = pos_q[:, None] - k_pos[None, :]

                if key0 + KV_TILE_C > min_pos_q - (REL_EXTENT_C - 1):
                    has_bias = row_valid[:, None] & k_valid[None, :] & (dist >= 0) & (dist < REL_EXTENT_C)
                    safe_dist = tl.where(has_bias, dist, 0).to(tl.int64)
                    bias = tl.load(
                        Rel_ptr
                        + tok_idx_i64[:, None] * s_rel_t
                        + head_q_i64[:, None] * s_rel_h
                        + safe_dist,
                        mask=has_bias,
                        other=0.0,
                    ).to(tl.float32)
                    s = tl.where(has_bias, tl.fma(bias, inv_scale, s), s)

                visible = row_valid[:, None] & k_valid[None, :] & (dist >= 0)
                if IS_LOCAL:
                    visible = visible & (dist < WINDOW_SIZE_C)
                s = tl.where(visible, s, float("-inf"))

                m_tile = tl.max(s, axis=1)
                tile_empty = m_tile == float("-inf")
                m_new = tl.where(tile_empty, m_r, tl.maximum(m_r, m_tile))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha_log2 = (m_r - m_safe) * scale_log2
                keep = tile_empty | (alpha_log2 >= _LAZY_RESCALE_C)
                alpha = tl.where(keep, 1.0, tl_ex2_ftz(alpha_log2))
                m_use_raw = tl.where(keep, m_r, m_safe)
                m_use = tl.where(m_use_raw == float("-inf"), 0.0, m_use_raw)
                m_r = tl.where(keep, m_r, m_new)

                x = tl.fma(s, scale_log2, -(m_use * scale_log2)[:, None])
                p = tl_ex2_ftz(x)
                l_r = tl.where(tile_empty, l_r, tl.fma(l_r, alpha, tl.sum(p, axis=1)))
                p_bf16 = p.to(tl.bfloat16)
                acc_r = tl.where(
                    tile_empty[:, None],
                    acc_r,
                    tl.dot(p_bf16, v_blk, acc=acc_r * alpha[:, None], out_dtype=tl.float32),
                )

        empty_r = (l_r == 0.0) | (l_r != l_r)
        inv_l_r = tl.div_rn(1.0, tl.where(empty_r, 1.0, l_r))
        o_r = tl.where(empty_r[:, None], 0.0, acc_r * inv_l_r[:, None])
        lse_r_log2 = tl.where(empty_r, float("-inf"), tl.fma(m_r, scale_log2, tl_lg2_ftz(l_r)))
        return o_r, lse_r_log2

    @triton.jit
    def _inkling2_fold_region_block(o_tot, m_tot, l_tot, o_r, lse_r_log2):
        """Strict left-to-right log2-domain region fold identical to scalar ordered merge."""
        valid_r = lse_r_log2 != float("-inf")
        new_max = tl.where(valid_r, tl.maximum(m_tot, lse_r_log2), m_tot)
        old_scale = tl.where(
            valid_r,
            tl.where(m_tot == new_max, 1.0, tl_ex2_noftz(m_tot - new_max)),
            1.0,
        )
        new_scale = tl.where(
            valid_r,
            tl.where(lse_r_log2 == new_max, 1.0, tl_ex2_noftz(lse_r_log2 - new_max)),
            0.0,
        )
        o_tot_cand = tl.fma(o_tot, old_scale[:, None], o_r * new_scale[:, None])
        l_tot_cand = tl.fma(l_tot, old_scale, new_scale)
        o_tot = tl.where(valid_r[:, None], o_tot_cand, o_tot)
        l_tot = tl.where(valid_r, l_tot_cand, l_tot)
        m_tot = new_max
        return o_tot, m_tot, l_tot

    @triton.jit(do_not_specialize=["page_size", "num_m_tiles", "table_width", "num_blocks"])
    def _inkling2_attn_fwd_virtual_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        Sinks_ptr,
        Gate_ptr,
        Out_ptr,
        Lse_ptr,
        OSink_ptr,
        CuSeqlensQ_ptr,
        CuSeqlensK_ptr,
        SequsedK_ptr,
        BlockTable_ptr,
        page_size,
        stride_q_t,
        stride_q_h,
        stride_k_blk,
        stride_k_tok,
        stride_k_h,
        stride_v_blk,
        stride_v_tok,
        stride_v_h,
        stride_rel_t,
        stride_rel_h,
        stride_sink_t,
        stride_sink_h,
        stride_gate_t,
        stride_gate_h,
        stride_out_t,
        stride_out_h,
        stride_lse_t,
        stride_lse_h,
        stride_osink_t,
        stride_osink_h,
        stride_bt_b,
        stride_bt_p,
        inv_scale,
        scale_log2,
        num_m_tiles,
        GQA_C: tl.constexpr,
        BM: tl.constexpr,
        KV_TILE_C: tl.constexpr,
        D_C: tl.constexpr,
        TILES_PER_REGION: tl.constexpr,
        REL_EXTENT_C: tl.constexpr,
        WINDOW_SIZE_C: tl.constexpr,
        IS_LOCAL: tl.constexpr,
        IS_PAGED: tl.constexpr,
        HAS_GATE: tl.constexpr,
        STORE_LSE: tl.constexpr,
        STORE_OSINK: tl.constexpr,
        table_width=-1,
        num_blocks=-1,
    ) -> None:
        """Virtual-split SM100 0-ULP forward for both packed varlen (F) and paged prefill (P).

        Grid: ``(B * cdiv(max_seqlen_q, BM=64), HQ)`` with ``pack_gqa=False``.
        """
        pid = tl.program_id(0).to(tl.int64)
        head_q = tl.program_id(1)
        n_tiles = num_m_tiles + tl.zeros((), dtype=tl.int64)
        b_i64 = pid // n_tiles
        tile_m = pid % n_tiles
        head_q_i64 = head_q.to(tl.int64)
        kv_h_i64 = (head_q // GQA_C).to(tl.int64)

        q_start = tl.load(CuSeqlensQ_ptr + b_i64)
        q_end = tl.load(CuSeqlensQ_ptr + b_i64 + 1)
        q_len = q_end - q_start
        q_local_0 = tile_m * BM
        if q_local_0 >= q_len:
            return

        if IS_PAGED:
            kv_start_i64 = tl.zeros((), dtype=tl.int64)
            seqlen_k = tl.load(SequsedK_ptr + b_i64)
        else:
            kv_start = tl.load(CuSeqlensK_ptr + b_i64)
            kv_end = tl.load(CuSeqlensK_ptr + b_i64 + 1)
            kv_start_i64 = kv_start.to(tl.int64)
            seqlen_k = kv_end - kv_start

        past = seqlen_k - q_len
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, D_C).to(tl.int64)
        q_local = q_local_0 + offs_m
        row_valid = q_local < q_len
        tok_idx_i64 = tl.where(row_valid, q_start + q_local, 0).to(tl.int64)
        pos_q = past + q_local

        min_pos_q = past + q_local_0
        max_pos_q = past + tl.minimum(q_local_0 + BM, q_len) - 1

        s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
        s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
        q_blk = tl.load(
            Q_ptr + tok_idx_i64[:, None] * s_qt + head_q_i64 * s_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )

        region_size_c: tl.constexpr = TILES_PER_REGION * KV_TILE_C
        has_keys = (seqlen_k > 0) & (max_pos_q >= 0)
        if IS_LOCAL:
            r_start_raw = tl.maximum(0, min_pos_q - (WINDOW_SIZE_C - 1)) // region_size_c
        else:
            r_start_raw = tl.zeros((), dtype=tl.int32)
        r_end_incl = tl.minimum(max_pos_q, seqlen_k - 1) // region_size_c
        r_start = tl.where(has_keys, r_start_raw, 0)
        r_stop = tl.where(has_keys, tl.maximum(r_start_raw, r_end_incl + 1), 0)

        s_k_blk = stride_k_blk + tl.zeros((), dtype=tl.int64)
        s_k_tok = stride_k_tok + tl.zeros((), dtype=tl.int64)
        s_k_h = stride_k_h + tl.zeros((), dtype=tl.int64)
        s_v_blk = stride_v_blk + tl.zeros((), dtype=tl.int64)
        s_v_tok = stride_v_tok + tl.zeros((), dtype=tl.int64)
        s_v_h = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_rel_t = stride_rel_t + tl.zeros((), dtype=tl.int64)
        s_rel_h = stride_rel_h + tl.zeros((), dtype=tl.int64)
        s_bt_b = stride_bt_b + tl.zeros((), dtype=tl.int64)
        s_bt_p = stride_bt_p + tl.zeros((), dtype=tl.int64)
        page_size_i64 = page_size + tl.zeros((), dtype=tl.int64)
        head_q_vec = tl.full([BM], head_q, dtype=tl.int32).to(tl.int64)

        o_tot = tl.zeros([BM, D_C], dtype=tl.float32)
        m_tot = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_tot = tl.zeros([BM], dtype=tl.float32)

        for r in range(r_start, r_stop):
            o_r, lse_r_log2 = _inkling2_compute_region(
                q_blk,
                pos_q,
                tok_idx_i64,
                head_q_vec,
                row_valid,
                min_pos_q,
                max_pos_q,
                r,
                seqlen_k,
                kv_start_i64,
                b_i64,
                kv_h_i64,
                K_ptr,
                V_ptr,
                Rel_ptr,
                BlockTable_ptr,
                s_k_blk,
                s_k_tok,
                s_k_h,
                s_v_blk,
                s_v_tok,
                s_v_h,
                s_rel_t,
                s_rel_h,
                s_bt_b,
                s_bt_p,
                page_size_i64,
                inv_scale,
                scale_log2,
                BM=BM,
                KV_TILE_C=KV_TILE_C,
                D_C=D_C,
                TILES_PER_REGION=TILES_PER_REGION,
                REL_EXTENT_C=REL_EXTENT_C,
                WINDOW_SIZE_C=WINDOW_SIZE_C,
                IS_LOCAL=IS_LOCAL,
                IS_PAGED=IS_PAGED,
                table_width=table_width,
                num_blocks=num_blocks,
            )
            o_tot, m_tot, l_tot = _inkling2_fold_region_block(o_tot, m_tot, l_tot, o_r, lse_r_log2)

        # Fused gate_sink epilogue (identical to scalar ordered merge)
        empty_tot = (l_tot == 0.0) | (l_tot != l_tot)
        inv_l = tl.div_rn(1.0, tl.where(empty_tot, 1.0, l_tot))
        o_fp32 = tl.where(empty_tot[:, None], 0.0, o_tot * inv_l[:, None])
        lse_log2 = tl.where(empty_tot, float("-inf"), m_tot + tl_lg2_ftz(l_tot))
        lse_nat = tl.where(empty_tot, float("-inf"), lse_log2 * _LN2_C)

        s_st = stride_sink_t + tl.zeros((), dtype=tl.int64)
        s_sh = stride_sink_h + tl.zeros((), dtype=tl.int64)
        sink = tl.load(
            Sinks_ptr + tok_idx_i64 * s_st + head_q_i64 * s_sh,
            mask=row_valid,
            other=0.0,
        ).to(tl.float32)
        sink_sig = tl.where(empty_tot, 0.0, _tl_sigmoid_exact(lse_nat - sink))

        if STORE_OSINK:
            s_ost = stride_osink_t + tl.zeros((), dtype=tl.int64)
            s_osh = stride_osink_h + tl.zeros((), dtype=tl.int64)
            o_sink_bf16 = (o_fp32 * sink_sig[:, None]).to(tl.bfloat16)
            tl.store(
                OSink_ptr + tok_idx_i64[:, None] * s_ost + head_q_i64 * s_osh + offs_d[None, :],
                o_sink_bf16,
                mask=row_valid[:, None],
            )

        if HAS_GATE:
            s_gt = stride_gate_t + tl.zeros((), dtype=tl.int64)
            s_gh = stride_gate_h + tl.zeros((), dtype=tl.int64)
            gate = tl.load(
                Gate_ptr + tok_idx_i64[:, None] * s_gt + head_q_i64 * s_gh + offs_d[None, :],
                mask=row_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            out_val = (o_fp32 * _tl_sigmoid_exact(gate)) * sink_sig[:, None]
        else:
            out_val = o_fp32 * sink_sig[:, None]

        s_ot = stride_out_t + tl.zeros((), dtype=tl.int64)
        s_oh = stride_out_h + tl.zeros((), dtype=tl.int64)
        tl.store(
            Out_ptr + tok_idx_i64[:, None] * s_ot + head_q_i64 * s_oh + offs_d[None, :],
            out_val.to(tl.bfloat16),
            mask=row_valid[:, None],
        )
        if STORE_LSE:
            s_lt = stride_lse_t + tl.zeros((), dtype=tl.int64)
            s_lh = stride_lse_h + tl.zeros((), dtype=tl.int64)
            tl.store(
                Lse_ptr + tok_idx_i64 * s_lt + head_q_i64 * s_lh,
                lse_nat,
                mask=row_valid,
            )

    @triton.jit(do_not_specialize=["page_size", "num_splits", "max_slots", "table_width", "num_blocks"])
    def _inkling2_attn_decode_gqa_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        Sinks_ptr,
        Gate_ptr,
        Out_ptr,
        Lse_ptr,
        PartialO_ptr,
        PartialLse_ptr,
        CuSeqlensQ_ptr,
        SequsedK_ptr,
        BlockTable_ptr,
        page_size,
        num_splits,
        max_slots,
        stride_q_t,
        stride_q_h,
        stride_k_blk,
        stride_k_tok,
        stride_k_h,
        stride_v_blk,
        stride_v_tok,
        stride_v_h,
        stride_rel_t,
        stride_rel_h,
        stride_sink_t,
        stride_sink_h,
        stride_gate_t,
        stride_gate_h,
        stride_out_t,
        stride_out_h,
        stride_lse_t,
        stride_lse_h,
        stride_po_t,
        stride_po_h,
        stride_po_s,
        stride_pl_t,
        stride_pl_h,
        stride_bt_b,
        stride_bt_p,
        inv_scale,
        scale_log2,
        GQA_C: tl.constexpr,
        BM: tl.constexpr,
        KV_TILE_C: tl.constexpr,
        D_C: tl.constexpr,
        TILES_PER_REGION: tl.constexpr,
        REL_EXTENT_C: tl.constexpr,
        WINDOW_SIZE_C: tl.constexpr,
        IS_LOCAL: tl.constexpr,
        SPLIT_MODE: tl.constexpr,
        HAS_GATE: tl.constexpr,
        STORE_LSE: tl.constexpr,
        table_width=-1,
        num_blocks=-1,
    ) -> None:
        """SM100 0-ULP GQA-packed paged decode (single-CTA fold OR explicit Split-KV).

        Packs ``GQA_C`` query heads (``6`` for Inkling-2) × up to ``BM // GQA_C``
        tokens (``10`` tokens, ``60`` active rows + ``4`` masked padding rows) into
        the exact same ``(BM=64, KV_TILE=64, D=128, num_warps=4)`` MMA block as
        virtual-split prefill.

        Grid: ``(B * num_splits, HKV)``.
        - ``SPLIT_MODE=False`` (``num_splits == 1``): folds regions in strict
          ascending order in registers and writes final gated+sink BF16 output
          (zero workspace, zero merge launch).
        - ``SPLIT_MODE=True``: split CTA ``split_id`` computes every region slot
          ``slot = split_id, split_id + num_splits, ... < max_slots`` and writes
          per-region ``(o_r, lse_r_log2)`` (or ``-inf`` for inactive slots beyond
          runtime ``seqused_k``, ensuring CUDA-Graph replay safety without clears).
        """
        pid = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1)
        n_splits = num_splits + tl.zeros((), dtype=tl.int64)
        b_i64 = pid // n_splits
        split_id = pid % n_splits
        kv_h_i64 = kv_h.to(tl.int64)

        q_start = tl.load(CuSeqlensQ_ptr + b_i64)
        q_end = tl.load(CuSeqlensQ_ptr + b_i64 + 1)
        q_len = q_end - q_start
        if q_len <= 0:
            return
        seqlen_k = tl.load(SequsedK_ptr + b_i64)
        past = seqlen_k - q_len

        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, D_C).to(tl.int64)
        max_rows_packed: tl.constexpr = (BM // GQA_C) * GQA_C
        q_local = offs_m // GQA_C
        g_idx = offs_m - q_local * GQA_C
        row_valid = (offs_m < max_rows_packed) & (q_local < q_len)
        tok_idx_i64 = tl.where(row_valid, q_start + q_local, 0).to(tl.int64)
        head_q_i64 = (kv_h * GQA_C + g_idx).to(tl.int64)
        pos_q = past + q_local

        min_pos_q = past
        max_pos_q = past + q_len - 1

        s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
        s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
        q_blk = tl.load(
            Q_ptr + tok_idx_i64[:, None] * s_qt + head_q_i64[:, None] * s_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )

        region_size_c: tl.constexpr = TILES_PER_REGION * KV_TILE_C
        has_keys = (seqlen_k > 0) & (max_pos_q >= 0)
        if IS_LOCAL:
            r_start_raw = tl.maximum(0, min_pos_q - (WINDOW_SIZE_C - 1)) // region_size_c
        else:
            r_start_raw = tl.zeros((), dtype=tl.int32)
        r_end_incl = tl.minimum(max_pos_q, seqlen_k - 1) // region_size_c
        r_start = tl.where(has_keys, r_start_raw, 0)
        num_active = tl.where(has_keys, tl.maximum(0, r_end_incl - r_start_raw + 1), 0)

        s_k_blk = stride_k_blk + tl.zeros((), dtype=tl.int64)
        s_k_tok = stride_k_tok + tl.zeros((), dtype=tl.int64)
        s_k_h = stride_k_h + tl.zeros((), dtype=tl.int64)
        s_v_blk = stride_v_blk + tl.zeros((), dtype=tl.int64)
        s_v_tok = stride_v_tok + tl.zeros((), dtype=tl.int64)
        s_v_h = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_rel_t = stride_rel_t + tl.zeros((), dtype=tl.int64)
        s_rel_h = stride_rel_h + tl.zeros((), dtype=tl.int64)
        s_bt_b = stride_bt_b + tl.zeros((), dtype=tl.int64)
        s_bt_p = stride_bt_p + tl.zeros((), dtype=tl.int64)
        page_size_i64 = page_size + tl.zeros((), dtype=tl.int64)
        kv_zero_i64 = tl.zeros((), dtype=tl.int64)

        if SPLIT_MODE:
            s_po_t = stride_po_t + tl.zeros((), dtype=tl.int64)
            s_po_h = stride_po_h + tl.zeros((), dtype=tl.int64)
            s_po_s = stride_po_s + tl.zeros((), dtype=tl.int64)
            s_pl_t = stride_pl_t + tl.zeros((), dtype=tl.int64)
            s_pl_h = stride_pl_h + tl.zeros((), dtype=tl.int64)
            rem = max_slots - split_id
            n_iters = tl.where(rem > 0, (rem + num_splits - 1) // num_splits, 0)
            for it in range(0, n_iters):
                slot = split_id + it * num_splits
                slot_i64 = slot.to(tl.int64)
                if slot < num_active:
                    o_r, lse_r_log2 = _inkling2_compute_region(
                        q_blk,
                        pos_q,
                        tok_idx_i64,
                        head_q_i64,
                        row_valid,
                        min_pos_q,
                        max_pos_q,
                        r_start + slot,
                        seqlen_k,
                        kv_zero_i64,
                        b_i64,
                        kv_h_i64,
                        K_ptr,
                        V_ptr,
                        Rel_ptr,
                        BlockTable_ptr,
                        s_k_blk,
                        s_k_tok,
                        s_k_h,
                        s_v_blk,
                        s_v_tok,
                        s_v_h,
                        s_rel_t,
                        s_rel_h,
                        s_bt_b,
                        s_bt_p,
                        page_size_i64,
                        inv_scale,
                        scale_log2,
                        BM=BM,
                        KV_TILE_C=KV_TILE_C,
                        D_C=D_C,
                        TILES_PER_REGION=TILES_PER_REGION,
                        REL_EXTENT_C=REL_EXTENT_C,
                        WINDOW_SIZE_C=WINDOW_SIZE_C,
                        IS_LOCAL=IS_LOCAL,
                        IS_PAGED=True,
                        table_width=table_width,
                        num_blocks=num_blocks,
                    )
                    tl.store(
                        PartialO_ptr
                        + tok_idx_i64[:, None] * s_po_t
                        + head_q_i64[:, None] * s_po_h
                        + slot_i64 * s_po_s
                        + offs_d[None, :],
                        o_r,
                        mask=row_valid[:, None],
                    )
                    tl.store(
                        PartialLse_ptr
                        + tok_idx_i64 * s_pl_t
                        + head_q_i64 * s_pl_h
                        + slot_i64,
                        lse_r_log2,
                        mask=row_valid,
                    )
                else:
                    neg_inf = tl.full([BM], float("-inf"), dtype=tl.float32)
                    tl.store(
                        PartialLse_ptr
                        + tok_idx_i64 * s_pl_t
                        + head_q_i64 * s_pl_h
                        + slot_i64,
                        neg_inf,
                        mask=row_valid,
                    )
        else:
            o_tot = tl.zeros([BM, D_C], dtype=tl.float32)
            m_tot = tl.full([BM], float("-inf"), dtype=tl.float32)
            l_tot = tl.zeros([BM], dtype=tl.float32)
            for slot in range(0, num_active):
                o_r, lse_r_log2 = _inkling2_compute_region(
                    q_blk,
                    pos_q,
                    tok_idx_i64,
                    head_q_i64,
                    row_valid,
                    min_pos_q,
                    max_pos_q,
                    r_start + slot,
                    seqlen_k,
                    kv_zero_i64,
                    b_i64,
                    kv_h_i64,
                    K_ptr,
                    V_ptr,
                    Rel_ptr,
                    BlockTable_ptr,
                    s_k_blk,
                    s_k_tok,
                    s_k_h,
                    s_v_blk,
                    s_v_tok,
                    s_v_h,
                    s_rel_t,
                    s_rel_h,
                    s_bt_b,
                    s_bt_p,
                    page_size_i64,
                    inv_scale,
                    scale_log2,
                    BM=BM,
                    KV_TILE_C=KV_TILE_C,
                    D_C=D_C,
                    TILES_PER_REGION=TILES_PER_REGION,
                    REL_EXTENT_C=REL_EXTENT_C,
                    WINDOW_SIZE_C=WINDOW_SIZE_C,
                    IS_LOCAL=IS_LOCAL,
                    IS_PAGED=True,
                    table_width=table_width,
                    num_blocks=num_blocks,
                )
                o_tot, m_tot, l_tot = _inkling2_fold_region_block(o_tot, m_tot, l_tot, o_r, lse_r_log2)

            empty_tot = (l_tot == 0.0) | (l_tot != l_tot)
            inv_l = tl.div_rn(1.0, tl.where(empty_tot, 1.0, l_tot))
            o_fp32 = tl.where(empty_tot[:, None], 0.0, o_tot * inv_l[:, None])
            lse_log2 = tl.where(empty_tot, float("-inf"), m_tot + tl_lg2_ftz(l_tot))
            lse_nat = tl.where(empty_tot, float("-inf"), lse_log2 * _LN2_C)

            s_st = stride_sink_t + tl.zeros((), dtype=tl.int64)
            s_sh = stride_sink_h + tl.zeros((), dtype=tl.int64)
            sink = tl.load(
                Sinks_ptr + tok_idx_i64 * s_st + head_q_i64 * s_sh,
                mask=row_valid,
                other=0.0,
            ).to(tl.float32)
            sink_sig = tl.where(empty_tot, 0.0, _tl_sigmoid_exact(lse_nat - sink))

            if HAS_GATE:
                s_gt = stride_gate_t + tl.zeros((), dtype=tl.int64)
                s_gh = stride_gate_h + tl.zeros((), dtype=tl.int64)
                gate = tl.load(
                    Gate_ptr + tok_idx_i64[:, None] * s_gt + head_q_i64[:, None] * s_gh + offs_d[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                out_val = (o_fp32 * _tl_sigmoid_exact(gate)) * sink_sig[:, None]
            else:
                out_val = o_fp32 * sink_sig[:, None]

            s_ot = stride_out_t + tl.zeros((), dtype=tl.int64)
            s_oh = stride_out_h + tl.zeros((), dtype=tl.int64)
            tl.store(
                Out_ptr + tok_idx_i64[:, None] * s_ot + head_q_i64[:, None] * s_oh + offs_d[None, :],
                out_val.to(tl.bfloat16),
                mask=row_valid[:, None],
            )
            if STORE_LSE:
                s_lt = stride_lse_t + tl.zeros((), dtype=tl.int64)
                s_lh = stride_lse_h + tl.zeros((), dtype=tl.int64)
                tl.store(
                    Lse_ptr + tok_idx_i64 * s_lt + head_q_i64 * s_lh,
                    lse_nat,
                    mask=row_valid,
                )

    @triton.jit(do_not_specialize=["total_q", "num_slots"])
    def _inkling2_attn_ordered_merge_kernel(
        PartialO_ptr,
        PartialLse_ptr,
        Sinks_ptr,
        Gate_ptr,
        Out_ptr,
        Lse_ptr,
        total_q,
        num_slots,
        stride_po_t,
        stride_po_h,
        stride_po_s,
        stride_pl_t,
        stride_pl_h,
        stride_sink_t,
        stride_sink_h,
        stride_gate_t,
        stride_gate_h,
        stride_out_t,
        stride_out_h,
        stride_lse_t,
        stride_lse_h,
        HQ_C: tl.constexpr,
        D_C: tl.constexpr,
        HAS_GATE: tl.constexpr,
        STORE_LSE: tl.constexpr,
    ) -> None:
        """Strict ascending-order region merge + fused ``gate_sink`` epilogue (0-ULP match to virtual-split)."""
        row = tl.program_id(0).to(tl.int64)
        t = row // HQ_C
        h = row - t * HQ_C
        if t >= total_q + tl.zeros((), dtype=tl.int64):
            return

        offs_d = tl.arange(0, D_C).to(tl.int64)
        s_po_t = stride_po_t + tl.zeros((), dtype=tl.int64)
        s_po_h = stride_po_h + tl.zeros((), dtype=tl.int64)
        s_po_s = stride_po_s + tl.zeros((), dtype=tl.int64)
        s_pl_t = stride_pl_t + tl.zeros((), dtype=tl.int64)
        s_pl_h = stride_pl_h + tl.zeros((), dtype=tl.int64)

        po_row_base = PartialO_ptr + t * s_po_t + h * s_po_h
        pl_row_base = PartialLse_ptr + t * s_pl_t + h * s_pl_h

        o_tot = tl.zeros([D_C], dtype=tl.float32)
        m_tot = tl.full((), float("-inf"), dtype=tl.float32)
        l_tot = tl.zeros((), dtype=tl.float32)

        for slot in range(0, num_slots):
            slot_i64 = slot.to(tl.int64)
            local_lse = tl.load(pl_row_base + slot_i64)
            if local_lse != float("-inf"):
                o_r = tl.load(po_row_base + slot_i64 * s_po_s + offs_d)
                new_max = tl.maximum(m_tot, local_lse)
                old_scale = tl.where(m_tot == new_max, 1.0, tl_ex2_noftz(m_tot - new_max))
                new_scale = tl.where(local_lse == new_max, 1.0, tl_ex2_noftz(local_lse - new_max))
                o_tot = tl.fma(o_tot, old_scale, o_r * new_scale)
                l_tot = tl.fma(l_tot, old_scale, new_scale)
                m_tot = new_max

        empty_tot = (l_tot == 0.0) | (l_tot != l_tot)
        inv_l = tl.div_rn(1.0, tl.where(empty_tot, 1.0, l_tot))
        o_fp32 = tl.where(empty_tot, 0.0, o_tot * inv_l)
        lse_log2 = tl.where(empty_tot, float("-inf"), m_tot + tl_lg2_ftz(l_tot))
        lse_nat = tl.where(empty_tot, float("-inf"), lse_log2 * _LN2_C)

        s_st = stride_sink_t + tl.zeros((), dtype=tl.int64)
        s_sh = stride_sink_h + tl.zeros((), dtype=tl.int64)
        sink = tl.load(Sinks_ptr + t * s_st + h * s_sh).to(tl.float32)
        sink_sig = tl.where(empty_tot, 0.0, _tl_sigmoid_exact(lse_nat - sink))

        if HAS_GATE:
            s_gt = stride_gate_t + tl.zeros((), dtype=tl.int64)
            s_gh = stride_gate_h + tl.zeros((), dtype=tl.int64)
            gate = tl.load(Gate_ptr + t * s_gt + h * s_gh + offs_d).to(tl.float32)
            out_val = (o_fp32 * _tl_sigmoid_exact(gate)) * sink_sig
        else:
            out_val = o_fp32 * sink_sig

        s_ot = stride_out_t + tl.zeros((), dtype=tl.int64)
        s_oh = stride_out_h + tl.zeros((), dtype=tl.int64)
        tl.store(Out_ptr + t * s_ot + h * s_oh + offs_d, out_val.to(tl.bfloat16))
        if STORE_LSE:
            s_lt = stride_lse_t + tl.zeros((), dtype=tl.int64)
            s_lh = stride_lse_h + tl.zeros((), dtype=tl.int64)
            tl.store(Lse_ptr + t * s_lt + h * s_lh, lse_nat)

    # ------------------------------------------------------------------------
    # Atomic-Free SM100 Training Backward Kernels
    # ------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["total_q"])
    def _inkling2_bwd_preprocess_gate_sink_kernel(
        DO_ptr,
        OSink_ptr,
        LseNat_ptr,
        Sinks_ptr,
        Gate_ptr,
        DOSink_ptr,
        Delta_ptr,
        LseTot_ptr,
        DSinks_ptr,
        DGate_ptr,
        total_q,
        stride_do_t,
        stride_do_h,
        stride_os_t,
        stride_os_h,
        stride_lse_t,
        stride_lse_h,
        stride_s_t,
        stride_s_h,
        stride_g_t,
        stride_g_h,
        stride_dos_t,
        stride_dos_h,
        stride_dg_t,
        stride_dg_h,
        HQ_C: tl.constexpr,
        D_C: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ) -> None:
        """Fused gate + sink backward preprocessing: computes ``(dO_sink, Delta, lse_tot, d_sinks, d_gate)``."""
        row = tl.program_id(0).to(tl.int64)
        t = row // HQ_C
        h = row - t * HQ_C
        if t >= total_q + tl.zeros((), dtype=tl.int64):
            return

        offs_d = tl.arange(0, D_C).to(tl.int64)
        s_dot = stride_do_t + tl.zeros((), dtype=tl.int64)
        s_doh = stride_do_h + tl.zeros((), dtype=tl.int64)
        s_ost = stride_os_t + tl.zeros((), dtype=tl.int64)
        s_osh = stride_os_h + tl.zeros((), dtype=tl.int64)
        s_lt = stride_lse_t + tl.zeros((), dtype=tl.int64)
        s_lh = stride_lse_h + tl.zeros((), dtype=tl.int64)
        s_st = stride_s_t + tl.zeros((), dtype=tl.int64)
        s_sh = stride_s_h + tl.zeros((), dtype=tl.int64)

        dy = tl.load(DO_ptr + t * s_dot + h * s_doh + offs_d).to(tl.float32)
        o_sink = tl.load(OSink_ptr + t * s_ost + h * s_osh + offs_d).to(tl.float32)
        lse_nat = tl.load(LseNat_ptr + t * s_lt + h * s_lh).to(tl.float32)
        sink = tl.load(Sinks_ptr + t * s_st + h * s_sh).to(tl.float32)

        empty = lse_nat == float("-inf")
        sink_sig = tl.where(empty, 0.0, _tl_sigmoid_exact(lse_nat - sink))

        if HAS_GATE:
            s_gt = stride_g_t + tl.zeros((), dtype=tl.int64)
            s_gh = stride_g_h + tl.zeros((), dtype=tl.int64)
            s_dost = stride_dos_t + tl.zeros((), dtype=tl.int64)
            s_dosh = stride_dos_h + tl.zeros((), dtype=tl.int64)
            s_dgt = stride_dg_t + tl.zeros((), dtype=tl.int64)
            s_dgh = stride_dg_h + tl.zeros((), dtype=tl.int64)

            gate = tl.load(Gate_ptr + t * s_gt + h * s_gh + offs_d).to(tl.float32)
            gate_sig = _tl_sigmoid_exact(gate)
            d_o_sink = dy * gate_sig
            d_gate = (dy * o_sink) * (gate_sig * (1.0 - gate_sig))
            tl.store(DGate_ptr + t * s_dgt + h * s_dgh + offs_d, d_gate.to(DGate_ptr.dtype.element_ty))
            tl.store(DOSink_ptr + t * s_dost + h * s_dosh + offs_d, d_o_sink.to(tl.bfloat16))
        else:
            d_o_sink = dy

        delta = tl.sum(d_o_sink * o_sink, axis=0)
        d_sink = tl.where(empty, 0.0, -delta * (1.0 - sink_sig))

        m_ls = tl.maximum(lse_nat, sink)
        diff_ls = tl.abs(lse_nat - sink)
        lse_tot = tl.where(empty, sink, m_ls + _tl_libdevice.log1p(_tl_libdevice.exp(-diff_ls)))

        out_idx = t * HQ_C + h
        tl.store(Delta_ptr + out_idx, delta)
        tl.store(LseTot_ptr + out_idx, lse_tot)
        tl.store(DSinks_ptr + out_idx, d_sink.to(DSinks_ptr.dtype.element_ty))

    @triton.jit(do_not_specialize=["num_m_tiles"])
    def _inkling2_bwd_dq_drel_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        DOSink_ptr,
        Delta_ptr,
        LseTot_ptr,
        DQ_ptr,
        DRel_ptr,
        CuSeqlensQ_ptr,
        CuSeqlensK_ptr,
        stride_q_t,
        stride_q_h,
        stride_k_t,
        stride_k_h,
        stride_v_t,
        stride_v_h,
        stride_rel_t,
        stride_rel_h,
        stride_dos_t,
        stride_dos_h,
        stride_dq_t,
        stride_dq_h,
        stride_drel_t,
        stride_drel_h,
        softmax_scale,
        inv_scale,
        scale_log2,
        num_m_tiles,
        HQ_C: tl.constexpr,
        GQA_C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        D_C: tl.constexpr,
        REL_EXTENT_C: tl.constexpr,
        WINDOW_SIZE_C: tl.constexpr,
        IS_LOCAL: tl.constexpr,
    ) -> None:
        """Q-outer pass: computes ``dQ`` and atomic-free ``d_rel_logits`` simultaneously.

        Each ``(t, h, dist)`` entry of ``d_rel_logits`` corresponds to a unique
        ``(q_tile, head_q, k_pos)`` triple, so writes are 100% atomic-free.
        """
        pid = tl.program_id(0).to(tl.int64)
        head_q = tl.program_id(1)
        n_tiles = num_m_tiles + tl.zeros((), dtype=tl.int64)
        b_i64 = pid // n_tiles
        tile_m = pid % n_tiles
        h_i64 = head_q.to(tl.int64)
        kv_h_i64 = (head_q // GQA_C).to(tl.int64)

        q_start = tl.load(CuSeqlensQ_ptr + b_i64)
        q_end = tl.load(CuSeqlensQ_ptr + b_i64 + 1)
        q_len = q_end - q_start
        q_local_0 = tile_m * BM
        if q_local_0 >= q_len:
            return

        kv_start = tl.load(CuSeqlensK_ptr + b_i64)
        kv_end = tl.load(CuSeqlensK_ptr + b_i64 + 1)
        kv_start_i64 = kv_start.to(tl.int64)
        seqlen_k = kv_end - kv_start
        past = seqlen_k - q_len

        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, D_C).to(tl.int64)

        q_local = q_local_0 + offs_m
        row_valid = q_local < q_len
        tok_idx_i64 = tl.where(row_valid, q_start + q_local, 0).to(tl.int64)
        pos_q = past + q_local
        min_pos_q = past + q_local_0
        max_pos_q = past + tl.minimum(q_local_0 + BM, q_len) - 1

        s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
        s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
        s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
        s_kh = stride_k_h + tl.zeros((), dtype=tl.int64)
        s_vt = stride_v_t + tl.zeros((), dtype=tl.int64)
        s_vh = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_rel_t = stride_rel_t + tl.zeros((), dtype=tl.int64)
        s_rel_h = stride_rel_h + tl.zeros((), dtype=tl.int64)
        s_dost = stride_dos_t + tl.zeros((), dtype=tl.int64)
        s_dosh = stride_dos_h + tl.zeros((), dtype=tl.int64)
        s_drel_t = stride_drel_t + tl.zeros((), dtype=tl.int64)
        s_drel_h = stride_drel_h + tl.zeros((), dtype=tl.int64)

        q_blk = tl.load(
            Q_ptr + tok_idx_i64[:, None] * s_qt + h_i64 * s_qh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        do_blk = tl.load(
            DOSink_ptr + tok_idx_i64[:, None] * s_dost + h_i64 * s_dosh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        row_flat = tok_idx_i64 * HQ_C + h_i64
        delta = tl.load(Delta_ptr + row_flat, mask=row_valid, other=0.0)
        lse_tot_log2 = tl.load(LseTot_ptr + row_flat, mask=row_valid, other=0.0) * _LOG2_E_C

        dq_acc = tl.zeros([BM, D_C], dtype=tl.float32)

        has_keys = (seqlen_k > 0) & (max_pos_q >= 0)
        if IS_LOCAL:
            k_min = tl.maximum(0, min_pos_q - (WINDOW_SIZE_C - 1))
        else:
            k_min = tl.zeros((), dtype=tl.int32)
        k_max = tl.minimum(seqlen_k, max_pos_q + 1)
        kt_start = tl.where(has_keys, k_min // BN, 0)
        kt_stop = tl.where(has_keys & (k_max > k_min), (k_max + BN - 1) // BN, kt_start)

        for kt in range(kt_start, kt_stop):
            key0 = kt * BN
            k_pos = key0 + offs_n
            k_valid = k_pos < seqlen_k
            safe_k = tl.where(k_valid, k_pos, 0).to(tl.int64)

            k_blk = tl.load(
                K_ptr + (kv_start_i64 + safe_k)[:, None] * s_kt + kv_h_i64 * s_kh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )
            v_blk = tl.load(
                V_ptr + (kv_start_i64 + safe_k)[:, None] * s_vt + kv_h_i64 * s_vh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            )

            s = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32)
            dist = pos_q[:, None] - k_pos[None, :]
            in_rel = key0 + BN > min_pos_q - (REL_EXTENT_C - 1)
            if in_rel:
                has_bias = row_valid[:, None] & k_valid[None, :] & (dist >= 0) & (dist < REL_EXTENT_C)
                safe_dist = tl.where(has_bias, dist, 0).to(tl.int64)
                bias = tl.load(
                    Rel_ptr + tok_idx_i64[:, None] * s_rel_t + h_i64 * s_rel_h + safe_dist,
                    mask=has_bias,
                    other=0.0,
                ).to(tl.float32)
                s = tl.where(has_bias, tl.fma(bias, inv_scale, s), s)

            visible = row_valid[:, None] & k_valid[None, :] & (dist >= 0)
            if IS_LOCAL:
                visible = visible & (dist < WINDOW_SIZE_C)

            a_log2 = tl.where(visible, s * scale_log2 - lse_tot_log2[:, None], float("-inf"))
            p_sink = tl.where(visible, tl_ex2_ftz(a_log2), 0.0)
            dp = tl.dot(do_blk, tl.trans(v_blk), out_dtype=tl.float32)
            da = p_sink * (dp - delta[:, None])
            dq_acc = tl.dot(da.to(tl.bfloat16), k_blk, acc=dq_acc, out_dtype=tl.float32)

            if in_rel:
                write_rel = visible & (dist >= 0) & (dist < REL_EXTENT_C)
                safe_dist_w = tl.where(write_rel, dist, 0).to(tl.int64)
                tl.store(
                    DRel_ptr + tok_idx_i64[:, None] * s_drel_t + h_i64 * s_drel_h + safe_dist_w,
                    da.to(DRel_ptr.dtype.element_ty),
                    mask=write_rel,
                )

        s_dqt = stride_dq_t + tl.zeros((), dtype=tl.int64)
        s_dqh = stride_dq_h + tl.zeros((), dtype=tl.int64)
        tl.store(
            DQ_ptr + tok_idx_i64[:, None] * s_dqt + h_i64 * s_dqh + offs_d[None, :],
            (dq_acc * softmax_scale).to(DQ_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )

    @triton.jit(do_not_specialize=["num_n_tiles"])
    def _inkling2_bwd_dkv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        DOSink_ptr,
        Delta_ptr,
        LseTot_ptr,
        DK_ptr,
        DV_ptr,
        CuSeqlensQ_ptr,
        CuSeqlensK_ptr,
        stride_q_t,
        stride_q_h,
        stride_k_t,
        stride_k_h,
        stride_v_t,
        stride_v_h,
        stride_rel_t,
        stride_rel_h,
        stride_dos_t,
        stride_dos_h,
        stride_dk_t,
        stride_dk_h,
        stride_dv_t,
        stride_dv_h,
        softmax_scale,
        inv_scale,
        scale_log2,
        num_n_tiles,
        HQ_C: tl.constexpr,
        GQA_C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        D_C: tl.constexpr,
        REL_EXTENT_C: tl.constexpr,
        WINDOW_SIZE_C: tl.constexpr,
        IS_LOCAL: tl.constexpr,
    ) -> None:
        """KV-outer pass: accumulates ``dK`` and ``dV`` across all ``GQA_C`` heads in registers (zero atomics)."""
        pid = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1)
        n_tiles = num_n_tiles + tl.zeros((), dtype=tl.int64)
        b_i64 = pid // n_tiles
        tile_n = pid % n_tiles
        kv_h_i64 = kv_h.to(tl.int64)

        kv_start = tl.load(CuSeqlensK_ptr + b_i64)
        kv_end = tl.load(CuSeqlensK_ptr + b_i64 + 1)
        seqlen_k = kv_end - kv_start
        k_start = tile_n * BN
        if k_start >= seqlen_k:
            return

        q_start = tl.load(CuSeqlensQ_ptr + b_i64)
        q_end = tl.load(CuSeqlensQ_ptr + b_i64 + 1)
        q_len = q_end - q_start
        past = seqlen_k - q_len

        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, D_C).to(tl.int64)

        k_pos = k_start + offs_n
        k_valid = k_pos < seqlen_k
        safe_k = tl.where(k_valid, k_pos, 0).to(tl.int64)
        k_tok_i64 = kv_start.to(tl.int64) + safe_k
        k_end_valid = tl.minimum(k_start + BN, seqlen_k)

        s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
        s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
        s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
        s_kh = stride_k_h + tl.zeros((), dtype=tl.int64)
        s_vt = stride_v_t + tl.zeros((), dtype=tl.int64)
        s_vh = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_rel_t = stride_rel_t + tl.zeros((), dtype=tl.int64)
        s_rel_h = stride_rel_h + tl.zeros((), dtype=tl.int64)
        s_dost = stride_dos_t + tl.zeros((), dtype=tl.int64)
        s_dosh = stride_dos_h + tl.zeros((), dtype=tl.int64)

        k_blk = tl.load(
            K_ptr + k_tok_i64[:, None] * s_kt + kv_h_i64 * s_kh + offs_d[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )
        v_blk = tl.load(
            V_ptr + k_tok_i64[:, None] * s_vt + kv_h_i64 * s_vh + offs_d[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )

        dk_acc = tl.zeros([BN, D_C], dtype=tl.float32)
        dv_acc = tl.zeros([BN, D_C], dtype=tl.float32)

        has_q = q_len > 0
        q_min = tl.maximum(0, k_start - past)
        if IS_LOCAL:
            q_max = tl.minimum(q_len, k_end_valid - 1 + WINDOW_SIZE_C - past)
        else:
            q_max = q_len
        qt_start = tl.where(has_q, q_min // BM, 0)
        qt_stop = tl.where(has_q & (q_max > q_min), (q_max + BM - 1) // BM, qt_start)

        for g in range(0, GQA_C):
            h_i64 = (kv_h * GQA_C + g).to(tl.int64)
            for qt in range(qt_start, qt_stop):
                q_local_0 = qt * BM
                q_local = q_local_0 + offs_m
                q_valid = q_local < q_len
                tok_idx_i64 = tl.where(q_valid, q_start + q_local, 0).to(tl.int64)
                pos_q = past + q_local
                min_pos_q = past + q_local_0

                q_blk = tl.load(
                    Q_ptr + tok_idx_i64[:, None] * s_qt + h_i64 * s_qh + offs_d[None, :],
                    mask=q_valid[:, None],
                    other=0.0,
                )
                do_blk = tl.load(
                    DOSink_ptr + tok_idx_i64[:, None] * s_dost + h_i64 * s_dosh + offs_d[None, :],
                    mask=q_valid[:, None],
                    other=0.0,
                )
                row_flat = tok_idx_i64 * HQ_C + h_i64
                delta = tl.load(Delta_ptr + row_flat, mask=q_valid, other=0.0)
                lse_tot_log2 = tl.load(LseTot_ptr + row_flat, mask=q_valid, other=0.0) * _LOG2_E_C

                s = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32)
                dist = pos_q[:, None] - k_pos[None, :]
                if min_pos_q < k_end_valid - 1 + REL_EXTENT_C:
                    has_bias = q_valid[:, None] & k_valid[None, :] & (dist >= 0) & (dist < REL_EXTENT_C)
                    safe_dist = tl.where(has_bias, dist, 0).to(tl.int64)
                    bias = tl.load(
                        Rel_ptr + tok_idx_i64[:, None] * s_rel_t + h_i64 * s_rel_h + safe_dist,
                        mask=has_bias,
                        other=0.0,
                    ).to(tl.float32)
                    s = tl.where(has_bias, tl.fma(bias, inv_scale, s), s)

                visible = q_valid[:, None] & k_valid[None, :] & (dist >= 0)
                if IS_LOCAL:
                    visible = visible & (dist < WINDOW_SIZE_C)

                a_log2 = tl.where(visible, s * scale_log2 - lse_tot_log2[:, None], float("-inf"))
                p_sink = tl.where(visible, tl_ex2_ftz(a_log2), 0.0)
                dv_acc = tl.dot(tl.trans(p_sink.to(tl.bfloat16)), do_blk, acc=dv_acc, out_dtype=tl.float32)

                dp = tl.dot(do_blk, tl.trans(v_blk), out_dtype=tl.float32)
                da = p_sink * (dp - delta[:, None])
                dk_acc = tl.dot(tl.trans(da.to(tl.bfloat16)), q_blk, acc=dk_acc, out_dtype=tl.float32)

        s_dkt = stride_dk_t + tl.zeros((), dtype=tl.int64)
        s_dkh = stride_dk_h + tl.zeros((), dtype=tl.int64)
        s_dvt = stride_dv_t + tl.zeros((), dtype=tl.int64)
        s_dvh = stride_dv_h + tl.zeros((), dtype=tl.int64)
        tl.store(
            DK_ptr + k_tok_i64[:, None] * s_dkt + kv_h_i64 * s_dkh + offs_d[None, :],
            (dk_acc * softmax_scale).to(DK_ptr.dtype.element_ty),
            mask=k_valid[:, None],
        )
        tl.store(
            DV_ptr + k_tok_i64[:, None] * s_dvt + kv_h_i64 * s_dvh + offs_d[None, :],
            dv_acc.to(DV_ptr.dtype.element_ty),
            mask=k_valid[:, None],
        )

    @triton.jit(do_not_specialize=["num_tokens", "page_size", "num_blocks"])
    def _inkling2_write_kv_cache_paged_kernel(
        K_ptr,
        V_ptr,
        KCache_ptr,
        VCache_ptr,
        Slot_ptr,
        num_tokens,
        page_size,
        stride_k_t,
        stride_k_h,
        stride_v_t,
        stride_v_h,
        stride_kc_b,
        stride_kc_p,
        stride_kc_h,
        stride_vc_b,
        stride_vc_p,
        stride_vc_h,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        num_blocks=-1,
    ) -> None:
        """Write `[T, HKV, D]` K/V rows into paged `[num_blocks, page_size, HKV, D]` caches.

        Grid: `(num_tokens, hkv)` (`num_tokens` on `gridDim.x`, safe beyond 320K tokens).
        Uses `tl.int64` slot and stride arithmetic throughout; skips negative padding slots.
        """
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        num_tokens_i64 = num_tokens + tl.zeros((), dtype=tl.int64)
        if t >= num_tokens_i64:
            return
        slot = tl.load(Slot_ptr + t).to(tl.int64)
        if slot < 0:
            return
        ps = page_size + tl.zeros((), dtype=tl.int64)
        eff_nb = tl.where(
            num_blocks >= 0,
            num_blocks + tl.zeros((), dtype=tl.int64),
            (1 << 62) + tl.zeros((), dtype=tl.int64),
        )
        blk = slot // ps
        blk_valid = blk < eff_nb
        tl.device_assert(
            blk_valid,
            "inkling2_write_kv_cache_paged: slot block index out of bounds",
        )
        if not blk_valid:
            return
        off = slot - blk * ps
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = cols < HEAD_DIM

        s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
        s_kh = stride_k_h + tl.zeros((), dtype=tl.int64)
        s_vt = stride_v_t + tl.zeros((), dtype=tl.int64)
        s_vh = stride_v_h + tl.zeros((), dtype=tl.int64)
        s_kcb = stride_kc_b + tl.zeros((), dtype=tl.int64)
        s_kcp = stride_kc_p + tl.zeros((), dtype=tl.int64)
        s_kch = stride_kc_h + tl.zeros((), dtype=tl.int64)
        s_vcb = stride_vc_b + tl.zeros((), dtype=tl.int64)
        s_vcp = stride_vc_p + tl.zeros((), dtype=tl.int64)
        s_vch = stride_vc_h + tl.zeros((), dtype=tl.int64)

        k_val = tl.load(K_ptr + t * s_kt + h * s_kh + cols, mask=d_mask)
        v_val = tl.load(V_ptr + t * s_vt + h * s_vh + cols, mask=d_mask)
        tl.store(
            KCache_ptr + blk * s_kcb + off * s_kcp + h * s_kch + cols,
            k_val.to(KCache_ptr.dtype.element_ty),
            mask=d_mask,
        )
        tl.store(
            VCache_ptr + blk * s_vcb + off * s_vcp + h * s_vch + cols,
            v_val.to(VCache_ptr.dtype.element_ty),
            mask=d_mask,
        )


# ============================================================================
# Input Normalization & Validation Helpers
# ============================================================================


_CUDA_MAX_GRID_X: int = (1 << 31) - 1


def _resolve_inkling2_launch_max_seqlen_q(
    cu_q: torch.Tensor,
    mq: int,
    *,
    max_seqlen_q_provided: bool,
    batch: int,
    gqa: int,
    cta_bm: int,
    op_name: str,
) -> int:
    """Tighten omitted ``max_seqlen_q`` when worst-case flattened grid would overflow ``INT32_MAX``."""
    if max_seqlen_q_provided or batch <= 1 or mq <= 0:
        return mq
    worst_cute = int(batch) * ((int(mq) + int(cta_bm) - 1) // int(cta_bm)) * max(1, int(gqa))
    worst_triton = int(batch) * ((int(mq) + _BM - 1) // _BM)
    if worst_cute <= _CUDA_MAX_GRID_X and worst_triton <= _CUDA_MAX_GRID_X:
        return mq
    if cu_q.is_cuda and torch.cuda.is_current_stream_capturing():
        return mq
    from ..common.degradation import record_degradation

    record_degradation(
        "inkling2_attn",
        "inkling2_max_seqlen_q_missing_sync",
        (
            f"{op_name} omitted max_seqlen_q with batch={batch} and total_q={mq} "
            f"(worst-case gridDim.x={max(worst_cute, worst_triton)} > {_CUDA_MAX_GRID_X}); "
            "computing tight max(cu_q[1:] - cu_q[:-1]).item() host bound."
        ),
        bucket=f"{op_name}_b{batch}",
        severity="info",
        op_name=op_name,
        batch=int(batch),
        total_q=int(mq),
    )
    tight_mq = int((cu_q[1:] - cu_q[:-1]).max().item())  # host-sync-ok: tighten omitted max_seqlen_q when gridDim.x would overflow INT32_MAX outside capture
    return max(0, tight_mq)


def _normalize_varlen_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int | None,
    max_seqlen_k: int | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    bool,
    tuple[int, ...],
]:
    """Normalize 4D ``[B, T, H, D]`` or 3D packed ``[T, H, D]`` inputs into 3D packed form."""
    is_4d = q.ndim == 4
    if is_4d:
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("cu_seqlens_q/k must be None for 4D [B, T, H, D] inputs")
        b, tq, hq, d = q.shape
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape or k.shape[0] != b or k.shape[3] != d:
            raise ValueError(f"Mismatched 4D K/V shapes {tuple(k.shape)} vs Q {tuple(q.shape)}")
        tk, hkv = k.shape[1], k.shape[2]
        if rel_logits.shape[:3] != (b, tq, hq):
            raise ValueError(
                f"Expected rel_logits shape ({b}, {tq}, {hq}, E), got {tuple(rel_logits.shape)}"
            )
        if sinks.shape != (b, tq, hq):
            raise ValueError(f"Expected sinks shape ({b}, {tq}, {hq}), got {tuple(sinks.shape)}")
        if gate is not None and gate.shape != (b, tq, hq, d):
            raise ValueError(f"Expected gate shape ({b}, {tq}, {hq}, {d}), got {tuple(gate.shape)}")

        q3 = q.reshape(b * tq, hq, d)
        k3 = k.reshape(b * tk, hkv, d)
        v3 = v.reshape(b * tk, hkv, d)
        rel3 = rel_logits.reshape(b * tq, hq, rel_logits.shape[-1])
        sinks2 = sinks.reshape(b * tq, hq)
        gate3 = gate.reshape(b * tq, hq, d) if gate is not None else None
        cu_q = torch.arange(0, (b + 1) * tq, tq, dtype=torch.int32, device=q.device)
        cu_k = torch.arange(0, (b + 1) * tk, tk, dtype=torch.int32, device=q.device)
        return q3, k3, v3, rel3, sinks2, gate3, cu_q, cu_k, tq, tk, True, (b, tq)

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"Expected 3D [T, H, D] or 4D [B, T, H, D] Q/K/V, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    total_q, hq, d = q.shape
    total_k, hkv, dk = k.shape
    if k.shape != v.shape or dk != d:
        raise ValueError(f"Mismatched 3D K/V shapes {tuple(k.shape)}/{tuple(v.shape)} vs D={d}")
    if rel_logits.ndim != 3 or rel_logits.shape[:2] != (total_q, hq):
        raise ValueError(
            f"Expected rel_logits shape ({total_q}, {hq}, E), got {tuple(rel_logits.shape)}"
        )
    if sinks.shape != (total_q, hq):
        raise ValueError(f"Expected sinks shape ({total_q}, {hq}), got {tuple(sinks.shape)}")
    if gate is not None and gate.shape != (total_q, hq, d):
        raise ValueError(f"Expected gate shape ({total_q}, {hq}, {d}), got {tuple(gate.shape)}")

    if cu_seqlens_q is None:
        cu_q = torch.tensor([0, total_q], dtype=torch.int32, device=q.device)
    else:
        cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
        if not cu_q.is_contiguous():
            cu_q = cu_q.contiguous()
    if cu_seqlens_k is None:
        if cu_seqlens_q is not None and total_k == total_q:
            cu_k = cu_q
        else:
            cu_k = torch.tensor([0, total_k], dtype=torch.int32, device=q.device)
    else:
        cu_k = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)
        if not cu_k.is_contiguous():
            cu_k = cu_k.contiguous()

    if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape != cu_k.shape or cu_q.shape[0] < 2:
        raise ValueError(
            f"cu_seqlens_q {tuple(cu_q.shape)} and cu_seqlens_k {tuple(cu_k.shape)} must match 1D [B+1] (B >= 1)"
        )

    mq = total_q if max_seqlen_q is None else int(max_seqlen_q)
    mk = total_k if max_seqlen_k is None else int(max_seqlen_k)
    return q, k, v, rel_logits, sinks, gate, cu_q, cu_k, mq, mk, False, (total_q,)


# ============================================================================
# Pure-PyTorch Oracles (Gate 2 Semantic Oracle + Frozen Fixed-Region Oracle)
# ============================================================================


def inkling2_attention_semantic_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    is_local: bool = False,
    window_size: int = W_SWA,
    softmax_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Untouched HF semantic oracle (concatenated ``[logits, sink]`` softmax + sigmoid gate).

    Matches ``transformers.models.inkling2.modeling_inkling2.eager_attention_forward``
    followed by ``Inkling2GatedOutputProjection`` sigmoid gating in FP32/FP64.
    """
    q3, k3, v3, rel3, sinks2, gate3, cu_q, cu_k, _, _, is_4d, lead = _normalize_varlen_inputs(
        q, k, v, rel_logits, sinks, gate, cu_seqlens_q, cu_seqlens_k, None, None
    )
    total_q, hq, d = q3.shape
    hkv = k3.shape[1]
    if hq % hkv != 0:
        raise ValueError(f"HQ={hq} must be divisible by HKV={hkv}")
    gqa = hq // hkv
    rel_extent = rel3.shape[2]
    scale = _resolve_softmax_scale(d, softmax_scale)
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    out3 = torch.zeros((total_q, hq, d), dtype=work_dtype, device=q.device)
    cu_q_list = cu_q.tolist()  # host-sync-ok: CPU/reference oracle only
    cu_k_list = cu_k.tolist()  # host-sync-ok: CPU/reference oracle only
    batch = len(cu_q_list) - 1

    for b in range(batch):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_k_list[b], cu_k_list[b + 1]
        ql, kl = qe - qs, ke - ks
        if ql <= 0:
            continue
        if kl <= 0:
            continue
        past = kl - ql
        qb = q3[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, D]
        kb = k3[ks:ke].to(work_dtype).transpose(0, 1).repeat_interleave(gqa, dim=0)  # [HQ, kl, D]
        vb = v3[ks:ke].to(work_dtype).transpose(0, 1).repeat_interleave(gqa, dim=0)  # [HQ, kl, D]
        relb = rel3[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, E]
        sb = sinks2[qs:qe].to(work_dtype).transpose(0, 1).unsqueeze(-1)  # [HQ, ql, 1]

        logits = torch.matmul(qb, kb.transpose(-1, -2)) * scale
        pos_q = torch.arange(past, past + ql, device=q.device, dtype=torch.long)[:, None]
        pos_k = torch.arange(0, kl, device=q.device, dtype=torch.long)[None, :]
        dist = pos_q - pos_k
        in_rel = (dist >= 0) & (dist < rel_extent)
        gather_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(hq, ql, kl)
        bias = relb.gather(-1, gather_idx).masked_fill(~in_rel.unsqueeze(0), 0.0)
        logits = logits + bias

        visible = dist >= 0
        if is_local:
            visible = visible & (dist < window_size)
        logits = logits.masked_fill(~visible.unsqueeze(0), float("-inf"))

        combined = torch.cat([logits, sb], dim=-1)
        probs = torch.softmax(combined, dim=-1)[..., :-1]
        ob = torch.matmul(probs, vb).transpose(0, 1)  # [ql, HQ, D]
        if gate3 is not None:
            gb = torch.sigmoid(gate3[qs:qe].to(work_dtype))
            ob = ob * gb
        out3[qs:qe] = ob

    out_cast = out3.to(q.dtype)
    return out_cast.view(*lead, hq, d) if is_4d else out_cast


def _materialize_paged_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather paged ``[num_blocks, page_size, HKV, D]`` KV into contiguous varlen form (CPU/reference)."""
    batch = int(seqused_k.shape[0])
    page_size = int(key_cache.shape[1])
    hkv, d = int(key_cache.shape[2]), int(key_cache.shape[3])
    seq_lens = seqused_k.tolist()  # host-sync-ok: CPU/reference oracle only
    bt_list = block_table.tolist()  # host-sync-ok: CPU/reference oracle only
    ks_list = []
    vs_list = []
    cu_k = [0]
    for b in range(batch):
        kl = int(seq_lens[b])  # host-sync-ok: CPU/reference oracle only
        cu_k.append(cu_k[-1] + kl)
        if kl == 0:
            continue
        k_seq = torch.empty((kl, hkv, d), dtype=key_cache.dtype, device=key_cache.device)
        v_seq = torch.empty((kl, hkv, d), dtype=value_cache.dtype, device=value_cache.device)
        for pos in range(0, kl, page_size):
            n = min(page_size, kl - pos)
            blk = int(bt_list[b][pos // page_size])  # host-sync-ok: CPU/reference oracle only
            k_seq[pos : pos + n] = key_cache[blk, :n]
            v_seq[pos : pos + n] = value_cache[blk, :n]
        ks_list.append(k_seq)
        vs_list.append(v_seq)
    if ks_list:
        k_cat = torch.cat(ks_list, dim=0)
        v_cat = torch.cat(vs_list, dim=0)
    else:
        k_cat = torch.empty((0, hkv, d), dtype=key_cache.dtype, device=key_cache.device)
        v_cat = torch.empty((0, hkv, d), dtype=value_cache.dtype, device=value_cache.device)
    return k_cat, v_cat, torch.tensor(cu_k, dtype=torch.int32, device=key_cache.device)


def inkling2_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    kv_tile: int = KV_TILE,
    softmax_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching the frozen Inkling-2 fixed-region contract.

    Follows the identical region partition (``R_GLOBAL=512`` / ``R_SWA=256``),
    ``KV_TILE=64`` sub-tiling, lazy rescale ``-8.0``, BF16 ``P`` cast, unsheared
    ``rel_logits`` addition, strict ascending log2 region fold, and ``gate_sink``
    epilogue across both contiguous/varlen and paged KV inputs.
    """
    if block_table is not None:
        if seqused_k is None:
            raise ValueError("block_table requires seqused_k")
        k_mat, v_mat, cu_k_mat = _materialize_paged_kv(k, v, block_table, seqused_k)
        if q.ndim == 4:
            b, tq, hq, d = q.shape
            q_in = q.reshape(b * tq, hq, d)
            rel_in = rel_logits.reshape(b * tq, hq, rel_logits.shape[-1])
            sinks_in = sinks.reshape(b * tq, hq)
            gate_in = gate.reshape(b * tq, hq, d) if gate is not None else None
            cu_q_in = torch.arange(0, (b + 1) * tq, tq, dtype=torch.int32, device=q.device)
            was_4d = True
            lead = (b, tq)
        else:
            q_in, rel_in, sinks_in, gate_in = q, rel_logits, sinks, gate
            cu_q_in = (
                cu_seqlens_q
                if cu_seqlens_q is not None
                else torch.arange(0, seqused_k.shape[0] + 1, dtype=torch.int32, device=q.device)
            )
            was_4d = False
            lead = (q.shape[0],)
        res = inkling2_attention_reference(
            q_in,
            k_mat,
            v_mat,
            rel_in,
            sinks_in,
            gate_in,
            is_local=is_local,
            window_size=window_size,
            region_size=region_size,
            kv_tile=kv_tile,
            softmax_scale=softmax_scale,
            cu_seqlens_q=cu_q_in,
            cu_seqlens_k=cu_k_mat,
            return_lse=return_lse,
        )
        if was_4d:
            if return_lse:
                out_t, lse_t = res
                return out_t.view(*lead, q.shape[2], q.shape[3]), lse_t.view(*lead, q.shape[2])
            return res.view(*lead, q.shape[2], q.shape[3])
        return res

    q3, k3, v3, rel3, sinks2, gate3, cu_q, cu_k, _, _, is_4d, lead = _normalize_varlen_inputs(
        q, k, v, rel_logits, sinks, gate, cu_seqlens_q, cu_seqlens_k, None, None
    )
    total_q, hq, d = q3.shape
    hkv = k3.shape[1]
    if hq % hkv != 0:
        raise ValueError(f"HQ={hq} must be divisible by HKV={hkv}")
    gqa = hq // hkv
    rel_extent = rel3.shape[2]
    r_size = _resolve_region_size(is_local, region_size, kv_tile=kv_tile)
    scale = _resolve_softmax_scale(d, softmax_scale)
    inv_scale = 1.0 / scale
    scale_log2 = scale * LOG2_E
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    p_cast_dtype = torch.bfloat16 if q.dtype == torch.bfloat16 else work_dtype

    out3 = torch.zeros((total_q, hq, d), dtype=q.dtype, device=q.device)
    lse2 = torch.full((total_q, hq), float("-inf"), dtype=torch.float32, device=q.device)

    cu_q_list = cu_q.tolist()  # host-sync-ok: CPU/reference oracle only
    cu_k_list = cu_k.tolist()  # host-sync-ok: CPU/reference oracle only
    batch = len(cu_q_list) - 1

    for b in range(batch):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_k_list[b], cu_k_list[b + 1]
        ql, kl = qe - qs, ke - ks
        if ql <= 0:
            continue
        past = kl - ql
        qb = q3[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, D]
        kb = k3[ks:ke].to(work_dtype).transpose(0, 1).repeat_interleave(gqa, dim=0)  # [HQ, kl, D]
        vb = v3[ks:ke].to(work_dtype).transpose(0, 1).repeat_interleave(gqa, dim=0)  # [HQ, kl, D]
        relb = rel3[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, E]
        sb = sinks2[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql]

        pos_q = torch.arange(past, past + ql, device=q.device, dtype=torch.long)  # [ql]
        o_tot = torch.zeros((hq, ql, d), dtype=work_dtype, device=q.device)
        m_tot = torch.full((hq, ql), float("-inf"), dtype=work_dtype, device=q.device)
        l_tot = torch.zeros((hq, ql), dtype=work_dtype, device=q.device)

        num_regions = (kl + r_size - 1) // r_size if kl > 0 else 0
        for r in range(num_regions):
            r_base = r * r_size
            m_r = torch.full((hq, ql), float("-inf"), dtype=work_dtype, device=q.device)
            l_r = torch.zeros((hq, ql), dtype=work_dtype, device=q.device)
            acc_r = torch.zeros((hq, ql, d), dtype=work_dtype, device=q.device)

            for sub_off in range(0, r_size, kv_tile):
                key0 = r_base + sub_off
                if key0 >= kl:
                    break
                key1 = min(kl, key0 + kv_tile)
                pos_k = torch.arange(key0, key1, device=q.device, dtype=torch.long)
                dist = pos_q[:, None] - pos_k[None, :]  # [ql, tk_sub]

                s = torch.matmul(qb, kb[:, key0:key1, :].transpose(-1, -2))  # [HQ, ql, tk_sub]
                in_rel = (dist >= 0) & (dist < rel_extent)
                if in_rel.any():
                    g_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(hq, ql, key1 - key0)
                    bias = relb.gather(-1, g_idx)
                    s = torch.where(in_rel.unsqueeze(0), s + bias * inv_scale, s)

                visible = dist >= 0
                if is_local:
                    visible = visible & (dist < window_size)
                s = s.masked_fill(~visible.unsqueeze(0), float("-inf"))

                m_tile = s.max(dim=-1).values
                tile_empty = m_tile == float("-inf")
                m_new = torch.where(tile_empty, m_r, torch.maximum(m_r, m_tile))
                m_safe = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
                alpha_log2 = (m_r - m_safe) * scale_log2
                keep = tile_empty | (alpha_log2 >= LAZY_RESCALE_LOG2)
                alpha = torch.where(keep, torch.ones_like(alpha_log2), torch.pow(2.0, alpha_log2))
                m_use_raw = torch.where(keep, m_r, m_safe)
                m_use = torch.where(
                    m_use_raw == float("-inf"), torch.zeros_like(m_use_raw), m_use_raw
                )
                m_r = torch.where(keep, m_r, m_new)

                x = s * scale_log2 - (m_use * scale_log2).unsqueeze(-1)
                p = torch.pow(2.0, x)
                p = torch.where(visible.unsqueeze(0), p, torch.zeros_like(p))
                l_r = torch.where(tile_empty, l_r, l_r * alpha + p.sum(dim=-1))
                p_cast = p.to(p_cast_dtype).to(work_dtype)
                pv = torch.matmul(p_cast, vb[:, key0:key1, :])
                acc_r = torch.where(tile_empty.unsqueeze(-1), acc_r, acc_r * alpha.unsqueeze(-1) + pv)

            empty_r = (l_r == 0.0) | torch.isnan(l_r)
            inv_l_r = 1.0 / torch.where(empty_r, torch.ones_like(l_r), l_r)
            o_r = torch.where(empty_r.unsqueeze(-1), torch.zeros_like(acc_r), acc_r * inv_l_r.unsqueeze(-1))
            lse_r_log2 = torch.where(
                empty_r,
                torch.full_like(m_r, float("-inf")),
                m_r * scale_log2 + torch.log2(torch.where(empty_r, torch.ones_like(l_r), l_r)),
            )

            valid_r = lse_r_log2 != float("-inf")
            new_max = torch.where(valid_r, torch.maximum(m_tot, lse_r_log2), m_tot)
            old_scale = torch.where(
                valid_r,
                torch.where(m_tot == new_max, torch.ones_like(m_tot), torch.pow(2.0, m_tot - new_max)),
                torch.ones_like(m_tot),
            )
            new_scale = torch.where(
                valid_r,
                torch.where(
                    lse_r_log2 == new_max,
                    torch.ones_like(lse_r_log2),
                    torch.pow(2.0, lse_r_log2 - new_max),
                ),
                torch.zeros_like(lse_r_log2),
            )
            o_tot = torch.where(
                valid_r.unsqueeze(-1),
                o_tot * old_scale.unsqueeze(-1) + o_r * new_scale.unsqueeze(-1),
                o_tot,
            )
            l_tot = torch.where(valid_r, l_tot * old_scale + new_scale, l_tot)
            m_tot = new_max

        empty_tot = (l_tot == 0.0) | torch.isnan(l_tot)
        inv_l = 1.0 / torch.where(empty_tot, torch.ones_like(l_tot), l_tot)
        o_fp = torch.where(empty_tot.unsqueeze(-1), torch.zeros_like(o_tot), o_tot * inv_l.unsqueeze(-1))
        lse_log2 = torch.where(
            empty_tot,
            torch.full_like(m_tot, float("-inf")),
            m_tot + torch.log2(torch.where(empty_tot, torch.ones_like(l_tot), l_tot)),
        )
        lse_nat = torch.where(empty_tot, torch.full_like(lse_log2, float("-inf")), lse_log2 * LN2)
        sink_sig = torch.where(empty_tot, torch.zeros_like(lse_nat), torch.sigmoid(lse_nat - sb))

        o_t = o_fp.transpose(0, 1)  # [ql, HQ, D]
        sink_t = sink_sig.transpose(0, 1).unsqueeze(-1)  # [ql, HQ, 1]
        if gate3 is not None:
            gate_sig = torch.sigmoid(gate3[qs:qe].to(work_dtype))
            out_b = (o_t * gate_sig) * sink_t
        else:
            out_b = o_t * sink_t
        out3[qs:qe] = out_b.to(q.dtype)
        lse2[qs:qe] = lse_nat.transpose(0, 1).to(torch.float32)

    out_ret = out3.view(*lead, hq, d) if is_4d else out3
    lse_ret = lse2.view(*lead, hq) if is_4d else lse2
    return (out_ret, lse_ret) if return_lse else out_ret


def _ref_attention_backward(
    d_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    is_local: bool,
    window_size: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact pure-PyTorch analytical backward (used on CPU and FP64 gradcheck)."""
    total_q, hq, d = q.shape
    total_k, hkv, _ = k.shape
    gqa = hq // hkv
    rel_extent = rel_logits.shape[2]
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    dq = torch.zeros((total_q, hq, d), dtype=work_dtype, device=q.device)
    dk = torch.zeros((total_k, hkv, d), dtype=work_dtype, device=q.device)
    dv = torch.zeros((total_k, hkv, d), dtype=work_dtype, device=q.device)
    d_rel = torch.zeros_like(rel_logits, dtype=work_dtype)
    d_sinks = torch.zeros_like(sinks, dtype=work_dtype)
    d_gate = torch.zeros_like(gate, dtype=work_dtype) if gate is not None else None

    cu_q_list = cu_q.tolist()  # host-sync-ok: CPU/reference oracle only
    cu_k_list = cu_k.tolist()  # host-sync-ok: CPU/reference oracle only
    batch = len(cu_q_list) - 1

    for b in range(batch):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_k_list[b], cu_k_list[b + 1]
        ql, kl = qe - qs, ke - ks
        if ql <= 0 or kl <= 0:
            continue
        past = kl - ql

        qb = q[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, D]
        kb_hkv = k[ks:ke].to(work_dtype).transpose(0, 1)  # [HKV, kl, D]
        vb_hkv = v[ks:ke].to(work_dtype).transpose(0, 1)  # [HKV, kl, D]
        kb = kb_hkv.repeat_interleave(gqa, dim=0)
        vb = vb_hkv.repeat_interleave(gqa, dim=0)
        relb = rel_logits[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, E]
        sb = sinks[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql]
        dyb = d_out[qs:qe].to(work_dtype).transpose(0, 1)  # [HQ, ql, D]

        pos_q = torch.arange(past, past + ql, device=q.device, dtype=torch.long)[:, None]
        pos_k = torch.arange(0, kl, device=q.device, dtype=torch.long)[None, :]
        dist = pos_q - pos_k
        in_rel = (dist >= 0) & (dist < rel_extent)
        g_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(hq, ql, kl)
        bias = relb.gather(-1, g_idx).masked_fill(~in_rel.unsqueeze(0), 0.0)

        logits = torch.matmul(qb, kb.transpose(-1, -2)) * softmax_scale + bias
        visible = dist >= 0
        if is_local:
            visible = visible & (dist < window_size)
        logits = logits.masked_fill(~visible.unsqueeze(0), float("-inf"))

        lse_nat = torch.logsumexp(logits, dim=-1)  # [HQ, ql]
        empty = lse_nat == float("-inf")
        lse_tot = torch.where(empty, sb, torch.logaddexp(lse_nat, sb))
        sink_sig = torch.where(empty, torch.zeros_like(lse_nat), torch.sigmoid(lse_nat - sb))
        p_sink = torch.where(visible.unsqueeze(0), torch.exp(logits - lse_tot.unsqueeze(-1)), 0.0)
        o_sink = torch.matmul(p_sink, vb)  # [HQ, ql, D]

        if gate is not None:
            gb = gate[qs:qe].to(work_dtype).transpose(0, 1)
            gate_sig = torch.sigmoid(gb)
            do_sink = dyb * gate_sig
            d_gate_b = (dyb * o_sink) * (gate_sig * (1.0 - gate_sig))
            assert d_gate is not None
            d_gate[qs:qe] = d_gate_b.transpose(0, 1)
        else:
            do_sink = dyb

        delta = (do_sink * o_sink).sum(dim=-1)  # [HQ, ql]
        d_sinks[qs:qe] = torch.where(empty, torch.zeros_like(delta), -delta * (1.0 - sink_sig)).transpose(0, 1)

        dp = torch.matmul(do_sink, vb.transpose(-1, -2))  # [HQ, ql, kl]
        da = p_sink * (dp - delta.unsqueeze(-1))  # [HQ, ql, kl]

        dq_b = torch.matmul(da, kb) * softmax_scale
        dk_b = (torch.matmul(da.transpose(-1, -2), qb) * softmax_scale).view(hkv, gqa, kl, d).sum(dim=1)
        dv_b = torch.matmul(p_sink.transpose(-1, -2), do_sink).view(hkv, gqa, kl, d).sum(dim=1)

        dq[qs:qe] = dq_b.transpose(0, 1)
        dk[ks:ke] = dk_b.transpose(0, 1)
        dv[ks:ke] = dv_b.transpose(0, 1)

        write_rel = (visible & in_rel).unsqueeze(0).expand(hq, ql, kl)
        d_rel_b = torch.zeros((hq, ql, rel_extent), dtype=work_dtype, device=q.device)
        d_rel_b.scatter_add_(-1, g_idx, torch.where(write_rel, da, torch.zeros_like(da)))
        d_rel[qs:qe] = d_rel_b.transpose(0, 1)

    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        d_rel.to(rel_logits.dtype),
        d_sinks.to(sinks.dtype),
        d_gate.to(gate.dtype) if (d_gate is not None and gate is not None) else None,
    )


# ============================================================================
# SM100 Forward, Paged Decode, Backward & Autograd Public Entry Points
# ============================================================================


def _resolve_optional_rel_3d(
    rel_logits: torch.Tensor | None,
    r_eff: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    *,
    is_4d: bool,
    lead: tuple[int, ...],
    total_q: int,
    hq: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Validate and flatten either materialized ``rel_logits`` or on-the-fly ``(r_eff, rel_proj)``."""
    if rel_logits is not None:
        if is_4d:
            if rel_logits.shape[:3] != (*lead, hq):
                raise ValueError(
                    f"Expected rel_logits shape {(*lead, hq, 'E')}, got {tuple(rel_logits.shape)}"
                )
            rel3 = rel_logits.reshape(total_q, hq, rel_logits.shape[-1])
        else:
            if rel_logits.ndim != 3 or rel_logits.shape[:2] != (total_q, hq):
                raise ValueError(
                    f"Expected rel_logits shape ({total_q}, {hq}, E), got {tuple(rel_logits.shape)}"
                )
            rel3 = rel_logits
        return rel3, None, None

    if r_eff is None or rel_proj is None:
        raise ValueError("Provide either `rel_logits` or both `r_eff` and `rel_proj`")
    if is_4d:
        if r_eff.shape[:3] != (*lead, hq):
            raise ValueError(f"Expected r_eff shape {(*lead, hq, D_REL)}, got {tuple(r_eff.shape)}")
        r_eff3 = r_eff.reshape(total_q, hq, r_eff.shape[-1])
    else:
        if r_eff.ndim != 3 or r_eff.shape[:2] != (total_q, hq):
            raise ValueError(f"Expected r_eff shape ({total_q}, {hq}, {D_REL}), got {tuple(r_eff.shape)}")
        r_eff3 = r_eff
    if rel_proj.ndim != 2 or int(rel_proj.shape[0]) != int(r_eff3.shape[-1]):
        raise ValueError(
            f"Expected rel_proj shape ({int(r_eff3.shape[-1])}, E), got {tuple(rel_proj.shape)}"
        )
    return None, r_eff3, rel_proj


def _validate_sm100_common(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> tuple[int, int, int, int, int]:
    hq, d = int(q.shape[-2]), int(q.shape[-1])
    hkv = int(k.shape[-2])
    if hq % hkv != 0:
        raise ValueError(f"HQ={hq} must be divisible by HKV={hkv}")
    if d != _DEFAULT_HEAD_DIM:
        raise ValueError(f"SM100 Inkling-2 attention requires head_dim={_DEFAULT_HEAD_DIM}, got {d}")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("SM100 Inkling-2 attention requires BF16 Q/K/V")
    if rel_logits is not None:
        if rel_logits.dtype != torch.bfloat16:
            raise ValueError(f"SM100 Inkling-2 attention requires BF16 rel_logits, got {rel_logits.dtype}")
        if rel_logits.stride(-1) != 1:
            raise ValueError("rel_logits must have unit last-dim stride")
        rel_extent = int(rel_logits.shape[-1])
    else:
        if r_eff is None or rel_proj is None:
            raise ValueError("SM100 Inkling-2 attention requires `rel_logits` or `(r_eff, rel_proj)`")
        if r_eff.dtype != torch.bfloat16 or rel_proj.dtype != torch.bfloat16:
            raise ValueError("SM100 Inkling-2 attention requires BF16 r_eff and rel_proj")
        if r_eff.stride(-1) != 1:
            raise ValueError("r_eff must have unit last-dim stride")
        if rel_proj.stride(-1) != 1 and not rel_proj.transpose(0, 1).is_contiguous():
            raise ValueError("rel_proj must have unit last-dim stride or contiguous transpose")
        rel_extent = int(rel_proj.shape[1])
    if sinks.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported sinks dtype {sinks.dtype}")
    if gate is not None and gate.dtype != torch.bfloat16:
        raise ValueError(f"SM100 Inkling-2 attention requires BF16 gate, got {gate.dtype}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have unit last-dim stride")
    if gate is not None and gate.stride(-1) != 1:
        raise ValueError("gate must have unit last-dim stride")
    gqa = hq // hkv
    return hq, hkv, gqa, d, rel_extent


def inkling2_attention_forward_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    o_sink: torch.Tensor | None = None,
    return_lse: bool = False,
    return_o_sink: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Contiguous / packed-varlen ``0-ULP`` forward (Training ``F`` & Contiguous Prefill ``P``).

    Supports both 3D packed ``[T, H, D]`` (with ``cu_seqlens_q``/``cu_seqlens_k``) and
    4D dense ``[B, T, H, D]`` inputs, with either materialized ``rel_logits`` or
    on-the-fly ``(r_eff, rel_proj)`` (``64x`` HBM reduction). Dispatches unconditionally
    to SM100 CuTe ``tcgen05`` :class:`Inkling2PrefillSm100` on SM100 GPUs (with Triton
    fallback on non-SM100 CUDA / non-standard geometry) and the matching fixed-region
    PyTorch reference on CPU / FP64 gradcheck.
    """
    is_4d_in = q.ndim == 4
    dummy_rel = (
        rel_logits
        if rel_logits is not None
        else (
            r_eff
            if r_eff is not None
            else torch.empty(0, device=q.device)
        )
    )
    if rel_logits is None and (r_eff is None or rel_proj is None):
        raise ValueError("Provide either `rel_logits` or both `r_eff` and `rel_proj`")
    q3, k3, v3, _, sinks2, gate3, cu_q, cu_k, mq, _, is_4d, lead = _normalize_varlen_inputs(
        q, k, v, dummy_rel, sinks, gate, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, None
    )
    total_q, hq, d = q3.shape
    rel3, r_eff3, rel_proj2 = _resolve_optional_rel_3d(
        rel_logits, r_eff, rel_proj, is_4d=is_4d_in, lead=lead, total_q=total_q, hq=hq
    )
    r_size = _resolve_region_size(is_local, region_size)
    scale = _resolve_softmax_scale(d, softmax_scale)

    if not q3.is_cuda or q3.dtype != torch.bfloat16:
        if rel3 is not None:
            rel_ref = rel3
        elif q3.dtype == torch.bfloat16:
            rel_ref = inkling2_dot16_otf_reference(r_eff3, rel_proj2)
        else:
            work_dt = torch.float64 if q3.dtype == torch.float64 else torch.float32
            rel_ref = torch.matmul(r_eff3.to(work_dt), rel_proj2.to(work_dt)).to(q3.dtype)
        res = inkling2_attention_reference(
            q3,
            k3,
            v3,
            rel_ref,
            sinks2,
            gate3,
            is_local=is_local,
            window_size=window_size,
            region_size=r_size,
            softmax_scale=scale,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            return_lse=True,
        )
        out3, lse2 = res
        if out is not None:
            out.view_as(out3).copy_(out3)
            out3 = out.view_as(out3)
        if lse is not None:
            lse.view_as(lse2).copy_(lse2)
            lse2 = lse.view_as(lse2)
        osink3 = None
        if return_o_sink:
            if gate3 is None:
                osink3 = out3
            else:
                osink3 = inkling2_attention_reference(
                    q3,
                    k3,
                    v3,
                    rel_ref,
                    sinks2,
                    None,
                    is_local=is_local,
                    window_size=window_size,
                    region_size=r_size,
                    softmax_scale=scale,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    return_lse=False,
                )
                if o_sink is not None:
                    o_sink.view_as(osink3).copy_(osink3)
                    osink3 = o_sink.view_as(osink3)
        out_r = out3.view(*lead, hq, d) if is_4d else out3
        lse_r = lse2.view(*lead, hq) if is_4d else lse2
        os_r = (osink3.view(*lead, hq, d) if (is_4d and osink3 is not None) else osink3)
        if return_lse and return_o_sink:
            return out_r, lse_r, os_r
        if return_lse:
            return out_r, lse_r
        if return_o_sink:
            return out_r, os_r
        return out_r

    hq, hkv, gqa, d, rel_extent = _validate_sm100_common(
        q3, k3, v3, rel3, sinks2, gate3, r_eff=r_eff3, rel_proj=rel_proj2
    )
    batch = int(cu_q.shape[0]) - 1
    out3 = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=q3.device) if out is None else out.view(total_q, hq, d)
    store_lse = bool(return_lse or lse is not None)
    lse2 = (
        torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        if (store_lse and lse is None)
        else (lse.view(total_q, hq) if lse is not None else out3)
    )
    store_osink = bool((return_o_sink or o_sink is not None) and gate3 is not None)
    osink3 = (
        torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=q3.device)
        if (store_osink and o_sink is None)
        else (o_sink.view(total_q, hq, d) if (store_osink and o_sink is not None) else out3)
    )

    if total_q > 0 and mq > 0:
        use_cute = _can_use_cute_varlen(
            q3,
            k3,
            v3,
            rel3,
            sinks2,
            gate3,
            r_eff=r_eff3,
            rel_proj=rel_proj2,
            region_size=r_size,
            window_size=window_size,
            is_local=is_local,
        )
        cta_bm_est = 256 if (not is_local) else 128
        mq = _resolve_inkling2_launch_max_seqlen_q(
            cu_q,
            mq,
            max_seqlen_q_provided=(max_seqlen_q is not None or is_4d or cu_seqlens_q is None),
            batch=batch,
            gqa=gqa,
            cta_bm=cta_bm_est,
            op_name="inkling2_attention_forward",
        )
        if mq <= 0:
            pass
        elif use_cute:
            _launch_cute_prefill_varlen(
                q3,
                k3,
                v3,
                rel3,
                sinks2,
                gate3,
                out3,
                lse2 if store_lse else None,
                osink3 if store_osink else None,
                cu_q,
                cu_k,
                mq,
                is_local=bool(is_local),
                region_size=r_size,
                softmax_scale=scale,
                r_eff=r_eff3,
                rel_proj=rel_proj2,
            )
        else:
            if not _HAS_TRITON:
                raise RuntimeError("Triton is required for fallback Inkling-2 CUDA attention")
            rel_triton = (
                rel3
                if rel3 is not None
                else inkling2_dot16_otf_reference(r_eff3, rel_proj2).contiguous()
            )
            num_m_tiles = triton.cdiv(mq, _BM)
            max_batch_triton = max(1, _CUDA_MAX_GRID_X // max(1, num_m_tiles))
            with torch.cuda.device(q3.device):
                for b0 in range(0, batch, max_batch_triton):
                    b1 = min(batch, b0 + max_batch_triton)
                    grid = ((b1 - b0) * num_m_tiles, hq)
                    _inkling2_attn_fwd_virtual_kernel[grid](
                        q3,
                        k3,
                        v3,
                        rel_triton,
                        sinks2,
                        gate3 if gate3 is not None else q3,
                        out3,
                        lse2,
                        osink3,
                        cu_q[b0 : b1 + 1],
                        cu_k[b0 : b1 + 1],
                        cu_k[b0 : b1 + 1],
                        cu_k[b0 : b1 + 1],
                        1,
                        q3.stride(0),
                        q3.stride(1),
                        0,
                        k3.stride(0),
                        k3.stride(1),
                        0,
                        v3.stride(0),
                        v3.stride(1),
                        rel_triton.stride(0),
                        rel_triton.stride(1),
                        sinks2.stride(0),
                        sinks2.stride(1),
                        gate3.stride(0) if gate3 is not None else 0,
                        gate3.stride(1) if gate3 is not None else 0,
                        out3.stride(0),
                        out3.stride(1),
                        lse2.stride(0) if store_lse else 0,
                        lse2.stride(1) if store_lse else 0,
                        osink3.stride(0) if store_osink else 0,
                        osink3.stride(1) if store_osink else 0,
                        0,
                        0,
                        1.0 / scale,
                        scale * LOG2_E,
                        num_m_tiles,
                        GQA_C=gqa,
                        BM=_BM,
                        KV_TILE_C=_BN,
                        D_C=d,
                        TILES_PER_REGION=r_size // _BN,
                        REL_EXTENT_C=rel_extent,
                        WINDOW_SIZE_C=window_size,
                        IS_LOCAL=bool(is_local),
                        IS_PAGED=False,
                        HAS_GATE=gate3 is not None,
                        STORE_LSE=store_lse,
                        STORE_OSINK=store_osink,
                        enable_fp_fusion=False,
                        num_warps=_NUM_WARPS_FWD,
                        num_stages=2,
                    )

    out_ret = out3.view(*lead, hq, d) if is_4d else out3
    lse_ret = (lse2.view(*lead, hq) if is_4d else lse2) if store_lse else None
    osink_ret = (
        (osink3.view(*lead, hq, d) if is_4d else osink3)
        if store_osink
        else (out_ret if return_o_sink else None)
    )
    if return_lse and return_o_sink:
        return out_ret, lse_ret, osink_ret
    if return_lse:
        return out_ret, lse_ret
    if return_o_sink:
        return out_ret, osink_ret
    return out_ret


def inkling2_attention_forward_paged(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    return_lse: bool = False,
    force_route: str | None = None,
    max_kv_len: int | None = None,
    workspace: Inkling2DecodeWorkspace | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Unified vLLM Paged Prefill, Chunked Prefill, and Paged Decode ``0-ULP`` forward.

    Supports ``key_cache`` / ``value_cache`` shaped ``[num_blocks, page_size, HKV, D]``
    (including non-contiguous ``kv_cache.unbind(1)`` slices), ``page_size in (16, 32,
    64, 128)`` on SM100 CuTe (arbitrary ``page_size`` via Triton fallback), arbitrary
    ``+1`` lengths, either materialized ``rel_logits`` or on-the-fly ``(r_eff, rel_proj)``,
    and CUDA Graph capture/replay.
    """
    if force_route not in (None, "virtual", "decode_single", "decode_split"):
        raise ValueError(f"Unsupported force_route={force_route!r}")
    if key_cache.ndim != 4 or value_cache.ndim != 4 or key_cache.shape != value_cache.shape:
        raise ValueError(
            f"Expected 4D paged caches [num_blocks, page_size, HKV, D], got {tuple(key_cache.shape)} / {tuple(value_cache.shape)}"
        )

    is_4d = q.ndim == 4
    if is_4d:
        b_q, tq_b, hq, d = q.shape
        q3 = q.reshape(b_q * tq_b, hq, d)
        sinks2 = sinks.reshape(b_q * tq_b, hq)
        gate3 = gate.reshape(b_q * tq_b, hq, d) if gate is not None else None
        cu_q = torch.arange(0, (b_q + 1) * tq_b, tq_b, dtype=torch.int32, device=q.device)
        mq = tq_b if max_seqlen_q is None else int(max_seqlen_q)
        lead = (b_q, tq_b)
    else:
        if q.ndim != 3:
            raise ValueError(f"Expected 3D [T_q, HQ, D] or 4D [B, T_q, HQ, D] Q, got {tuple(q.shape)}")
        q3, sinks2, gate3 = q, sinks, gate
        batch = int(seqused_k.shape[0])
        if cu_seqlens_q is None:
            if q3.shape[0] % batch != 0:
                raise ValueError(
                    f"cu_seqlens_q required when total_q={q3.shape[0]} is not divisible by batch={batch}"
                )
            tq_per = q3.shape[0] // batch
            cu_q = torch.arange(0, (batch + 1) * tq_per, tq_per, dtype=torch.int32, device=q.device)
            mq = tq_per if max_seqlen_q is None else int(max_seqlen_q)
        else:
            cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
            if not cu_q.is_contiguous():
                cu_q = cu_q.contiguous()
            mq = int(q3.shape[0]) if max_seqlen_q is None else int(max_seqlen_q)
        hq, d = int(q3.shape[1]), int(q3.shape[2])
        lead = (int(q3.shape[0]),)

    total_q = int(q3.shape[0])
    rel3, r_eff3, rel_proj2 = _resolve_optional_rel_3d(
        rel_logits, r_eff, rel_proj, is_4d=is_4d, lead=lead, total_q=total_q, hq=hq
    )
    batch = int(seqused_k.shape[0])
    page_size = int(key_cache.shape[1])
    hkv = int(key_cache.shape[2])
    r_size = _resolve_region_size(is_local, region_size)
    scale = _resolve_softmax_scale(d, softmax_scale)

    if not q3.is_cuda or q3.dtype != torch.bfloat16:
        if rel3 is not None:
            rel_ref = rel3
        elif q3.dtype == torch.bfloat16:
            rel_ref = inkling2_dot16_otf_reference(r_eff3, rel_proj2)
        else:
            work_dt = torch.float64 if q3.dtype == torch.float64 else torch.float32
            rel_ref = torch.matmul(r_eff3.to(work_dt), rel_proj2.to(work_dt)).to(q3.dtype)
        res = inkling2_attention_reference(
            q3,
            key_cache,
            value_cache,
            rel_ref,
            sinks2,
            gate3,
            is_local=is_local,
            window_size=window_size,
            region_size=r_size,
            softmax_scale=scale,
            cu_seqlens_q=cu_q,
            block_table=block_table,
            seqused_k=seqused_k,
            return_lse=True,
        )
        out3, lse2 = res
        if out is not None:
            out.view_as(out3).copy_(out3)
            out3 = out.view_as(out3)
        if lse is not None:
            lse.view_as(lse2).copy_(lse2)
            lse2 = lse.view_as(lse2)
        out_r = out3.view(*lead, hq, d) if is_4d else out3
        lse_r = lse2.view(*lead, hq) if is_4d else lse2
        return (out_r, lse_r) if return_lse else out_r

    hq, hkv_chk, gqa, d, rel_extent = _validate_sm100_common(
        q3, key_cache, value_cache, rel3, sinks2, gate3, r_eff=r_eff3, rel_proj=rel_proj2
    )
    assert hkv_chk == hkv
    bt = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else block_table.to(torch.int32).contiguous()
    sk = seqused_k if (seqused_k.dtype == torch.int32 and seqused_k.is_contiguous()) else seqused_k.to(torch.int32).contiguous()
    if bt.ndim != 2 or bt.shape[0] != batch or sk.ndim != 1 or sk.shape[0] != batch:
        raise ValueError(
            f"Expected block_table [{batch}, max_blocks] and seqused_k [{batch}], got {tuple(bt.shape)} / {tuple(sk.shape)}"
        )

    out3 = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=q3.device) if out is None else out.view(total_q, hq, d)
    store_lse = bool(return_lse or lse is not None)
    lse2 = (
        torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        if (store_lse and lse is None)
        else (lse.view(total_q, hq) if lse is not None else out3)
    )

    cta_bm_paged = 256 if (not is_local) else 128
    mq = _resolve_inkling2_launch_max_seqlen_q(
        cu_q,
        mq,
        max_seqlen_q_provided=(max_seqlen_q is not None or is_4d or cu_seqlens_q is None),
        batch=batch,
        gqa=gqa,
        cta_bm=cta_bm_paged,
        op_name="inkling2_attention_paged_forward",
    )
    if total_q == 0 or mq <= 0:
        out_ret = out3.view(*lead, hq, d) if is_4d else out3
        lse_ret = lse2.view(*lead, hq) if (is_4d and store_lse) else lse2
        return (out_ret, lse_ret) if return_lse else out_ret

    use_cute = _can_use_cute_paged(
        q3,
        key_cache,
        value_cache,
        rel3,
        sinks2,
        gate3,
        r_eff=r_eff3,
        rel_proj=rel_proj2,
        region_size=r_size,
        window_size=window_size,
        is_local=is_local,
    )
    max_toks_decode = _BM // gqa
    kv_cap = int(bt.shape[1]) * page_size if max_kv_len is None else int(max_kv_len)
    max_slots = _max_active_region_slots(
        kv_cap,
        is_local=is_local,
        window_size=window_size,
        region_size=r_size,
        max_seqlen_q=min(mq, max(1, max_toks_decode)),
    )

    route = force_route
    if route is None:
        if use_cute:
            if mq == 1:
                nc_auto = select_inkling2_decode_splits(batch, hkv, max_slots, device=q3.device)
                route = "decode_split" if nc_auto > 1 else "decode_single"
            else:
                route = "virtual"
        else:
            if max_toks_decode >= 1 and mq <= max_toks_decode:
                nc_auto = select_inkling2_decode_splits(batch, hkv, max_slots, device=q3.device)
                route = "decode_split" if nc_auto > 1 else "decode_single"
            else:
                route = "virtual"

    if (not use_cute) and route in ("decode_single", "decode_split") and mq > max_toks_decode:
        raise ValueError(
            f"route={route!r} supports max_seqlen_q <= {max_toks_decode} (BM={_BM}//GQA={gqa}), got {mq}"
        )

    if use_cute:
        if route == "virtual":
            _launch_cute_prefill_paged(
                q3,
                key_cache,
                value_cache,
                rel3,
                sinks2,
                gate3,
                out3,
                lse2 if store_lse else None,
                cu_q,
                sk,
                bt,
                mq,
                is_local=bool(is_local),
                region_size=r_size,
                softmax_scale=scale,
                r_eff=r_eff3,
                rel_proj=rel_proj2,
            )
        elif route == "decode_single":
            _launch_cute_decode_paged(
                q3,
                key_cache,
                value_cache,
                rel3,
                sinks2,
                gate3,
                out3,
                lse2 if store_lse else None,
                cu_q,
                sk,
                bt,
                is_local=bool(is_local),
                region_size=r_size,
                softmax_scale=scale,
                is_single_q=(mq == 1 and total_q == batch),
                split_mode=False,
                nc=1,
                max_slots=max_slots,
                r_eff=r_eff3,
                rel_proj=rel_proj2,
            )
        else:
            if workspace is None:
                ws = allocate_inkling2_decode_workspace(
                    total_q,
                    hq,
                    kv_cap,
                    device=q3.device,
                    head_dim=d,
                    is_local=is_local,
                    window_size=window_size,
                    region_size=r_size,
                    max_seqlen_q=mq,
                )
            else:
                ws = workspace
                if (
                    ws.partial_o.shape[0] < total_q
                    or ws.partial_o.shape[1] != hq
                    or ws.partial_o.shape[2] < max_slots
                    or ws.partial_o.shape[3] != d
                    or ws.partial_o.stride(-1) != 1
                    or ws.partial_lse.shape[0] < total_q
                    or ws.partial_lse.shape[1] != hq
                    or ws.partial_lse.shape[2] < max_slots
                    or ws.partial_lse.stride(-1) != 1
                ):
                    raise ValueError(
                        f"Provided decode workspace ({tuple(ws.partial_o.shape)}, {tuple(ws.partial_lse.shape)}) "
                        f"is too small for ({total_q}, {hq}, {max_slots}, {d})"
                    )
            po = ws.partial_o
            pl = ws.partial_lse
            nc = max(1, select_inkling2_decode_splits(batch, hkv, max_slots, device=q3.device))
            if force_route == "decode_split" and max_slots > 1:
                nc = max(2, nc)
            nc = min(nc, max_slots)
            _launch_cute_decode_paged(
                q3,
                key_cache,
                value_cache,
                rel3,
                sinks2,
                gate3,
                out3,
                lse2 if store_lse else None,
                cu_q,
                sk,
                bt,
                is_local=bool(is_local),
                region_size=r_size,
                softmax_scale=scale,
                is_single_q=(mq == 1 and total_q == batch),
                split_mode=True,
                nc=nc,
                max_slots=max_slots,
                partial_o=po,
                partial_lse=pl,
                r_eff=r_eff3,
                rel_proj=rel_proj2,
            )
    else:
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for fallback Inkling-2 paged attention")
        rel_triton = (
            rel3
            if rel3 is not None
            else inkling2_dot16_otf_reference(r_eff3, rel_proj2).contiguous()
        )
        with torch.cuda.device(q3.device):
            if route == "virtual":
                num_m_tiles = triton.cdiv(mq, _BM)
                max_batch_triton = max(1, _CUDA_MAX_GRID_X // max(1, num_m_tiles))
                for b0 in range(0, batch, max_batch_triton):
                    b1 = min(batch, b0 + max_batch_triton)
                    grid = ((b1 - b0) * num_m_tiles, hq)
                    _inkling2_attn_fwd_virtual_kernel[grid](
                        q3,
                        key_cache,
                        value_cache,
                        rel_triton,
                        sinks2,
                        gate3 if gate3 is not None else q3,
                        out3,
                        lse2,
                        out3,
                        cu_q[b0 : b1 + 1],
                        cu_q[b0 : b1 + 1],
                        sk[b0:b1],
                        bt[b0:b1],
                        page_size,
                        q3.stride(0),
                        q3.stride(1),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        key_cache.stride(2),
                        value_cache.stride(0),
                        value_cache.stride(1),
                        value_cache.stride(2),
                        rel_triton.stride(0),
                        rel_triton.stride(1),
                        sinks2.stride(0),
                        sinks2.stride(1),
                        gate3.stride(0) if gate3 is not None else 0,
                        gate3.stride(1) if gate3 is not None else 0,
                        out3.stride(0),
                        out3.stride(1),
                        lse2.stride(0) if store_lse else 0,
                        lse2.stride(1) if store_lse else 0,
                        0,
                        0,
                        bt.stride(0),
                        bt.stride(1),
                        1.0 / scale,
                        scale * LOG2_E,
                        num_m_tiles,
                        GQA_C=gqa,
                        BM=_BM,
                        KV_TILE_C=_BN,
                        D_C=d,
                        TILES_PER_REGION=r_size // _BN,
                        REL_EXTENT_C=rel_extent,
                        WINDOW_SIZE_C=window_size,
                        IS_LOCAL=bool(is_local),
                        IS_PAGED=True,
                        HAS_GATE=gate3 is not None,
                        STORE_LSE=store_lse,
                        STORE_OSINK=False,
                        table_width=int(bt.shape[1]),
                        num_blocks=int(key_cache.shape[0]),
                        enable_fp_fusion=False,
                        num_warps=_NUM_WARPS_FWD,
                        num_stages=2,
                    )
            elif route == "decode_single":
                _inkling2_attn_decode_gqa_kernel[(batch, hkv)](
                    q3,
                    key_cache,
                    value_cache,
                    rel_triton,
                    sinks2,
                    gate3 if gate3 is not None else q3,
                    out3,
                    lse2,
                    out3,
                    out3,
                    cu_q,
                    sk,
                    bt,
                    page_size,
                    1,
                    max_slots,
                    q3.stride(0),
                    q3.stride(1),
                    key_cache.stride(0),
                    key_cache.stride(1),
                    key_cache.stride(2),
                    value_cache.stride(0),
                    value_cache.stride(1),
                    value_cache.stride(2),
                    rel_triton.stride(0),
                    rel_triton.stride(1),
                    sinks2.stride(0),
                    sinks2.stride(1),
                    gate3.stride(0) if gate3 is not None else 0,
                    gate3.stride(1) if gate3 is not None else 0,
                    out3.stride(0),
                    out3.stride(1),
                    lse2.stride(0) if store_lse else 0,
                    lse2.stride(1) if store_lse else 0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    bt.stride(0),
                    bt.stride(1),
                    1.0 / scale,
                    scale * LOG2_E,
                    GQA_C=gqa,
                    BM=_BM,
                    KV_TILE_C=_BN,
                    D_C=d,
                    TILES_PER_REGION=r_size // _BN,
                    REL_EXTENT_C=rel_extent,
                    WINDOW_SIZE_C=window_size,
                    IS_LOCAL=bool(is_local),
                    SPLIT_MODE=False,
                    HAS_GATE=gate3 is not None,
                    STORE_LSE=store_lse,
                    table_width=int(bt.shape[1]),
                    num_blocks=int(key_cache.shape[0]),
                    enable_fp_fusion=False,
                    num_warps=_NUM_WARPS_FWD,
                    num_stages=2,
                )
            else:
                if workspace is None:
                    ws = allocate_inkling2_decode_workspace(
                        total_q,
                        hq,
                        kv_cap,
                        device=q3.device,
                        head_dim=d,
                        is_local=is_local,
                        window_size=window_size,
                        region_size=r_size,
                        max_seqlen_q=mq,
                    )
                else:
                    ws = workspace
                    if (
                        ws.partial_o.shape[0] < total_q
                        or ws.partial_o.shape[1] != hq
                        or ws.partial_o.shape[2] < max_slots
                        or ws.partial_o.shape[3] != d
                        or ws.partial_o.stride(-1) != 1
                        or ws.partial_lse.shape[0] < total_q
                        or ws.partial_lse.shape[1] != hq
                        or ws.partial_lse.shape[2] < max_slots
                        or ws.partial_lse.stride(-1) != 1
                    ):
                        raise ValueError(
                            f"Provided decode workspace ({tuple(ws.partial_o.shape)}, {tuple(ws.partial_lse.shape)}) "
                            f"is too small for ({total_q}, {hq}, {max_slots}, {d})"
                        )
                po = ws.partial_o
                pl = ws.partial_lse
                nc = max(1, select_inkling2_decode_splits(batch, hkv, max_slots, device=q3.device))
                if force_route == "decode_split" and max_slots > 1:
                    nc = max(2, nc)
                nc = min(nc, max_slots)

                _inkling2_attn_decode_gqa_kernel[(batch * nc, hkv)](
                    q3,
                    key_cache,
                    value_cache,
                    rel_triton,
                    sinks2,
                    gate3 if gate3 is not None else q3,
                    out3,
                    lse2,
                    po,
                    pl,
                    cu_q,
                    sk,
                    bt,
                    page_size,
                    nc,
                    max_slots,
                    q3.stride(0),
                    q3.stride(1),
                    key_cache.stride(0),
                    key_cache.stride(1),
                    key_cache.stride(2),
                    value_cache.stride(0),
                    value_cache.stride(1),
                    value_cache.stride(2),
                    rel_triton.stride(0),
                    rel_triton.stride(1),
                    sinks2.stride(0),
                    sinks2.stride(1),
                    gate3.stride(0) if gate3 is not None else 0,
                    gate3.stride(1) if gate3 is not None else 0,
                    out3.stride(0),
                    out3.stride(1),
                    lse2.stride(0) if store_lse else 0,
                    lse2.stride(1) if store_lse else 0,
                    po.stride(0),
                    po.stride(1),
                    po.stride(2),
                    pl.stride(0),
                    pl.stride(1),
                    bt.stride(0),
                    bt.stride(1),
                    1.0 / scale,
                    scale * LOG2_E,
                    GQA_C=gqa,
                    BM=_BM,
                    KV_TILE_C=_BN,
                    D_C=d,
                    TILES_PER_REGION=r_size // _BN,
                    REL_EXTENT_C=rel_extent,
                    WINDOW_SIZE_C=window_size,
                    IS_LOCAL=bool(is_local),
                    SPLIT_MODE=True,
                    HAS_GATE=gate3 is not None,
                    STORE_LSE=store_lse,
                    table_width=int(bt.shape[1]),
                    num_blocks=int(key_cache.shape[0]),
                    enable_fp_fusion=False,
                    num_warps=_NUM_WARPS_FWD,
                    num_stages=2,
                )
                _inkling2_attn_ordered_merge_kernel[(total_q * hq,)](
                    po,
                    pl,
                    sinks2,
                    gate3 if gate3 is not None else q3,
                    out3,
                    lse2,
                    total_q,
                    max_slots,
                    po.stride(0),
                    po.stride(1),
                    po.stride(2),
                    pl.stride(0),
                    pl.stride(1),
                    sinks2.stride(0),
                    sinks2.stride(1),
                    gate3.stride(0) if gate3 is not None else 0,
                    gate3.stride(1) if gate3 is not None else 0,
                    out3.stride(0),
                    out3.stride(1),
                    lse2.stride(0) if store_lse else 0,
                    lse2.stride(1) if store_lse else 0,
                    HQ_C=hq,
                    D_C=d,
                    HAS_GATE=gate3 is not None,
                    STORE_LSE=store_lse,
                    enable_fp_fusion=False,
                    num_warps=1,
                )

    out_ret = out3.view(*lead, hq, d) if is_4d else out3
    lse_ret = (lse2.view(*lead, hq) if is_4d else lse2) if store_lse else None
    return (out_ret, lse_ret) if return_lse else out_ret


def inkling2_attention_decode_paged(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    max_seqlen_q: int = 1,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    return_lse: bool = False,
    max_kv_len: int | None = None,
    workspace: Inkling2DecodeWorkspace | None = None,
    force_split: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Explicit entry point for SM100 ``0-ULP`` paged decode (``D == P == F``)."""
    force_route = (
        None
        if force_split is None
        else ("decode_split" if force_split else "decode_single")
    )
    return inkling2_attention_forward_paged(
        q,
        key_cache,
        value_cache,
        rel_logits,
        sinks,
        block_table,
        seqused_k,
        gate=gate,
        r_eff=r_eff,
        rel_proj=rel_proj,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        is_local=is_local,
        window_size=window_size,
        region_size=region_size,
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
        return_lse=return_lse,
        force_route=force_route,
        max_kv_len=max_kv_len,
        workspace=workspace,
    )


def _launch_materialized_bwd_kernels(
    q3: torch.Tensor,
    k3: torch.Tensor,
    v3: torch.Tensor,
    rel3: torch.Tensor,
    do_sink3: torch.Tensor,
    delta: torch.Tensor,
    lse_tot: torch.Tensor,
    dq3: torch.Tensor,
    dk3: torch.Tensor,
    dv3: torch.Tensor,
    drel3: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    batch: int,
    hq: int,
    hkv: int,
    gqa: int,
    d: int,
    rel_extent: int,
    total_k: int,
    mq: int,
    mk: int,
    is_local: bool,
    window_size: int,
    scale: float,
) -> None:
    """Dispatch materialized ``dQ/dRel`` and ``dKV`` backward kernels (Triton fallback)."""
    with torch.cuda.device(q3.device):
        if total_k > 0 and mq > 0:
            num_m_tiles = triton.cdiv(mq, _BM)
            _inkling2_bwd_dq_drel_kernel[(batch * num_m_tiles, hq)](
                q3,
                k3,
                v3,
                rel3,
                do_sink3,
                delta,
                lse_tot,
                dq3,
                drel3,
                cu_q,
                cu_k,
                q3.stride(0),
                q3.stride(1),
                k3.stride(0),
                k3.stride(1),
                v3.stride(0),
                v3.stride(1),
                rel3.stride(0),
                rel3.stride(1),
                do_sink3.stride(0),
                do_sink3.stride(1),
                dq3.stride(0),
                dq3.stride(1),
                drel3.stride(0),
                drel3.stride(1),
                scale,
                1.0 / scale,
                scale * LOG2_E,
                num_m_tiles,
                HQ_C=hq,
                GQA_C=gqa,
                BM=_BM,
                BN=_BN,
                D_C=d,
                REL_EXTENT_C=rel_extent,
                WINDOW_SIZE_C=window_size,
                IS_LOCAL=bool(is_local),
                enable_fp_fusion=False,
                num_warps=_NUM_WARPS_BWD,
                num_stages=2,
            )
        if total_k > 0 and mk > 0:
            num_n_tiles = triton.cdiv(mk, _BN)
            _inkling2_bwd_dkv_kernel[(batch * num_n_tiles, hkv)](
                q3,
                k3,
                v3,
                rel3,
                do_sink3,
                delta,
                lse_tot,
                dk3,
                dv3,
                cu_q,
                cu_k,
                q3.stride(0),
                q3.stride(1),
                k3.stride(0),
                k3.stride(1),
                v3.stride(0),
                v3.stride(1),
                rel3.stride(0),
                rel3.stride(1),
                do_sink3.stride(0),
                do_sink3.stride(1),
                dk3.stride(0),
                dk3.stride(1),
                dv3.stride(0),
                dv3.stride(1),
                scale,
                1.0 / scale,
                scale * LOG2_E,
                num_n_tiles,
                HQ_C=hq,
                GQA_C=gqa,
                BM=_BM,
                BN=_BN,
                D_C=d,
                REL_EXTENT_C=rel_extent,
                WINDOW_SIZE_C=window_size,
                IS_LOCAL=bool(is_local),
                enable_fp_fusion=False,
                num_warps=_NUM_WARPS_BWD,
                num_stages=2,
            )


def inkling2_attention_backward(
    d_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    o_sink: torch.Tensor,
    lse_nat: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    is_local: bool = False,
    window_size: int = W_SWA,
    softmax_scale: float | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Atomic-free SM100 training backward computing ``(dQ, dK, dV, d_rel_logits, d_sinks, d_gate)``."""
    q3, k3, v3, rel3, sinks2, gate3, cu_q, cu_k, mq, mk, is_4d, lead = _normalize_varlen_inputs(
        q, k, v, rel_logits, sinks, gate, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    )
    total_q, hq, d = q3.shape
    total_k, hkv, _ = k3.shape
    gqa = hq // hkv
    rel_extent = rel3.shape[2]
    scale = _resolve_softmax_scale(d, softmax_scale)

    do3 = d_out.reshape(total_q, hq, d)
    os3 = o_sink.reshape(total_q, hq, d)
    lse2 = lse_nat.reshape(total_q, hq)

    if not q3.is_cuda or q3.dtype != torch.bfloat16:
        dq3, dk3, dv3, drel3, dsinks2, dgate3 = _ref_attention_backward(
            do3,
            q3,
            k3,
            v3,
            rel3,
            sinks2,
            gate3,
            cu_q,
            cu_k,
            is_local=is_local,
            window_size=window_size,
            softmax_scale=scale,
        )
        if is_4d:
            b = int(lead[0])
            tk = total_k // b
            return (
                dq3.view(*lead, hq, d),
                dk3.view(b, tk, hkv, d),
                dv3.view(b, tk, hkv, d),
                drel3.view(*lead, hq, rel_extent),
                dsinks2.view(*lead, hq),
                dgate3.view(*lead, hq, d) if dgate3 is not None else None,
            )
        return dq3, dk3, dv3, drel3, dsinks2, dgate3

    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for SM100 Inkling-2 attention backward")

    _validate_sm100_common(q3, k3, v3, rel3, sinks2, gate3)
    if do3.stride(-1) != 1:
        do3 = do3.contiguous()
    if os3.stride(-1) != 1:
        os3 = os3.contiguous()
    if lse2.dtype != torch.float32 or not lse2.is_contiguous():
        lse2 = lse2.to(torch.float32).contiguous()

    batch = int(cu_q.shape[0]) - 1
    dq3 = torch.zeros((total_q, hq, d), dtype=q3.dtype, device=q3.device)
    dk3 = torch.zeros((total_k, hkv, d), dtype=k3.dtype, device=q3.device)
    dv3 = torch.zeros((total_k, hkv, d), dtype=v3.dtype, device=q3.device)
    drel3 = torch.zeros((total_q, hq, rel_extent), dtype=rel3.dtype, device=q3.device)
    dsinks2 = torch.zeros((total_q, hq), dtype=sinks2.dtype, device=q3.device)
    dgate3 = (
        torch.empty((total_q, hq, d), dtype=gate3.dtype, device=q3.device)
        if gate3 is not None
        else None
    )

    if total_q > 0:
        delta = torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        lse_tot = torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        do_sink3 = (
            torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=q3.device)
            if gate3 is not None
            else (do3 if do3.dtype == torch.bfloat16 else do3.to(torch.bfloat16))
        )
        with torch.cuda.device(q3.device):
            _inkling2_bwd_preprocess_gate_sink_kernel[(total_q * hq,)](
                do3,
                os3,
                lse2,
                sinks2,
                gate3 if gate3 is not None else do3,
                do_sink3,
                delta,
                lse_tot,
                dsinks2,
                dgate3 if dgate3 is not None else do3,
                total_q,
                do3.stride(0),
                do3.stride(1),
                os3.stride(0),
                os3.stride(1),
                lse2.stride(0),
                lse2.stride(1),
                sinks2.stride(0),
                sinks2.stride(1),
                gate3.stride(0) if gate3 is not None else 0,
                gate3.stride(1) if gate3 is not None else 0,
                do_sink3.stride(0),
                do_sink3.stride(1),
                dgate3.stride(0) if dgate3 is not None else 0,
                dgate3.stride(1) if dgate3 is not None else 0,
                HQ_C=hq,
                D_C=d,
                HAS_GATE=gate3 is not None,
                enable_fp_fusion=False,
                num_warps=1,
            )
            _launch_materialized_bwd_kernels(
                q3,
                k3,
                v3,
                rel3,
                do_sink3,
                delta,
                lse_tot,
                dq3,
                dk3,
                dv3,
                drel3,
                cu_q,
                cu_k,
                batch=batch,
                hq=hq,
                hkv=hkv,
                gqa=gqa,
                d=d,
                rel_extent=rel_extent,
                total_k=total_k,
                mq=mq,
                mk=mk,
                is_local=bool(is_local),
                window_size=window_size,
                scale=scale,
            )

    if is_4d:
        b = int(lead[0])
        tk = total_k // b
        return (
            dq3.view(*lead, hq, d),
            dk3.view(b, tk, hkv, d),
            dv3.view(b, tk, hkv, d),
            drel3.view(*lead, hq, rel_extent),
            dsinks2.view(*lead, hq),
            dgate3.view(*lead, hq, d) if dgate3 is not None else None,
        )
    return dq3, dk3, dv3, drel3, dsinks2, dgate3


def inkling2_attention_backward_otf(
    d_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_eff: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    o_sink: torch.Tensor,
    lse_nat: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    is_local: bool = False,
    window_size: int = W_SWA,
    softmax_scale: float | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Zero-``mRel``/``mDRel`` on-the-fly SM100 training backward computing ``(dQ, dK, dV, dr_eff, drel_proj, d_sinks, d_gate)``."""
    is_4d_in = q.ndim == 4
    q3, k3, v3, _, sinks2, gate3, cu_q, cu_k, mq, mk, is_4d, lead = _normalize_varlen_inputs(
        q, k, v, r_eff, sinks, gate, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    )
    total_q, hq, d = q3.shape
    total_k, hkv, _ = k3.shape
    gqa = hq // hkv
    _, r_eff3, rel_proj2 = _resolve_optional_rel_3d(
        None, r_eff, rel_proj, is_4d=is_4d_in, lead=lead, total_q=total_q, hq=hq
    )
    assert r_eff3 is not None and rel_proj2 is not None
    d_rel = int(r_eff3.shape[2])
    rel_extent = int(rel_proj2.shape[1])
    scale = _resolve_softmax_scale(d, softmax_scale)

    do3 = d_out.reshape(total_q, hq, d)
    os3 = o_sink.reshape(total_q, hq, d)
    lse2 = lse_nat.reshape(total_q, hq)

    if (
        not q3.is_cuda
        or q3.dtype != torch.bfloat16
        or r_eff3.dtype != torch.bfloat16
        or rel_proj2.dtype != torch.bfloat16
    ):
        work_dt = torch.float64 if q3.dtype == torch.float64 else torch.float32
        rel_for_bwd = (
            inkling2_dot16_otf_reference(r_eff3, rel_proj2)
            if (
                q3.dtype == torch.bfloat16
                and r_eff3.dtype == torch.bfloat16
                and rel_proj2.dtype == torch.bfloat16
            )
            else torch.matmul(r_eff3.to(work_dt), rel_proj2.to(work_dt)).to(q3.dtype)
        )
        dq3, dk3, dv3, drel3, dsinks2, dgate3 = _ref_attention_backward(
            do3,
            q3,
            k3,
            v3,
            rel_for_bwd,
            sinks2,
            gate3,
            cu_q,
            cu_k,
            is_local=is_local,
            window_size=window_size,
            softmax_scale=scale,
        )
        drel_2d = drel3.reshape(-1, rel_extent)
        r_eff_2d = r_eff3.reshape(-1, d_rel)
        dr_eff3 = (
            torch.matmul(drel_2d.to(work_dt), rel_proj2.to(work_dt).t())
            .to(r_eff3.dtype)
            .view(total_q, hq, d_rel)
        )
        drel_proj2 = torch.matmul(r_eff_2d.to(work_dt).t(), drel_2d.to(work_dt)).to(rel_proj2.dtype)
        if is_4d:
            b = int(lead[0])
            tk = total_k // b
            return (
                dq3.view(*lead, hq, d),
                dk3.view(b, tk, hkv, d),
                dv3.view(b, tk, hkv, d),
                dr_eff3.view(*lead, hq, d_rel),
                drel_proj2,
                dsinks2.view(*lead, hq),
                dgate3.view(*lead, hq, d) if dgate3 is not None else None,
            )
        return dq3, dk3, dv3, dr_eff3, drel_proj2, dsinks2, dgate3

    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for SM100 Inkling-2 OTF attention backward")

    _validate_sm100_common(q3, k3, v3, None, sinks2, gate3, r_eff=r_eff3, rel_proj=rel_proj2)
    if do3.stride(-1) != 1:
        do3 = do3.contiguous()
    if os3.stride(-1) != 1:
        os3 = os3.contiguous()
    if lse2.dtype != torch.float32 or not lse2.is_contiguous():
        lse2 = lse2.to(torch.float32).contiguous()
    if not r_eff3.is_contiguous():
        r_eff3 = r_eff3.contiguous()
    if not rel_proj2.is_contiguous():
        rel_proj2 = rel_proj2.contiguous()

    batch = int(cu_q.shape[0]) - 1
    dq3 = torch.zeros((total_q, hq, d), dtype=q3.dtype, device=q3.device)
    dk3 = torch.zeros((total_k, hkv, d), dtype=k3.dtype, device=q3.device)
    dv3 = torch.zeros((total_k, hkv, d), dtype=v3.dtype, device=q3.device)
    dr_eff3 = torch.zeros((total_q, hq, d_rel), dtype=r_eff3.dtype, device=q3.device)
    drel_proj2 = torch.zeros((d_rel, rel_extent), dtype=rel_proj2.dtype, device=q3.device)
    dsinks2 = torch.zeros((total_q, hq), dtype=sinks2.dtype, device=q3.device)
    dgate3 = (
        torch.empty((total_q, hq, d), dtype=gate3.dtype, device=q3.device)
        if gate3 is not None
        else None
    )

    if total_q > 0:
        delta = torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        lse_tot = torch.empty((total_q, hq), dtype=torch.float32, device=q3.device)
        do_sink3 = (
            torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=q3.device)
            if gate3 is not None
            else (do3 if do3.dtype == torch.bfloat16 else do3.to(torch.bfloat16))
        )
        with torch.cuda.device(q3.device):
            _inkling2_bwd_preprocess_gate_sink_kernel[(total_q * hq,)](
                do3,
                os3,
                lse2,
                sinks2,
                gate3 if gate3 is not None else do3,
                do_sink3,
                delta,
                lse_tot,
                dsinks2,
                dgate3 if dgate3 is not None else do3,
                total_q,
                do3.stride(0),
                do3.stride(1),
                os3.stride(0),
                os3.stride(1),
                lse2.stride(0),
                lse2.stride(1),
                sinks2.stride(0),
                sinks2.stride(1),
                gate3.stride(0) if gate3 is not None else 0,
                gate3.stride(1) if gate3 is not None else 0,
                do_sink3.stride(0),
                do_sink3.stride(1),
                dgate3.stride(0) if dgate3 is not None else 0,
                dgate3.stride(1) if dgate3 is not None else 0,
                HQ_C=hq,
                D_C=d,
                HAS_GATE=gate3 is not None,
                enable_fp_fusion=False,
                num_warps=1,
            )
            use_cute_bwd_otf = (
                _can_use_cute_bwd_otf is not None
                and _launch_cute_bwd_otf is not None
                and _can_use_cute_bwd_otf(
                    q3,
                    k3,
                    v3,
                    r_eff3,
                    rel_proj2,
                    do_sink3,
                    delta,
                    lse_tot,
                    dq3,
                    dk3,
                    dv3,
                    dr_eff3,
                    drel_proj2,
                    is_local=bool(is_local),
                    window_size=window_size,
                )
            )
            if total_k > 0 and (mq > 0 or mk > 0):
                if use_cute_bwd_otf:
                    assert _launch_cute_bwd_otf is not None
                    _launch_cute_bwd_otf(
                        q3,
                        k3,
                        v3,
                        r_eff3,
                        rel_proj2,
                        do_sink3,
                        delta,
                        lse_tot,
                        cu_q,
                        cu_k,
                        mq,
                        mk,
                        dq3,
                        dk3,
                        dv3,
                        dr_eff3,
                        drel_proj2,
                        is_local=bool(is_local),
                        window_size=window_size,
                        softmax_scale=scale,
                    )
                else:
                    # Non-SM100 / non-standard geometry fallback (never reached on SM100 Inkling-2).
                    rel3_fb = inkling2_dot16_otf_reference(r_eff3, rel_proj2).contiguous()
                    drel3_fb = torch.zeros((total_q, hq, rel_extent), dtype=torch.bfloat16, device=q3.device)
                    _launch_materialized_bwd_kernels(
                        q3,
                        k3,
                        v3,
                        rel3_fb,
                        do_sink3,
                        delta,
                        lse_tot,
                        dq3,
                        dk3,
                        dv3,
                        drel3_fb,
                        cu_q,
                        cu_k,
                        batch=batch,
                        hq=hq,
                        hkv=hkv,
                        gqa=gqa,
                        d=d,
                        rel_extent=rel_extent,
                        total_k=total_k,
                        mq=mq,
                        mk=mk,
                        is_local=bool(is_local),
                        window_size=window_size,
                        scale=scale,
                    )
                    drel_2d = drel3_fb.reshape(-1, rel_extent)
                    r_eff_2d = r_eff3.reshape(-1, d_rel)
                    dr_eff3.copy_(
                        torch.matmul(drel_2d.to(rel_proj2.dtype), rel_proj2.t())
                        .to(r_eff3.dtype)
                        .view(total_q, hq, d_rel)
                    )
                    drel_proj2.copy_(
                        torch.matmul(r_eff_2d.t(), drel_2d.to(r_eff3.dtype)).to(rel_proj2.dtype)
                    )

    if is_4d:
        b = int(lead[0])
        tk = total_k // b
        return (
            dq3.view(*lead, hq, d),
            dk3.view(b, tk, hkv, d),
            dv3.view(b, tk, hkv, d),
            dr_eff3.view(*lead, hq, d_rel),
            drel_proj2,
            dsinks2.view(*lead, hq),
            dgate3.view(*lead, hq, d) if dgate3 is not None else None,
        )
    return dq3, dk3, dv3, dr_eff3, drel_proj2, dsinks2, dgate3


class _Inkling2AttentionAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_logits: torch.Tensor | None,
        sinks: torch.Tensor,
        gate: torch.Tensor | None,
        r_eff: torch.Tensor | None,
        rel_proj: torch.Tensor | None,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        is_local: bool,
        window_size: int,
        region_size: int | None,
        softmax_scale: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse_nat, o_sink = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            rel_logits,
            sinks,
            gate,
            r_eff=r_eff,
            rel_proj=rel_proj,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            is_local=is_local,
            window_size=window_size,
            region_size=region_size,
            softmax_scale=softmax_scale,
            return_lse=True,
            return_o_sink=True,
        )
        ctx.has_rel_logits = rel_logits is not None
        ctx.has_gate = gate is not None
        ctx.has_cu_q = cu_seqlens_q is not None
        ctx.has_cu_k = cu_seqlens_k is not None
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.is_local = bool(is_local)
        ctx.window_size = int(window_size)
        ctx.softmax_scale = softmax_scale
        empty = torch.empty(0, device=q.device)
        ctx.save_for_backward(
            q,
            k,
            v,
            rel_logits if rel_logits is not None else empty,
            sinks,
            o_sink,
            lse_nat,
            gate if gate is not None else empty,
            r_eff if r_eff is not None else empty,
            rel_proj if rel_proj is not None else empty,
            cu_seqlens_q if cu_seqlens_q is not None else empty,
            cu_seqlens_k if cu_seqlens_k is not None else empty,
        )
        ctx.mark_non_differentiable(lse_nat)
        return out, lse_nat

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor, _grad_lse: Any) -> tuple[Any, ...]:
        (
            q,
            k,
            v,
            rel_logits_s,
            sinks,
            o_sink,
            lse_nat,
            gate_s,
            r_eff_s,
            rel_proj_s,
            cu_q_s,
            cu_k_s,
        ) = ctx.saved_tensors
        gate = gate_s if ctx.has_gate else None
        cu_q = cu_q_s if ctx.has_cu_q else None
        cu_k = cu_k_s if ctx.has_cu_k else None
        if ctx.has_rel_logits:
            dq, dk, dv, d_rel_out, d_sinks, d_gate = inkling2_attention_backward(
                grad_out,
                q,
                k,
                v,
                rel_logits_s,
                sinks,
                o_sink,
                lse_nat,
                gate=gate,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=ctx.max_seqlen_q,
                max_seqlen_k=ctx.max_seqlen_k,
                is_local=ctx.is_local,
                window_size=ctx.window_size,
                softmax_scale=ctx.softmax_scale,
            )
            d_r_eff_out: torch.Tensor | None = None
            d_rel_proj_out: torch.Tensor | None = None
        else:
            dq, dk, dv, d_r_eff_out, d_rel_proj_out, d_sinks, d_gate = (
                inkling2_attention_backward_otf(
                    grad_out,
                    q,
                    k,
                    v,
                    r_eff_s,
                    rel_proj_s,
                    sinks,
                    o_sink,
                    lse_nat,
                    gate=gate,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=ctx.max_seqlen_q,
                    max_seqlen_k=ctx.max_seqlen_k,
                    is_local=ctx.is_local,
                    window_size=ctx.window_size,
                    softmax_scale=ctx.softmax_scale,
                )
            )
            d_rel_out = None
        return (
            dq,
            dk,
            dv,
            d_rel_out,
            d_sinks,
            d_gate,
            d_r_eff_out,
            d_rel_proj_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    is_local: bool = False,
    window_size: int = W_SWA,
    region_size: int | None = None,
    softmax_scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Inkling-2 ``0-ULP`` attention (Training Forward ``F`` + Backward ``B``)."""
    out, lse_nat = _Inkling2AttentionAutograd.apply(
        q,
        k,
        v,
        rel_logits,
        sinks,
        gate,
        r_eff,
        rel_proj,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        bool(is_local),
        int(window_size),
        region_size,
        softmax_scale,
    )
    return (out, lse_nat) if return_lse else out


def write_kv_cache_paged_inkling2(
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write ``[T, HKV, D]`` keys/values into paged ``[num_blocks, page_size, HKV, D]`` caches.

    CUDA-Graph safe, zero host sync, `int64` slot and stride arithmetic through 320K+
    context, skipping negative (`slot < 0`) padding entries.
    """
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"expected 3D k/v [T, HKV, D], got {tuple(k.shape)} and {tuple(v.shape)}")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            f"expected 4D key_cache/value_cache [B, page_size, HKV, D], "
            f"got {tuple(key_cache.shape)} and {tuple(value_cache.shape)}"
        )
    num_tokens, hkv, head_dim = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if tuple(v.shape) != (num_tokens, hkv, head_dim):
        raise ValueError(f"k/v shape mismatch: {tuple(k.shape)} vs {tuple(v.shape)}")
    if num_tokens == 0 or hkv == 0:
        return
    page_size = int(key_cache.shape[1])
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if int(key_cache.shape[2]) != hkv or int(key_cache.shape[3]) != head_dim:
        raise ValueError(
            f"key_cache trailing dims {(int(key_cache.shape[2]), int(key_cache.shape[3]))} "
            f"do not match k ({hkv}, {head_dim})"
        )
    if int(value_cache.shape[1]) != page_size or int(value_cache.shape[2]) != hkv or int(value_cache.shape[3]) != head_dim:
        raise ValueError(
            f"value_cache trailing dims {tuple(value_cache.shape[1:])} "
            f"do not match key_cache {(page_size, hkv, head_dim)}"
        )

    slots = slot_mapping[:num_tokens] if int(slot_mapping.shape[0]) > num_tokens else slot_mapping
    if int(slots.shape[0]) < num_tokens:
        raise ValueError(
            f"slot_mapping length ({int(slots.shape[0])}) < num_tokens ({num_tokens})"
        )

    if k.is_cuda:
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for Inkling-2 CUDA paged KV cache write")
        k_in = k if k.stride(2) == 1 else k.contiguous()
        v_in = v if v.stride(2) == 1 else v.contiguous()
        if key_cache.stride(3) != 1 or value_cache.stride(3) != 1:
            raise ValueError("key_cache and value_cache last dimension must be contiguous (stride(3) == 1)")
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        block_d = max(16, triton.next_power_of_2(head_dim))
        with torch.cuda.device(k_in.device):
            _inkling2_write_kv_cache_paged_kernel[(num_tokens, hkv)](
                k_in,
                v_in,
                key_cache,
                value_cache,
                slots_c,
                num_tokens,
                page_size,
                k_in.stride(0),
                k_in.stride(1),
                v_in.stride(0),
                v_in.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
                value_cache.stride(0),
                value_cache.stride(1),
                value_cache.stride(2),
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                num_blocks=int(key_cache.shape[0]),
                num_warps=4,
            )
        return

    # Pure CPU fallback (CPU unit tests only; CUDA always runs the Triton kernel above).
    slots_i64 = slots.to(torch.int64)
    valid_mask = slots_i64 >= 0
    if not bool(valid_mask.any()):
        return
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)  # host-sync-ok: cpu-only-kv-write
    valid_slots = slots_i64.index_select(0, valid_idx)
    blk = torch.div(valid_slots, page_size, rounding_mode="floor")
    off = valid_slots - blk * page_size
    key_cache[blk, off] = k.index_select(0, valid_idx).to(key_cache.dtype)
    value_cache[blk, off] = v.index_select(0, valid_idx).to(value_cache.dtype)


def precompile_inkling2_attention_cute(
    device: torch.device | None = None,
    *,
    page_sizes: Sequence[int] = (16, 64, 256),
    include_otf_rel: bool = True,
    include_bwd: bool = True,
    use_aot_cache: bool = True,
) -> dict[str, int]:
    """Precompile SM100 CuTe Inkling-2 attention forward and backward AOT binaries."""
    if device is not None and device.type == "cuda":
        torch.cuda.set_device(device)
    counts = dict(
        _precompile_cute_fwd(
            device=device,
            page_sizes=page_sizes,
            include_otf_rel=include_otf_rel,
            use_aot_cache=use_aot_cache,
        )
    )
    if include_bwd:
        bwd_counts = precompile_inkling2_attention_bwd_cute(
            device=device,
            include_otf_rel=include_otf_rel,
            use_aot_cache=use_aot_cache,
        )
        counts.update(bwd_counts)
    return counts


__all__ = [
    "Inkling2DecodeWorkspace",
    "allocate_inkling2_decode_workspace",
    "inkling2_attention",
    "inkling2_attention_backward",
    "inkling2_attention_backward_otf",
    "inkling2_attention_decode_paged",
    "inkling2_attention_forward_paged",
    "inkling2_attention_forward_varlen",
    "inkling2_attention_reference",
    "inkling2_attention_semantic_oracle",
    "inkling2_decode_workspace_shapes",
    "inkling2_dot16_otf_reference",
    "precompile_inkling2_attention_bwd_cute",
    "precompile_inkling2_attention_cute",
    "select_inkling2_decode_splits",
    "write_kv_cache_paged_inkling2",
]
