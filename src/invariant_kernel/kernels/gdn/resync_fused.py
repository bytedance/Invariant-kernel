# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused direct-indexed SM100 kernels for chunk-synced GDN ``layer_batched_resync``.

Replaces the gather -> prep -> cumsum -> KKT -> solve_tril -> WY -> fwd_h ->
BF16-snapshot -> scatter pipeline with 6 direct-indexed, 128-bit vectorized
(``v4.b32``), 64-bit addressed Triton kernels executed over HBM-bounded reusable
chunk waves:

1. ``_resync_direct_l2_norm_kernel``: reads per-layer ``k_buf[row]`` directly and
   matches ``l2_norm_d128_1pass`` bit-for-bit (1 warp per 128-wide row).
2. ``_resync_direct_gate_cumsum_kernel``: reads per-layer ``g_buf[row]``,
   ``b_buf[row]``, ``A_log``, ``dt_bias`` directly and emits head-major
   contiguous ``[W*HV, 64]`` ``g_cs`` and ``beta`` matching
   ``native_matched_prep`` + ``chunk_local_cumsum`` bit-for-bit (``num_warps=2``
   fixes ``sizePerThread=1`` across 64 threads for exact prefix-sum tree parity).
3. ``_resync_kkt_hm_kernel``: computes strictly lower-triangular ``A`` in
   head-major contiguous ``[W*HV, 64, 64]`` FP32 layout with GQA-coherent
   1D CTA ordering (zero ``cu_seqlens`` / ``chunk_indices``).
4. ``_resync_solve16_hm_kernel`` + ``_resync_merge64_hm_kernel``: 4x-parallel
   16x16 diagonal inverse + IEEE FP32 Schur merge into head-major contiguous
   ``[W*HV, 64, 64]`` BF16.
5. ``_resync_fused_wy_fwd_h_kernel``: fuses ``recompute_w_u`` + single-chunk
   ``chunk_gated_delta_rule_fwd_h`` + dual writeback directly from/to per-layer
   ``v_buf[row]``, ``entry_state[page]`` (FP32), and ``ssm_state[page]``
   (``bf16(final).fp32``), eliminating ``_gather_resync``, ``_scatter_resync``,
   packed ``init``/``final``/``snap`` buffers, dead ``h`` writes, and ``W``/``U``
   HBM traffic while preserving exact 0-ULP parity (explicit ``tl.fma``).

All grids are 1D on ``grid.x`` (limit ``2^31 - 1``), removing the 65535 CUDA
``grid.y`` ceiling across Qwen3.5 and Qwen3.8 geometries.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .matched_prep_gate import _div_rn_nonftz, _neg_preserve_zero

# Tuned SM100 schedule constants (calibrated by L0 B200 sweep; 0-ULP verified).
_L2_REPS: int = 4
_GATE_HEADS_PER_CTA: int = 4
_KKT_WARPS: int = 1
_KKT_STAGES: int = 3
_FUSED_WYH_BV: int = 32
_FUSED_WYH_WARPS: int = 8
_FUSED_WYH_STAGES: int = 1
_WAVE_MAX_BYTES: int = 2 << 30


@triton.jit(do_not_specialize=["M", "chunk_offset"])
def _resync_direct_l2_norm_kernel(
    Offs,
    Rows,
    KBase,
    K_out,
    M,
    chunk_offset,
    HK: tl.constexpr,
    C: tl.constexpr,
    K_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    REPS: tl.constexpr,
):
    """Direct-indexed 1-warp-per-row L2 norm matching ``l2_norm_d128_1pass`` 0-ULP."""
    ROWS_PER_CHUNK: tl.constexpr = C * HK
    BLOCKS_PER_CHUNK: tl.constexpr = ROWS_PER_CHUNK // BLOCK_M
    GROUPS_PER_CHUNK: tl.constexpr = BLOCKS_PER_CHUNK // REPS
    pid = tl.program_id(0).to(tl.int64)
    local_chunk = pid // GROUPS_PER_CHUNK
    grp = pid % GROUPS_PER_CHUNK
    M_i64 = M + tl.zeros((), dtype=tl.int64)
    global_chunk = (chunk_offset + tl.zeros((), dtype=tl.int64)) + local_chunk
    layer = global_chunk // M_i64
    m = global_chunk % M_i64

    row = tl.load(Rows + m).to(tl.int64)
    k_off = tl.multiple_of(tl.load(Offs + layer * 11 + 0), 8)
    k_ptr = KBase + k_off
    col = tl.arange(0, K_DIM).to(tl.int64)
    r_base = grp * (REPS * BLOCK_M) + tl.arange(0, BLOCK_M).to(tl.int64)

    for rep in tl.static_range(REPS):
        r_in_chunk = r_base + rep * BLOCK_M
        src_off = (row * ROWS_PER_CHUNK + r_in_chunk)[:, None] * K_DIM + col[None, :]
        dst_off = (local_chunk * ROWS_PER_CHUNK + r_in_chunk)[:, None] * K_DIM + col[None, :]
        x = tl.load(k_ptr + src_off).to(tl.float32)
        square_sum = tl.sum(x * x, axis=1)
        y = x * tl.rsqrt(square_sum + 1e-6)[:, None]
        tl.store(K_out + dst_off, y.to(tl.bfloat16))


@triton.jit(do_not_specialize=["M", "chunk_offset"])
def _resync_direct_gate_cumsum_kernel(
    Offs,
    Rows,
    ABase,
    BBase,
    ALogBase,
    BiasBase,
    G_cs_out,
    Beta_out,
    M,
    chunk_offset,
    HV: tl.constexpr,
    C: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Direct-indexed gate+beta+cumsum emitting head-major ``[W*HV, C]`` 0-ULP."""
    NGRP: tl.constexpr = (HV + HEADS_PER_CTA - 1) // HEADS_PER_CTA
    pid = tl.program_id(0).to(tl.int64)
    local_chunk = pid // NGRP
    grp = pid % NGRP
    M_i64 = M + tl.zeros((), dtype=tl.int64)
    global_chunk = (chunk_offset + tl.zeros((), dtype=tl.int64)) + local_chunk
    layer = global_chunk // M_i64
    m = global_chunk % M_i64

    row = tl.load(Rows + m).to(tl.int64)
    a_off = tl.load(Offs + layer * 11 + 2)
    b_off = tl.load(Offs + layer * 11 + 3)
    alog_off = tl.load(Offs + layer * 11 + 7)
    bias_off = tl.load(Offs + layer * 11 + 8)
    t = tl.arange(0, C).to(tl.int64)

    for k_h in tl.static_range(HEADS_PER_CTA):
        i_h = grp * HEADS_PER_CTA + k_h
        if i_h < HV:
            al = tl.load(ALogBase + alog_off + i_h).to(tl.float32)
            db = tl.load(BiasBase + bias_off + i_h).to(tl.float32)
            src_off = (row * C + t) * HV + i_h
            av = tl.load(ABase + a_off + src_off).to(tl.float32)
            bv = tl.load(BBase + b_off + src_off).to(tl.float32)

            x = av + db
            ex = libdevice.exp(x)
            softplus = tl.where(x <= 20.0, libdevice.log(1.0 + ex), x)
            g = _neg_preserve_zero(libdevice.exp(al)) * softplus
            g_cs = tl.cumsum(g, axis=0)
            beta = _div_rn_nonftz(tl.full(x.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-bv))

            dst_off = (local_chunk * HV + i_h) * C + t
            tl.store(G_cs_out + dst_off, g_cs)
            tl.store(Beta_out + dst_off, beta.to(tl.bfloat16))


@triton.jit
def _resync_kkt_hm_kernel(
    K_ptr,
    Beta_ptr,
    G_cs_ptr,
    A_out,
    HK: tl.constexpr,
    HV: tl.constexpr,
    GQA: tl.constexpr,
    K_DIM: tl.constexpr,
    BT: tl.constexpr,
):
    """Compute strictly lower-triangular ``A`` in contiguous head-major ``[W*HV, 64, 64]`` FP32."""
    pid = tl.program_id(0).to(tl.int64)
    local_chunk = pid // HV
    i_h = pid % HV
    i_hk = i_h // GQA
    bos = local_chunk * BT
    o_t = tl.arange(0, BT)

    b_beta = tl.load(Beta_ptr + pid * BT + o_t)

    k_base = K_ptr + (bos * HK + i_hk) * K_DIM
    p_k1 = tl.make_block_ptr(k_base, (BT, K_DIM), (HK * K_DIM, 1), (0, 0), (BT, 64), (1, 0))
    b_k1 = tl.load(p_k1)
    b_kb1 = b_k1 * b_beta[:, None]
    b_A = tl.dot(b_kb1, tl.trans(b_k1).to(b_kb1.dtype))

    p_k2 = tl.make_block_ptr(k_base, (BT, K_DIM), (HK * K_DIM, 1), (0, 64), (BT, 64), (1, 0))
    b_k2 = tl.load(p_k2)
    b_kb2 = b_k2 * b_beta[:, None]
    b_A += tl.dot(b_kb2, tl.trans(b_k2).to(b_kb2.dtype))

    b_g = tl.load(G_cs_ptr + pid * BT + o_t)
    b_A = b_A * tl.exp(b_g[:, None] - b_g[None, :])
    b_A = tl.where(o_t[:, None] > o_t[None, :], b_A, 0.0)

    p_A = tl.make_block_ptr(A_out + pid * (BT * BT), (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
    tl.store(p_A, b_A)


@triton.jit
def _resync_solve16_hm_kernel(A_ptr, Ai16_ptr, BT: tl.constexpr):
    """4x-parallel 16x16 diagonal inverse on head-major contiguous ``[N, 64, 64]``."""
    pid = tl.program_id(0).to(tl.int64)
    head_idx = pid // 4
    sub = (pid % 4).to(tl.int32)
    r0 = sub * 16
    c0 = sub * 16

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    A = A_ptr + head_idx * (BT * BT)
    Ai16 = Ai16_ptr + head_idx * (BT * 16)

    p_A = tl.make_block_ptr(A, (BT, BT), (BT, 1), (r0, c0), (16, 16), (1, 0))
    b_Ai = -tl.where(m_A, tl.load(p_A), 0.0)
    for i in range(2, 16):
        b_a = -tl.load(A + (r0 + i) * BT + c0 + o_i)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    p_Ai = tl.make_block_ptr(Ai16, (BT, 16), (16, 1), (r0, 0), (16, 16), (1, 0))
    tl.store(p_Ai, b_Ai)


@triton.jit
def _resync_merge64_hm_kernel(A_ptr, Ai16_ptr, Ai_ptr, BT: tl.constexpr):
    """IEEE FP32 16x16 -> 64x64 Schur merge on head-major contiguous tensors."""
    head_idx = tl.program_id(0).to(tl.int64)
    A = A_ptr + head_idx * (BT * BT)
    Ai16 = Ai16_ptr + head_idx * (BT * 16)
    Ai = Ai_ptr + head_idx * (BT * BT)
    z16 = tl.zeros((16, 16), dtype=tl.bfloat16)

    b_Ai_11 = tl.load(tl.make_block_ptr(Ai16, (BT, 16), (16, 1), (0, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_Ai_22 = tl.load(tl.make_block_ptr(Ai16, (BT, 16), (16, 1), (16, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_Ai_33 = tl.load(tl.make_block_ptr(Ai16, (BT, 16), (16, 1), (32, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_Ai_44 = tl.load(tl.make_block_ptr(Ai16, (BT, 16), (16, 1), (48, 0), (16, 16), (1, 0)), eviction_policy="evict_first")

    b_A_21 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (16, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_A_31 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (32, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_A_32 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (32, 16), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_A_41 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (48, 0), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_A_42 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (48, 16), (16, 16), (1, 0)), eviction_policy="evict_first")
    b_A_43 = tl.load(tl.make_block_ptr(A, (BT, BT), (BT, 1), (48, 32), (16, 16), (1, 0)), eviction_policy="evict_first")

    b_Ai_21 = -tl.dot(tl.dot(b_Ai_22, b_A_21, input_precision="ieee"), b_Ai_11, input_precision="ieee")
    b_Ai_32 = -tl.dot(tl.dot(b_Ai_33, b_A_32, input_precision="ieee"), b_Ai_22, input_precision="ieee")
    b_Ai_43 = -tl.dot(tl.dot(b_Ai_44, b_A_43, input_precision="ieee"), b_Ai_33, input_precision="ieee")
    b_Ai_31 = -tl.dot(
        b_Ai_33,
        tl.dot(b_A_31, b_Ai_11, input_precision="ieee") + tl.dot(b_A_32, b_Ai_21, input_precision="ieee"),
        input_precision="ieee",
    )
    b_Ai_42 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_42, b_Ai_22, input_precision="ieee") + tl.dot(b_A_43, b_Ai_32, input_precision="ieee"),
        input_precision="ieee",
    )
    b_Ai_41 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_41, b_Ai_11, input_precision="ieee")
        + tl.dot(b_A_42, b_Ai_21, input_precision="ieee")
        + tl.dot(b_A_43, b_Ai_31, input_precision="ieee"),
        input_precision="ieee",
    )

    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (0, 0), (16, 16), (1, 0)), b_Ai_11.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (0, 16), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (0, 32), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (0, 48), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (16, 0), (16, 16), (1, 0)), b_Ai_21.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (16, 16), (16, 16), (1, 0)), b_Ai_22.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (16, 32), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (16, 48), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (32, 0), (16, 16), (1, 0)), b_Ai_31.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (32, 16), (16, 16), (1, 0)), b_Ai_32.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (32, 32), (16, 16), (1, 0)), b_Ai_33.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (32, 48), (16, 16), (1, 0)), z16)
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (48, 0), (16, 16), (1, 0)), b_Ai_41.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (48, 16), (16, 16), (1, 0)), b_Ai_42.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (48, 32), (16, 16), (1, 0)), b_Ai_43.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(tl.make_block_ptr(Ai, (BT, BT), (BT, 1), (48, 48), (16, 16), (1, 0)), b_Ai_44.to(tl.bfloat16, fp_downcast_rounding="rtne"))


@triton.jit(do_not_specialize=["M", "chunk_offset"])
def _resync_fused_wy_fwd_h_kernel(
    Offs,
    Rows,
    VBase,
    EpBase,
    RpBase,
    MapBase,
    K_ptr,
    Beta_ptr,
    G_cs_ptr,
    Ai_hm_ptr,
    M,
    chunk_offset,
    HK: tl.constexpr,
    HV: tl.constexpr,
    GQA: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Fused direct-indexed WY + single-chunk state update + dual FP32/BF16-snapshot writeback."""
    local_head = tl.program_id(0).to(tl.int64)
    local_chunk = local_head // HV
    i_h = local_head % HV
    M_i64 = M + tl.zeros((), dtype=tl.int64)
    global_chunk = (chunk_offset + tl.zeros((), dtype=tl.int64)) + local_chunk
    layer = global_chunk // M_i64
    m = global_chunk % M_i64
    i_hk = i_h // GQA

    row = tl.load(Rows + m).to(tl.int64)
    map_off = tl.load(Offs + layer * 11 + 6)
    page = tl.load(MapBase + map_off + row).to(tl.int64)
    v_off = tl.multiple_of(tl.load(Offs + layer * 11 + 1), 8)
    ep_off = tl.multiple_of(tl.load(Offs + layer * 11 + 4), 4)
    rp_off = tl.multiple_of(tl.load(Offs + layer * 11 + 5), 4)
    es = tl.multiple_of(tl.load(Offs + layer * 11 + 9), 4)
    rs = tl.multiple_of(tl.load(Offs + layer * 11 + 10), 4)

    v_ptr = VBase + v_off + (row * BT * HV + i_h) * V_DIM
    ep_ptr = EpBase + ep_off + tl.multiple_of(page * es, 4) + i_h * (V_DIM * K_DIM)
    rp_ptr = RpBase + rp_off + tl.multiple_of(page * rs, 4) + i_h * (V_DIM * K_DIM)

    o_t = tl.arange(0, BT)
    b_beta = tl.load(Beta_ptr + local_head * BT + o_t)
    p_A = tl.make_block_ptr(Ai_hm_ptr + local_head * (BT * BT), (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
    b_A = tl.load(p_A, eviction_policy="evict_first")
    b_g = tl.load(G_cs_ptr + local_head * BT + o_t)
    b_g_exp = tl.exp(b_g)
    b_g_last = tl.load(G_cs_ptr + local_head * BT + (BT - 1))
    b_decay_v = tl.exp(b_g_last - b_g)
    b_g_last_exp = tl.exp(b_g_last)

    bos = local_chunk * BT
    k_base = K_ptr + (bos * HK + i_hk) * K_DIM
    k_stride = HK * K_DIM
    p_k1 = tl.make_block_ptr(k_base, (BT, K_DIM), (k_stride, 1), (0, 0), (BT, 64), (1, 0))
    b_k1 = tl.load(p_k1)
    b_w1 = tl.dot(b_A, (b_k1 * b_beta[:, None] * b_g_exp[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
    p_k2 = tl.make_block_ptr(k_base, (BT, K_DIM), (k_stride, 1), (0, 64), (BT, 64), (1, 0))
    b_k2 = tl.load(p_k2)
    b_w2 = tl.dot(b_A, (b_k2 * b_beta[:, None] * b_g_exp[:, None]).to(tl.bfloat16)).to(tl.bfloat16)

    b_k1_T = tl.trans(b_k1)
    b_k2_T = tl.trans(b_k2)
    o_k = tl.arange(0, 64).to(tl.int64)

    N_ITERS: tl.constexpr = V_DIM // BV
    for i_v in range(N_ITERS):
        v0 = i_v * BV
        o_v = tl.arange(0, BV).to(tl.int64) + v0
        h_off1 = o_v[:, None] * K_DIM + o_k[None, :]
        h_off2 = o_v[:, None] * K_DIM + (64 + o_k)[None, :]

        # Issue streaming HBM state loads ahead of dot(b_A, b_vb) to hide latency.
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32) + tl.load(ep_ptr + h_off1, eviction_policy="evict_first")
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32) + tl.load(ep_ptr + h_off2, eviction_policy="evict_first")
        p_v = tl.make_block_ptr(v_ptr, (BT, V_DIM), (HV * V_DIM, 1), (0, v0), (BT, BV), (1, 0))
        b_v_raw = tl.load(p_v)
        b_u = tl.dot(b_A, (b_v_raw * b_beta[:, None]).to(tl.bfloat16), allow_tf32=False).to(tl.bfloat16)

        b_v = tl.dot(b_w1, tl.trans(b_h1).to(tl.bfloat16))
        b_v += tl.dot(b_w2, tl.trans(b_h2).to(tl.bfloat16))
        b_v = ((b_u - b_v) * b_decay_v[:, None]).to(tl.bfloat16)

        # Match chunk_gated_delta_rule_fwd_kernel_h_blockdim64 exact fma.rn.f32.
        b_h1 = tl.fma(b_h1, b_g_last_exp, tl.trans(tl.dot(b_k1_T, b_v)))
        b_h2 = tl.fma(b_h2, b_g_last_exp, tl.trans(tl.dot(b_k2_T, b_v)))

        tl.store(ep_ptr + h_off1, b_h1, eviction_policy="evict_first")
        tl.store(ep_ptr + h_off2, b_h2, eviction_policy="evict_first")
        tl.store(
            rp_ptr + h_off1,
            b_h1.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32),
            eviction_policy="evict_first",
        )
        tl.store(
            rp_ptr + h_off2,
            b_h2.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32),
            eviction_policy="evict_first",
        )


def _max_chunks_per_wave(
    hk: int,
    hv: int,
    c: int,
    k_dim: int,
    device: torch.device,
) -> int:
    """Derive a memory-safe chunk wave size from geometry and device HBM."""
    # Transient buffers per chunk (1 layer x 1 row):
    # k_norm (C*Hk*K*2) + g_cs (C*HV*4) + beta (C*HV*2) + A_hm (HV*C*C*4)
    # + Ai16_hm (HV*C*16*4) + Ai_hm (HV*C*C*2).
    bytes_per_chunk = c * hk * k_dim * 2 + c * hv * 6 + hv * c * (c * 6 + 64)
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except Exception:
        total_mem = 80 << 30
    # Bound transient scratch to ~1% of device HBM (<= 2 GiB, >= 256 MiB):
    # on B200 (183 GiB) -> ~1.91 GiB -> ~1680 Q35 chunks (1 wave for bs<=56,
    # 2 waves for bs=64..96, 5 waves for bs=256), >4x smaller than the legacy
    # 32-row copy peak (+8.2 GiB) while staying within <1% of unbounded speed.
    budget = min(_WAVE_MAX_BYTES, max(256 << 20, total_mem // 96))
    return max(1, budget // max(1, bytes_per_chunk))


def fused_resync_sm100(
    offset_table: torch.Tensor,
    offset_bases: tuple[torch.Tensor, ...],
    rows: torch.Tensor,
    *,
    num_layers: int,
    hk: int,
    hv: int,
    c: int,
    k_dim: int,
    v_dim: int,
) -> None:
    """Execute exact 0-ULP SM100 batched GDN boundary resync across all layers in-place."""
    m = int(rows.numel())
    if m == 0:
        return
    gqa = hv // hk
    device = rows.device
    k_base, v_base, a_base, b_base, ep_base, rp_base, map_base, alog_base, bias_base = offset_bases

    # Select largest REPS dividing (C * Hk // 8) up to _L2_REPS (safe for Q38 TP8 Hk=2 too).
    blocks_per_chunk = (c * hk) // 8
    reps = _L2_REPS
    while reps > 1 and (blocks_per_chunk % reps) != 0:
        reps //= 2
    k1_groups = blocks_per_chunk // reps
    k2_groups = (hv + _GATE_HEADS_PER_CTA - 1) // _GATE_HEADS_PER_CTA

    total_chunks = num_layers * m
    wave_chunks = _max_chunks_per_wave(hk, hv, c, k_dim, device)
    buf_chunks = min(total_chunks, wave_chunks)
    buf_hv = buf_chunks * hv

    # Allocate reusable scratch buffers ONCE across all chunk waves.
    k_norm = torch.empty((1, buf_chunks * c, hk, k_dim), dtype=torch.bfloat16, device=device)
    g_cs = torch.empty((buf_hv, c), dtype=torch.float32, device=device)
    beta = torch.empty((buf_hv, c), dtype=torch.bfloat16, device=device)
    a_hm = torch.empty((buf_hv, c, c), dtype=torch.float32, device=device)
    ai16_hm = torch.empty((buf_hv, c, 16), dtype=torch.float32, device=device)
    ai_hm = torch.empty((buf_hv, c, c), dtype=torch.bfloat16, device=device)

    for chunk_offset in range(0, total_chunks, wave_chunks):
        w = min(wave_chunks, total_chunks - chunk_offset)
        w_hv = w * hv

        _resync_direct_l2_norm_kernel[(w * k1_groups,)](
            offset_table,
            rows,
            k_base,
            k_norm,
            m,
            chunk_offset,
            HK=hk,
            C=c,
            K_DIM=k_dim,
            BLOCK_M=8,
            REPS=reps,
            num_warps=8,
            enable_fp_fusion=False,
        )
        _resync_direct_gate_cumsum_kernel[(w * k2_groups,)](
            offset_table,
            rows,
            a_base,
            b_base,
            alog_base,
            bias_base,
            g_cs,
            beta,
            m,
            chunk_offset,
            HV=hv,
            C=c,
            HEADS_PER_CTA=_GATE_HEADS_PER_CTA,
            num_warps=2,
            enable_fp_fusion=False,
        )
        _resync_kkt_hm_kernel[(w_hv,)](
            k_norm,
            beta,
            g_cs,
            a_hm,
            HK=hk,
            HV=hv,
            GQA=gqa,
            K_DIM=k_dim,
            BT=c,
            num_warps=_KKT_WARPS,
            num_stages=_KKT_STAGES,
        )
        _resync_solve16_hm_kernel[(w_hv * 4,)](
            a_hm,
            ai16_hm,
            BT=c,
            num_warps=1,
            num_stages=3,
        )
        _resync_merge64_hm_kernel[(w_hv,)](
            a_hm,
            ai16_hm,
            ai_hm,
            BT=c,
            num_warps=2,
            num_stages=2,
        )
        _resync_fused_wy_fwd_h_kernel[(w_hv,)](
            offset_table,
            rows,
            v_base,
            ep_base,
            rp_base,
            map_base,
            k_norm,
            beta,
            g_cs,
            ai_hm,
            m,
            chunk_offset,
            HK=hk,
            HV=hv,
            GQA=gqa,
            K_DIM=k_dim,
            V_DIM=v_dim,
            BT=c,
            BV=_FUSED_WYH_BV,
            num_warps=_FUSED_WYH_WARPS,
            num_stages=_FUSED_WYH_STAGES,
        )
    del k_norm, g_cs, beta, a_hm, ai16_hm, ai_hm
