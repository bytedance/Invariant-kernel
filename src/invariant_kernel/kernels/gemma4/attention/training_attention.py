# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Production Gemma 4 causal training-attention backward for B200.

This module owns the mathematical backward used behind the public invariant
forward. On SM100/B200, causal global D=512 (Hq=16, Hkv=2, slide_size=0)
dispatches 100% of sequence lengths to ``gemma4_d512_backward_sm100`` (using
exact causal zero-padding to ``max(256, ceil_128(N))`` when needed). Triton
backward kernels serve non-SM100 devices and non-D=512 fallback shapes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from invariant_kernel.device import select_gqa_kernel_config
from ...common.arch import sm_capability


@triton.jit
def _flash_attn_gqa_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, O_ptr, dQ_ptr,
    LSE_ptr, Delta_ptr,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_don, stride_dod,
    stride_ob, stride_oh, stride_on, stride_od,
    stride_dqb, stride_dqh, stride_dqn, stride_dqd,
    stride_lseb, stride_lseh, stride_lsen,
    stride_db, stride_dh, stride_dn,
    N_Q_HEADS, N_KV_HEADS, SEQ_LEN,
    HEAD_DIM: tl.constexpr,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SLIDE_SIZE: tl.constexpr,  # 0 = no sliding window
    STORE_DELTA: tl.constexpr,  # True: fuse delta = rowsum(dO * O) into dQ prologue
):
    pid = tl.program_id(0).to(tl.int64)
    q_h_idx_i64 = tl.program_id(1).to(tl.int64)
    n_q_blks = tl.cdiv(SEQ_LEN + tl.zeros((), dtype=tl.int64), BLOCK_Q)
    b_idx_i64 = pid // n_q_blks
    q_block_idx = (pid % n_q_blks).to(tl.int32)
    kv_h_idx_i64 = q_h_idx_i64 * N_KV_HEADS // N_Q_HEADS

    q_base = Q_ptr + b_idx_i64 * stride_qb + q_h_idx_i64 * stride_qh
    k_base = K_ptr + b_idx_i64 * stride_kb + kv_h_idx_i64 * stride_kh
    v_base = V_ptr + b_idx_i64 * stride_vb + kv_h_idx_i64 * stride_vh
    do_base = dO_ptr + b_idx_i64 * stride_dob + q_h_idx_i64 * stride_doh
    dq_base = dQ_ptr + b_idx_i64 * stride_dqb + q_h_idx_i64 * stride_dqh

    q_offsets = q_block_idx * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = q_offsets < SEQ_LEN
    q_offsets = q_offsets.to(tl.int64)
    d_range = tl.arange(0, HEAD_DIM).to(tl.int64)

    # Load Q, dO blocks (persist across KV iterations)
    q_ptrs = q_base + q_offsets[:, None] * stride_qn + d_range[None, :] * stride_qd
    q_block = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    do_ptrs = do_base + q_offsets[:, None] * stride_don + d_range[None, :] * stride_dod
    do_block = tl.load(do_ptrs, mask=q_mask[:, None], other=0.0)

    # Load LSE and Delta for this Q block
    lse_ptrs = LSE_ptr + b_idx_i64 * stride_lseb + q_h_idx_i64 * stride_lseh + q_offsets * stride_lsen
    lse = tl.load(lse_ptrs, mask=q_mask, other=0.0)
    delta_ptrs = Delta_ptr + b_idx_i64 * stride_db + q_h_idx_i64 * stride_dh + q_offsets * stride_dn
    if STORE_DELTA:
        o_base = O_ptr + b_idx_i64 * stride_ob + q_h_idx_i64 * stride_oh
        o_ptrs = o_base + q_offsets[:, None] * stride_on + d_range[None, :] * stride_od
        o_block = tl.load(o_ptrs, mask=q_mask[:, None], other=0.0)
        delta = tl.sum(do_block.to(tl.float32) * o_block.to(tl.float32), axis=1)
        tl.store(delta_ptrs, delta, mask=q_mask)
    else:
        delta = tl.load(delta_ptrs, mask=q_mask, other=0.0)

    # Determine KV iteration range (mirrors forward kernel logic)
    if IS_CAUSAL:
        kv_end = (q_block_idx + 1) * BLOCK_Q
    else:
        kv_end = SEQ_LEN

    if IS_CAUSAL and SLIDE_SIZE > 0:
        kv_min = tl.maximum(0, q_block_idx * BLOCK_Q - SLIDE_SIZE + 1)
        kv_loop_start = (kv_min // BLOCK_KV) * BLOCK_KV
    else:
        kv_loop_start = 0

    dq_acc = tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    scale_log2e = scale * LOG2E
    lse_log2 = lse * LOG2E

    for kv_start in range(kv_loop_start, kv_end, BLOCK_KV):
        kv_offsets = kv_start + tl.arange(0, BLOCK_KV)
        kv_mask = kv_offsets < SEQ_LEN
        kv_offsets = kv_offsets.to(tl.int64)

        k_ptrs = k_base + kv_offsets[:, None] * stride_kn + d_range[None, :] * stride_kd
        k_block = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0)
        v_ptrs = v_base + kv_offsets[:, None] * stride_vn + d_range[None, :] * stride_vd
        v_block = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0)

        scores = tl.dot(q_block, tl.trans(k_block)).to(tl.float32) * scale_log2e
        if IS_CAUSAL:
            if SLIDE_SIZE > 0:
                valid = (
                    (kv_offsets[None, :] <= q_offsets[:, None])
                    & (q_offsets[:, None] - kv_offsets[None, :] < SLIDE_SIZE)
                    & kv_mask[None, :]
                )
            else:
                valid = (kv_offsets[None, :] <= q_offsets[:, None]) & kv_mask[None, :]
        else:
            valid = kv_mask[None, :]
        scores = tl.where(valid, scores, -float("inf"))
        p = tl.math.exp2(scores - lse_log2[:, None])

        dp = tl.dot(do_block, tl.trans(v_block)).to(tl.float32)
        ds = p * (dp - delta[:, None])
        ds = tl.where(valid, ds, 0.0)

        dq_acc += tl.dot(ds.to(k_block.dtype), k_block).to(tl.float32)

    dq_acc *= scale

    dq_ptrs = dq_base + q_offsets[:, None] * stride_dqn + d_range[None, :] * stride_dqd
    tl.store(dq_ptrs, dq_acc.to(q_block.dtype), mask=q_mask[:, None])


@triton.jit
def _flash_attn_gqa_bwd_dkv_packed_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dK_ptr, dV_ptr,
    LSE_ptr, Delta_ptr,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_don, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_lseb, stride_lseh, stride_lsen,
    stride_db, stride_dh, stride_dn,
    N_Q_HEADS, N_KV_HEADS, SEQ_LEN,
    HEAD_DIM: tl.constexpr,
    scale,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    GQA_RATIO: tl.constexpr,  # N_Q_HEADS // N_KV_HEADS
    IS_CAUSAL: tl.constexpr,
    SLIDE_SIZE: tl.constexpr,
    Q_SPLITS: tl.constexpr,  # 1 = direct store; >1 = atomic_add (caller pre-zeros dK/dV)
):
    # Grid: (B * cdiv(SEQ_LEN, BLOCK_KV), N_KV_HEADS, Q_SPLITS)
    pid = tl.program_id(0).to(tl.int64)
    kv_h_idx = tl.program_id(1)
    split_idx = tl.program_id(2)
    n_kv_blks = tl.cdiv(SEQ_LEN + tl.zeros((), dtype=tl.int64), BLOCK_KV)
    b_idx_i64 = pid // n_kv_blks
    kv_block_idx = (pid % n_kv_blks).to(tl.int32)
    kv_h_idx_i64 = kv_h_idx.to(tl.int64)

    k_base = K_ptr + b_idx_i64 * stride_kb + kv_h_idx_i64 * stride_kh
    v_base = V_ptr + b_idx_i64 * stride_vb + kv_h_idx_i64 * stride_vh
    dk_base = dK_ptr + b_idx_i64 * stride_dkb + kv_h_idx_i64 * stride_dkh
    dv_base = dV_ptr + b_idx_i64 * stride_dvb + kv_h_idx_i64 * stride_dvh

    kv_offsets = kv_block_idx * BLOCK_KV + tl.arange(0, BLOCK_KV)
    kv_mask = kv_offsets < SEQ_LEN
    kv_offsets = kv_offsets.to(tl.int64)
    d_range = tl.arange(0, HEAD_DIM).to(tl.int64)

    k_ptrs = k_base + kv_offsets[:, None] * stride_kn + d_range[None, :] * stride_kd
    k_block = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0)
    v_ptrs = v_base + kv_offsets[:, None] * stride_vn + d_range[None, :] * stride_vd
    v_block = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0)

    dk_acc = tl.zeros([BLOCK_KV, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_KV, HEAD_DIM], dtype=tl.float32)
    dv_ptrs = dv_base + kv_offsets[:, None] * stride_dvn + d_range[None, :] * stride_dvd

    LOG2E: tl.constexpr = 1.4426950408889634
    scale_log2e = scale * LOG2E

    if IS_CAUSAL:
        q_start = (kv_block_idx * BLOCK_KV // BLOCK_Q) * BLOCK_Q
    else:
        q_start = 0

    if IS_CAUSAL and SLIDE_SIZE > 0:
        kv_last = kv_block_idx * BLOCK_KV + BLOCK_KV - 1
        q_max = kv_last + SLIDE_SIZE - 1
        q_loop_end = ((q_max // BLOCK_Q) + 1) * BLOCK_Q
        q_loop_end = tl.minimum(SEQ_LEN, q_loop_end)
    else:
        q_loop_end = SEQ_LEN

    if Q_SPLITS > 1:
        total_q_blocks = (q_loop_end - q_start + BLOCK_Q - 1) // BLOCK_Q
        blocks_per_split = (total_q_blocks + Q_SPLITS - 1) // Q_SPLITS
        q_lo = q_start + split_idx * blocks_per_split * BLOCK_Q
        q_hi = tl.minimum(q_loop_end, q_start + (split_idx + 1) * blocks_per_split * BLOCK_Q)
    else:
        q_lo = q_start
        q_hi = q_loop_end

    for qh_offset in tl.static_range(GQA_RATIO):
        q_h_idx = kv_h_idx * GQA_RATIO + qh_offset
        q_h_idx_i64 = q_h_idx.to(tl.int64)
        q_base = Q_ptr + b_idx_i64 * stride_qb + q_h_idx_i64 * stride_qh
        do_base = dO_ptr + b_idx_i64 * stride_dob + q_h_idx_i64 * stride_doh
        lse_base = LSE_ptr + b_idx_i64 * stride_lseb + q_h_idx_i64 * stride_lseh
        delta_base = Delta_ptr + b_idx_i64 * stride_db + q_h_idx_i64 * stride_dh

        for q_start_pos in range(q_lo, q_hi, BLOCK_Q):
            q_offsets = q_start_pos + tl.arange(0, BLOCK_Q)
            q_mask_local = q_offsets < SEQ_LEN
            q_offsets = q_offsets.to(tl.int64)

            q_ptrs = q_base + q_offsets[:, None] * stride_qn + d_range[None, :] * stride_qd
            q_block = tl.load(q_ptrs, mask=q_mask_local[:, None], other=0.0)
            do_ptrs = do_base + q_offsets[:, None] * stride_don + d_range[None, :] * stride_dod
            do_block = tl.load(do_ptrs, mask=q_mask_local[:, None], other=0.0)
            lse = tl.load(lse_base + q_offsets * stride_lsen, mask=q_mask_local, other=0.0)
            delta = tl.load(delta_base + q_offsets * stride_dn, mask=q_mask_local, other=0.0)
            lse_log2 = lse * LOG2E

            scores = tl.dot(q_block, tl.trans(k_block)).to(tl.float32) * scale_log2e
            if IS_CAUSAL:
                if SLIDE_SIZE > 0:
                    valid = (
                        (kv_offsets[None, :] <= q_offsets[:, None])
                        & kv_mask[None, :]
                        & q_mask_local[:, None]
                        & (q_offsets[:, None] - kv_offsets[None, :] < SLIDE_SIZE)
                    )
                else:
                    valid = (
                        (kv_offsets[None, :] <= q_offsets[:, None])
                        & kv_mask[None, :]
                        & q_mask_local[:, None]
                    )
            else:
                valid = kv_mask[None, :] & q_mask_local[:, None]
            scores = tl.where(valid, scores, -float("inf"))
            p = tl.math.exp2(scores - lse_log2[:, None])

            dv_acc += tl.dot(tl.trans(p.to(do_block.dtype)), do_block).to(tl.float32)

            dp = tl.dot(do_block, tl.trans(v_block)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            ds = tl.where(valid, ds, 0.0)

            dk_acc += tl.dot(tl.trans(ds.to(q_block.dtype)), q_block).to(tl.float32)

    dk_acc *= scale

    dk_ptrs = dk_base + kv_offsets[:, None] * stride_dkn + d_range[None, :] * stride_dkd
    if Q_SPLITS > 1:
        tl.atomic_add(dk_ptrs, dk_acc.to(k_block.dtype), mask=kv_mask[:, None])
        tl.atomic_add(dv_ptrs, dv_acc.to(v_block.dtype), mask=kv_mask[:, None])
    else:
        tl.store(dk_ptrs, dk_acc.to(k_block.dtype), mask=kv_mask[:, None])
        tl.store(dv_ptrs, dv_acc.to(v_block.dtype), mask=kv_mask[:, None])


class FlashAttnGQAFunction(torch.autograd.Function):
    @staticmethod
    def backward(ctx, do):
        if not ctx.softmax_exp2:
            raise NotImplementedError(
                "softmax_exp2=False is a forward-only diagnostic path; "
                "backward still assumes exp2-domain LSE reconstruction."
            )
        q, k, v, o, lse = ctx.saved_tensors
        if ctx.output_layout_bnhd:
            do = do.permute(0, 2, 1, 3)
        causal = ctx.causal
        slide_size = ctx.slide_size
        B, H_Q, N, D = q.shape
        _, H_KV, _, _ = k.shape
        scale = ctx.scale

        if (
            D == 512
            and H_Q == 16
            and H_KV == 2
            and causal
            and slide_size == 0
        ):
            from .bwd_sm100 import (
                gemma4_d512_backward_sm100,
                is_sm100_d512_bwd_eligible,
            )

            if is_sm100_d512_bwd_eligible(
                q,
                k,
                v,
                o,
                lse,
                do,
                causal=causal,
                slide_size=slide_size,
                softmax_exp2=ctx.softmax_exp2,
            ):
                dq, dk, dv = gemma4_d512_backward_sm100(
                    q, k, v, o, lse, do, scale=scale
                )
                return (dq, dk, dv) + (None,) * 32
            if (
                N >= 1
                and q.is_cuda
                and all(t.dtype == torch.bfloat16 for t in (q, k, v, o, do))
                and lse.dtype == torch.float32
                and all(t.device == q.device for t in (k, v, o, do, lse))
                and sm_capability(q.device)[0] == 10
            ):
                def _align_bwd(t: torch.Tensor) -> torch.Tensor:
                    if (
                        t.stride(-1) == 1
                        and t.data_ptr() % 16 == 0
                        and t.stride(0) % 64 == 0
                        and t.stride(1) % 64 == 0
                        and t.stride(2) % 64 == 0
                    ):
                        return t
                    return t.contiguous()

                q_c, k_c, v_c, o_c, do_c = (
                    _align_bwd(t) for t in (q, k, v, o, do)
                )
                if is_sm100_d512_bwd_eligible(
                    q_c,
                    k_c,
                    v_c,
                    o_c,
                    lse,
                    do_c,
                    causal=causal,
                    slide_size=slide_size,
                    softmax_exp2=ctx.softmax_exp2,
                ):
                    dq, dk, dv = gemma4_d512_backward_sm100(
                        q_c, k_c, v_c, o_c, lse, do_c, scale=scale
                    )
                    return (dq, dk, dv) + (None,) * 32

        delta = torch.empty(B, H_Q, N, dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        GQA_RATIO = H_Q // H_KV

        dq_cfg = select_gqa_kernel_config(
            "backward_dq",
            device=q.device,
            head_dim=D,
            n_q_heads=H_Q,
            n_kv_heads=H_KV,
        )
        BLOCK_Q_BW = min(dq_cfg["BLOCK_Q"], triton.next_power_of_2(N))
        BLOCK_KV_BW = min(dq_cfg["BLOCK_KV"], triton.next_power_of_2(N))
        num_warps_bw = dq_cfg["num_warps"]
        num_stages_bw = dq_cfg["num_stages"]
        grid_dq = (B * triton.cdiv(N, BLOCK_Q_BW), H_Q)

        _flash_attn_gqa_bwd_dq_kernel[grid_dq](
            q, k, v, do, o, dq, lse, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            N_Q_HEADS=H_Q, N_KV_HEADS=H_KV, SEQ_LEN=N,
            HEAD_DIM=D, scale=scale,
            BLOCK_Q=BLOCK_Q_BW, BLOCK_KV=BLOCK_KV_BW,
            IS_CAUSAL=causal,
            SLIDE_SIZE=slide_size,
            STORE_DELTA=True,
            num_warps=num_warps_bw, num_stages=num_stages_bw,
        )

        dkv_cfg = select_gqa_kernel_config(
            "backward_dkv",
            device=q.device,
            head_dim=D,
            n_q_heads=H_Q,
            n_kv_heads=H_KV,
            seq_len=N,
            batch=B,
            grid_dependent_dkv=True,
        )
        BLOCK_KV_DKV = min(dkv_cfg["BLOCK_KV"], triton.next_power_of_2(N))
        BLOCK_Q_DKV = min(dkv_cfg["BLOCK_Q"], triton.next_power_of_2(N))
        num_warps_dkv = dkv_cfg["num_warps"]
        num_stages_dkv = dkv_cfg["num_stages"]

        raw_grid_dkv = triton.cdiv(N, BLOCK_KV_DKV) * B * H_KV
        target_grid = 128 if BLOCK_KV_DKV == 64 else 256
        if raw_grid_dkv >= target_grid:
            Q_SPLITS_DKV = 1
        elif raw_grid_dkv * 2 >= target_grid:
            Q_SPLITS_DKV = 2
        elif raw_grid_dkv * 4 >= target_grid:
            Q_SPLITS_DKV = 4
        else:
            Q_SPLITS_DKV = 8

        grid_dkv = (B * triton.cdiv(N, BLOCK_KV_DKV), H_KV, Q_SPLITS_DKV)

        if Q_SPLITS_DKV > 1:
            dkv = torch.empty((2,) + k.shape, dtype=k.dtype, device=k.device)
            dkv.zero_()
            dk, dv = dkv[0], dkv[1]
        else:
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)

        _flash_attn_gqa_bwd_dkv_packed_kernel[grid_dkv](
            q, k, v, do, dk, dv, lse, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            N_Q_HEADS=H_Q, N_KV_HEADS=H_KV, SEQ_LEN=N,
            HEAD_DIM=D, scale=scale,
            BLOCK_Q=BLOCK_Q_DKV, BLOCK_KV=BLOCK_KV_DKV,
            GQA_RATIO=GQA_RATIO,
            IS_CAUSAL=causal,
            SLIDE_SIZE=slide_size,
            Q_SPLITS=Q_SPLITS_DKV,
            num_warps=num_warps_dkv, num_stages=num_stages_dkv,
        )

        return (dq, dk, dv) + (None,) * 32


__all__ = ["FlashAttnGQAFunction"]
