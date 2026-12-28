# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Causal SWA candidate that folds canonical R128 partials on chip.

The original producer/reducer stays available in gemma4_invariant_swa. This
candidate preserves its KV32 region math and ascending-region fold, while
avoiding the FP32 partial workspace. It supports causal contiguous SWA only.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ....device import require_supported_cuda_device
from . import fa4 as _swa_fa4
from .triton import gemma4_swa_num_region_slots

_route_stats: dict[str, int] = {}


@triton.jit
def _gemma4_swa_fused_canonical(
    Q, K, V, O, LSE,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_ob, stride_oh, stride_oq, stride_od,
    stride_lb, stride_lh, stride_lq,
    query_start, q_len, kv_len,
    NUM_REGION_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_Q: tl.constexpr = 16,
):
    pid = tl.program_id(0).to(tl.int64)
    q_blocks = tl.cdiv(q_len, BLOCK_Q).to(tl.int64)
    q_block = (pid % q_blocks).to(tl.int32)
    bkv = pid // q_blocks
    batch = bkv // 8
    kv_head = bkv % 8
    row = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, 256).to(tl.int64)
    key_offsets = tl.arange(0, 32)
    q_pos = q_block * BLOCK_Q + row // 2
    q_abs = query_start + q_pos
    q_head = kv_head * 2 + row % 2
    q_mask = q_pos < q_len
    q = tl.load(Q + batch * stride_qb + q_head[:, None].to(tl.int64) * stride_qh
                + q_pos[:, None].to(tl.int64) * stride_qq + dims[None, :] * stride_qd,
                q_mask[:, None], other=0.0)
    first_visible = tl.maximum(0, query_start + q_block * BLOCK_Q - 1024 + 1)
    region_base = first_visible // 128
    merged_m = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    merged_l = tl.zeros((BLOCK_M,), tl.float32)
    merged_acc = tl.zeros((BLOCK_M, 256), tl.float32)
    for region_slot in range(NUM_REGION_SLOTS):
        region_start = (region_base + region_slot) * 128
        region_end = tl.minimum(region_start + 128, kv_len)
        region_m = tl.full((BLOCK_M,), float('-inf'), tl.float32)
        region_l = tl.zeros((BLOCK_M,), tl.float32)
        region_acc = tl.zeros((BLOCK_M, 256), tl.float32)
        for tile_offset in range(0, 128, 32):
            kv_pos = region_start + tile_offset + key_offsets
            kv_mask = kv_pos < region_end
            k = tl.load(K + batch * stride_kb + kv_head * stride_kh
                        + kv_pos[None, :].to(tl.int64) * stride_kk + dims[:, None] * stride_kd,
                        kv_mask[None, :], other=0.0)
            v = tl.load(V + batch * stride_vb + kv_head * stride_vh
                        + kv_pos[:, None].to(tl.int64) * stride_vk + dims[None, :] * stride_vd,
                        kv_mask[:, None], other=0.0)
            valid = q_mask[:, None] & kv_mask[None, :] & (kv_pos[None, :] <= q_abs[:, None])
            valid &= q_abs[:, None] - kv_pos[None, :] < 1024
            scores = tl.zeros((BLOCK_M, 32), tl.float32)
            scores += 1.4426950408889634 * tl.dot(q, k)
            scores = tl.where(valid, scores, float('-inf'))
            tile_max = tl.max(scores, axis=1)
            next_m = tl.maximum(region_m, tile_max)
            finite_next = next_m > float('-inf')
            safe_next_m = tl.where(finite_next, next_m, 0.0)
            alpha = tl.where(region_m > float('-inf'), tl.exp2(region_m - safe_next_m), 0.0)
            p = tl.exp2(scores - safe_next_m[:, None])
            region_l = region_l * alpha + tl.sum(p, axis=1)
            region_acc = region_acc * alpha[:, None]
            region_acc += tl.dot(p.to(v.dtype), v)
            region_m = tl.where(finite_next, next_m, float('-inf'))

        next_m = tl.maximum(merged_m, region_m)
        finite_next = next_m > float('-inf')
        safe_next_m = tl.where(finite_next, next_m, 0.0)
        alpha = tl.where(merged_m > float('-inf'), tl.exp2(merged_m - safe_next_m), 0.0)
        beta = tl.where(region_m > float('-inf'), tl.exp2(region_m - safe_next_m), 0.0)
        merged_l = merged_l * alpha + region_l * beta
        merged_acc = merged_acc * alpha[:, None] + region_acc * beta[:, None]
        merged_m = tl.where(finite_next, next_m, float('-inf'))

    output_ptr = O + batch * stride_ob + q_head[:, None].to(tl.int64) * stride_oh
    output_ptr += q_pos[:, None].to(tl.int64) * stride_oq + dims[None, :] * stride_od
    tl.store(output_ptr, merged_acc / merged_l[:, None], q_mask[:, None])
    lse_ptr = LSE + batch * stride_lb + q_head.to(tl.int64) * stride_lh + q_pos.to(tl.int64) * stride_lq
    # The standalone row reducer rounds this multiply before adding log(l).
    # Fusion otherwise lets SM100 contract it into fma.f32x2, changing FP32 LSE.
    scaled_m = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3F317218;", constraints="=f,f",
        args=[merged_m], dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(lse_ptr, scaled_m + tl.log(merged_l), q_mask)


def gemma4_swa_contiguous_fused_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_start: int | None = None,
    scale: float = 1.0,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    """Run the standalone causal candidate; unsupported routes fail explicitly."""
    if q.ndim != 4 or tuple(q.shape[1::2]) != (16, 256):
        raise ValueError("fused SWA requires Q [B,16,Q,256]")
    if k.ndim != 4 or tuple(k.shape[1::2]) != (8, 256) or v.shape != k.shape or q.shape[0] != k.shape[0]:
        raise ValueError("fused SWA requires matching K/V [B,8,KV,256]")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("fused SWA requires BF16 Q/K/V")
    if q.device != k.device or q.device != v.device:
        raise ValueError("fused SWA requires Q/K/V on one device")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("fused SWA requires contiguous head dimensions")
    if any(t.requires_grad for t in (q, k, v)):
        raise NotImplementedError("fused SWA is forward-only; use the training autograd adapter")
    if scale != 1.0:
        raise NotImplementedError("fused SWA candidate supports causal scale=1")
    if q.shape[2] < 2:
        raise NotImplementedError("fused SWA candidate excludes the single-row decode route")
    require_supported_cuda_device(q.device)
    batch, _, q_len, _ = q.shape
    kv_len = k.shape[2]
    if query_start is None:
        query_start = kv_len - q_len
    if query_start < 0 or query_start + q_len > kv_len:
        raise ValueError("query_start must place every query inside K/V")
    output_supplied = output is not None
    lse_supplied = lse is not None
    if not output_supplied:
        output = torch.empty_like(q)
    if not lse_supplied:
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    if output_supplied:
        if output.shape != q.shape or output.device != q.device or output.dtype != q.dtype:
            raise ValueError("output must match Q")
    if lse_supplied:
        if lse.shape != q.shape[:-1] or lse.device != q.device or lse.dtype != torch.float32:
            raise ValueError("LSE must be FP32 [B,16,Q]")
    if batch <= 0 or kv_len <= 0:
        raise ValueError("batch and K/V lengths must be positive")
    if output_supplied or lse_supplied:
        if output.requires_grad or lse.requires_grad:
            raise ValueError("forward buffers must not require gradients")
        if any(torch._C._overlaps(dst, src) for dst in (output, lse) for src in (q, k, v)):
            raise ValueError("output and LSE must not alias Q/K/V")
        if torch._C._overlaps(output, lse):
            raise ValueError("output and LSE must not alias each other")
        if any(torch._debug_has_internal_overlap(dst) == 1 for dst in (output, lse)):
            raise ValueError("output and LSE must not have overlapping elements")

    if query_start == kv_len - q_len and _swa_fa4.can_use_fa4_contig(
        q, k, v, scale, output=output, lse=lse
    ):
        with torch.cuda.device(q.device):
            _swa_fa4.gemma4_swa_fa4_contiguous_forward(q, k, v, output=output, lse=lse)
    else:
        slots = gemma4_swa_num_region_slots(max_query_len=q_len, max_seq_len=kv_len)
        q_blocks = triton.cdiv(q_len, 16)
        with torch.cuda.device(q.device):
            _gemma4_swa_fused_canonical[(batch * 8 * q_blocks,)](
                q, k, v, output, lse, *q.stride(), *k.stride(), *v.stride(), *output.stride(), *lse.stride(),
                query_start, q_len, kv_len, NUM_REGION_SLOTS=slots,
                num_warps=4, num_stages=3,
            )
    _route_stats["causal_canonical_r128_fused"] = _route_stats.get("causal_canonical_r128_fused", 0) + 1
    return output, lse, None


def get_gemma4_swa_fused_stats(*, reset: bool = False) -> dict[str, int]:
    result = dict(_route_stats)
    if reset:
        _route_stats.clear()
    return result
