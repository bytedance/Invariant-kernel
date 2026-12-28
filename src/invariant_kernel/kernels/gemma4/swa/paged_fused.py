# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Isolated page16 causal SWA fusion using qualified on-chip R128/KV32 arithmetic.

Only request/page addressing differs from gemma4_invariant_swa_fused. The
multiply/add recurrence, BF16 P cast, ascending region merge and explicit LSE
multiply rounding are copied unchanged.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import fa4 as _swa_fa4
from .triton import (
    Gemma4SwaWorkspace,
    _validate_paged_swa_inputs,
    gemma4_swa_num_region_slots,
    gemma4_swa_paged_forward,
)

_route_stats: dict[str, int] = {}


@triton.jit
def _gemma4_swa_paged_fused_canonical(
    Q, K, V, QSTART, SEQLENS, TABLE, O, LSE,
    stride_qq, stride_qh, stride_qd,
    stride_kb, stride_kk, stride_kh, stride_kd,
    stride_vb, stride_vk, stride_vh, stride_vd,
    stride_tb, stride_tn,
    stride_oq, stride_oh, stride_od,
    stride_lq, stride_lh,
    max_query_len,
    NUM_REGION_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr = 32,
    BLOCK_Q: tl.constexpr = 16,
    num_reqs=-1,
    table_width=-1,
    num_blocks=-1,
):
    pid = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    num_q_blocks = tl.maximum((max_query_len + BLOCK_Q - 1) // BLOCK_Q, 1).to(tl.int64)
    batch = pid // num_q_blocks
    q_block = (pid % num_q_blocks).to(tl.int32)
    eff_num_reqs = tl.where(
        num_reqs >= 0,
        num_reqs + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64) // num_q_blocks,
    )
    eff_table_width = tl.where(table_width >= 0, table_width, 0x7FFFFFFF)
    eff_num_blocks = tl.where(num_blocks >= 0, num_blocks, 0x7FFFFFFF)
    req_valid = (batch >= 0) & (batch < eff_num_reqs)
    tl.device_assert(req_valid, "gemma4_swa_paged_fused: request index out of bounds")
    safe_batch = tl.where(req_valid, batch, 0)
    q_start = tl.load(QSTART + safe_batch, mask=req_valid, other=0)
    q_end = tl.load(QSTART + safe_batch + 1, mask=req_valid, other=0)
    q_len = q_end - q_start
    kv_len = tl.load(SEQLENS + safe_batch, mask=req_valid, other=0)
    query_start = kv_len - q_len
    row = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, 256).to(tl.int64)
    key_offsets = tl.arange(0, 32)
    q_pos = q_block * BLOCK_Q + row // 2
    q_abs = query_start + q_pos
    q_head = kv_head * 2 + row % 2
    q_mask = req_valid & (q_pos < q_len) & (q_pos < max_query_len)
    q_token = q_start + q_pos
    q = tl.load(Q + q_head[:, None].to(tl.int64) * stride_qh
                + q_token[:, None].to(tl.int64) * stride_qq + dims[None, :] * stride_qd,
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
            logical_page = kv_pos // 16
            pos_in_region = req_valid & (kv_pos >= 0) & (kv_pos < region_end)
            page_in_table = (logical_page >= 0) & (logical_page < eff_table_width)
            tl.device_assert(
                page_in_table,
                "gemma4_swa_paged_fused: logical page index out of bounds",
                mask=pos_in_region,
            )
            table_mask = pos_in_region & page_in_table
            safe_logical_page = tl.where(table_mask, logical_page, 0).to(tl.int64)
            raw_physical_page = tl.load(
                TABLE + safe_batch * stride_tb + safe_logical_page * stride_tn,
                table_mask,
                other=-1,
            )
            phys_in_bounds = (raw_physical_page >= 0) & (raw_physical_page < eff_num_blocks)
            tl.device_assert(
                phys_in_bounds,
                "gemma4_swa_paged_fused: physical page index out of bounds",
                mask=table_mask,
            )
            kv_mask = table_mask & phys_in_bounds
            physical_page = tl.where(kv_mask, raw_physical_page, 0)
            page_offset = tl.where(kv_mask, kv_pos % 16, 0)
            k = tl.load(K + physical_page[None, :].to(tl.int64) * stride_kb + kv_head * stride_kh
                        + page_offset[None, :].to(tl.int64) * stride_kk + dims[:, None] * stride_kd,
                        kv_mask[None, :], other=0.0)
            v = tl.load(V + physical_page[:, None].to(tl.int64) * stride_vb + kv_head * stride_vh
                        + page_offset[:, None].to(tl.int64) * stride_vk + dims[None, :] * stride_vd,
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

    output_ptr = O + q_head[:, None].to(tl.int64) * stride_oh
    output_ptr += q_token[:, None].to(tl.int64) * stride_oq + dims[None, :] * stride_od
    tl.store(output_ptr, merged_acc / merged_l[:, None], q_mask[:, None])
    lse_ptr = LSE + q_head.to(tl.int64) * stride_lh + q_token.to(tl.int64) * stride_lq
    # The standalone row reducer rounds this multiply before adding log(l).
    # Fusion otherwise lets SM100 contract it into fma.f32x2, changing FP32 LSE.
    scaled_m = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3F317218;", constraints="=f,f",
        args=[merged_m], dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(lse_ptr, scaled_m + tl.log(merged_l), q_mask)


def gemma4_swa_paged_fused_forward(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    scale: float = 1.0,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    num_blocks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Gemma4SwaWorkspace | None]:
    """Standalone page16 causal candidate; single-token decode delegates to triton.py.

    Scheduler-owned device starts/lengths/table remain authoritative. As in the
    inherited paged ABI, dynamic metadata contents must be valid before launch;
    this wrapper performs shape/stride/type checks without device-to-host reads.
    """
    output_supplied = output is not None
    lse_supplied = lse is not None
    num_requests, output, lse = _validate_paged_swa_inputs(
        query, key_cache, value_cache, query_start_loc=query_start_loc, seq_lens=seq_lens,
        block_table=block_table, max_query_len=max_query_len, max_seq_len=max_seq_len,
        scale=scale, output=output, lse=lse,
    )
    if query_start_loc.ndim != 1 or query_start_loc.stride(0) != 1 or seq_lens.stride(0) != 1:
        raise ValueError("SWA request starts/lengths must be contiguous vectors")
    if output_supplied or lse_supplied:
        if output.requires_grad or lse.requires_grad:
            raise ValueError("SWA forward buffers must not require gradients")
        if any(torch._C._overlaps(dst, source) for dst in (output, lse)
               for source in (query, key_cache, value_cache)) or torch._C._overlaps(output, lse):
            raise ValueError("SWA output buffers must not alias inputs or one another")
        if any(torch._debug_has_internal_overlap(dst) == 1 for dst in (output, lse)):
            raise ValueError("SWA output buffers must not have overlapping elements")
    if max_query_len == 1:
        result = gemma4_swa_paged_forward(
            query, key_cache, value_cache,
            query_start_loc=query_start_loc, seq_lens=seq_lens, block_table=block_table,
            max_query_len=max_query_len, max_seq_len=max_seq_len, scale=scale,
            output=output, lse=lse,
        )
        _route_stats["fallback_decode"] = _route_stats.get("fallback_decode", 0) + 1
        return result

    if _swa_fa4.can_use_fa4_paged(
        query,
        key_cache,
        value_cache,
        max_query_len,
        scale,
        output=output,
        lse=lse,
    ):
        with torch.cuda.device(query.device):
            _swa_fa4.gemma4_swa_fa4_paged_forward(
                query,
                key_cache,
                value_cache,
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                block_table=block_table,
                max_query_len=max_query_len,
                output=output,
                lse=lse,
            )
    else:
        slots = gemma4_swa_num_region_slots(max_query_len=max_query_len, max_seq_len=max_seq_len)
        resolved_num_blocks = int(key_cache.shape[0]) if num_blocks is None else int(num_blocks)
        with torch.cuda.device(query.device):
            _gemma4_swa_paged_fused_canonical[(num_requests * triton.cdiv(max_query_len, 16), 8)](
                query, key_cache, value_cache, query_start_loc, seq_lens, block_table, output, lse,
                *query.stride(), *key_cache.stride(), *value_cache.stride(), *block_table.stride(),
                *output.stride(), *lse.stride(), max_query_len, NUM_REGION_SLOTS=slots,
                num_reqs=num_requests, table_width=int(block_table.shape[1]),
                num_blocks=resolved_num_blocks,
                num_warps=4, num_stages=3,
            )
    _route_stats["causal_paged_fused_r128"] = _route_stats.get("causal_paged_fused_r128", 0) + 1
    return output, lse, None


def get_gemma4_swa_paged_fused_stats(*, reset=False):
    result = dict(_route_stats)
    if reset:
        _route_stats.clear()
    return result
