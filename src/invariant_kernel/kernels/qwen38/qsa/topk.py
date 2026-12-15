# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Resolve native QSA top-k cutoff ties by increasing logical block index.

The native CUDA selectors can admit different equal-score blocks through
atomic insertion. Sorting their selected IDs cannot repair that membership
difference. Keep the native selector and all strictly greater scores; repair
only rows with more cutoff-equal candidates than remaining selected slots.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["columns"])
def _resolve_cutoff_ties(
    logits,
    visible,
    blocks,
    stride_logits,
    stride_blocks,
    columns,
    TOPK: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    count = tl.load(visible + row)
    if count > TOPK:
        limit = tl.minimum(count, columns)
        slots = tl.arange(0, TOPK)
        ids = tl.load(blocks + row * stride_blocks + slots)
        valid_ids = (ids >= 0) & (ids < columns)
        safe_ids = tl.where(valid_ids, ids, 0)
        selected_scores = tl.load(
            logits + row * stride_logits + safe_ids,
            mask=valid_ids,
            other=float("inf"),
        )
        cutoff = tl.min(selected_scores, 0)
        greater = selected_scores > cutoff
        greater_count = tl.sum(greater.to(tl.int32), 0)
        needed = TOPK - greater_count

        offs = tl.arange(0, BLOCK_CHUNK)
        tie_total = 0
        for base in range(0, limit, BLOCK_CHUNK):
            cols = base + offs
            valid = cols < limit
            scores = tl.load(
                logits + row * stride_logits + cols,
                mask=valid,
                other=-float("inf"),
            )
            tie_total += tl.sum((valid & (scores == cutoff)).to(tl.int32), 0)

        if tie_total > needed:
            # All original IDs/scores are loaded before writing the in-place
            # result. Greater entries and cutoff entries have disjoint slots.
            destinations = tl.cumsum(greater.to(tl.int32), 0) - 1
            tl.store(blocks + row * stride_blocks + destinations, ids, greater)
            tie_prefix = 0
            for base in range(0, limit, BLOCK_CHUNK):
                if tie_prefix < needed:
                    cols = base + offs
                    valid = cols < limit
                    scores = tl.load(
                        logits + row * stride_logits + cols,
                        mask=valid,
                        other=-float("inf"),
                    )
                    tied = valid & (scores == cutoff)
                    tie_ranks = tie_prefix + tl.cumsum(tied.to(tl.int32), 0)
                    tl.store(
                        blocks + row * stride_blocks + greater_count + tie_ranks - 1,
                        cols,
                        mask=tied & (tie_ranks <= needed),
                    )
                    tie_prefix += tl.sum(tied.to(tl.int32), 0)


def qwen38_qsa_resolve_cutoff_ties(logits, visible_blocks, block_indices):
    """Repair native selected membership in place, before ordered expansion.

    Inputs are the actual FP32 score matrix and its native top-k outputs.
    Rows with no ambiguous cutoff and rows with <=512 visible blocks remain
    untouched. Score arithmetic and strict score comparisons are unchanged.
    """
    if logits.ndim != 2 or logits.dtype != torch.float32 or logits.stride(1) != 1:
        raise ValueError("QSA cutoff repair requires contiguous-column FP32 scores")
    rows, columns = logits.shape
    if visible_blocks.shape != (rows,) or visible_blocks.dtype != torch.int32:
        raise ValueError("QSA cutoff repair requires row-sized int32 visibility")
    if (block_indices.shape != (rows, 512) or block_indices.dtype != torch.int32
            or block_indices.stride(1) != 1):
        raise ValueError("QSA cutoff repair requires native int32 top-512 blocks")
    if not logits.is_cuda or visible_blocks.device != logits.device or block_indices.device != logits.device:
        raise ValueError("QSA cutoff repair tensors must share a CUDA device")
    if rows and columns > 512:
        _resolve_cutoff_ties[(rows,)](
            logits,
            visible_blocks,
            block_indices,
            logits.stride(0),
            block_indices.stride(0),
            columns,
            TOPK=512,
            BLOCK_CHUNK=2048,
            num_warps=4,
        )
    return block_indices


@triton.jit(do_not_specialize=["rows"])
def _qwen38_qsa_v32_ordered_expand_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_col,
    stride_output_row,
    stride_output_col,
    rows,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
) -> None:
    """Sort full top-k block IDs, expand to tokens, and write trailing valid count."""

    row = tl.program_id(0).to(tl.int64)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    s_blk_r = stride_blocks_row + tl.zeros((), dtype=tl.int64)
    s_out_r = stride_output_row + tl.zeros((), dtype=tl.int64)
    ranks = tl.arange(0, BLOCK_TOPK).to(tl.int64)
    query_position = tl.load(query_positions_ptr + row).to(tl.int32)
    visible = tl.load(visible_blocks_ptr + row).to(tl.int32)
    valid_pos = query_position >= 0
    complete_blocks = tl.where(
        valid_pos,
        tl.minimum(tl.maximum(visible, 0), BLOCK_TOPK),
        0,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    raw_tail = tl.where(valid_pos, (query_position + 1) - tail_start, 0)
    tail_count = tl.minimum(tl.maximum(raw_tail, 0), COMPRESS_RATIO - 1)

    input_blocks = tl.load(
        block_indices_ptr
        + row * s_blk_r
        + ranks * stride_blocks_col,
    )
    if complete_blocks == BLOCK_TOPK:
        blocks = tl.sort(input_blocks, descending=False)
    else:
        blocks = input_blocks

    # Single coalesced 2048-int32 store (expanded tokens + in-range tail + -1 padding).
    expanded = tl.reshape(
        blocks[:, None] * COMPRESS_RATIO + tl.arange(0, COMPRESS_RATIO)[None, :],
        (BLOCK_TOPK * COMPRESS_RATIO,),
    )
    cols = tl.arange(0, BLOCK_TOPK * COMPRESS_RATIO)
    is_expanded = cols < expanded_count
    tail_off = cols - expanded_count
    is_tail = valid_pos & (cols >= expanded_count) & (tail_off < tail_count)
    tokens = tl.where(is_expanded, expanded, tail_start + tail_off)
    live = (is_expanded | is_tail) & (tokens >= 0)
    tl.store(
        output_ptr + row * s_out_r + cols.to(tl.int64) * stride_output_col,
        tl.where(live, tokens, -1),
        mask=row < rows_i64,
    )

    # Single 4-int32 store covering the 3 overflow tail columns [2048..2050] and trailing count [2051].
    valid_count = tl.where(valid_pos, expanded_count + tail_count, 0)
    tail4 = tl.arange(0, 4)
    tail_tokens = tail_start + tail4
    tail_live = (
        valid_pos
        & (expanded_count == BLOCK_TOPK * COMPRESS_RATIO)
        & (tail4 < tail_count)
        & (tail_tokens >= 0)
    )
    trail_vals = tl.where(
        tail4 == 3,
        valid_count,
        tl.where(tail_live, tail_tokens, -1),
    )
    tl.store(
        output_ptr
        + row * s_out_r
        + (BLOCK_TOPK * COMPRESS_RATIO + tail4.to(tl.int64)) * stride_output_col,
        trail_vals,
        mask=row < rows_i64,
    )


def launch_qwen38_qsa_v32_ordered_expand(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_topk: int,
    compress_ratio: int,
    output_width: int,
) -> torch.Tensor:
    """Launch vLLM 0.32 ordered QSA block expansion kernel on CUDA."""
    rows = int(block_indices.shape[0])
    if rows == 0:
        return out
    with torch.cuda.device(block_indices.device):
        _qwen38_qsa_v32_ordered_expand_kernel[(rows,)](
            block_indices,
            query_positions,
            visible_blocks,
            out,
            block_indices.stride(0),
            block_indices.stride(1),
            out.stride(0),
            out.stride(1),
            rows,
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            OUTPUT_WIDTH=output_width,
            num_warps=4,
            num_stages=1,
        )
    return out
