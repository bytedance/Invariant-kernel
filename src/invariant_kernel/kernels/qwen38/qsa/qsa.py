# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-05.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at LICENSES/Apache-2.0.txt.
#
# This modified file is released under the same license.
# Source: https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/models/qwen4_exp/nvidia/ops/qsa.py

"""Single-GPU P/D-invariant QSA arithmetic for Qwen3.8 TP4-local shapes.

Scoring and integer top-k selection stay on the pinned native vLLM
implementation. Native top-k chooses the set; its integer atomic scatter does
not promise an output order. This module fuses native block expansion with an
integer-only ordering of that already-selected set, then uses the native
producer arithmetic and one fixed sequential eight-region merge program for
every active-row count. It never reads scores or changes the selected set.

Small-M execution physically materializes the eight partials. Row-parallel
large-M prefill folds the same partials locally with two FP32 accumulator
states and no partial workspace. The arithmetic route is intentionally
independent of decode/prefill M; only its physical realization changes.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS


QWEN38_QSA_COMPRESS_RATIO = 4
QWEN38_QSA_BLOCK_TOPK = 512
QWEN38_QSA_TOKEN_TOPK = 2048
QWEN38_QSA_OUTPUT_WIDTH = 2051
QWEN38_QSA_ATTENTION_BLOCK_N = 64
QWEN38_QSA_ATTENTION_NUM_SPLITS = 8
QWEN38_QSA_ATTENTION_PARTIAL_WARPS = 2
QWEN38_QSA_ATTENTION_ROW_CHUNK = 1024
QWEN38_QSA_ATTENTION_FAKE_SPLIT_MIN_ROWS = 513
_NATIVE_PARTIAL_KERNEL = None
_NATIVE_MERGE_KERNEL = None


class Qwen38QsaFixedRoute(NamedTuple):
    block_n: int
    num_splits: int
    partial_warps: int
    row_chunk: int


def qwen38_qsa_fixed_route() -> Qwen38QsaFixedRoute:
    """Return the cross-M arithmetic route used by sparse QSA attention."""

    return Qwen38QsaFixedRoute(
        block_n=QWEN38_QSA_ATTENTION_BLOCK_N,
        num_splits=QWEN38_QSA_ATTENTION_NUM_SPLITS,
        partial_warps=QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
        row_chunk=QWEN38_QSA_ATTENTION_ROW_CHUNK,
    )


@triton.jit
def _qwen38_qsa_ordered_expand_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_output_row,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
) -> None:
    """Expand the native selected set in canonical logical-block order."""

    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, BLOCK_TOPK)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    input_blocks = tl.load(
        block_indices_ptr + row * stride_blocks_row + ranks,
    )
    # This predicate is uniform within a row/CTA. Short-history rows consume
    # the original native order; sorting them used to produce a discarded value.
    if complete_blocks == BLOCK_TOPK:
        blocks = tl.sort(input_blocks, descending=False)
    else:
        blocks = input_blocks

    valid_request = (request >= 0) & (request < num_requests)
    for offset in range(COMPRESS_RATIO):
        output_columns = ranks * COMPRESS_RATIO + offset
        tokens = blocks * COMPRESS_RATIO + offset
        live = (
            (row < rows)
            & valid_request
            & (ranks < complete_blocks)
            & (tokens >= 0)
            & (tokens < sequence_length)
        )
        tl.store(
            output_ptr + row * stride_output_row + output_columns,
            tokens,
            mask=live,
        )

    tail = tl.arange(0, 4)
    tail_columns = expanded_count + tail
    tail_tokens = tail_start + tail
    bounded_tail_count = tl.minimum(
        tl.minimum(tail_count, COMPRESS_RATIO - 1),
        tl.maximum(sequence_length - tail_start, 0),
    )
    tail_live = (
        (row < rows)
        & valid_request
        & (tail < bounded_tail_count)
        & (tail_columns < OUTPUT_WIDTH)
    )
    tl.store(
        output_ptr + row * stride_output_row + tail_columns,
        tl.where(tail_live, tail_tokens, -1),
        mask=(row < rows)
        & (tail < OUTPUT_WIDTH - TOKEN_TOPK)
        & (tail_columns < OUTPUT_WIDTH),
    )

    valid_count = tl.where(
        valid_request,
        expanded_count + bounded_tail_count,
        0,
    )
    if valid_count < OUTPUT_WIDTH:
        fill_offsets = tl.arange(0, 256)
        start_col = (valid_count // 256) * 256
        for col_base in range(start_col, OUTPUT_WIDTH, 256):
            columns = col_base + fill_offsets
            tl.store(
                output_ptr + row * stride_output_row + columns,
                -1,
                mask=(row < rows) & (columns >= valid_count) & (columns < OUTPUT_WIDTH),
            )


def qwen38_qsa_ordered_expand_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand the untouched-native selected block set for attention.

    For full top-k rows, block IDs are integer-sorted before expansion. For
    shorter rows the native trivial increasing-index route is preserved.
    """

    if compress_ratio != QWEN38_QSA_COMPRESS_RATIO:
        raise ValueError(
            f"Qwen3.8 QSA requires compress_ratio={QWEN38_QSA_COMPRESS_RATIO}"
        )
    if token_topk != QWEN38_QSA_TOKEN_TOPK:
        raise ValueError(f"Qwen3.8 QSA requires token_topk={QWEN38_QSA_TOKEN_TOPK}")
    rows = block_indices.shape[0]
    if block_indices.shape != (rows, QWEN38_QSA_BLOCK_TOPK):
        raise ValueError("Qwen3.8 QSA block indices have an invalid shape")
    if block_indices.dtype != torch.int32 or block_indices.stride(1) != 1:
        raise ValueError("Qwen3.8 QSA block indices must be contiguous int32 rows")
    if query_positions.shape != (rows,) or token_to_req.shape != (rows,):
        raise ValueError("Qwen3.8 QSA row metadata has an invalid shape")
    if query_positions.dtype != torch.int64 or token_to_req.dtype != torch.int32:
        raise ValueError("Qwen3.8 QSA row metadata has an invalid dtype")
    if sequence_lengths.ndim != 1 or sequence_lengths.dtype != torch.int32:
        raise ValueError("Qwen3.8 QSA sequence lengths must be one-dimensional int32")
    if any(
        tensor.device != block_indices.device
        for tensor in (query_positions, sequence_lengths, token_to_req)
    ):
        raise ValueError("Qwen3.8 QSA selection tensors must share one device")
    expected = (rows, QWEN38_QSA_OUTPUT_WIDTH)
    if out is None:
        out = torch.empty(expected, dtype=torch.int32, device=block_indices.device)
    elif (
        out.shape != expected
        or out.dtype != torch.int32
        or out.device != block_indices.device
        or out.stride(1) != 1
    ):
        raise ValueError("Qwen3.8 QSA expanded route output is invalid")
    if not rows:
        return out

    if block_indices.is_cuda:
        _qwen38_qsa_ordered_expand_kernel[(rows,)](
            block_indices,
            query_positions,
            sequence_lengths,
            token_to_req,
            out,
            block_indices.stride(0),
            out.stride(0),
            rows,
            sequence_lengths.shape[0],
            BLOCK_TOPK=QWEN38_QSA_BLOCK_TOPK,
            COMPRESS_RATIO=QWEN38_QSA_COMPRESS_RATIO,
            TOKEN_TOPK=QWEN38_QSA_TOKEN_TOPK,
            OUTPUT_WIDTH=QWEN38_QSA_OUTPUT_WIDTH,
            num_warps=4,
            num_stages=1,
        )
        return out

    out.fill_(-1)
    offsets = torch.arange(QWEN38_QSA_COMPRESS_RATIO, dtype=torch.int32)
    for row in range(rows):
        request = int(token_to_req[row].item())
        if request < 0 or request >= sequence_lengths.shape[0]:
            continue
        query_position = int(query_positions[row].item())
        sequence_length = int(sequence_lengths[request].item())
        complete_blocks = min(
            (query_position + 1) // QWEN38_QSA_COMPRESS_RATIO,
            sequence_length // QWEN38_QSA_COMPRESS_RATIO,
            QWEN38_QSA_BLOCK_TOPK,
        )
        blocks = block_indices[row]
        if complete_blocks == QWEN38_QSA_BLOCK_TOPK:
            blocks = torch.sort(blocks).values
        expanded = (
            blocks[:complete_blocks, None] * QWEN38_QSA_COMPRESS_RATIO
            + offsets[None, :]
        ).reshape(-1)
        out[row, : expanded.numel()].copy_(expanded)
        tail_start = (
            (query_position + 1) // QWEN38_QSA_COMPRESS_RATIO
        ) * QWEN38_QSA_COMPRESS_RATIO
        tail_count = min(
            query_position + 1 - tail_start,
            QWEN38_QSA_COMPRESS_RATIO - 1,
            QWEN38_QSA_OUTPUT_WIDTH - expanded.numel(),
        )
        if tail_count > 0:
            tail = torch.arange(tail_start, tail_start + tail_count, dtype=torch.int32)
            tail = tail[tail < sequence_length]
            out[row, expanded.numel() : expanded.numel() + tail.numel()].copy_(tail)
    return out


@triton.jit(do_not_specialize=["num_rows"])
def _qwen38_qsa_sequential_merge_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr = 0,
) -> None:
    """Merge normalized partials with the local-fold recurrence."""

    row = tl.program_id(0).to(tl.int64)
    num_rows_64 = num_rows + tl.zeros((), dtype=tl.int64)
    kv_head = tl.program_id(1)
    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    group_stride: tl.constexpr = GROUP_SIZE if GROUP_SIZE > 0 else BLOCK_M
    first_head = kv_head * group_stride
    head_mask = (head_offsets < group_stride) & (first_head + head_offsets < NUM_QUERY_HEADS)

    total_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total_normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for split_id in range(0, NUM_SPLITS):
        split64 = tl.full((), split_id, tl.int64)
        partial_lse = tl.load(
            partial_lse_ptr
            + (split64 * num_rows_64 + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            mask=head_mask,
            other=-float("inf"),
        )
        partial_output = tl.load(
            partial_output_ptr
            + (
                (split64 * num_rows_64 + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            mask=head_mask[:, None],
            other=0.0,
        )
        next_total_max = tl.maximum(total_max, partial_lse)
        finite_total = next_total_max > -float("inf")
        safe_total_max = tl.where(finite_total, next_total_max, 0.0)
        total_alpha = tl.where(
            total_max > -float("inf"),
            tl.math.exp2(total_max - safe_total_max),
            0.0,
        )
        partial_beta = tl.where(
            partial_lse > -float("inf"),
            tl.math.exp2(partial_lse - safe_total_max),
            0.0,
        )
        total_normalizer = (
            total_normalizer * total_alpha + partial_beta
        )
        total_accumulator = (
            total_accumulator * total_alpha[:, None]
            + partial_output * partial_beta[:, None]
        )
        total_max = tl.where(finite_total, next_total_max, -float("inf"))

    merged = tl.where(
        total_normalizer[:, None] > 0,
        total_accumulator / total_normalizer[:, None],
        0.0,
    )
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :],
        merged,
        mask=head_mask[:, None],
    )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qwen38_qsa_split_paged_partial_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_VALID_COUNT: tl.constexpr = False,
) -> None:
    """Compute one normalized split partial for small-M paged sparse attention."""

    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2).to(tl.int64)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if HAS_VALID_COUNT:
        valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
        valid_tiles = tl.cdiv(tl.minimum(tl.maximum(valid_count, 0), TOPK), BLOCK_N)
        split_tile_end = tl.minimum(split_tile_end, valid_tiles)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(query, keys) * softmax_scale_log2
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    partial_lse = tl.where(
        has_values,
        max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
        -float("inf"),
    )
    num_rows_64 = num_rows + tl.zeros((), dtype=tl.int64)
    partial_output_offset = (
        (
            (split_id * num_rows_64 + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets[:, None]
        )
        * HEAD_DIM
        + dim_offsets[None, :]
    )
    partial_lse_offset = (
        (split_id * num_rows_64 + row) * NUM_QUERY_HEADS
        + first_head
        + head_offsets
    )
    tl.store(
        partial_output_ptr + partial_output_offset,
        normalized_output,
        mask=head_offsets[:, None] < GROUP_SIZE,
    )
    tl.store(
        partial_lse_ptr + partial_lse_offset,
        partial_lse,
        mask=head_offsets < GROUP_SIZE,
    )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qwen38_qsa_fake_split_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    output_ptr,
    debug_partial_output_ptr,
    debug_partial_lse_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STORE_PARTIALS: tl.constexpr,
    USE_INT32_ADDR: tl.constexpr = False,
    HAS_VALID_COUNT: tl.constexpr = False,
) -> None:
    """Fold the fixed logical splits locally for row-parallel prefill.

    The inner split producer is kept source-identical to the pinned native
    producer.  One FP32 accumulator is reset for each logical split; a second
    FP32 accumulator folds the normalized partial and its LSE immediately, so
    no query-dependent partial workspace is materialized.  This is an
    byte-qualified large-M realization of the physical split8 program.
    """

    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    total_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total_normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    valid_tiles = NUM_TILES
    if HAS_VALID_COUNT:
        valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
        valid_tiles = tl.cdiv(tl.minimum(tl.maximum(valid_count, 0), TOPK), BLOCK_N)

    for split_id in range(0, NUM_SPLITS):
        max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
        if HAS_VALID_COUNT:
            split_tile_end = tl.minimum(split_tile_end, valid_tiles)

        for tile in range(split_tile_start, split_tile_end):
            columns = tile * BLOCK_N + column_offsets
            logical_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid = (
                (request >= 0)
                & (request < num_requests)
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0)
            if not USE_INT32_ADDR:
                safe_page = safe_page.to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(query, keys)
            scores *= softmax_scale_log2
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

        has_values = normalizer > 0
        normalized_output = tl.where(
            has_values[:, None],
            accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
            0.0,
        )
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        if STORE_PARTIALS:
            split64 = tl.full((), split_id, tl.int64)
            num_rows_64 = num_rows + tl.zeros((), dtype=tl.int64)
            partial_output_offset = (
                (
                    (split64 * num_rows_64 + row) * NUM_QUERY_HEADS
                    + first_head
                    + head_offsets[:, None]
                )
                * HEAD_DIM
                + dim_offsets[None, :]
            )
            partial_lse_offset = (
                (split64 * num_rows_64 + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets
            )
            tl.store(
                debug_partial_output_ptr + partial_output_offset,
                normalized_output,
                mask=head_offsets[:, None] < GROUP_SIZE,
            )
            tl.store(
                debug_partial_lse_ptr + partial_lse_offset,
                partial_lse,
                mask=head_offsets < GROUP_SIZE,
            )

        next_total_max = tl.maximum(total_max, partial_lse)
        finite_total = next_total_max > -float("inf")
        safe_total_max = tl.where(finite_total, next_total_max, 0.0)
        total_alpha = tl.where(
            total_max > -float("inf"),
            tl.math.exp2(total_max - safe_total_max),
            0.0,
        )
        partial_beta = tl.where(
            partial_lse > -float("inf"),
            tl.math.exp2(partial_lse - safe_total_max),
            0.0,
        )
        total_normalizer = (
            total_normalizer * total_alpha + partial_beta
        )
        total_accumulator = (
            total_accumulator * total_alpha[:, None]
            + normalized_output * partial_beta[:, None]
        )
        total_max = tl.where(finite_total, next_total_max, -float("inf"))

    merged = tl.where(
        total_normalizer[:, None] > 0,
        total_accumulator / total_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :],
        merged,
        mask=output_mask,
    )


def _qwen38_qsa_fake_split_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    *,
    num_warps: int = QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
    _debug_partials: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Launch the byte-qualified large-M local-fold realization."""

    num_tiles = triton.cdiv(
        QWEN38_QSA_OUTPUT_WIDTH, QWEN38_QSA_ATTENTION_BLOCK_N
    )
    if _debug_partials is None:
        debug_partial_output = out
        debug_partial_lse = out
        store_partials = False
    else:
        debug_partial_output, debug_partial_lse = _debug_partials
        expected_output = (
            QWEN38_QSA_ATTENTION_NUM_SPLITS,
            q.shape[0],
            q.shape[1],
            q.shape[2],
        )
        expected_lse = (
            QWEN38_QSA_ATTENTION_NUM_SPLITS,
            q.shape[0],
            q.shape[1],
        )
        if (
            debug_partial_output.shape != expected_output
            or debug_partial_output.dtype != torch.float32
            or debug_partial_output.device != q.device
        ):
            raise ValueError("fake-split debug partial output is invalid")
        if (
            debug_partial_lse.shape != expected_lse
            or debug_partial_lse.dtype != torch.float32
            or debug_partial_lse.device != q.device
        ):
            raise ValueError("fake-split debug partial LSE is invalid")
        store_partials = True
    max_kv_offset = max(
        k_cache.shape[0] * k_cache.stride(0)
        + k_cache.shape[1] * k_cache.stride(1)
        + k_cache.shape[2] * k_cache.stride(2),
        v_cache.shape[0] * v_cache.stride(0)
        + v_cache.shape[1] * v_cache.stride(1)
        + v_cache.shape[2] * v_cache.stride(2),
    )
    use_int32_addr = max_kv_offset < (1 << 31)
    has_valid_count = logical_indices.shape[1] == QWEN38_QSA_OUTPUT_WIDTH + 1
    hq = q.shape[1]
    hkv = k_cache.shape[2]
    group_size = hq // hkv
    block_m = max(8, triton.next_power_of_2(group_size))
    _qwen38_qsa_fake_split_prefill_kernel[(q.shape[0], hkv)](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        debug_partial_output,
        debug_partial_lse,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=QWEN38_QSA_OUTPUT_WIDTH,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=256,
        NUM_QUERY_HEADS=hq,
        NUM_SPLITS=QWEN38_QSA_ATTENTION_NUM_SPLITS,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=QWEN38_QSA_ATTENTION_BLOCK_N,
        STORE_PARTIALS=store_partials,
        USE_INT32_ADDR=use_int32_addr,
        HAS_VALID_COUNT=has_valid_count,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


def qwen38_qsa_fixed_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    output_gate: torch.Tensor | None = None,
    _route: Qwen38QsaFixedRoute | None = None,
    _sequential_merge: bool = True,
) -> torch.Tensor:
    """Run one sparse-attention arithmetic DAG for every active-row count.

    Every target row forms the same eight ordered normalized FP32 partials with
    ``BLOCK_N=64`` and folds them with the same increasing-slot recurrence.
    Small-M physically materializes the partials before the reducer. Large-M
    keeps a current partial and running total inside one Triton program. The
    crossover changes only physical realization, not the row-local FP program.
    """

    if not q.is_cuda:
        raise RuntimeError("paged QSA sparse attention requires CUDA and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0] or logical_indices.shape[1] not in (
        QWEN38_QSA_OUTPUT_WIDTH,
        QWEN38_QSA_OUTPUT_WIDTH + 1,
    ):
        raise ValueError(
            "invariant Qwen3.8 QSA requires the fixed 2051-column (or packed 2052-column) route"
        )
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    hq, q_hd = q.shape[1], q.shape[2]
    hkv, kv_hd = k_cache.shape[2], k_cache.shape[3]
    if q_hd != 256 or kv_hd != 256 or (hq, hkv) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
        raise ValueError(
            "invariant Qwen3.8 QSA requires a supported (Q, KV, head_dim=256) shape: "
            "(6, 1), (8, 1), (16, 2), or (24, 2)"
        )
    group_size = hq // hkv
    block_m = max(8, triton.next_power_of_2(group_size))
    if q.dtype != torch.bfloat16 or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError("invariant Qwen3.8 QSA requires BF16 Q/K/V")
    if logical_indices.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise ValueError("QSA indices and block table must be int32")
    if token_to_req.dtype != torch.int32:
        raise ValueError("QSA token-to-request mapping must be int32")
    if not all(
        tensor.device == q.device
        for tensor in (k_cache, v_cache, logical_indices, block_table, token_to_req)
    ):
        raise ValueError("QSA sparse-attention tensors must share one device")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("QSA Q/K/V innermost dimensions must be contiguous")
    if logical_indices.stride(1) != 1 or block_table.stride(1) != 1:
        raise ValueError("QSA index rows and block-table rows must be contiguous")
    if token_to_req.stride(0) != 1:
        raise ValueError("QSA token-to-request mapping must be contiguous")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("QSA sparse output must match its query")
    if out.stride(2) != 1:
        raise ValueError("QSA sparse output innermost dimension must be contiguous")
    rows = q.shape[0]
    if not rows:
        return out

    gate_3d: torch.Tensor | None = None
    if output_gate is not None:
        if output_gate.dtype != q.dtype or output_gate.device != q.device or output_gate.numel() != q.numel():
            raise ValueError("QSA output_gate must match query dtype, device, and element count")
        gate_c = output_gate if output_gate.is_contiguous() else output_gate.contiguous()
        gate_3d = gate_c.view_as(q)

    def _apply_gate_if_needed(result: torch.Tensor) -> torch.Tensor:
        if gate_3d is not None:
            from .cute_fwd import qwen38_qsa_apply_sigmoid_gate

            if result.is_contiguous():
                qwen38_qsa_apply_sigmoid_gate(result, gate_3d, out=result)
            else:
                result.copy_(qwen38_qsa_apply_sigmoid_gate(result.contiguous(), gate_3d))
        return result

    from ...common.arch import is_sm100

    if (
        _route is None
        and _sequential_merge
        and is_sm100(q.device)
    ):
        from .cute_fwd import try_qwen38_qsa_cute_paged_forward

        if try_qwen38_qsa_cute_paged_forward(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out,
            gate=gate_3d,
        ):
            return out

    if (
        _route is None
        and _sequential_merge
        and rows >= QWEN38_QSA_ATTENTION_FAKE_SPLIT_MIN_ROWS
    ):
        return _apply_gate_if_needed(
            _qwen38_qsa_fake_split_sparse_paged_attention(
                q,
                k_cache,
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                out,
            )
        )

    global _NATIVE_PARTIAL_KERNEL, _NATIVE_MERGE_KERNEL
    if _NATIVE_PARTIAL_KERNEL is None or _NATIVE_MERGE_KERNEL is None:
        try:
            from vllm.models.qwen4_exp.nvidia.ops import qsa as native_qsa
        except ModuleNotFoundError:
            _NATIVE_PARTIAL_KERNEL = _qwen38_qsa_split_paged_partial_kernel
            _NATIVE_MERGE_KERNEL = _qwen38_qsa_sequential_merge_kernel
        else:
            _NATIVE_PARTIAL_KERNEL = native_qsa._qsa_sparse_paged_gqa_splitk_kernel
            _NATIVE_MERGE_KERNEL = native_qsa._qsa_merge_splitk_kernel
    partial_kernel = _NATIVE_PARTIAL_KERNEL
    merge_kernel = _NATIVE_MERGE_KERNEL
    if _route is None:
        block_n = QWEN38_QSA_ATTENTION_BLOCK_N
        num_splits = QWEN38_QSA_ATTENTION_NUM_SPLITS
        partial_warps = QWEN38_QSA_ATTENTION_PARTIAL_WARPS
        row_chunk = QWEN38_QSA_ATTENTION_ROW_CHUNK
    else:
        block_n = _route.block_n
        num_splits = _route.num_splits
        partial_warps = _route.partial_warps
        row_chunk = _route.row_chunk
    num_tiles = triton.cdiv(QWEN38_QSA_OUTPUT_WIDTH, block_n)
    if num_tiles < num_splits:
        raise RuntimeError("Qwen3.8 QSA fixed attention route would create empty splits")

    workspace_rows = min(rows, row_chunk)
    partial_output = torch.empty(
        (num_splits, workspace_rows, q.shape[1], q.shape[2]),
        dtype=torch.float32,
        device=q.device,
    )
    partial_lse = torch.empty(
        (num_splits, workspace_rows, q.shape[1]),
        dtype=torch.float32,
        device=q.device,
    )

    has_valid_count = logical_indices.shape[1] == QWEN38_QSA_OUTPUT_WIDTH + 1
    partial_extra = (
        {"HAS_VALID_COUNT": has_valid_count}
        if partial_kernel is _qwen38_qsa_split_paged_partial_kernel
        else {}
    )
    single_chunk = rows <= row_chunk
    for row_start in range(0, rows, row_chunk):
        row_end = min(row_start + row_chunk, rows)
        chunk_rows = row_end - row_start
        if single_chunk:
            q_chunk = q
            indices_chunk = logical_indices
            request_chunk = token_to_req
            out_chunk = out
        else:
            q_chunk = q[row_start:row_end]
            indices_chunk = logical_indices[row_start:row_end]
            request_chunk = token_to_req[row_start:row_end]
            out_chunk = out[row_start:row_end]
        partial_grid = (chunk_rows, k_cache.shape[2], num_splits)
        partial_kernel[partial_grid](
            q_chunk,
            k_cache,
            v_cache,
            indices_chunk,
            block_table,
            request_chunk,
            partial_output,
            partial_lse,
            out_chunk,
            q_chunk.stride(0),
            q_chunk.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            indices_chunk.stride(0),
            block_table.stride(0),
            out_chunk.stride(0),
            out_chunk.stride(1),
            chunk_rows,
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=QWEN38_QSA_OUTPUT_WIDTH,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=hq,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=partial_warps,
            num_stages=2,
            **partial_extra,
        )
        if _sequential_merge:
            _qwen38_qsa_sequential_merge_kernel[(chunk_rows, hkv)](
                partial_output,
                partial_lse,
                out_chunk,
                out_chunk.stride(0),
                out_chunk.stride(1),
                chunk_rows,
                HEAD_DIM=256,
                NUM_QUERY_HEADS=hq,
                NUM_SPLITS=num_splits,
                BLOCK_M=block_m,
                GROUP_SIZE=group_size,
                num_warps=partial_warps,
                num_stages=1,
            )
        else:
            merge_kernel[(chunk_rows, hq)](
                partial_output,
                partial_lse,
                out_chunk,
                out_chunk.stride(0),
                out_chunk.stride(1),
                chunk_rows,
                HEAD_DIM=256,
                NUM_QUERY_HEADS=hq,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
            )
    return _apply_gate_if_needed(out)


__all__ = [
    "QWEN38_QSA_ATTENTION_BLOCK_N",
    "QWEN38_QSA_ATTENTION_NUM_SPLITS",
    "QWEN38_QSA_ATTENTION_PARTIAL_WARPS",
    "QWEN38_QSA_ATTENTION_ROW_CHUNK",
    "QWEN38_QSA_BLOCK_TOPK",
    "QWEN38_QSA_OUTPUT_WIDTH",
    "QWEN38_QSA_TOKEN_TOPK",
    "qwen38_qsa_fixed_route",
    "qwen38_qsa_fixed_sparse_paged_attention",
    "qwen38_qsa_ordered_expand_block_indices",
]
