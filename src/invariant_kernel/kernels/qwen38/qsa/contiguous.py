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

"""Contiguous-training realization of the Qwen3.8 vLLM QSA arithmetic.

This module is source-derived from the pinned vLLM Qwen4Exp NVIDIA QSA
implementation. The index preprocessor directly reuses the native fused
kernel with dense-row metadata. The attention realization changes physical loaders:

* indexer K groups live in a dense ``[batch, groups, 128]`` tensor;
* main K/V live in dense sequence storage and use a request-local row base;
* one full-head launch owns four independent six-Q-head groups, mapping groups
  0/1 to KV head 0 and groups 2/3 to KV head 1.

The score expression, BF16 round trips, BLOCK_N=64 online-softmax traversal,
eight normalized FP32 partials, increasing-slot merge recurrence, final
normalization and BF16 store are kept literal.  No page table, cache chunk,
state ring, or rollout cache lifecycle crosses this ABI.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS
from .qsa import (
    QWEN38_QSA_ATTENTION_BLOCK_N,
    QWEN38_QSA_ATTENTION_NUM_SPLITS,
    QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
    QWEN38_QSA_BLOCK_TOPK,
    QWEN38_QSA_COMPRESS_RATIO,
    QWEN38_QSA_OUTPUT_WIDTH,
    QWEN38_QSA_TOKEN_TOPK,
    qwen38_qsa_ordered_expand_block_indices,
)


QWEN38_QSA_INDEX_HEADS = 4
QWEN38_QSA_INDEX_HEAD_DIM = 128
QWEN38_QSA_INDEX_ROTARY_DIM = 64
QWEN38_QSA_QUERY_HEADS = 24
QWEN38_QSA_KV_HEADS = 2
QWEN38_QSA_HEAD_DIM = 256
QWEN38_QSA_ROTARY_DIM = 64
QWEN38_QSA_HEADS_PER_PROGRAM = 6
QWEN38_QSA_HEAD_GROUPS = 4
QWEN38_QSA_ATTN_GROUP_SIZE = 12
QWEN38_QSA_ATTN_HEAD_GROUPS = 2
QWEN38_QSA_CONTIGUOUS_SPLITK_MAX_ROWS = 128
_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024


@triton.jit
def _qwen38_qsa_contiguous_score_kernel(
    q_ptr,
    k_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_req,
    stride_k_group,
    stride_k_dim,
    stride_logits_row,
    num_columns,
    num_requests,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    MAX_N: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    num_rows=0,
    ROW_BLOCK: tl.constexpr = 1,
) -> None:
    """Pinned vLLM 0.32 QSA unscaled MQA score expression with a contiguous K loader."""

    dims = tl.arange(0, BLOCK_D).to(tl.int64)
    column_offsets = tl.arange(0, BLOCK_N).to(tl.int64)
    if ROW_BLOCK == 1:
        row = tl.program_id(0).to(tl.int64)
        heads = tl.arange(0, MAX_N).to(tl.int64)
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        query_position = tl.load(query_positions_ptr + row)
        sequence_length = tl.load(
            sequence_lengths_ptr + safe_request,
            mask=(request >= 0) & (request < num_requests),
            other=0,
        )
        visible = tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        )
        if tl.program_id(1) == 0:
            tl.store(visible_blocks_ptr + row, visible)
        tile_start = tl.program_id(1) * TILES_PER_PROG
        if tile_start * BLOCK_N >= visible:
            return
        tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(visible, BLOCK_N))
        tile_end = tl.minimum(tile_end, tl.cdiv(num_columns, BLOCK_N))

        query = tl.load(
            q_ptr
            + row * stride_q_row
            + heads[None, :] * stride_q_head
            + dims[:, None] * stride_q_dim,
            mask=(heads[None, :] < NUM_HEADS) & (dims[:, None] < HEAD_DIM),
            other=0.0,
        )
        req_k_ptr = k_ptr + safe_request.to(tl.int64) * stride_k_req
        for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
            columns = tile * BLOCK_N + column_offsets
            live = (request >= 0) & (request < num_requests) & (columns < visible)
            keys = tl.load(
                req_k_ptr
                + columns[:, None] * stride_k_group
                + dims[None, :] * stride_k_dim,
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(keys, query, out_dtype=tl.float32)
            scores = tl.where(
                heads[None, :] < NUM_HEADS,
                tl.maximum(scores, 0.0),
                0.0,
            )
            # Keep unscaled raw FP32 sum to match vLLM 0.32 qsa_indexer.py bit-for-bit;
            # dividing by sqrt(128) collapses ~17% of adjacent FP32 pairs into false cutoff ties.
            score = tl.sum(scores, axis=1)
            tl.store(
                logits_ptr + row * stride_logits_row + columns,
                tl.where(live, score, -float("inf")),
                mask=columns < num_columns,
            )
    else:
        row_base = tl.program_id(0).to(tl.int64) * ROW_BLOCK
        row_offs = row_base + tl.arange(0, ROW_BLOCK).to(tl.int64)
        row_mask = row_offs < num_rows
        safe_row_offs = tl.minimum(row_offs, num_rows - 1)

        reqs = tl.load(token_to_req_ptr + safe_row_offs, mask=row_mask, other=-1)
        qpos = tl.load(query_positions_ptr + safe_row_offs, mask=row_mask, other=0)
        valid_req = row_mask & (reqs >= 0) & (reqs < num_requests)
        safe_req = tl.minimum(tl.maximum(reqs, 0), num_requests - 1)
        slens = tl.load(sequence_lengths_ptr + safe_req, mask=valid_req, other=0)
        vis = tl.minimum((qpos + 1) // COMPRESS_RATIO, slens // COMPRESS_RATIO)

        if tl.program_id(1) == 0:
            tl.store(visible_blocks_ptr + row_offs, vis, mask=row_mask)

        first_req = tl.load(token_to_req_ptr + row_base)
        max_vis = tl.max(tl.where(row_mask, vis, 0), axis=0)
        tile_start = tl.program_id(1) * TILES_PER_PROG
        if tile_start * BLOCK_N >= max_vis:
            return
        tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_vis, BLOCK_N))
        tile_end = tl.minimum(tile_end, tl.cdiv(num_columns, BLOCK_N))

        req_for_minmax = tl.where(row_mask, reqs, first_req)
        same_req = (
            (tl.min(req_for_minmax, axis=0) == tl.max(req_for_minmax, axis=0))
            & (first_req >= 0)
            & (first_req < num_requests)
        )
        if same_req:
            cols_q = tl.arange(0, ROW_BLOCK * NUM_HEADS).to(tl.int64)
            q_row_idx = row_base + (cols_q // NUM_HEADS)
            q_head_idx = cols_q % NUM_HEADS
            safe_q_row = tl.minimum(q_row_idx, num_rows - 1)
            query_packed = tl.load(
                q_ptr
                + safe_q_row[None, :] * stride_q_row
                + q_head_idx[None, :] * stride_q_head
                + dims[:, None] * stride_q_dim,
                mask=(q_row_idx[None, :] < num_rows) & (dims[:, None] < HEAD_DIM),
                other=0.0,
            )
            req_k_ptr = k_ptr + first_req.to(tl.int64) * stride_k_req
            for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
                columns = tile * BLOCK_N + column_offsets
                col_in_bounds = columns < num_columns
                keys = tl.load(
                    req_k_ptr
                    + columns[:, None] * stride_k_group
                    + dims[None, :] * stride_k_dim,
                    mask=(columns[:, None] < max_vis)
                    & col_in_bounds[:, None]
                    & (dims[None, :] < HEAD_DIM),
                    other=0.0,
                    eviction_policy="evict_first",
                )
                dots = tl.maximum(
                    tl.dot(keys, query_packed, out_dtype=tl.float32), 0.0
                )
                dots_3d = tl.reshape(dots, (BLOCK_N, ROW_BLOCK, NUM_HEADS))
                scores = tl.sum(dots_3d, axis=2)
                live = row_mask[None, :] & (columns[:, None] < vis[None, :])
                tl.store(
                    logits_ptr
                    + safe_row_offs[None, :] * stride_logits_row
                    + columns[:, None],
                    tl.where(live, scores, -float("inf")),
                    mask=row_mask[None, :] & col_in_bounds[:, None],
                )
        else:
            heads = tl.arange(0, MAX_N).to(tl.int64)
            for m in range(0, ROW_BLOCK):
                rm = row_base + m
                if rm < num_rows:
                    rreq = tl.load(token_to_req_ptr + rm)
                    sreq = tl.minimum(tl.maximum(rreq, 0), num_requests - 1)
                    rqpos = tl.load(query_positions_ptr + rm)
                    rvalid_req = (rreq >= 0) & (rreq < num_requests)
                    rslen = tl.load(
                        sequence_lengths_ptr + sreq, mask=rvalid_req, other=0
                    )
                    rvis = tl.minimum(
                        (rqpos + 1) // COMPRESS_RATIO, rslen // COMPRESS_RATIO
                    )
                    if tile_start * BLOCK_N < rvis:
                        rtend = tl.minimum(tile_end, tl.cdiv(rvis, BLOCK_N))
                        qm = tl.load(
                            q_ptr
                            + rm * stride_q_row
                            + heads[None, :] * stride_q_head
                            + dims[:, None] * stride_q_dim,
                            mask=(heads[None, :] < NUM_HEADS)
                            & (dims[:, None] < HEAD_DIM),
                            other=0.0,
                        )
                        req_k_ptr = k_ptr + sreq.to(tl.int64) * stride_k_req
                        for tile in tl.range(tile_start, rtend, num_stages=STAGES):
                            columns = tile * BLOCK_N + column_offsets
                            live = rvalid_req & (columns < rvis)
                            keys = tl.load(
                                req_k_ptr
                                + columns[:, None] * stride_k_group
                                + dims[None, :] * stride_k_dim,
                                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                                other=0.0,
                                eviction_policy="evict_first",
                            )
                            sc = tl.where(
                                heads[None, :] < NUM_HEADS,
                                tl.maximum(
                                    tl.dot(keys, qm, out_dtype=tl.float32), 0.0
                                ),
                                0.0,
                            )
                            sv = tl.sum(sc, axis=1)
                            tl.store(
                                logits_ptr + rm * stride_logits_row + columns,
                                tl.where(live, sv, -float("inf")),
                                mask=columns < num_columns,
                            )


@triton.jit
def _qwen38_qsa_contiguous_qk_gate_kernel(
    q_gate_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_weight_ptr,
    k_weight_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    stride_q_gate_row,
    stride_k_row,
    stride_cos_row,
    stride_sin_row,
    stride_q_out_row,
    stride_q_out_head,
    stride_k_out_row,
    stride_k_out_head,
    stride_gate_out_row,
    stride_gate_out_head,
    rows,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
) -> None:
    """Pinned vLLM split + QK RMSNorm/RoPE + gate-copy arithmetic."""

    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    is_k = head >= NUM_Q_HEADS
    local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
    if is_k:
        input_base = k_ptr + row * stride_k_row + local_head * HEAD_DIM
        weight_ptr = k_weight_ptr
        output_base = (
            k_out_ptr + row * stride_k_out_row + local_head * stride_k_out_head
        )
    else:
        input_base = (
            q_gate_ptr
            + row * stride_q_gate_row
            + local_head * 2 * HEAD_DIM
        )
        weight_ptr = q_weight_ptr
        output_base = (
            q_out_ptr + row * stride_q_out_row + local_head * stride_q_out_head
        )

    head_offsets = tl.arange(0, HEAD_BLOCK)
    head_mask = (row < rows) & (head_offsets < HEAD_DIM)
    x = tl.load(input_base + head_offsets, mask=head_mask, other=0.0).to(
        tl.float32
    )
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
    weight = (
        tl.load(weight_ptr + head_offsets, mask=head_offsets < HEAD_DIM, other=0.0)
        .to(tl.float32)
        + 1.0
    )
    normalized = (x * inv_rms * weight).to(tl.bfloat16).to(tl.float32)
    tl.store(
        output_base + head_offsets,
        normalized,
        mask=head_mask & (head_offsets >= ROTARY_DIM),
    )

    half_rotary: tl.constexpr = ROTARY_DIM // 2
    rotary_offsets = tl.arange(0, ROT_HALF_BLOCK)
    rotary_mask = (row < rows) & (rotary_offsets < half_rotary)
    x0 = tl.load(input_base + rotary_offsets, mask=rotary_mask, other=0.0).to(
        tl.float32
    )
    x1 = tl.load(
        input_base + half_rotary + rotary_offsets,
        mask=rotary_mask,
        other=0.0,
    ).to(tl.float32)
    w0 = (
        tl.load(
            weight_ptr + rotary_offsets,
            mask=rotary_offsets < half_rotary,
            other=0.0,
        ).to(tl.float32)
        + 1.0
    )
    w1 = (
        tl.load(
            weight_ptr + half_rotary + rotary_offsets,
            mask=rotary_offsets < half_rotary,
            other=0.0,
        ).to(tl.float32)
        + 1.0
    )
    x0 = (x0 * inv_rms * w0).to(tl.bfloat16).to(tl.float32)
    x1 = (x1 * inv_rms * w1).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(
        cos_ptr + row * stride_cos_row + rotary_offsets,
        mask=rotary_mask,
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        sin_ptr + row * stride_sin_row + rotary_offsets,
        mask=rotary_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(output_base + rotary_offsets, x0 * cos - x1 * sin, mask=rotary_mask)
    tl.store(
        output_base + half_rotary + rotary_offsets,
        x1 * cos + x0 * sin,
        mask=rotary_mask,
    )

    if not is_k:
        gate_input = input_base + HEAD_DIM
        gate_output = (
            gate_out_ptr
            + row * stride_gate_out_row
            + local_head * stride_gate_out_head
        )
        gate = tl.load(gate_input + head_offsets, mask=head_mask, other=0.0)
        tl.store(gate_output + head_offsets, gate, mask=head_mask)


@triton.jit
def _qwen38_qsa_fixed_sparse_contiguous_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    sequence_starts_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    stride_indices_row,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_kv_rows,
    num_requests,
    TOPK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_INT32_ADDR: tl.constexpr = False,
) -> None:
    """Fixed vLLM QSA arithmetic with direct contiguous K/V addressing."""

    row = tl.program_id(0).to(tl.int64)
    head_group = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_start = tl.load(
        sequence_starts_ptr + safe_request,
        mask=valid_request,
        other=0,
    ).to(tl.int64)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=valid_request,
        other=0,
    )

    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = head_group * GROUP_SIZE
    kv_head = head_group // (NUM_HEAD_GROUPS // NUM_KV_HEADS)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=(head_group < NUM_HEAD_GROUPS)
        & (head_offsets[:, None] < GROUP_SIZE),
        other=0.0,
    )

    total_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total_normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    for split_id in range(0, NUM_SPLITS):
        max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS

        for tile in range(split_tile_start, split_tile_end):
            columns = tile * BLOCK_N + column_offsets
            logical_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
            valid = (
                valid_request
                & (logical_token >= 0)
                & (logical_token < sequence_length)
            )
            physical_row = sequence_start + tl.maximum(logical_token, 0).to(tl.int64)
            valid &= (physical_row >= 0) & (physical_row < num_kv_rows)
            safe_row = tl.where(valid, physical_row, 0)
            if USE_INT32_ADDR:
                safe_row = safe_row.to(tl.int32)
            keys = tl.load(
                k_ptr
                + safe_row[None, :] * stride_k_row
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            values = tl.load(
                v_ptr
                + safe_row[:, None] * stride_v_row
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(query, keys)
            scores *= softmax_scale_log2
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :],
                tl.math.exp2(scores - next_max[:, None]),
                0.0,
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
        total_normalizer = total_normalizer * total_alpha + partial_beta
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
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :],
        merged,
        mask=(head_group < NUM_HEAD_GROUPS)
        & (head_offsets[:, None] < GROUP_SIZE),
    )


def _require_cuda_bf16(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_cuda or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be a CUDA BF16 tensor")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{name} must be contiguous in its last dimension")


@triton.jit
def _qwen38_qsa_contiguous_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    sequence_starts_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    stride_indices_row,
    stride_po_split,
    stride_po_row,
    stride_po_head,
    stride_pl_split,
    stride_pl_row,
    num_rows,
    num_kv_rows,
    num_requests,
    TOPK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_INT32_ADDR: tl.constexpr = False,
) -> None:
    """Compute one normalized split partial per head-group for small-M decode."""

    row = tl.program_id(0).to(tl.int64)
    head_group = tl.program_id(1)
    split_id = tl.program_id(2).to(tl.int64)
    request = tl.load(token_to_req_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_start = tl.load(
        sequence_starts_ptr + safe_request,
        mask=valid_request,
        other=0,
    ).to(tl.int64)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=valid_request,
        other=0,
    )

    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = head_group * GROUP_SIZE
    kv_head = head_group // (NUM_HEAD_GROUPS // NUM_KV_HEADS)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=(head_group < NUM_HEAD_GROUPS)
        & (head_offsets[:, None] < GROUP_SIZE),
        other=0.0,
    )

    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        valid = (
            valid_request
            & (logical_token >= 0)
            & (logical_token < sequence_length)
        )
        physical_row = sequence_start + tl.maximum(logical_token, 0).to(tl.int64)
        valid &= (physical_row >= 0) & (physical_row < num_kv_rows)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            safe_row = tl.where(valid, physical_row, 0)
            if USE_INT32_ADDR:
                safe_row = safe_row.to(tl.int32)
            keys = tl.load(
                k_ptr
                + safe_row[None, :] * stride_k_row
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_ptr
                + safe_row[:, None] * stride_v_row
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
                valid[None, :],
                tl.math.exp2(scores - next_max[:, None]),
                0.0,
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
    tl.store(
        partial_out_ptr
        + split_id * stride_po_split
        + row * stride_po_row
        + (first_head + head_offsets[:, None]) * stride_po_head
        + dim_offsets[None, :],
        normalized_output,
        mask=(head_group < NUM_HEAD_GROUPS)
        & (head_offsets[:, None] < GROUP_SIZE),
    )
    tl.store(
        partial_lse_ptr
        + split_id * stride_pl_split
        + row * stride_pl_row
        + (first_head + head_offsets),
        partial_lse,
        mask=(head_group < NUM_HEAD_GROUPS) & (head_offsets < GROUP_SIZE),
    )


@triton.jit
def _qwen38_qsa_contiguous_seq_merge_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_po_split,
    stride_po_row,
    stride_po_head,
    stride_pl_split,
    stride_pl_row,
    stride_out_row,
    stride_out_head,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
) -> None:
    """Sequential increasing-slot merge matching the single-launch recurrence."""

    row = tl.program_id(0).to(tl.int64)
    head_group = tl.program_id(1)
    first_head = head_group * GROUP_SIZE
    head_offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    dim_offsets = tl.arange(0, HEAD_DIM)
    head_mask = head_offsets < GROUP_SIZE
    total_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total_normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for split_id in range(0, NUM_SPLITS):
        split64 = tl.full((), split_id, tl.int64)
        partial_lse = tl.load(
            partial_lse_ptr
            + split64 * stride_pl_split
            + row * stride_pl_row
            + first_head
            + head_offsets,
            mask=head_mask,
            other=-float("inf"),
        )
        partial_output = tl.load(
            partial_out_ptr
            + split64 * stride_po_split
            + row * stride_po_row
            + (first_head + head_offsets[:, None]) * stride_po_head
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
        total_normalizer = total_normalizer * total_alpha + partial_beta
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
        + row * stride_out_row
        + (first_head + head_offsets[:, None]) * stride_out_head
        + dim_offsets[None, :],
        merged,
        mask=head_mask[:, None],
    )


def _run_vllm_qsa_pre_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    raw_state: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work: torch.Tensor,
    *,
    compress_ratio: int,
    mrope_section: tuple[int, int, int],
    rope_pos_offset: int,
) -> None:
    try:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer import qsa_pre_indexer
    except ModuleNotFoundError:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import _qsa_prepare_kernel

        num_tokens = q.shape[0]
        if num_tokens == 0:
            return
        num_q_heads, head_dim = q_out.shape[1:]
        # Freeze (TILE_T_Q, TILE_H_Q) = (2, 2) across all num_tokens: _qsa_prepare_kernel
        # runs with num_warps=1 and reduces D=128 q_norm across ROWS = TILE_T_Q * TILE_H_Q.
        # Switching to (2, 4) at num_tokens > 4096 doubles ROWS (4 -> 8) per warp,
        # altering the FP32 rrms reduction tree and causing 1-ULP / indexer tie drift.
        TILE_T_Q, TILE_H_Q = 2, 2
        num_k_work = k_work.shape[0]
        num_q_work = triton.cdiv(num_tokens, TILE_T_Q) * triton.cdiv(num_q_heads, TILE_H_Q)
        pos_stride_axis, pos_stride_token = (
            positions.stride() if positions.ndim == 2 else (0, positions.stride(0))
        )
        # Launch strictly the indexer programs [0, num_k_work + num_q_work);
        # pid >= num_index_work is never reached, so dummy 1-element main_* views
        # carry zero memory or execution cost.
        dummy_bf16 = q_norm_weight[:1]
        dummy_cache = dummy_bf16.view(1, 1, 1, 1)
        dummy_slots = state_slots[:1]
        _qsa_prepare_kernel[(num_k_work + num_q_work,)](
            q,
            q.stride(0),
            k,
            k.stride(0),
            positions,
            pos_stride_axis,
            pos_stride_token,
            cos_sin,
            q_norm_weight,
            k_norm_weight,
            eps,
            q_out,
            q_out.stride(0),
            q_out.stride(1),
            raw_state,
            raw_state.stride(0),
            raw_state.stride(1),
            state_slots,
            state_block_table,
            state_block_table.stride(0),
            query_start_loc,
            logical_positions,
            compressed_slots,
            k_work,
            compressed_cache,
            compressed_cache.stride(0),
            compressed_cache.stride(1),
            num_tokens,
            raw_state.shape[0],
            compressed_cache.shape[0],
            num_k_work,
            HQ=num_q_heads,
            D=head_dim,
            TILE_T_Q=2,
            TILE_H_Q=2,
            COMPRESS_RATIO=compress_ratio,
            STATE_SIZE=raw_state.shape[1],
            COMP_PAGE_SIZE=compressed_cache.shape[1],
            IS_2D_POSITIONS=(positions.ndim == 2),
            IS_K_MROPE=bool(mrope_section),
            CACHE_HAS_ROPE_POS=(rope_pos_offset is not None),
            MROPE_H=mrope_section[1],
            MROPE_W=mrope_section[2],
            main_qkv_ptr=dummy_bf16,
            main_qkv_stride_token=1,
            main_q_norm_weight_ptr=dummy_bf16,
            main_k_norm_weight_ptr=dummy_bf16,
            main_eps=eps,
            main_q_out_ptr=dummy_bf16,
            main_gate_out_ptr=dummy_bf16,
            main_cache_ptr=dummy_cache,
            main_cache_stride_block=1,
            main_cache_stride_token=1,
            main_cache_stride_head=1,
            main_slots_ptr=dummy_slots,
            main_k_scale=1.0,
            main_v_scale=1.0,
            MAIN_HQ=24,
            MAIN_HK=2,
            MAIN_D=256,
            MAIN_PAGE_SIZE=1,
            num_warps=1,
        )
        return

    qsa_pre_indexer(
        q,
        k,
        positions,
        cos_sin,
        q_norm_weight,
        k_norm_weight,
        eps,
        q_out,
        raw_state,
        state_slots,
        state_block_table,
        query_start_loc,
        logical_positions,
        compressed_cache,
        compressed_slots,
        k_work,
        compress_ratio=compress_ratio,
        mrope_section=mrope_section,
        rope_pos_offset=rope_pos_offset,
    )


def qwen38_qsa_contiguous_pre_indexer(
    projected_q: torch.Tensor,
    raw_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    eps: float,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the vLLM index-Q and compressed-K arithmetic on dense or packed HF rows."""

    if projected_q.ndim != 3 or projected_q.shape[-1] != 512:
        raise ValueError("QSA index Q projection must be [batch, seq, 512]")
    batch, seq, _ = projected_q.shape
    if raw_k.shape != (batch, seq, QWEN38_QSA_INDEX_HEAD_DIM):
        raise ValueError("QSA raw index K must be [batch, seq, 128]")
    if cos.shape != (batch, seq, QWEN38_QSA_INDEX_ROTARY_DIM) or sin.shape != cos.shape:
        raise ValueError("QSA position cos/sin must be [batch, seq, 64]")
    if q_norm_weight.shape != (QWEN38_QSA_INDEX_HEAD_DIM,) or k_norm_weight.shape != q_norm_weight.shape:
        raise ValueError("QSA index norm weights must be [128]")
    if cu_seqlens is not None:
        if batch != 1:
            raise ValueError("QSA packed cu_seqlens requires batch == 1")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or cu_seqlens.numel() < 2:
            raise ValueError("QSA cu_seqlens must be 1D int32 with length >= 2")
        if cu_seqlens.device != projected_q.device:
            raise ValueError("QSA cu_seqlens must share the input device")
        num_seqs = cu_seqlens.numel() - 1
    else:
        num_seqs = batch
    if sequence_lengths.shape != (num_seqs,) or sequence_lengths.dtype != torch.int32:
        raise ValueError("QSA sequence lengths must be request-sized int32")
    for name, tensor in (
        ("projected_q", projected_q),
        ("raw_k", raw_k),
        ("cos", cos),
        ("sin", sin),
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        _require_cuda_bf16(name, tensor)
    if sequence_lengths.device != projected_q.device:
        raise ValueError("QSA pre-indexer tensors must share one device")

    # Reuse the actual rollout pre-indexer. Separate dense kernels let Triton
    # choose different BF16 RoPE contractions and FP32 RMS reduction trees.
    # Dense/right-padded or packed rows are a single complete prefill per
    # logical request with block-0 sequence origins; no historical ring read or
    # chunked-prefill admission is involved.
    device = projected_q.device
    rows = batch * seq
    ratio = QWEN38_QSA_COMPRESS_RATIO
    max_seq = int(sequence_lengths.max().item()) if (cu_seqlens is not None and num_seqs > 0) else seq
    max_groups = max(1, triton.cdiv(max_seq, ratio))
    q_out = torch.empty((rows, 4, 128), dtype=torch.bfloat16, device=device)
    compressed_k = torch.zeros(
        (num_seqs, max_groups, 128), dtype=torch.bfloat16, device=device
    )
    if not rows:
        return q_out, compressed_k

    # HF has already composed the three MRoPE axes. Index that exact table
    # using the same physical row on all axes; native masks select the same
    # BF16 coefficients without recomputing trigonometric values.
    cos_sin = torch.cat((cos[..., :32], sin[..., :32]), dim=-1).reshape(rows, 64).contiguous()
    physical_rows = torch.arange(rows, dtype=torch.int64, device=device)
    if cu_seqlens is not None:
        cu64 = cu_seqlens.to(torch.int64)
        requests = torch.clamp(
            torch.searchsorted(cu64[1:], physical_rows, right=True),
            0,
            num_seqs - 1,
        )
        logical_positions = physical_rows - cu64[requests]
        query_start_loc = cu_seqlens.contiguous()
    else:
        logical_positions = physical_rows.remainder(seq)
        requests = torch.div(physical_rows, seq, rounding_mode="floor")
        query_start_loc = torch.arange(batch + 1, dtype=torch.int32, device=device) * seq
    positions = physical_rows.expand(3, rows).contiguous()
    groups = torch.div(logical_positions, ratio, rounding_mode="floor")
    complete = (logical_positions.remainder(ratio) == ratio - 1) & (
        logical_positions < sequence_lengths[requests]
    )
    compressed_slots = torch.where(complete, requests * max_groups + groups, -1)
    group_ids = torch.arange(max_groups, dtype=torch.int32, device=device)
    request_ids = torch.arange(num_seqs, dtype=torch.int32, device=device)
    k_work = torch.stack((
        request_ids[:, None].expand(num_seqs, max_groups),
        group_ids[None, :].expand(num_seqs, max_groups),
    ), dim=-1).reshape(-1, 2).contiguous()
    # The final twelve BF16 slots store three int64 MRoPE coordinates, exactly
    # as in native raw-state storage. No prior state is consumed in this mode.
    raw_state = torch.zeros((num_seqs, ratio, 140), dtype=torch.bfloat16, device=device)
    state_slots = requests * ratio + logical_positions.remainder(ratio)
    _run_vllm_qsa_pre_indexer(
        projected_q.reshape(rows, 512).contiguous(),
        raw_k.reshape(rows, 128).contiguous(),
        positions, cos_sin, q_norm_weight, k_norm_weight, float(eps), q_out,
        raw_state, state_slots, request_ids[:, None].contiguous(),
        query_start_loc, logical_positions,
        compressed_k.view(num_seqs, max_groups, 1, 128), compressed_slots, k_work,
        compress_ratio=ratio, mrope_section=(11, 11, 10), rope_pos_offset=128,
    )
    return q_out, compressed_k


def qwen38_qsa_select_contiguous_tokens(
    q: torch.Tensor,
    compressed_k: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run vLLM score/top-k/ordered expansion over contiguous compressed K."""

    if q.ndim != 3 or q.shape[1:] != (
        QWEN38_QSA_INDEX_HEADS,
        QWEN38_QSA_INDEX_HEAD_DIM,
    ):
        raise ValueError("QSA index queries must be [rows, 4, 128]")
    if compressed_k.ndim != 3 or compressed_k.shape[2] != QWEN38_QSA_INDEX_HEAD_DIM:
        raise ValueError("QSA compressed K must be [batch, groups, 128]")
    rows = q.shape[0]
    batch, columns, _ = compressed_k.shape
    if token_to_req.shape != (rows,) or token_to_req.dtype != torch.int32:
        raise ValueError("QSA token-to-request metadata must be row-sized int32")
    if query_positions.shape != (rows,) or query_positions.dtype != torch.int64:
        raise ValueError("QSA query positions must be row-sized int64")
    if sequence_lengths.shape != (batch,) or sequence_lengths.dtype != torch.int32:
        raise ValueError("QSA sequence lengths must be batch-sized int32")
    _require_cuda_bf16("q", q)
    _require_cuda_bf16("compressed_k", compressed_k)
    if not all(
        tensor.device == q.device
        for tensor in (compressed_k, token_to_req, query_positions, sequence_lengths)
    ):
        raise ValueError("QSA contiguous selection tensors must share one device")
    expected = (rows, QWEN38_QSA_OUTPUT_WIDTH)
    if out is None:
        out = torch.empty(expected, dtype=torch.int32, device=q.device)
    elif out.shape != expected or out.dtype != torch.int32 or out.device != q.device:
        raise ValueError("QSA contiguous selection output is invalid")
    if not rows:
        return out

    # Importing the pinned vLLM extension registers the same integer top-k ops
    # used by rollout.  The score producer and physical K loader remain local.
    import vllm._C_stable_libtorch  # noqa: F401

    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    blocks_buffer = torch.empty(
        (min(rows, rows_per_chunk), QWEN38_QSA_BLOCK_TOPK),
        dtype=torch.int32,
        device=q.device,
    )
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    from ...common.arch import sm_capability, sm_count

    n_sms = max(1, sm_count(q.device))
    block_d = max(16, triton.next_power_of_2(QWEN38_QSA_INDEX_HEAD_DIM))
    max_n = max(16, triton.next_power_of_2(QWEN38_QSA_INDEX_HEADS))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        chunk_q = q[row_slice]
        chunk_requests = token_to_req[row_slice]
        chunk_positions = query_positions[row_slice]
        chunk_rows = row_end - row_start
        logits = torch.empty(
            (chunk_rows, columns), dtype=torch.float32, device=q.device
        )
        visible_blocks = torch.empty(
            (chunk_rows,), dtype=torch.int32, device=q.device
        )
        row_block = 1 if chunk_rows <= 32 else (4 if chunk_rows < 128 else 16)
        grid_rows = triton.cdiv(chunk_rows, row_block)
        if row_block == 1:
            tiles_per_program = 1
        elif grid_rows * triton.cdiv(columns, 512) >= n_sms:
            tiles_per_program = 8
        elif grid_rows * triton.cdiv(columns, 128) >= n_sms:
            tiles_per_program = 2
        else:
            tiles_per_program = 1
        _qwen38_qsa_contiguous_score_kernel[
            (
                triton.cdiv(chunk_rows, row_block),
                triton.cdiv(columns, 64 * tiles_per_program),
            )
        ](
            chunk_q,
            compressed_k,
            chunk_requests,
            chunk_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            chunk_q.stride(0),
            chunk_q.stride(1),
            chunk_q.stride(2),
            compressed_k.stride(0),
            compressed_k.stride(1),
            compressed_k.stride(2),
            logits.stride(0),
            columns,
            batch,
            NUM_HEADS=QWEN38_QSA_INDEX_HEADS,
            HEAD_DIM=QWEN38_QSA_INDEX_HEAD_DIM,
            BLOCK_N=64,
            BLOCK_D=block_d,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            MAX_N=max_n,
            COMPRESS_RATIO=QWEN38_QSA_COMPRESS_RATIO,
            num_rows=chunk_rows,
            ROW_BLOCK=row_block,
            num_warps=2,
        )
        blocks = blocks_buffer[:chunk_rows]
        major, minor = sm_capability(q.device)
        use_cooperative_topk = (
            chunk_rows <= 64
            and logits.stride(0) % 4 == 0
            and major * 10 + minor >= 90
            and major != 12
        )
        topk_op = (
            torch.ops._C.cooperative_topk
            if use_cooperative_topk
            else torch.ops._C.persistent_topk
        )
        topk_op(
            logits,
            visible_blocks,
            blocks,
            topk_workspace,
            QWEN38_QSA_BLOCK_TOPK,
            columns,
        )
        from .topk import qwen38_qsa_resolve_cutoff_ties

        qwen38_qsa_resolve_cutoff_ties(logits, visible_blocks, blocks)
        qwen38_qsa_ordered_expand_block_indices(
            blocks,
            chunk_positions,
            sequence_lengths,
            chunk_requests,
            QWEN38_QSA_COMPRESS_RATIO,
            QWEN38_QSA_TOKEN_TOPK,
            out[row_slice],
        )
    return out


def qwen38_qsa_contiguous_qk_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the pinned vLLM fused Q/K norm-RoPE and gate-copy stage."""

    if q_gate.ndim != 2 or q_gate.shape[1] % (2 * QWEN38_QSA_HEAD_DIM) != 0:
        raise ValueError("QSA q/gate projection must be [rows, num_q_heads * 512]")
    rows = q_gate.shape[0]
    num_q_heads = q_gate.shape[1] // (2 * QWEN38_QSA_HEAD_DIM)
    if k.ndim != 2 or k.shape[0] != rows or k.shape[1] % QWEN38_QSA_HEAD_DIM != 0:
        raise ValueError("QSA K projection must be [rows, num_kv_heads * 256]")
    num_kv_heads = k.shape[1] // QWEN38_QSA_HEAD_DIM
    if (num_q_heads, num_kv_heads) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
        raise ValueError(
            f"QSA q/gate & K head pair ({num_q_heads}, {num_kv_heads}) is unsupported; "
            "expected (24, 2), (16, 2), (8, 1), or (6, 1)"
        )
    if cos.shape != (rows, QWEN38_QSA_ROTARY_DIM) or sin.shape != cos.shape:
        raise ValueError("QSA position cos/sin must be [rows, 64]")
    if q_norm_weight.shape != (QWEN38_QSA_HEAD_DIM,) or k_norm_weight.shape != q_norm_weight.shape:
        raise ValueError("QSA main norm weights must be [256]")
    for name, tensor in (
        ("q_gate", q_gate),
        ("k", k),
        ("cos", cos),
        ("sin", sin),
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        _require_cuda_bf16(name, tensor)
    if not all(
        tensor.device == q_gate.device
        for tensor in (k, cos, sin, q_norm_weight, k_norm_weight)
    ):
        raise ValueError("QSA Q/K/RoPE tensors must share one device")

    q_out = torch.empty(
        (rows, num_q_heads, QWEN38_QSA_HEAD_DIM),
        dtype=torch.bfloat16,
        device=q_gate.device,
    )
    k_out = torch.empty(
        (rows, num_kv_heads, QWEN38_QSA_HEAD_DIM),
        dtype=torch.bfloat16,
        device=q_gate.device,
    )
    gate_out = torch.empty_like(q_out)
    if not rows:
        return q_out, k_out, gate_out
    from ...common.arch import is_sm100, is_sm103

    if is_sm100(q_gate.device):
        from .qk_gate_sm100 import (
            resolve_sm103_qk_gate_inv_rms_mode,
            run_qwen38_qsa_qk_gate_sm100,
        )

        if is_sm103(q_gate.device):
            inv_rms_mode = resolve_sm103_qk_gate_inv_rms_mode(q_gate.device)
            if inv_rms_mode != "triton":
                run_qwen38_qsa_qk_gate_sm100(
                    q_gate,
                    k,
                    cos,
                    sin,
                    q_norm_weight,
                    k_norm_weight,
                    q_out,
                    k_out,
                    gate_out,
                    eps=float(eps),
                    sm103_f32x2=(inv_rms_mode == "f32x2"),
                )
                return q_out, k_out, gate_out
        else:
            run_qwen38_qsa_qk_gate_sm100(
                q_gate,
                k,
                cos,
                sin,
                q_norm_weight,
                k_norm_weight,
                q_out,
                k_out,
                gate_out,
                eps=float(eps),
                sm103_f32x2=False,
            )
            return q_out, k_out, gate_out
    q_gate = q_gate.contiguous()
    k = k.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()
    _qwen38_qsa_contiguous_qk_gate_kernel[
        (rows, num_q_heads + num_kv_heads)
    ](
        q_gate,
        k,
        cos,
        sin,
        q_norm_weight,
        k_norm_weight,
        q_out,
        k_out,
        gate_out,
        q_gate.stride(0),
        k.stride(0),
        cos.stride(0),
        sin.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        gate_out.stride(0),
        gate_out.stride(1),
        rows,
        eps=float(eps),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=QWEN38_QSA_HEAD_DIM,
        ROTARY_DIM=QWEN38_QSA_ROTARY_DIM,
        HEAD_BLOCK=256,
        ROT_HALF_BLOCK=32,
        num_warps=1,
        num_stages=2,
    )
    return q_out, k_out, gate_out


_SINGLE_SEQ_META_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _default_single_seq_metadata(rows: int, kv_rows: int, device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, rows, kv_rows)
    cached = _SINGLE_SEQ_META_CACHE.get(key)
    if cached is None:
        with torch.cuda.device(device):
            starts = torch.zeros((1,), device=device, dtype=torch.int64)
            lengths = torch.tensor([kv_rows], device=device, dtype=torch.int32)
            t2r = torch.zeros((rows,), device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing() and len(_SINGLE_SEQ_META_CACHE) < 64:
            _SINGLE_SEQ_META_CACHE[key] = (starts, lengths, t2r)
        cached = (starts, lengths, t2r)
    return cached


def qwen38_qsa_fixed_sparse_contiguous_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logical_indices: torch.Tensor,
    sequence_starts: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    scale: float | None = None,
    return_aux: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one full-head QSA attention launch over dense HF K/V storage."""

    if q.ndim != 3 or q.shape[2] != QWEN38_QSA_HEAD_DIM:
        raise ValueError(
            "QSA query must be [rows, 24, 256], [rows, 16, 256], [rows, 8, 256], or [rows, 6, 256]"
        )
    if k.ndim != 3 or k.shape[2] != QWEN38_QSA_HEAD_DIM or v.shape != k.shape:
        raise ValueError("QSA contiguous K/V must be [kv_rows, 2, 256] or [kv_rows, 1, 256]")
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if (num_q_heads, num_kv_heads) not in QWEN38_QSA_SUPPORTED_HEAD_PAIRS:
        raise ValueError(
            f"QSA query/KV head pair ({num_q_heads}, {num_kv_heads}) is unsupported; "
            "QSA query must be [rows, 24, 256] (2 KV), [rows, 16, 256] (2 KV), "
            "[rows, 8, 256] (1 KV), or [rows, 6, 256] (1 KV)"
        )
    group_size = num_q_heads // num_kv_heads
    num_head_groups = num_kv_heads
    block_m = max(8, triton.next_power_of_2(group_size))
    rows = q.shape[0]
    if logical_indices.shape != (rows, QWEN38_QSA_OUTPUT_WIDTH):
        raise ValueError("QSA logical route must be [rows, 2051]")
    if sequence_starts is None and sequence_lengths is None and token_to_req is None:
        if q.is_cuda:
            sequence_starts, sequence_lengths, token_to_req = _default_single_seq_metadata(
                rows, k.shape[0], q.device
            )
        else:
            sequence_starts = torch.zeros((1,), device=q.device, dtype=torch.int64)
            sequence_lengths = torch.tensor([k.shape[0]], device=q.device, dtype=torch.int32)
            token_to_req = torch.zeros((rows,), device=q.device, dtype=torch.int32)
    elif sequence_starts is None or sequence_lengths is None or token_to_req is None:
        raise ValueError("QSA sequence_starts, sequence_lengths, and token_to_req must be provided together")
    if token_to_req.shape != (rows,) or token_to_req.dtype != torch.int32:
        raise ValueError("QSA token-to-request mapping must be row-sized int32")
    if sequence_starts.ndim != 1 or sequence_starts.dtype != torch.int64:
        raise ValueError("QSA sequence starts must be one-dimensional int64")
    if sequence_lengths.shape != sequence_starts.shape or sequence_lengths.dtype != torch.int32:
        raise ValueError("QSA sequence lengths must match starts and use int32")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        _require_cuda_bf16(name, tensor)
    if gate is not None:
        _require_cuda_bf16("gate", gate)
        if gate.shape != q.shape or gate.device != q.device:
            raise ValueError("QSA gate must match query shape and device")
    if logical_indices.dtype != torch.int32:
        raise ValueError("QSA logical indices must be int32")
    if not all(
        tensor.device == q.device
        for tensor in (
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
        )
    ):
        raise ValueError("QSA contiguous-attention tensors must share one device")
    if logical_indices.stride(1) != 1 or token_to_req.stride(0) != 1:
        raise ValueError("QSA route rows and request mapping must be contiguous")
    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("QSA contiguous output must match its query")
    if out.stride(2) != 1:
        raise ValueError("QSA contiguous output head dimension must be contiguous")
    sm_scale = (QWEN38_QSA_HEAD_DIM**-0.5) if scale is None else float(scale)
    if not rows:
        if return_aux:
            gated_empty = torch.empty_like(q) if gate is not None else out
            lse_empty = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
            return gated_empty, out, lse_empty
        return out

    from ...common.arch import is_sm100

    if is_sm100(q.device):
        from .cute_fwd import try_qwen38_qsa_cute_contiguous_forward

        lse_buf = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device) if return_aux else None
        gated_buf = torch.empty_like(q) if gate is not None else None
        if try_qwen38_qsa_cute_contiguous_forward(
            q,
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
            out,
            gate=gate,
            gated_out=gated_buf,
            lse=lse_buf,
            write_ungated=True,
            scale=sm_scale,
        ):
            if return_aux:
                return (gated_buf if gated_buf is not None else out), out, lse_buf
            return gated_buf if gated_buf is not None else out

    num_tiles = triton.cdiv(
        QWEN38_QSA_OUTPUT_WIDTH, QWEN38_QSA_ATTENTION_BLOCK_N
    )
    if num_tiles < QWEN38_QSA_ATTENTION_NUM_SPLITS:
        raise RuntimeError("QSA fixed split route would create empty partials")
    max_kv_offset = max(
        k.shape[0] * k.stride(0) + k.shape[1] * k.stride(1),
        v.shape[0] * v.stride(0) + v.shape[1] * v.stride(1),
    )
    use_int32_addr = max_kv_offset < (1 << 31) and k.shape[0] < (1 << 31)
    attn_grid = (
        (rows, QWEN38_QSA_ATTN_HEAD_GROUPS)
        if num_head_groups == QWEN38_QSA_ATTN_HEAD_GROUPS
        else (rows, num_head_groups)
    )
    if rows <= QWEN38_QSA_CONTIGUOUS_SPLITK_MAX_ROWS:
        partial_output = torch.empty(
            (
                QWEN38_QSA_ATTENTION_NUM_SPLITS,
                rows,
                num_q_heads,
                QWEN38_QSA_HEAD_DIM,
            ),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (
                QWEN38_QSA_ATTENTION_NUM_SPLITS,
                rows,
                num_q_heads,
            ),
            dtype=torch.float32,
            device=q.device,
        )
        _qwen38_qsa_contiguous_splitk_kernel[
            (rows, num_head_groups, QWEN38_QSA_ATTENTION_NUM_SPLITS)
        ](
            q,
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
            partial_output,
            partial_lse,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            logical_indices.stride(0),
            partial_output.stride(0),
            partial_output.stride(1),
            partial_output.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            rows,
            k.shape[0],
            sequence_starts.shape[0],
            TOPK=QWEN38_QSA_OUTPUT_WIDTH,
            GROUP_SIZE=group_size,
            HEAD_DIM=QWEN38_QSA_HEAD_DIM,
            NUM_KV_HEADS=num_kv_heads,
            NUM_HEAD_GROUPS=num_head_groups,
            NUM_SPLITS=QWEN38_QSA_ATTENTION_NUM_SPLITS,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=QWEN38_QSA_ATTENTION_BLOCK_N,
            USE_INT32_ADDR=use_int32_addr,
            num_warps=QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
            num_stages=2,
        )
        _qwen38_qsa_contiguous_seq_merge_kernel[attn_grid](
            partial_output,
            partial_lse,
            out,
            partial_output.stride(0),
            partial_output.stride(1),
            partial_output.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            HEAD_DIM=QWEN38_QSA_HEAD_DIM,
            NUM_SPLITS=QWEN38_QSA_ATTENTION_NUM_SPLITS,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=1,
        )
        if gate is not None:
            from .cute_fwd import qwen38_qsa_apply_sigmoid_gate

            return qwen38_qsa_apply_sigmoid_gate(out, gate)
        return out
    _qwen38_qsa_fixed_sparse_contiguous_kernel[attn_grid](
        q,
        k,
        v,
        logical_indices,
        sequence_starts,
        sequence_lengths,
        token_to_req,
        out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        logical_indices.stride(0),
        out.stride(0),
        out.stride(1),
        rows,
        k.shape[0],
        sequence_starts.shape[0],
        TOPK=QWEN38_QSA_OUTPUT_WIDTH,
        GROUP_SIZE=group_size,
        HEAD_DIM=QWEN38_QSA_HEAD_DIM,
        NUM_QUERY_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        NUM_HEAD_GROUPS=num_head_groups,
        NUM_SPLITS=QWEN38_QSA_ATTENTION_NUM_SPLITS,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=QWEN38_QSA_ATTENTION_BLOCK_N,
        USE_INT32_ADDR=use_int32_addr,
        num_warps=QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
        num_stages=2,
    )
    if gate is not None:
        from .cute_fwd import qwen38_qsa_apply_sigmoid_gate

        return qwen38_qsa_apply_sigmoid_gate(out, gate)
    return out


__all__ = [
    "QWEN38_QSA_ATTN_GROUP_SIZE",
    "QWEN38_QSA_ATTN_HEAD_GROUPS",
    "QWEN38_QSA_CONTIGUOUS_SPLITK_MAX_ROWS",
    "QWEN38_QSA_HEADS_PER_PROGRAM",
    "QWEN38_QSA_HEAD_GROUPS",
    "QWEN38_QSA_INDEX_HEADS",
    "QWEN38_QSA_INDEX_HEAD_DIM",
    "QWEN38_QSA_KV_HEADS",
    "QWEN38_QSA_QUERY_HEADS",
    "qwen38_qsa_contiguous_pre_indexer",
    "qwen38_qsa_contiguous_qk_gate",
    "qwen38_qsa_fixed_sparse_contiguous_attention",
    "qwen38_qsa_select_contiguous_tokens",
]
