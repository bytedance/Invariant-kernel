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

"""Full-head Qwen3.8 QSA contiguous sparse attention forward returning (out, natural-log LSE)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .._cute_common import QWEN38_QSA_SUPPORTED_HEAD_PAIRS
from ..contiguous import (
    QWEN38_QSA_ATTENTION_BLOCK_N,
    QWEN38_QSA_ATTENTION_NUM_SPLITS,
    QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
    QWEN38_QSA_HEAD_DIM,
    QWEN38_QSA_OUTPUT_WIDTH,
    _require_cuda_bf16,
)


@triton.jit
def _qwen38_qsa_fixed_sparse_contiguous_lse_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    sequence_starts_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    lse_ptr,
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
) -> None:
    """Fixed vLLM QSA arithmetic with 12Q/1KV head grouping and 64-bit addressing."""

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

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = head_group * GROUP_SIZE
    kv_head = head_group // (NUM_HEAD_GROUPS // NUM_KV_HEADS)
    query = tl.load(
        q_ptr
        + row * stride_q_row.to(tl.int64)
        + (first_head + head_offsets[:, None]).to(tl.int64) * stride_q_head
        + dim_offsets[None, :],
        mask=(head_group < NUM_HEAD_GROUPS) & (head_offsets[:, None] < GROUP_SIZE),
        other=0.0,
    )

    total_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total_normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    total_accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    stride_k_row_i64 = stride_k_row.to(tl.int64)
    stride_v_row_i64 = stride_v_row.to(tl.int64)
    stride_idx_i64 = stride_indices_row.to(tl.int64)

    for split_id in range(0, NUM_SPLITS):
        max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS

        for tile in range(split_tile_start, split_tile_end):
            columns = tile * BLOCK_N + column_offsets
            logical_token = tl.load(
                indices_ptr + row * stride_idx_i64 + columns,
                mask=columns < TOPK,
                other=-1,
            )
            if tl.max(logical_token, 0) >= 0:
                valid = (
                    valid_request
                    & (logical_token >= 0)
                    & (logical_token < sequence_length)
                )
                physical_row = sequence_start + tl.maximum(logical_token, 0).to(tl.int64)
                valid &= (physical_row >= 0) & (physical_row < num_kv_rows)
                safe_row = tl.maximum(physical_row, 0)
                keys = tl.load(
                    k_ptr
                    + safe_row[None, :] * stride_k_row_i64
                    + kv_head * stride_k_head
                    + dim_offsets[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                values = tl.load(
                    v_ptr
                    + safe_row[:, None] * stride_v_row_i64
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
        + row * stride_output_row.to(tl.int64)
        + (first_head + head_offsets[:, None]).to(tl.int64) * stride_output_head
        + dim_offsets[None, :],
        merged,
        mask=(head_group < NUM_HEAD_GROUPS) & (head_offsets[:, None] < GROUP_SIZE),
    )
    merged_lse = tl.where(
        total_normalizer > 0,
        (total_max + tl.math.log2(tl.maximum(total_normalizer, 1.0e-20)))
        * 0.6931471805599453,
        -float("inf"),
    )
    tl.store(
        lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,
        merged_lse,
        mask=head_offsets < GROUP_SIZE,
    )


def attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logical_indices: torch.Tensor,
    sequence_starts: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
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
            "expected (24, 2), (16, 2), (8, 1), or (6, 1)"
        )
    group_size = num_q_heads // num_kv_heads
    num_head_groups = num_kv_heads
    block_m = max(8, triton.next_power_of_2(group_size))
    rows = q.shape[0]
    if logical_indices.shape != (rows, QWEN38_QSA_OUTPUT_WIDTH):
        raise ValueError("QSA logical route must be [rows, 2051]")
    if token_to_req.shape != (rows,) or token_to_req.dtype != torch.int32:
        raise ValueError("QSA token-to-request mapping must be row-sized int32")
    if sequence_starts.ndim != 1 or sequence_starts.dtype != torch.int64:
        raise ValueError("QSA sequence starts must be one-dimensional int64")
    if sequence_lengths.shape != sequence_starts.shape or sequence_lengths.dtype != torch.int32:
        raise ValueError("QSA sequence lengths must match starts and use int32")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        _require_cuda_bf16(name, tensor)
    if logical_indices.dtype != torch.int32:
        raise ValueError("QSA logical indices must be int32")
    if not all(
        tensor.device == q.device
        for tensor in (k, v, logical_indices, sequence_starts, sequence_lengths, token_to_req)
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
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    if not rows:
        return out, lse

    from ....common.arch import is_sm100

    if is_sm100(q.device):
        from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
            try_qwen38_qsa_cute_contiguous_forward,
        )

        handled = try_qwen38_qsa_cute_contiguous_forward(
            q,
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
            out,
            lse=lse,
        )
        if handled:
            return out, lse

    num_tiles = triton.cdiv(QWEN38_QSA_OUTPUT_WIDTH, QWEN38_QSA_ATTENTION_BLOCK_N)
    if num_tiles < QWEN38_QSA_ATTENTION_NUM_SPLITS:
        raise RuntimeError("QSA fixed split route would create empty partials")
    _qwen38_qsa_fixed_sparse_contiguous_lse_kernel[
        (rows, num_head_groups)
    ](
        q,
        k,
        v,
        logical_indices,
        sequence_starts,
        sequence_lengths,
        token_to_req,
        out,
        lse,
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
        num_warps=QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
        num_stages=2,
    )
    return out, lse
