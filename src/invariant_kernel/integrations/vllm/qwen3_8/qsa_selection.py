# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-12-15.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at LICENSES/Apache-2.0.txt.
#
# This modified file is released under the same license.

"""Pinned native QSA paged selector with a deterministic cutoff-tie seam.

Extracted from upstream vLLM qsa.py, SHA256
faa8d358c79745f304edd363e4da21992e4cf015a22316b14980500bd199a0ad.
Retain the score producer, native top-k selection strategy, chunking and
ordered expansion. Only equal-score cutoff membership is canonicalized.
The plugin verifies that native source identity before binding this function.
"""
from __future__ import annotations
import torch

from invariant_kernel.kernels.qwen38.qsa.qsa import (
    QWEN38_QSA_BLOCK_TOPK,
    QWEN38_QSA_COMPRESS_RATIO,
    QWEN38_QSA_OUTPUT_WIDTH,
    QWEN38_QSA_TOKEN_TOPK,
)
from invariant_kernel.kernels.qwen38.qsa.topk import (
    launch_qwen38_qsa_v32_ordered_expand,
    qwen38_qsa_resolve_cutoff_ties,
)


def qwen38_qsa_v32_ordered_expand_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """vLLM 0.32 ordered block expansion with packed trailing valid-entry count."""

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
    if query_positions.shape != (rows,) or visible_blocks.shape != (rows,):
        raise ValueError("Qwen3.8 QSA row metadata has an invalid shape")
    if query_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("Qwen3.8 QSA query_positions must be int32 or int64")
    if visible_blocks.dtype != torch.int32:
        raise ValueError("Qwen3.8 QSA visible_blocks must be int32")
    packed_width = QWEN38_QSA_OUTPUT_WIDTH + 1
    if (
        out.shape != (rows, packed_width)
        or out.dtype != torch.int32
        or out.device != block_indices.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"Qwen3.8 v0.32 QSA expanded output must be contiguous int32 ({rows}, {packed_width})"
        )
    if not rows:
        return out

    if block_indices.is_cuda:
        launch_qwen38_qsa_v32_ordered_expand(
            block_indices,
            query_positions,
            visible_blocks,
            out,
            block_topk=QWEN38_QSA_BLOCK_TOPK,
            compress_ratio=QWEN38_QSA_COMPRESS_RATIO,
            output_width=QWEN38_QSA_OUTPUT_WIDTH,
        )
        return out

    out.fill_(-1)
    offsets = torch.arange(QWEN38_QSA_COMPRESS_RATIO, dtype=torch.int32)
    for row in range(rows):
        query_position = int(query_positions[row].item())
        if query_position < 0:
            out[row, QWEN38_QSA_OUTPUT_WIDTH] = 0
            continue
        visible = int(visible_blocks[row].item())
        complete_blocks = min(max(visible, 0), QWEN38_QSA_BLOCK_TOPK)
        blocks = block_indices[row]
        if complete_blocks == QWEN38_QSA_BLOCK_TOPK:
            blocks = torch.sort(blocks).values
        expanded = (
            blocks[:complete_blocks, None] * QWEN38_QSA_COMPRESS_RATIO
            + offsets[None, :]
        ).reshape(-1)
        expanded_count = expanded.numel()
        if expanded_count:
            out[row, :expanded_count].copy_(
                torch.where(expanded >= 0, expanded, torch.full_like(expanded, -1))
            )
        tail_start = (
            (query_position + 1) // QWEN38_QSA_COMPRESS_RATIO
        ) * QWEN38_QSA_COMPRESS_RATIO
        tail_count = min(
            max(query_position + 1 - tail_start, 0),
            QWEN38_QSA_COMPRESS_RATIO - 1,
            QWEN38_QSA_OUTPUT_WIDTH - expanded_count,
        )
        if tail_count > 0:
            tail = torch.arange(tail_start, tail_start + tail_count, dtype=torch.int32)
            out[row, expanded_count : expanded_count + tail_count].copy_(tail)
        out[row, QWEN38_QSA_OUTPUT_WIDTH] = expanded_count + tail_count
    return out

def qwen38_qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score, select, and expand QSA indices without host synchronization."""

    from vllm.platforms import current_platform
    try:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            qsa_mqa_paged,
            expand_qsa_block_indices_cuda,
            _LOGITS_WORKSPACE_BYTES,
            _TOPK_WORKSPACE_BYTES,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3.8 QSA selector requires pinned vllm.models.qwen4_exp.nvidia.ops.qsa symbols"
        ) from exc

    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    columns = page_table.shape[1] * k_cache.shape[1]
    block_topk = token_topk // compress_ratio
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        logits, visible_blocks = qsa_mqa_paged(
            q[row_slice],
            k_cache,
            page_table,
            token_to_req[row_slice],
            query_positions[row_slice],
            sequence_lengths,
            compress_ratio,
        )
        blocks = blocks_buffer[: row_end - row_start]
        use_cooperative_topk = (
            blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        topk_op = (
            torch.ops._C.cooperative_topk
            if use_cooperative_topk
            else torch.ops._C.persistent_topk
        )
        topk_op(logits, visible_blocks, blocks, topk_workspace, block_topk, columns)
        qwen38_qsa_resolve_cutoff_ties(logits, visible_blocks, blocks)
        expand_qsa_block_indices_cuda(
            blocks,
            query_positions[row_slice],
            sequence_lengths,
            token_to_req[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
        )
    return out
