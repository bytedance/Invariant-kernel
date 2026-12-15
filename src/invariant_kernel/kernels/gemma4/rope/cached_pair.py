# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Isolated multirow Gemma Q/K RoPE for the existing positions/cache ABI.

The current rollout already launches Q and K together. This candidate changes
only the number of independent scalar pairs per CTA; cache generation, request
positions, output layout and FP32 expressions remain unchanged. It is not wired
into the vLLM frontend until its separate installed/operator gates pass.
"""
from __future__ import annotations
from ...common.arch import is_sm100

import torch
import triton
import triton.language as tl


@triton.jit
def _cached_pair_kernel(
    Q, K, POSITION, CACHE, OQ, OK, PAIRS,
    QUERY_HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, DIM: tl.constexpr,
    INVERSE: tl.constexpr, BLOCK: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    half = DIM // 2
    column = pair % half
    row = pair // half
    token = row // (QUERY_HEADS + KEY_HEADS)
    combined_head = row % (QUERY_HEADS + KEY_HEADS)
    is_query = combined_head < QUERY_HEADS
    head = tl.where(is_query, combined_head, combined_head - QUERY_HEADS)
    valid = pair < PAIRS
    query_offset = (token * QUERY_HEADS + head) * DIM + column
    key_offset = (token * KEY_HEADS + head) * DIM + column
    value = tl.where(is_query, Q + query_offset, K + key_offset)
    output = tl.where(is_query, OQ + query_offset, OK + key_offset)
    position = tl.load(POSITION + token, valid, 0).to(tl.int64)
    x = tl.load(value, valid, 0).to(tl.float32)
    y = tl.load(value + half, valid, 0).to(tl.float32)
    cos = tl.load(CACHE + position * DIM + column, valid, 0).to(tl.float32)
    sin = tl.load(CACHE + position * DIM + half + column, valid, 0).to(tl.float32)
    if INVERSE:
        sin = -sin
    output_x = x * cos - y * sin
    output_y = y * cos + x * sin
    tl.store(output, output_x, valid)
    tl.store(output + half, output_y, valid)


def gemma4_rope_cached_pair(query, key, positions, cos_sin_cache, *, inverse=False, block=1024):
    """Return new contiguous Q/K tensors; never mutate Q/K/cache or apply V RoPE.

Positions must already be validated by the consuming frontend as cache-row
indices. As with the inherited rollout kernel, this leaf does not synchronize
the device to inspect dynamic index contents and does not create an autograd
graph. The training adapter remains a separate operator.
"""
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("Gemma cached-pair RoPE requires Q/K [tokens, heads, dimension]")
    if (query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]
            or (query.shape[1], key.shape[1], query.shape[2]) not in ((16, 8, 256), (16, 2, 512))):
        raise ValueError("Gemma cached-pair RoPE requires the official sliding/global Q/K shapes")
    if positions.shape != (query.shape[0],) or positions.dtype is not torch.int64:
        raise ValueError("Gemma cached-pair RoPE positions must be int64 [tokens]")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != query.shape[-1]:
        raise ValueError("Gemma cached-pair RoPE requires a full-dimension cache")
    if any(value.dtype is not torch.bfloat16 for value in (query, key, cos_sin_cache)):
        raise ValueError("Gemma cached-pair RoPE requires BF16 Q/K/cache")
    if any(value.device != query.device or not value.is_contiguous()
           for value in (query, key, positions, cos_sin_cache)):
        raise ValueError("Gemma cached-pair RoPE requires contiguous tensors on one device")
    if not query.is_cuda or not is_sm100(query.device):
        raise RuntimeError("Gemma cached-pair RoPE supports only B200/SM100")
    if type(inverse) is not bool or block not in (256, 512, 1024):
        raise ValueError("Gemma cached-pair RoPE requires boolean inverse and block 256/512/1024")
    output_query, output_key = torch.empty_like(query), torch.empty_like(key)
    pairs = (query.numel() + key.numel()) // 2
    if pairs:
        with torch.cuda.device(query.device):
            _cached_pair_kernel[(triton.cdiv(pairs, block),)](
                query, key, positions, cos_sin_cache, output_query, output_key, pairs,
                query.shape[1], key.shape[1], query.shape[2], inverse, block,
                num_warps=4, num_stages=1, enable_fp_fusion=True,
            )
    return output_query, output_key


__all__ = ["gemma4_rope_cached_pair"]
