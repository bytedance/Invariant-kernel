# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Gemma 4 26B-A4B Neox RoPE arithmetic for rollout and training."""

from __future__ import annotations
from ...common.arch import is_sm100

import torch
import triton
import triton.language as tl


@triton.jit
def _gemma4_rope_kernel(
    input_ptr,
    output_ptr,
    positions_ptr,
    cache_ptr,
    input_token_stride,
    input_head_stride,
    output_token_stride,
    output_head_stride,
    cache_row_stride,
    HEAD_DIM: tl.constexpr,
    INVERSE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offsets = tl.arange(0, HEAD_DIM // 2)
    input_base = input_ptr + token * input_token_stride + head * input_head_stride
    output_base = output_ptr + token * output_token_stride + head * output_head_stride
    position = tl.load(positions_ptr + token).to(tl.int64)
    cache_base = cache_ptr + position * cache_row_stride

    x = tl.load(input_base + offsets).to(tl.float32)
    y = tl.load(input_base + HEAD_DIM // 2 + offsets).to(tl.float32)
    cos = tl.load(cache_base + offsets).to(tl.float32)
    sin = tl.load(cache_base + HEAD_DIM // 2 + offsets).to(tl.float32)
    if INVERSE:
        sin = -sin
    # Keep the same FP32 expression/order as the rollout-reference CUDA op.
    output_x = x * cos - y * sin
    output_y = y * cos + x * sin
    tl.store(output_base + offsets, output_x)
    tl.store(output_base + HEAD_DIM // 2 + offsets, output_y)


@triton.jit
def _gemma4_rope_pair_kernel(
    query_ptr,
    key_ptr,
    output_query_ptr,
    output_key_ptr,
    positions_ptr,
    cache_ptr,
    query_token_stride,
    query_head_stride,
    key_token_stride,
    key_head_stride,
    output_query_token_stride,
    output_query_head_stride,
    output_key_token_stride,
    output_key_head_stride,
    cache_row_stride,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INVERSE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    combined_head = tl.program_id(1).to(tl.int64)
    is_query = combined_head < QUERY_HEADS
    head = tl.where(is_query, combined_head, combined_head - QUERY_HEADS)
    offsets = tl.arange(0, HEAD_DIM // 2)
    query_input_base = (
        query_ptr + token * query_token_stride + head * query_head_stride
    )
    key_input_base = key_ptr + token * key_token_stride + head * key_head_stride
    input_base = tl.where(is_query, query_input_base, key_input_base)
    query_output_base = (
        output_query_ptr
        + token * output_query_token_stride
        + head * output_query_head_stride
    )
    key_output_base = (
        output_key_ptr
        + token * output_key_token_stride
        + head * output_key_head_stride
    )
    output_base = tl.where(is_query, query_output_base, key_output_base)
    position = tl.load(positions_ptr + token).to(tl.int64)
    cache_base = cache_ptr + position * cache_row_stride

    x = tl.load(input_base + offsets).to(tl.float32)
    y = tl.load(input_base + HEAD_DIM // 2 + offsets).to(tl.float32)
    cos = tl.load(cache_base + offsets).to(tl.float32)
    sin = tl.load(cache_base + HEAD_DIM // 2 + offsets).to(tl.float32)
    if INVERSE:
        sin = -sin
    output_x = x * cos - y * sin
    output_y = y * cos + x * sin
    tl.store(output_base + offsets, output_x)
    tl.store(output_base + HEAD_DIM // 2 + offsets, output_y)


def build_gemma4_rope_cache(
    *,
    head_dim: int,
    max_position_embeddings: int,
    base: float,
    partial_rotary_factor: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build the vLLM-compatible CPU-derived cos/sin cache."""
    if head_dim not in (256, 512):
        raise ValueError(f"unsupported Gemma 4 head dimension: {head_dim}")
    rotary_dim = int(head_dim * partial_rotary_factor)
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError(
            f"invalid Gemma 4 partial rotary dimension: {rotary_dim}"
        )
    inv_freq_rotary = 1.0 / (
        float(base)
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32)
            / head_dim
        )
    )
    inv_freq = torch.cat(
        (
            inv_freq_rotary,
            torch.zeros((head_dim - rotary_dim) // 2, dtype=torch.float32),
        )
    )
    positions = torch.arange(max_position_embeddings, dtype=torch.float32)
    frequencies = torch.einsum("i,j -> ij", positions, inv_freq)
    cache = torch.cat((frequencies.cos(), frequencies.sin()), dim=-1).to(dtype)
    return cache.to(device=device) if device is not None else cache


def _validate(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> None:
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("Gemma 4 RoPE requires Q/K [tokens, heads, head_dim]")
    if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        raise ValueError("Gemma 4 RoPE Q/K token and head dimensions must match")
    if query.shape[-1] not in (256, 512):
        raise ValueError("Gemma 4 RoPE requires head_dim 256 or 512")
    if query.dtype is not torch.bfloat16 or key.dtype is not query.dtype:
        raise ValueError("Gemma 4 RoPE requires BF16 Q/K")
    if positions.shape != (query.shape[0],) or positions.dtype is not torch.int64:
        raise ValueError("Gemma 4 RoPE positions must be int64 [tokens]")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != query.shape[-1]:
        raise ValueError("Gemma 4 RoPE cache has the wrong shape")
    if cos_sin_cache.dtype is not torch.bfloat16:
        raise ValueError("Gemma 4 RoPE cache must be BF16")
    tensors = (query, key, positions, cos_sin_cache)
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("Gemma 4 RoPE tensors must be on one device")
    if not query.is_cuda or not is_sm100(query.device):
        raise RuntimeError("Gemma 4 invariant RoPE supports only B200/SM100")
    if any(
        not tensor.is_contiguous()
        for tensor in (query, key, positions, cos_sin_cache)
    ):
        raise ValueError("Gemma 4 RoPE Q/K/positions/cache must be contiguous")


def _apply(
    value: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool,
) -> torch.Tensor:
    output = torch.empty_like(value)
    _gemma4_rope_kernel[(value.shape[0], value.shape[1])](
        value,
        output,
        positions,
        cos_sin_cache,
        value.stride(0),
        value.stride(1),
        output.stride(0),
        output.stride(1),
        cos_sin_cache.stride(0),
        HEAD_DIM=value.shape[-1],
        INVERSE=inverse,
        num_warps=4,
        num_stages=1,
    )
    return output


def _apply_pair(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    output_query = torch.empty_like(query)
    output_key = torch.empty_like(key)
    _gemma4_rope_pair_kernel[(query.shape[0], query.shape[1] + key.shape[1])](
        query,
        key,
        output_query,
        output_key,
        positions,
        cos_sin_cache,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        output_query.stride(0),
        output_query.stride(1),
        output_key.stride(0),
        output_key.stride(1),
        cos_sin_cache.stride(0),
        QUERY_HEADS=query.shape[1],
        HEAD_DIM=query.shape[-1],
        INVERSE=inverse,
        num_warps=4,
        num_stages=1,
    )
    return output_query, output_key


def gemma4_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate(query, key, positions, cos_sin_cache)
    return _apply_pair(query, key, positions, cos_sin_cache, inverse=False)


def gemma4_rope_apply(
    value: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply the shared arithmetic to one contiguous Q or K tensor."""
    _validate(value, value, positions, cos_sin_cache)
    return _apply(value, positions, cos_sin_cache, inverse=inverse)


def gemma4_rope_backward(
    grad_query: torch.Tensor,
    grad_key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate(grad_query, grad_key, positions, cos_sin_cache)
    return _apply_pair(
        grad_query,
        grad_key,
        positions,
        cos_sin_cache,
        inverse=True,
    )


__all__ = [
    "build_gemma4_rope_cache",
    "gemma4_rope_apply",
    "gemma4_rope_backward",
    "gemma4_rope_forward",
]
