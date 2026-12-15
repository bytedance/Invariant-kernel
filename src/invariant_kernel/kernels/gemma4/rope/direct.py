# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma RoPE candidate without separate cache-pack or position launches.

The training adapter's cos/sin inputs already select each token's position and
may broadcast a single batch row ``[1, tokens, dim]`` across ``[batch, tokens,
heads, dim]``. Preserve the existing FP32 expression and its compiler fusion
policy. A backward-needed forward writes a private BF16 cache in the same
launch, so later mutation of the original cos/sin tensors cannot change
backward. Input and upstream-gradient tensors with unit trailing stride are
read directly without layout-packing copies.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...common.arch import is_sm100


@triton.jit
def _rope_rows_kernel(
    X, COS, SIN, CACHE, Y,
    N, TOKENS, HEADS: tl.constexpr, DIM: tl.constexpr,
    X_BATCH, X_TOKEN, X_HEAD,
    COS_BATCH, COS_TOKEN, COS_COL,
    SIN_BATCH, SIN_TOKEN, SIN_COL,
    X_CONTIG: tl.constexpr,
    COS_BROADCAST_BATCH: tl.constexpr,
    INVERSE: tl.constexpr, FROM_CACHE: tl.constexpr,
    SAVE_CACHE: tl.constexpr, BLOCK: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    half = DIM // 2
    column = pair % half
    row = pair // half
    token = row // HEADS
    head = row % HEADS
    valid = pair < N
    z64 = tl.zeros((), dtype=tl.int64)
    tokens_i64 = TOKENS + z64
    batch = token // tokens_i64
    position = token % tokens_i64

    out_base = row * DIM + column
    if X_CONTIG:
        in_base = out_base
    else:
        in_base = (
            batch * (X_BATCH + z64)
            + position * (X_TOKEN + z64)
            + head * (X_HEAD + z64)
            + column
        )
    x = tl.load(X + in_base, valid, 0).to(tl.float32)
    y = tl.load(X + in_base + half, valid, 0).to(tl.float32)

    cache_row = position if COS_BROADCAST_BATCH else token
    if FROM_CACHE:
        cos = tl.load(CACHE + cache_row * DIM + column, valid, 0).to(tl.float32)
        sin = tl.load(CACHE + cache_row * DIM + half + column, valid, 0).to(tl.float32)
    else:
        cos_b = z64 if COS_BROADCAST_BATCH else batch
        cos = tl.load(
            COS + cos_b * (COS_BATCH + z64) + position * (COS_TOKEN + z64) + column * (COS_COL + z64),
            valid, 0,
        ).to(tl.float32)
        sin = tl.load(
            SIN + cos_b * (SIN_BATCH + z64) + position * (SIN_TOKEN + z64) + column * (SIN_COL + z64),
            valid, 0,
        ).to(tl.float32)
        if SAVE_CACHE:
            if COS_BROADCAST_BATCH:
                save = valid & (batch == 0) & (head == 0)
            else:
                save = valid & (head == 0)
            tl.store(CACHE + cache_row * DIM + column, cos, save)
            tl.store(CACHE + cache_row * DIM + half + column, sin, save)
    if INVERSE:
        sin = -sin
    # Same expression and enable_fp_fusion=True as the inherited shared kernel.
    output_x = x * cos - y * sin
    output_y = y * cos + x * sin
    tl.store(Y + out_base, output_x, valid)
    tl.store(Y + out_base + half, output_y, valid)


def _validate(value, cos, sin):
    if value.ndim != 4 or value.shape[-1] not in (256, 512):
        raise ValueError("Gemma direct RoPE requires [batch, tokens, heads, 256|512]")
    if cos.shape != (value.shape[0], value.shape[1], value.shape[-1]) or sin.shape != cos.shape:
        raise ValueError("Gemma direct RoPE requires per-token full-dimension cos/sin")
    if any(t.dtype is not torch.bfloat16 or t.device != value.device for t in (value, cos, sin)):
        raise ValueError("Gemma direct RoPE requires matching BF16 tensors on one device")
    if not is_sm100(value.device):
        raise RuntimeError("Gemma direct RoPE requires B200/SM100")


def _is_batch_broadcast(value, cos, sin):
    return (
        value.shape[0] > 1
        and cos.stride(0) == 0
        and sin.stride(0) == 0
    )


def _launch(value, cos, sin, cache, *, inverse, block, broadcast_batch=False):
    if value.stride(-1) != 1 or any(s < 0 for s in value.stride()):
        value = value.contiguous()
    x_contig = value.is_contiguous()
    output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    batch, tokens, heads, dim = value.shape
    pairs = value.numel() // 2
    if pairs:
        from_cache = cos is None
        cos_broadcast = broadcast_batch if from_cache else _is_batch_broadcast(value, cos, sin)
        x_strides = value.stride()[:3]
        cos_strides = (0, 0, 0) if from_cache else cos.stride()
        sin_strides = (0, 0, 0) if from_cache else sin.stride()
        with torch.cuda.device(value.device):
            _rope_rows_kernel[(triton.cdiv(pairs, block),)](
                value, cos, sin, cache, output, pairs, tokens, heads, dim,
                *x_strides, *cos_strides, *sin_strides,
                x_contig, cos_broadcast, inverse, from_cache,
                not from_cache and cache is not None, block,
                num_warps=4, num_stages=1, enable_fp_fusion=True,
            )
    return output


class _DirectRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, cos, sin, block):
        broadcast_batch = _is_batch_broadcast(value, cos, sin)
        cache_rows = value.shape[1] if broadcast_batch else value.shape[0] * value.shape[1]
        cache = (
            torch.empty((cache_rows, value.shape[-1]), dtype=value.dtype, device=value.device)
            if ctx.needs_input_grad[0]
            else None
        )
        output = _launch(
            value, cos, sin, cache, inverse=False, block=block, broadcast_batch=broadcast_batch
        )
        ctx.save_for_backward(cache)
        ctx.block = block
        ctx.broadcast_batch = broadcast_batch
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (cache,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        return (
            _launch(
                grad_output,
                None,
                None,
                cache,
                inverse=True,
                block=ctx.block,
                broadcast_batch=ctx.broadcast_batch,
            ),
            None,
            None,
            None,
        )


def gemma4_rope_direct(value, cos, sin, *, block=1024):
    """Apply the existing RoPE arithmetic to already-positioned HF cos/sin.

    Cos/sin gradients intentionally remain absent, matching the inherited
    training adapter. Inputs are never modified. No vLLM cache is constructed
    here, and the value projection must never be passed to this Q/K operation.
    """
    _validate(value, cos, sin)
    if block not in (128, 256, 512, 1024):
        raise ValueError("Gemma direct RoPE block must be 128, 256, 512 or 1024")
    if not torch.is_grad_enabled():
        return _launch(value, cos, sin, None, inverse=False, block=block)
    return _DirectRoPE.apply(value, cos, sin, block)


__all__ = ["gemma4_rope_direct"]
