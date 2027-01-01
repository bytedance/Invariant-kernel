# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared partial-NeoX RoPE input VJP kernel for Qwen3.5 and Qwen3.8."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens"])
def _partial_neox_rope_vjp_kernel(
    dq_ptr,
    dk_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    tokens,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    NEED_Q: tl.constexpr,
    NEED_K: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
    REPEAT_HALF_FREQ: tl.constexpr,
) -> None:
    """Partial-NeoX RoPE input VJP with exact native BF16 cast boundaries.

    ``REPEAT_HALF_FREQ=False`` (Qwen3.5) indexes full ``[T, ROTARY_DIM]`` tables
    with ``cos[col]`` and ``sin[(col + half) % ROTARY_DIM]`` so unequal halves
    match generic autograd. ``REPEAT_HALF_FREQ=True`` (Qwen3.8 QSA) indexes
    ``col % (ROTARY_DIM // 2)`` across repeated half-frequency tables.
    """
    group = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS_PER_BLOCK).to(tl.int64)
    col = tl.arange(0, HEAD_DIM)
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    q_blocks = (tokens_i64 * Q_HEADS + HEADS_PER_BLOCK - 1) // HEADS_PER_BLOCK
    if NEED_Q and NEED_K:
        if group < q_blocks:
            linear = group * HEADS_PER_BLOCK + head
            token = linear // Q_HEADS
            grad = dq_ptr + linear[:, None] * HEAD_DIM
            output = out_q_ptr + linear[:, None] * HEAD_DIM
            valid = linear < tokens_i64 * Q_HEADS
        else:
            linear = (group - q_blocks) * HEADS_PER_BLOCK + head
            token = linear // K_HEADS
            grad = dk_ptr + linear[:, None] * HEAD_DIM
            output = out_k_ptr + linear[:, None] * HEAD_DIM
            valid = linear < tokens_i64 * K_HEADS
    elif NEED_Q:
        linear = group * HEADS_PER_BLOCK + head
        token = linear // Q_HEADS
        grad = dq_ptr + linear[:, None] * HEAD_DIM
        output = out_q_ptr + linear[:, None] * HEAD_DIM
        valid = linear < tokens_i64 * Q_HEADS
    else:
        linear = group * HEADS_PER_BLOCK + head
        token = linear // K_HEADS
        grad = dk_ptr + linear[:, None] * HEAD_DIM
        output = out_k_ptr + linear[:, None] * HEAD_DIM
        valid = linear < tokens_i64 * K_HEADS

    half_rotary: tl.constexpr = ROTARY_DIM // 2
    rot_mask = valid[:, None] & (col[None, :] < ROTARY_DIM)
    dy = tl.load(grad + col[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    partner = (col + half_rotary) % ROTARY_DIM
    cross_dy = tl.load(grad + partner[None, :], mask=rot_mask, other=0.0).to(tl.float32)
    if REPEAT_HALF_FREQ:
        half_col = col % half_rotary
        c = tl.load(
            cos_ptr + token[:, None] * ROTARY_DIM + half_col[None, :],
            mask=rot_mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + token[:, None] * ROTARY_DIM + half_col[None, :],
            mask=rot_mask,
            other=0.0,
        ).to(tl.float32)
    else:
        c = tl.load(
            cos_ptr + token[:, None] * ROTARY_DIM + col[None, :],
            mask=rot_mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + token[:, None] * ROTARY_DIM + partner[None, :],
            mask=rot_mask,
            other=0.0,
        ).to(tl.float32)

    # Autograd returns each multiply's derivative through its own BF16->FP32
    # cast before the two branches meet at the rotary slice.
    own = (dy * c).to(tl.bfloat16).to(tl.float32)
    cross = (cross_dy * s).to(tl.bfloat16).to(tl.float32)
    cross = tl.where(col[None, :] < half_rotary, cross, -cross)
    rotated = (own + cross).to(tl.bfloat16).to(tl.float32)
    result = tl.where(col[None, :] < ROTARY_DIM, rotated, dy)
    # Zero-padded rotary/tail slice additions canonicalize -0.0 -> +0.0.
    result = tl.where(result == 0.0, 0.0, result)
    tl.store(output + col[None, :], result.to(tl.bfloat16), mask=valid[:, None])


def launch_partial_neox_rope_vjp(
    dq: torch.Tensor,
    dk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_heads: int,
    k_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    need_q: bool = True,
    need_k: bool = True,
    repeat_half_freq: bool = False,
    heads_per_block: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Launch unified partial-NeoX RoPE input VJP over contiguous BF16 Q/K tensors."""
    tokens = int(dq.shape[0])
    out_q = torch.empty_like(dq) if need_q else None
    out_k = torch.empty_like(dk) if need_k else None
    if tokens == 0 or not (need_q or need_k):
        return out_q, out_k
    if heads_per_block is None:
        heads_per_block = 4 if (need_q and need_k) else (16 if need_q else 8)
    total_blocks = (
        (triton.cdiv(tokens * q_heads, heads_per_block) if need_q else 0)
        + (triton.cdiv(tokens * k_heads, heads_per_block) if need_k else 0)
    )
    if total_blocks > 0:
        with torch.cuda.device(dq.device):
            _partial_neox_rope_vjp_kernel[(total_blocks,)](
                dq,
                dk,
                cos,
                sin,
                out_q if out_q is not None else dq,
                out_k if out_k is not None else dk,
                tokens,
                Q_HEADS=q_heads,
                K_HEADS=k_heads,
                HEAD_DIM=head_dim,
                ROTARY_DIM=rotary_dim,
                NEED_Q=bool(need_q),
                NEED_K=bool(need_k),
                HEADS_PER_BLOCK=heads_per_block,
                REPEAT_HALF_FREQ=bool(repeat_half_freq),
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out_q, out_k


@triton.jit(do_not_specialize=["tokens"])
def _interleaved_rope_tables_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    tokens,
    x_token_stride,
    x_head_stride,
    cos_token_stride,
    out_token_stride,
    out_head_stride,
    HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    INVERSE: tl.constexpr,
) -> None:
    """Batch-invariant interleaved-in -> rotate-half-out RoPE (forward and inverse VJP)."""
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    if token >= tokens or head >= HEADS:
        return
    h = tl.arange(0, HALF_DIM)
    c = tl.load(cos_ptr + token * cos_token_stride + h).to(tl.float32)
    s = tl.load(sin_ptr + token * cos_token_stride + h).to(tl.float32)
    x_base = x_ptr + token * x_token_stride + head * x_head_stride
    o_base = out_ptr + token * out_token_stride + head * out_head_stride
    if not INVERSE:
        even = tl.load(x_base + 2 * h).to(tl.float32)
        odd = tl.load(x_base + 2 * h + 1).to(tl.float32)
        o0 = even * c - odd * s
        o1 = odd * c + even * s
        tl.store(o_base + h, o0)
        tl.store(o_base + HALF_DIM + h, o1)
    else:
        g0 = tl.load(x_base + h).to(tl.float32)
        g1 = tl.load(x_base + HALF_DIM + h).to(tl.float32)
        dx_even = g0 * c + g1 * s
        dx_odd = g1 * c - g0 * s
        tl.store(o_base + 2 * h, dx_even)
        tl.store(o_base + 2 * h + 1, dx_odd)


def launch_interleaved_rope_tables(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply ``0-ULP`` interleaved-in -> rotate-half-out RoPE (or inverse VJP) on ``[T, H, D]``."""
    tokens, heads, dim = (int(d) for d in x.shape)
    half = dim // 2
    if half <= 0 or (half & (half - 1)) != 0 or (dim % 2) != 0:
        raise ValueError(
            f"launch_interleaved_rope_tables requires even power-of-two head_dim, got {dim}"
        )
    if cos.ndim < 2 or sin.shape != cos.shape:
        raise ValueError(
            f"launch_interleaved_rope_tables requires matching >=2D cos/sin, "
            f"got cos={tuple(cos.shape)} sin={tuple(sin.shape)}"
        )
    table_width = int(cos.shape[-1])
    if table_width not in (half, dim) or math.prod(cos.shape[:-1]) != tokens:
        raise ValueError(
            f"launch_interleaved_rope_tables expects cos/sin width in ({half}, {dim}) with "
            f"{tokens} leading tokens, got cos={tuple(cos.shape)}"
        )
    xc = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(xc)
    if tokens == 0 or heads == 0:
        return out
    cc = cos.reshape(tokens, table_width).contiguous()
    sc = sin.reshape(tokens, table_width).contiguous()
    with torch.cuda.device(xc.device):
        _interleaved_rope_tables_kernel[(tokens, heads)](
            xc,
            cc,
            sc,
            out,
            tokens,
            xc.stride(0),
            xc.stride(1),
            cc.stride(0),
            out.stride(0),
            out.stride(1),
            HEADS=heads,
            HALF_DIM=half,
            INVERSE=bool(inverse),
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "_interleaved_rope_tables_kernel",
    "_partial_neox_rope_vjp_kernel",
    "launch_interleaved_rope_tables",
    "launch_partial_neox_rope_vjp",
]
