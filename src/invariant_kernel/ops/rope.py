# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP Rotary Position Embedding operators (NeoX full/partial and interleaved tables)."""

from __future__ import annotations

import math
from typing import Any

import torch

from invariant_kernel.kernels.common.rope_backward import (
    launch_interleaved_rope_tables,
    launch_partial_neox_rope_vjp,
)
from invariant_kernel.kernels.qwen35.norm_rope import neox_qk_rope_forward
from invariant_kernel.ops._validation import _require_sm100_cuda


class _NeoxQkRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rotary_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape, k_shape = q.shape, k.shape
        head_dim = int(q_shape[-1])
        q_heads = int(q_shape[-2])
        k_heads = int(k_shape[-2])
        tokens = math.prod(q_shape[:-2])
        q_3d = q.reshape(tokens, q_heads, head_dim)
        k_3d = k.reshape(tokens, k_heads, head_dim)
        cos_bf16 = cos.reshape(tokens, rotary_dim).to(torch.bfloat16).contiguous()
        sin_bf16 = sin.reshape(tokens, rotary_dim).to(torch.bfloat16).contiguous()
        q_out, k_out = neox_qk_rope_forward(
            q_3d, k_3d, cos_bf16, sin_bf16, rotary_dim=rotary_dim
        )
        ctx.save_for_backward(cos_bf16, sin_bf16)
        ctx.q_shape = q_shape
        ctx.k_shape = k_shape
        ctx.q_heads = q_heads
        ctx.k_heads = k_heads
        ctx.head_dim = head_dim
        ctx.rotary_dim = int(rotary_dim)
        return q_out.view(q_shape), k_out.view(k_shape)

    @staticmethod
    def backward(
        ctx: Any,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        need_q = bool(ctx.needs_input_grad[0] and grad_q is not None)
        need_k = bool(ctx.needs_input_grad[1] and grad_k is not None)
        if not (need_q or need_k):
            return None, None, None, None, None
        cos_bf16, sin_bf16 = ctx.saved_tensors
        tokens = int(cos_bf16.shape[0])
        if tokens == 0 or (ctx.q_heads == 0 and ctx.k_heads == 0):
            return (
                torch.empty(ctx.q_shape, dtype=grad_q.dtype, device=cos_bf16.device) if need_q else None,
                torch.empty(ctx.k_shape, dtype=grad_k.dtype, device=cos_bf16.device) if need_k else None,
                None,
                None,
                None,
            )
        dq_3d = (
            grad_q.reshape(tokens, ctx.q_heads, ctx.head_dim).to(torch.bfloat16).contiguous()
            if need_q
            else torch.empty((tokens, ctx.q_heads, ctx.head_dim), dtype=torch.bfloat16, device=cos_bf16.device)
        )
        dk_3d = (
            grad_k.reshape(tokens, ctx.k_heads, ctx.head_dim).to(torch.bfloat16).contiguous()
            if need_k
            else torch.empty((tokens, ctx.k_heads, ctx.head_dim), dtype=torch.bfloat16, device=cos_bf16.device)
        )
        with torch.cuda.device(cos_bf16.device):
            out_q, out_k = launch_partial_neox_rope_vjp(
                dq_3d,
                dk_3d,
                cos_bf16,
                sin_bf16,
                q_heads=ctx.q_heads,
                k_heads=ctx.k_heads,
                head_dim=ctx.head_dim,
                rotary_dim=ctx.rotary_dim,
                need_q=need_q,
                need_k=need_k,
                repeat_half_freq=False,
            )
        return (
            out_q.view(ctx.q_shape) if (need_q and out_q is not None) else None,
            out_k.view(ctx.k_shape) if (need_k and out_k is not None) else None,
            None,
            None,
            None,
        )


def neox_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-invariant SM100 full or partial split-half (NeoX) Q/K RoPE.

    Accepts leading batch/sequence dimensions ``[..., Hq, D]`` and ``[..., Hk, D]`` with
    per-token position-selected ``cos, sin [..., rotary_dim]`` (``rotary_dim <= D``,
    ``D`` power of 2, ``rotary_dim`` even) and executes exact FP32 rotation with BF16
    I/O and SM100 Triton input VJP backward.

    Args:
        q: Query tensor ``[..., Hq, D]`` in ``torch.bfloat16`` on SM100 CUDA.
        k: Key tensor ``[..., Hk, D]`` in ``torch.bfloat16`` matching ``q.shape[:-2]`` and ``D``.
        cos: Cosine table ``[..., rotary_dim]`` in ``torch.bfloat16`` or ``torch.float32``.
        sin: Sine table ``[..., rotary_dim]`` matching ``cos.shape``.
        rotary_dim: Optional explicit rotary width (defaults to ``cos.shape[-1]``).

    Returns:
        Tuple ``(q_rot, k_rot)`` matching ``q.shape`` and ``k.shape`` in ``torch.bfloat16``.
    """
    _require_sm100_cuda(q, "neox_qk_rope")
    if q.ndim < 3 or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            f"neox_qk_rope expects matched >=3D Q [..., Hq, D] and K [..., Hk, D], "
            f"got q={tuple(q.shape)} k={tuple(k.shape)}"
        )
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16 or k.device != q.device:
        raise ValueError("neox_qk_rope requires same-device bfloat16 Q and K")
    if cos.ndim < 2 or cos.device != q.device or sin.device != q.device or cos.shape != sin.shape:
        raise ValueError("neox_qk_rope requires matching >=2D cos/sin on q.device")
    if torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad):
        raise RuntimeError("neox_qk_rope does not differentiate with respect to cos/sin")
    r_dim = int(cos.shape[-1]) if rotary_dim is None else int(rotary_dim)
    head_dim = int(q.shape[-1])
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"neox_qk_rope requires power-of-two head_dim, got {head_dim}")
    if r_dim <= 0 or (r_dim % 2) != 0 or r_dim > head_dim:
        raise ValueError(f"neox_qk_rope requires even 0 < rotary_dim <= {head_dim}, got {r_dim}")
    lead_shape = q.shape[:-2]
    tokens = math.prod(lead_shape)
    if int(cos.shape[-1]) != r_dim or not (
        cos.shape[:-1] == lead_shape or (cos.ndim == 2 and int(cos.shape[0]) == tokens)
    ):
        raise ValueError(
            f"neox_qk_rope expects cos/sin shape {(*lead_shape, r_dim)} or ({tokens}, {r_dim}), "
            f"got {tuple(cos.shape)}"
        )

    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _NeoxQkRopeFn.apply(q, k, cos, sin, r_dim)

    q_3d = q.reshape(tokens, int(q.shape[-2]), head_dim)
    k_3d = k.reshape(tokens, int(k.shape[-2]), head_dim)
    q_out, k_out = neox_qk_rope_forward(q_3d, k_3d, cos, sin, rotary_dim=r_dim)
    return q_out.view(q.shape), k_out.view(k.shape)


class _InterleavedQkRopeTablesFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape, k_shape = q.shape, k.shape
        dim = int(q_shape[-1])
        q_heads = int(q_shape[-2])
        k_heads = int(k_shape[-2])
        tokens = math.prod(q_shape[:-2])
        table_width = int(cos.shape[-1])
        cos_2d = cos.reshape(tokens, table_width).contiguous()
        sin_2d = sin.reshape(tokens, table_width).contiguous()
        q_out = launch_interleaved_rope_tables(
            q.reshape(tokens, q_heads, dim), cos_2d, sin_2d, inverse=False
        )
        k_out = launch_interleaved_rope_tables(
            k.reshape(tokens, k_heads, dim), cos_2d, sin_2d, inverse=False
        )
        ctx.save_for_backward(cos_2d, sin_2d)
        ctx.q_shape = q_shape
        ctx.k_shape = k_shape
        ctx.q_heads = q_heads
        ctx.k_heads = k_heads
        ctx.dim = dim
        return q_out.view(q_shape), k_out.view(k_shape)

    @staticmethod
    def backward(
        ctx: Any,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        need_q = bool(ctx.needs_input_grad[0] and grad_q is not None)
        need_k = bool(ctx.needs_input_grad[1] and grad_k is not None)
        if not (need_q or need_k):
            return None, None, None, None
        cos_2d, sin_2d = ctx.saved_tensors
        tokens = int(cos_2d.shape[0])
        with torch.cuda.device(cos_2d.device):
            dq = (
                launch_interleaved_rope_tables(
                    grad_q.reshape(tokens, ctx.q_heads, ctx.dim), cos_2d, sin_2d, inverse=True
                ).view(ctx.q_shape)
                if need_q
                else None
            )
            dk = (
                launch_interleaved_rope_tables(
                    grad_k.reshape(tokens, ctx.k_heads, ctx.dim), cos_2d, sin_2d, inverse=True
                ).view(ctx.k_shape)
                if need_k
                else None
            )
        return dq, dk, None, None


def interleaved_qk_rope_tables(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-invariant SM100 interleaved-in -> rotate-half-out Q/K RoPE from position-selected tables.

    Matches HF / VeOmni ``rope/interleave`` semantics: reads adjacent ``(even, odd)`` pairs
    from ``q`` and ``k``, rotates with the first half of ``cos, sin`` (``cat(freqs, freqs)``
    or ``D//2`` tables), and writes rotate-half layout ``cat(even*cos - odd*sin, odd*cos + even*sin)``.

    Args:
        q: Query tensor ``[..., Hq, D]`` in ``torch.bfloat16`` or ``torch.float32`` on SM100 CUDA.
        k: Key tensor ``[..., Hk, D]`` matching ``q.shape[:-2]``, ``D``, dtype, and device.
        cos: Position-selected cosine table ``[..., D]`` (or ``[..., D//2]``).
        sin: Position-selected sine table matching ``cos.shape``.

    Returns:
        Tuple ``(q_rot, k_rot)`` matching ``q.shape`` and ``k.shape``. Autograd is supported for Q/K.
    """
    _require_sm100_cuda(q, "interleaved_qk_rope_tables")
    if q.ndim < 3 or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            f"interleaved_qk_rope_tables expects matched >=3D Q [..., Hq, D] and K [..., Hk, D], "
            f"got q={tuple(q.shape)} k={tuple(k.shape)}"
        )
    if q.dtype not in (torch.bfloat16, torch.float32) or k.dtype != q.dtype or k.device != q.device:
        raise ValueError("interleaved_qk_rope_tables requires matched bfloat16/float32 Q and K")
    if cos.ndim < 2 or cos.device != q.device or sin.device != q.device or cos.shape != sin.shape:
        raise ValueError("interleaved_qk_rope_tables requires matching >=2D cos/sin on q.device")
    if torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad):
        raise RuntimeError(
            "interleaved_qk_rope_tables does not differentiate with respect to cos/sin"
        )
    dim = int(q.shape[-1])
    half = dim // 2
    if dim <= 0 or (dim % 2) != 0 or (half & (half - 1)) != 0:
        raise ValueError(
            f"interleaved_qk_rope_tables requires even power-of-two head_dim, got {dim}"
        )
    lead_shape = q.shape[:-2]
    tokens = math.prod(lead_shape)
    table_width = int(cos.shape[-1])
    if table_width not in (half, dim) or not (
        cos.shape[:-1] == lead_shape or (cos.ndim == 2 and int(cos.shape[0]) == tokens)
    ):
        raise ValueError(
            f"interleaved_qk_rope_tables expects cos/sin shape {(*lead_shape, half)}/{(*lead_shape, dim)} "
            f"or ({tokens}, {half}|{dim}), got shape={tuple(cos.shape)}"
        )
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _InterleavedQkRopeTablesFn.apply(q, k, cos, sin)
    q_out = launch_interleaved_rope_tables(
        q.reshape(tokens, int(q.shape[-2]), dim), cos, sin, inverse=False
    )
    k_out = launch_interleaved_rope_tables(
        k.reshape(tokens, int(k.shape[-2]), dim), cos, sin, inverse=False
    )
    return q_out.view(q.shape), k_out.view(k.shape)


__all__ = [
    "interleaved_qk_rope_tables",
    "neox_qk_rope",
]
