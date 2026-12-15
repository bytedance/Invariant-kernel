# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused SM100 gather/epilogue backward pass for Gemma4 routed MoE.

Delegates the shared SM100 bitmatrix sort, fused QuACK epilogue, gathered weight
gradients, and coalesced 2D gather-combine core to
``kernels/common/moe/sm100_swiglu_backward.py`` with explicit ``act="geglu"``
(preserving ATen BF16 GeGLU rounding and ``enable_fp_fusion=False``).
"""

from __future__ import annotations

import torch

from ...common.arch import is_sm100
from ...common.moe.sm100_swiglu_backward import (
    _backward_from_sorted_state,
    _bitmatrix_moe_sort,
    _gather_droute_kernel,
    _route_vjp_indexed_kernel,
    _swiglu_route_vjp_impl,
)
from ...common.moe.triton_sort import sm100_cast_expert_weights_bf16
from .backward import _activation_into, _activation_vjp_inplace


@torch.no_grad()
def gemma4_moe_gather_backward(
    saved, needs, grad_output, ids, *, token_chunk=16384, direct_accumulation=True,
):
    """Chunked MoE backward with single-cast weights and fused SM100 kernels."""
    if not isinstance(token_chunk, int) or isinstance(token_chunk, bool) or token_chunk <= 0:
        raise ValueError("MoE token chunk must be a positive integer")
    if not any(needs):
        return (None,) * 4
    hidden, w13, w2, weights = saved
    if not hidden.is_cuda:
        raise ValueError("gather MoE derivative requires CUDA")
    tokens = hidden.shape[0]
    if not tokens:
        return tuple(
            torch.zeros_like(t) if need else None
            for t, need in zip(saved, needs, strict=True)
        )
    x_full = hidden.reshape(-1, hidden.shape[-1])
    if x_full.dtype != torch.bfloat16:
        raise ValueError("Gemma MoE VJP requires CUDA BF16 hidden states")
    if not is_sm100(x_full.device):
        raise ValueError("Gemma MoE VJP requires B200/SM100")

    with torch.cuda.device(x_full.device):
        w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
        if tokens <= token_chunk:
            return _swiglu_route_vjp_impl(
                x_full.contiguous(),
                w13_b,
                w2_b,
                weights,
                grad_output,
                ids,
                needs,
                hidden.shape,
                w13.dtype,
                w2.dtype,
                act="geglu",
                act_fwd_fn=_activation_into,
                act_bwd_inplace_fn=_activation_vjp_inplace,
            )

        dx = torch.empty_like(hidden) if needs[0] else None
        if direct_accumulation:
            dw13 = torch.empty_like(w13, dtype=torch.float32) if needs[1] else None
            dw2 = torch.empty_like(w2, dtype=torch.float32) if needs[2] else None
        else:
            dw13 = torch.zeros_like(w13, dtype=torch.float32) if needs[1] else None
            dw2 = torch.zeros_like(w2, dtype=torch.float32) if needs[2] else None
        dr = torch.empty_like(weights) if needs[3] else None

        for chunk_idx, start in enumerate(range(0, tokens, token_chunk)):
            end = min(start + token_chunk, tokens)
            rows = slice(start, end)
            chunk_hidden = hidden[rows]
            chunk_x = (
                chunk_hidden
                if (chunk_hidden.ndim == 2 and chunk_hidden.is_contiguous())
                else chunk_hidden.reshape(-1, chunk_hidden.shape[-1]).contiguous()
            )
            dx_slice = dx[rows] if (dx is not None and dx[rows].is_contiguous()) else None
            dr_slice = dr[rows] if (dr is not None and dr[rows].is_contiguous()) else None
            chunk = _swiglu_route_vjp_impl(
                chunk_x,
                w13_b,
                w2_b,
                weights[rows],
                grad_output[rows],
                ids[rows],
                needs,
                chunk_hidden.shape,
                torch.float32,
                torch.float32,
                (dw13, dw2),
                direct_accumulation=direct_accumulation,
                overwrite_accumulators=direct_accumulation and (chunk_idx == 0),
                dx_out=dx_slice,
                dr_out=dr_slice,
                act="geglu",
                act_fwd_fn=_activation_into,
                act_bwd_inplace_fn=_activation_vjp_inplace,
            )
            if dx is not None and chunk[0] is not dx_slice:
                dx[rows] = chunk[0]
            if dr is not None and chunk[3] is not dr_slice:
                dr[rows] = chunk[3]
            del chunk
        return (
            dx,
            None if dw13 is None else (dw13 if w13.dtype == torch.float32 else dw13.to(w13.dtype)),
            None if dw2 is None else (dw2 if w2.dtype == torch.float32 else dw2.to(w2.dtype)),
            dr,
        )


@torch.no_grad()
def gemma4_moe_gather_backward_from_state(
    state,
    grad_output,
    *,
    dw_dtype=torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run unchunked SM100 backward directly from forward_with_state outputs."""
    (
        hidden,
        w13,
        w2,
        weights,
        fc1,
        cu,
        rows,
        order,
        inverse,
        sorted_scores,
    ) = state
    if dw_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Gemma MoE state backward dw_dtype must be bfloat16 or float32")
    if not hidden.is_cuda:
        raise ValueError("gather MoE derivative requires CUDA")
    tokens = hidden.shape[0]
    if not tokens:
        return (
            torch.zeros_like(hidden),
            torch.zeros_like(w13, dtype=dw_dtype),
            torch.zeros_like(w2, dtype=dw_dtype),
            torch.zeros_like(weights),
        )
    if hidden.dtype != torch.bfloat16:
        raise ValueError("Gemma MoE VJP requires CUDA BF16 hidden states")
    if (
        grad_output.shape != hidden.shape
        or grad_output.dtype != hidden.dtype
        or grad_output.device != hidden.device
    ):
        raise ValueError(
            "Gemma MoE state backward grad_output must match hidden_states shape, dtype, and device"
        )
    if not is_sm100(hidden.device):
        raise ValueError("Gemma MoE VJP requires B200/SM100")
    x = (
        hidden
        if (hidden.ndim == 2 and hidden.is_contiguous())
        else hidden.reshape(tokens, -1).contiguous()
    )
    if x.shape[1] < 512 or (w13.shape[1] // 2) < 256 or x.shape[1] % 8 or (w13.shape[1] // 2) % 8:
        raise ValueError("Gemma MoE state backward requires Gemma 4 aligned dimensions")
    with torch.cuda.device(x.device):
        return _backward_from_sorted_state(
            x,
            w13,
            w2,
            grad_output,
            fc1,
            cu,
            rows,
            order,
            inverse,
            sorted_scores,
            weights.shape,
            weights.dtype,
            hidden.shape,
            (True, True, True, True),
            dw_dtype,
            dw_dtype,
            act="geglu",
        )


__all__ = [
    "_backward_from_sorted_state",
    "_bitmatrix_moe_sort",
    "_gather_droute_kernel",
    "_route_vjp_indexed_kernel",
    "gemma4_moe_gather_backward",
    "gemma4_moe_gather_backward_from_state",
]
