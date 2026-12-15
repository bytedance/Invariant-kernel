# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP batch-invariant RMSNorm and fused residual-add + RMSNorm operators."""

from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.kernels.common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    sm100_fused_add_rms_norm_forward,
    sm100_rms_norm_backward,
    sm100_rms_norm_forward,
)
from invariant_kernel.ops._validation import _require_sm100_cuda


def _validate_rms_norm_inputs(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    op_name: str,
) -> int:
    _require_sm100_cuda(x, op_name)
    if x.ndim < 1:
        raise ValueError(f"{op_name} requires at least 1D x [..., D], got shape {tuple(x.shape)}")
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name} requires x in torch.bfloat16, got {x.dtype}")
    width = int(x.shape[-1])
    if width not in SM100_RMS_NORM_WIDTHS:
        raise ValueError(
            f"{op_name} width D={width} is unsupported; expected one of "
            f"SM100_RMS_NORM_WIDTHS={SM100_RMS_NORM_WIDTHS}"
        )
    if weight is not None:
        if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (width,):
            raise ValueError(
                f"{op_name} expects 1D weight of shape ({width},) or None, "
                f"got {getattr(weight, 'shape', type(weight))}"
            )
        if weight.device != x.device:
            raise ValueError(f"{op_name} device mismatch: x={x.device}, weight={weight.device}")
        if weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"{op_name} requires weight in bfloat16 or float32, got {weight.dtype}"
            )
    return width


def _wire_weight_bf16(weight: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if weight is None:
        return None
    if weight.dtype is torch.bfloat16 and weight.device == device and weight.is_contiguous():
        return weight
    return weight.to(device=device, dtype=torch.bfloat16).contiguous()


class _RmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        zero_centered: bool,
    ) -> torch.Tensor:
        wire_w = _wire_weight_bf16(weight, x.device)
        out = sm100_rms_norm_forward(
            x,
            wire_w,
            float(eps),
            zero_centered=zero_centered,
            use_rsqrt=True,
            use_gemma_sum=True,
        )
        ctx.has_weight = weight is not None
        if weight is not None:
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(x)
        ctx.eps = float(eps)
        ctx.zero_centered = bool(zero_centered)
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        if ctx.has_weight:
            x, weight = ctx.saved_tensors
        else:
            (x,) = ctx.saved_tensors
            weight = None
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.has_weight and ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None
        grad = grad_output if grad_output.dtype is x.dtype else grad_output.to(x.dtype)
        dx, dw = sm100_rms_norm_backward(
            x,
            grad,
            weight,
            ctx.eps,
            needs_input_grad=need_x,
            needs_weight_grad=need_w,
            zero_centered=ctx.zero_centered,
            round_weight_to_input=True,
            cast_dw_to_input_dtype=False,
        )
        return dx, dw, None, None


class _FusedAddRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        zero_centered: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        wire_w = _wire_weight_bf16(weight, x.device)
        normed, added = sm100_fused_add_rms_norm_forward(
            x,
            residual,
            wire_w,
            float(eps),
            zero_centered=zero_centered,
            use_rsqrt=True,
            use_gemma_sum=True,
        )
        ctx.has_weight = weight is not None
        if weight is not None:
            ctx.save_for_backward(added, weight)
        else:
            ctx.save_for_backward(added)
        ctx.eps = float(eps)
        ctx.zero_centered = bool(zero_centered)
        return normed, added

    @staticmethod
    def backward(
        ctx: Any,
        grad_normed: torch.Tensor | None,
        grad_added: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        if ctx.has_weight:
            added, weight = ctx.saved_tensors
        else:
            (added,) = ctx.saved_tensors
            weight = None
        need_x = bool(ctx.needs_input_grad[0])
        need_res = bool(ctx.needs_input_grad[1])
        need_w = bool(ctx.has_weight and ctx.needs_input_grad[2])
        need_in = need_x or need_res
        if not (need_in or need_w):
            return None, None, None, None, None

        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if grad_normed is not None:
            grad_n = grad_normed if grad_normed.dtype is added.dtype else grad_normed.to(added.dtype)
            dx, dw = sm100_rms_norm_backward(
                added,
                grad_n,
                weight,
                ctx.eps,
                needs_input_grad=need_in,
                needs_weight_grad=need_w,
                zero_centered=ctx.zero_centered,
                round_weight_to_input=True,
                cast_dw_to_input_dtype=False,
            )
        elif need_w and weight is not None:
            dw = torch.zeros_like(weight)

        if need_in and grad_added is not None:
            grad_a = grad_added if grad_added.dtype is added.dtype else grad_added.to(added.dtype)
            if dx is not None:
                dx.add_(grad_a)
            else:
                dx = grad_a

        dx_out = dx if need_x else None
        dres_out = (dx.clone() if (need_x and need_res and dx is not None) else dx) if need_res else None
        return dx_out, dres_out, dw, None, None


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Batch-invariant SM100 RMSNorm with CuTe DSL / 2-stage split-M backward.

    Executes fixed-tree intra-row FP32 reduction (8x256 or multi-tile 1024-wide slices),
    supporting contiguous tensors, uniform-row-stride views, and zero-copy 3D strided
    ``[T, H, D]`` views without ``.contiguous()`` packing copies. Forward is ``0-ULP``
    invariant across batch sizes and prefill/decode schedules.

    Args:
        x: Input activations ``[..., D]`` in ``torch.bfloat16`` on an SM100 CUDA device,
            where ``D`` is in ``SM100_RMS_NORM_WIDTHS = (256, 512, 2048, 2560, 2816, 6144)``.
        weight: Optional scale vector ``[D]`` in ``torch.bfloat16`` or ``torch.float32``,
            or ``None`` for unscaled RMSNorm.
        eps: Numerical stability epsilon added before ``rsqrt``.
        zero_centered: When ``True``, scales by ``(1.0 + weight)`` (Qwen/Gemma zero-centered
            convention); when ``False``, scales by ``weight``.

    Returns:
        Normalized tensor ``[..., D]`` in ``torch.bfloat16``. Autograd is supported for
        both ``x`` and ``weight``.
    """
    _validate_rms_norm_inputs(x, weight, op_name="rms_norm")
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or (weight is not None and weight.requires_grad)
    )
    if needs_grad:
        return _RmsNormFn.apply(x, weight, float(eps), bool(zero_centered))
    return sm100_rms_norm_forward(
        x,
        _wire_weight_bf16(weight, x.device),
        float(eps),
        zero_centered=bool(zero_centered),
        use_rsqrt=True,
        use_gemma_sum=True,
    )


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-invariant SM100 fused residual-add + RMSNorm.

    Computes ``residual_out = (x + residual).bfloat16()`` and
    ``normed = rms_norm(residual_out, weight, eps, zero_centered=zero_centered)`` in a
    single pass at exact ``0-ULP`` parity with unfused ``add + rms_norm``.

    Args:
        x: Sublayer output ``[..., D]`` in ``torch.bfloat16`` on an SM100 CUDA device,
            with ``D`` in ``SM100_RMS_NORM_WIDTHS``.
        residual: Residual stream ``[..., D]`` in ``torch.bfloat16`` matching ``x.shape``.
        weight: Optional scale vector ``[D]`` in ``torch.bfloat16`` or ``torch.float32``.
        eps: Numerical stability epsilon added before ``rsqrt``.
        zero_centered: When ``True``, applies ``(1.0 + weight)`` scaling.

    Returns:
        Tuple ``(normed, residual_out)`` of ``[..., D]`` ``torch.bfloat16`` tensors.
        Autograd is supported for ``x``, ``residual``, and ``weight``.
    """
    _validate_rms_norm_inputs(x, weight, op_name="fused_add_rms_norm")
    if not isinstance(residual, torch.Tensor) or residual.shape != x.shape:
        raise ValueError(
            f"fused_add_rms_norm requires residual matching x.shape={tuple(x.shape)}, "
            f"got {getattr(residual, 'shape', type(residual))}"
        )
    if residual.device != x.device or residual.dtype is not torch.bfloat16:
        raise ValueError(
            f"fused_add_rms_norm requires bfloat16 residual on {x.device}, "
            f"got device={residual.device} dtype={residual.dtype}"
        )
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or residual.requires_grad
        or (weight is not None and weight.requires_grad)
    )
    if needs_grad:
        return _FusedAddRmsNormFn.apply(x, residual, weight, float(eps), bool(zero_centered))
    return sm100_fused_add_rms_norm_forward(
        x,
        residual,
        _wire_weight_bf16(weight, x.device),
        float(eps),
        zero_centered=bool(zero_centered),
        use_rsqrt=True,
        use_gemma_sum=True,
    )


__all__ = [
    "SM100_RMS_NORM_WIDTHS",
    "fused_add_rms_norm",
    "rms_norm",
]
