# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared 0-ULP SM100 RMSNorm & Fused-Add RMSNorm autograd factories."""

from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.kernels.common.arch import is_sm100


def has_module_hooks(module: torch.nn.Module) -> bool:
    """Return True if ``module`` carries any forward or backward PyTorch hooks."""
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


def make_sm100_rms_norm_fns(
    *,
    zero_centered: bool,
    use_rsqrt: bool = True,
    use_gemma_sum: bool = False,
    error_prefix: str = "Invariant",
    required_widths: tuple[int, ...] = (),
) -> tuple[type[torch.autograd.Function], type[torch.autograd.Function]]:
    """Build parameterized ``(RMSNormFn, FusedAddRMSNormFn)`` autograd pairs."""
    req_widths = frozenset(required_widths)

    class _SM100RMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            ctx.save_for_backward(x, weight)
            ctx.eps = float(eps)
            if not x.is_cuda:
                xf = x.float()
                wf = (1.0 + weight.float()) if zero_centered else weight.float()
                y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps) * wf
                return y.to(x.dtype)
            if not is_sm100(x.device):
                raise RuntimeError(f"{error_prefix} invariant RMSNorm requires B200/SM100 CUDA")
            from invariant_kernel.kernels.common.rms_norm import (
                SM100_RMS_NORM_WIDTHS,
                sm100_rms_norm_forward,
            )

            width = int(x.shape[-1])
            wire_w = (
                weight
                if (
                    weight.dtype is torch.bfloat16
                    and weight.device == x.device
                    and weight.is_contiguous()
                )
                else weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
            )
            if width in SM100_RMS_NORM_WIDTHS:
                return sm100_rms_norm_forward(
                    x,
                    wire_w,
                    ctx.eps,
                    zero_centered=zero_centered,
                    use_rsqrt=use_rsqrt,
                    use_gemma_sum=use_gemma_sum,
                )
            if width in req_widths:
                raise RuntimeError(
                    f"{error_prefix} RMSNorm width D={width} is missing from "
                    f"SM100_RMS_NORM_WIDTHS={SM100_RMS_NORM_WIDTHS}"
                )
            xf = x.float()
            wf = (1.0 + wire_w.float()) if zero_centered else wire_w.float()
            y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps) * wf
            return y.to(x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor):
            x, weight = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            if not (need_x or need_w):
                return None, None, None
            if x.is_cuda and is_sm100(x.device):
                from invariant_kernel.kernels.common.rms_norm import (
                    SM100_RMS_NORM_WIDTHS,
                    sm100_rms_norm_backward,
                )

                width = int(x.shape[-1])
                if (
                    x.dtype is torch.bfloat16
                    and width in SM100_RMS_NORM_WIDTHS
                    and weight.device == x.device
                    and weight.dtype in (torch.float32, torch.bfloat16)
                ):
                    grad = grad_output if grad_output.dtype is x.dtype else grad_output.to(x.dtype)
                    dx, dw = sm100_rms_norm_backward(
                        x,
                        grad,
                        weight,
                        ctx.eps,
                        needs_input_grad=need_x,
                        needs_weight_grad=need_w,
                        zero_centered=zero_centered,
                        round_weight_to_input=False,
                        cast_dw_to_input_dtype=False,
                    )
                    return dx, dw, None

            with torch.enable_grad():
                xd = x.detach().float().requires_grad_(need_x)
                wd = weight.detach().float().requires_grad_(need_w)
                scale = (1.0 + wd) if zero_centered else wd
                y = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + ctx.eps) * scale
                inputs = [t for t in (xd, wd) if t.requires_grad]
                grads = torch.autograd.grad(y, inputs, grad_output.float()) if inputs else ()
            it = iter(grads)
            dx = next(it).to(x.dtype) if need_x else None
            dw = next(it).to(weight.dtype) if need_w else None
            return dx, dw, None

    class _SM100FusedAddRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            from invariant_kernel.kernels.common.rms_norm import (
                sm100_fused_add_rms_norm_forward,
            )

            ctx.set_materialize_grads(False)
            wire_w = (
                weight
                if (
                    weight.dtype is torch.bfloat16
                    and weight.device == x.device
                    and weight.is_contiguous()
                )
                else weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
            )
            normed, added = sm100_fused_add_rms_norm_forward(
                x,
                residual,
                wire_w,
                float(eps),
                zero_centered=zero_centered,
                use_rsqrt=use_rsqrt,
                use_gemma_sum=use_gemma_sum,
            )
            ctx.save_for_backward(added, weight)
            ctx.eps = float(eps)
            return normed, added

        @staticmethod
        def backward(
            ctx: Any,
            grad_normed: torch.Tensor | None,
            grad_added: torch.Tensor | None,
        ):
            added, weight = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_res = bool(ctx.needs_input_grad[1])
            need_w = bool(ctx.needs_input_grad[2])
            need_in = need_x or need_res
            if not (need_in or need_w):
                return None, None, None, None

            dx: torch.Tensor | None = None
            dw: torch.Tensor | None = None
            if grad_normed is not None:
                from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward

                grad_n = (
                    grad_normed if grad_normed.dtype is added.dtype else grad_normed.to(added.dtype)
                )
                dx, dw = sm100_rms_norm_backward(
                    added,
                    grad_n,
                    weight,
                    ctx.eps,
                    needs_input_grad=need_in,
                    needs_weight_grad=need_w,
                    zero_centered=zero_centered,
                    round_weight_to_input=False,
                    cast_dw_to_input_dtype=False,
                )
            elif need_w:
                dw = torch.zeros_like(weight)

            if need_in and grad_added is not None:
                grad_a = (
                    grad_added if grad_added.dtype is added.dtype else grad_added.to(added.dtype)
                )
                if dx is not None:
                    # dx is freshly allocated by sm100_rms_norm_backward (never aliased to grad_added).
                    dx.add_(grad_a)
                else:
                    dx = grad_a

            return (dx if need_x else None), (dx if need_res else None), dw, None

    return _SM100RMSNormFn, _SM100FusedAddRMSNormFn


__all__ = [
    "has_module_hooks",
    "make_sm100_rms_norm_fns",
]
