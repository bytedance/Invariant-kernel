# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared controlled-provider linear for the three models' scoring heads.

An MMA atom is invariant to the batch height and the output width, and a GEMM
performs no reduction across the batch, so a linear only loses bitwise
invariance when the atom's K changes or the implementation takes a CTA-level
split-K. cuBLAS chooses among such kernels by heuristics this repository cannot
observe or pin, so no forward linear may call it. Each model owns its device
kernel; this module owns the one autograd wrapper they share.

Backward invariance is not required, so the VJP stays on the ordinary matmuls.
The per-model module installers (``qwen3_5.modeling._SharedLinear`` and
``gemma4.invariant_linear._InvariantLinear``) still carry their own extra
semantics — row gathering and shape censuses — and remain candidates for
consolidation onto this wrapper.
"""

from __future__ import annotations

from typing import Callable

import torch

LinearForward = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class ControlledLinear(torch.autograd.Function):
    """Model-supplied controlled forward with standard linear dgrad/wgrad."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        forward: LinearForward,
        allow_cpu_reference: bool,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1]).contiguous()
        ctx.save_for_backward(flat, weight)
        ctx.input_shape = shape
        if not flat.is_cuda:
            if not allow_cpu_reference:
                raise RuntimeError(
                    "the controlled linear provider requires B200/SM100 CUDA; "
                    "the CPU reference is test-only"
                )
            output = torch.nn.functional.linear(flat, weight)
        else:
            # A future policy may keep an FP32 master Parameter; the forward
            # contract is the checkpoint's BF16 byte representation.
            output = forward(
                flat,
                weight.to(device=flat.device, dtype=flat.dtype).contiguous(),
            )
        return output.view(*shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat, weight = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            forward_weight = weight.to(device=flat.device, dtype=flat.dtype).contiguous()
            grad_input = torch.mm(grad_2d, forward_weight).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad_2d.transpose(0, 1), flat)
            # Preserve the derivative of FP32-master -> BF16 materialization.
            grad_weight = grad_weight.to(flat.dtype).to(weight.dtype)
        return grad_input, grad_weight, None, None


def controlled_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    forward: LinearForward,
    *,
    allow_cpu_reference: bool = False,
) -> torch.Tensor:
    """Run ``forward`` under the shared wrapper instead of ``F.linear``."""
    return ControlledLinear.apply(hidden_states, weight, forward, allow_cpu_reference)


class FusedMultiControlledLinear(torch.autograd.Function):
    """Run N split 0-ULP BF16 projections sharing ``x`` and accumulate ``dx`` via ``addmm``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        forward_fn: LinearForward,
        *weights: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1]).contiguous()
        ctx.save_for_backward(flat, *weights)
        ctx.input_shape = shape
        outputs = []
        for weight in weights:
            wire_weight = (
                weight
                if weight.dtype is torch.bfloat16
                and weight.device == flat.device
                and weight.is_contiguous()
                else weight.to(device=flat.device, dtype=torch.bfloat16).contiguous()
            )
            out = forward_fn(flat, wire_weight)
            outputs.append(out.view(*shape[:-1], out.shape[-1]))
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        flat, *weights = ctx.saved_tensors
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[2:]
        dx: torch.Tensor | None = None
        dws: list[torch.Tensor | None] = []
        for grad_out, weight, need_w in zip(grad_outputs, weights, needs_ws, strict=True):
            if grad_out is None:
                dws.append(None)
                continue
            flat_g = grad_out.reshape(-1, grad_out.shape[-1])
            if not flat_g.is_contiguous():
                flat_g = flat_g.contiguous()
            if needs_x:
                w_comp = (
                    weight
                    if weight.dtype is flat_g.dtype
                    and weight.device == flat_g.device
                    and weight.is_contiguous()
                    else weight.to(device=flat_g.device, dtype=flat_g.dtype).contiguous()
                )
                if dx is None:
                    dx = torch.mm(flat_g, w_comp)
                else:
                    torch.addmm(dx, flat_g, w_comp, out=dx)
            if need_w:
                dws.append(torch.mm(flat_g.t(), flat).to(weight.dtype))
            else:
                dws.append(None)
        dx_out = dx.view(ctx.input_shape) if (needs_x and dx is not None) else None
        return (dx_out, None, *dws)


def can_fuse_multi_linears(
    linears: tuple[torch.nn.Module, ...],
    *,
    expected_forward_func: Callable[..., object],
    required_attr: str | None = None,
) -> bool:
    """Return True iff every linear binds ``expected_forward_func`` with no PyTorch hooks."""
    for lin in linears:
        fwd = getattr(lin, "forward", None)
        if getattr(fwd, "__func__", None) is not expected_forward_func:
            return False
        if required_attr is not None and not getattr(lin, required_attr, False):
            return False
        if (
            getattr(lin, "_forward_hooks", None)
            or getattr(lin, "_forward_pre_hooks", None)
            or getattr(lin, "_backward_hooks", None)
            or getattr(lin, "_backward_pre_hooks", None)
        ):
            return False
    return True


def run_fused_multi_linears(
    hidden_states: torch.Tensor,
    linears: tuple[torch.nn.Module, ...],
    *,
    forward_fn: LinearForward,
    expected_forward_func: Callable[..., object],
    required_attr: str | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute ``linears`` through ``FusedMultiControlledLinear`` when training on CUDA."""
    if (
        hidden_states.is_cuda
        and torch.is_grad_enabled()
        and can_fuse_multi_linears(
            linears,
            expected_forward_func=expected_forward_func,
            required_attr=required_attr,
        )
        and (
            hidden_states.requires_grad
            or any(lin.weight.requires_grad for lin in linears)
        )
    ):
        return FusedMultiControlledLinear.apply(
            hidden_states, forward_fn, *(lin.weight for lin in linears)
        )
    return tuple(lin(hidden_states) for lin in linears)


__all__ = [
    "ControlledLinear",
    "FusedMultiControlledLinear",
    "LinearForward",
    "can_fuse_multi_linears",
    "controlled_linear",
    "run_fused_multi_linears",
]
