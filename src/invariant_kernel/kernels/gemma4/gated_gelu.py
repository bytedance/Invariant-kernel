# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused gated GELU with Gemma4's ATen rounding boundaries.

The CUDA path avoids a materialized GELU activation in forward and the tiled
ATen intermediates in backward. Inputs remain read-only, including when the
autograd graph is retained. Matrix products and parameter topology are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gelu_tanh(x):
    # Match ATen ActivationGeluKernel.cu and preserve the materialized BF16
    # activation boundary used by Gemma4. CUDA libdevice tanh is intentional.
    cube = (x * x) * x
    inner = 0.7978845608028654 * (x + 0.044715 * cube)
    t = libdevice.tanh(inner)
    return (0.5 * x) * (1.0 + t), t


@triton.jit
def _gated_gelu_forward(
    Gate, Up, Out, n, BLOCK: tl.constexpr,
    STRIDED: tl.constexpr = False, WIDTH: tl.constexpr = 1,
    GATE_STRIDE: tl.constexpr = 1, UP_STRIDE: tl.constexpr = 1,
    OUT_STRIDE: tl.constexpr = 1,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    if STRIDED:
        row = offsets // WIDTH
        col = offsets % WIDTH
        gate_offsets = row * GATE_STRIDE + col
        up_offsets = row * UP_STRIDE + col
        out_offsets = row * OUT_STRIDE + col
    else:
        gate_offsets = offsets
        up_offsets = offsets
        out_offsets = offsets
    gate = tl.load(Gate + gate_offsets, mask, 0).to(tl.float32)
    up = tl.load(Up + up_offsets, mask, 0).to(tl.float32)
    activated, _ = _gelu_tanh(gate)
    activated = activated.to(Out.dtype.element_ty).to(tl.float32)
    tl.store(Out + out_offsets, activated * up, mask)


@triton.jit
def _gated_gelu_backward(
    Gate, Up, Grad, DGate, DUp, n,
    NEED_GATE: tl.constexpr, NEED_UP: tl.constexpr, BLOCK: tl.constexpr,
    STRIDED: tl.constexpr = False, WIDTH: tl.constexpr = 1,
    GATE_STRIDE: tl.constexpr = 1, UP_STRIDE: tl.constexpr = 1,
    GRAD_STRIDE: tl.constexpr = 1, DGATE_STRIDE: tl.constexpr = 1,
    DUP_STRIDE: tl.constexpr = 1,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    if STRIDED:
        row = offsets // WIDTH
        col = offsets % WIDTH
        gate_offsets = row * GATE_STRIDE + col
        up_offsets = row * UP_STRIDE + col
        grad_offsets = row * GRAD_STRIDE + col
        dgate_offsets = row * DGATE_STRIDE + col
        dup_offsets = row * DUP_STRIDE + col
    else:
        gate_offsets = offsets
        up_offsets = offsets
        grad_offsets = offsets
        dgate_offsets = offsets
        dup_offsets = offsets
    gate = tl.load(Gate + gate_offsets, mask, 0).to(tl.float32)
    grad = tl.load(Grad + grad_offsets, mask, 0).to(tl.float32)
    activated, t = _gelu_tanh(gate)
    if NEED_GATE:
        up = tl.load(Up + up_offsets, mask, 0).to(tl.float32)
        # ATen mul materializes its BF16 result before gelu_backward.
        dy = (grad * up).to(Gate.dtype.element_ty).to(tl.float32)
        left_derivative = 0.5 * (1.0 + t)
        tanh_derivative = 1.0 - t * t
        # Match ATen's FP32 3 * 0.044715, rather than rounding the decimal
        # 0.134145 directly (one ULP higher and observable in model gradients).
        inner_derivative = 0.7978845608028654 * (1.0 + 0.13414499163627625 * (gate * gate))
        right_derivative = ((0.5 * gate) * tanh_derivative) * inner_derivative
        tl.store(DGate + dgate_offsets, dy * (left_derivative + right_derivative), mask)
    if NEED_UP:
        activated = activated.to(Gate.dtype.element_ty).to(tl.float32)
        tl.store(DUp + dup_offsets, grad * activated, mask)


class _B200GatedGELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        out = torch.empty_like(gate)
        if out.numel():
            with torch.cuda.device(gate.device):
                _gated_gelu_forward[(triton.cdiv(out.numel(), 1024),)](
                    gate, up, out, out.numel(), BLOCK=1024,
                    num_warps=4, enable_fp_fusion=False,
                )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gate, up = ctx.saved_tensors
        need_gate, need_up = ctx.needs_input_grad
        grad_output = grad_output.contiguous()
        grad_gate = torch.empty_like(gate) if need_gate else None
        grad_up = torch.empty_like(up) if need_up else None
        if gate.numel():
            with torch.cuda.device(gate.device):
                _gated_gelu_backward[(triton.cdiv(gate.numel(), 1024),)](
                    gate, up, grad_output, grad_gate, grad_up, gate.numel(),
                    NEED_GATE=need_gate, NEED_UP=need_up, BLOCK=1024,
                    num_warps=4, enable_fp_fusion=False,
                )
        return grad_gate, grad_up


def gemma4_gated_gelu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Apply gated GELU without mutating the inputs or incoming gradient.

    The fused candidate path is CUDA BF16 with matching contiguous inputs.
    Native ATen handles other dtypes, layouts and broadcasting semantics.
    """
    if not (
        gate.is_cuda and gate.dtype == torch.bfloat16
        and gate.dtype == up.dtype and gate.device == up.device
        and gate.shape == up.shape and gate.is_contiguous() and up.is_contiguous()
    ):
        return F.gelu(gate, approximate="tanh") * up
    return _B200GatedGELU.apply(gate, up)


__all__ = ["gemma4_gated_gelu"]
