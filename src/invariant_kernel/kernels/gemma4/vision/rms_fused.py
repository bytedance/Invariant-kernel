# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unregistered frozen-vision RMS fusion with the existing 1024-region mean.

The physical one-row residency follows the mature text RMS kernel. Vision has
different widths and uses the original learned scale directly (no W+1). The
thread-local sums explicitly preserve the installed FP32 mean kernel's order;
BF16 load vectorization must not silently choose a different reduction tree.
The already fused projector norm is outside this provider.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vision_rms_forward(X, W, Y, N, EPS, WIDTH: tl.constexpr, HAS_WEIGHT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, 1024)
    lanes = tl.arange(0, 128)
    total = tl.full((), 0, tl.float32)
    for start in range(0, WIDTH, 1024):
        partial = tl.full((128,), 0, tl.float32)
        # The original FP32 mean has vector4 loads for width1152 and scalar
        # loads for width72, followed by ordered thread-local accumulation.
        # Express those populations before the same 128-thread reduction.
        for i in tl.static_range(8):
            if WIDTH == 1152:
                columns = start + lanes * 4 + (i % 4) + (i // 4) * 512
            else:
                columns = start + lanes + i * 128
            x = tl.load(X + row * WIDTH + columns, columns < WIDTH, 0).to(tl.float32)
            partial = partial + x * x
        total = total + tl.sum(partial, 0)
    # ATen pow(x, -0.5) selects its reciprocal-square-root implementation.
    # Dividing by sqrt changes observable FP32 and BF16 rounding boundaries.
    inverse = tl.rsqrt(total / N + EPS)
    for start in range(0, WIDTH, 1024):
        columns = start + offsets
        x = tl.load(X + row * WIDTH + columns, columns < WIDTH, 0).to(tl.float32)
        output = x * inverse
        if HAS_WEIGHT:
            output = output * tl.load(W + columns, columns < WIDTH, 1).to(tl.float32)
        tl.store(Y + row * WIDTH + columns, output, columns < WIDTH)


def gemma4_vision_rms_fused(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6):
    """Forward only for frozen BF16 tower RMS72/1152, with read-only inputs."""
    if (not x.is_cuda or x.dtype is not torch.bfloat16 or x.ndim < 1
            or x.shape[-1] not in (72, 1152)):
        raise ValueError("vision RMS fusion requires CUDA BF16 width72/1152")
    if torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3)):
        raise ValueError("vision RMS fusion requires Blackwell SM100/SM103 (B200/GB300)")
    if weight is not None and (weight.shape != (x.shape[-1],) or weight.device != x.device
                               or weight.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("vision RMS scale must be matching BF16/FP32")
    if torch.is_grad_enabled() and (x.requires_grad or weight is not None and weight.requires_grad):
        raise ValueError("vision RMS fusion is forward-only for the frozen tower")
    shape = x.shape
    inputs = x.reshape(-1, shape[-1]).contiguous()
    scale = weight.contiguous() if weight is not None else None
    output = torch.empty_like(inputs)
    if inputs.shape[0]:
        with torch.cuda.device(x.device):
            _vision_rms_forward[(inputs.shape[0],)](
                inputs, scale, output, shape[-1], eps, shape[-1], scale is not None,
                num_warps=4, enable_fp_fusion=False,
            )
    return output.reshape(shape)
