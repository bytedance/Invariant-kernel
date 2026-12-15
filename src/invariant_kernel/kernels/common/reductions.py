# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Row reductions whose arithmetic depends on width, never batch size."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_last_dim_kernel(X, Y, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + row * WIDTH + offsets, offsets < WIDTH, 0).to(tl.float32)
    tl.store(Y + row, tl.sum(values, axis=0))


@torch.library.custom_op("invariant_kernel::sum_last_dim", mutates_args=())
def sum_last_dim(x: torch.Tensor) -> torch.Tensor:
    """FP32 fixed-row sum, cast to input dtype, with the last dimension kept.

    This uses the same masked, one-row-per-program reduction pattern as the
    shared grouped RMSNorm. Width fixes both the tile and warp count. Callers
    retain their own product/cast boundaries before this operation.
    """
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("sum_last_dim requires a CUDA BF16/FP16/FP32 tensor")
    if x.ndim < 1 or not 0 < x.shape[-1] <= 65536:
        raise ValueError("sum_last_dim requires a final dimension in [1, 65536]")
    x = x.contiguous()
    width = x.shape[-1]
    out = torch.empty((*x.shape[:-1], 1), dtype=x.dtype, device=x.device)
    if out.numel():
        block = triton.next_power_of_2(width)
        warps = 4 if block <= 8192 else 8
        _sum_last_dim_kernel[(out.numel(),)](x, out, width, block, num_warps=warps)
    return out


@sum_last_dim.register_fake
def _sum_last_dim_fake(x):
    return x.new_empty((*x.shape[:-1], 1))


def _sum_setup_context(ctx, inputs, output):
    ctx.input_shape = inputs[0].shape


def _sum_backward(ctx, grad):
    return grad.expand(ctx.input_shape)


sum_last_dim.register_autograd(_sum_backward, setup_context=_sum_setup_context)
