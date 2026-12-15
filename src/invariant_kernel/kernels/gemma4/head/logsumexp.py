# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Head normalization with native reduction order and fused subtract/exp.

Used only by the no-grad forward and explicit scoring VJP recomputation. The
amax, infinity handling, sum, logarithm and final addition retain the pinned
ATen operations. This helper does not implement an autograd derivative.
"""
from ...common.arch import is_sm100
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _head_subexp(X, MAX, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, other=0)
    maximum = tl.load(MAX + row)
    difference = value - maximum
    result = libdevice.exp(difference)
    tl.store(OUT + row * WIDTH + col, result, col < WIDTH)


def head_logsumexp(value):
    """FP32 row logsumexp for B200 forward/recomputation, without autograd."""
    if value.ndim != 2 or value.dtype != torch.float32 or not value.is_contiguous():
        raise ValueError("Gemma head normalization requires contiguous FP32 rows")
    if value.requires_grad and torch.is_grad_enabled():
        raise ValueError("Gemma head normalization is forward/recomputation only")
    if not value.is_cuda or not is_sm100(value.device):
        raise ValueError("Gemma head normalization requires B200/SM100")
    if not value.numel():
        return torch.logsumexp(value, dim=-1)
    maximum = torch.amax(value, dim=-1, keepdim=True)
    maximum.masked_fill_(maximum.abs() == float("inf"), 0)
    intermediate = torch.empty_like(value)
    _head_subexp[(value.shape[0], triton.cdiv(value.shape[1], 1024))](
        value, maximum, intermediate, value.shape[1], 1024,
        num_warps=4, enable_fp_fusion=False,
    )
    result = torch.sum(intermediate, dim=-1)
    result.log_().add_(maximum.squeeze(-1))
    return result


__all__ = ["head_logsumexp"]
