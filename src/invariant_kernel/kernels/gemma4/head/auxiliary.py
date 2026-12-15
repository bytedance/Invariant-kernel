# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Private vectorized pointwise preparation for unchanged native head reductions."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...common.arch import is_sm100


@triton.jit
def _prepare(X, G, Y, N, MODE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    value = tl.load(X + index, index < N, 0).to(tl.float32)
    if MODE == 1:
        value = (2.0 * value).to(tl.bfloat16).to(tl.float32)
    elif MODE == 2:
        gradient = tl.load(G + index // 262144, index < N, 0)
        negative = (gradient.to(tl.int32, bitcast=True) ^ (-2147483648)).to(tl.float32, bitcast=True)
        value = negative * value
    tl.store(Y + index, value, index < N)


def prepare_head_auxiliary(value, mode=0, gradient=None, *, block=2048):
    """Match cast, BF16 scalar multiply/cast, or FP32 upstream product."""
    if (value.ndim != 2 or value.shape[1] != 262144 or not value.is_contiguous()
            or value.dtype != torch.bfloat16 or not value.is_cuda
            or not is_sm100(value.device)):
        raise ValueError('Head auxiliary preparation requires contiguous BF16 [rows,262144] on B200')
    if mode not in (0,1,2) or block not in (1024,2048,4096):
        raise ValueError('Unsupported head auxiliary preparation schedule')
    if torch.is_grad_enabled() and (value.requires_grad or (gradient is not None and gradient.requires_grad)):
        raise ValueError('Head auxiliary preparation is forward-only recomputation')
    if mode==2 and (gradient is None or gradient.shape!=(value.shape[0],)
            or gradient.dtype!=torch.float32 or gradient.device!=value.device or not gradient.is_contiguous()):
        raise ValueError('Upstream product requires contiguous FP32 per-row gradients')
    out=torch.empty(value.shape,device=value.device,dtype=torch.float32)
    if value.numel():
        _prepare[(triton.cdiv(value.numel(),block),)](value,gradient if gradient is not None else value,
            out,value.numel(),mode,block,num_warps=4,enable_fp_fusion=False)
    return out


__all__=['prepare_head_auxiliary']
