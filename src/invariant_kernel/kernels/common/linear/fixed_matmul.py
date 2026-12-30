# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared fixed-tile Triton matmul used by Qwen3.5 and Qwen3.8."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qwen35_fixed_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_n[None, :] * stride_bn + k[:, None] * stride_bk,
            mask=(offs_n[None, :] < N) & (k[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, b)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _fixed_matmul(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = hidden_states.shape
    n = weight.shape[0]
    if output is None:
        output = torch.empty((m, n), device=hidden_states.device, dtype=output_dtype)
    elif output.shape != (m, n) or output.dtype != output_dtype or output.device != hidden_states.device:
        raise ValueError("fixed matmul output shape, dtype or device mismatch")
    if hidden_states.dtype is torch.float32:
        block_m, block_n, block_k, warps, stages = 64, 16, 32, 4, 4
    elif n == 1:
        # Preserves exact tcgen05 UMMA_K=16 sequential accumulation (0-ULP vs block_k=64).
        if m <= 4:
            block_m, block_n, block_k, warps, stages = 16, 16, 512, 2, 2
        elif m <= 32:
            block_m, block_n, block_k, warps, stages = 16, 16, 1024, 2, 1
        elif m <= 256:
            block_m, block_n, block_k, warps, stages = 16, 16, 512, 2, 2
        elif m <= 1024:
            block_m, block_n, block_k, warps, stages = 16, 16, 1024, 4, 2
        elif m <= 2048:
            block_m, block_n, block_k, warps, stages = 32, 16, 1024, 4, 2
        elif m <= 8192:
            block_m, block_n, block_k, warps, stages = 32, 16, 256, 4, 4
        elif m <= 32768:
            block_m, block_n, block_k, warps, stages = 32, 16, 256, 1, 3
        elif m <= 131072:
            block_m, block_n, block_k, warps, stages = 64, 16, 128, 4, 3
        else:
            block_m, block_n, block_k, warps, stages = 128, 16, 128, 2, 3
    else:
        block_m, block_n, block_k, warps, stages = 16, 16, 64, 1, 4
    _qwen35_fixed_matmul_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        hidden_states,
        weight,
        output,
        m,
        N=n,
        K=k,
        stride_am=hidden_states.stride(0),
        stride_ak=hidden_states.stride(1),
        stride_bn=weight.stride(0),
        stride_bk=weight.stride(1),
        stride_cm=output.stride(0),
        stride_cn=output.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return output

__all__ = ["_fixed_matmul", "_qwen35_fixed_matmul_kernel"]
