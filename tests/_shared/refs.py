# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared reference kernels, slicing helpers, and tiny test model builders."""

from __future__ import annotations

import torch
import triton


def deepgemm_nk_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute reference BF16 ``x @ w.T`` using DeepGEMM ``compiled_dims='nk'``.

    On GB300/SM103 (where DeepGEMM BF16 is bypassed), use an independent fixed
    sequential-UMMA_K=16 CuTe kernel (QuACK ``Q_256x256_c21_clc_s6_e2`` for
    ``M <= 2048`` or Lean ``L_64x32_c11`` for ``M > 2048``) so tests still
    verify cross-kernel 0-ULP equivalence rather than comparing a dispatch spec
    to itself.
    """
    from invariant_kernel.kernels.common.arch import is_sm103

    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    if x.shape[0] == 0 or w.shape[0] == 0:
        return out
    if x.is_cuda and is_sm103(x.device):
        from invariant_kernel.kernels.common.linear.sm100_core import run_sm100_spec_into

        ref_spec = "L_64x32_c11" if x.shape[0] > 2048 else "Q_256x256_c21_clc_s6_e2"
        run_sm100_spec_into(
            x.contiguous(),
            w.contiguous(),
            out,
            spec=ref_spec,
            load_deep_gemm_fn=lambda: None,
        )
        return out
    import deep_gemm

    deep_gemm.bf16_gemm_nt(x, w, out, compiled_dims="nk")
    return out


def reference_bk64_n1(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute N=1 BK=64 fixed-matmul reference using ``_qwen35_fixed_matmul_kernel``."""
    from invariant_kernel.kernels.common.linear.fixed_matmul import (
        _qwen35_fixed_matmul_kernel,
    )

    m, k = x.shape
    out = torch.empty((m, 1), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    _qwen35_fixed_matmul_kernel[(triton.cdiv(m, 16), 1)](
        x,
        w,
        out,
        m,
        N=1,
        K=k,
        stride_am=x.stride(0),
        stride_ak=x.stride(1),
        stride_bn=w.stride(0),
        stride_bk=w.stride(1),
        stride_cm=out.stride(0),
        stride_cn=out.stride(1),
        BLOCK_M=16,
        BLOCK_N=16,
        BLOCK_K=64,
        num_warps=1,
        num_stages=4,
    )
    return out


def segment_slices(lengths: list[int]) -> list[slice]:
    """Convert packed sequence lengths into contiguous ``[start:end]`` slices."""
    out: list[slice] = []
    cur = 0
    for length in lengths:
        out.append(slice(cur, cur + length))
        cur += length
    return out


def tiny_qwen38_ple_model() -> torch.nn.Module:
    """Construct a minimal Qwen3.8-shaped module with visual, PLE ngram, and lm_head."""
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.visual = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    root.model.language_model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.ple = torch.nn.Module()
    layer.ple.ple_embedding = torch.nn.Module()
    layer.ple.ple_embedding.ngram_embedding = torch.nn.Embedding(3, 2, dtype=torch.bfloat16)
    root.model.language_model.layers = torch.nn.ModuleList([torch.nn.Module(), layer])
    root.lm_head = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    return root
