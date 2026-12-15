# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared coalesced 1-pass GDN split-QKV forward and backward Triton kernels (Qwen3.5 & Qwen3.8)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "s_in"])
def _gdn_split_qkv_fwd_kernel(
    IN_PTR,
    Q_PTR,
    K_PTR,
    V_PTR,
    rows,
    s_in,
    V_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """128-bit coalesced 1-pass split of ``mixed [M, 4096 + V_DIM]`` -> ``q[M,2048], k[M,2048], v[M,V_DIM]``."""
    pid_r = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    s_in_i64 = s_in + tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, BLOCK_C)
    col = chunk * BLOCK_C + offs
    r0 = pid_r * BLOCK_R
    for dr in tl.static_range(BLOCK_R):
        row = r0 + dr
        if row < rows_i64:
            val = tl.load(IN_PTR + row * s_in_i64 + col)
            if chunk == 0:
                tl.store(Q_PTR + row * tl.full((), 2048, tl.int64) + offs, val)
            elif chunk == 1:
                tl.store(K_PTR + row * tl.full((), 2048, tl.int64) + offs, val)
            else:
                tl.store(
                    V_PTR + row * tl.full((), V_DIM, tl.int64) + (chunk - 2) * BLOCK_C + offs,
                    val,
                )


@triton.jit(do_not_specialize=["rows"])
def _gdn_split_qkv_bwd_kernel(
    DQ_PTR,
    DK_PTR,
    DV_PTR,
    OUT_PTR,
    rows,
    V_DIM: tl.constexpr,
    HAS_Q: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_V: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    """128-bit coalesced 1-pass merge of ``dq[M,2048], dk[M,2048], dv[M,V_DIM]`` -> ``dmixed[M,4096+V_DIM]``."""
    pid_r = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, BLOCK_C)
    total_dim: tl.constexpr = 4096 + V_DIM
    r0 = pid_r * BLOCK_R
    for dr in tl.static_range(BLOCK_R):
        row = r0 + dr
        if row < rows_i64:
            if chunk == 0:
                if HAS_Q:
                    val = tl.load(DQ_PTR + row * tl.full((), 2048, tl.int64) + offs)
                else:
                    val = tl.zeros((BLOCK_C,), dtype=OUT_PTR.dtype.element_ty)
            elif chunk == 1:
                if HAS_K:
                    val = tl.load(DK_PTR + row * tl.full((), 2048, tl.int64) + offs)
                else:
                    val = tl.zeros((BLOCK_C,), dtype=OUT_PTR.dtype.element_ty)
            else:
                if HAS_V:
                    val = tl.load(
                        DV_PTR
                        + row * tl.full((), V_DIM, tl.int64)
                        + (chunk - 2) * BLOCK_C
                        + offs
                    )
                else:
                    val = tl.zeros((BLOCK_C,), dtype=OUT_PTR.dtype.element_ty)
            tl.store(OUT_PTR + row * tl.full((), total_dim, tl.int64) + chunk * BLOCK_C + offs, val)


def gdn_split_qkv_fwd_triton(
    mixed: torch.Tensor,
    *,
    v_heads: int,
    block_r: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch 1-pass coalesced GDN Q/K/V split for ``v_heads`` in {32 (Q35), 48 (Q38)}."""
    v_dim = v_heads * 128
    total_dim = 4096 + v_dim
    m = int(mixed.shape[0])
    m2 = mixed if mixed.stride(1) == 1 else mixed.contiguous()
    q = torch.empty((1, m, 16, 128), device=m2.device, dtype=m2.dtype)
    k = torch.empty((1, m, 16, 128), device=m2.device, dtype=m2.dtype)
    v = torch.empty((1, m, v_heads, 128), device=m2.device, dtype=m2.dtype)
    if m > 0:
        block_c = 2048
        with torch.cuda.device(m2.device):
            _gdn_split_qkv_fwd_kernel[(triton.cdiv(m, block_r), total_dim // block_c)](
                m2,
                q,
                k,
                v,
                m,
                m2.stride(0),
                V_DIM=v_dim,
                BLOCK_R=block_r,
                BLOCK_C=block_c,
                num_warps=8,
                num_stages=1,
            )
    return q, k, v


def gdn_split_qkv_bwd_triton(
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    *,
    m: int,
    v_heads: int,
    device: torch.device,
    dtype: torch.dtype,
    block_r: int = 4,
) -> torch.Tensor | None:
    """Launch 1-pass coalesced GDN dQ/dK/dV merge into ``dmixed [M, 4096 + v_heads*128]``."""
    if dq is None and dk is None and dv is None:
        return None
    v_dim = v_heads * 128
    total_dim = 4096 + v_dim
    out = torch.empty((m, total_dim), device=device, dtype=dtype)
    if m == 0:
        return out
    dq_c = dq.reshape(m, 2048).contiguous() if dq is not None else out
    dk_c = dk.reshape(m, 2048).contiguous() if dk is not None else out
    dv_c = dv.reshape(m, v_dim).contiguous() if dv is not None else out
    block_c = 2048
    with torch.cuda.device(device):
        _gdn_split_qkv_bwd_kernel[(triton.cdiv(m, block_r), total_dim // block_c)](
            dq_c,
            dk_c,
            dv_c,
            out,
            m,
            V_DIM=v_dim,
            HAS_Q=dq is not None,
            HAS_K=dk is not None,
            HAS_V=dv is not None,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=8,
            num_stages=1,
        )
    return out


class _GdnSplitQkv(torch.autograd.Function):
    """0-ULP coalesced 1-pass split of GDN conv output into contiguous Q/K/V."""

    @staticmethod
    def forward(ctx, mixed: torch.Tensor, v_heads: int, block_r: int):
        ctx.set_materialize_grads(False)
        ctx.m = int(mixed.shape[0])
        ctx.v_heads = int(v_heads)
        ctx.block_r = int(block_r)
        ctx.dtype = mixed.dtype
        ctx.device = mixed.device
        return gdn_split_qkv_fwd_triton(mixed, v_heads=ctx.v_heads, block_r=ctx.block_r)

    @staticmethod
    def backward(ctx, dq: torch.Tensor | None, dk: torch.Tensor | None, dv: torch.Tensor | None):
        grad_mixed = gdn_split_qkv_bwd_triton(
            dq,
            dk,
            dv,
            m=ctx.m,
            v_heads=ctx.v_heads,
            device=ctx.device,
            dtype=ctx.dtype,
            block_r=ctx.block_r,
        )
        return grad_mixed, None, None


def gdn_split_qkv(
    mixed: torch.Tensor,
    *,
    v_heads: int,
    block_r: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split GDN conv output ``[M, 4096 + v_heads*128]`` into contiguous ``(q, k, v)``."""
    v_dim = v_heads * 128
    total_dim = 4096 + v_dim
    if mixed.is_cuda and mixed.ndim == 2 and mixed.shape[1] == total_dim:
        if torch.is_grad_enabled() and mixed.requires_grad:
            return _GdnSplitQkv.apply(mixed, v_heads, block_r)
        return gdn_split_qkv_fwd_triton(mixed, v_heads=v_heads, block_r=block_r)
    q, k, v = torch.split(mixed, (2048, 2048, v_dim), dim=-1)
    return (
        q.contiguous().view(1, -1, 16, 128),
        k.contiguous().view(1, -1, 16, 128),
        v.contiguous().view(1, -1, v_heads, 128),
    )


__all__ = [
    "_gdn_split_qkv_bwd_kernel",
    "_gdn_split_qkv_fwd_kernel",
    "gdn_split_qkv",
    "gdn_split_qkv_bwd_triton",
    "gdn_split_qkv_fwd_triton",
]
