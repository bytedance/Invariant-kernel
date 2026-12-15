# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 QSA backward route-prep, gate VJP, and Q-grad scatter Triton kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "k_width", "stride_r", "stride_out"])
def _qsa_prepare_routes_and_counts_kernel(
    routes_ptr,
    starts_ptr,
    requests_ptr,
    bwd_routes_ptr,
    counts_ptr,
    tokens,
    k_width,
    stride_r,
    stride_out,
    TRANSLATE: tl.constexpr,
    COMPUTE_COUNTS: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Single-pass fused QSA route offset translation + valid-entry count per token."""
    tok = tl.program_id(0).to(tl.int64)
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    if tok >= tokens_i64:
        return
    sr = stride_r + tl.zeros((), dtype=tl.int64)
    so = stride_out + tl.zeros((), dtype=tl.int64)
    kw = k_width + tl.zeros((), dtype=tl.int64)
    offset = tl.full((), 0, dtype=tl.int32)
    if TRANSLATE:
        req = tl.load(requests_ptr + tok).to(tl.int64)
        offset = tl.load(starts_ptr + req).to(tl.int32)
    acc = tl.zeros((BLOCK_K,), dtype=tl.int32)
    k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
    r_row = routes_ptr + tok * sr
    o_row = bwd_routes_ptr + tok * so
    for base in range(0, kw, BLOCK_K):
        cols = base + k_offs
        mask = cols < kw
        r = tl.load(r_row + cols, mask=mask, other=-1)
        valid = (r >= 0) & mask
        if COMPUTE_COUNTS:
            acc += valid.to(tl.int32)
        if TRANSLATE:
            out = tl.where(valid, r + offset, r)
            tl.store(o_row + cols, out, mask=mask)
    if COMPUTE_COUNTS:
        tl.store(counts_ptr + tok, tl.sum(acc, axis=0))


def qsa_prepare_routes_and_counts(
    routes: torch.Tensor,
    starts: torch.Tensor,
    requests: torch.Tensor,
    *,
    translate: bool,
    compute_counts: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused single-pass route translation and/or valid-route count on CUDA."""
    b, s, k_width = routes.shape
    tokens = b * s
    counts = (
        torch.empty((b, s), device=routes.device, dtype=torch.int32)
        if compute_counts
        else None
    )
    bwd_routes = torch.empty_like(routes) if translate else routes
    if tokens == 0 or (not translate and not compute_counts):
        return bwd_routes, counts
    if routes.is_cuda and routes.dtype is torch.int32 and k_width > 0:
        r2 = routes.reshape(tokens, k_width)
        if r2.stride(1) != 1:
            r2 = r2.contiguous()
        o2 = bwd_routes.reshape(tokens, k_width) if translate else r2
        c1 = counts.view(tokens) if counts is not None else r2
        with torch.cuda.device(routes.device):
            _qsa_prepare_routes_and_counts_kernel[(tokens,)](
                r2,
                starts,
                requests,
                o2,
                c1,
                tokens,
                k_width,
                r2.stride(0),
                o2.stride(0),
                TRANSLATE=translate,
                COMPUTE_COUNTS=compute_counts,
                BLOCK_K=512,
                num_warps=4,
                num_stages=2,
            )
        return bwd_routes, counts
    if compute_counts:
        counts = (routes >= 0).sum(-1, dtype=torch.int32)
    if translate:
        row_starts = starts.index_select(0, requests.long()).to(dtype=routes.dtype).view(1, s, 1)
        bwd_routes = torch.where(routes >= 0, routes + row_starts, routes)
    return bwd_routes, counts


@triton.jit(do_not_specialize=["tokens", "stride_dqgate_row"])
def _qwen38_qsa_copy_q_grad_into_qgate_kernel(
    drq_ptr,
    dqgate_ptr,
    stride_dqgate_row,
    tokens,
    BLOCK_C: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24,
) -> None:
    """128-bit coalesced copy of ``drq [T, Hq, 256]`` into ``dqgate [T, Hq, 512][:, :, :256]``."""
    tok_head = tl.program_id(0).to(tl.int64)
    tok = tok_head // NUM_Q_HEADS
    head = tok_head % NUM_Q_HEADS
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    if tok >= tokens_i64:
        return
    stride_i64 = stride_dqgate_row + tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_C)
    src = drq_ptr + tok_head * 256 + cols
    dst = dqgate_ptr + tok * stride_i64 + head * 512 + cols
    tl.store(dst, tl.load(src))


def qwen38_qsa_copy_q_grad_into_qgate(
    drq: torch.Tensor,
    dqgate_out: torch.Tensor,
    tokens: int,
) -> None:
    """Copy ``drq [T, Hq, 256]`` into the Q half of ``dqgate_out [T, Hq, 512]``."""
    if tokens <= 0:
        return
    num_q_heads = drq.numel() // (tokens * 256)
    if drq.numel() != tokens * num_q_heads * 256 or dqgate_out.numel() != tokens * num_q_heads * 512:
        raise ValueError(
            f"qwen38_qsa_copy_q_grad_into_qgate shape mismatch: drq={tuple(drq.shape)}, "
            f"dqgate_out={tuple(dqgate_out.shape)}, tokens={tokens}"
        )
    if drq.is_cuda and dqgate_out.is_cuda:
        drq_c = drq.reshape(tokens, num_q_heads, 256).contiguous()
        dqgate_2d = dqgate_out.reshape(tokens, num_q_heads * 512)
        with torch.cuda.device(drq_c.device):
            _qwen38_qsa_copy_q_grad_into_qgate_kernel[(tokens * num_q_heads,)](
                drq_c,
                dqgate_2d,
                dqgate_2d.stride(0),
                tokens,
                BLOCK_C=256,
                NUM_Q_HEADS=num_q_heads,
                num_warps=2,
                num_stages=1,
            )
    else:
        dqgate_out.reshape(tokens, num_q_heads, 512)[:, :, :256].copy_(
            drq.reshape(tokens, num_q_heads, 256)
        )


@triton.jit(do_not_specialize=["total_tokens", "stride_gate_row", "stride_dgate_row"])
def _qwen38_qsa_gate_vjp_kernel(
    grad_ptr,
    out_ptr,
    gate_ptr,
    do_ptr,
    dgate_ptr,
    stride_gate_row,
    stride_dgate_row,
    total_tokens,
    BLOCK_C: tl.constexpr,
    WRITE_DGATE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24,
) -> None:
    """Compute do = grad * sigmoid(gate) and dgate = grad * out * sig * (1 - sig) over [T, Hq, 256]."""
    tok_head = tl.program_id(0).to(tl.int64)
    tok = tok_head // NUM_Q_HEADS
    head = tok_head % NUM_Q_HEADS
    total_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if tok >= total_i64:
        return
    s_gate_i64 = stride_gate_row + tl.zeros((), dtype=tl.int64)
    s_dgate_i64 = stride_dgate_row + tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_C)
    go_base = tok_head * 256 + cols
    g_base = tok * s_gate_i64 + head * 512 + 256 + cols

    g_val = tl.load(grad_ptr + go_base).to(tl.float32)
    gate_val = tl.load(gate_ptr + g_base).to(tl.float32)
    sig = tl.sigmoid(gate_val)
    sig_bf16 = sig.to(tl.bfloat16).to(tl.float32)
    do_val = (g_val * sig_bf16).to(tl.bfloat16)
    tl.store(do_ptr + go_base, do_val)
    if WRITE_DGATE:
        dg_base = tok * s_dgate_i64 + head * 512 + 256 + cols
        o_val = tl.load(out_ptr + go_base).to(tl.float32)
        dg_val = (g_val * o_val * sig * (1.0 - sig)).to(tl.bfloat16)
        tl.store(dgate_ptr + dg_base, dg_val)


def qwen38_qsa_fused_gate_vjp(
    grad_c: torch.Tensor,
    out: torch.Tensor,
    qgate_c: torch.Tensor,
    do: torch.Tensor,
    dqgate: torch.Tensor | None,
    *,
    tokens: int,
    need_qgate: bool,
) -> None:
    """Launch fused QSA output-gate VJP writing ``do`` and the gate half of ``dqgate``."""
    if tokens <= 0:
        return
    qgate_width = int(qgate_c.shape[-1])
    if qgate_width % 512 != 0:
        raise ValueError(f"qgate_c last dim must be a multiple of 512, got {qgate_width}")
    num_q_heads = qgate_width // 512
    write_dgate = bool(need_qgate and dqgate is not None)
    dqgate_2d = dqgate.reshape(-1, qgate_width) if write_dgate else qgate_c
    with torch.cuda.device(qgate_c.device):
        _qwen38_qsa_gate_vjp_kernel[(tokens * num_q_heads,)](
            grad_c,
            out,
            qgate_c,
            do,
            dqgate_2d,
            qgate_c.stride(0),
            dqgate_2d.stride(0) if write_dgate else 0,
            tokens,
            BLOCK_C=256,
            WRITE_DGATE=write_dgate,
            NUM_Q_HEADS=num_q_heads,
            num_warps=2,
            num_stages=1,
            enable_fp_fusion=False,
        )


@triton.jit
def _qwen38_qsa_standalone_gate_vjp_kernel(
    grad_ptr,
    ungated_ptr,
    gate_ptr,
    do_ptr,
    dgate_ptr,
    n_elements: tl.int64,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    g_val = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u_val = tl.load(ungated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate_val = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig_f32 = tl.sigmoid(gate_val)
    sig_bf16 = sig_f32.to(tl.bfloat16).to(tl.float32)
    tl.store(do_ptr + offs, (g_val * sig_bf16).to(tl.bfloat16), mask=mask)
    tl.store(
        dgate_ptr + offs,
        (g_val * u_val * sig_f32 * (1.0 - sig_f32)).to(tl.bfloat16),
        mask=mask,
    )


def qwen38_qsa_gate_vjp(
    grad_out: torch.Tensor,
    ungated: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused standalone output-gate VJP over contiguous [..., 24, 256] BF16 tensors."""
    grad_c = grad_out.contiguous()
    ung_c = ungated.contiguous()
    gate_c = gate.contiguous()
    do = torch.empty_like(ung_c)
    dgate = torch.empty_like(gate_c)
    n_elem = ung_c.numel()
    if n_elem > 0:
        block = 1024
        grid = ((n_elem + block - 1) // block,)
        with torch.cuda.device(ung_c.device):
            _qwen38_qsa_standalone_gate_vjp_kernel[grid](
                grad_c,
                ung_c,
                gate_c,
                do,
                dgate,
                n_elem,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return do, dgate


__all__ = [
    "_qsa_prepare_routes_and_counts_kernel",
    "_qwen38_qsa_copy_q_grad_into_qgate_kernel",
    "_qwen38_qsa_gate_vjp_kernel",
    "_qwen38_qsa_standalone_gate_vjp_kernel",
    "qsa_prepare_routes_and_counts",
    "qwen38_qsa_copy_q_grad_into_qgate",
    "qwen38_qsa_fused_gate_vjp",
    "qwen38_qsa_gate_vjp",
]
