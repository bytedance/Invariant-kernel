# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 full-attention Q/gate split and gated-attention backward prep Triton kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["rows", "s_in"])
def _qwen35_split_q_gate_fwd_kernel(
    IN_PTR,
    Q_PTR,
    G_PTR,
    rows,
    s_in,
    BLOCK_R: tl.constexpr,
) -> None:
    """128-bit coalesced 1-pass split of ``projected [M, 16, 512]`` -> contiguous ``q, gate [M, 16, 256]``."""
    pid_r = tl.program_id(0).to(tl.int64)
    h_group = tl.program_id(1)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    s_in_i64 = s_in + tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, 256)
    r0 = pid_r * BLOCK_R
    for dr in tl.static_range(BLOCK_R):
        row = r0 + dr
        if row < rows_i64:
            in_base = IN_PTR + row * s_in_i64
            q_base = Q_PTR + row * tl.full((), 4096, tl.int64)
            g_base = G_PTR + row * tl.full((), 4096, tl.int64)
            for local_h in tl.static_range(4):
                h = h_group * 4 + local_h
                q_val = tl.load(in_base + h * 512 + offs)
                g_val = tl.load(in_base + h * 512 + 256 + offs)
                tl.store(q_base + h * 256 + offs, q_val)
                tl.store(g_base + h * 256 + offs, g_val)


@triton.jit(do_not_specialize=["rows"])
def _qwen35_split_q_gate_bwd_kernel(
    DQ_PTR,
    DG_PTR,
    OUT_PTR,
    rows,
    HAS_Q: tl.constexpr,
    HAS_G: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """128-bit coalesced 1-pass interleave of ``dq, dgate [M, 16, 256]`` -> ``dprojected [M, 16, 512]``."""
    pid_r = tl.program_id(0).to(tl.int64)
    h_group = tl.program_id(1)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, 256)
    r0 = pid_r * BLOCK_R
    for dr in tl.static_range(BLOCK_R):
        row = r0 + dr
        if row < rows_i64:
            out_base = OUT_PTR + row * tl.full((), 8192, tl.int64)
            dq_base = DQ_PTR + row * tl.full((), 4096, tl.int64)
            dg_base = DG_PTR + row * tl.full((), 4096, tl.int64)
            for local_h in tl.static_range(4):
                h = h_group * 4 + local_h
                if HAS_Q:
                    q_val = tl.load(dq_base + h * 256 + offs)
                else:
                    q_val = tl.zeros((256,), dtype=OUT_PTR.dtype.element_ty)
                if HAS_G:
                    g_val = tl.load(dg_base + h * 256 + offs)
                else:
                    g_val = tl.zeros((256,), dtype=OUT_PTR.dtype.element_ty)
                tl.store(out_base + h * 512 + offs, q_val)
                tl.store(out_base + h * 512 + 256 + offs, g_val)


def qwen35_split_q_gate_fwd_triton(
    projected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 1-pass coalesced split of Qwen3.5 full-attention ``[M, 16, 512]`` -> ``(q, gate)``."""
    p2 = projected.reshape(-1, 8192)
    if p2.stride(1) != 1:
        p2 = p2.contiguous()
    m = int(p2.shape[0])
    q = torch.empty((m, 16, 256), device=p2.device, dtype=p2.dtype)
    gate = torch.empty((m, 16, 256), device=p2.device, dtype=p2.dtype)
    if m > 0:
        block_r = 4
        with torch.cuda.device(p2.device):
            _qwen35_split_q_gate_fwd_kernel[(triton.cdiv(m, block_r), 4)](
                p2,
                q,
                gate,
                m,
                p2.stride(0),
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=1,
            )
    return q, gate


def qwen35_split_q_gate_bwd_triton(
    dq: torch.Tensor | None,
    dg: torch.Tensor | None,
    *,
    m: int,
    input_shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Launch 1-pass coalesced interleave of ``dq, dg [M, 16, 256]`` -> ``dprojected``."""
    if dq is None and dg is None:
        return None
    out = torch.empty((m, 16, 512), device=device, dtype=dtype)
    if m == 0:
        return out.view(input_shape)
    dq_c = dq.reshape(m, 16, 256).contiguous() if dq is not None else out
    dg_c = dg.reshape(m, 16, 256).contiguous() if dg is not None else out
    block_r = 4
    with torch.cuda.device(device):
        _qwen35_split_q_gate_bwd_kernel[(triton.cdiv(m, block_r), 4)](
            dq_c,
            dg_c,
            out,
            m,
            HAS_Q=dq is not None,
            HAS_G=dg is not None,
            BLOCK_R=block_r,
            num_warps=4,
            num_stages=1,
        )
    return out.view(input_shape)


@triton.jit(do_not_specialize=["numel"])
def _gated_attention_bwd_prep_kernel(
    gate_ptr,
    ungated_ptr,
    dy_ptr,
    grad_attn_ptr,
    grad_gate_ptr,
    numel,
    BLOCK: tl.constexpr,
    NEED_ATTN: tl.constexpr,
    NEED_GATE: tl.constexpr,
) -> None:
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    numel_i64 = numel + tl.zeros((), dtype=tl.int64)
    mask = offs < numel_i64
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
    if NEED_ATTN:
        sig_bf16 = sig.to(tl.bfloat16).to(tl.float32)
        d_attn = (dy * sig_bf16).to(tl.bfloat16)
        tl.store(grad_attn_ptr + offs, d_attn, mask=mask)
    if NEED_GATE:
        u = tl.load(ungated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        grad_sig = (dy * u).to(tl.bfloat16).to(tl.float32)
        d_gate = ((grad_sig * sig) * (1.0 - sig)).to(tl.bfloat16)
        tl.store(grad_gate_ptr + offs, d_gate, mask=mask)


@triton.jit(do_not_specialize=["tokens", "src_row_stride"])
def _transpose_t16_to_16t_kernel(
    src_ptr,
    dst_ptr,
    tokens,
    src_row_stride,
    BLOCK_T: tl.constexpr,
    HEADS: tl.constexpr,
    HEADS_POW2: tl.constexpr,
) -> None:
    """``[T, HEADS]`` -> ``[HEADS, T]``; ``HEADS_POW2`` is the power-of-two tile holding the heads."""
    t_offs = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    stride_i64 = src_row_stride + tl.zeros((), dtype=tl.int64)
    h_offs = tl.arange(0, HEADS_POW2).to(tl.int64)
    src_mask = (t_offs[:, None] < tokens_i64) & (h_offs[None, :] < HEADS)
    tile = tl.load(
        src_ptr + t_offs[:, None] * stride_i64 + h_offs[None, :],
        mask=src_mask,
        other=0.0,
    )
    tile_t = tl.trans(tile)
    tl.store(
        dst_ptr + h_offs[:, None] * tokens_i64 + t_offs[None, :],
        tile_t,
        mask=(t_offs[None, :] < tokens_i64) & (h_offs[:, None] < HEADS),
    )


def qwen35_lse_heads_first(lse: torch.Tensor) -> torch.Tensor:
    """Transpose ``[T, Hq]`` FP32 LSE to contiguous ``[Hq, T]`` for native FA4 backward."""
    lse_ht = lse.mT
    if lse_ht.is_contiguous():
        return lse_ht
    tokens, heads = int(lse.shape[0]), int(lse.shape[1])
    out = torch.empty((heads, tokens), dtype=torch.float32, device=lse.device)
    if tokens == 0:
        return out
    if lse.is_cuda and lse.stride(-1) == 1 and 0 < heads <= 64:
        with torch.cuda.device(lse.device):
            _transpose_t16_to_16t_kernel[(triton.cdiv(tokens, 128),)](
                lse,
                out,
                tokens,
                lse.stride(0),
                BLOCK_T=128,
                HEADS=heads,
                HEADS_POW2=triton.next_power_of_2(heads),
                num_warps=4,
            )
        return out
    out.copy_(lse_ht)
    return out


def qwen35_fused_gate_bwd_prep(
    gate: torch.Tensor,
    ungated: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    need_attn: bool,
    need_gate: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute exact BF16 sigmoid-gate backward inputs for Qwen3.5 FA4 VJP."""
    if not need_attn and not need_gate:
        return None, None
    numel = gate.numel()
    if (
        gate.is_cuda
        and gate.dtype is torch.bfloat16
        and ungated.dtype is torch.bfloat16
        and grad_output.dtype is torch.bfloat16
    ):
        g_in = gate if gate.is_contiguous() else gate.contiguous()
        u_in = ungated if (not need_gate or ungated.is_contiguous()) else ungated.contiguous()
        dy_in = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        grad_attn = torch.empty_like(g_in) if need_attn else None
        grad_gate = torch.empty_like(g_in) if need_gate else None
        if numel > 0:
            block = 1024
            with torch.cuda.device(g_in.device):
                _gated_attention_bwd_prep_kernel[(triton.cdiv(numel, block),)](
                    g_in,
                    u_in if need_gate else g_in,
                    dy_in,
                    grad_attn if need_attn else g_in,
                    grad_gate if need_gate else g_in,
                    numel,
                    BLOCK=block,
                    NEED_ATTN=need_attn,
                    NEED_GATE=need_gate,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        return grad_attn, grad_gate

    sigmoid = torch.reciprocal(1.0 + torch.exp(-gate.float()))
    grad_attn = (
        (grad_output.float() * sigmoid.to(gate.dtype).float()).to(gate.dtype)
        if need_attn
        else None
    )
    grad_gate = None
    if need_gate:
        grad_sigmoid = (grad_output.float() * ungated.float()).to(gate.dtype).float()
        grad_gate = (grad_sigmoid * sigmoid * (1.0 - sigmoid)).to(gate.dtype)
    return grad_attn, grad_gate


__all__ = [
    "_gated_attention_bwd_prep_kernel",
    "_qwen35_split_q_gate_bwd_kernel",
    "_qwen35_split_q_gate_fwd_kernel",
    "_transpose_t16_to_16t_kernel",
    "qwen35_fused_gate_bwd_prep",
    "qwen35_lse_heads_first",
    "qwen35_split_q_gate_bwd_triton",
    "qwen35_split_q_gate_fwd_triton",
]
