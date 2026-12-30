# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Isolated SM100 SWA backward using FA4 4.0.0b39 FlashAttentionBackwardSm100.

Canonical forward O and natural-log LSE are inputs; this module never
recomputes or replaces forward. On SM100, Gemma 4 SWA has 16 query heads,
8 KV heads (2:1 GQA), head_dim=256, and causal window (left=1023, right=0).
Locking ``pack_factor=2, head_loop=False`` on ``FlashAttentionBackwardSm100``
folds both query heads per KV head into a single CTA tile, eliminating
``dK/dV`` FP32 accumulation + postprocess overhead and avoiding the ``8192 -> 8193``
heuristic cliff across all sequence lengths ``N >= 16``. Enabling
``deterministic=True`` enforces deterministic ``dQ`` semaphore-ordered
reduction across KV tiles so eager runs and CUDA Graph replays remain
bitwise identical at ``0-ULP``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import torch

from ...common.arch import is_sm100, sm_capability
from flash_attn.cute import config as fa4_config
from flash_attn.cute import interface as fa4

_SWA_WINDOW_LEFT = 1023
_SWA_WINDOW_RIGHT = 0


@lru_cache(maxsize=16)
def _gemma4_swa_bwd_config(
    device_index: int,
    has_cu_seqlens: bool = False,
) -> fa4_config.BwdConfig:
    """Build the validated SM100 2-CTA pack_factor=2 BwdConfig for Gemma 4 SWA D=256."""
    cap = sm_capability(torch.device("cuda", device_index))
    arch_int = cap[0] * 10 + cap[1] if cap is not None else 100
    base_inputs = fa4._get_bwd_inputs(
        arch=arch_int,
        device_index=device_index,
        causal=False,
        local=True,
        deterministic=True,
        dtype="torch.bfloat16",
        head_dim=256,
        head_dim_v=256,
        num_heads=16,
        num_heads_kv=8,
        batch_size=1,
        total_q=8192,
        total_k=8192,
        max_seqlen_q=8192,
        max_seqlen_k=8192,
        has_cu_seqlens=bool(has_cu_seqlens),
        block_sparse_tensors=None,
        V_in_regs=False,
        has_score_mod=False,
        has_score_mod_bwd=False,
        has_softcap=False,
        zero_softmax_scale=False,
        has_mask_mod=False,
        has_learnable_sink=False,
    )
    base_cfg = fa4_config.select_bwd_config(base_inputs)
    return replace(base_cfg, pack_factor=2, head_loop=False)


def _as_aligned_bshd(t: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy BNHD view when trailing stride=1 and outer strides/ptr are 16B-aligned."""
    v = t.detach().transpose(1, 2)
    if v.stride(-1) != 1 or any(s % 8 != 0 for s in v.stride()[:-1]) or (v.data_ptr() & 15) != 0:
        v = v.contiguous()
    return v


def _as_aligned_thd(t: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy 3D [T, H, D] view from [1, H, T, D] when 16B-aligned."""
    v = t.detach().squeeze(0).transpose(0, 1)
    if v.stride(-1) != 1 or any(s % 8 != 0 for s in v.stride()[:-1]) or (v.data_ptr() & 15) != 0:
        v = v.clone() if v.is_contiguous() else v.contiguous()
    return v


def _as_aligned_lse(lse: torch.Tensor, tokens: int) -> torch.Tensor:
    """Return a zero-copy detached LSE view when trailing stride=1 and outer strides/ptr are 16B-aligned."""
    v = lse.detach()
    if v.stride(-1) != 1 or (tokens > 1 and any(s % 4 != 0 for s in v.stride()[:-1])) or (v.data_ptr() & 15) != 0:
        v = v.contiguous()
    return v


def _validate_varlen(q, k, v, o, lse, do, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[1] != 16 or q.shape[-1] != 256 or q.shape[2] < 1:
        raise ValueError("SWA varlen backward requires packed [1,16,T>=1,256] queries")
    total_q = q.shape[2]
    if k.shape != (1, 8, total_q, 256) or v.shape != k.shape or o.shape != q.shape or do.shape != q.shape:
        raise ValueError("SWA varlen backward requires matching packed Q/K/V/O/dO shapes")
    if lse.shape != (1, 16, total_q) or lse.dtype != torch.float32:
        raise ValueError("SWA varlen backward requires natural-log FP32 [1,16,T] LSE")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, o, do)):
        raise TypeError("SWA varlen backward supports BF16 only")
    if q.device.type != "cuda" or any(
        t.device != q.device for t in (k, v, o, lse, do, cu_seqlens_q, cu_seqlens_k)
    ):
        raise ValueError("SWA varlen backward requires one CUDA device")
    if not is_sm100(q.device):
        raise ValueError("SWA varlen backward supports B200/SM100 only")
    if (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_k.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
        or cu_seqlens_q.shape[0] < 2
        or cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_k.dtype != torch.int32
    ):
        raise ValueError("SWA varlen backward requires matching 1D int32 cu_seqlens [B+1]")
    if int(max_seqlen_q) < 1 or int(max_seqlen_k) < 1:
        raise ValueError("SWA varlen backward requires positive max_seqlen_q/k")


def _validate(q, k, v, o, lse, do):
    if q.ndim != 4 or q.shape[0] < 1 or q.shape[1] != 16 or q.shape[-1] != 256 or q.shape[2] < 16:
        raise ValueError("SWA backward candidate requires dense B,16,N>=16,256 queries")
    batch, _, tokens, _ = q.shape
    if k.shape != (batch, 8, tokens, 256) or v.shape != k.shape or o.shape != q.shape or do.shape != q.shape:
        raise ValueError("SWA backward candidate requires matching dense Q/K/V/O/dO shapes")
    if lse.shape != (batch, 16, tokens) or lse.dtype != torch.float32:
        raise ValueError("SWA backward candidate requires natural-log FP32 B,16,N LSE")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, o, do)):
        raise TypeError("SWA backward candidate supports BF16 only")
    if q.device.type != "cuda" or any(t.device != q.device for t in (k, v, o, lse, do)):
        raise ValueError("SWA backward candidate requires one CUDA device")
    if not is_sm100(q.device):
        raise ValueError("SWA backward candidate supports B200/SM100 only")


@torch.no_grad()
def gemma4_swa_backward_cute(q, k, v, o, lse, do):
    """Return BF16 BHND dQ/dK/dV from canonical BHND O and natural-log LSE.

    Dense equal-length self attention only, scale=1, causal window=1024, no MM.
    Uses zero-copy BNHD transpose views when trailing stride=1 and outer
    strides/pointers are 16B-aligned, falling back to contiguous copies only
    for unaligned inputs.
    """
    _validate(q, k, v, o, lse, do)
    torch.cuda.set_device(q.device)
    tokens = q.shape[2]
    qb, kb, vb, ob, dob = (_as_aligned_bshd(t) for t in (q, k, v, o, do))
    lseb = _as_aligned_lse(lse, tokens)
    dq_out = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
    dk_out = torch.empty(k.shape, device=k.device, dtype=torch.bfloat16)
    dv_out = torch.empty(v.shape, device=v.device, dtype=torch.bfloat16)
    device_index = q.device.index if q.device.index is not None else torch.cuda.current_device()
    cfg = _gemma4_swa_bwd_config(device_index)
    fa4._flash_attn_bwd(
        qb,
        kb,
        vb,
        ob,
        dob,
        lseb,
        softmax_scale=1.0,
        causal=False,
        window_size_left=_SWA_WINDOW_LEFT,
        window_size_right=_SWA_WINDOW_RIGHT,
        deterministic=True,
        dq=dq_out.transpose(1, 2),
        dk=dk_out.transpose(1, 2),
        dv=dv_out.transpose(1, 2),
        config=cfg,
    )
    return dq_out, dk_out, dv_out


@torch.no_grad()
def gemma4_swa_backward_cute_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 BHND [1, H, T, 256] dQ/dK/dV for packed varlen SWA (window=1024)."""
    _validate_varlen(q, k, v, o, lse, do, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    torch.cuda.set_device(q.device)
    total_q = q.shape[2]
    qt, kt, vt, ot, dot = (_as_aligned_thd(t) for t in (q, k, v, o, do))
    lset = _as_aligned_lse(lse.squeeze(0), total_q)
    cu_q = cu_seqlens_q.detach().contiguous()
    cu_k = cu_seqlens_k.detach().contiguous()
    # Allocate contiguous [1, T, H, 256] backing buffers so both FA4 [T, H, 256]
    # writes and downstream [1, T, H, 256] RMSNorm+RoPE backward stay zero-copy.
    dq_bthd = torch.empty((1, total_q, 16, 256), device=q.device, dtype=torch.bfloat16)
    dk_bthd = torch.empty((1, total_q, 8, 256), device=k.device, dtype=torch.bfloat16)
    dv_bthd = torch.empty((1, total_q, 8, 256), device=v.device, dtype=torch.bfloat16)
    device_index = q.device.index if q.device.index is not None else torch.cuda.current_device()
    cfg = _gemma4_swa_bwd_config(device_index, has_cu_seqlens=True)
    fa4._flash_attn_bwd(
        qt,
        kt,
        vt,
        ot,
        dot,
        lset,
        softmax_scale=1.0,
        causal=False,
        window_size_left=_SWA_WINDOW_LEFT,
        window_size_right=_SWA_WINDOW_RIGHT,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=int(max_seqlen_q),
        max_seqlen_k=int(max_seqlen_k),
        deterministic=True,
        dq=dq_bthd[0],
        dk=dk_bthd[0],
        dv=dv_bthd[0],
        config=cfg,
    )
    return dq_bthd.transpose(1, 2), dk_bthd.transpose(1, 2), dv_bthd.transpose(1, 2)


__all__ = ["gemma4_swa_backward_cute", "gemma4_swa_backward_cute_varlen"]
