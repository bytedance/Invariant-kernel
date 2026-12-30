# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 CuTe FA4 (``head_dim=64``, ``0-ULP``) bidirectional ViT attention & 2D-RoPE helpers.

Strictly acyclic ``kernels/common/`` module (zero model-package imports) shared by frozen
``head_dim=64`` multimodal Vision Transformers (DeepSeek-V4.1-Flash, Inkling-2-Small):
  1. Single pinned SM100 CuTe FA4 ``FwdConfig`` (:func:`sm100_vit_fa4_config`) with
     ``tile_m=128, tile_n=128, num_splits=1, pack_gqa=False, disable_scheduler_metadata=True,
     is_static_persistent=False, use_clc_scheduler=False, use_dynamic_varlen=False`` —
     guaranteeing exact ``0-ULP`` ``B=1 == B=N`` batch invariance across all resolutions
     and 100% CUDA Graph capture-safety.
  2. Dual-regime in-process ``BIN_BATCH_SEARCH_THRESH`` (``B <= 256`` and ``B > 256``)
     rank-init prewarm (:func:`prewarm_sm100_vit_fa4`) eliminating mid-training
     ``cudaLibraryLoadData`` stalls when video/multi-image microbatches cross 256 images.
  3. Exact CPU-FP32 2D-RoPE ``inv_freq`` (:func:`compute_vit_rope_inv_freq_cpu_fp32`) and
     GPU-cached raster ``(cos, sin)`` lookup (:func:`vit_2d_rope_cos_sin_cpu_cached`,
     :func:`vit_2d_rope_cos_sin_device_cached`) guarded against ``torch.inference_mode``
     and ``FakeTensorMode`` taint.

Zero environment variables are read or mutated inside this module (Decision 0011).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch

from .arch import is_sm100, is_sm103

SM100_VIT_FA4_HEAD_DIM: int = 64
DEFAULT_VIT_ROPE_THETA: float = 10000.0


# ---------------------------------------------------------------------------
# Pinned SM100 CuTe FA4 (head_dim=64) Bidirectional Varlen ViT Attention
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def sm100_vit_fa4_config() -> Any:
    """Single pinned SM100 CuTe FA4 ``FwdConfig`` for frozen ``head_dim=64`` ViT varlen attention.

    Pinning ``tile_m=128, tile_n=128, num_splits=1, pack_gqa=False, q_stage=2, kv_stage=10,
    is_static_persistent=False, use_clc_scheduler=False, use_dynamic_varlen=False`` guarantees:
      - One compiled CuTe kernel across all image counts ``B=1..N`` and resolutions ``1..4096+``
      - Exact ``0-ULP`` ``B=1 == B=N`` batch invariance (fixed KV reduction tile & single split)
      - Zero host sync / zero scheduler metadata kernel (100% CUDA Graph capture-safe).
    """
    from flash_attn.cute.config import FwdConfig, Sm100Registers

    return FwdConfig(
        device_capacity=10,
        tile_m=128,
        tile_n=128,
        mma_pv_is_rs=False,
        intra_wg_overlap=False,
        q_stage=2,
        pack_gqa=False,
        use_clc_scheduler=False,
        is_static_persistent=False,
        use_tma_o=False,
        use_s_ping_pong=False,
        num_splits=1,
        use_2cta_instrs=False,
        registers=Sm100Registers(softmax=200, correction=64, other=48),
        ex2_emu_freq=16,
        ex2_emu_start_frg=1,
        overlap_sO_sQ=False,
        kv_stage=10,
        sm_stats_cross_stage=False,
        use_swapab=False,
        use_dynamic_varlen=False,
        lpt_global=False,
    )


@lru_cache(maxsize=4)
def sm103_vit_fa4_config(max_seqlen: int | None = None, *, use_clc_for_long: bool = True) -> Any:
    """SM103-tuned 0-ULP CuTe FA4 ``FwdConfig`` (static-persistent <=256, CLC >4096, kv_stage=8)."""
    from flash_attn.cute.config import FwdConfig, Sm100Registers

    static_persistent = max_seqlen is not None and 0 < int(max_seqlen) <= 256
    use_clc = (not static_persistent) and bool(use_clc_for_long)
    return FwdConfig(
        device_capacity=10,
        tile_m=128,
        tile_n=128,
        mma_pv_is_rs=False,
        intra_wg_overlap=False,
        q_stage=2,
        pack_gqa=False,
        use_clc_scheduler=use_clc,
        is_static_persistent=static_persistent,
        use_tma_o=False,
        use_s_ping_pong=False,
        num_splits=1,
        use_2cta_instrs=False,
        registers=Sm100Registers(softmax=200, correction=64, other=48),
        ex2_emu_freq=16,
        ex2_emu_start_frg=1,
        overlap_sO_sQ=False,
        kv_stage=8,
        sm_stats_cross_stage=False,
        use_swapab=False,
        use_dynamic_varlen=False,
        lpt_global=False,
    )


def can_use_sm100_vit_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    head_dim: int,
    is_sm100_fn: Callable[[Any], bool] | None = None,
) -> bool:
    """Return True when frozen SM100 CuTe FA4 fast path is eligible (``head_dim=64``, SM100)."""
    if int(head_dim) != SM100_VIT_FA4_HEAD_DIM or not q.is_cuda:
        return False
    sm100_check = is_sm100 if is_sm100_fn is None else is_sm100_fn
    if not sm100_check(q.device):
        return False
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        return False
    return True


def sm100_vit_fa4_varlen_forward(
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    cu_seqlens_i32: torch.Tensor,
    *,
    max_seqlen: int,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run pinned 0-ULP SM100 CuTe FA4 bidirectional varlen attention (``causal=False``)."""
    from flash_attn.cute.interface import _flash_attn_fwd

    target = (
        torch.empty_like(q_bf16)
        if out is None
        else out
    )
    msl = int(max_seqlen)
    if is_sm103(q_bf16.device):
        total_tokens = int(q_bf16.shape[0])
        sp_ok = q_bf16.shape[1] <= 65535 and (cu_seqlens_i32.shape[0] - 1) <= 65535
        cfg = sm103_vit_fa4_config(
            msl if sp_ok else None,
            use_clc_for_long=(total_tokens > 4096) or (not sp_ok),
        )
    else:
        cfg = sm100_vit_fa4_config()
    with torch.cuda.device(q_bf16.device):
        _flash_attn_fwd(
            q_bf16.contiguous(),
            k_bf16.contiguous(),
            v_bf16.contiguous(),
            cu_seqlens_q=cu_seqlens_i32,
            cu_seqlens_k=cu_seqlens_i32,
            max_seqlen_q=msl,
            max_seqlen_k=msl,
            softmax_scale=float(softmax_scale),
            causal=False,
            num_splits=1,
            pack_gqa=False,
            disable_scheduler_metadata=True,
            return_lse=False,
            out=target,
            config=cfg,
        )
    return target


def prewarm_sm100_vit_fa4(
    device: torch.device | str,
    *,
    num_heads: int = 16,
    head_dim: int = SM100_VIT_FA4_HEAD_DIM,
    can_use_fn: Callable[..., bool] | None = None,
    attn_fn: Callable[..., torch.Tensor] | None = None,
) -> tuple[int, ...]:
    """Pre-compile both SM100 CuTe FA4 ViT varlen regimes (``B <= 256`` and ``B > 256``).

    ``flash_attn.cute.interface._flash_attn_fwd`` caches compiled CuTe kernels strictly
    in-process and switches its ``compile_key`` (``cu_total_m_blocks`` /
    ``blocks_to_batch_idx``) once ``num_images > BIN_BATCH_SEARCH_THRESH`` (256).
    Warming both regimes once in parallel at rank init (~2.5 s, ~4 MiB transient HBM)
    with distinct non-singleton tensors (``seq_len=8``, ``B in (2, thresh + 1)``)
    eliminates mid-training ``+2.7 s`` per-rank ``cudaLibraryLoadData`` stalls when
    different ranks cross 256 images/step on different steps.
    """
    dev = torch.device(device)
    if dev.type != "cuda" or int(head_dim) != SM100_VIT_FA4_HEAD_DIM:
        return ()
    nh = max(2, int(num_heads))
    hd = int(head_dim)
    seq_len = 8

    thresh = 256
    try:
        import flash_attn.cute.interface as _fa_iface

        thresh = max(1, int(getattr(_fa_iface, "BIN_BATCH_SEARCH_THRESH", 256)))
    except Exception:
        pass

    eligibility = can_use_sm100_vit_fa4 if can_use_fn is None else can_use_fn
    scale = float(hd**-0.5)
    batch_sizes = (2, thresh + 1)
    warmed: list[int] = []
    with torch.no_grad():
        probe = torch.empty((2, nh, hd), device=dev, dtype=torch.bfloat16)
        if not eligibility(probe, probe, probe, head_dim=hd):
            return ()
        del probe
        for b in batch_sizes:
            t = b * seq_len
            q = torch.zeros((t, nh, hd), device=dev, dtype=torch.bfloat16)
            k = torch.zeros((t, nh, hd), device=dev, dtype=torch.bfloat16)
            v = torch.zeros((t, nh, hd), device=dev, dtype=torch.bfloat16)
            cu = torch.arange(0, t + 1, seq_len, device=dev, dtype=torch.int32)
            if attn_fn is not None:
                _ = attn_fn(q, k, v, cu, max_seqlen=seq_len)
            else:
                _ = sm100_vit_fa4_varlen_forward(
                    q, k, v, cu, max_seqlen=seq_len, softmax_scale=scale
                )
            warmed.append(int(b))
            del q, k, v, cu
    return tuple(warmed)


# ---------------------------------------------------------------------------
# Explicit CPU-FP32 2D-RoPE inv_freq & GPU-Cached Raster (cos, sin) Tables
# ---------------------------------------------------------------------------


def in_fake_tensor_mode() -> bool:
    """Return True when executing inside a PyTorch ``FakeTensorMode`` trace."""
    try:
        from torch._guards import detect_fake_mode

        return detect_fake_mode() is not None
    except Exception:
        return False


def normalize_cuda_device(
    device: torch.device | str,
    *,
    fake_mode: bool | None = None,
) -> torch.device:
    """Resolve unindexed ``cuda`` to canonical ``cuda:<current_device>`` outside FakeTensorMode."""
    target = torch.device(device)
    is_fake = in_fake_tensor_mode() if fake_mode is None else bool(fake_mode)
    if target.type == "cuda" and target.index is None and not is_fake:
        return torch.device("cuda", torch.cuda.current_device())
    return target


def compute_vit_rope_inv_freq_cpu_fp32(
    *,
    rope_dim: int,
    rope_theta: float = DEFAULT_VIT_ROPE_THETA,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute frozen 2D-RoPE ``inv_freq`` strictly on CPU in FP32 before moving to ``device``.

    Computes ``1.0 / (rope_theta ** (arange(0, rope_dim, 2, fp32) / rope_dim))`` inside
    ``torch.device("cpu")`` to prevent 1-ULP CUDA-vs-CPU ``powf`` drift when
    ``torch.set_default_device("cuda")`` is active in vLLM or inference harnesses.
    """
    dim = int(rope_dim)
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"rope_dim must be positive and even, got {rope_dim}")
    with torch.device("cpu"):
        exponents = torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)
        inv_freq_cpu = 1.0 / (float(rope_theta) ** exponents)
    if device is None:
        return inv_freq_cpu
    return inv_freq_cpu.to(device=torch.device(device), dtype=torch.float32)


@lru_cache(maxsize=64)
def vit_2d_rope_cos_sin_cpu_cached(
    n_h: int,
    n_w: int,
    rope_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached CPU-FP32 0-indexed raster 2D-RoPE ``(cos, sin)`` ``[n_h * n_w, rope_dim]``.

    Runs inside ``torch.inference_mode(False), torch.no_grad(), torch.device("cpu")``
    so cached tables never retain ``inference_mode`` taint when reused across rollout
    and training backward.
    """
    with torch.inference_mode(False), torch.no_grad(), torch.device("cpu"):
        inv_freq = compute_vit_rope_inv_freq_cpu_fp32(rope_dim=rope_dim, rope_theta=rope_theta)
        hpos = torch.arange(n_h, dtype=torch.int64).unsqueeze(1).expand(n_h, n_w)
        wpos = torch.arange(n_w, dtype=torch.int64).unsqueeze(0).expand(n_h, n_w)
        freqs = torch.stack((hpos, wpos), dim=-1).reshape(-1, 2, 1).to(torch.float32) * inv_freq
        freqs = freqs.flatten(1)  # [n_h * n_w, rope_dim]: [:rope_dim//2]=hpos, [rope_dim//2:]=wpos
        return freqs.cos().contiguous(), freqs.sin().contiguous()


@lru_cache(maxsize=256)
def vit_2d_rope_cos_sin_device_cached(
    n_h: int,
    n_w: int,
    rope_dim: int,
    rope_theta: float,
    device_str: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached device copy of exact CPU-FP32 raster 2D-RoPE ``(cos, sin)`` (0-ULP identical).

    Uploads each unique ``(n_h, n_w)`` grid table once to ``device_str`` (~5-15 MiB total
    across multimodal batches) so metadata builders concatenate on GPU in ~0.2 ms
    instead of per-step synchronous CPU ``torch.cat`` + ``pin_memory()``.
    """
    with torch.inference_mode(False), torch.no_grad():
        cos_cpu, sin_cpu = vit_2d_rope_cos_sin_cpu_cached(n_h, n_w, rope_dim, rope_theta)
        target = torch.device(device_str)
        if target.type == "cpu":
            return cos_cpu, sin_cpu
        return (
            cos_cpu.to(device=target, dtype=torch.float32).contiguous(),
            sin_cpu.to(device=target, dtype=torch.float32).contiguous(),
        )


__all__ = [
    "DEFAULT_VIT_ROPE_THETA",
    "SM100_VIT_FA4_HEAD_DIM",
    "can_use_sm100_vit_fa4",
    "compute_vit_rope_inv_freq_cpu_fp32",
    "in_fake_tensor_mode",
    "normalize_cuda_device",
    "prewarm_sm100_vit_fa4",
    "sm100_vit_fa4_config",
    "sm100_vit_fa4_varlen_forward",
    "vit_2d_rope_cos_sin_cpu_cached",
    "vit_2d_rope_cos_sin_device_cached",
]
