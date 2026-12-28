# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified 0-ULP SM100 32L 2D-RoPE ViT + Trainable Aligner core for DeepSeek-V4.1.

Shared identically by vLLM rollout and HF/VeOmni training. Matches the
official DeepSeek-V4.1 vision encoder and VeOmni ``deepseek_v41_vision``:

- **Frozen 32-layer ViT backbone** (``@torch.no_grad()``):
  - ``PatchEmbed``: ``Linear(3 * 14 * 14 = 588 -> 1024, bias=True)`` (zero-pads
    ``K = 588 -> 640`` on SM100 for exact ``0-ULP`` ``UMMA_K=16`` ``sm100_core`` execution).
  - 32 Blocks: ``RMSNorm(1024, eps=1e-6)`` (FP32 weight) -> ``wqkv`` (bias) ->
    half-split (NeoX) 2D-RoPE with explicit **CPU-FP32 ``inv_freq``** (``hpos`` in
    ``[:16]``, ``wpos`` in ``[16:]``) -> deterministic bidirectional per-image
    varlen attention (``0-ULP`` ``B=1 == B=N``) -> ``wo`` (bias) -> residual add ->
    ``RMSNorm(1024, eps=1e-6)`` -> SwiGLU ``w1 (1024 -> 5632, no bias)`` ->
    ``silu(gate) * up`` -> ``w2 (2816 -> 1024, no bias)`` -> residual add.
  - Final ``RMSNorm(1024, eps=1e-6)``.
- **Trainable Aligner** (``0-ULP`` forward parity + exact autograd backward):
  - ``downsample_ratio=3`` right/bottom zero-pad + ``3x3`` ``F.unfold``
    (exact ``(c, kh, kw)`` channel-outer feature order -> ``9216``) ->
    ``w1 (9216 -> 5120, bias=True)`` -> ATen ``F.gelu(..., approximate="none")``
    in FP32 (NEVER Triton ``libdevice.erf``, eliminating ``TRITON_LIBDEVICE_PATH``
    drift between vLLM and VeOmni) -> ``w2 (5120 -> 5120, bias=True)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..common.arch import is_sm100
from ..common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from ..common.dummy_buf import get_dummy_out_buf
from ..common.linear.sm100_core import (
    DEFAULT_SPEC,
    INF_M,
    Sm100LinearDispatcher,
    run_sm100_bf16_padded_n_linear,
)
from ..common.training_vision import matmul_persistent
from ..common.triton_ptx_math import tl_cvt_bf16_round
from ..common.vit_fa4 import (
    can_use_sm100_vit_fa4,
    compute_vit_rope_inv_freq_cpu_fp32,
    in_fake_tensor_mode as _in_fake_tensor_mode,
    normalize_cuda_device,
    prewarm_sm100_vit_fa4,
    sm100_vit_fa4_config as _dsv41_vit_sm100_fa4_config,
    sm100_vit_fa4_varlen_forward,
    vit_2d_rope_cos_sin_cpu_cached as _vision_cos_sin_cpu_cached,
    vit_2d_rope_cos_sin_device_cached as _vision_cos_sin_device_cached,
)


# ---------------------------------------------------------------------------
# Frozen DeepSeek-V4.1-Flash ViT & Aligner constants
# ---------------------------------------------------------------------------

DSV41_VIT_HIDDEN_SIZE: int = 1024
DSV41_VIT_NUM_LAYERS: int = 32
DSV41_VIT_NUM_HEADS: int = 16
DSV41_VIT_HEAD_DIM: int = DSV41_VIT_HIDDEN_SIZE // DSV41_VIT_NUM_HEADS  # 64
DSV41_VIT_ROPE_DIM: int = DSV41_VIT_HEAD_DIM // 2  # 32
DSV41_VIT_INTERMEDIATE_SIZE: int = 2816
DSV41_VIT_PATCH_SIZE: int = 14
DSV41_VIT_NUM_CHANNELS: int = 3
DSV41_VIT_PATCH_DIM: int = (
    DSV41_VIT_NUM_CHANNELS * DSV41_VIT_PATCH_SIZE * DSV41_VIT_PATCH_SIZE
)  # 588
DSV41_VIT_PATCH_DIM_PADDED: int = 640  # align64(588) for SM100 UMMA_K=16
DSV41_VIT_RMS_NORM_EPS: float = 1e-6
DSV41_VIT_ROPE_THETA: float = 10000.0
DSV41_VIT_DOWNSAMPLE_RATIO: int = 3
DSV41_ALIGNER_IN_DIM: int = (
    DSV41_VIT_HIDDEN_SIZE * DSV41_VIT_DOWNSAMPLE_RATIO * DSV41_VIT_DOWNSAMPLE_RATIO
)  # 9216
DSV41_TEXT_HIDDEN_SIZE: int = 5120
DSV41_VIT_SOFTMAX_SCALE: float = DSV41_VIT_HEAD_DIM**-0.5  # 0.125 exact

# Image span delimiter token types matching the official DeepSeek-V4.1 image processor.
DSV41_IMAGE_START: int = 0
DSV41_IMAGE: int = 1
DSV41_IMAGE_NEW_LINE: int = 2
DSV41_IMAGE_END: int = 3

_LOG2E: float = 1.4426950408889634
_VIT_ATTN_BLOCK_M: int = 128
_VIT_ATTN_BLOCK_N: int = 64
_VIT_ATTN_NUM_STAGES: int = 4
_VIT_RMS_BLOCK_DIM: int = 1024
_VIT_ELEM_BLOCK_N: int = 256


# ---------------------------------------------------------------------------
# SM100 BF16 dense linear dispatcher (0-ULP sequential UMMA_K=16 chain)
# ---------------------------------------------------------------------------

DSV41_VIT_SM100_DISPATCH: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    (1024, 640): ((INF_M, DEFAULT_SPEC),),  # patch_embed.proj (K=588 zero-padded to 640)
    (3072, 1024): ((INF_M, DEFAULT_SPEC),),  # attn.wqkv
    (1024, 1024): ((INF_M, DEFAULT_SPEC),),  # attn.wo
    (5632, 1024): ((INF_M, DEFAULT_SPEC),),  # mlp.w1 (2 * 2816)
    (1024, 2816): ((INF_M, DEFAULT_SPEC),),  # mlp.w2
    (5120, 9216): ((INF_M, DEFAULT_SPEC),),  # aligner.w1
    (5120, 5120): ((INF_M, DEFAULT_SPEC),),  # aligner.w2
}

_load_deep_gemm = make_deep_gemm_loader(
    required_version=DEFAULT_DEEP_GEMM_VERSION,
    consumer_label="DeepSeek-V4.1 ViT SM100 linear",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)

_DSV41_VIT_LINEAR_DISPATCHER = Sm100LinearDispatcher(
    model_name="DeepSeek-V4.1 ViT",
    dispatch_by_nk=DSV41_VIT_SM100_DISPATCH,
    default_spec=DEFAULT_SPEC,
    default_load_deep_gemm_fn=_load_deep_gemm,
)


# ---------------------------------------------------------------------------
# Weight & metadata dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepseekV41VisionLayerWeights:
    """Zero-copy parameter bundle for one DeepSeek-V4.1 ViT encoder block."""

    norm1_weight: torch.Tensor
    wqkv_weight: torch.Tensor
    wqkv_bias: torch.Tensor | None
    wo_weight: torch.Tensor
    wo_bias: torch.Tensor | None
    norm2_weight: torch.Tensor
    w1_weight: torch.Tensor
    w2_weight: torch.Tensor

    def iter_tensors(self) -> tuple[torch.Tensor, ...]:
        tensors: list[torch.Tensor] = [
            self.norm1_weight,
            self.wqkv_weight,
            self.wo_weight,
            self.norm2_weight,
            self.w1_weight,
            self.w2_weight,
        ]
        if self.wqkv_bias is not None:
            tensors.append(self.wqkv_bias)
        if self.wo_bias is not None:
            tensors.append(self.wo_bias)
        return tuple(tensors)


@dataclass(frozen=True)
class DeepseekV41VisionWeights:
    """Zero-copy parameter bundle for the DeepSeek-V4.1 32L ViT + Aligner."""

    patch_embed_weight: torch.Tensor
    patch_embed_bias: torch.Tensor | None
    layers: tuple[DeepseekV41VisionLayerWeights, ...]
    norm_weight: torch.Tensor
    aligner_w1_weight: torch.Tensor
    aligner_w1_bias: torch.Tensor | None
    aligner_w2_weight: torch.Tensor
    aligner_w2_bias: torch.Tensor | None
    hidden_size: int = DSV41_VIT_HIDDEN_SIZE
    num_heads: int = DSV41_VIT_NUM_HEADS
    head_dim: int = DSV41_VIT_HEAD_DIM
    intermediate_size: int = DSV41_VIT_INTERMEDIATE_SIZE
    patch_size: int = DSV41_VIT_PATCH_SIZE
    rms_norm_eps: float = DSV41_VIT_RMS_NORM_EPS
    rope_theta: float = DSV41_VIT_ROPE_THETA
    downsample_ratio: int = DSV41_VIT_DOWNSAMPLE_RATIO

    def __post_init__(self) -> None:
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) != num_heads * head_dim "
                f"({self.num_heads} * {self.head_dim})"
            )
        if self.head_dim % 4 != 0:
            raise ValueError(f"2D RoPE requires head_dim % 4 == 0, got {self.head_dim}")

    def backbone_any_requires_grad(self) -> bool:
        base = [self.patch_embed_weight, self.norm_weight]
        if self.patch_embed_bias is not None:
            base.append(self.patch_embed_bias)
        if any(t.requires_grad for t in base):
            return True
        return any(t.requires_grad for layer in self.layers for t in layer.iter_tensors())

    def aligner_any_requires_grad(self) -> bool:
        tensors = [self.aligner_w1_weight, self.aligner_w2_weight]
        if self.aligner_w1_bias is not None:
            tensors.append(self.aligner_w1_bias)
        if self.aligner_w2_bias is not None:
            tensors.append(self.aligner_w2_bias)
        return any(t.requires_grad for t in tensors)


@dataclass(frozen=True)
class DeepseekV41VisionMetadata:
    """Precomputed packed-image ViT metadata (zero host sync during forward)."""

    grids: tuple[tuple[int, int], ...]
    cu_seqlens: torch.Tensor  # int32 [num_images + 1]
    rope_cos: torch.Tensor  # float32 [total_patches, head_dim // 2]
    rope_sin: torch.Tensor  # float32 [total_patches, head_dim // 2]
    max_seqlen: int
    num_images: int
    num_patches: int
    num_llm_tokens: int


# ---------------------------------------------------------------------------
# Explicit CPU-FP32 2D-RoPE inv_freq & cos/sin tables
# ---------------------------------------------------------------------------


def compute_dsv41_vit_rope_inv_freq(
    *,
    rope_dim: int = DSV41_VIT_ROPE_DIM,
    rope_theta: float = DSV41_VIT_ROPE_THETA,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute frozen 2D-RoPE ``inv_freq`` strictly on CPU in FP32 before moving to ``device``."""
    return compute_vit_rope_inv_freq_cpu_fp32(
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        device=device,
    )


def compute_dsv41_vit_rope_cos_sin(
    n_h: int,
    n_w: int,
    *,
    rope_dim: int = DSV41_VIT_ROPE_DIM,
    rope_theta: float = DSV41_VIT_ROPE_THETA,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic CPU-FP32-computed 2D-RoPE ``(cos, sin)`` ``[n_h * n_w, rope_dim]``."""
    if n_h <= 0 or n_w <= 0:
        raise ValueError(f"n_h and n_w must be positive, got {(n_h, n_w)}")
    cos_cpu, sin_cpu = _vision_cos_sin_cpu_cached(int(n_h), int(n_w), int(rope_dim), float(rope_theta))
    if device is None:
        return cos_cpu, sin_cpu
    target = torch.device(device)
    if target.type == "cpu":
        return cos_cpu, sin_cpu
    return (
        cos_cpu.to(device=target, non_blocking=target.type == "cuda"),
        sin_cpu.to(device=target, non_blocking=target.type == "cuda"),
    )


def _normalize_grids(grids: Sequence[Sequence[int]] | torch.Tensor) -> tuple[tuple[int, int], ...]:
    if isinstance(grids, torch.Tensor):
        if grids.ndim != 2 or int(grids.shape[1]) != 2:
            raise ValueError(f"grids tensor must have shape [num_images, 2], got {tuple(grids.shape)}")
        raw = grids.detach().cpu().tolist()  # host-sync-ok: tiny [num_images, 2] grid metadata
    else:
        raw = [list(g) for g in grids]
    out: list[tuple[int, int]] = []
    for row in raw:
        if len(row) != 2:
            raise ValueError(f"Each grid entry must be (n_h, n_w), got {row!r}")
        row_h, row_w = row
        nh, nw = int(row_h), int(row_w)
        if nh <= 0 or nw <= 0:
            raise ValueError(f"Grid dimensions must be positive, got {(nh, nw)}")
        out.append((nh, nw))
    return tuple(out)


def build_dsv41_vit_metadata(
    grids: Sequence[Sequence[int]] | torch.Tensor,
    device: torch.device | str,
    *,
    rope_dim: int = DSV41_VIT_ROPE_DIM,
    rope_theta: float = DSV41_VIT_ROPE_THETA,
    downsample_ratio: int = DSV41_VIT_DOWNSAMPLE_RATIO,
) -> DeepseekV41VisionMetadata:
    """Build packed-image metadata (`cu_seqlens`, CPU-FP32 2D-RoPE tables) on ``device``."""
    fake_mode = _in_fake_tensor_mode()
    target_device = normalize_cuda_device(device, fake_mode=fake_mode)
    norm_grids = _normalize_grids(grids)
    num_images = len(norm_grids)
    r = int(downsample_ratio)
    if r <= 0:
        raise ValueError(f"downsample_ratio must be positive, got {downsample_ratio}")

    if num_images == 0:
        empty_cs = torch.empty((0, int(rope_dim)), dtype=torch.float32, device=target_device)
        return DeepseekV41VisionMetadata(
            grids=(),
            cu_seqlens=torch.zeros((1,), dtype=torch.int32, device=target_device),
            rope_cos=empty_cs,
            rope_sin=empty_cs.clone(),
            max_seqlen=0,
            num_images=0,
            num_patches=0,
            num_llm_tokens=0,
        )

    cu: list[int] = [0]
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    max_seqlen = 0
    num_llm_tokens = 0
    use_device_cache = target_device.type == "cuda" and not fake_mode
    device_key = str(target_device)
    for nh, nw in norm_grids:
        seq_len = nh * nw
        cu.append(cu[-1] + seq_len)
        max_seqlen = max(max_seqlen, seq_len)
        num_llm_tokens += math.ceil(nh / r) * math.ceil(nw / r)
        if use_device_cache:
            c, s = _vision_cos_sin_device_cached(nh, nw, int(rope_dim), float(rope_theta), device_key)
        else:
            c, s = _vision_cos_sin_cpu_cached(nh, nw, int(rope_dim), float(rope_theta))
        cos_parts.append(c)
        sin_parts.append(s)

    if cu[-1] >= 2**31:
        raise ValueError(f"Packed ViT patch count overflows int32 cu_seqlens: {cu[-1]}")

    if use_device_cache:
        cos_t = torch.cat(cos_parts, dim=0)
        sin_t = torch.cat(sin_parts, dim=0)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=target_device)
    else:
        non_blocking = target_device.type == "cuda"
        cos_cpu = torch.cat(cos_parts, dim=0)
        sin_cpu = torch.cat(sin_parts, dim=0)
        cu_cpu = torch.tensor(cu, dtype=torch.int32)
        if non_blocking:
            cos_t = cos_cpu.pin_memory().to(target_device, non_blocking=True)
            sin_t = sin_cpu.pin_memory().to(target_device, non_blocking=True)
            cu_t = cu_cpu.pin_memory().to(target_device, non_blocking=True)
        else:
            cos_t = cos_cpu.to(target_device)
            sin_t = sin_cpu.to(target_device)
            cu_t = cu_cpu.to(target_device)

    return DeepseekV41VisionMetadata(
        grids=norm_grids,
        cu_seqlens=cu_t,
        rope_cos=cos_t,
        rope_sin=sin_t,
        max_seqlen=max_seqlen,
        num_images=num_images,
        num_patches=cu[-1],
        num_llm_tokens=num_llm_tokens,
    )


# ---------------------------------------------------------------------------
# Deterministic Triton Kernels (64-bit addressing, enable_fp_fusion=False)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["eps"])
def _dsv41_vit_rms_norm_kernel(
    X_PTR,
    W_PTR,
    Y_PTR,
    stride_x,
    stride_y,
    eps,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    """Fixed-width FP32-stats + FP32-weight RMSNorm (0-ULP batch invariant)."""
    row = tl.program_id(0).to(tl.int64)
    sx = stride_x + tl.zeros((), dtype=tl.int64)
    sy = stride_y + tl.zeros((), dtype=tl.int64)
    if DIM <= BLOCK_DIM:
        cols = tl.arange(0, BLOCK_DIM).to(tl.int64)
        mask = cols < DIM
        x = tl.load(X_PTR + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_PTR + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.div_rn(tl.sum(x * x, axis=0), float(DIM))
        rstd = tl.math.rsqrt(mean_sq + eps)
        y = w * (x * rstd)
        tl.store(Y_PTR + row * sy + cols, y.to(Y_PTR.dtype.element_ty), mask=mask)
    else:
        sum_sq = tl.zeros((), dtype=tl.float32)
        for c0 in range(0, DIM, BLOCK_DIM):
            cols = c0 + tl.arange(0, BLOCK_DIM).to(tl.int64)
            mask = cols < DIM
            x = tl.load(X_PTR + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq = sum_sq + tl.sum(x * x, axis=0)
        rstd = tl.math.rsqrt(tl.div_rn(sum_sq, float(DIM)) + eps)
        for c0 in range(0, DIM, BLOCK_DIM):
            cols = c0 + tl.arange(0, BLOCK_DIM).to(tl.int64)
            mask = cols < DIM
            x = tl.load(X_PTR + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_PTR + cols, mask=mask, other=0.0).to(tl.float32)
            y = w * (x * rstd)
            tl.store(Y_PTR + row * sy + cols, y.to(Y_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _dsv41_vit_bias_add_kernel(
    X_PTR,
    BIAS_PTR,
    OUT_PTR,
    M,
    N,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
):
    """Exact FP32->BF16 bias add ``bf16(x.f32 + bias.f32)``."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m64 = M + tl.zeros((), dtype=tl.int64)
    n64 = N + tl.zeros((), dtype=tl.int64)
    sxm = stride_xm + tl.zeros((), dtype=tl.int64)
    som = stride_om + tl.zeros((), dtype=tl.int64)
    mask = (row < m64) & (cols < n64)
    x = tl.load(X_PTR + row * sxm + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(BIAS_PTR + cols, mask=cols < n64, other=0.0).to(tl.float32)
    tl.store(OUT_PTR + row * som + cols, (x + b).to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit
def _dsv41_vit_qkv_bias_half_rope_kernel(
    QKV_PTR,
    BIAS_PTR,
    COS_PTR,
    SIN_PTR,
    Q_OUT_PTR,
    K_OUT_PTR,
    V_OUT_PTR,
    stride_qkv_t,
    stride_cos_t,
    stride_sin_t,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Fused QKV bias add + half-split 2D-RoPE on Q/K + contiguous ``[T, H, D]`` pack.

    Matches the official DeepSeek-V4.1 vision ``apply_rotary`` contract:
    ``x1 = x[..., :D//2]``, ``x2 = x[..., D//2:]``,
    ``out1 = x1 * cos - x2 * sin``, ``out2 = x2 * cos + x1 * sin``.
    """
    token = tl.program_id(0).to(tl.int64)
    head = (
        tl.program_id(1).to(tl.int64) * BLOCK_HEADS
        + tl.arange(0, BLOCK_HEADS)[:, None].to(tl.int64)
    )
    half_dim: tl.constexpr = HEAD_DIM // 2
    col_h = tl.arange(0, BLOCK_HALF)[None, :].to(tl.int64)
    half_mask = col_h < half_dim
    mask = (head < NUM_HEADS) & half_mask

    h_dim: tl.constexpr = NUM_HEADS * HEAD_DIM
    c1 = head * HEAD_DIM + col_h
    c2 = c1 + half_dim
    out_c1 = token * h_dim + c1
    out_c2 = token * h_dim + c2

    scos = stride_cos_t + tl.zeros((), dtype=tl.int64)
    ssin = stride_sin_t + tl.zeros((), dtype=tl.int64)
    sqkv = stride_qkv_t + tl.zeros((), dtype=tl.int64)
    cos = tl.load(COS_PTR + token * scos + col_h, mask=half_mask, other=1.0).to(tl.float32)
    sin = tl.load(SIN_PTR + token * ssin + col_h, mask=half_mask, other=0.0).to(tl.float32)

    qkv_base = QKV_PTR + token * sqkv

    # Q (offset 0)
    q1 = tl.load(qkv_base + c1, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(qkv_base + c2, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        q1 = tl_cvt_bf16_round(q1 + tl.load(BIAS_PTR + c1, mask=mask, other=0.0).to(tl.float32))
        q2 = tl_cvt_bf16_round(q2 + tl.load(BIAS_PTR + c2, mask=mask, other=0.0).to(tl.float32))
    tl.store(Q_OUT_PTR + out_c1, (q1 * cos - q2 * sin).to(tl.bfloat16), mask=mask)
    tl.store(Q_OUT_PTR + out_c2, (q2 * cos + q1 * sin).to(tl.bfloat16), mask=mask)

    # K (offset h_dim)
    k1 = tl.load(qkv_base + h_dim + c1, mask=mask, other=0.0).to(tl.float32)
    k2 = tl.load(qkv_base + h_dim + c2, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        k1 = tl_cvt_bf16_round(k1 + tl.load(BIAS_PTR + h_dim + c1, mask=mask, other=0.0).to(tl.float32))
        k2 = tl_cvt_bf16_round(k2 + tl.load(BIAS_PTR + h_dim + c2, mask=mask, other=0.0).to(tl.float32))
    tl.store(K_OUT_PTR + out_c1, (k1 * cos - k2 * sin).to(tl.bfloat16), mask=mask)
    tl.store(K_OUT_PTR + out_c2, (k2 * cos + k1 * sin).to(tl.bfloat16), mask=mask)

    # V (offset 2 * h_dim; bias add + pack, no RoPE)
    v1 = tl.load(qkv_base + 2 * h_dim + c1, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(qkv_base + 2 * h_dim + c2, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        v1 = tl_cvt_bf16_round(v1 + tl.load(BIAS_PTR + 2 * h_dim + c1, mask=mask, other=0.0).to(tl.float32))
        v2 = tl_cvt_bf16_round(v2 + tl.load(BIAS_PTR + 2 * h_dim + c2, mask=mask, other=0.0).to(tl.float32))
    tl.store(V_OUT_PTR + out_c1, v1.to(tl.bfloat16), mask=mask)
    tl.store(V_OUT_PTR + out_c2, v2.to(tl.bfloat16), mask=mask)


@triton.jit
def _dsv41_vit_half_rope_qk_kernel(
    Q_PTR,
    K_PTR,
    COS_PTR,
    SIN_PTR,
    Q_OUT_PTR,
    K_OUT_PTR,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_cos_t,
    stride_sin_t,
    stride_qot,
    stride_qoh,
    stride_kot,
    stride_koh,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Standalone deterministic half-split 2D-RoPE on ``[T, H, D]`` Q & K."""
    token = tl.program_id(0).to(tl.int64)
    head = (
        tl.program_id(1).to(tl.int64) * BLOCK_HEADS
        + tl.arange(0, BLOCK_HEADS)[:, None].to(tl.int64)
    )
    half_dim: tl.constexpr = HEAD_DIM // 2
    col_h = tl.arange(0, BLOCK_HALF)[None, :].to(tl.int64)
    half_mask = col_h < half_dim
    mask = (head < NUM_HEADS) & half_mask

    z64 = tl.zeros((), dtype=tl.int64)
    cos = tl.load(COS_PTR + token * (stride_cos_t + z64) + col_h, mask=half_mask, other=1.0).to(tl.float32)
    sin = tl.load(SIN_PTR + token * (stride_sin_t + z64) + col_h, mask=half_mask, other=0.0).to(tl.float32)

    q_base = Q_PTR + token * (stride_qt + z64) + head * (stride_qh + z64) + col_h
    q1 = tl.load(q_base, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_base + half_dim, mask=mask, other=0.0).to(tl.float32)
    qo_base = Q_OUT_PTR + token * (stride_qot + z64) + head * (stride_qoh + z64) + col_h
    tl.store(qo_base, (q1 * cos - q2 * sin).to(Q_OUT_PTR.dtype.element_ty), mask=mask)
    tl.store(qo_base + half_dim, (q2 * cos + q1 * sin).to(Q_OUT_PTR.dtype.element_ty), mask=mask)

    k_base = K_PTR + token * (stride_kt + z64) + head * (stride_kh + z64) + col_h
    k1 = tl.load(k_base, mask=mask, other=0.0).to(tl.float32)
    k2 = tl.load(k_base + half_dim, mask=mask, other=0.0).to(tl.float32)
    ko_base = K_OUT_PTR + token * (stride_kot + z64) + head * (stride_koh + z64) + col_h
    tl.store(ko_base, (k1 * cos - k2 * sin).to(K_OUT_PTR.dtype.element_ty), mask=mask)
    tl.store(ko_base + half_dim, (k2 * cos + k1 * sin).to(K_OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["total_tokens", "qk_scale_log2"])
def _dsv41_vit_attn_varlen_kernel(
    Q_PTR,
    K_PTR,
    V_PTR,
    OUT_PTR,
    CU_SEQLENS_PTR,
    total_tokens,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    qk_scale_log2,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Deterministic bidirectional per-image varlen attention (``0-ULP`` ``B=1 == B=N``)."""
    q_tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    img_idx = tl.program_id(2).to(tl.int64)

    z64 = tl.zeros((), dtype=tl.int64)
    t64 = total_tokens + z64
    seq_start = tl.load(CU_SEQLENS_PTR + img_idx).to(tl.int64)
    seq_end = tl.load(CU_SEQLENS_PTR + img_idx + 1).to(tl.int64)
    tl.device_assert(
        (seq_start >= 0) & (seq_end >= seq_start) & (seq_end <= t64),
        "dsv41_vit cu_seqlens out of bounds",
    )
    seq_len = seq_end - seq_start

    q_start = q_tile * BLOCK_M
    if q_start >= seq_len:
        return

    offs_m = q_start + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
    m_valid = offs_m < seq_len
    d_valid = offs_d < HEAD_DIM
    q_mask = m_valid[:, None] & d_valid[None, :]

    sqt = stride_qt + z64
    sqh = stride_qh + z64
    sqd = stride_qd + z64
    skt = stride_kt + z64
    skh = stride_kh + z64
    skd = stride_kd + z64
    svt = stride_vt + z64
    svh = stride_vh + z64
    svd = stride_vd + z64
    sot = stride_ot + z64
    soh = stride_oh + z64
    sod = stride_od + z64

    q_ptrs = Q_PTR + (seq_start + offs_m)[:, None] * sqt + head * sqh + offs_d[None, :] * sqd
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)
    for kv_start in range(0, seq_len, BLOCK_N):
        offs_n = kv_start + offs_n_base
        n_valid = offs_n < seq_len
        kv_mask = n_valid[:, None] & d_valid[None, :]

        k_ptrs = K_PTR + (seq_start + offs_n)[:, None] * skt + head * skh + offs_d[None, :] * skd
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(n_valid[None, :], qk * qk_scale_log2, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v_ptrs = V_PTR + (seq_start + offs_n)[:, None] * svt + head * svh + offs_d[None, :] * svd
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc, out_dtype=tl.float32)
        m_i = m_ij

    out = tl.div_rn(acc, l_i[:, None]).to(tl.bfloat16)
    out_ptrs = OUT_PTR + (seq_start + offs_m)[:, None] * sot + head * soh + offs_d[None, :] * sod
    tl.store(out_ptrs, out, mask=q_mask)


@triton.jit(do_not_specialize=["M"])
def _dsv41_vit_swiglu_kernel(
    GATE_UP_PTR,
    OUT_PTR,
    M,
    INTER,
    stride_in,
    stride_out,
    BLOCK_N: tl.constexpr,
):
    """Exact FP32->BF16 SwiGLU ``bf16(silu(gate) * up)`` for ViT MLP."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    inter64 = INTER + z64
    mask = (row < (M + z64)) & (cols < inter64)

    in_row = GATE_UP_PTR + row * (stride_in + z64)
    gate = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_row + inter64 + cols, mask=mask, other=0.0).to(tl.float32)
    silu_g = gate * tl.sigmoid(gate)
    tl.store(OUT_PTR + row * (stride_out + z64) + cols, (silu_g * up).to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _dsv41_vit_residual_add_kernel(
    HIDDEN_PTR,
    UPDATE_PTR,
    M,
    N,
    stride_h,
    stride_u,
    BLOCK_N: tl.constexpr,
):
    """In-place exact FP32->BF16 residual add ``hidden = bf16(hidden.f32 + update.f32)``."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    mask = (row < (M + z64)) & (cols < (N + z64))
    h_ptr = HIDDEN_PTR + row * (stride_h + z64) + cols
    u_ptr = UPDATE_PTR + row * (stride_u + z64) + cols
    h = tl.load(h_ptr, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr, mask=mask, other=0.0).to(tl.float32)
    tl.store(h_ptr, (h + u).to(HIDDEN_PTR.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Deterministic Composable ViT / Aligner Operators
# ---------------------------------------------------------------------------


def dsv41_vit_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = DSV41_VIT_RMS_NORM_EPS,
) -> torch.Tensor:
    """Deterministic 1024-wide RMSNorm (FP32 stats + FP32 weight, ``eps=1e-6``)."""
    orig_shape = hidden_states.shape
    dim = int(hidden_states.shape[-1])
    if tuple(weight.shape) != (dim,):
        raise ValueError(f"RMSNorm weight shape {tuple(weight.shape)} != ({dim},)")
    x_2d = hidden_states.reshape(-1, dim)
    m = int(x_2d.shape[0])
    if m == 0:
        return torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype)

    if x_2d.is_cuda:
        x_c = x_2d.contiguous()
        w_f32 = weight.to(device=x_c.device, dtype=torch.float32).contiguous()
        out = torch.empty_like(x_c)
        with torch.cuda.device(x_c.device):
            _dsv41_vit_rms_norm_kernel[(m,)](
                x_c,
                w_f32,
                out,
                x_c.stride(0),
                out.stride(0),
                float(eps),
                DIM=dim,
                BLOCK_DIM=_VIT_RMS_BLOCK_DIM,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out.reshape(orig_shape)

    xf = x_2d.to(torch.float32)
    wf = weight.to(torch.float32)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (wf * (xf * rstd)).to(hidden_states.dtype).reshape(orig_shape)


def dsv41_vit_add_bias_inplace(tensor: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """In-place exact FP32->BF16 bias add ``bf16(x.f32 + bias.f32)``."""
    if tensor.ndim != 2 or bias.ndim != 1 or int(tensor.shape[1]) != int(bias.shape[0]):
        raise ValueError(
            f"Incompatible bias add shapes: tensor={tuple(tensor.shape)}, bias={tuple(bias.shape)}"
        )
    m, n = int(tensor.shape[0]), int(tensor.shape[1])
    if m == 0 or n == 0:
        return tensor
    if tensor.is_cuda:
        b = bias.to(device=tensor.device, dtype=tensor.dtype).contiguous()
        with torch.cuda.device(tensor.device):
            _dsv41_vit_bias_add_kernel[(m, triton.cdiv(n, _VIT_ELEM_BLOCK_N))](
                tensor,
                b,
                tensor,
                m,
                n,
                tensor.stride(0),
                tensor.stride(0),
                BLOCK_N=_VIT_ELEM_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return tensor
    updated = (tensor.to(torch.float32) + bias.to(tensor.dtype).to(torch.float32)).to(tensor.dtype)
    tensor.copy_(updated)
    return tensor


def dsv41_vit_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    spec_override: str | None = None,
) -> torch.Tensor:
    """Fixed-order ``0-ULP`` SM100 BF16 linear via ``sm100_core`` + exact FP32->BF16 bias add.

    Zero-pads unaligned ``K`` (such as ``PatchEmbed`` ``K=588 -> 640``) to a multiple of
    64 on SM100 so every DeepSeek-V4.1 ViT and Aligner projection runs on the exact same
    sequential ``UMMA_K=16`` BF16->FP32 TMEM chain at ``0-ULP`` across arbitrary ``M``.
    """
    orig_shape = hidden_states.shape
    k = int(hidden_states.shape[-1])
    n, w_k = int(weight.shape[0]), int(weight.shape[1])
    if k != w_k:
        raise ValueError(f"Linear K mismatch: input K={k}, weight K={w_k}")
    x_2d = hidden_states.reshape(-1, k)
    m = int(x_2d.shape[0])

    # Support exact FP64 for numerical gradcheck on CPU/CUDA tests.
    if hidden_states.dtype is torch.float64 and weight.dtype is torch.float64:
        b_64 = None if bias is None else bias.to(device=x_2d.device, dtype=torch.float64)
        return F.linear(x_2d, weight, b_64).reshape(*orig_shape[:-1], n)

    if m == 0:
        return torch.empty((*orig_shape[:-1], n), device=hidden_states.device, dtype=torch.bfloat16)

    if x_2d.is_cuda:
        dev = x_2d.device
        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(device=dev, dtype=torch.bfloat16).contiguous()
        if is_sm100(dev):
            k_pad = ((k + 63) // 64) * 64
            if k_pad != k:
                x_run = F.pad(x_bf16, (0, k_pad - k)).contiguous()
                w_run = F.pad(w_bf16, (0, k_pad - k)).contiguous()
            else:
                x_run = x_bf16
                w_run = w_bf16
            if (n, k_pad) in DSV41_VIT_SM100_DISPATCH:
                out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
                _DSV41_VIT_LINEAR_DISPATCHER.run_validated_into(
                    x_run, w_run, out, spec_override=spec_override
                )
            else:
                out = run_sm100_bf16_padded_n_linear(
                    x_run,
                    w_run,
                    n_align=64,
                    k_align=64,
                    spec=DEFAULT_SPEC if spec_override is None else spec_override,
                    load_deep_gemm_fn=_load_deep_gemm,
                    caller_name="dsv41_vit_linear",
                )
        else:
            out = matmul_persistent(x_bf16, w_bf16.t())
        if bias is not None:
            dsv41_vit_add_bias_inplace(out, bias)
        return out.reshape(*orig_shape[:-1], n)

    # Exact CPU deterministic BF16->FP32->BF16 reference.
    x_f32 = x_2d.to(torch.bfloat16).to(torch.float32)
    w_f32 = weight.to(torch.bfloat16).to(torch.float32)
    out = F.linear(x_f32, w_f32).to(torch.bfloat16)
    if bias is not None:
        b_f32 = bias.to(torch.bfloat16).to(torch.float32)
        out = (out.to(torch.float32) + b_f32).to(torch.bfloat16)
    return out.reshape(*orig_shape[:-1], n)


class _Dsv41VitLinearAutogradFn(torch.autograd.Function):
    """Autograd wrapper over 0-ULP ``dsv41_vit_linear`` for trainable ``Aligner``."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        k = int(hidden_states.shape[-1])
        x_2d = hidden_states.reshape(-1, k)
        out = dsv41_vit_linear(hidden_states, weight, bias=bias)
        ctx.x_shape = orig_shape
        ctx.x_dtype = hidden_states.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.b_dtype = bias.dtype if bias is not None else None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, weight)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(ctx.has_bias and ctx.needs_input_grad[2])
        if not (need_x or need_w or need_b):
            return None, None, None

        n = int(grad_output.shape[-1])
        g_2d = grad_output.reshape(-1, n)
        m = int(g_2d.shape[0])

        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        db: torch.Tensor | None = None

        if need_x or need_w:
            x_2d, weight = ctx.saved_tensors
            if m == 0:
                if need_x:
                    dx = torch.zeros(ctx.x_shape, device=x_2d.device, dtype=ctx.x_dtype)
                if need_w:
                    dw = torch.zeros(weight.shape, device=weight.device, dtype=ctx.w_dtype)
            elif ctx.x_dtype is torch.float64 and ctx.w_dtype is torch.float64:
                g_64 = g_2d.to(torch.float64)
                if need_x:
                    dx = torch.mm(g_64, weight).reshape(ctx.x_shape)
                if need_w:
                    dw = torch.mm(g_64.t(), x_2d)
            elif x_2d.is_cuda:
                x_bf16 = x_2d.to(torch.bfloat16).contiguous()
                g_bf16 = g_2d.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
                if need_x:
                    w_bf16 = weight.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
                    dx = torch.mm(g_bf16, w_bf16).to(ctx.x_dtype).reshape(ctx.x_shape)
                if need_w:
                    dw = torch.mm(g_bf16.t(), x_bf16).to(ctx.w_dtype)
            else:
                x_f32 = x_2d.to(torch.bfloat16).to(torch.float32)
                g_f32 = g_2d.to(torch.bfloat16).to(torch.float32)
                if need_x:
                    w_f32 = weight.to(torch.bfloat16).to(torch.float32)
                    dx = torch.mm(g_f32, w_f32).to(ctx.x_dtype).reshape(ctx.x_shape)
                if need_w:
                    dw = torch.mm(g_f32.t(), x_f32).to(ctx.w_dtype)

        if need_b:
            if m == 0:
                db = torch.zeros((n,), device=grad_output.device, dtype=ctx.b_dtype)
            elif ctx.b_dtype is torch.float64:
                db = g_2d.to(torch.float64).sum(dim=0)
            else:
                db = g_2d.to(torch.float32).sum(dim=0).to(ctx.b_dtype)

        return dx, dw, db


def dsv41_vit_linear_autograd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP BF16 ViT/Aligner linear with exact autograd backward when inputs/weights require grad."""
    if torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return _Dsv41VitLinearAutogradFn.apply(hidden_states, weight, bias)
    return dsv41_vit_linear(hidden_states, weight, bias=bias)


def dsv41_vit_gelu_exact(
    hidden_states: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ``erf`` GELU via ATen ``F.gelu(..., approximate="none")`` (NEVER Triton ``libdevice.erf``).

    Eliminates 1-ULP ``TRITON_LIBDEVICE_PATH`` drift between vLLM and VeOmni while
    providing exact native PyTorch autograd backward for the trainable Aligner.
    """
    orig_shape = hidden_states.shape
    n = int(hidden_states.shape[-1])
    x_2d = hidden_states.reshape(-1, n)
    m = int(x_2d.shape[0])
    if bias is not None and tuple(bias.shape) != (n,):
        raise ValueError(f"Bias shape {tuple(bias.shape)} != ({n},)")

    if hidden_states.dtype is torch.float64:
        val = x_2d if bias is None else (x_2d + bias.to(device=x_2d.device, dtype=torch.float64))
        return F.gelu(val, approximate="none").reshape(orig_shape)

    if m == 0:
        return torch.empty(orig_shape, device=hidden_states.device, dtype=torch.bfloat16)

    val = x_2d.to(torch.bfloat16).to(torch.float32)
    if bias is not None:
        b_f32 = bias.to(device=val.device, dtype=torch.bfloat16).to(torch.float32)
        val = (val + b_f32).to(torch.bfloat16).to(torch.float32)
    return F.gelu(val, approximate="none").to(torch.bfloat16).reshape(orig_shape)


def dsv41_vit_apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply deterministic half-split 2D-RoPE to ``[T, H, D]`` Q & K."""
    if q.ndim != 3 or q.shape != k.shape:
        raise ValueError(f"q and k must match [T, H, D], got {tuple(q.shape)} and {tuple(k.shape)}")
    t, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4, got {head_dim}")
    expected_cs = (t, head_dim // 2)
    if tuple(cos.shape) != expected_cs or tuple(sin.shape) != expected_cs:
        raise ValueError(f"cos/sin must have shape {expected_cs}, got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if t == 0:
        return q.to(torch.bfloat16).clone(), k.to(torch.bfloat16).clone()

    if q.is_cuda:
        q_bf16 = q.to(torch.bfloat16)
        k_bf16 = k.to(device=q_bf16.device, dtype=torch.bfloat16)
        cos_f32 = cos.to(device=q_bf16.device, dtype=torch.float32).contiguous()
        sin_f32 = sin.to(device=q_bf16.device, dtype=torch.float32).contiguous()
        q_out = torch.empty((t, num_heads, head_dim), device=q_bf16.device, dtype=torch.bfloat16)
        k_out = torch.empty((t, num_heads, head_dim), device=q_bf16.device, dtype=torch.bfloat16)
        block_heads = min(4, triton.next_power_of_2(num_heads))
        with torch.cuda.device(q_bf16.device):
            _dsv41_vit_half_rope_qk_kernel[(t, triton.cdiv(num_heads, block_heads))](
                q_bf16,
                k_bf16,
                cos_f32,
                sin_f32,
                q_out,
                k_out,
                q_bf16.stride(0),
                q_bf16.stride(1),
                k_bf16.stride(0),
                k_bf16.stride(1),
                cos_f32.stride(0),
                sin_f32.stride(0),
                q_out.stride(0),
                q_out.stride(1),
                k_out.stride(0),
                k_out.stride(1),
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                BLOCK_HEADS=block_heads,
                BLOCK_HALF=triton.next_power_of_2(head_dim // 2),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out

    c = cos.to(torch.float32).unsqueeze(1)
    s = sin.to(torch.float32).unsqueeze(1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.to(torch.bfloat16).to(torch.float32).chunk(2, dim=-1)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(torch.bfloat16)

    return _rot(q), _rot(k)


def _apply_qkv_bias_half_rope_pack(
    qkv_raw: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV bias add + half-split 2D-RoPE + ``[T, H, D]`` pack."""
    t = int(qkv_raw.shape[0])
    h_dim = num_heads * head_dim
    if qkv_raw.is_cuda:
        device = qkv_raw.device
        q_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        k_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        v_out = torch.empty((t, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        if t == 0:
            return q_out, k_out, v_out
        has_bias = qkv_bias is not None
        bias_c = (
            qkv_bias.to(device=device, dtype=torch.bfloat16).contiguous()
            if has_bias
            else get_dummy_out_buf(device, torch.bfloat16)
        )
        cos_f32 = cos.to(device=device, dtype=torch.float32).contiguous()
        sin_f32 = sin.to(device=device, dtype=torch.float32).contiguous()
        block_heads = min(4, triton.next_power_of_2(num_heads))
        with torch.cuda.device(device):
            _dsv41_vit_qkv_bias_half_rope_kernel[(t, triton.cdiv(num_heads, block_heads))](
                qkv_raw,
                bias_c,
                cos_f32,
                sin_f32,
                q_out,
                k_out,
                v_out,
                qkv_raw.stride(0),
                cos_f32.stride(0),
                sin_f32.stride(0),
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                BLOCK_HEADS=block_heads,
                BLOCK_HALF=triton.next_power_of_2(head_dim // 2),
                HAS_BIAS=has_bias,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return q_out, k_out, v_out

    qkv_b = (
        qkv_raw.to(torch.bfloat16)
        if qkv_bias is None
        else (qkv_raw.to(torch.float32) + qkv_bias.to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
    )
    q_b, k_b, v_b = qkv_b.split([h_dim, h_dim, h_dim], dim=-1)
    q_rot, k_rot = dsv41_vit_apply_rope(
        q_b.reshape(t, num_heads, head_dim),
        k_b.reshape(t, num_heads, head_dim),
        cos,
        sin,
    )
    return q_rot, k_rot, v_b.reshape(t, num_heads, head_dim).contiguous()


def _can_use_sm100_vit_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    head_dim: int,
) -> bool:
    """Return True when frozen SM100 CuTe FA4 fast path is eligible (``head_dim=64``, SM100)."""
    return can_use_sm100_vit_fa4(q, k, v, head_dim=head_dim, is_sm100_fn=is_sm100)


def prewarm_dsv41_vit_sm100_fa4(
    device: torch.device | str,
    *,
    num_heads: int = DSV41_VIT_NUM_HEADS,
    head_dim: int = DSV41_VIT_HEAD_DIM,
) -> tuple[int, ...]:
    """Pre-compile both SM100 CuTe FA4 ViT varlen regimes (``B <= 256`` and ``B > 256``)."""
    return prewarm_sm100_vit_fa4(
        device,
        num_heads=num_heads,
        head_dim=head_dim,
        can_use_fn=_can_use_sm100_vit_fa4,
        attn_fn=dsv41_vit_attention_varlen,
    )


def dsv41_vit_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seqlen: int | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Deterministic bidirectional per-image varlen attention (``0-ULP`` ``B=1 == B=N``)."""
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"q, k, v must be matching [T, H, D] tensors, got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if cu_seqlens.ndim != 1 or int(cu_seqlens.shape[0]) < 1:
        raise ValueError(f"cu_seqlens must be 1D [num_images + 1], got {tuple(cu_seqlens.shape)}")
    t, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_images = int(cu_seqlens.shape[0]) - 1
    if t == 0 or num_images == 0:
        return torch.empty((t, num_heads, head_dim), device=q.device, dtype=torch.bfloat16)

    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    qk_scale_log2 = scale * _LOG2E

    if q.is_cuda:
        q_bf16 = q.to(torch.bfloat16)
        k_bf16 = k.to(device=q_bf16.device, dtype=torch.bfloat16)
        v_bf16 = v.to(device=q_bf16.device, dtype=torch.bfloat16)
        cu_i32 = cu_seqlens.to(device=q_bf16.device, dtype=torch.int32).contiguous()
        out = torch.empty((t, num_heads, head_dim), device=q_bf16.device, dtype=torch.bfloat16)
        q_bound = t if max_seqlen is None else int(max_seqlen)
        if q_bound <= 0:
            return out
        if _can_use_sm100_vit_fa4(q_bf16, k_bf16, v_bf16, head_dim=head_dim):
            return sm100_vit_fa4_varlen_forward(
                q_bf16,
                k_bf16,
                v_bf16,
                cu_i32,
                max_seqlen=q_bound,
                softmax_scale=scale,
                out=out,
            )
        block_d = max(16, triton.next_power_of_2(head_dim))
        grid = (triton.cdiv(q_bound, _VIT_ATTN_BLOCK_M), num_heads, num_images)
        with torch.cuda.device(q_bf16.device):
            _dsv41_vit_attn_varlen_kernel[grid](
                q_bf16,
                k_bf16,
                v_bf16,
                out,
                cu_i32,
                t,
                q_bf16.stride(0),
                q_bf16.stride(1),
                q_bf16.stride(2),
                k_bf16.stride(0),
                k_bf16.stride(1),
                k_bf16.stride(2),
                v_bf16.stride(0),
                v_bf16.stride(1),
                v_bf16.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                qk_scale_log2,
                HEAD_DIM=head_dim,
                BLOCK_M=_VIT_ATTN_BLOCK_M,
                BLOCK_N=_VIT_ATTN_BLOCK_N,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=_VIT_ATTN_NUM_STAGES,
            )
        return out

    # Exact per-image CPU online-softmax oracle mirroring the GPU BLOCK_N=64 DAG.
    out = torch.empty((t, num_heads, head_dim), device=q.device, dtype=torch.bfloat16)
    cu_cpu = cu_seqlens.detach().cpu().tolist()  # host-sync-ok: CPU-only reference branch
    for img_idx in range(num_images):
        s, e = int(cu_cpu[img_idx]), int(cu_cpu[img_idx + 1])
        seq_len = e - s
        if seq_len <= 0:
            continue
        qb = q[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)
        kb = k[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)
        vb = v[s:e].to(torch.bfloat16).to(torch.float32).transpose(0, 1)
        m_i = torch.full((num_heads, seq_len), -float("inf"), dtype=torch.float32)
        l_i = torch.zeros((num_heads, seq_len), dtype=torch.float32)
        acc = torch.zeros((num_heads, seq_len, head_dim), dtype=torch.float32)
        for kv_start in range(0, seq_len, _VIT_ATTN_BLOCK_N):
            kv_end = min(kv_start + _VIT_ATTN_BLOCK_N, seq_len)
            kt = kb[:, kv_start:kv_end, :]
            vt = vb[:, kv_start:kv_end, :]
            qk = torch.matmul(qb, kt.transpose(-2, -1)) * qk_scale_log2
            m_ij = torch.maximum(m_i, qk.amax(dim=-1))
            p = torch.exp2(qk - m_ij.unsqueeze(-1))
            l_ij = p.sum(dim=-1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha.unsqueeze(-1)
            acc = acc + torch.matmul(p.to(torch.bfloat16).to(torch.float32), vt)
            m_i = m_ij
        out[s:e] = (acc / l_i.unsqueeze(-1)).to(torch.bfloat16).transpose(0, 1)
    return out


def dsv41_vit_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Exact deterministic ViT SwiGLU ``bf16(silu(gate) * up)`` (no clamp)."""
    if gate_up.ndim < 2 or int(gate_up.shape[-1]) % 2 != 0:
        raise ValueError(f"gate_up must have even last dim, got {tuple(gate_up.shape)}")
    orig_shape = gate_up.shape
    inter = int(gate_up.shape[-1]) // 2
    x_2d = gate_up.reshape(-1, 2 * inter)
    m = int(x_2d.shape[0])
    if m == 0:
        return torch.empty((*orig_shape[:-1], inter), device=gate_up.device, dtype=torch.bfloat16)
    if x_2d.is_cuda:
        x_c = x_2d.to(torch.bfloat16).contiguous()
        out = torch.empty((m, inter), device=x_c.device, dtype=torch.bfloat16)
        with torch.cuda.device(x_c.device):
            _dsv41_vit_swiglu_kernel[(m, triton.cdiv(inter, _VIT_ELEM_BLOCK_N))](
                x_c,
                out,
                m,
                inter,
                x_c.stride(0),
                out.stride(0),
                BLOCK_N=_VIT_ELEM_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out.reshape(*orig_shape[:-1], inter)
    gate, up = x_2d.to(torch.bfloat16).to(torch.float32).chunk(2, dim=-1)
    return (F.silu(gate) * up).to(torch.bfloat16).reshape(*orig_shape[:-1], inter)


def _residual_add_inplace_(hidden: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    m, n = int(hidden.shape[0]), int(hidden.shape[1])
    if m == 0 or n == 0:
        return hidden
    if hidden.is_cuda:
        u_c = update.to(device=hidden.device, dtype=hidden.dtype).contiguous()
        with torch.cuda.device(hidden.device):
            _dsv41_vit_residual_add_kernel[(m, triton.cdiv(n, _VIT_ELEM_BLOCK_N))](
                hidden,
                u_c,
                m,
                n,
                hidden.stride(0),
                u_c.stride(0),
                BLOCK_N=_VIT_ELEM_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return hidden
    hidden.copy_((hidden.to(torch.float32) + update.to(hidden.dtype).to(torch.float32)).to(hidden.dtype))
    return hidden


# ---------------------------------------------------------------------------
# Aligner Unfold + Trainable Forward (0-ULP + Exact Autograd Backward)
# ---------------------------------------------------------------------------


def dsv41_aligner_unfold(
    x: torch.Tensor,
    grids: Sequence[Sequence[int]] | torch.Tensor,
    *,
    downsample_ratio: int = DSV41_VIT_DOWNSAMPLE_RATIO,
) -> torch.Tensor:
    """Pad each image's ``[n_h * n_w, C]`` patch features and unfold ``r x r`` cells.

    Preserves the exact DeepSeek-V4.1 ``Aligner.forward`` channel-outer
    ``(c, kh, kw)`` feature ordering from ``F.unfold`` and supports full autograd.
    """
    if x.ndim != 2:
        raise ValueError(f"dsv41_aligner_unfold expects 2D [total_patches, C], got {tuple(x.shape)}")
    r = int(downsample_ratio)
    if r <= 0:
        raise ValueError(f"downsample_ratio must be positive, got {downsample_ratio}")
    norm_grids = _normalize_grids(grids)
    c = int(x.shape[1])
    total_expected = sum(nh * nw for nh, nw in norm_grids)
    if int(x.shape[0]) != total_expected:
        raise ValueError(f"Patch count {int(x.shape[0])} does not match sum(n_h * n_w) = {total_expected}")
    if not norm_grids:
        return torch.empty((0, c * r * r), device=x.device, dtype=x.dtype)

    parts: list[torch.Tensor] = []
    offset = 0
    for nh, nw in norm_grids:
        n_tok = nh * nw
        img = x[offset : offset + n_tok].reshape(nh, nw, c).permute(2, 0, 1)  # [C, n_h, n_w]
        pad_w = -nw % r
        pad_h = -nh % r
        if pad_w or pad_h:
            img = F.pad(img, (0, pad_w, 0, pad_h))
        # Exact match to F.unfold(img.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1):
        # [C, n_llm_h, r, n_llm_w, r] -> [n_llm_h, n_llm_w, C, r, r] -> [n_llm_h * n_llm_w, C*r*r]
        n_llm_h = img.shape[1] // r
        n_llm_w = img.shape[2] // r
        unfolded = (
            img.reshape(c, n_llm_h, r, n_llm_w, r)
            .permute(1, 3, 0, 2, 4)
            .reshape(n_llm_h * n_llm_w, c * r * r)
        )
        parts.append(unfolded)
        offset += n_tok
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=0).contiguous()


def dsv41_aligner_forward(
    features: torch.Tensor,
    grids: Sequence[Sequence[int]] | torch.Tensor,
    w1_weight: torch.Tensor,
    w1_bias: torch.Tensor | None,
    w2_weight: torch.Tensor,
    w2_bias: torch.Tensor | None,
    *,
    downsample_ratio: int = DSV41_VIT_DOWNSAMPLE_RATIO,
) -> torch.Tensor:
    """Run the trainable DeepSeek-V4.1 Aligner (``unfold -> w1 -> exact erf GELU -> w2``).

    Guarantees ``0-ULP`` forward parity between ``B=1`` and batched images and
    between frozen rollout and trainable autograd mode, with exact gradients w.r.t.
    ``(features, w1_weight, w1_bias, w2_weight, w2_bias)``.
    """
    device_type = features.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        unfolded = dsv41_aligner_unfold(features, grids, downsample_ratio=downsample_ratio)
        h = dsv41_vit_linear_autograd(unfolded, w1_weight, bias=w1_bias)
        h = dsv41_vit_gelu_exact(h, bias=None)
        return dsv41_vit_linear_autograd(h, w2_weight, bias=w2_bias)


def assemble_dsv41_image_spans(
    aligner_rows: torch.Tensor,
    grids: Sequence[Sequence[int]] | torch.Tensor,
    image_start: torch.Tensor,
    image_newline: torch.Tensor,
    image_end: torch.Tensor,
    *,
    downsample_ratio: int = DSV41_VIT_DOWNSAMPLE_RATIO,
) -> torch.Tensor:
    """Assemble ``[IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEW_LINE])*n_llm_h + [IMAGE_END]`` spans."""
    norm_grids = _normalize_grids(grids)
    r = int(downsample_ratio)
    hidden = int(aligner_rows.shape[-1])
    dtype = aligner_rows.dtype
    if not norm_grids:
        return torch.empty((0, hidden), device=aligner_rows.device, dtype=dtype)
    start = image_start.to(device=aligner_rows.device, dtype=dtype).reshape(1, hidden)
    end = image_end.to(device=aligner_rows.device, dtype=dtype).reshape(1, hidden)
    newline_base = image_newline.to(device=aligner_rows.device, dtype=dtype).reshape(1, 1, hidden)
    spans: list[torch.Tensor] = []
    offset = 0
    for nh, nw in norm_grids:
        n_llm_h = math.ceil(nh / r)
        n_llm_w = math.ceil(nw / r)
        n_rows = n_llm_h * n_llm_w
        img_rows = aligner_rows[offset : offset + n_rows].reshape(n_llm_h, n_llm_w, hidden)
        nl = newline_base.expand(n_llm_h, 1, hidden)
        body = torch.cat((img_rows, nl), dim=1).reshape(-1, hidden)
        spans.append(torch.cat((start, body, end), dim=0))
        offset += n_rows
    return spans[0] if len(spans) == 1 else torch.cat(spans, dim=0)


# ---------------------------------------------------------------------------
# Full Unified 0-ULP 32L ViT Backbone + Aligner Core
# ---------------------------------------------------------------------------


def dsv41_vision_backbone_encode(
    patches: torch.Tensor,
    metadata: DeepseekV41VisionMetadata,
    weights: DeepseekV41VisionWeights,
) -> torch.Tensor:
    """Run ONLY the frozen 32L ViT backbone under ``@torch.no_grad()`` -> ``[N, 1024]`` BF16."""
    if torch.is_grad_enabled() and (patches.requires_grad or weights.backbone_any_requires_grad()):
        raise RuntimeError(
            "DeepSeek-V4.1 invariant ViT backbone is forward-only for a frozen vision tower "
            "(found requires_grad=True on patches or ViT backbone weights)."
        )
    if metadata.num_patches == 0:
        return torch.empty((0, weights.hidden_size), device=patches.device, dtype=torch.bfloat16)

    flat_patches = patches.reshape(int(patches.shape[0]), -1)
    if int(flat_patches.shape[0]) != metadata.num_patches:
        raise ValueError(
            f"patches row count ({int(flat_patches.shape[0])}) != metadata.num_patches ({metadata.num_patches})"
        )

    device_type = patches.device.type
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
        hidden = dsv41_vit_linear(
            flat_patches,
            weights.patch_embed_weight,
            bias=weights.patch_embed_bias,
        )
        h_dim = weights.hidden_size
        num_heads = weights.num_heads
        head_dim = weights.head_dim
        scale = float(head_dim**-0.5)
        eps = float(weights.rms_norm_eps)

        for layer in weights.layers:
            normed = dsv41_vit_rms_norm(hidden, layer.norm1_weight, eps=eps)
            qkv_raw = dsv41_vit_linear(normed, layer.wqkv_weight, bias=None)
            q, k, v = _apply_qkv_bias_half_rope_pack(
                qkv_raw,
                layer.wqkv_bias,
                metadata.rope_cos,
                metadata.rope_sin,
                num_heads=num_heads,
                head_dim=head_dim,
            )
            attn_ctx = dsv41_vit_attention_varlen(
                q,
                k,
                v,
                metadata.cu_seqlens,
                max_seqlen=metadata.max_seqlen,
                softmax_scale=scale,
            ).reshape(metadata.num_patches, h_dim)
            attn_out = dsv41_vit_linear(attn_ctx, layer.wo_weight, bias=layer.wo_bias)
            _residual_add_inplace_(hidden, attn_out)

            normed2 = dsv41_vit_rms_norm(hidden, layer.norm2_weight, eps=eps)
            gate_up = dsv41_vit_linear(normed2, layer.w1_weight, bias=None)
            act = dsv41_vit_swiglu(gate_up)
            mlp_out = dsv41_vit_linear(act, layer.w2_weight, bias=None)
            _residual_add_inplace_(hidden, mlp_out)

        return dsv41_vit_rms_norm(hidden, weights.norm_weight, eps=eps)


def dsv41_vision_encode(
    patches: torch.Tensor,
    metadata: DeepseekV41VisionMetadata,
    weights: DeepseekV41VisionWeights,
    *,
    return_patch_features: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run frozen ViT backbone + trainable Aligner with ``0-ULP`` cross-stack parity."""
    features = dsv41_vision_backbone_encode(patches, metadata, weights)
    aligner_trainable = torch.is_grad_enabled() and weights.aligner_any_requires_grad()
    if aligner_trainable:
        aligned = dsv41_aligner_forward(
            features,
            metadata.grids,
            weights.aligner_w1_weight,
            weights.aligner_w1_bias,
            weights.aligner_w2_weight,
            weights.aligner_w2_bias,
            downsample_ratio=weights.downsample_ratio,
        )
    else:
        with torch.no_grad():
            aligned = dsv41_aligner_forward(
                features,
                metadata.grids,
                weights.aligner_w1_weight,
                weights.aligner_w1_bias,
                weights.aligner_w2_weight,
                weights.aligner_w2_bias,
                downsample_ratio=weights.downsample_ratio,
            )
    if return_patch_features:
        return aligned, features
    return aligned


def dsv41_vision_forward(
    patches: torch.Tensor,
    grids: Sequence[Sequence[int]] | torch.Tensor,
    weights: DeepseekV41VisionWeights,
    *,
    metadata: DeepseekV41VisionMetadata | None = None,
    return_patch_features: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Top-level pure tensor-arg unified ``0-ULP`` DeepSeek-V4.1 ViT + Aligner forward."""
    resolved = (
        build_dsv41_vit_metadata(
            grids,
            device=patches.device,
            rope_dim=weights.head_dim // 2,
            rope_theta=weights.rope_theta,
            downsample_ratio=weights.downsample_ratio,
        )
        if metadata is None
        else metadata
    )
    return dsv41_vision_encode(
        patches,
        resolved,
        weights,
        return_patch_features=return_patch_features,
    )


__all__ = [
    "DSV41_ALIGNER_IN_DIM",
    "DSV41_IMAGE",
    "DSV41_IMAGE_END",
    "DSV41_IMAGE_NEW_LINE",
    "DSV41_IMAGE_START",
    "DSV41_TEXT_HIDDEN_SIZE",
    "DSV41_VIT_DOWNSAMPLE_RATIO",
    "DSV41_VIT_HEAD_DIM",
    "DSV41_VIT_HIDDEN_SIZE",
    "DSV41_VIT_INTERMEDIATE_SIZE",
    "DSV41_VIT_NUM_CHANNELS",
    "DSV41_VIT_NUM_HEADS",
    "DSV41_VIT_NUM_LAYERS",
    "DSV41_VIT_PATCH_DIM",
    "DSV41_VIT_PATCH_DIM_PADDED",
    "DSV41_VIT_PATCH_SIZE",
    "DSV41_VIT_RMS_NORM_EPS",
    "DSV41_VIT_ROPE_DIM",
    "DSV41_VIT_ROPE_THETA",
    "DSV41_VIT_SM100_DISPATCH",
    "DSV41_VIT_SOFTMAX_SCALE",
    "DeepseekV41VisionLayerWeights",
    "DeepseekV41VisionMetadata",
    "DeepseekV41VisionWeights",
    "assemble_dsv41_image_spans",
    "build_dsv41_vit_metadata",
    "compute_dsv41_vit_rope_cos_sin",
    "compute_dsv41_vit_rope_inv_freq",
    "dsv41_aligner_forward",
    "dsv41_aligner_unfold",
    "dsv41_vision_backbone_encode",
    "dsv41_vision_encode",
    "dsv41_vision_forward",
    "dsv41_vit_add_bias_inplace",
    "dsv41_vit_apply_rope",
    "dsv41_vit_attention_varlen",
    "dsv41_vit_gelu_exact",
    "dsv41_vit_linear",
    "dsv41_vit_linear_autograd",
    "dsv41_vit_rms_norm",
    "dsv41_vit_swiglu",
    "prewarm_dsv41_vit_sm100_fa4",
]
